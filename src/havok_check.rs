//! Collision geometry from the Havok files, used in place of a wall model's 3D mesh when there is real data.
//! A model is matched to a rigid body by name. Only the older binary tagfile is interpreted; `TAG0` files with a
//! matching name are reported, and the 3D mesh is kept. A body with any part that cannot be read is not used.

use std::collections::{HashMap, HashSet};

use crate::{find_ids, hk_tagfile};
use hk_tagfile::{TagFile, Value};

type P = [f64; 3];

/// Triangle soup of one rigid body, three points per triangle.
pub type Soup = Vec<[P; 3]>;

/// One Havok body (or `TAG0` file) with a wanted name: its geometry, or why there is none.
pub struct Candidate {
    pub index: u32,
    pub geometry: Result<Soup, String>,
}

pub struct CollisionIndex {
    wanted: HashSet<String>,
    /// lower-case name -> candidates
    names: HashMap<String, Vec<Candidate>>,
    pub unparsed: Vec<u32>,
}

fn floats(v: Option<&Value>) -> Option<&[f32]> {
    match v? {
        Value::Vector(f) => Some(f),
        _ => None,
    }
}

fn items<'a>(v: &'a Value, name: &str) -> &'a [Value] {
    match v.get(name) {
        Some(Value::Array(a)) => a,
        _ => &[],
    }
}

/// Column-major hkTransform (three rotation columns, then translation). Omitted = identity.
fn transform(t: Option<&[f32]>, p: P) -> Result<P, String> {
    match t {
        None => Ok(p),
        Some(m) if m.len() == 16 => Ok([0, 1, 2].map(|r| m[r] as f64 * p[0] + m[4 + r] as f64 * p[1] + m[8 + r] as f64 * p[2] + m[12 + r] as f64)),
        Some(m) => Err(format!("transform of {} floats", m.len())),
    }
}

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: P, b: P) -> P {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The object a reference points to; `v` is the reference or a struct holding it under `childShape`.
fn target<'a>(file: &'a TagFile, v: Option<&'a Value>) -> Result<&'a (String, Value), String> {
    match v {
        Some(Value::Ref(n)) if *n > 0 => file.objects.get(*n as usize - 1).ok_or_else(|| "bad shape reference".to_string()),
        Some(s @ Value::Struct(_)) => target(file, s.get("childShape")),
        _ => Err("missing shape reference".to_string()),
    }
}

/// Faces of a convex shape: the vertices lying on each plane, in angle order, as a fan.
fn convex(shape: &Value, out: &mut Soup) -> Result<(), String> {
    let mut pts: Vec<P> = Vec::new();
    for block in items(shape, "rotatedVertices") {
        let f = floats(Some(block)).filter(|f| f.len() == 12).ok_or("unexpected vertex block")?;
        pts.extend((0..4).map(|i| [f[i] as f64, f[4 + i] as f64, f[8 + i] as f64]));
    }
    match shape.get("numVertices") {
        Some(Value::Int(n)) => pts.truncate((*n).max(0) as usize),
        _ => return Err("convex shape without a vertex count".into()),
    }
    let planes = items(shape, "planeEquations");
    if pts.len() < 3 || planes.is_empty() {
        return Err("convex shape without stored faces".into());
    }
    let size = pts.iter().flat_map(|p| p.iter()).fold(1.0f64, |a, v| a.max(v.abs()));
    for plane in planes {
        let f = floats(Some(plane)).filter(|f| f.len() >= 4).ok_or("unexpected plane")?;
        let n = [f[0] as f64, f[1] as f64, f[2] as f64];
        let mut face: Vec<P> = pts.iter().copied().filter(|p| (dot(n, *p) + f[3] as f64).abs() < size * 1e-3).collect();
        if face.len() < 3 {
            continue;
        }
        let c = [0, 1, 2].map(|k| face.iter().map(|p| p[k]).sum::<f64>() / face.len() as f64);
        let u = sub(face[0], c);
        let w = cross(n, u);
        let angle = |p: &P| dot(sub(*p, c), w).atan2(dot(sub(*p, c), u));
        face.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
        out.extend((2..face.len()).map(|k| [face[0], face[k - 1], face[k]]));
    }
    Ok(())
}

/// Triangles of a shape in its own space.
fn shape_soup(file: &TagFile, class: &str, s: &Value, depth: u32) -> Result<Soup, String> {
    if depth > 16 {
        return Err("shapes nested too deep".into());
    }
    let child = |v: Option<&Value>| {
        let (c, o) = target(file, v)?;
        shape_soup(file, c, o, depth + 1)
    };
    let mut out = Soup::new();
    match class {
        "hkpSimpleMeshShape" => {
            let verts = items(s, "vertices");
            for t in items(s, "triangles") {
                let mut tri = [[0.0; 3]; 3];
                for (slot, name) in tri.iter_mut().zip(["a", "b", "c"]) {
                    // zero members are omitted from the file
                    let i = match t.get(name) {
                        Some(Value::Int(i)) => *i,
                        _ => 0,
                    };
                    let v = floats(verts.get(i as usize)).filter(|v| v.len() >= 3).ok_or("bad vertex index")?;
                    *slot = [v[0] as f64, v[1] as f64, v[2] as f64];
                }
                out.push(tri);
            }
        }
        "hkpBoxShape" => {
            let h = floats(s.get("halfExtents")).filter(|h| h.len() >= 3).ok_or("box without size")?;
            let p = |i: usize| [0, 1, 2].map(|k| if i >> k & 1 == 1 { h[k] as f64 } else { -h[k] as f64 });
            for [a, b, c, d] in [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]] {
                out.push([p(a), p(b), p(c)]);
                out.push([p(a), p(c), p(d)]);
            }
        }
        "hkpConvexVerticesShape" => convex(s, &mut out)?,
        "hkpMoppBvTreeShape" => return child(s.get("child")),
        "hkpListShape" => {
            for c in items(s, "childInfo") {
                out.extend(child(c.get("shape"))?);
            }
        }
        "hkpConvexTranslateShape" => {
            let t = floats(s.get("translation")).filter(|t| t.len() >= 3);
            out = child(s.get("childShape"))?;
            if let Some(t) = t {
                out.iter_mut().flatten().for_each(|p| *p = [0, 1, 2].map(|k| p[k] + t[k] as f64));
            }
        }
        "hkpTransformShape" | "hkpConvexTransformShape" => {
            out = child(s.get("childShape"))?;
            for p in out.iter_mut().flatten() {
                *p = transform(floats(s.get("transform")), *p)?;
            }
        }
        other => return Err(format!("unsupported shape {}", other)),
    }
    Ok(out)
}

/// A body's geometry in model space. Real data means finite points and at least one triangle with area.
fn body_soup(file: &TagFile, body: &Value) -> Result<Soup, String> {
    let (class, shape) = target(file, body.get("collidable").and_then(|c| c.get("shape")))?;
    let mut soup = shape_soup(file, class, shape, 0)?;
    let t = floats(body.get("motion").and_then(|m| m.get("motionState")).and_then(|m| m.get("transform")));
    for p in soup.iter_mut().flatten() {
        *p = transform(t, *p)?;
    }
    if soup.iter().flatten().flatten().any(|v| !v.is_finite()) {
        return Err("non-finite coordinates".into());
    }
    soup.retain(|[a, b, c]| {
        let n = cross(sub(*b, *a), sub(*c, *a));
        dot(n, n) > 1e-12
    });
    if soup.is_empty() {
        return Err("empty shape".into());
    }
    Ok(soup)
}

impl CollisionIndex {
    pub fn new<'a>(wanted: impl IntoIterator<Item = &'a str>) -> Self {
        let wanted = wanted.into_iter().map(str::to_ascii_lowercase).collect();
        CollisionIndex { wanted, names: HashMap::new(), unparsed: Vec::new() }
    }

    fn push(&mut self, name: String, index: u32, geometry: Result<Soup, String>) {
        self.names.entry(name).or_default().push(Candidate { index, geometry });
    }

    /// Adds one archive entry; anything that is not a Havok file is ignored.
    pub fn add(&mut self, index: u32, b: &[u8]) {
        if hk_tagfile::is_tagfile(b) {
            let Ok(file) = hk_tagfile::parse(b) else {
                self.unparsed.push(index);
                return;
            };
            for (_, body) in file.objects.iter().filter(|(c, _)| c == "hkpRigidBody") {
                let Some(name) = body.get("name").and_then(Value::text).map(str::to_ascii_lowercase) else { continue };
                if self.wanted.contains(&name) {
                    self.push(name, index, body_soup(&file, body));
                }
            }
        } else if b.get(4..8) == Some(&b"TAG0"[..]) {
            let names: HashSet<String> = find_ids::strings(b, 4).iter().map(|s| s.to_ascii_lowercase()).collect();
            for name in names {
                if self.wanted.contains(&name) {
                    self.push(name, index, Err("TAG0 file, not interpreted".into()));
                }
            }
        }
    }

    pub fn find<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> Vec<&Candidate> {
        names.into_iter().filter_map(|n| self.names.get(&n.to_ascii_lowercase())).flatten().collect()
    }
}
