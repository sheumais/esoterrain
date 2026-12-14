//! `--invisible-walls`: every placed model with a `collision\invisible` path in its file, its geometry, and where it
//! stands in every world, grouped by zone id.
//!
//!   1. Read every placement file of every world: primary (0x02), secondary (0x01) and per-cell (0x15).
//!   2. Read each distinct placed model once and keep those with a path containing `collision\invisible`
//!      (e.g. the `Inv_Col_Graygrid001.dds` texture path, found by scanning the file's strings).
//!   3. Export the matches (existing Noesis path) and cut out the triangles that use the model's diffuse texture(s).
//!      Every model read in this step is also described in `model_meta.csv` / `model_strings.csv` (mesh names,
//!      texture paths, texture slots, ...), whether or not it is a wall. `wall_texture_*` columns still use the texture index argument.
//!   4. Write `invisible_walls.lua` (compact, by zone id) and `placements.csv` (same data, for checking).
//!   5. Build the addon's `Data/*.lua` (rectangles per model, placements per world) into `<out>/addon/Data`.
//!   6. With water data given (`RunArgs::water`): find where water bodies of different layer ids touch and write
//!      those borders (only pairs sharing >= `MIN_BORDER_EDGES` cell edges) compactly (`WaterBorders_NN.lua`, `water_borders.csv`); see `water_borders`.
//!
//! The texture is given as its MNF entry Index (the number in `<index>.dds`); models refer to textures by
//! FileIndex, so it is translated first.
//!
//! Cell placement positions are offset by cell x/z * `cell_size`, the same rule `--scene` uses.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::archive::Archive;
use crate::manifest;
use crate::model_export;
use crate::terrain_layers;

mod addon_data {
    //! Turns the wall meshes and placements found by `--invisible-walls` into the addon's `Data/*.lua` files
    //! (`Models.lua`, `Worlds_NN.lua`, `Meta.lua`). Port of the former `tools/build_data.py`.
    //!
    //! Every model face is treated as a rectangle: coplanar triangles are merged into a planar face and the
    //! minimum-area oriented rectangle is fitted (exact when the face really is a rectangle). `fill` (0-100) records
    //! how much of that rectangle the real face covers, so the addon can optionally hide poor fits. A planar face
    //! that fits badly (a hexagonal or L-shaped top, the separate cap quads of a wall box, ...) is instead covered by
    //! several rectangles that all lie inside the face, each flush against one of the face's own edges, at the
    //! angles of those edges and overlapping where that helps; see `split_poor_fit`. Nothing overhangs the face.
    //!
    //! Corners that no inscribed rectangle reaches are covered by triangles (`cover_search`): built up from
    //! rectangles, with triangles only for what is left. A triangle is still a rectangular control (a box with one
    //! side on one of the triangle's edges); `Models.lua` also stores where the three corners lie in that box, and
    //! the addon masks the box down to the triangle with `triangle.dds` (see `Triangle.lua`). The transparent part of
    //! that box still draws in the addon's single depth pass and hides what is behind it, so a triangle's box is kept
    //! from overlapping any other box wherever possible (`place_triangle`, `build_cover`). Rectangles may overlap
    //! each other freely.

    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use std::fs;
    use std::path::Path;

    type V3 = [f64; 3];

    fn sub(a: V3, b: V3) -> V3 {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn dot(a: V3, b: V3) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn cross(a: V3, b: V3) -> V3 {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }
    fn len(a: V3) -> f64 {
        dot(a, a).sqrt()
    }
    fn norm(a: V3) -> V3 {
        let l = len(a);
        if l > 0.0 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0; 3] }
    }
    fn neg(a: V3) -> V3 {
        [-a[0], -a[1], -a[2]]
    }

    /// Triangle data after degenerate triangles are dropped.
    struct Planar {
        tris: Vec<[usize; 3]>,
        /// per triangle: (unit normal, area, first vertex)
        info: Vec<(V3, f64, V3)>,
        /// groups of coplanar, edge-connected triangles (indices into `tris`)
        groups: Vec<Vec<usize>>,
    }

    fn find(par: &mut [usize], mut x: usize) -> usize {
        while par[x] != x {
            par[x] = par[par[x]];
            x = par[x];
        }
        x
    }

    fn planar_faces(v: &[V3], all_tris: &[[usize; 3]]) -> Planar {
        const ANG_DEG: f64 = 2.0;
        const DIST: f64 = 0.03;
        let mut tris = Vec::new();
        let mut info = Vec::new();
        let mut seen: BTreeSet<[usize; 3]> = BTreeSet::new();
        for t in all_tris {
            if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                continue;
            }
            // a triangle listed twice (e.g. once per side) is one triangle
            let mut key = *t;
            key.sort_unstable();
            if !seen.insert(key) {
                continue;
            }
            let (a, b, c) = (v[t[0]], v[t[1]], v[t[2]]);
            let n = cross(sub(b, a), sub(c, a));
            let ar = len(n) / 2.0;
            if ar < 1e-6 {
                continue;
            }
            tris.push(*t);
            info.push((norm(n), ar, a));
        }
        let cos_t = ANG_DEG.to_radians().cos();
        let mut par: Vec<usize> = (0..tris.len()).collect();
        let mut edge: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (i, t) in tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                edge.entry((a.min(b), a.max(b))).or_default().push(i);
            }
        }
        for l in edge.values() {
            for x in 0..l.len() {
                for y in x + 1..l.len() {
                    let (i, j) = (l[x], l[y]);
                    if dot(info[i].0, info[j].0).abs() >= cos_t
                        && tris[j].iter().all(|&k| dot(info[i].0, sub(v[k], info[i].2)).abs() <= DIST)
                    {
                        let (ri, rj) = (find(&mut par, i), find(&mut par, j));
                        par[ri] = rj;
                    }
                }
            }
        }
        let mut order: HashMap<usize, usize> = HashMap::new();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for i in 0..tris.len() {
            let r = find(&mut par, i);
            let gi = *order.entry(r).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[gi].push(i);
        }
        Planar { tris, info, groups }
    }

    /// Convex hull (monotone chain), counter-clockwise.
    fn hull(mut pts: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
        pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        pts.dedup();
        if pts.len() < 3 {
            return pts;
        }
        let cr = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0);
        let mut lo: Vec<(f64, f64)> = Vec::new();
        for &p in &pts {
            while lo.len() >= 2 && cr(lo[lo.len() - 2], lo[lo.len() - 1], p) <= 0.0 {
                lo.pop();
            }
            lo.push(p);
        }
        let mut up: Vec<(f64, f64)> = Vec::new();
        for &p in pts.iter().rev() {
            while up.len() >= 2 && cr(up[up.len() - 2], up[up.len() - 1], p) <= 0.0 {
                up.pop();
            }
            up.push(p);
        }
        lo.pop();
        up.pop();
        lo.extend(up);
        lo
    }

    #[derive(Clone, Copy)]
    struct Fit {
        ctr: V3,
        e1: V3,
        e2: V3,
        w: f64,
        h: f64,
        fill: f64,
    }

    /// In-plane frame of a face group: origin `c` (centroid of its vertices), in-plane axes `e1` / `e2`, the total
    /// triangle area and the vertices used.
    struct Frame {
        c: V3,
        e1: V3,
        e2: V3,
        area: f64,
        verts: Vec<usize>,
    }

    fn frame_of(v: &[V3], p: &Planar, group: &[usize]) -> Frame {
        let mut n = [0.0; 3];
        let mut area = 0.0;
        let mut verts: BTreeSet<usize> = BTreeSet::new();
        let reference = p.info[group[0]].0;
        for &ti in group {
            let (ni, ai, _) = p.info[ti];
            let s = if dot(ni, reference) >= 0.0 { 1.0 } else { -1.0 };
            for k in 0..3 {
                n[k] += ni[k] * ai * s;
            }
            area += ai;
            verts.extend(p.tris[ti].iter().copied());
        }
        let n = norm(n);
        let pts: Vec<V3> = verts.iter().map(|&i| v[i]).collect();
        let mut c = [0.0; 3];
        for q in &pts {
            for k in 0..3 {
                c[k] += q[k];
            }
        }
        for k in 0..3 {
            c[k] /= pts.len() as f64;
        }
        let up = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let e1 = norm(cross(up, n));
        let e2 = cross(n, e1);
        Frame { c, e1, e2, area, verts: verts.into_iter().collect() }
    }

    fn fit_rect(v: &[V3], p: &Planar, group: &[usize]) -> Option<Fit> {
        let Frame { c, e1, e2, area, verts } = frame_of(v, p, group);
        let h = hull(verts.iter().map(|&i| (dot(sub(v[i], c), e1), dot(sub(v[i], c), e2))).collect());
        if h.len() < 3 {
            return None;
        }
        // (rect area, centre u, centre v, ux, uy, w, h)
        let mut best: Option<(f64, f64, f64, f64, f64, f64, f64)> = None;
        for i in 0..h.len() {
            let (ax, ay) = (h[(i + 1) % h.len()].0 - h[i].0, h[(i + 1) % h.len()].1 - h[i].1);
            let l = ax.hypot(ay);
            if l < 1e-9 {
                continue;
            }
            let (ux, uy) = (ax / l, ay / l);
            let us: Vec<f64> = h.iter().map(|q| q.0 * ux + q.1 * uy).collect();
            let vs: Vec<f64> = h.iter().map(|q| -q.0 * uy + q.1 * ux).collect();
            let (umax, umin) = (us.iter().cloned().fold(f64::MIN, f64::max), us.iter().cloned().fold(f64::MAX, f64::min));
            let (vmax, vmin) = (vs.iter().cloned().fold(f64::MIN, f64::max), vs.iter().cloned().fold(f64::MAX, f64::min));
            let (w, hh) = (umax - umin, vmax - vmin);
            if best.map_or(true, |b| w * hh < b.0 - 1e-12) {
                best = Some((w * hh, (umax + umin) / 2.0, (vmax + vmin) / 2.0, ux, uy, w, hh));
            }
        }
        let (a, cu, cv, ux, uy, w, hh) = best?;
        if a <= 0.0 {
            return None;
        }
        let mut e1o = [0.0; 3];
        let mut e2o = [0.0; 3];
        let mut ctr = [0.0; 3];
        for k in 0..3 {
            e1o[k] = e1[k] * ux + e2[k] * uy;
            e2o[k] = -e1[k] * uy + e2[k] * ux;
            ctr[k] = c[k] + e1o[k] * cu + e2o[k] * cv;
        }
        Some(Fit { ctr, e1: e1o, e2: e2o, w, h: hh, fill: (area / a).min(1.0) })
    }

    /// Minimum-area bounding box of a convex hull (counter-clockwise), as
    /// (area, centre u, centre v, ux, uy, width along (ux, uy), height along its left normal).
    fn min_box(h: &[P2]) -> Option<(f64, f64, f64, f64, f64, f64, f64)> {
        let mut best: Option<(f64, f64, f64, f64, f64, f64, f64)> = None;
        for i in 0..h.len() {
            let (ax, ay) = (h[(i + 1) % h.len()].0 - h[i].0, h[(i + 1) % h.len()].1 - h[i].1);
            let l = ax.hypot(ay);
            if l < 1e-9 {
                continue;
            }
            let (ux, uy) = (ax / l, ay / l);
            let us: Vec<f64> = h.iter().map(|q| q.0 * ux + q.1 * uy).collect();
            let vs: Vec<f64> = h.iter().map(|q| -q.0 * uy + q.1 * ux).collect();
            let (umax, umin) = (us.iter().cloned().fold(f64::MIN, f64::max), us.iter().cloned().fold(f64::MAX, f64::min));
            let (vmax, vmin) = (vs.iter().cloned().fold(f64::MIN, f64::max), vs.iter().cloned().fold(f64::MAX, f64::min));
            let (w, hh) = (umax - umin, vmax - vmin);
            if best.map_or(true, |b| w * hh < b.0 - 1e-12) {
                best = Some((w * hh, (umax + umin) / 2.0, (vmax + vmin) / 2.0, ux, uy, w, hh));
            }
        }
        best.filter(|b| b.0 > 0.0)
    }

    /// A point of the plane frame (`P2`) as a 3D point.
    fn frame_point(fr: &Frame, p: P2) -> V3 {
        [
            fr.c[0] + fr.e1[0] * p.0 + fr.e2[0] * p.1,
            fr.c[1] + fr.e1[1] * p.0 + fr.e2[1] * p.1,
            fr.c[2] + fr.e1[2] * p.0 + fr.e2[2] * p.1,
        ]
    }

    /// A direction of the plane frame as a 3D direction.
    fn frame_dir(fr: &Frame, d: P2) -> V3 {
        [
            fr.e1[0] * d.0 + fr.e2[0] * d.1,
            fr.e1[1] * d.0 + fr.e2[1] * d.1,
            fr.e1[2] * d.0 + fr.e2[2] * d.1,
        ]
    }

    /// The minimum-area rectangle around a convex piece of a face, with `fill` = piece area / rectangle area.
    fn fit_piece(fr: &Frame, poly: &[P2]) -> Option<(Fit, BoxPoly)> {
        let h = hull(poly.to_vec());
        if h.len() < 3 {
            return None;
        }
        let (a, cu, cv, ux, uy, w, hh) = min_box(&h)?;
        let (d, n) = ((ux, uy), (-uy, ux));
        let ctr = frame_point(fr, (d.0 * cu + n.0 * cv, d.1 * cu + n.1 * cv));
        let fit = Fit { ctr, e1: frame_dir(fr, d), e2: frame_dir(fr, n), w, h: hh, fill: (poly_area(poly).abs() / a).min(1.0) };
        Some((fit, box_poly((0.0, 0.0), d, cu - w / 2.0, cu + w / 2.0, cv - hh / 2.0, cv + hh / 2.0)))
    }

    /// A control's rectangle as a counter-clockwise polygon in the plane frame (`origin + d * s + left(d) * t`).
    type BoxPoly = [P2; 4];

    fn box_poly(origin: P2, d: P2, s0: f64, s1: f64, t0: f64, t1: f64) -> BoxPoly {
        let n = (-d.1, d.0);
        let pt = |s: f64, t: f64| (origin.0 + d.0 * s + n.0 * t, origin.1 + d.1 * s + n.1 * t);
        [pt(s0, t0), pt(s1, t0), pt(s1, t1), pt(s0, t1)]
    }

    /// Area where two convex counter-clockwise polygons overlap.
    fn overlap_area(a: &[P2], b: &[P2]) -> f64 {
        let mut poly = a.to_vec();
        for i in 0..b.len() {
            let (p, q) = (b[i], b[(i + 1) % b.len()]);
            let n = (-(q.1 - p.1), q.0 - p.0);
            poly = clip_half(&poly, n, n.0 * p.0 + n.1 * p.1);
            if poly.len() < 3 {
                return 0.0;
            }
        }
        poly_area(&poly).abs()
    }

    /// A triangle face: `fit` is the box that carries it (one side on the triangle's longest edge, so the apex
    /// foot lies on that side and the box is as small as it can be); `pts` are the three corners as fractions
    /// (along `fit.e1`, along `fit.e2`) of the box, each 0..=1.
    #[derive(Clone, Copy)]
    struct TriFit {
        fit: Fit,
        pts: [P2; 3],
    }

    /// The triangle `t` in the box that has one side on its edge `bi` -> `bi + 1` (the other two corners lie on
    /// one side of that edge, so the box stays on that side of it).
    fn fit_triangle_on(fr: &Frame, t: [P2; 3], bi: usize) -> Option<(TriFit, BoxPoly)> {
        let (a, b) = (t[bi], t[(bi + 1) % 3]);
        let bl = (b.0 - a.0).hypot(b.1 - a.1);
        if bl < 1e-6 {
            return None;
        }
        let d = ((b.0 - a.0) / bl, (b.1 - a.1) / bl);
        let n = (-d.1, d.0);
        let s = t.map(|p| p.0 * d.0 + p.1 * d.1);
        let q = t.map(|p| p.0 * n.0 + p.1 * n.1);
        let (s0, s1) = (s.iter().cloned().fold(f64::MAX, f64::min), s.iter().cloned().fold(f64::MIN, f64::max));
        let (q0, q1) = (q.iter().cloned().fold(f64::MAX, f64::min), q.iter().cloned().fold(f64::MIN, f64::max));
        let (w, h) = (s1 - s0, q1 - q0);
        if w < 1e-6 || h < 1e-6 {
            return None;
        }
        let (mu, mv) = ((s0 + s1) / 2.0, (q0 + q1) / 2.0);
        let fit = Fit {
            ctr: frame_point(fr, (d.0 * mu + n.0 * mv, d.1 * mu + n.1 * mv)),
            e1: frame_dir(fr, d),
            e2: frame_dir(fr, n),
            w,
            h,
            fill: 1.0,
        };
        let pts = [0, 1, 2].map(|i| ((s[i] - s0) / w, (q[i] - q0) / h));
        Some((TriFit { fit, pts }, box_poly((0.0, 0.0), d, s0, s1, q0, q1)))
    }

    /// A box already placed, and whether it belongs to a triangle. Rectangles are opaque all over, so rectangles
    /// overlapping each other costs nothing; only overlap that involves a triangle's box counts.
    type Placed = (BoxPoly, bool);

    /// Places triangle `t` with the box orientation (which of its three edges the box sits on) that overlaps the
    /// boxes already `placed` (of rectangles and triangles alike) the least; ties go to the smaller box, then to the longer base. Returns the overlap too.
    fn place_triangle(fr: &Frame, t: [P2; 3], placed: &[Placed]) -> Option<(TriFit, BoxPoly, f64)> {
        // (triangle, box, overlap, box area, base length)
        let mut best: Option<(TriFit, BoxPoly, f64, f64, f64)> = None;
        for bi in 0..3 {
            let Some((tf, bx)) = fit_triangle_on(fr, t, bi) else { continue };
            let ov: f64 = placed.iter().map(|p| overlap_area(&bx, &p.0)).sum();
            let (ba, base) = (tf.fit.w * tf.fit.h, tf.fit.w);
            let better = match &best {
                None => true,
                Some(b) => {
                    if (ov - b.2).abs() > 1e-9 {
                        ov < b.2
                    } else if (ba - b.3).abs() > 1e-9 {
                        ba < b.3
                    } else {
                        base > b.4 + 1e-9
                    }
                }
            };
            if better {
                best = Some((tf, bx, ov, ba, base));
            }
        }
        best.map(|b| (b.0, b.1, b.2))
    }

    #[derive(Clone, Copy)]
    enum Shape {
        Rect(Fit),
        Tri(TriFit),
    }

    /// A face is covered exactly (rectangles and triangles) only if that takes at most this many controls; a face
    /// that needs more keeps its rectangles and the biggest triangles that fit within this many.
    const MAX_EXACT: usize = 12;

    /// A rectangle placed by `edge_rects` as a `Fit` (it lies fully inside the face, so fill is 1).
    fn cand_fit(fr: &Frame, c: &Cand) -> Fit {
        let nrm = (-c.d.1, c.d.0);
        let (ms, mt) = ((c.s0 + c.s1) / 2.0, c.t1 / 2.0);
        Fit {
            ctr: frame_point(fr, (c.a.0 + c.d.0 * ms + nrm.0 * mt, c.a.1 + c.d.1 * ms + nrm.1 * mt)),
            e1: frame_dir(fr, c.d),
            e2: frame_dir(fr, nrm),
            w: c.s1 - c.s0,
            h: c.t1,
            fill: 1.0,
        }
    }

    /// Controls that cover a face exactly, and how much their boxes overlap.
    struct Cover {
        shapes: Vec<Shape>,
        /// total area where the boxes of the controls overlap each other
        overlap: f64,
        tris: usize,
    }

    /// `rects` (already placed, inside the face) plus the remaining convex `pieces`: a piece a rectangle fits well
    /// becomes a rectangle, any other piece a fan of triangles. A triangle's box can only be a rectangle, and the
    /// transparent part of it still draws in the addon's single depth pass, hiding what lies behind it - so every
    /// triangle gets the box orientation, and every fan the starting corner, that overlaps the other boxes least.
    fn build_cover(fr: &Frame, rects: &[(Fit, BoxPoly)], pieces: &[Vec<P2>]) -> Cover {
        let mut placed: Vec<Placed> = rects.iter().map(|r| (r.1, false)).collect();
        let mut shapes: Vec<Shape> = rects.iter().map(|r| Shape::Rect(r.0)).collect();
        let (mut overlap, mut tris) = (0.0, 0);
        for piece in pieces {
            if let Some((f, bx)) = fit_piece(fr, piece) {
                if f.fill >= EXACT_FILL {
                    // a rectangle only matters where it lies under a triangle's box
                    overlap += placed.iter().filter(|p| p.1).map(|p| overlap_area(&bx, &p.0)).sum::<f64>();
                    placed.push((bx, false));
                    shapes.push(Shape::Rect(f));
                    continue;
                }
            }
            let m = piece.len();
            let mut best: Option<(f64, Vec<(TriFit, BoxPoly)>)> = None;
            for start in 0..m {
                let mut local = placed.clone();
                let (mut ov, mut out) = (0.0, Vec::new());
                for k in 1..m - 1 {
                    let t = [piece[start], piece[(start + k) % m], piece[(start + k + 1) % m]];
                    if let Some((tf, bx, o)) = place_triangle(fr, t, &local) {
                        ov += o;
                        local.push((bx, true));
                        out.push((tf, bx));
                    }
                }
                if best.as_ref().map_or(true, |b| ov < b.0 - 1e-9 || ((ov - b.0).abs() <= 1e-9 && out.len() < b.1.len())) {
                    best = Some((ov, out));
                }
            }
            let (ov, out) = best.unwrap_or((0.0, Vec::new()));
            overlap += ov;
            for (tf, bx) in out {
                placed.push((bx, true));
                shapes.push(Shape::Tri(tf));
                tris += 1;
            }
        }
        Cover { shapes, overlap, tris }
    }

    /// A single bounding rectangle is only used when it matches the face this closely, so that it overhangs by at
    /// most `1 - EXACT_FILL` of the face's area (float noise on a true rectangle).
    const EXACT_FILL: f64 = 0.999;
    /// Cover the corners no inscribed rectangle reaches with triangles (`cover_search`). A triangle's box is a full
    /// rectangle that the addon masks down to the triangle, so the triangle itself never leaves the face.
    const EXACT_TRIANGLES: bool = true;

    /// Controls for one planar face. Nothing ever sticks out past the face: a face that is a rectangle
    /// (`EXACT_FILL`) is one rectangle. Any other face is covered by rectangles that lie inside it, at the angles of
    /// its own edges and overlapping where that helps, plus (with `EXACT_TRIANGLES`) triangles for the corners no
    /// rectangle reaches (`cover_search`). If an exact cover would take more than `MAX_EXACT` controls, the
    /// rectangles are kept with only the biggest triangles that fit, leaving the smallest corners open.
    fn split_poor_fit(v: &[V3], p: &Planar, group: &[usize]) -> Vec<Shape> {
        split_face(v, p, group, EXACT_TRIANGLES)
    }

    fn split_face(v: &[V3], p: &Planar, group: &[usize], triangles: bool) -> Vec<Shape> {
        let Some(whole) = fit_rect(v, p, group) else { return Vec::new() };
        if whole.fill >= EXACT_FILL {
            return vec![Shape::Rect(whole)];
        }
        let Some(found) = cover_search(v, p, group) else { return Vec::new() };
        if !triangles {
            return found.rects.into_iter().map(Shape::Rect).collect();
        }
        if !found.exact.is_empty() && found.exact.len() <= MAX_EXACT {
            return found.exact;
        }
        // too many controls for an exact cover: all the rectangles, then the biggest triangles that still fit
        let (mut out, mut tris): (Vec<Shape>, Vec<Shape>) = found.full.into_iter().partition(|s| matches!(s, Shape::Rect(_)));
        let tri_area = |s: &Shape| match s {
            Shape::Tri(t) => ((t.pts[1].0 - t.pts[0].0) * (t.pts[2].1 - t.pts[0].1) - (t.pts[1].1 - t.pts[0].1) * (t.pts[2].0 - t.pts[0].0)).abs() / 2.0 * t.fit.w * t.fit.h,
            Shape::Rect(_) => 0.0,
        };
        tris.sort_by(|a, b| tri_area(b).partial_cmp(&tri_area(a)).unwrap());
        tris.truncate(MAX_EXACT.saturating_sub(out.len()));
        out.extend(tris);
        out
    }

    type P2 = (f64, f64);

    fn poly_area(p: &[P2]) -> f64 {
        let n = p.len();
        (0..n).map(|i| p[i].0 * p[(i + 1) % n].1 - p[(i + 1) % n].0 * p[i].1).sum::<f64>() / 2.0
    }

    /// True if the counter-clockwise loop never turns right (collinear vertices are fine).
    fn is_convex(p: &[P2]) -> bool {
        let n = p.len();
        (0..n).all(|i| {
            let (a, b, c) = (p[i], p[(i + 1) % n], p[(i + 2) % n]);
            let (ux, uy, wx, wy) = (b.0 - a.0, b.1 - a.1, c.0 - b.0, c.1 - b.1);
            ux * wy - uy * wx >= -1e-7 * ux.hypot(uy) * wx.hypot(wy)
        })
    }

    /// Removes repeated points and vertices that lie on a straight line between their neighbours.
    fn simplify(mut p: Vec<P2>) -> Vec<P2> {
        loop {
            let before = p.len();
            let mut i = 0;
            while p.len() > 3 && i < p.len() {
                let n = p.len();
                let (a, b, c) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
                let (ux, uy, wx, wy) = (b.0 - a.0, b.1 - a.1, c.0 - b.0, c.1 - b.1);
                let (lu, lw) = (ux.hypot(uy), wx.hypot(wy));
                if lu < 1e-9 || lw < 1e-9 || ((ux * wy - uy * wx).abs() <= 1e-6 * lu * lw && ux * wx + uy * wy > 0.0) {
                    p.remove(i);
                } else {
                    i += 1;
                }
            }
            if p.len() == before {
                return p;
            }
        }
    }

    fn plane_uv(v: &[V3], fr: &Frame, i: usize) -> P2 {
        let d = sub(v[i], fr.c);
        (dot(d, fr.e1), dot(d, fr.e2))
    }

    /// The group's triangles as counter-clockwise vertex loops in the plane frame.
    fn ccw_loops(v: &[V3], p: &Planar, group: &[usize], fr: &Frame) -> Vec<Vec<usize>> {
        let mut loops: Vec<Vec<usize>> = Vec::new();
        for &ti in group {
            let t = p.tris[ti];
            let (a, b, c) = (plane_uv(v, fr, t[0]), plane_uv(v, fr, t[1]), plane_uv(v, fr, t[2]));
            let cr = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
            if cr.abs() < 1e-12 {
                continue;
            }
            loops.push(if cr > 0.0 { vec![t[0], t[1], t[2]] } else { vec![t[0], t[2], t[1]] });
        }
        loops
    }

    /// Splits a planar group into convex polygons (counter-clockwise, in the plane frame).
    ///
    /// Normally the face is one simple polygon: its outline is followed and cut at every reflex corner by extending
    /// an edge inward (`reflex_split`), so an L-shape becomes two rectangles whatever the mesh's triangulation. A face
    /// with holes or pinched outlines falls back to merging its triangles while the union stays convex.
    fn convex_pieces(v: &[V3], p: &Planar, group: &[usize], fr: &Frame) -> Vec<Vec<P2>> {
        let loops = ccw_loops(v, p, group, fr);
        match outline_pieces(v, fr, &loops) {
            Some(pieces) => pieces,
            None => merge_triangles(v, fr, loops),
        }
    }

    /// The outline of a face made of one simple polygon (no holes, no pinch points), cut into convex pieces.
    fn outline_pieces(v: &[V3], fr: &Frame, loops: &[Vec<usize>]) -> Option<Vec<Vec<P2>>> {
        let mut directed: HashMap<(usize, usize), u32> = HashMap::new();
        for l in loops {
            for k in 0..3 {
                *directed.entry((l[k], l[(k + 1) % 3])).or_insert(0) += 1;
            }
        }
        if directed.values().any(|&c| c > 1) {
            return None;
        }
        // boundary edges are those whose reverse is not present; each vertex may start only one of them
        let mut next: HashMap<usize, usize> = HashMap::new();
        for &(a, b) in directed.keys() {
            if !directed.contains_key(&(b, a)) && next.insert(a, b).is_some() {
                return None;
            }
        }
        let start = *next.keys().min()?;
        let mut ring = vec![start];
        let mut cur = next[&start];
        while cur != start {
            ring.push(cur);
            cur = *next.get(&cur)?;
            if ring.len() > next.len() {
                return None;
            }
        }
        if ring.len() != next.len() {
            return None; // more than one outline: the face has a hole or separate islands
        }
        let poly = simplify(ring.iter().map(|&i| plane_uv(v, fr, i)).collect());
        if poly.len() < 3 || poly_area(&poly) < 1e-12 {
            return None;
        }
        reflex_split(poly)
    }

    /// Cuts a simple counter-clockwise polygon into convex pieces. At a reflex (inward-pointing) corner, one of the
    /// two edges meeting there is extended into the polygon until it hits the outline; the shorter of the two cuts is
    /// used. Repeats on both halves until nothing is reflex.
    fn reflex_split(poly: Vec<P2>) -> Option<Vec<Vec<P2>>> {
        let near = |a: P2, b: P2| (a.0 - b.0).hypot(a.1 - b.1) < 1e-7;
        let mut work = vec![poly];
        let mut done: Vec<Vec<P2>> = Vec::new();
        while let Some(p) = work.pop() {
            if done.len() + work.len() > 64 {
                return None;
            }
            let n = p.len();
            let reflex = (0..n).find(|&i| {
                let (a, b, c) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
                let (ux, uy, wx, wy) = (b.0 - a.0, b.1 - a.1, c.0 - b.0, c.1 - b.1);
                ux * wy - uy * wx < -1e-7 * ux.hypot(uy) * wx.hypot(wy)
            });
            let Some(i) = reflex else {
                if poly_area(&p) > 1e-12 {
                    done.push(p);
                }
                continue;
            };
            let (prev, r, nxt) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
            // (distance, edge hit, hit point)
            let mut best: Option<(f64, usize, P2)> = None;
            for from in [prev, nxt] {
                let dl = (r.0 - from.0).hypot(r.1 - from.1);
                let dir = ((r.0 - from.0) / dl, (r.1 - from.1) / dl);
                for j in 0..n {
                    if j == i || (j + 1) % n == i {
                        continue;
                    }
                    let (u, w) = (p[j], p[(j + 1) % n]);
                    let e = (w.0 - u.0, w.1 - u.1);
                    let den = dir.0 * e.1 - dir.1 * e.0;
                    if den.abs() < 1e-12 {
                        continue;
                    }
                    let (qx, qy) = (u.0 - r.0, u.1 - r.1);
                    let tau = (qx * e.1 - qy * e.0) / den;
                    let lam = (qx * dir.1 - qy * dir.0) / den;
                    if tau > 1e-7 && (-1e-9..=1.0 + 1e-9).contains(&lam) && best.map_or(true, |b| tau < b.0) {
                        best = Some((tau, j, (r.0 + dir.0 * tau, r.1 + dir.1 * tau)));
                    }
                }
            }
            let (_, j, h) = best?;
            // one half runs r .. p[j] then the hit point, the other the hit point, p[j+1] .. r
            let mut first: Vec<P2> = Vec::new();
            let mut k = i;
            loop {
                first.push(p[k]);
                if k == j {
                    break;
                }
                k = (k + 1) % n;
            }
            if !near(h, p[j]) {
                first.push(h);
            }
            let mut second: Vec<P2> = Vec::new();
            if !near(h, p[(j + 1) % n]) {
                second.push(h);
            }
            let mut k = (j + 1) % n;
            loop {
                second.push(p[k]);
                if k == i {
                    break;
                }
                k = (k + 1) % n;
            }
            for half in [simplify(first), simplify(second)] {
                if half.len() >= 3 {
                    work.push(half);
                }
            }
        }
        Some(done)
    }

    /// Fallback for faces `outline_pieces` cannot handle: triangles are merged across shared edges for as long as
    /// the union stays convex (Hertel-Mehlhorn).
    fn merge_triangles(v: &[V3], fr: &Frame, mut loops: Vec<Vec<usize>>) -> Vec<Vec<P2>> {
        let pts = |l: &[usize]| -> Vec<P2> { l.iter().map(|&i| plane_uv(v, fr, i)).collect() };
        loop {
            // directed edge -> the loop that owns it; two loops can merge where they own opposite directions
            let mut owner: HashMap<(usize, usize), usize> = HashMap::new();
            for (li, l) in loops.iter().enumerate() {
                for k in 0..l.len() {
                    owner.entry((l[k], l[(k + 1) % l.len()])).or_insert(li);
                }
            }
            let mut merged: Option<(usize, usize, Vec<usize>)> = None;
            'search: for (pi, l) in loops.iter().enumerate() {
                let n = l.len();
                for k in 0..n {
                    let (a, b) = (l[k], l[(k + 1) % n]);
                    let Some(&qi) = owner.get(&(b, a)) else { continue };
                    if qi == pi {
                        continue;
                    }
                    let q = &loops[qi];
                    let ja = q.iter().position(|&x| x == a).unwrap();
                    // p from b round to a, then q from just after a round to just before b
                    let mut m: Vec<usize> = (0..n).map(|j| l[(k + 1 + j) % n]).collect();
                    m.extend((1..q.len() - 1).map(|j| q[(ja + j) % q.len()]));
                    let mut uniq = m.clone();
                    uniq.sort_unstable();
                    uniq.dedup();
                    if uniq.len() != m.len() {
                        continue;
                    }
                    let mp = pts(&m);
                    let want = poly_area(&pts(l)) + poly_area(&pts(q));
                    if is_convex(&mp) && (poly_area(&mp) - want).abs() <= 1e-6 * want.abs() + 1e-12 {
                        merged = Some((pi, qi, m));
                        break 'search;
                    }
                }
            }
            let Some((pi, qi, m)) = merged else { break };
            loops[pi] = m;
            loops.swap_remove(qi);
        }
        loops.iter().map(|l| simplify(pts(l))).filter(|q| q.len() >= 3).collect()
    }

    /// A rectangle lying flush on one edge of a convex polygon: it starts at the edge `a` (running along `d`), spans
    /// `s0..s1` along the edge and reaches `t1` inwards (towards the polygon, at the left of `d`).
    struct Cand {
        area: f64,
        a: P2,
        d: P2,
        s0: f64,
        s1: f64,
        t1: f64,
    }

    /// For every edge of the convex polygon `poly` (counter-clockwise), the largest rectangle that lies inside the
    /// polygon with one side on that edge (none for an edge where no rectangle fits). The rectangles of different
    /// edges generally sit at different angles to each other.
    ///
    /// With the edge on t = 0, the polygon at height t spans `L(t)..R(t)` (L convex, R concave), so a rectangle
    /// `[s0, s1] x [0, t]` fits exactly when `s0 >= max(L(0), L(t))` and `s1 <= min(R(0), R(t))`. Its area
    /// `t * width(t)` is a quadratic between the polygon's vertex heights (and the heights where L or R cross their
    /// value at t = 0), so the maximum is found exactly, with no sampling.
    fn edge_rects(poly: &[P2]) -> Vec<Cand> {
        const EPS: f64 = 1e-9;
        let m = poly.len();
        if m < 3 {
            return Vec::new();
        }
        let mut out: Vec<Cand> = Vec::new();
        for i in 0..m {
            let mut best: Option<Cand> = None;
            let (a, b) = (poly[i], poly[(i + 1) % m]);
            let l = (b.0 - a.0).hypot(b.1 - a.1);
            if l < 1e-6 {
                continue;
            }
            let d = ((b.0 - a.0) / l, (b.1 - a.1) / l);
            let nrm = (-d.1, d.0);
            // polygon in the edge's frame: (s along the edge, t inwards)
            let q: Vec<P2> = poly
                .iter()
                .map(|p| {
                    let r = (p.0 - a.0, p.1 - a.1);
                    (r.0 * d.0 + r.1 * d.1, r.0 * nrm.0 + r.1 * nrm.1)
                })
                .collect();
            let span = |t: f64| -> (f64, f64) {
                let (mut lo, mut hi) = (f64::MAX, f64::MIN);
                for j in 0..m {
                    let (p, r) = (q[j], q[(j + 1) % m]);
                    if t < p.1.min(r.1) - EPS || t > p.1.max(r.1) + EPS {
                        continue;
                    }
                    if (r.1 - p.1).abs() < EPS {
                        lo = lo.min(p.0.min(r.0));
                        hi = hi.max(p.0.max(r.0));
                    } else {
                        let x = p.0 + (r.0 - p.0) * ((t - p.1) / (r.1 - p.1)).clamp(0.0, 1.0);
                        lo = lo.min(x);
                        hi = hi.max(x);
                    }
                }
                (lo, hi)
            };
            let (l0, r0) = span(0.0);
            if r0 - l0 < 1e-6 {
                continue;
            }
            let width = |t: f64| -> f64 {
                let (lo, hi) = span(t);
                hi.min(r0) - lo.max(l0)
            };
            let mut ts: Vec<f64> = q.iter().map(|p| p.1.max(0.0)).collect();
            ts.sort_by(|x, y| x.partial_cmp(y).unwrap());
            ts.dedup_by(|x, y| (*x - *y).abs() < EPS);
            for w in ts.windows(2) {
                let (ta, tb) = (w[0], w[1]);
                let ((la, ra), (lb, rb)) = (span(ta), span(tb));
                let mut knots = vec![ta, tb];
                for (xa, xb, x0) in [(la, lb, l0), (ra, rb, r0)] {
                    if (xa - x0) * (xb - x0) < 0.0 {
                        knots.push(ta + (x0 - xa) / (xb - xa) * (tb - ta));
                    }
                }
                knots.sort_by(|x, y| x.partial_cmp(y).unwrap());
                for k in knots.windows(2) {
                    let (x, y) = (k[0], k[1]);
                    if y - x < EPS {
                        continue;
                    }
                    // width is linear on x..y, so t * width(t) is a parabola
                    let (wx, wy) = (width(x), width(y));
                    let slope = (wy - wx) / (y - x);
                    let mut ends = vec![x, y];
                    if slope < 0.0 {
                        let t = (slope * x - wx) / (2.0 * slope);
                        if t > x && t < y {
                            ends.push(t);
                        }
                    }
                    for t in ends {
                        let (lo, hi) = span(t);
                        let (s0, s1) = (lo.max(l0), hi.min(r0));
                        let area = t * (s1 - s0);
                        if s1 - s0 > 1e-6 && t > 1e-6 && best.as_ref().map_or(true, |c| area > c.area + 1e-12) {
                            best = Some(Cand { area, a, d, s0, s1, t1: t });
                        }
                    }
                }
            }
            out.extend(best);
        }
        out
    }

    /// Keeps the part of the convex polygon where `n . p >= c`.
    fn clip_half(poly: &[P2], n: P2, c: f64) -> Vec<P2> {
        let m = poly.len();
        let mut out = Vec::new();
        for i in 0..m {
            let (p, q) = (poly[i], poly[(i + 1) % m]);
            let (dp, dq) = (n.0 * p.0 + n.1 * p.1 - c, n.0 * q.0 + n.1 * q.1 - c);
            if dp >= 0.0 {
                out.push(p);
            }
            if (dp >= 0.0) != (dq >= 0.0) {
                let k = dp / (dp - dq);
                out.push((p.0 + (q.0 - p.0) * k, p.1 + (q.1 - p.1) * k));
            }
        }
        out
    }

    /// What is left of the convex polygon `poly` once the convex rectangle `b` is cut out: up to four convex pieces
    /// (the strips at its left and right sides, then above and below it), none smaller than `min_area`.
    fn subtract_box(poly: &[P2], b: &BoxPoly, min_area: f64) -> Vec<Vec<P2>> {
        let mut out = Vec::new();
        let mut cur = poly.to_vec();
        // box_poly edges: 0 bottom, 1 right, 2 top, 3 left
        for i in [3usize, 1, 2, 0] {
            let (p, q) = (b[i], b[(i + 1) % 4]);
            let n = (-(q.1 - p.1), q.0 - p.0);
            let c = n.0 * p.0 + n.1 * p.1;
            let outside = simplify(clip_half(&cur, (-n.0, -n.1), -c));
            if outside.len() >= 3 && poly_area(&outside).abs() >= min_area {
                out.push(outside);
            }
            cur = clip_half(&cur, n, c);
            if cur.len() < 3 {
                break;
            }
        }
        out
    }

    /// What `cover_search` found for a face.
    struct Search {
        /// rectangles plus triangles covering the face exactly (empty if none)
        exact: Vec<Shape>,
        /// only rectangles, all inside the face, as many as it took to stop gaining much
        rects: Vec<Fit>,
        /// those same rectangles plus triangles for everything they leave open
        full: Vec<Shape>,
    }

    /// Covers a planar face with rectangles that all lie inside it, at whatever angles the face's own edges give.
    ///
    /// The face is cut into convex pieces (`convex_pieces`). Each round, every edge of every piece (and of every
    /// part of the face still uncovered) offers its biggest inscribed rectangle (`edge_rects`); the one that covers
    /// the most still-uncovered area is taken. Rectangles may overlap each other, so a rectangle at another angle
    /// can reach into the corner a previous one left open. After each round the uncovered rest is covered
    /// with `build_cover` (a rectangle where one fits, triangles for the remainder). Of all those covers the best is
    /// kept: first the one whose boxes overlap least (below `OVERLAP_OK` of the face counts as none; overlap between
    /// two rectangles is not counted), then the one with the fewest triangles, then the fewest controls.
    fn cover_search(v: &[V3], p: &Planar, group: &[usize]) -> Option<Search> {
        const MAX_RECTS: usize = 8;
        const MIN_GAIN: f64 = 0.01;
        const SLIVER: f64 = 0.001;
        const OVERLAP_OK: f64 = 0.002;
        let fr = frame_of(v, p, group);
        let pieces = convex_pieces(v, p, group, &fr);
        let face: f64 = pieces.iter().map(|q| poly_area(q)).sum();
        if face < 1e-9 {
            return None;
        }
        let mut open: Vec<Vec<P2>> = pieces.clone();
        let mut rects: Vec<(Fit, BoxPoly)> = Vec::new();
        let key = |c: &Cover| -> (f64, usize, usize) {
            let r = c.overlap / face;
            (if r > OVERLAP_OK { r } else { 0.0 }, c.tris, c.shapes.len())
        };
        let mut best: Option<Cover> = None;
        let mut full: Vec<Shape>;
        loop {
            let c = build_cover(&fr, &rects, &open);
            full = c.shapes.clone();
            let better = best.as_ref().map_or(true, |b| {
                let (x, y) = (key(&c), key(b));
                x.0 < y.0 - 1e-12 || ((x.0 - y.0).abs() <= 1e-12 && (x.1, x.2) < (y.1, y.2))
            });
            if better {
                best = Some(c);
            }
            if rects.len() >= MAX_RECTS {
                break;
            }
            let mut pick: Option<(f64, Cand, BoxPoly)> = None;
            for poly in pieces.iter().chain(open.iter()) {
                for c in edge_rects(poly) {
                    let bx = box_poly(c.a, c.d, c.s0, c.s1, 0.0, c.t1);
                    let gain: f64 = open.iter().map(|o| overlap_area(&bx, o)).sum();
                    if gain > pick.as_ref().map_or(MIN_GAIN * face, |b| b.0 + 1e-12) {
                        pick = Some((gain, c, bx));
                    }
                }
            }
            let Some((_, c, bx)) = pick else { break };
            open = open.iter().flat_map(|o| subtract_box(o, &bx, SLIVER * face)).collect();
            rects.push((cand_fit(&fr, &c), bx));
        }
        if rects.is_empty() {
            return None;
        }
        Some(Search { exact: best.map_or(Vec::new(), |c| c.shapes), rects: rects.into_iter().map(|r| r.0).collect(), full })
    }

    /// Euler angles (x, y, z) of a row-major 3x3 matrix, in the addon's Rz*Ry*Rx convention.
    fn euler(m: [f64; 9]) -> (f64, f64, f64) {
        use std::f64::consts::FRAC_PI_2;
        if m[6].abs() < 0.999999 {
            (m[7].atan2(m[8]), -m[6].clamp(-1.0, 1.0).asin(), m[3].atan2(m[0]))
        } else if m[6] < 0.0 {
            (m[1].atan2(m[2]), FRAC_PI_2, 0.0)
        } else {
            ((-m[1]).atan2(-m[2]), -FRAC_PI_2, 0.0)
        }
    }

    fn face_rotation(r: V3, u: V3) -> (f64, f64, f64) {
        let c1 = neg(r);
        let c3 = cross(c1, u);
        euler([c1[0], u[0], c3[0], c1[1], u[1], c3[1], c1[2], u[2], c3[2]])
    }

    struct RectOut {
        w: f64,
        h: f64,
        ctr: V3,
        rot: (f64, f64, f64),
        fill: f64,
        /// for a triangle: its corners as fractions (along the rectangle's right axis, along its up axis)
        tri: Option<[P2; 3]>,
    }

    /// Rectangles of one model (model space, metres) and the bounding radius around the model origin.
    fn build_model(verts: &[V3], tris: &[[usize; 3]]) -> (Vec<RectOut>, f64) {
        build_model_with(verts, tris, EXACT_TRIANGLES)
    }

    fn build_model_with(verts: &[V3], tris: &[[usize; 3]], triangles: bool) -> (Vec<RectOut>, f64) {
        let p = planar_faces(verts, tris);
        let mut out = Vec::new();
        let mut rad: f64 = 0.0;
        for g in &p.groups {
            for sh in split_face(verts, &p, g, triangles) {
                let (f, tri) = match sh {
                    Shape::Rect(f) => (f, None),
                    Shape::Tri(t) => (t.fit, Some(t.pts)),
                };
                let (mut r, mut u, mut w, mut h) = (f.e1, f.e2, f.w, f.h);
                let mut tp = tri;
                if f.e1[1].abs() > f.e2[1].abs() {
                    // keep "up" the most vertical axis
                    r = f.e2;
                    u = f.e1;
                    w = f.h;
                    h = f.w;
                    tp = tp.map(|t| t.map(|(a, b)| (b, a)));
                }
                if u[1] < 0.0 {
                    u = neg(u);
                    r = neg(r);
                    tp = tp.map(|t| t.map(|(a, b)| (1.0 - a, 1.0 - b)));
                }
                let rot = face_rotation(r, u);
                for sr in [-0.5, 0.5] {
                    for su in [-0.5, 0.5] {
                        let q = [
                            f.ctr[0] + r[0] * w * sr + u[0] * h * su,
                            f.ctr[1] + r[1] * w * sr + u[1] * h * su,
                            f.ctr[2] + r[2] * w * sr + u[2] * h * su,
                        ];
                        rad = rad.max(len(q));
                    }
                }
                out.push(RectOut { w, h, ctr: f.ctr, rot, fill: f.fill, tri: tp });
            }
        }
        (out, rad)
    }

    fn lua_str(s: &str) -> String {
        format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
    }

    /// Numbers as text, `per` to a line.
    fn wrap(nums: &[i64], per: usize) -> String {
        nums.chunks(per)
            .map(|c| c.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(","))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn r(v: f64) -> i64 {
        v.round_ties_even() as i64
    }

    /// One wall model: its slot number (1-based, as referenced by placements), game model id and wall-only mesh.
    pub struct WallModel<'a> {
        pub slot: u32,
        pub id: u32,
        /// first mesh name of the model (may be empty)
        pub name: &'a str,
        /// blocks line of sight / camera only
        pub los: bool,
        pub verts: &'a [[f64; 3]],
        pub tris: &'a [[usize; 3]],
    }

    /// One wall placement. `pos` in cm, `rot` in rad * 1e4 (the Worlds_NN.lua units).
    pub struct Placement {
        pub zone: u32,
        pub world: u32,
        pub slot: u32,
        pub pos: [i64; 3],
        pub rot: [i64; 3],
    }

    pub struct Summary {
        pub models: usize,
        pub rects: usize,
        /// how many of `rects` are triangles
        pub tris: usize,
        pub worlds: usize,
        pub placements: usize,
        pub shards: usize,
    }

    /// Writes `Models.lua`, `Worlds_NN.lua` and `Meta.lua` into `dir`. `placements` must already be de-duplicated
    /// and in the order they should appear. `world_names` maps world id -> display name.
    pub fn write_all(
        dir: &Path,
        models: &[WallModel],
        placements: &[Placement],
        world_names: &BTreeMap<u32, String>,
        // worlds that have no walls but other data (water borders): world id -> zone id
        extra_worlds: &BTreeMap<u32, u32>,
    ) -> Result<Summary, String> {
        fs::create_dir_all(dir).map_err(|e| format!("failed to create '{}': {}", dir.display(), e))?;
        let write = |name: &str, text: String| {
            let path = dir.join(name);
            fs::write(&path, text).map_err(|e| format!("failed to write {}: {}", path.display(), e))
        };

        // Models.lua
        let mut s = String::from(
            "-- generated by land_export --invisible-walls. models[i]={id=game model id, name=first mesh name, los=1 if it blocks line of sight/camera only else 0, r=bounding radius (m), n=face count,\n\
             -- s=\"w,h,cx,cy,cz,ex,ey,ez,fill\" per face (rectangle or triangle box): sizes/centre in mm, euler in rad*1e5, fill 0-100,\n\
             -- t=\"k,ru,rv,...\" (optional) per triangle: k = 0-based face index, then the three corners as (along the face's right axis, along its up axis) in 1/1000 of the box}\n\
             local M=InvisibleWalls.Data.models\n",
        );
        let mut nrects = 0;
        let mut ntris = 0;
        for m in models {
            // 3-decimal vertices, as the intermediate files used to store them
            let verts: Vec<V3> = m.verts.iter().map(|q| q.map(|x| (x * 1000.0).round() / 1000.0)).collect();
            let (rects, rad) = build_model(&verts, m.tris);
            nrects += rects.len();
            let mut nums = Vec::with_capacity(rects.len() * 9);
            let mut tnums: Vec<i64> = Vec::new();
            for (k, q) in rects.iter().enumerate() {
                if let Some(t) = &q.tri {
                    tnums.push(k as i64);
                    for c in t {
                        tnums.extend([r(c.0 * 1000.0).clamp(0, 1000), r(c.1 * 1000.0).clamp(0, 1000)]);
                    }
                    ntris += 1;
                }
                nums.extend([r(q.w * 1000.0), r(q.h * 1000.0)]);
                nums.extend(q.ctr.iter().map(|k| r(k * 1000.0)));
                nums.extend([r(q.rot.0 * 1e5), r(q.rot.1 * 1e5), r(q.rot.2 * 1e5)]);
                nums.push(r(q.fill * 100.0));
            }
            s.push_str(&format!(
                "M[{}]={{id={},name={},los={},r={:.3},n={},s=[==[\n{}]==]{}}}\n",
                m.slot,
                m.id,
                lua_str(m.name),
                if m.los { 1 } else { 0 },
                rad,
                rects.len(),
                wrap(&nums, 36),
                if tnums.is_empty() { String::new() } else { format!(",t=[==[\n{}]==]", wrap(&tnums, 35)) }
            ));
        }
        write("Models.lua", s)?;

        // Worlds_NN.lua: worlds in order of first appearance, sharded by size
        let mut by: Vec<(u32, Vec<i64>)> = Vec::new();
        let mut at: HashMap<u32, usize> = HashMap::new();
        for p in placements {
            let i = *at.entry(p.world).or_insert_with(|| {
                by.push((p.world, Vec::new()));
                by.len() - 1
            });
            let l = &mut by[i].1;
            l.push(p.slot as i64);
            l.extend(p.pos);
            l.extend(p.rot);
        }
        const HEADER: &str = "-- generated. W[worldId]=\"m,x,y,z,rx,ry,rz,...\" x,y,z in cm (raw world coords), angles rad*1e4\nlocal W=InvisibleWalls.Data.worlds\n";
        let mut shards: Vec<String> = Vec::new();
        let mut size = 0usize;
        for (w, nums) in &by {
            if shards.is_empty() || size > 350_000 {
                shards.push(HEADER.to_string());
                size = 0;
            }
            let txt = format!("W[{}]=[==[\n{}]==]\n", w, wrap(nums, 70));
            size += txt.len();
            shards.last_mut().unwrap().push_str(&txt);
        }
        // drop shards of an earlier, larger run so the folder matches the .addon file list
        if let Ok(rd) = fs::read_dir(dir) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if n.starts_with("Worlds_") && n.ends_with(".lua") {
                    let _ = fs::remove_file(e.path());
                }
            }
        }
        for (i, text) in shards.iter().enumerate() {
            write(&format!("Worlds_{:02}.lua", i + 1), text.clone())?;
        }

        // Meta.lua
        let mut z2w: BTreeMap<u32, u32> = BTreeMap::new();
        for p in placements {
            z2w.insert(p.zone, p.world);
        }
        for (w, z) in extra_worlds {
            z2w.entry(*z).or_insert(*w);
        }
        let mut meta = String::from("-- generated. zoneToWorld[zoneId]=worldId, worldNames[worldId]=name\nlocal D=InvisibleWalls.Data\n");
        meta.push_str(&format!(
            "D.zoneToWorld={{{}}}\n",
            z2w.iter().map(|(z, w)| format!("[{}]={}", z, w)).collect::<Vec<_>>().join(",")
        ));
        let worlds: BTreeSet<u32> = by.iter().map(|b| b.0).chain(extra_worlds.keys().copied()).collect();
        meta.push_str(&format!(
            "D.worldNames={{{}}}\n",
            worlds
                .iter()
                .map(|w| format!("[{}]={}", w, lua_str(world_names.get(w).map(String::as_str).unwrap_or("?"))))
                .collect::<Vec<_>>()
                .join(",")
        ));
        write("Meta.lua", meta)?;

        Ok(Summary { models: models.len(), rects: nrects, tris: ntris, worlds: by.len(), placements: placements.len(), shards: shards.len() })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const S3: f64 = 0.866_025_403_784_438_6;

        /// Controls chosen for a flat face (y = 0) given as vertices (x, z) and triangles.
        fn shapes(poly: &[(f64, f64)], tris: &[[usize; 3]]) -> Vec<Shape> {
            let v: Vec<V3> = poly.iter().map(|&(x, z)| [x, 0.0, z]).collect();
            let p = planar_faces(&v, tris);
            p.groups.iter().flat_map(|g| split_poor_fit(&v, &p, g)).collect()
        }

        /// Same, but with the exact rectangle-and-triangle cover switched on.
        fn exact_shapes(poly: &[(f64, f64)], tris: &[[usize; 3]]) -> Vec<Shape> {
            let v: Vec<V3> = poly.iter().map(|&(x, z)| [x, 0.0, z]).collect();
            let p = planar_faces(&v, tris);
            p.groups.iter().flat_map(|g| split_face(&v, &p, g, true)).collect()
        }

        fn rects_of(sh: &[Shape]) -> Vec<Fit> {
            sh.iter().filter_map(|s| if let Shape::Rect(f) = s { Some(*f) } else { None }).collect()
        }

        fn tris_of(sh: &[Shape]) -> Vec<TriFit> {
            sh.iter().filter_map(|s| if let Shape::Tri(t) = s { Some(*t) } else { None }).collect()
        }

        fn fan(n: usize) -> Vec<[usize; 3]> {
            (1..n - 1).map(|i| [0, i, i + 1]).collect()
        }

        /// Area of the face the controls cover (a rectangle counts its whole box).
        fn area(sh: &[Shape]) -> f64 {
            sh.iter()
                .map(|s| match s {
                    Shape::Rect(r) => r.w * r.h,
                    Shape::Tri(t) => {
                        let (a, b, c) = (t.pts[0], t.pts[1], t.pts[2]);
                        ((b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)).abs() / 2.0 * t.fit.w * t.fit.h
                    }
                })
                .sum()
        }

        fn corners(f: &Fit) -> Vec<(f64, f64)> {
            let mut c = Vec::new();
            for sr in [-0.5, 0.5] {
                for su in [-0.5, 0.5] {
                    c.push((f.ctr[0] + f.e1[0] * f.w * sr + f.e2[0] * f.h * su, f.ctr[2] + f.e1[2] * f.w * sr + f.e2[2] * f.h * su));
                }
            }
            c
        }

        /// The triangle's three corners in the face's own (x, z) coordinates.
        fn tri_corners(t: &TriFit) -> Vec<(f64, f64)> {
            let f = &t.fit;
            t.pts
                .iter()
                .map(|&(a, b)| (f.ctr[0] + f.e1[0] * f.w * (a - 0.5) + f.e2[0] * f.h * (b - 0.5), f.ctr[2] + f.e1[2] * f.w * (a - 0.5) + f.e2[2] * f.h * (b - 0.5)))
                .collect()
        }

        fn inside_convex(ccw: &[(f64, f64)], p: (f64, f64)) -> bool {
            (0..ccw.len()).all(|i| {
                let (a, b) = (ccw[i], ccw[(i + 1) % ccw.len()]);
                (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0) >= -1e-6
            })
        }

        /// Total area where the boxes of two controls overlap, for pairs that include a triangle (the transparent part
        /// of its box is what hides things; two rectangles may overlap).
        fn box_overlap(sh: &[Shape]) -> f64 {
            let boxes: Vec<Vec<(f64, f64)>> = sh
                .iter()
                .map(|s| {
                    let fit = match s {
                        Shape::Rect(r) => *r,
                        Shape::Tri(t) => t.fit,
                    };
                    let c = corners(&fit);
                    let mut p = vec![c[0], c[2], c[3], c[1]];
                    if poly_area(&p) < 0.0 {
                        p.reverse();
                    }
                    p
                })
                .collect();
            let mut ov = 0.0;
            let is_tri: Vec<bool> = sh.iter().map(|s| matches!(s, Shape::Tri(_))).collect();
            for i in 0..boxes.len() {
                for j in i + 1..boxes.len() {
                    if is_tri[i] || is_tri[j] {
                        ov += overlap_area(&boxes[i], &boxes[j]);
                    }
                }
            }
            ov
        }

        /// Share of the (convex, counter-clockwise) face that the controls' union covers, by sampling a fine grid.
        fn covered(sh: &[Shape], poly: &[(f64, f64)]) -> f64 {
            let (x0, x1) = (poly.iter().map(|p| p.0).fold(f64::MAX, f64::min), poly.iter().map(|p| p.0).fold(f64::MIN, f64::max));
            let (z0, z1) = (poly.iter().map(|p| p.1).fold(f64::MAX, f64::min), poly.iter().map(|p| p.1).fold(f64::MIN, f64::max));
            let n = 300;
            let (mut inside, mut hit) = (0, 0);
            for i in 0..n {
                for j in 0..n {
                    let p = (x0 + (x1 - x0) * (i as f64 + 0.5) / n as f64, z0 + (z1 - z0) * (j as f64 + 0.5) / n as f64);
                    if !inside_convex(poly, p) {
                        continue;
                    }
                    inside += 1;
                    let in_shape = sh.iter().any(|s| match s {
                        Shape::Rect(f) => {
                            let (dx, dz) = (p.0 - f.ctr[0], p.1 - f.ctr[2]);
                            let (u, v) = (dx * f.e1[0] + dz * f.e1[2], dx * f.e2[0] + dz * f.e2[2]);
                            u.abs() <= f.w / 2.0 && v.abs() <= f.h / 2.0
                        }
                        Shape::Tri(t) => {
                            let mut c = tri_corners(t);
                            if poly_area(&c) < 0.0 {
                                c.reverse();
                            }
                            inside_convex(&c, p)
                        }
                    });
                    hit += in_shape as usize;
                }
            }
            hit as f64 / inside as f64
        }

        fn all_inside(sh: &[Shape], poly: &[(f64, f64)]) -> bool {
            sh.iter().all(|s| match s {
                Shape::Rect(r) => corners(r).iter().all(|&c| inside_convex(poly, c)),
                Shape::Tri(t) => tri_corners(t).iter().all(|&c| inside_convex(poly, c)),
            })
        }

        #[test]
        fn rectangle_stays_one_rectangle() {
            let poly = [(0.0, 0.0), (4.0, 0.0), (4.0, 1.0), (0.0, 1.0)];
            let f = shapes(&poly, &fan(4));
            assert_eq!(f.len(), 1);
            assert_eq!(rects_of(&f).len(), 1);
            assert!((area(&f) - 4.0).abs() < 1e-6);
        }

        #[test]
        fn l_shape_becomes_two_exact_rectangles() {
            // 3x1 bar with a 1x2 arm on top of its left end
            let poly = [(0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0)];
            let tris = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]];
            let f = shapes(&poly, &tris);
            assert_eq!(f.len(), 2, "{} shapes", f.len());
            assert_eq!(rects_of(&f).len(), 2);
            assert!((area(&f) - 5.0).abs() < 1e-6, "area {}", area(&f));
            assert!(rects_of(&f).iter().all(|r| r.fill > 0.999));
        }

        #[test]
        fn hexagon_is_three_overlapping_rectangles_at_three_angles() {
            let poly = [(0.0, 0.0), (1.0, 0.0), (1.5, S3), (1.0, 2.0 * S3), (0.0, 2.0 * S3), (-0.5, S3)];
            let f = exact_shapes(&poly, &fan(6));
            assert_eq!((rects_of(&f).len(), tris_of(&f).len()), (3, 0), "{} shapes", f.len());
            assert!(covered(&f, &poly) > 0.999, "cover {}", covered(&f, &poly));
            assert!(all_inside(&f, &poly));
            let mut angles: Vec<i64> = rects_of(&f).iter().map(|r| (r.e1[2].atan2(r.e1[0]).to_degrees().rem_euclid(90.0) * 10.0).round() as i64).collect();
            angles.sort();
            angles.dedup();
            assert_eq!(angles.len(), 3, "angles {:?}", angles);
        }

        #[test]
        fn double_sided_triangles_do_not_change_the_result() {
            let poly = [(0.0, 0.0), (1.0, 0.0), (1.5, S3), (1.0, 2.0 * S3), (0.0, 2.0 * S3), (-0.5, S3)];
            let mut tris = fan(6);
            tris.extend(fan(6).iter().map(|t| [t[0], t[2], t[1]]));
            assert!((area(&exact_shapes(&poly, &tris)) - area(&exact_shapes(&poly, &fan(6)))).abs() < 1e-9);
        }

        #[test]
        fn rotated_trapezoid_is_covered_exactly_without_overlap() {
            // trapezoid, long base on a 30 degree line
            let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
            let base = [(0.0, 0.0), (4.0, 0.0), (3.0, 1.0), (1.0, 1.0)];
            let poly: Vec<(f64, f64)> = base.iter().map(|&(x, z)| (x * c - z * s, x * s + z * c)).collect();
            let f = exact_shapes(&poly, &fan(4));
            assert!((area(&f) - 3.0).abs() < 1e-6, "area {}", area(&f));
            assert!(box_overlap(&f) < 1e-9, "overlap {}", box_overlap(&f));
            assert!(all_inside(&f, &poly));
        }

        #[test]
        fn pentagon_is_covered_and_its_boxes_do_not_overlap() {
            let poly = [(0.0, 0.0), (2.0, 0.0), (3.0, 1.5), (1.0, 3.0), (-1.0, 1.5)];
            let f = exact_shapes(&poly, &fan(5));
            assert!(covered(&f, &poly) > 0.995, "cover {}", covered(&f, &poly));
            assert!(box_overlap(&f) < 1e-9, "overlap {}", box_overlap(&f));
            assert!(!rects_of(&f).is_empty(), "built from rectangles where it can");
            assert!(all_inside(&f, &poly));
        }

        #[test]
        fn chamfered_rectangle_is_covered_by_rectangles() {
            // 4 x 2 rectangle with one corner cut off
            let poly = [(0.0, 0.0), (4.0, 0.0), (4.0, 1.0), (3.0, 2.0), (0.0, 2.0)];
            let f = exact_shapes(&poly, &fan(5));
            assert!(rects_of(&f).len() >= 2 && covered(&f, &poly) > 0.999, "{} shapes, cover {}", f.len(), covered(&f, &poly));
            assert!(box_overlap(&f) < 1e-9 && all_inside(&f, &poly));
        }

        #[test]
        fn rectangles_may_overlap_each_other_but_triangles_stay_clear() {
            // two rectangles overlapping in a cross, plus a corner triangle hanging off one of them: the cross is a
            // concave face, and a triangle's box must not cover either rectangle
            let a = place_test_rects();
            assert!(a.0 > 0.0, "the two rectangles do overlap");
            assert!(a.1 < 1e-9, "triangle overlap {}", a.1);
        }

        /// (overlap between the two rectangles, overlap involving the triangle) for a hand-built cover.
        fn place_test_rects() -> (f64, f64) {
            let fr = Frame { c: [0.0; 3], e1: [1.0, 0.0, 0.0], e2: [0.0, 0.0, 1.0], area: 0.0, verts: vec![] };
            let r1 = box_poly((0.0, 0.0), (1.0, 0.0), 0.0, 4.0, 0.0, 2.0);
            let r2 = box_poly((0.0, 0.0), (1.0, 0.0), 1.0, 3.0, -1.0, 3.0);
            let rr = overlap_area(&r1, &r2);
            let placed: Vec<Placed> = vec![(r1, false), (r2, false)];
            // right triangle on top of r2, to the right of it: box stays clear of both rectangles
            let (_, _, ov) = place_triangle(&fr, [(3.0, 3.0), (4.0, 3.0), (3.0, 2.0)], &placed).unwrap();
            (rr, ov)
        }

        #[test]
        fn quad_split_along_its_diagonal_does_not_overlap() {
            // the two triangles have boxes on the shared diagonal, on opposite sides of it
            let poly = [(0.0, 0.0), (5.0, 1.0), (4.0, 4.0), (-1.0, 2.0)];
            let f = exact_shapes(&poly, &fan(4));
            assert!((area(&f) - 14.0).abs() < 1e-6, "area {}", area(&f));
            assert!(box_overlap(&f) < 1e-9, "overlap {}", box_overlap(&f));
        }

        #[test]
        fn octagon_has_no_triangle_overlap_and_stays_inside() {
            // four rectangles at two angles cover it exactly
            let poly: Vec<(f64, f64)> = (0..8).map(|i| ((i as f64 * std::f64::consts::FRAC_PI_4).cos(), (i as f64 * std::f64::consts::FRAC_PI_4).sin())).collect();
            let f = shapes(&poly, &fan(8));
            assert!(f.len() >= 3 && f.len() <= MAX_EXACT, "{} shapes", f.len());
            assert!(box_overlap(&f) < 1e-9, "overlap {}", box_overlap(&f));
            assert!(all_inside(&f, &poly) && covered(&f, &poly) > 0.999, "cover {}", covered(&f, &poly));
        }

        #[test]
        fn many_sided_face_keeps_its_rectangles_and_the_biggest_triangles() {
            // 24-gon: an exact cover would need far more than MAX_EXACT controls
            let poly: Vec<(f64, f64)> = (0..24).map(|i| ((i as f64 * std::f64::consts::TAU / 24.0).cos(), (i as f64 * std::f64::consts::TAU / 24.0).sin())).collect();
            let f = shapes(&poly, &fan(24));
            assert!(f.len() <= MAX_EXACT && !rects_of(&f).is_empty() && !tris_of(&f).is_empty(), "{} shapes", f.len());
            assert!(covered(&f, &poly) > 0.93, "cover {}", covered(&f, &poly));
            assert!(all_inside(&f, &poly));
            // without triangles the rectangles alone still lie inside
            let v: Vec<V3> = poly.iter().map(|&(x, z)| [x, 0.0, z]).collect();
            let p = planar_faces(&v, &fan(24));
            let r: Vec<Shape> = p.groups.iter().flat_map(|g| split_face(&v, &p, g, false)).collect();
            assert!(tris_of(&r).is_empty() && all_inside(&r, &poly) && covered(&r, &poly) > 0.85);
        }

        /// Whatever the face, no control may stick out past it.
        #[test]
        fn nothing_overhangs_the_face() {
            let ngon = |n: usize| -> Vec<(f64, f64)> { (0..n).map(|i| ((i as f64 * std::f64::consts::TAU / n as f64).cos(), (i as f64 * std::f64::consts::TAU / n as f64).sin())).collect() };
            let hexagon = vec![(0.0, 0.0), (1.0, 0.0), (1.5, S3), (1.0, 2.0 * S3), (0.0, 2.0 * S3), (-0.5, S3)];
            let cases: Vec<Vec<(f64, f64)>> = vec![
                hexagon,
                ngon(5),
                ngon(8),
                ngon(16),
                ngon(24),
                vec![(0.0, 0.0), (4.0, 0.0), (3.0, 1.0), (1.0, 1.0)],
                vec![(0.0, 0.0), (4.0, 0.0), (0.0, 3.0)],
                vec![(0.0, 0.0), (4.0, 0.0), (4.0, 1.0), (3.0, 2.0), (0.0, 2.0)],
            ];
            for poly in cases {
                let f = shapes(&poly, &fan(poly.len()));
                assert!(all_inside(&f, &poly), "{}-gon overhangs", poly.len());
                assert!(covered(&f, &poly) > 0.93, "{}-gon covered {}", poly.len(), covered(&f, &poly));
            }
        }

        #[test]
        fn triangle_box_has_one_side_on_the_longest_edge() {
            // right triangle, legs 3 and 4 along x / z: hypotenuse 5 is the box side, height 2.4
            let poly = [(0.0, 0.0), (4.0, 0.0), (0.0, 3.0)];
            let f = exact_shapes(&poly, &[[0, 1, 2]]);
            let t = tris_of(&f);
            assert_eq!(t.len(), 1);
            let (w, h) = (t[0].fit.w, t[0].fit.h);
            assert!((w - 5.0).abs() < 1e-6 && (h - 2.4).abs() < 1e-6, "{} x {}", w, h);
            assert!(t[0].pts.iter().all(|&(a, b)| (0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b)));
            // two corners on the base row
            assert_eq!(t[0].pts.iter().filter(|p| p.1.abs() < 1e-9).count(), 2);
        }

        #[test]
        fn box_gives_one_rectangle_per_side() {
            let v: Vec<V3> = (0..8).map(|i| [(i & 1) as f64 * 2.0, ((i >> 1) & 1) as f64 * 3.0, ((i >> 2) & 1) as f64]).collect();
            let quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
            let tris: Vec<[usize; 3]> = quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect();
            let (rects, _) = build_model(&v, &tris);
            assert_eq!(rects.len(), 6);
            assert!(rects.iter().all(|r| r.fill > 0.999 && r.tri.is_none()));
        }

        /// The addon's rotation: Rz * Ry * Rx, row-major (same as `rotMatrix` in Main.lua).
        fn rot_matrix(x: f64, y: f64, z: f64) -> [f64; 9] {
            let (cr, sr, cp, sp, cy, sy) = (x.cos(), x.sin(), y.cos(), y.sin(), z.cos(), z.sin());
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, -sp, cp * sr, cp * cr]
        }

        /// Whatever axes `build_model` picks, the stored corner fractions must put the triangle back exactly where
        /// the mesh had it (this is what the addon does with the rotation and the fractions).
        #[test]
        fn stored_triangle_corners_reproduce_the_mesh() {
            let cases: [[V3; 3]; 4] = [
                [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [1.0, 3.0, 0.0]],       // upright, in the xy plane
                [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 2.0, 1.0]],       // upright, in the zy plane
                [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.5, 0.0, 4.0]],       // flat on the ground
                [[1.0, 1.0, 1.0], [4.0, 2.0, -1.0], [2.0, 5.0, 3.0]],      // tilted
            ];
            for tri in cases {
                let (rects, _) = build_model_with(&tri, &[[0, 1, 2]], true);
                assert_eq!(rects.len(), 1);
                let q = &rects[0];
                let pts = q.tri.expect("triangle");
                let m = rot_matrix(q.rot.0, q.rot.1, q.rot.2);
                let r = [-m[0], -m[3], -m[6]]; // control x axis is -right
                let u = [m[1], m[4], m[7]];
                let mut got: Vec<V3> = pts
                    .iter()
                    .map(|&(a, b)| [0, 1, 2].map(|k| q.ctr[k] + r[k] * q.w * (a - 0.5) + u[k] * q.h * (b - 0.5)))
                    .collect();
                for want in tri {
                    let i = got.iter().position(|g| len(sub(*g, want)) < 1e-6).unwrap_or_else(|| panic!("corner {:?} missing in {:?}", want, got));
                    got.remove(i);
                }
            }
        }
    }
}

mod water_borders {
    //! Borders between touching water bodies of different layer id, for the addon to draw.
    //!
    //! Input is the same data `--scene` exports: per body a layer id, a surface height and rectangles
    //! `[x0, z0, x1, z1]` in grid units (half-open: the rectangle covers cells x0..x1, z0..z1). Where a rectangle of
    //! one body ends exactly on a grid line on which a rectangle of another body (different id) starts, the shared
    //! stretch of that line is a border.
    //!
    //! Algorithm (nothing is ever rasterised, cost is O(n log n + borders)):
    //!   1. Sweep: rectangle edges are bucketed per grid line (`ends[line]`: rectangles that stop there, `starts[line]`:
    //!      rectangles that begin there). On each shared line both lists are sorted and intersected with a two-pointer
    //!      pass, giving the overlapping stretches. Done for lines of constant x and of constant z.
    //!   2. Group by body pair, sort, and merge stretches on the same line that touch or overlap (a long coast made
    //!      of many small rectangles becomes one segment). A pair is kept only if its borders add up to at least
    //!      `MIN_BORDER_EDGES` grid-cell edges (total border length in cells); shorter contacts are dropped as noise.
    //!   3. Chain: segments of one pair meet end to end, and because collinear ones were merged, each meeting point
    //!      joins one x-running and one z-running segment. So the segments decompose into simple polylines whose legs
    //!      alternate between the two axes. A polyline is stored as a start point plus ONE signed length per leg; the
    //!      axis of every leg after the first is implied. A staircase coast costs 1 number per step instead of 3-4.
    //!   4. Starts are sorted and delta-coded, body pairs are stored once in a table (ids and heights are not
    //!      repeated per segment).
    //!
    //! Lua format (`WaterBorders_NN.lua`), per world:
    //!   B[world] = { cell = grid cell size in cm,
    //!                pairs = "idA,yA,lavaA,idB,yB,lavaB, ..."   (6 numbers per pair, y in cm, lava 0/1),
    //!                paths = { [==[ ...numbers... ]==], ... } } (paths[i] belongs to pair i)
    //!   Decode paths[i]: px,pz = 0,0; repeat { px += n1; pz += n2; k = n3; legs = k // 2; axis = k % 2
    //!   (0 = first leg runs along x, 1 = along z); x,z = px,pz; then for each of the `legs` numbers d:
    //!   move by d along `axis` (draw the line), flip axis. } Multiply grid coordinates by `cell` for cm.
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;

    /// A pair of water bodies is only stored when the border between them is at least this many cell edges long in total.
    pub const MIN_BORDER_EDGES: i64 = 20;

    pub struct Body {
        pub id: i64,
        /// surface height in cm
        pub y_cm: i64,
        pub lava: bool,
        pub rects: Vec<[i64; 4]>,
    }

    /// (layer id, height cm, lava)
    pub type Key = (i64, i64, bool);

    /// A border stretch. axis 0: the line has constant x and runs along z; axis 1: constant z, runs along x.
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
    pub struct Seg {
        pub axis: u8,
        pub line: i64,
        pub lo: i64,
        pub hi: i64,
    }

    impl Seg {
        fn ends(&self) -> ((i64, i64), (i64, i64)) {
            if self.axis == 0 { ((self.line, self.lo), (self.line, self.hi)) } else { ((self.lo, self.line), (self.hi, self.line)) }
        }
    }

    pub struct PairBorders {
        pub a: Key,
        pub b: Key,
        pub segs: Vec<Seg>,
        /// delta-coded polylines, see the module docs
        pub path: Vec<i64>,
    }

    pub struct WorldBorders {
        pub cell_cm: i64,
        pub pairs: Vec<PairBorders>,
    }

    fn contacts(bodies: &[Body]) -> BTreeMap<(usize, usize), Vec<Seg>> {
        type Edges = BTreeMap<i64, Vec<(i64, i64, usize)>>;
        let mut ends: [Edges; 2] = Default::default();
        let mut starts: [Edges; 2] = Default::default();
        for (bi, b) in bodies.iter().enumerate() {
            for &[x0, z0, x1, z1] in &b.rects {
                if x1 <= x0 || z1 <= z0 {
                    continue;
                }
                ends[0].entry(x1).or_default().push((z0, z1, bi));
                starts[0].entry(x0).or_default().push((z0, z1, bi));
                ends[1].entry(z1).or_default().push((x0, x1, bi));
                starts[1].entry(z0).or_default().push((x0, x1, bi));
            }
        }
        let mut out: BTreeMap<(usize, usize), Vec<Seg>> = BTreeMap::new();
        for axis in 0..2usize {
            for (&line, e) in ends[axis].iter_mut() {
                let Some(s) = starts[axis].get_mut(&line) else { continue };
                e.sort_unstable();
                s.sort_unstable();
                let (mut i, mut j) = (0, 0);
                while i < e.len() && j < s.len() {
                    let (lo, hi) = (e[i].0.max(s[j].0), e[i].1.min(s[j].1));
                    let (ba, bb) = (e[i].2, s[j].2);
                    if hi > lo && bodies[ba].id != bodies[bb].id {
                        let ka = (bodies[ba].id, bodies[ba].y_cm, bodies[ba].lava);
                        let kb = (bodies[bb].id, bodies[bb].y_cm, bodies[bb].lava);
                        let key = if ka <= kb { (ba, bb) } else { (bb, ba) };
                        out.entry(key).or_default().push(Seg { axis: axis as u8, line, lo, hi });
                    }
                    if e[i].1 < s[j].1 { i += 1 } else { j += 1 }
                }
            }
        }
        out
    }

    /// Sorts and merges stretches on the same line that touch or overlap.
    fn merge(mut v: Vec<Seg>) -> Vec<Seg> {
        v.sort_unstable();
        let mut out: Vec<Seg> = Vec::new();
        for s in v {
            match out.last_mut() {
                Some(l) if l.axis == s.axis && l.line == s.line && s.lo <= l.hi => l.hi = l.hi.max(s.hi),
                _ => out.push(s),
            }
        }
        out
    }

    /// Splits merged segments into polylines and encodes them (module docs, step 3 and 4).
    fn encode(segs: &[Seg]) -> Vec<i64> {
        let mut at: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        for (i, s) in segs.iter().enumerate() {
            let (p, q) = s.ends();
            at.entry(p).or_default().push(i);
            at.entry(q).or_default().push(i);
        }
        let mut seen = vec![false; segs.len()];
        // (start, first axis, legs)
        let mut chains: Vec<((i64, i64), u8, Vec<i64>)> = Vec::new();
        let mut walk = |start: (i64, i64), first: usize, seen: &mut Vec<bool>| {
            let (mut node, mut cur) = (start, first);
            let mut legs = Vec::new();
            loop {
                seen[cur] = true;
                let (p, q) = segs[cur].ends();
                let to = if p == node { q } else { p };
                legs.push((to.0 - node.0) + (to.1 - node.1));
                node = to;
                match at[&node].iter().copied().find(|&t| !seen[t] && segs[t].axis != segs[cur].axis) {
                    Some(t) => cur = t,
                    None => break,
                }
            }
            chains.push((start, segs[first].axis ^ 1, legs));
        };
        // open polylines first (they begin at a node used by one segment), then whatever is left are closed loops
        for (&node, l) in &at {
            if l.len() == 1 && !seen[l[0]] {
                walk(node, l[0], &mut seen);
            }
        }
        for i in 0..segs.len() {
            if !seen[i] {
                walk(segs[i].ends().0, i, &mut seen);
            }
        }
        chains.sort();
        let mut out = Vec::new();
        let mut prev = (0i64, 0i64);
        for (start, axis, legs) in chains {
            out.extend([start.0 - prev.0, start.1 - prev.1, legs.len() as i64 * 2 + axis as i64]);
            out.extend(legs);
            prev = start;
        }
        out
    }

    /// Borders between touching bodies of different id; pairs with fewer than `min_edges` cell edges in total are left out.
    pub fn compute(bodies: &[Body], min_edges: i64) -> Vec<PairBorders> {
        contacts(bodies)
            .into_iter()
            .filter_map(|((a, b), v)| {
                let segs = merge(v);
                if segs.iter().map(|s| s.hi - s.lo).sum::<i64>() < min_edges {
                    return None;
                }
                let path = encode(&segs);
                let k = |i: usize| (bodies[i].id, bodies[i].y_cm, bodies[i].lava);
                Some(PairBorders { a: k(a), b: k(b), segs, path })
            })
            .collect()
    }

    pub struct Summary {
        pub worlds: usize,
        pub pairs: usize,
        pub segments: usize,
        pub numbers: usize,
        pub shards: usize,
    }

    fn wrap(nums: &[i64], per: usize) -> String {
        nums.chunks(per)
            .map(|c| c.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(","))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// One row per merged segment, for checking (grid units).
    pub fn csv(worlds: &BTreeMap<u32, WorldBorders>) -> String {
        let mut s = String::from("world_id,cell_cm,id_a,y_a_cm,lava_a,id_b,y_b_cm,lava_b,axis,line,from,to\n");
        for (w, wb) in worlds {
            for p in &wb.pairs {
                for g in &p.segs {
                    s.push_str(&format!(
                        "{},{},{},{},{},{},{},{},{},{},{},{}\n",
                        w, wb.cell_cm, p.a.0, p.a.1, p.a.2 as u8, p.b.0, p.b.1, p.b.2 as u8,
                        if g.axis == 0 { "x" } else { "z" }, g.line, g.lo, g.hi
                    ));
                }
            }
        }
        s
    }

    /// Writes `WaterBorders_NN.lua` (sharded by size like `Worlds_NN.lua`) into `dir`.
    pub fn write_all(dir: &Path, worlds: &BTreeMap<u32, WorldBorders>) -> Result<Summary, String> {
        fs::create_dir_all(dir).map_err(|e| format!("failed to create '{}': {}", dir.display(), e))?;
        const HEADER: &str = "-- generated. B[worldId]={cell=cm per grid unit, pairs=\"idA,yA,lavaA,idB,yB,lavaB,...\", paths={polylines per pair}}\n\
                              -- borders between touching water bodies of different layer id; y in cm. Format: see water_borders in invisible_walls.rs\n\
                              local B=InvisibleWalls.Data.waterBorders\n";
        let mut shards: Vec<String> = Vec::new();
        let mut size = 0usize;
        let mut sum = Summary { worlds: worlds.len(), pairs: 0, segments: 0, numbers: 0, shards: 0 };
        for (w, wb) in worlds {
            let mut pairs = Vec::new();
            for p in &wb.pairs {
                for k in [p.a, p.b] {
                    pairs.extend([k.0, k.1, k.2 as i64]);
                }
                sum.segments += p.segs.len();
                sum.numbers += p.path.len();
            }
            sum.pairs += wb.pairs.len();
            let paths: Vec<String> = wb.pairs.iter().map(|p| format!("[==[\n{}]==]", wrap(&p.path, 70))).collect();
            let txt = format!("B[{}]={{cell={},pairs=[==[\n{}]==],paths={{\n{}}}}}\n", w, wb.cell_cm, wrap(&pairs, 60), paths.join(",\n"));
            if shards.is_empty() || size > 350_000 {
                shards.push(HEADER.to_string());
                size = 0;
            }
            size += txt.len();
            shards.last_mut().unwrap().push_str(&txt);
        }
        if let Ok(rd) = fs::read_dir(dir) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().to_string();
                if n.starts_with("WaterBorders_") && n.ends_with(".lua") {
                    let _ = fs::remove_file(e.path());
                }
            }
        }
        for (i, text) in shards.iter().enumerate() {
            let path = dir.join(format!("WaterBorders_{:02}.lua", i + 1));
            fs::write(&path, text).map_err(|e| format!("failed to write {}: {}", path.display(), e))?;
        }
        sum.shards = shards.len();
        Ok(sum)
    }
}

pub const DEFAULT_TEXTURE_INDEX: u32 = 1_046_383;

const INSTANCE_SIZE: usize = 96;
const OFF_ROT: usize = 16;
const OFF_POS: usize = 28;
const OFF_MODEL: usize = 68;
/// Record bytes with no known meaning. A scale or enable flag, if there is one, would be in here.
const UNKNOWN_RANGES: [(usize, usize); 4] = [(4, 16), (40, 56), (56, 68), (72, 96)];

pub struct RunArgs<'a> {
    pub texture_index: u32,
    pub cell_size: f64,
    pub out_dir: &'a Path,
    /// World id -> zone id table, normally `luts/worlds_lut.csv`.
    pub world_lut: &'a Path,
    pub zone_names: &'a HashMap<u32, String>,
    /// Terrain layer table (`terrain_layers::TERRAIN_LAYER_FILE_INDEX`, the bytes of its EsoFileData) and the surface
    /// table, i.e. the two inputs of `terrain_layers::water_bodies`. `None` = no water borders.
    pub water: Option<(&'a [u8], &'a terrain_layers::SurfaceMap)>,
}

pub const DEFAULT_WORLD_LUT: &str = "luts/worlds_lut.csv";

/// One placement file: which world, and the position offset of its cell (0 for per-world files).
struct Job {
    world: u32,
    offset: [f64; 2],
}

struct Instance {
    world: u32,
    model: u32,
    pos: [f64; 3],
    rot: [f64; 3],
    raw: [u8; INSTANCE_SIZE],
}

fn available(arch: u32) -> bool {
    arch < manifest::UNAVAILABLE_ARCHIVE_THRESHOLD
}

fn parse_instances(b: &[u8], job: &Job, out: &mut Vec<Instance>) -> Result<(), String> {
    if b.len() < 8 {
        return Err("file too short".to_string());
    }
    let count = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    if count.checked_mul(INSTANCE_SIZE).and_then(|n| n.checked_add(8)).map_or(true, |n| n > b.len()) {
        return Err(format!("instance_count {} does not fit in file", count));
    }
    for r in b[8..8 + count * INSTANCE_SIZE].chunks_exact(INSTANCE_SIZE) {
        let f = |o: usize| f32::from_le_bytes(r[o..o + 4].try_into().unwrap()) as f64;
        out.push(Instance {
            world: job.world,
            model: u32::from_le_bytes(r[OFF_MODEL..OFF_MODEL + 4].try_into().unwrap()),
            pos: [f(OFF_POS) + job.offset[0], f(OFF_POS + 4), f(OFF_POS + 8) + job.offset[1]],
            rot: [f(OFF_ROT), f(OFF_ROT + 4), f(OFF_ROT + 8)],
            raw: r.try_into().unwrap(),
        });
    }
    Ok(())
}

/// Step 1. Returns the instances and the worlds for which some placement file is missing from the result.
fn read_all_placements(archive: &Archive, cell_size: f64) -> (Vec<Instance>, BTreeSet<u32>) {
    let mut jobs: HashMap<u32, Vec<Job>> = HashMap::new();
    let mut incomplete: BTreeSet<u32> = BTreeSet::new();

    // Taken from the placement entries themselves, so worlds without terrain (interiors) are included.
    let types = [manifest::PLACEMENT_TYPE, manifest::PLACEMENT_TYPE_SECONDARY];
    for ((world, _), p) in manifest::filter_placement_manifest_all(archive.entries(), &types) {
        if available(p.arch) {
            jobs.entry(p.index).or_default().push(Job { world, offset: [0.0, 0.0] });
        } else {
            incomplete.insert(world);
        }
    }
    for e in archive.entries() {
        let unk1 = e.unknown1;
        if (unk1 >> 16) != 0x4000 || (unk1 & manifest::TYPE_MASK) != manifest::CELL_PLACEMENT_TYPE {
            continue;
        }
        let world = (unk1 >> 5) & manifest::WORLD_MASK;
        if !available(e.archive_index as u32) {
            incomplete.insert(world);
            continue;
        }
        let offset = [(e.file_index >> 16) as f64 * cell_size, (e.file_index & 0xFFFF) as f64 * cell_size];
        jobs.entry(e.index).or_default().push(Job { world, offset });
    }

    let mut wanted: Vec<u32> = jobs.keys().copied().collect();
    wanted.sort_unstable();
    println!("Reading {} placement file(s)...", wanted.len());

    let mut out = Vec::new();
    let mut done: HashSet<u32> = HashSet::new();
    archive.read_each(&wanted, |e, data| {
        done.insert(e.index);
        for job in jobs.get(&e.index).into_iter().flatten() {
            let res = match &data {
                Ok(b) => parse_instances(b, job, &mut out),
                Err(m) => Err(m.clone()),
            };
            if let Err(m) = res {
                eprintln!("  world 0x{:x}, placement entry {}: {}", job.world, e.index, m);
                incomplete.insert(job.world);
            }
        }
    });
    for (index, js) in &jobs {
        if !done.contains(index) {
            incomplete.extend(js.iter().map(|j| j.world));
        }
    }
    (out, incomplete)
}

/// (texture is in a diffuse slot, texture is referenced anywhere)
fn uses_texture(blob: &[u8], fi: u32) -> (bool, bool) {
    let referenced = model_export::texture_refs(blob).contains(&fi);
    let diffuse = match model_export::parse_materials(blob) {
        Some(mats) => mats
            .iter()
            .flat_map(|m| m.maps.iter())
            .any(|x| x.file_index == fi && x.usage.trim().eq_ignore_ascii_case("diffuse")),
        // No readable material table: the records come in (diffuse, normal, specular) triples.
        None => model_export::texture_ref_sets(blob).iter().any(|s| s.first() == Some(&fi)),
    };
    (diffuse, referenced || diffuse)
}

/// Facts about one placed model, collected while `find_models` reads it. Written to `model_meta.csv`.
struct ModelRecord {
    id: u32,
    mnf_index: u32,
    bytes: usize,
    wall_diffuse: bool,
    wall_other_slot: bool,
    /// One of the model's strings is a path containing `collision\invisible`. This is what makes it a wall.
    invisible: bool,
    /// The model refers to no texture at all (no texture records, no material maps), is readable (not compressed)
    /// and has a mesh/node name containing "CLN".
    /// Such models are treated as walls too: with nothing to draw, they are collision volumes.
    untextured: bool,
    /// Mesh/node names from the `|`-separated node paths, in file order.
    mesh_names: Vec<String>,
    /// A mesh name marks the volume as blocking line of sight / the camera only (see `LOS_ONLY_MARKERS`).
    los_only: bool,
    /// Some(true) if any Granny section is compressed (then the strings below are probably missing).
    compressed: Option<bool>,
    /// FileIndex of every texture the model refers to.
    texture_indices: BTreeSet<u32>,
    /// (usage, FileIndex) of every map of every material, e.g. ("diffuse", 1046383).
    slots: Vec<(String, u32)>,
    /// Distinct strings found in the file, in file order (ids into `StringPool`).
    strings: Vec<u32>,
}

struct ModelScan {
    records: Vec<ModelRecord>,
    pool: StringPool,
}

#[derive(Default)]
struct StringPool {
    ids: HashMap<String, u32>,
    list: Vec<String>,
}

impl StringPool {
    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&i) = self.ids.get(s) {
            return i;
        }
        let i = self.list.len() as u32;
        self.ids.insert(s.to_string(), i);
        self.list.push(s.to_string());
        i
    }
}

/// Whether any section of a (32-bit, little-endian) Granny file is compressed. `None` if the header does not
/// look like the layout seen in ESO models.
fn granny_sections_compressed(b: &[u8]) -> Option<bool> {
    let u32_at = |o: usize| b.get(o..o + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()));
    let sec_off = u32_at(44)? as usize;
    let count = u32_at(48)? as usize;
    if count == 0 || count > 64 {
        return None;
    }
    let mut any = false;
    for i in 0..count {
        let compression = u32_at(32usize.checked_add(sec_off)?.checked_add(i * 44)?)?;
        if compression > 8 {
            return None;
        }
        any |= compression != 0;
    }
    Some(any)
}

/// Text strings stored in a model file: NUL-terminated runs of at least 4 characters made only of letters, digits
/// and `_ . - | \ / : ( ) # [ ] @ + , '` and spaces. Distinct, in file order. This is a heuristic scan of the raw
/// bytes (names, material and texture paths); it finds nothing in compressed sections.
fn extract_strings(b: &[u8]) -> Vec<String> {
    let ok = |c: u8| c.is_ascii_alphanumeric() || b" _.-|\\/:()#[]@+,'".contains(&c);
    let mut seen: HashSet<&[u8]> = HashSet::new();
    let mut out = Vec::new();
    for s in b.split(|&c| c == 0) {
        if s.len() >= 4 && s.iter().all(|&c| ok(c)) && seen.insert(s) {
            out.push(String::from_utf8_lossy(s).into_owned());
        }
    }
    out
}

/// "path" (a file path with an extension, e.g. a .dds), "node" (a `|`-separated 3ds Max node path, whose parts are
/// the mesh/node names) or "other".
fn string_kind(s: &str) -> &'static str {
    let low = s.to_ascii_lowercase();
    let ext = low.rsplit('.').next().filter(|e| low.contains('.') && (1..=5).contains(&e.len()));
    if low.contains(".dds") || ((s.contains('\\') || s.contains('/')) && ext.map_or(false, |e| e.bytes().all(|c| c.is_ascii_alphanumeric()))) {
        "path"
    } else if s.contains('|') {
        "node"
    } else {
        "other"
    }
}

/// Mesh-name fragments (lower case) of volumes that only block line of sight or the camera, not movement, e.g.
/// CLN_INV_NoLOSonly001, CLN_INV_NoLOSonlyPillar006, CLN_INV_NoLOSonlyNarrowwall001, CLN_INV_NoLOSonlyRounded001/002,
/// CLN_INV_NoLOSonlyCliffSize002, CLN_INV_CameraCollsionOnlyLineOfSight001. Add more here if other names turn up.
const LOS_ONLY_MARKERS: [&str; 3] = ["nolosonly", "lineofsight", "cameracoll"];

fn is_los_only(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    LOS_ONLY_MARKERS.iter().any(|m| low.contains(m))
}

/// Names from the `|`-separated node paths among `strings`, distinct, in file order.
fn mesh_names_of(strings: &[String]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for s in strings.iter().filter(|s| string_kind(s) == "node") {
        for part in s.split('|').filter(|p| !p.is_empty()) {
            if !names.iter().any(|n| n == part) {
                names.push(part.to_string());
            }
        }
    }
    names
}

/// A collision-volume name: starts with `CLN` or has a `_CLN` part, any case (CLN_INV_CldCrv003, CLN_INV_NoLOSonly001).
fn is_cln_name(s: &str) -> bool {
    let up = s.to_ascii_uppercase();
    up.starts_with("CLN") || up.contains("_CLN")
}

/// A path under the `collision\invisible` art folder (either slash, any case).
fn is_invisible_path(s: &str) -> bool {
    s.to_ascii_lowercase().replace('\\', "/").contains("collision/invisible")
}

fn scan_model(id: u32, mnf_index: u32, blob: &[u8], wall_diffuse: bool, wall_other_slot: bool, pool: &mut StringPool) -> ModelRecord {
    let slots: Vec<(String, u32)> = model_export::parse_materials(blob)
        .map(|mats| {
            mats.iter()
                .flat_map(|m| m.maps.iter())
                .map(|x| (x.usage.trim().to_string(), x.file_index))
                .collect()
        })
        .unwrap_or_default();
    let strings = extract_strings(blob);
    let mut mesh_names = mesh_names_of(&strings);
    // Some models store their names as plain strings (e.g. "CLN_INV_CldCrv003"), not as `|`-separated node paths.
    // Collect every string (or `|` part) that looks like a CLN name and put those first so they label the wall.
    let mut cln_names: Vec<String> = Vec::new();
    for s in &strings {
        for part in s.split('|').filter(|p| !p.is_empty()) {
            if is_cln_name(part) && !cln_names.iter().any(|n| n == part) {
                cln_names.push(part.to_string());
            }
        }
    }
    let has_cln = !cln_names.is_empty();
    if !cln_names.is_empty() {
        mesh_names.retain(|n| !cln_names.contains(n));
        cln_names.extend(mesh_names.drain(..));
        mesh_names = cln_names;
    }
    let compressed = granny_sections_compressed(blob);
    let texture_indices: BTreeSet<u32> = model_export::texture_refs(blob).iter().copied().collect();
    // Compressed sections hide the texture records, so "no references" proves nothing there.
    // Extra check: some name in the file must be a CLN name (collision volumes are named like CLN_INV_...).
    let untextured = texture_indices.is_empty() && slots.is_empty() && compressed != Some(true) && has_cln;
    ModelRecord {
        id,
        mnf_index,
        bytes: blob.len(),
        wall_diffuse,
        wall_other_slot,
        invisible: strings.iter().any(|s| is_invisible_path(s)),
        untextured,
        los_only: mesh_names.iter().any(|n| is_los_only(n)),
        mesh_names,
        compressed,
        texture_indices,
        slots,
        strings: strings.iter().map(|s| pool.intern(s)).collect(),
    }
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Writes `model_meta.csv` (one row per scanned model) and `model_strings.csv` (one row per string).
fn write_model_csvs(dir: &Path, scan: &ModelScan, insts: &[Instance]) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("failed to create '{}': {}", dir.display(), e))?;
    let mut placed: HashMap<u32, (usize, BTreeSet<u32>)> = HashMap::new();
    for i in insts {
        let e = placed.entry(i.model).or_default();
        e.0 += 1;
        e.1.insert(i.world);
    }
    // Strings that nearly every model has (shader property names and the like) are left out of model_strings.csv
    // so the useful ones stand out. Paths and node names are always kept.
    let mut df = vec![0usize; scan.pool.list.len()];
    for r in &scan.records {
        for &s in &r.strings {
            df[s as usize] += 1;
        }
    }
    let total = scan.records.len();
    let boilerplate = |s: u32| total >= 20 && df[s as usize] * 2 > total;

    let mut recs: Vec<&ModelRecord> = scan.records.iter().collect();
    recs.sort_by_key(|r| r.id);

    let mut meta = String::from(
        "model_id,mnf_index,bytes,placements,worlds,wall_texture_diffuse,wall_texture_other_slot,collision_dir_texture,untextured,los_only,\
         sections_compressed,mesh_names,texture_paths,other_paths,texture_slots,texture_file_indices\n",
    );
    let mut strs = String::from("model_id,kind,string\n");
    for r in recs {
        let (mut names, mut tex, mut paths): (Vec<&str>, Vec<&str>, Vec<&str>) = (Vec::new(), Vec::new(), Vec::new());
        for &sid in &r.strings {
            let s = scan.pool.list[sid as usize].as_str();
            let kind = string_kind(s);
            match kind {
                "node" => {
                    for part in s.split('|').filter(|p| !p.is_empty()) {
                        if !names.contains(&part) {
                            names.push(part);
                        }
                    }
                }
                "path" if s.to_ascii_lowercase().contains(".dds") => tex.push(s),
                "path" => paths.push(s),
                _ => {}
            }
            if kind != "other" || !boilerplate(sid) {
                let _ = writeln!(strs, "{},{},{}", r.id, kind, csv_field(s));
            }
        }
        let collision = r.invisible;
        let (n, w) = placed.get(&r.id).map(|p| (p.0, p.1.len())).unwrap_or((0, 0));
        let slots = r.slots.iter().map(|(u, f)| format!("{}={}", u, f)).collect::<Vec<_>>().join(";");
        let tindex = r.texture_indices.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(";");
        let compressed = match r.compressed {
            Some(true) => "yes",
            Some(false) => "no",
            None => "?",
        };
        let _ = writeln!(
            meta,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            r.id,
            r.mnf_index,
            r.bytes,
            n,
            w,
            r.wall_diffuse,
            r.wall_other_slot,
            collision,
            r.untextured,
            r.los_only,
            compressed,
            csv_field(&names.join(";")),
            csv_field(&tex.join(";")),
            csv_field(&paths.join(";")),
            csv_field(&slots),
            csv_field(&tindex),
        );
    }
    for (name, text) in [("model_meta.csv", meta), ("model_strings.csv", strs)] {
        let path = dir.join(name);
        fs::write(&path, text).map_err(|e| format!("failed to write {}: {}", path.display(), e))?;
    }
    Ok(())
}

/// Step 2. Returns the matching model ids, and a record of every placed model that could be read.
fn find_models(archive: &Archive, rows: &model_export::RowMap, ids: &BTreeSet<u32>, fi: Option<u32>) -> (BTreeSet<u32>, ModelScan) {
    let mut by_index: HashMap<u32, u32> = HashMap::new();
    let mut missing = 0usize;
    for id in ids {
        match rows.get(id).and_then(|v| v.first()) {
            Some(r) if available(r.arch) => {
                by_index.insert(r.index, *id);
            }
            _ => missing += 1,
        }
    }
    let mut wanted: Vec<u32> = by_index.keys().copied().collect();
    wanted.sort_unstable();
    println!("Scanning {} placed model(s) for `collision\\invisible` paths ({} not readable)...", wanted.len(), missing);

    let mut found = BTreeSet::new();
    let mut other_slot = Vec::new();
    let mut compressed = Vec::new();
    let mut untextured: Vec<u32> = Vec::new();
    let mut failed = 0usize;
    let mut scan = ModelScan { records: Vec::new(), pool: StringPool::default() };
    archive.read_each(&wanted, |e, data| {
        let Some(id) = by_index.get(&e.index) else { return };
        match data {
            Ok(blob) => {
                // Only for the informational CSV columns; a model is a wall if it has a collision\invisible path.
                let (diffuse, referenced) = fi.map_or((false, false), |fi| uses_texture(&blob, fi));
                let rec = scan_model(*id, e.index, &blob, diffuse, referenced && !diffuse, &mut scan.pool);
                if rec.untextured && !rec.invisible {
                    untextured.push(*id);
                }
                if rec.invisible || rec.untextured {
                    found.insert(*id);
                } else if rec.compressed == Some(true) {
                    compressed.push(*id);
                }
                if !diffuse && referenced {
                    other_slot.push(*id);
                }
                scan.records.push(rec);
            }
            Err(_) => failed += 1,
        }
    });
    if failed > 0 {
        eprintln!("Warning: {} model(s) could not be read, so they were not checked.", failed);
    }
    if !untextured.is_empty() {
        untextured.sort_unstable();
        println!("{} model(s) have no `collision\\invisible` path but no texture and a CLN mesh name; treated as walls: {:?}", untextured.len(), untextured);
    }
    if !other_slot.is_empty() {
        eprintln!("Note: {} model(s) use the given wall texture only in a non-diffuse slot (see model_meta.csv).", other_slot.len());
    }
    if !compressed.is_empty() {
        eprintln!(
            "Warning: {} model(s) have compressed Granny sections, so their paths could not be read and they were not checked: {:?}",
            compressed.len(),
            compressed
        );
    }
    (found, scan)
}

#[derive(Default)]
struct Mesh {
    verts: Vec<[f64; 3]>,
    tris: Vec<[usize; 3]>,
    vert_ids: HashMap<[i64; 3], usize>,
    seen: HashSet<[usize; 3]>,
}

impl Mesh {
    fn vert(&mut self, p: [f64; 3]) -> usize {
        let key = p.map(|v| (v * 10_000.0).round() as i64);
        let (verts, ids) = (&mut self.verts, &mut self.vert_ids);
        *ids.entry(key).or_insert_with(|| {
            verts.push(p);
            verts.len() - 1
        })
    }

    /// Adds the faces of `<dir>/<obj>` whose material has one of `pngs` as diffuse map (all faces if `pngs` is empty). Variant OBJs of one
    /// model repeat the shared meshes, so identical triangles are stored once.
    fn add_obj(&mut self, dir: &Path, obj: &str, pngs: &HashSet<String>) -> std::io::Result<()> {
        let mtl = fs::read_to_string(dir.join(Path::new(obj).with_extension("mtl")))?;
        let mut wall_mats = HashSet::new();
        let mut name = "";
        for l in mtl.lines() {
            if let Some(n) = l.strip_prefix("newmtl ") {
                name = n.trim();
            } else if l.strip_prefix("map_Kd ").map_or(false, |p| pngs.contains(p.trim())) {
                wall_mats.insert(name.to_string());
            }
        }
        let text = fs::read_to_string(dir.join(obj))?;
        let mut v: Vec<[f64; 3]> = Vec::new();
        let mut on = false;
        for l in text.lines() {
            if let Some(r) = l.strip_prefix("v ") {
                let mut it = r.split_whitespace().map(|x| x.parse::<f64>().unwrap_or(0.0));
                v.push([it.next().unwrap_or(0.0), it.next().unwrap_or(0.0), it.next().unwrap_or(0.0)]);
            } else if let Some(m) = l.strip_prefix("usemtl ") {
                on = pngs.is_empty() || wall_mats.contains(m.trim());
            } else if let Some(r) = l.strip_prefix("f ").filter(|_| on) {
                let c: Vec<usize> = r
                    .split_whitespace()
                    .filter_map(|t| t.split('/').next()?.parse::<usize>().ok()?.checked_sub(1))
                    .filter(|i| *i < v.len())
                    .map(|i| self.vert(v[i]))
                    .collect();
                // fan, in case of polygons
                for k in 2..c.len() {
                    let tri = [c[0], c[k - 1], c[k]];
                    let mut key = tri;
                    key.sort_unstable();
                    if self.seen.insert(key) {
                        self.tris.push(tri);
                    }
                }
            }
        }
        Ok(())
    }

    fn to_obj(&self) -> String {
        let mut s = String::new();
        for v in &self.verts {
            let _ = writeln!(s, "v {} {} {}", v[0], v[1], v[2]);
        }
        for t in &self.tris {
            let _ = writeln!(s, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
        }
        s
    }
}

/// Name and line-of-sight flag of a wall model.
struct Label {
    name: String,
    los: bool,
}

/// Step 3. Wall-only geometry per model id; models without any are listed on the console.
fn export_geometry(
    models: &BTreeSet<u32>,
    wall_pngs: &HashMap<u32, HashSet<String>>,
    labels: &HashMap<u32, Label>,
    o: &model_export::Options,
    wall_dir: &Path,
) -> Result<BTreeMap<u32, Mesh>, String> {
    let ids: Vec<u32> = models.iter().copied().collect();
    for (id, r) in model_export::run_batch(&ids, o) {
        if let Err(e) = r {
            eprintln!("Model {}: {}", id, e);
        }
    }
    fs::create_dir_all(wall_dir).map_err(|e| format!("failed to create '{}': {}", wall_dir.display(), e))?;
    let no_pngs = HashSet::new();
    let mut out = BTreeMap::new();
    let mut empty = Vec::new();
    for id in &ids {
        let mut mesh = Mesh::default();
        if let Some(row) = o.manifest.get(id).and_then(|v| v.first()) {
            for (_, obj) in model_export::exported_objs(o.out_root, row.index) {
                if let Err(e) = mesh.add_obj(o.out_root, &obj, wall_pngs.get(id).unwrap_or(&no_pngs)) {
                    eprintln!("Warning: {}: {}", obj, e);
                }
            }
        }
        if mesh.tris.is_empty() {
            empty.push(*id);
            continue;
        }
        // line-of-sight-only volumes carry their mesh name in the file name: <id>_<mesh name>.obj
        let file = match labels.get(id) {
            Some(l) if l.los => format!("{}_{}.obj", id, l.name),
            _ => format!("{}.obj", id),
        };
        fs::write(wall_dir.join(file), mesh.to_obj()).map_err(|e| e.to_string())?;
        out.insert(*id, mesh);
    }
    if !empty.is_empty() {
        eprintln!("WARNING: no wall geometry for {} model(s) (Noesis export failed?); their placements are kept: {:?}", empty.len(), empty);
    }
    Ok(out)
}

fn lua_str_plain(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Shortest text with at most `places` decimals.
fn num(v: f64, places: usize) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    let mut s = format!("{:.*}", places, v);
    if s.contains('.') {
        s = s.trim_end_matches('0').trim_end_matches('.').to_string();
    }
    if s == "-0" { "0".to_string() } else { s }
}

type Placement = (u32, [String; 3], [String; 3]);

fn report_unknown_bytes(insts: &[&Instance]) {
    let Some(first) = insts.first() else { return };
    let mut varying = Vec::new();
    for (a, b) in UNKNOWN_RANGES {
        varying.extend((a..b).filter(|&o| insts.iter().any(|i| i.raw[o] != first.raw[o])));
    }
    if varying.is_empty() {
        println!("Unknown instance bytes are identical on every wall (no sign of a per-instance scale).");
    } else {
        println!("Note: unknown instance bytes differ between walls at record offsets {:?}; one of these may be a scale or flag.", varying);
    }
}

struct WorldLut {
    /// world id -> zone id
    zone_of: HashMap<u32, u32>,
    /// zone id -> zone name (first row wins)
    zone_names: HashMap<u32, String>,
}

/// Splits one CSV line, honouring "quoted, fields" and "" escapes.
fn split_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if in_quotes && chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            '"' => in_quotes = !in_quotes,
            ',' if !in_quotes => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

/// Reads `world_id` and `zone_id` (required) and `zone_name` (optional) by column name.
fn load_world_lut(path: &Path) -> Result<WorldLut, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
    let mut lines = text.lines();
    let header = split_csv_line(lines.next().unwrap_or("").trim_start_matches('\u{feff}'));
    let col = |name: &str| header.iter().position(|h| h.trim() == name);
    let missing = |name: &str| format!("{}: missing column '{}'", path.display(), name);
    let cw = col("world_id").ok_or_else(|| missing("world_id"))?;
    let cz = col("zone_id").ok_or_else(|| missing("zone_id"))?;
    let cn = col("zone_name");

    let mut lut = WorldLut { zone_of: HashMap::new(), zone_names: HashMap::new() };
    for (n, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let f = split_csv_line(line);
        let num = |i: usize| -> Result<u32, String> {
            f.get(i)
                .and_then(|s| s.trim().parse::<u32>().ok())
                .ok_or_else(|| format!("{}: line {}: bad number in column {}", path.display(), n + 2, i))
        };
        let (world, zone) = (num(cw)?, num(cz)?);
        lut.zone_of.insert(world, zone);
        if let Some(name) = cn.and_then(|i| f.get(i)).map(|s| s.trim()).filter(|s| !s.is_empty()) {
            lut.zone_names.entry(zone).or_insert_with(|| name.to_string());
        }
    }
    if lut.zone_of.is_empty() {
        return Err(format!("{}: no rows", path.display()));
    }
    Ok(lut)
}


pub fn run(a: &RunArgs, o: &model_export::Options) -> Result<(), String> {
    // Walls are found by their paths (`collision\invisible`); the texture index is now only used for the
    // wall_texture_* columns of model_meta.csv, so a bad number is a warning, not an error.
    let fi: Option<u32> = match o.archive.entries().get(a.texture_index as usize) {
        Some(entry) if o.manifest.get(&entry.file_index).and_then(|v| v.first()).map(|r| r.index) == Some(a.texture_index) => {
            println!("Reference texture: index {} = FileIndex {} (0x{:x})", a.texture_index, entry.file_index, entry.file_index);
            Some(entry.file_index)
        }
        _ => {
            eprintln!("Note: texture index {} does not resolve to a texture; the wall_texture_* columns will be false.", a.texture_index);
            None
        }
    };

    let lut = load_world_lut(a.world_lut)?;
    println!("World table: {} world(s) from {}", lut.zone_of.len(), a.world_lut.display());
    let zone_of = &lut.zone_of;

    let (insts, incomplete) = read_all_placements(o.archive, a.cell_size);
    println!("{} placed instance(s).", insts.len());

    let placed: BTreeSet<u32> = insts.iter().map(|i| i.model).collect();
    let (found, scan) = find_models(o.archive, o.manifest, &placed, fi);
    write_model_csvs(a.out_dir, &scan, &insts)?;
    println!(
        "Wrote model_meta.csv / model_strings.csv: {} placed model(s) -> {}",
        scan.records.len(),
        a.out_dir.display()
    );
    println!("{} wall model(s) (collision\\invisible path or no texture): {:?}", found.len(), found);
    if found.is_empty() {
        return Err("No placed model has a collision\\invisible path or is an untextured CLN model; no wall data written.".to_string());
    }
    if o.dry_run {
        println!("Dry run: no models exported; only the model CSVs were written.");
        return Ok(());
    }

    // Faces kept per wall model: those whose material's diffuse map is one of the model's diffuse textures
    // (exported as `<MNF index>.png`). Models with no readable diffuse slot keep all their faces.
    let wall_pngs: HashMap<u32, HashSet<String>> = scan
        .records
        .iter()
        .filter(|r| r.invisible || r.untextured)
        .map(|r| {
            let pngs = r
                .slots
                .iter()
                .filter(|(usage, _)| usage.eq_ignore_ascii_case("diffuse"))
                .filter_map(|(_, f)| o.manifest.get(f).and_then(|v| v.first()))
                .map(|row| format!("{}.png", row.index))
                .collect();
            (r.id, pngs)
        })
        .collect();
    let labels: HashMap<u32, Label> = scan
        .records
        .iter()
        .filter(|r| r.invisible || r.untextured)
        .map(|r| (r.id, Label { name: r.mesh_names.first().cloned().unwrap_or_default(), los: r.los_only }))
        .collect();
    let los_models: Vec<u32> = found.iter().copied().filter(|id| labels.get(id).map_or(false, |l| l.los)).collect();
    println!("{} of them are line-of-sight-only volumes (LOS_ONLY_MARKERS): {:?}", los_models.len(), los_models);
    let meshes = export_geometry(&found, &wall_pngs, &labels, o, &a.out_dir.join("walls"))?;

    // Step 4. Group by zone id; the same placement from two files (or two worlds of a zone) is stored once.
    let slot: HashMap<u32, u32> = found.iter().copied().zip(1u32..).collect();
    let walls: Vec<&Instance> = insts.iter().filter(|i| found.contains(&i.model)).collect();
    report_unknown_bytes(&walls);

    let mut zones: BTreeMap<u32, BTreeSet<Placement>> = BTreeMap::new();
    let mut zone_worlds: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut no_zone: BTreeSet<u32> = BTreeSet::new();
    let mut csv_rows: BTreeMap<String, addon_data::Placement> = BTreeMap::new();
    for i in &walls {
        let Some(&zone) = zone_of.get(&i.world) else {
            no_zone.insert(i.world);
            continue;
        };
        let pos = i.pos.map(|v| num(v, 2));
        let rot = i.rot.map(|v| num(v, 4));
        let to_i = |s: &String, scale: f64| (s.parse::<f64>().unwrap_or(0.0) * scale).round_ties_even() as i64;
        let placement = addon_data::Placement {
            zone,
            world: i.world,
            slot: slot[&i.model],
            pos: [to_i(&pos[0], 100.0), to_i(&pos[1], 100.0), to_i(&pos[2], 100.0)],
            rot: [to_i(&rot[0], 1e4), to_i(&rot[1], 1e4), to_i(&rot[2], 1e4)],
        };
        let label = labels.get(&i.model);
        let row = format!(
            "{},{},{},{},{},{},{}",
            zone,
            i.world,
            i.model,
            pos.join(","),
            rot.join(","),
            csv_field(label.map_or("", |l| l.name.as_str())),
            label.map_or(false, |l| l.los) as u8
        );
        csv_rows.insert(row, placement);
        zones.entry(zone).or_default().insert((slot[&i.model], pos, rot));
        zone_worlds.entry(zone).or_default().insert(i.world);
    }

    let mut lua = String::from(
        "-- Generated by land_export --invisible-walls\n\
         -- models[m] = { id, name = first mesh name, los = true if it only blocks line of sight/camera, v = {x,y,z, ...}, t = {i,j,k, ... (1-based vertex numbers)} }   (model space, wall faces only)\n\
         -- zones[zoneId] = { m,x,y,z,rx,ry,rz, ... }   (7 numbers per wall; game file units; rotation in radians, XYZ)\n\
         InvisibleWallData = {\nmodels = {\n",
    );
    for id in &found {
        let (v, t) = match meshes.get(id) {
            Some(m) => (
                m.verts.iter().flatten().map(|x| num(*x, 3)).collect::<Vec<_>>().join(","),
                m.tris.iter().flatten().map(|x| (x + 1).to_string()).collect::<Vec<_>>().join(","),
            ),
            None => Default::default(),
        };
        let (name, los) = labels.get(id).map_or(("", false), |l| (l.name.as_str(), l.los));
        let _ = writeln!(lua, "[{}]={{id={},name={},los={},v={{{}}},t={{{}}}}},", slot[id], id, lua_str_plain(name), los, v, t);
    }
    lua.push_str("},\nzones = {\n");
    let mut total = 0usize;
    for (zone, list) in &zones {
        let name = a
            .zone_names
            .get(zone)
            .or_else(|| lut.zone_names.get(zone))
            .map(String::as_str)
            .unwrap_or("");
        let _ = writeln!(lua, "-- {} (worlds {:?})", name, zone_worlds[zone]);
        let _ = write!(lua, "[{}]={{", zone);
        for (m, p, r) in list {
            let _ = write!(lua, "{},{},{},", m, p.join(","), r.join(","));
        }
        lua.push_str("},\n");
        total += list.len();
    }
    lua.push_str("},\n}\n");

    fs::create_dir_all(a.out_dir).map_err(|e| e.to_string())?;
    let lua_path = a.out_dir.join("invisible_walls.lua");
    fs::write(&lua_path, lua).map_err(|e| format!("failed to write {}: {}", lua_path.display(), e))?;
    let mut csv = String::from("zone_id,world_id,model_id,x,y,z,rx,ry,rz,mesh_name,los_only\n");
    for r in csv_rows.keys() {
        csv.push_str(r);
        csv.push('\n');
    }
    fs::write(a.out_dir.join("placements.csv"), csv).map_err(|e| e.to_string())?;

    println!("\nWrote {} wall(s) in {} zone(s) -> {}", total, zones.len(), lua_path.display());

    // Water borders: where two water bodies of different layer id touch (see `water_borders`).
    let mut water: BTreeMap<u32, water_borders::WorldBorders> = BTreeMap::new();
    if let Some((layer_data, surface)) = a.water {
        let mut ws: Vec<u32> = zone_of.keys().copied().collect();
        ws.sort_unstable();
        println!("Reading water bodies of {} world(s)...", ws.len());
        let (mut failed, mut first_err) = (0usize, String::new());
        for w in ws {
            let bodies = match terrain_layers::water_bodies(layer_data, w, surface) {
                Ok(b) => b,
                Err(e) => {
                    if failed == 0 {
                        first_err = format!("world 0x{:x}: {}", w, e);
                    }
                    failed += 1;
                    continue;
                }
            };
            let Some(first) = bodies.first() else { continue };
            let cell = first.cell;
            let mut input = Vec::new();
            for b in &bodies {
                if (b.cell - cell).abs() > 1e-9 {
                    eprintln!("Warning: world 0x{:x}: water body {} has cell size {} (others {}); skipped for borders.", w, b.id, b.cell, cell);
                    continue;
                }
                input.push(water_borders::Body {
                    id: b.id as i64,
                    // placement units -> the addon's cm (x100), like wall positions
                    y_cm: (b.height * 100.0).round_ties_even() as i64,
                    lava: b.lava,
                    rects: b.rects.clone(),
                });
            }
            let pairs = water_borders::compute(&input, water_borders::MIN_BORDER_EDGES);
            if !pairs.is_empty() {
                water.insert(w, water_borders::WorldBorders { cell_cm: (cell * 100.0).round_ties_even() as i64, pairs });
            }
        }
        if failed > 0 {
            eprintln!("Warning: water bodies could not be read for {} world(s); first: {}", failed, first_err);
        }
    }
    let water_zone: BTreeMap<u32, u32> = water.keys().filter_map(|w| zone_of.get(w).map(|z| (*w, *z))).collect();

    // Step 5: the addon's Data folder, straight from the same in-memory data.
    let empty_mesh = Mesh::default();
    let wall_models: Vec<addon_data::WallModel> = found
        .iter()
        .map(|id| {
            let m = meshes.get(id).unwrap_or(&empty_mesh);
            let l = labels.get(id);
            addon_data::WallModel {
                slot: slot[id],
                id: *id,
                name: l.map_or("", |l| l.name.as_str()),
                los: l.map_or(false, |l| l.los),
                verts: &m.verts,
                tris: &m.tris,
            }
        })
        .collect();
    let mut world_names: BTreeMap<u32, String> = BTreeMap::new();
    for (zone, worlds) in &zone_worlds {
        let name = a.zone_names.get(zone).or_else(|| lut.zone_names.get(zone)).cloned().unwrap_or_else(|| "?".to_string());
        for w in worlds {
            world_names.insert(*w, name.clone());
        }
    }
    for (w, z) in &water_zone {
        world_names.entry(*w).or_insert_with(|| a.zone_names.get(z).or_else(|| lut.zone_names.get(z)).cloned().unwrap_or_else(|| "?".to_string()));
    }
    let placements: Vec<addon_data::Placement> = csv_rows.into_values().collect();
    let data_dir = a.out_dir.join("invisible_walls").join("Data");
    let s = addon_data::write_all(&data_dir, &wall_models, &placements, &world_names, &water_zone)?;
    println!(
        "Addon data: {} model(s), {} face(s) ({} of them triangles), {} world(s), {} placement(s) -> {}",
        s.models, s.rects, s.tris, s.worlds, s.placements, data_dir.display()
    );
    println!("The addon's .addon file must list Data/Worlds_01.lua .. Data/Worlds_{:02}.lua ({} shard(s)).", s.shards, s.shards);
    if !water.is_empty() {
        let ws = water_borders::write_all(&data_dir, &water)?;
        fs::write(a.out_dir.join("water_borders.csv"), water_borders::csv(&water)).map_err(|e| e.to_string())?;
        println!(
            "Water borders: {} world(s), {} body pair(s), {} segment(s) stored as {} number(s) (~{} unchained) -> {}",
            ws.worlds, ws.pairs, ws.segments, ws.numbers, ws.segments * 4, data_dir.display()
        );
        println!("The addon's .addon file must also list Data/WaterBorders_01.lua .. Data/WaterBorders_{:02}.lua ({} shard(s)).", ws.shards, ws.shards);
    } else if a.water.is_some() {
        println!("Water borders: no two water bodies of different ids share {} or more cell edges.", water_borders::MIN_BORDER_EDGES);
    }
    let shared: Vec<_> = zone_worlds.iter().filter(|(_, w)| w.len() > 1).collect();
    if !shared.is_empty() {
        println!("Note: these zones merge several worlds (zone, worlds): {:?}", shared);
    }
    if !no_zone.is_empty() {
        eprintln!("WARNING: walls in worlds missing from the world table were dropped: {:?}", no_zone);
    }
    if !incomplete.is_empty() {
        eprintln!("WARNING: placement data is incomplete (unavailable or unreadable files) for worlds: {:?}", incomplete);
    }
    Ok(())
}