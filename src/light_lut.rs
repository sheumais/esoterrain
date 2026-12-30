//! Fixture lights -> luts/fixture_lights.csv.
//!
//! A model file holds no light colour; it is reached through a chain of tables:
//!
//!   fixtures (0x42)  fixture_id   -> (state, FxDef id)
//!   FxDef (0x1B)     effect id    -> components; type 11 = light (inferred from the matches)
//!   FxLightDef (0x6D) component id -> model node name + light id
//!   LightDef (0x67)  light id     -> colour and settings
//!
//! The walk starts at the fixtures table, so EVERY fixture is covered, whether or not the model list (0x145)
//! points at it. The model list only adds furniture_id / name / model_id; a fixture it does not reference is
//! written with those three columns empty.
//!
//! All offsets are from the start of a row's payload. Ids are big endian, floats little endian.
//! Rows that do not fit a layout are not guessed at: they go to luts/fixture_lights_unparsed.csv.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::path::Path;

use crate::find_ids::{parse_rows, Row};
use crate::model::{self, be32};
use crate::worldlut::csv_field;

pub const FIXTURE_TABLE: u32 = 0x42;
pub const FX_DEF_TABLE: u32 = 0x1B;
pub const FX_LIGHT_DEF_TABLE: u32 = 0x6D;
pub const LIGHT_DEF_TABLE: u32 = 0x67;

pub const OUT_NAME: &str = "fixture_lights.csv";
const LIGHT_COMPONENT: u8 = 11;

/// The raw bytes of each table, as `Archive::table` returns them.
pub struct Tables<'a> {
    pub models: &'a [u8],
    pub fixtures: &'a [u8],
    pub fx_defs: &'a [u8],
    pub fx_lights: &'a [u8],
    pub lights: &'a [u8],
}

struct Light {
    rgb: [f32; 3],
    /// Payload +42, +46, +50. Meaning unconfirmed (perhaps intensity, radius, falloff).
    values: [f32; 3],
}

struct Node {
    name: String,
    light_id: u32,
}

/// One light reached from a fixture.
struct FixtureLight {
    state: u32,
    sub_index: u32,
    fx_id: u32,
    node_row: u32,
}

#[derive(Debug, Default)]
pub struct Stats {
    pub fixtures: usize,
    pub lit_fixtures: usize,
    /// Lit fixtures that no model list row points at.
    pub lit_without_model: usize,
    pub rows: usize,
    /// (found, referenced) for each link of the chain, counted per reference.
    pub model_fixtures: (usize, usize),
    pub effects: (usize, usize),
    pub light_components: (usize, usize),
    pub node_lights: (usize, usize),
    pub unparsed: usize,
}

struct Unparsed {
    out: String,
    n: usize,
}

impl Unparsed {
    fn add(&mut self, table: u32, r: &Row) {
        let _ = write!(self.out, "0x{:02X},{},{},", table, r.key, r.payload.len());
        for b in r.payload {
            let _ = write!(self.out, "{:02x}", b);
        }
        self.out.push('\n');
        self.n += 1;
    }
}

fn rows<'a>(data: &'a [u8], label: &str) -> Result<Vec<Row<'a>>, String> {
    let r = parse_rows(data);
    if r.is_empty() {
        return Err(format!("{} table: no rows (bad magic or empty table)", label));
    }
    Ok(r)
}

fn f32_le(p: &[u8], o: usize) -> Option<f32> {
    p.get(o..o + 4).map(|s| f32::from_le_bytes(s.try_into().unwrap()))
}

/// One effect of a fixture.
struct Effect {
    state: u32,
    /// 0 for the first list. The second list carries a number here; its meaning is unconfirmed.
    sub_index: u32,
    fx_id: u32,
}

/// u8 count at 25, `count` 9-byte entries (state, effect, flag), then a u8 count and that many 12-byte entries
/// (state, sub index, effect). `None` if the two counts do not give the row's length.
fn parse_fixture(p: &[u8]) -> Option<Vec<Effect>> {
    let count = *p.get(25)? as usize;
    let second = 26 + 9 * count;
    let extra = *p.get(second)? as usize;
    if p.len() != second + 1 + 12 * extra {
        return None;
    }
    let mut out = Vec::with_capacity(count + extra);
    for i in 0..count {
        out.push(Effect { state: be32(p, 26 + 9 * i)?, sub_index: 0, fx_id: be32(p, 30 + 9 * i)? });
    }
    for i in 0..extra {
        let o = second + 1 + 12 * i;
        out.push(Effect { state: be32(p, o)?, sub_index: be32(p, o + 4)?, fx_id: be32(p, o + 8)? });
    }
    Some(out)
}

/// Ids of the light components. A component is 38 bytes plus a text (u16 length at +10, characters from +12).
/// After the last one come at least 60 bytes (further lists, not read). `None` if the walk does not fit.
fn parse_fx_def(p: &[u8]) -> Option<Vec<u32>> {
    let count = *p.get(34)? as usize;
    let mut o = 35;
    let mut out = Vec::new();
    for _ in 0..count {
        let len = u16::from_be_bytes(p.get(o + 10..o + 12)?.try_into().ok()?) as usize;
        let text = p.get(o + 12..o + 12 + len)?;
        if !text.iter().all(|b| (0x20..0x7F).contains(b)) {
            return None;
        }
        if *p.get(o)? == LIGHT_COMPONENT {
            out.push(be32(p, o + 1)?);
        }
        o += 38 + len;
    }
    (p.len() >= o + 60).then_some(out)
}

/// u16 name length at 25, the node name (may be empty), 1 byte, u32 light id. The row is `58 + length` long.
fn parse_fx_light(p: &[u8]) -> Option<Node> {
    let len = u16::from_be_bytes(p.get(25..27)?.try_into().ok()?) as usize;
    if p.len() != 58 + len {
        return None;
    }
    let name = String::from_utf8_lossy(&p[27..27 + len]).into_owned();
    Some(Node { name, light_id: be32(p, 28 + len)? })
}

fn parse_light(p: &[u8]) -> Option<Light> {
    Some(Light {
        rgb: [f32_le(p, 30)?, f32_le(p, 34)?, f32_le(p, 38)?],
        values: [f32_le(p, 42)?, f32_le(p, 46)?, f32_le(p, 50)?],
    })
}

/// Three decimals, trailing zeros trimmed, always at least one ("1.0", "0.617", "4.25").
fn num(v: f32) -> String {
    let s = format!("{:.3}", v);
    let t = s.trim_end_matches('0');
    if t.ends_with('.') { format!("{}0", t) } else { t.to_string() }
}

/// Follows the chain and returns (CSV, unparsed-rows CSV, counts).
/// `names` is model list row id -> name (`model::display_names`).
pub fn build(t: &Tables, names: &HashMap<u32, String>) -> Result<(String, String, Stats), String> {
    let mut stats = Stats::default();
    let mut bad = Unparsed { out: "table,row_id,length,payload_hex\n".to_string(), n: 0 };

    let mut lights = HashMap::new();
    for r in rows(t.lights, "LightDef")? {
        match parse_light(r.payload) {
            Some(l) => { lights.insert(r.key, l); }
            None => bad.add(LIGHT_DEF_TABLE, &r),
        }
    }
    let mut nodes = HashMap::new();
    for r in rows(t.fx_lights, "FxLightDef")? {
        match parse_fx_light(r.payload) {
            Some(n) => { nodes.insert(r.key, n); }
            None => bad.add(FX_LIGHT_DEF_TABLE, &r),
        }
    }
    // FxDef rows that exist but do not fit are remembered, so they are not also counted as missing.
    let mut effects: HashMap<u32, Option<Vec<u32>>> = HashMap::new();
    for r in rows(t.fx_defs, "FxDef")? {
        let parsed = parse_fx_def(r.payload);
        if parsed.is_none() {
            bad.add(FX_DEF_TABLE, &r);
        }
        effects.insert(r.key, parsed);
    }

    let mut fixture_ids = BTreeSet::new();
    let mut fixtures: BTreeMap<u32, Vec<FixtureLight>> = BTreeMap::new();
    for r in rows(t.fixtures, "Fixtures")? {
        stats.fixtures += 1;
        fixture_ids.insert(r.key);
        let Some(entries) = parse_fixture(r.payload) else {
            bad.add(FIXTURE_TABLE, &r);
            continue;
        };
        let mut found = Vec::new();
        for Effect { state, sub_index, fx_id } in entries {
            if fx_id == 0 {
                continue;
            }
            stats.effects.1 += 1;
            let Some(effect) = effects.get(&fx_id) else { continue };
            stats.effects.0 += 1;
            for &node_row in effect.iter().flatten() {
                stats.light_components.1 += 1;
                let Some(node) = nodes.get(&node_row) else { continue };
                stats.light_components.0 += 1;
                if node.light_id == 0 {
                    continue;
                }
                stats.node_lights.1 += 1;
                if lights.contains_key(&node.light_id) {
                    stats.node_lights.0 += 1;
                    found.push(FixtureLight { state, sub_index, fx_id, node_row });
                }
            }
        }
        if !found.is_empty() {
            fixtures.insert(r.key, found);
        }
    }
    stats.lit_fixtures = fixtures.len();

    let mut csv = "furniture_id,name,model_id,fixture_id,state,fx_id,node_row,node_name,light_id,r,g,b,value_42,value_46,value_50,sub_index\n".to_string();
    let mut emit = |model_cols: &str, fixture_id: u32, list: &[FixtureLight]| {
        for l in list {
            let node = &nodes[&l.node_row];
            let light = &lights[&node.light_id];
            let _ = write!(csv, "{},{},{},{},{},{},{}", model_cols, fixture_id, l.state, l.fx_id, l.node_row,
                csv_field(&node.name), node.light_id);
            for v in light.rgb.iter().chain(light.values.iter()) {
                let _ = write!(csv, ",{}", num(*v));
            }
            let _ = writeln!(csv, ",{}", l.sub_index);
            stats.rows += 1;
        }
    };

    let mut models = model::parse(t.models).map_err(|e| format!("Model list: {}", e))?;
    models.sort_by_key(|m| m.row_id);
    let mut referenced = BTreeSet::new();
    for m in models.iter().filter(|m| m.fixture_id != 0) {
        referenced.insert(m.fixture_id);
        stats.model_fixtures.1 += 1;
        stats.model_fixtures.0 += fixture_ids.contains(&m.fixture_id) as usize;
        if let Some(list) = fixtures.get(&m.fixture_id) {
            let name = names.get(&m.row_id).map(String::as_str).unwrap_or("");
            let cols = format!("{},{},{:08}", m.row_id, csv_field(name), m.value_a);
            emit(&cols, m.fixture_id, list);
        }
    }
    for (id, list) in fixtures.iter().filter(|(id, _)| !referenced.contains(id)) {
        stats.lit_without_model += 1;
        emit(",,", *id, list);
    }

    stats.unparsed = bad.n;
    Ok((csv, bad.out, stats))
}

pub fn write(t: &Tables, names: &HashMap<u32, String>, dir: &Path) -> Result<Stats, String> {
    let (csv, unparsed, stats) = build(t, names)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("failed to create '{}': {}", dir.display(), e))?;
    for (name, text) in [(OUT_NAME, csv)] {
        let path = dir.join(name);
        std::fs::write(&path, text).map_err(|e| format!("{}: {}", path.display(), e))?;
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(rows: &[(u32, Vec<u8>)]) -> Vec<u8> {
        let mut d = vec![0xFA, 0xFA, 0xEB, 0xEB, 0, 0, 0, 0];
        d.extend((rows.len() as u32).to_be_bytes());
        d.extend([0; 4]);
        for (key, p) in rows {
            let mut h = [0u8; 32];
            h[..4].copy_from_slice(b"####");
            h[8..12].copy_from_slice(&(p.len() as u32).to_be_bytes()); // body size, as model::parse reads it
            h[20..24].copy_from_slice(&key.to_be_bytes());
            h[28..32].copy_from_slice(&(p.len() as u32).to_be_bytes());
            d.extend(h);
            d.extend(p);
        }
        d
    }

    fn put(p: &mut [u8], o: usize, v: &[u8]) {
        p[o..o + v.len()].copy_from_slice(v);
    }

    fn model_row(file: u32, fixture: u32, name: u32) -> Vec<u8> {
        let mut p = vec![0; 48];
        put(&mut p, 25, &file.to_be_bytes());
        put(&mut p, 33, &fixture.to_be_bytes());
        put(&mut p, 40, &name.to_be_bytes());
        p
    }

    fn fixture_row(fx: &[u32]) -> Vec<u8> {
        let mut p = vec![0; 27 + 9 * fx.len()];
        p[25] = fx.len() as u8;
        for (i, id) in fx.iter().enumerate() {
            put(&mut p, 26 + 9 * i, &(i as u32 + 1).to_be_bytes());
            put(&mut p, 30 + 9 * i, &id.to_be_bytes());
        }
        p
    }

    fn fx_row(components: &[(u8, u32)]) -> Vec<u8> {
        let mut p = vec![0; 95 + 38 * components.len()];
        p[34] = components.len() as u8;
        for (i, (ty, id)) in components.iter().enumerate() {
            p[35 + 38 * i] = *ty;
            put(&mut p, 36 + 38 * i, &id.to_be_bytes());
        }
        p
    }

    fn node_row(name: &str, light: u32) -> Vec<u8> {
        let mut p = vec![0; 25];
        p.extend((name.len() as u16).to_be_bytes());
        p.extend(name.as_bytes());
        p.push(1);
        p.extend(light.to_be_bytes());
        p.extend([0; 26]);
        p
    }

    fn light_row(v: [f32; 6]) -> Vec<u8> {
        let mut p = vec![0; 90];
        for (i, x) in v.iter().enumerate() {
            put(&mut p, 30 + 4 * i, &x.to_le_bytes());
        }
        p
    }

    /// The "Lantern, Stationary" chain, plus a fixture no model points at and one row that does not fit.
    #[test]
    fn follows_the_chain_for_all_fixtures() {
        let models = table(&[(429, model_row(94869, 3605, 7))]);
        let fixtures = table(&[
            (3605, fixture_row(&[25847, 25824])),
            (9000, fixture_row(&[25847])),
            (9001, vec![0; 30]),
        ]);
        let fx_defs = table(&[(25847, fx_row(&[(3, 5), (11, 111)])), (25824, fx_row(&[(3, 5)]))]);
        let fx_lights = table(&[(111, node_row("FX_COM", 1769))]);
        let lights = table(&[(1769, light_row([1.0, 0.617, 0.216, 4.0, 5.0, 1.7]))]);
        let names = HashMap::from([(429, "Lantern, Stationary".to_string())]);
        let t = Tables { models: &models, fixtures: &fixtures, fx_defs: &fx_defs, fx_lights: &fx_lights, lights: &lights };

        let (csv, unparsed, s) = build(&t, &names).unwrap();
        let lines: Vec<&str> = csv.lines().skip(1).collect();
        assert_eq!(lines, [
            "429,\"Lantern, Stationary\",00094869,3605,1,25847,111,FX_COM,1769,1.0,0.617,0.216,4.0,5.0,1.7,0",
            ",,,9000,1,25847,111,FX_COM,1769,1.0,0.617,0.216,4.0,5.0,1.7,0",
        ]);
        assert_eq!((s.fixtures, s.lit_fixtures, s.lit_without_model, s.unparsed), (3, 2, 1, 1));
        assert!(unparsed.lines().nth(1).unwrap().starts_with("0x42,9001,30,"));
    }

    /// A second-list entry, a component with a text, extra bytes after the components, and an unnamed node.
    #[test]
    fn reads_the_longer_layouts() {
        let mut fixture = fixture_row(&[]);
        fixture[26] = 1;
        for v in [2u32, 3, 500] {
            fixture.extend(v.to_be_bytes());
        }
        // one component carrying a 10 byte text, then the light component
        let mut fx = vec![0; 35];
        fx[34] = 2;
        for (ty, id, text) in [(3u8, 7u32, "FX_Trigger"), (11, 111, "")] {
            let mut c = vec![ty];
            c.extend(id.to_be_bytes());
            c.extend([0; 5]);
            c.extend((text.len() as u16).to_be_bytes());
            c.extend(text.as_bytes());
            c.extend([0; 26]);
            fx.extend(c);
        }
        fx.extend([0; 75]);
        let models = table(&[(1, model_row(10, 0, 0))]);
        let fixtures = table(&[(9000, fixture)]);
        let fx_defs = table(&[(500, fx)]);
        let fx_lights = table(&[(111, node_row("", 1769))]);
        let lights = table(&[(1769, light_row([1.0, 0.5, 0.25, 4.0, 5.0, 1.7]))]);
        let t = Tables { models: &models, fixtures: &fixtures, fx_defs: &fx_defs, fx_lights: &fx_lights, lights: &lights };

        let (csv, _, s) = build(&t, &HashMap::new()).unwrap();
        assert_eq!(csv.lines().nth(1).unwrap(), ",,,9000,2,500,111,,1769,1.0,0.5,0.25,4.0,5.0,1.7,3");
        assert_eq!(s.unparsed, 0);
    }
}
