//! Weather set table: the link between terrain layer kind 3 and `WeatherDef`.
//!
//! zone -> sky chain:
//!   k3 layer id (terrain layer table 0x44) -> weather set record -> weather id (payload +61)
//!   -> WeatherDef slots -> sky id -> SkyDef
//!
//! Evidence: all 3 k3 ids of the Deadlands are records here; id 1108 gives weather 639 -> sky 875, which matches
//! the game by eye. Only checked on that zone. Payload +65 and +69 also hold weather ids (807 and 224 there);
//! what selects them is unknown. The k4 ids are NOT weather ids.
//!
//! The table is FileIndex 0x2E (manifest category 0x6000_0000).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::Path;

pub const WEATHER_SET_FILE_INDEX: u32 = 0x2e;
/// Terrain layer kind whose layer ids are weather set ids.
pub const WEATHER_LAYER_KIND: u32 = 3;
pub const EXPORT_NAME: &str = "weather_set_def.EsoFileData";
/// The sky viewer's zone picker looks for this file name.
pub const ZONE_WEATHER_NAME: &str = "zone_weather_lut.csv";

const RECORD_LEN: usize = 81;
const OFF_WEATHER: [usize; 3] = [61, 65, 69];

/// set id -> the three weather ids (0 = none)
pub type Sets = BTreeMap<u32, [u32; 3]>;
/// weather id -> distinct sky ids, in slot order
pub type WeatherSkies = BTreeMap<u32, Vec<u32>>;

fn be32(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..o + 4).map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

/// (row id, payload) of every record.
fn records(d: &[u8]) -> Result<Vec<(u32, &[u8])>, String> {
    if d.len() < 16 || d[0..4] != [0xFA, 0xFA, 0xEB, 0xEB] {
        return Err("not an EsoFileData table (bad magic)".to_string());
    }
    let count = be32(d, 8).unwrap_or(0);
    let mut out = Vec::new();
    let mut pos = 16;
    for n in 0..count {
        let bad = || format!("entry {}: bad or truncated record at offset {}", n + 1, pos);
        if d.get(pos..pos + 4) != Some(&b"####"[..]) {
            return Err(bad());
        }
        let (Some(key), Some(len)) = (be32(d, pos + 20), be32(d, pos + 28)) else { return Err(bad()) };
        let end = pos + 32 + len as usize;
        out.push((key, d.get(pos + 32..end).ok_or_else(bad)?));
        pos = end;
    }
    Ok(out)
}

pub fn parse(data: &[u8]) -> Result<Sets, String> {
    records(data)?
        .into_iter()
        .map(|(id, r)| {
            if r.len() != RECORD_LEN {
                return Err(format!("weather set {}: {} bytes, expected {}", id, r.len(), RECORD_LEN));
            }
            Ok((id, OFF_WEATHER.map(|o| be32(r, o).unwrap_or(0))))
        })
        .collect()
}

pub fn weather_skies(weather_def: &[u8]) -> Result<WeatherSkies, String> {
    let mut out = WeatherSkies::new();
    for (id, r) in records(weather_def)? {
        let skies: &mut Vec<u32> = out.entry(id).or_default();
        for i in 0..r.get(0x19).copied().unwrap_or(0) as usize {
            let Some(sky) = be32(r, 0x1a + 16 * i) else { break };
            if !skies.contains(&sky) {
                skies.push(sky);
            }
        }
    }
    Ok(out)
}

fn joined(v: Option<&Vec<u32>>) -> String {
    v.map(|v| v.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")).unwrap_or_default()
}

/// `luts/weather_set_lut.csv`: one row per set.
pub fn write_lut(sets: &Sets, weathers: &WeatherSkies, path: &Path) -> Result<usize, String> {
    let mut out = String::from("set_id,weather_id,sky_ids,weather_id_2,sky_ids_2,weather_id_3,sky_ids_3\n");
    for (id, w) in sets {
        out.push_str(&id.to_string());
        for weather in w {
            out.push_str(&format!(",{},{}", weather, joined(weathers.get(weather))));
        }
        out.push('\n');
    }
    fs::write(path, out).map_err(|e| format!("{}: {}", path.display(), e))?;
    Ok(sets.len())
}

/// The zone picker's table: one row per (world, weather area, weather), grouped by zone name, largest area first.
/// `areas` is world id -> (weather set id -> pixels); `names` is world id -> (zone name, world name).
/// Returns the CSV text and the number of zones in it.
pub fn zone_weather_csv(
    areas: &BTreeMap<u32, BTreeMap<u32, u64>>,
    sets: &Sets,
    weathers: &WeatherSkies,
    names: &HashMap<u32, (String, String)>,
) -> (String, usize) {
    let mut found: Vec<(String, u64, u32, u32, String)> = Vec::new(); // zone, pixels, world, set, world name
    for (&world, layers) in areas {
        let (zone, world_name) = names.get(&world).cloned().unwrap_or_default();
        // a world without a zone name still has to be pickable
        let zone = [zone, world_name.clone()]
            .into_iter()
            .find(|n| !n.is_empty())
            .unwrap_or_else(|| format!("World {}", world));
        for (&set, &pixels) in layers {
            found.push((zone.clone(), pixels, world, set, world_name.clone()));
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));

    let mut out = String::from("zone_name,world_name,world_id,layer_id,pixels,weather_slot,weather_id,sky_ids\n");
    let mut zones: Vec<&str> = Vec::new();
    for (zone, pixels, world, set, world_name) in &found {
        let Some(ids) = sets.get(set) else { continue };
        for (slot, weather) in ids.iter().enumerate() {
            let Some(skies) = weathers.get(weather).filter(|s| !s.is_empty()) else { continue };
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{}\n",
                crate::worldlut::csv_field(zone),
                crate::worldlut::csv_field(world_name),
                world,
                set,
                pixels,
                slot + 1,
                weather,
                joined(Some(skies))
            ));
            if zones.last() != Some(&zone.as_str()) {
                zones.push(zone);
            }
        }
    }
    let count = zones.len();
    (out, count)
}

/// Joins `k3_legend.csv` in a world's terrain_layers folder into `zone_sky.csv` beside it, largest area first.
/// Returns the number of rows.
pub fn write_zone_sky(dir: &Path, sets: &Sets, weathers: &WeatherSkies) -> Result<usize, String> {
    let legend = dir.join(format!("k{}_legend.csv", WEATHER_LAYER_KIND));
    let text = fs::read_to_string(&legend).map_err(|e| format!("{}: {}", legend.display(), e))?;
    // columns: layer_id,r,g,b,pixels,...
    let mut layers: Vec<(u32, u64)> = text
        .lines()
        .skip(1)
        .filter_map(|l| {
            let c: Vec<&str> = l.split(',').collect();
            Some((c.first()?.parse().ok()?, c.get(4)?.parse().ok()?))
        })
        .collect();
    layers.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));

    let path = dir.join("zone_sky.csv");
    let io = |e: std::io::Error| format!("{}: {}", path.display(), e);
    let mut f = fs::File::create(&path).map_err(io)?;
    writeln!(f, "layer_id,pixels,weather_id,sky_ids,weather_id_2,sky_ids_2,weather_id_3,sky_ids_3").map_err(io)?;
    for (id, pixels) in &layers {
        write!(f, "{},{}", id, pixels).map_err(io)?;
        match sets.get(id) {
            Some(w) => {
                for weather in w {
                    write!(f, ",{},{}", weather, joined(weathers.get(weather))).map_err(io)?;
                }
            }
            None => write!(f, ",,,,,,").map_err(io)?,
        }
        writeln!(f).map_err(io)?;
    }
    Ok(layers.len())
}
