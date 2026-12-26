//! Sky tables: `--sky-lut` (also part of `--all-luts`) and `--sky-export`.
//!
//! Def tables (file_index = Def type id): SkyDef 0x87, GlobalSkyDef 0x8c, FxWeatherDef 0x93, WeatherDef 0x94.
//! Record layout: ids big endian, floats little endian, a colour is a count byte (3 or 4) + that many floats.
//! Offsets are from the record payload start. Field names follow the values seen; some roles are guesses.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::Path;

use crate::archive::{self, Archive};
use crate::oodle1::expand_gr2;
use crate::{manifest, model_export};

pub const SKY_DEF: u32 = 0x87;
pub const GLOBAL_SKY_DEF: u32 = 0x8c;
pub const FX_WEATHER_DEF: u32 = 0x93;
pub const WEATHER_DEF: u32 = 0x94;

/// Manifest Index of the sky dome model (SKY_DAY_DomeTemplate). It may move with a game patch, so any
/// referenced entry that holds a mesh of that name is also accepted.
const SKY_DOME_INDEX: u32 = 610299;
const SKY_DOME_FILE: &str = "sky_dome.gr2";

/// (file_index, label, file name in export/sky/)
pub const TABLES: [(u32, &str, &str); 4] = [
    (SKY_DEF, "SkyDef", "sky_def.EsoFileData"),
    (GLOBAL_SKY_DEF, "GlobalSkyDef", "global_sky_def.EsoFileData"),
    (FX_WEATHER_DEF, "FxWeatherDef", "fx_weather_def.EsoFileData"),
    (WEATHER_DEF, "WeatherDef", "weather_def.EsoFileData"),
];

const TIMES: [&str; 3] = ["day", "twilight", "night"];
const CLOUD_TEX: [usize; 3] = [0x349, 0x390, 0x3d7];
/// reflection cubemap, extra texture (stars and the like), background (zero in most skies)
const OTHER_TEX: [usize; 3] = [0x2fd, 0x302, 0x41e];
const GLOBAL_TEX: [usize; 12] = [0x19, 0x2d, 0x36, 0x3a, 0x4e, 0x52, 0x66, 0x1ae, 0x1b2, 0x1b6, 0x1ba, 0x1be];

/// The four tables, in the order of `TABLES`.
pub type Tables = [Vec<u8>; 4];

fn be32(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..o + 4).map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn le_f32(b: &[u8], o: usize) -> Option<f32> {
    b.get(o..o + 4).map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// (row id, payload) of every record.
fn records(d: &[u8]) -> Result<Vec<(u32, &[u8])>, String> {
    if d.len() < 16 || d[0..4] != [0xFA, 0xFA, 0xEB, 0xEB] {
        return Err("not an EsoFileData table (bad magic)".to_string());
    }
    let count = be32(d, 8).unwrap() as usize;
    let mut out = Vec::new();
    let mut pos = 16;
    for n in 0..count {
        if d.get(pos..pos + 4) != Some(&b"####"[..]) {
            return Err(format!("entry {}: expected '####' at offset {}", n + 1, pos));
        }
        let (Some(key), Some(len)) = (be32(d, pos + 20), be32(d, pos + 28)) else {
            return Err(format!("entry {}: truncated header", n + 1));
        };
        let end = pos + 32 + len as usize;
        let Some(payload) = d.get(pos + 32..end) else {
            return Err(format!("entry {}: payload runs past the end of the file", n + 1));
        };
        out.push((key, payload));
        pos = end;
    }
    Ok(out)
}

/// A tagged colour as `r g b [a]`, empty when the tag is not 3 or 4.
fn colour(r: &[u8], o: usize) -> String {
    match r.get(o) {
        Some(&n @ (3 | 4)) => (0..n as usize)
            .filter_map(|i| le_f32(r, o + 1 + 4 * i))
            .map(|f| format!("{:.4}", f))
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

fn num(r: &[u8], o: usize) -> String {
    le_f32(r, o).map(|f| format!("{}", f)).unwrap_or_default()
}

/// Every texture FileIndex referenced, with who references it.
pub fn texture_refs(t: &Tables) -> Result<BTreeMap<u32, BTreeSet<&'static str>>, String> {
    let mut out: BTreeMap<u32, BTreeSet<&'static str>> = BTreeMap::new();
    let mut add = |fi: Option<u32>, who: &'static str| {
        if let Some(fi) = fi.filter(|&f| f != 0) {
            out.entry(fi).or_default().insert(who);
        }
    };
    for (_, r) in records(&t[0])? {
        for o in CLOUD_TEX { add(be32(r, o), "cloud"); }
        for o in OTHER_TEX { add(be32(r, o), "sky_other"); }
        // byte 0x46d = count of 15-byte entries that end the record, each starting with a FileIndex
        for i in 0..r.get(0x46d).copied().unwrap_or(0) as usize {
            add(be32(r, 0x46e + 15 * i), "sky_list");
        }
    }
    for (_, r) in records(&t[1])? {
        for o in GLOBAL_TEX { add(be32(r, o), "global_sky"); }
        // the last five references end the record
        if r.len() >= 20 {
            for i in 0..5 { add(be32(r, r.len() - 20 + 4 * i), "global_sky"); }
        }
    }
    for (_, r) in records(&t[2])? {
        add(be32(r, 0x1e), "fx_weather");
        add(be32(r, 0x74), "fx_weather");
    }
    Ok(out)
}

/// Writes sky_lut.csv, weather_lut.csv and sky_textures_lut.csv into `dir`.
pub fn write_luts(t: &Tables, rows: &model_export::RowMap, dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("failed to create '{}': {}", dir.display(), e))?;
    let create = |name: &str| -> Result<std::io::BufWriter<fs::File>, String> {
        fs::File::create(dir.join(name)).map(std::io::BufWriter::new).map_err(|e| format!("{}: {}", name, e))
    };
    let io = |e: std::io::Error| format!("write failed: {}", e);

    // sky_lut.csv: one row per sky per time of day
    let skies = records(&t[0])?;
    let mut f = create("sky_lut.csv")?;
    writeln!(f, "sky_id,time,sun_rgb,sun_strength,ambient_sky_rgb,ambient_ground_rgb,ambient_strength,fill_rgb,fill_strength,fog_rgb,fog_sun_rgb,fog_start,fog_end,fog_density,cloud1_fi,cloud1_rgba,cloud2_fi,cloud2_rgba,cloud3_fi,cloud3_rgba").map_err(io)?;
    for &(id, r) in &skies {
        for (i, time) in TIMES.iter().enumerate() {
            let l = 0x225 + i * 72;
            let g = 0x171 + i * 46;
            write!(f, "{},{},{},{},{},{},{},{},{},{},{},{},{},{}", id, time,
                colour(r, l), num(r, l + 13), colour(r, l + 17), colour(r, l + 30), num(r, l + 43), colour(r, l + 47), num(r, l + 60),
                colour(r, g), colour(r, g + 13), num(r, g + 26), num(r, g + 30), num(r, g + 34)).map_err(io)?;
            for (tex, col) in CLOUD_TEX.iter().zip([0x34d, 0x394, 0x3db]) {
                write!(f, ",{},{}", be32(r, *tex).unwrap_or(0), colour(r, col + i * 17)).map_err(io)?;
            }
            writeln!(f).map_err(io)?;
        }
    }
    f.flush().map_err(io)?;

    // weather_lut.csv: byte 0x19 = slot count, then 16-byte slots
    let weathers = records(&t[3])?;
    let mut f = create("weather_lut.csv")?;
    writeln!(f, "weather_id,slot,sky_id,id2,param,weight").map_err(io)?;
    for &(id, r) in &weathers {
        for i in 0..r.get(0x19).copied().unwrap_or(0) as usize {
            let o = 0x1a + 16 * i;
            let (Some(sky), Some(id2)) = (be32(r, o), be32(r, o + 4)) else { break };
            writeln!(f, "{},{},{},{},{},{}", id, i, sky, id2, num(r, o + 8), num(r, o + 12)).map_err(io)?;
        }
    }
    f.flush().map_err(io)?;

    let refs = texture_refs(t)?;
    let mut f = create("sky_textures_lut.csv")?;
    writeln!(f, "file_index,index,used_by").map_err(io)?;
    for (fi, who) in &refs {
        let idx = rows.get(fi).map(|v| v.iter().map(|r| r.index.to_string()).collect::<Vec<_>>().join(" ")).unwrap_or_default();
        writeln!(f, "{},{},{}", fi, idx, who.iter().copied().collect::<Vec<_>>().join(" ")).map_err(io)?;
    }
    f.flush().map_err(io)?;

    println!("Wrote {} skies, {} weathers and {} texture references -> {}", skies.len(), weathers.len(), refs.len(), dir.display());
    Ok(())
}

/// The sky dome mesh with its sections decompressed, if `raw` is that model.
fn sky_dome(raw: &[u8]) -> Option<Vec<u8>> {
    let gr2 = expand_gr2(raw);
    gr2.windows(16).any(|w| w == &b"SKY_DAY_DomeTemp"[..]).then(|| gr2.into_owned())
}

/// `--sky-export`: the four tables, every referenced texture, sky_textures.csv and the sky dome mesh, all
/// in one flat folder.
/// Re-running skips textures that are already there.
pub fn export(archive: &Archive, t: &Tables, rows: &model_export::RowMap, dest: &Path, dry_run: bool) -> Result<(), String> {
    let mut refs = texture_refs(t)?;
    let wanted: HashSet<u32> = refs.keys().copied().collect();
    let mut found = model_export::lookup_file_indexes(rows, &wanted);

    // Every candidate entry of a FileIndex is exported; the viewer picks the usable one.
    let mut by_index: HashMap<u32, u32> = HashMap::new(); // manifest Index -> FileIndex
    let mut unavailable = 0usize;
    for (fi, list) in &found {
        for r in list {
            if r.arch >= manifest::UNAVAILABLE_ARCHIVE_THRESHOLD { unavailable += 1; continue; }
            by_index.insert(r.index, *fi);
        }
    }
    let mut idxs: Vec<u32> = by_index.keys().copied().filter(|i| !dest.join(format!("{}.dds", i)).exists()).collect();
    let dome_path = dest.join(SKY_DOME_FILE);
    if !dome_path.exists() && !idxs.contains(&SKY_DOME_INDEX) {
        idxs.push(SKY_DOME_INDEX);
    }
    idxs.sort_unstable();
    println!("{} FileIndexes referenced, {} found, {} entries to read ({} in unavailable archives).",
        refs.len(), found.len(), idxs.len(), unavailable);
    if dry_run {
        crate::print_plan(archive, "sky texture", &idxs);
        return Ok(());
    }

    fs::create_dir_all(dest).map_err(|e| format!("failed to create '{}': {}", dest.display(), e))?;
    for ((_, label, name), data) in TABLES.iter().zip(t.iter()) {
        fs::write(dest.join(name), data).map_err(|e| format!("{}: {}", label, e))?;
    }

    let (mut written, mut skipped, mut failed) = (0usize, 0usize, 0usize);
    // textures used by the models in the skies' lists, read in a second pass
    let mut model_refs: HashSet<u32> = HashSet::new();
    archive.read_each(&idxs, |e, data| {
        let fi = by_index.get(&e.index).copied().unwrap_or(0);
        let raw = match data {
            Ok(raw) => raw,
            Err(err) => {
                eprintln!("  FileIndex {}: {}", fi, err);
                failed += 1;
                return;
            }
        };
        if let Some(gr2) = sky_dome(&raw) {
            if let Err(err) = fs::write(&dome_path, gr2) {
                eprintln!("  {}: {}", SKY_DOME_FILE, err);
            }
            return;
        }
        let listed = refs.get(&fi).is_some_and(|who| who.contains("sky_list"));
        let textures: Vec<u32> = if listed && !raw.starts_with(b"DDS ") {
            model_export::texture_ref_sets(&raw).into_iter().flatten().filter(|&f| f != 0).collect()
        } else {
            Vec::new()
        };
        if !textures.is_empty() {
            println!("  FileIndex {}: model_{}.gr2 uses textures {:?}", fi, e.index, textures);
            model_refs.extend(textures);
            if let Err(err) = fs::write(dest.join(format!("model_{}.gr2", e.index)), expand_gr2(&raw)) {
                eprintln!("  {}: {}", e.index, err);
            }
            return;
        }
        let copy = listed.then(|| raw.clone());
        match archive::dds_from_bytes(raw) {
            Ok(dds) => match fs::write(dest.join(format!("{}.dds", e.index)), dds) {
                Ok(()) => written += 1,
                Err(err) => eprintln!("  {}: {}", e.index, err),
            },
            Err(why) => {
                // keep listed files of unknown kind so they can be looked at
                if let Some(bytes) = copy {
                    println!("  FileIndex {}: list_{}.bin, {}", fi, e.index, why);
                    let _ = fs::write(dest.join(format!("list_{}.bin", e.index)), bytes);
                }
                skipped += 1;
            }
        }
    });

    let found_models = model_export::lookup_file_indexes(rows, &model_refs);
    let mut more: Vec<u32> = Vec::new();
    for (fi, list) in &found_models {
        refs.entry(*fi).or_default().insert("sky_model");
        for r in list.iter().filter(|r| r.arch < manifest::UNAVAILABLE_ARCHIVE_THRESHOLD) {
            if !dest.join(format!("{}.dds", r.index)).exists() {
                more.push(r.index);
            }
        }
        found.insert(*fi, list.clone());
    }
    more.sort_unstable();
    more.dedup();
    archive.read_each(&more, |e, data| match data.and_then(archive::dds_from_bytes) {
        Ok(dds) => match fs::write(dest.join(format!("{}.dds", e.index)), dds) {
            Ok(()) => written += 1,
            Err(err) => eprintln!("  {}: {}", e.index, err),
        },
        Err(err) => {
            eprintln!("  model texture entry {}: {}", e.index, err);
            failed += 1;
        }
    });
    if !dome_path.exists() {
        eprintln!("Warning: the sky dome mesh was not found; the viewer will use an approximate one.");
    }

    let csv = dest.join("sky_textures.csv");
    let mut out = String::from("file_index,index,file,used_by\n");
    for (fi, who) in &refs {
        let who = who.iter().copied().collect::<Vec<_>>().join(" ");
        for r in found.get(fi).into_iter().flatten() {
            let name = format!("{}.dds", r.index);
            if dest.join(&name).exists() {
                out.push_str(&format!("{},{},{},{}\n", fi, r.index, name, who));
            }
        }
    }
    fs::write(&csv, out).map_err(|e| format!("{}: {}", csv.display(), e))?;
    println!("Wrote {} new texture(s), skipped {} non-texture entr(ies), {} could not be read -> {}",
        written, skipped, failed, dest.display());
    Ok(())
}
