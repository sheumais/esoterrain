//! Turn placement JSON files into a Blender scene made of *references*.
//!
//! Pipeline:
//!   1. Read one or more placement JSONs (world `placement.json` and/or `cell_x#_z#.json`).
//!   2. Export every distinct model (`model_type_id` == MNF FileIndex) through `model_export::run_batch`
//!      (each needed archive is dumped once, not one `-f` call per file), skipping models whose
//!      `<index>.obj` is already in the models folder.
//!   3. Write `<name>.json` (compact data) and `<name>.py` (Blender import script).
//!      Models can exist in several versions (see `model_export`: alliance banner/shield sets and automatically
//!      detected overlapping meshes, exported as `<index>_<label>.obj`).
//!      * Normal scene: a placement of a multi-version model becomes a collection holding one instance per
//!        version, all in the same spot. Only the first version (or the `--alliance` one) is visible; you pick the
//!        right one per piece in Blender by hiding/unhiding.
//!      * Grid scene (`--scene-grid`, `<name>_grid.py`): every model once in a grid cell, all its versions stacked
//!        vertically in that cell, for looking at everything at a glance.
//!
//! Also writes `<name>_models.csv`: one row per texture slot of every model in the scene (model/mesh names, material,
//! texture FileIndex / manifest index, the original `I:\dev\...` texture paths and other strings stored in the .gr2).
//! It is written even when no OBJ could be exported.
//!
//! The .mtl files carry `# alpha_mode mask|blend` lines (written by `model_export`); the Blender scripts read them
//! and set cutout (mask) or blended materials accordingly.
//!
//! In Blender the script imports each unique OBJ once into its own hidden collection and then
//! creates one *collection-instance empty* per placement.
//! The library copies are spread out in a grid for inspection (`LIBRARY_GRID` in the script); each version collection's
//! `instance_offset` is set to its grid displacement, so the instances still sit exactly where they are placed. Edit a model once and every instance
//! follows; the scene stays light because geometry exists only once per model.

use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::model_export::{self, ModelDetails, Options};
use crate::scene_clutter::Clutter;
use crate::terrain_layers::WaterBody;
use crate::zone_lights::{self, Light, Source};

#[derive(Debug, Clone)]
struct Inst {
    model: u32,
    pos: [f64; 3],
    rot: [f64; 3],
}


fn parse_cell_name(path: &Path) -> Option<(i64, i64)> {
    let stem = path.file_stem()?.to_str()?;
    let rest = stem.strip_prefix("cell_x")?;
    let (x, z) = rest.split_once("_z")?;
    Some((x.parse().ok()?, z.parse().ok()?))
}

fn collect_json_files(inputs: &[String]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for s in inputs {
        let p = Path::new(s);
        if p.is_dir() {
            let mut found: Vec<PathBuf> = walkdir::WalkDir::new(p)
                .into_iter()
                .filter_map(Result::ok)
                .map(|e| e.into_path())
                .filter(|f| {
                    f.is_file()
                        && f.extension().and_then(|e| e.to_str()).map_or(false, |e| e.eq_ignore_ascii_case("json"))
                })
                .collect();
            found.sort();
            out.extend(found);
        } else {
            out.push(p.to_path_buf());
        }
    }
    out
}

fn load_instances(files: &[PathBuf], cell_size: f64) -> (Vec<Inst>, usize, usize) {
    let mut all = Vec::new();
    let (mut used, mut skipped) = (0usize, 0usize);
    for f in files {
        let parsed = fs::read_to_string(f).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
        let Some(v) = parsed else { eprintln!("  Skipping unreadable JSON: {}", f.display()); skipped += 1; continue };
        let Some(arr) = v.get("instances").and_then(|i| i.as_array()) else { skipped += 1; continue };

        let (ox, oz) = match parse_cell_name(f) {
            Some((cx, cz)) => (cx as f64 * cell_size, cz as f64 * cell_size),
            None => (0.0, 0.0),
        };
        for i in arr {
            let g = |k: &str| i.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0);
            let Some(model) = i.get("model_type_id").and_then(|x| x.as_u64()) else { continue };
            all.push(Inst {
                model: model as u32,
                pos: [g("pos_x") + ox, g("pos_y"), g("pos_z") + oz],
                rot: [g("rot_x"), g("rot_y"), g("rot_z")],
            });
        }
        used += 1;
    }
    (all, used, skipped)
}

fn hex_bytes(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

/// Placed lights from the `extra_section` of the same JSON files, in world space.
fn load_lights(files: &[PathBuf], cell_size: f64) -> Vec<Light> {
    let mut all = Vec::new();
    for f in files {
        let parsed = fs::read_to_string(f).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
        let Some(v) = parsed else { continue };
        if v.get("instances").is_none() {
            continue;
        }
        let source = match parse_cell_name(f) {
            Some((x, z)) => Source::Cell(x as u32, z as u32),
            None => Source::World,
        };
        let Some(hex) = v.pointer("/extra_section/hex").and_then(|h| h.as_str()) else {
            eprintln!("  No light data in {} (re-export it to get its lights).", f.display());
            continue;
        };
        let block = hex_bytes(hex).ok_or_else(|| "bad hex".to_string());
        match block.and_then(|b| zone_lights::parse_block(&b, source).and_then(|(l, len)| {
            if len == b.len() { Ok(l) } else { Err(format!("{} unread byte(s)", b.len() - len)) }
        })) {
            Ok(mut l) => {
                zone_lights::to_world(&mut l, cell_size);
                all.append(&mut l);
            }
            Err(e) => eprintln!("  Lights not read from {}: {}", f.display(), e),
        }
    }
    all
}

fn default_name(inputs: &[String]) -> String {
    for s in inputs {
        for c in Path::new(s).components() {
            let c = c.as_os_str().to_string_lossy();
            if c.starts_with("world_") {
                return format!("scene_{}", c);
            }
        }
    }
    "scene".to_string()
}

/// World id from a `world_0x<hex>` folder in any of the inputs (the same folders `default_name` looks for).
pub fn world_of(inputs: &[String]) -> Option<u32> {
    for s in inputs {
        for c in Path::new(s).components() {
            let c = c.as_os_str().to_string_lossy();
            if let Some(h) = c.strip_prefix("world_0x") {
                if let Ok(w) = u32::from_str_radix(h, 16) { return Some(w); }
            }
        }
    }
    None
}

fn water_json(water: &[WaterBody]) -> Value {
    Value::Array(water.iter().map(|b| json!({
        "id": b.id, "y": b.height, "lava": b.lava, "cell": b.cell, "rects": b.rects,
    })).collect())
}

fn plain_abs(p: &Path) -> String {
    let c = fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let s = c.to_string_lossy().into_owned();
    s.strip_prefix(r"\\?\").map(|r| r.to_string()).unwrap_or(s)
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn csv_line(fields: &[String]) -> String {
    let mut s = fields.iter().map(|f| csv_field(f)).collect::<Vec<_>>().join(",");
    s.push('\n');
    s
}

fn file_name_of(path: &str) -> String {
    path.rsplit(['\\', '/']).next().unwrap_or(path).to_string()
}

/// Which debug collection a model belongs in, judged by its mesh names and texture paths; None = normal scenery.
///   invisible_walls: a `collision\invisible` path or a `CLN_` volume name (the rule `--invisible-walls` uses)
///   blockout: art under `\BlockOut\`, or a test mesh such as `GEN_TST_YellowBox001`
fn debug_group(strings: &[&str]) -> Option<&'static str> {
    let low: Vec<String> = strings.iter().map(|s| s.to_ascii_lowercase().replace('\\', "/")).collect();
    let part = |f: fn(&str) -> bool| low.iter().any(|s| s.split('|').any(f));
    if low.iter().any(|s| s.contains("collision/invisible")) || part(|p| p.starts_with("cln_")) {
        Some("invisible_walls")
    } else if low.iter().any(|s| s.contains("/blockout/")) || part(|p| p.starts_with("gen_tst_")) {
        Some("blockout")
    } else {
        None
    }
}

const MODELS_CSV_HEADER: &str = "model_id,model_id_hex,status,mnf_index,gr2_file,gr2_bytes,placements,obj_files,\
gr2_from_file_name,model_names,mesh_names,vertex_count,triangle_count,bbox_min,bbox_max,bone_count,art_tool,exporter,\
material_index,material_name,material_type,alpha_mode,two_sided,used_by_meshes,\
map_usage,texture_file_index,texture_mnf_index,texture_file,texture_exported,original_path,original_file_name,\
texture_from_file_name,material_other_strings,other_paths\n";

/// Writes `<scene>_models.csv`: one row per texture slot of every model the scene references (a model with no
/// textures gets one row). Model columns repeat on each row of the model, so the file can be filtered and sorted
/// freely. Everything is read from the model .gr2 files (one streaming pass over the archive).
/// Returns (models, rows). `debug` receives the models that are editor helpers rather than scenery (see `debug_group`).
fn write_models_csv(
    path: &Path,
    ids: &BTreeSet<u32>,
    index_of: &HashMap<u32, u32>,
    placements: &HashMap<u32, usize>,
    exported: &HashMap<u32, Vec<Version>>,
    mo: &Options,
    debug: &mut HashMap<u32, &'static str>,
) -> Result<(usize, usize), String> {
    // 1. Read every model file once; keep only the details (not the bytes).
    let mut mnf: Vec<u32> = index_of.values().copied().collect();
    mnf.sort_unstable();
    mnf.dedup();
    // MNF index -> (file size, details if the file parsed, path-like strings of the raw bytes if it did not)
    let mut read: HashMap<u32, (usize, Option<ModelDetails>, Vec<String>)> = HashMap::new();
    mo.archive.read_each(&mnf, |e, data| {
        if let Ok(blob) = data {
            let details = model_export::model_details(&blob);
            let raw = if details.is_none() { model_export::path_like_strings(&blob) } else { Vec::new() };
            read.insert(e.index, (blob.len(), details, raw));
        }
    });

    for (id, mnf_index) in index_of {
        let Some((_, details, raw)) = read.get(mnf_index) else { continue };
        let mut strings: Vec<&str> = raw.iter().map(String::as_str).collect();
        if let Some(d) = details {
            strings.push(&d.from_file_name);
            strings.extend(d.models.iter().chain(&d.meshes).chain(&d.other_paths).map(String::as_str));
            for x in d.materials.iter().flat_map(|m| &m.maps) {
                strings.push(&x.original_path);
                strings.push(&x.from_file_name);
            }
        }
        if let Some(group) = debug_group(&strings) {
            debug.insert(*id, group);
        }
    }

    // 2. MNF index of every texture they use (the name of the exported <index>.dds / .png).
    let tex_ids: HashSet<u32> = read
        .values()
        .filter_map(|(_, d, _)| d.as_ref())
        .flat_map(|d| d.materials.iter().flat_map(|m| m.maps.iter().map(|x| x.file_index)))
        .filter(|fi| *fi != 0)
        .collect();
    let tex_rows = model_export::lookup_file_indexes(mo.manifest, &tex_ids);

    // 3. Rows.
    let mut out = String::from(MODELS_CSV_HEADER);
    let mut rows = 0usize;
    for id in ids {
        let mut base: Vec<String> = vec![id.to_string(), format!("0x{:08X}", id)];
        let mnf_index = index_of.get(id).copied();
        let entry = mnf_index.and_then(|i| read.get(&i));
        let status = match (mnf_index, entry) {
            (None, _) => "not_in_manifest",
            (Some(_), None) => "unreadable",
            (Some(_), Some((_, None, _))) => "unparsed",
            _ => "ok",
        };
        let obj_files = exported.get(id).map(|v| v.iter().map(|(_, f)| f.as_str()).collect::<Vec<_>>().join(";")).unwrap_or_default();
        base.push(status.to_string());
        base.push(mnf_index.map(|i| i.to_string()).unwrap_or_default());
        base.push(mnf_index.map(|i| format!("{}.gr2", i)).unwrap_or_default());
        base.push(entry.map(|e| e.0.to_string()).unwrap_or_default());
        base.push(placements.get(id).copied().unwrap_or(0).to_string());
        base.push(obj_files);

        let details = entry.and_then(|e| e.1.as_ref());
        let v3 = |v: [f32; 3]| format!("{:.3} {:.3} {:.3}", v[0], v[1], v[2]);
        match details {
            Some(d) => {
                base.push(d.from_file_name.clone());
                base.push(d.models.join(";"));
                base.push(d.meshes.join(";"));
                base.push(d.vertices.to_string());
                base.push(d.triangles.to_string());
                base.push(d.bbox.map(|b| v3(b.0)).unwrap_or_default());
                base.push(d.bbox.map(|b| v3(b.1)).unwrap_or_default());
                base.push(d.bones.to_string());
                base.push(d.art_tool.clone());
                base.push(d.exporter.clone());
            }
            None => base.extend((0..10).map(|_| String::new())),
        }
        let other_paths = match (details, entry) {
            (Some(d), _) => d.other_paths.join(";"),
            (None, Some(e)) => e.2.join(";"),
            _ => String::new(),
        };

        // One row per (material, map); a material without maps and a model without materials still get a row.
        let mut emit = |mat: Vec<String>, map: Vec<String>, extra: String| {
            let mut row = base.clone();
            row.extend(mat);
            row.extend(map);
            row.push(extra);
            row.push(other_paths.clone());
            out.push_str(&csv_line(&row));
            rows += 1;
        };
        let no_mat = || vec![String::new(); 6];
        let no_map = || vec![String::new(); 8];
        match details {
            Some(d) if !d.materials.is_empty() => {
                for (mi, m) in d.materials.iter().enumerate() {
                    let mat = vec![
                        mi.to_string(),
                        m.name.clone(),
                        m.type_name.clone(),
                        m.alpha.to_string(),
                        m.two_sided.map(|b| b.to_string()).unwrap_or_default(),
                        m.meshes.join(";"),
                    ];
                    let extra = m.strings.iter().map(|(k, v)| format!("{}={}", k, v)).collect::<Vec<_>>().join(";");
                    if m.maps.is_empty() {
                        emit(mat, no_map(), extra);
                        continue;
                    }
                    for x in &m.maps {
                        let tex_idx = tex_rows.get(&x.file_index).and_then(|r| r.first()).map(|r| r.index);
                        let exported_png = tex_idx.map_or(false, |i| mo.out_root.join(format!("{}.png", i)).exists());
                        let original_name = if x.original_path.is_empty() { x.from_file_name.as_str() } else { x.original_path.as_str() };
                        let map = vec![
                            x.usage.clone(),
                            if x.file_index != 0 { x.file_index.to_string() } else { String::new() },
                            tex_idx.map(|i| i.to_string()).unwrap_or_default(),
                            tex_idx.map(|i| format!("{}.dds", i)).unwrap_or_default(),
                            if tex_idx.is_some() { (if exported_png { "yes" } else { "no" }).to_string() } else { String::new() },
                            x.original_path.clone(),
                            file_name_of(original_name),
                            x.from_file_name.clone(),
                        ];
                        emit(mat.clone(), map, extra.clone());
                    }
                }
            }
            _ => emit(no_mat(), no_map(), String::new()),
        }
    }
    fs::write(path, out).map_err(|e| format!("Failed to write '{}': {}", path.display(), e))?;
    Ok((ids.len(), rows))
}

pub struct SceneArgs<'a> {
    pub inputs: &'a [String],
    pub cell_size: f64,
    pub name: Option<&'a str>,
    pub script_only: bool,
    pub scenes_dir: &'a Path,
    /// Which version of a multi-version model starts visible (a label such as "daggerfall" or a mesh name).
    /// None / "all" = the first version of each model.
    pub alliance: Option<&'a str>,
    /// Write a viewing grid of every model (all versions stacked vertically in one cell) instead of a placed scene.
    pub grid: bool,
    /// Water/lava bodies of the world (`terrain_layers::water_bodies`); empty = none. Placed scene only.
    pub water: &'a [WaterBody],
    /// Ground foliage (`scene_clutter::load`). Placed scene only.
    pub clutter: Option<&'a Clutter>,
}

/// One OBJ of a model: (label, file name).
type Version = (String, String);

/// The versions to use for a model. If any labelled OBJ exists those are the versions (a leftover combined
/// `<index>.obj` from an older export is ignored); otherwise the plain OBJ is the single version.
fn versions_of(files: &[(Option<&'static str>, String)]) -> Vec<Version> {
    let mut v: Vec<Version> = files
        .iter()
        .filter_map(|(l, f)| (*l).map(|l| (l.to_string(), f.clone())))
        .collect();
    if v.is_empty() {
        v = files.iter().take(1).map(|(_, f)| ("default".to_string(), f.clone())).collect();
    }
    v
}

fn versions_json(v: &[Version]) -> Value {
    Value::Array(v.iter().map(|(l, f)| json!([l, f])).collect())
}

pub fn run(a: &SceneArgs, mo: &Options) -> Result<PathBuf, String> {
    let default_label: Option<&str> = match a.alliance.map(str::trim) {
        None | Some("") => None,
        Some(x) if x.eq_ignore_ascii_case("all") => None,
        Some(x) => Some(x),
    };

    let files = collect_json_files(a.inputs);
    if files.is_empty() {
        return Err("No placement JSON files found for --scene.".into());
    }
    let (insts, used, skipped) = load_instances(&files, a.cell_size);
    println!("Read {} placement file(s) ({} skipped as non-placement), {} instance(s).", used, skipped, insts.len());
    if insts.is_empty() {
        return Err("No instances found.".into());
    }

    let ids: BTreeSet<u32> = insts.iter().map(|i| i.model).collect();
    println!("{} distinct model(s) referenced.", ids.len());

    let rows = model_export::lookup_file_indexes(mo.manifest, &ids.iter().copied().collect());

    let mut index_of: HashMap<u32, u32> = HashMap::new();
    let mut not_in_manifest = 0usize;
    for id in &ids {
        match rows.get(id).and_then(|r| r.first()) {
            Some(r) => { index_of.insert(*id, r.index); }
            None => { eprintln!("  Model FileIndex 0x{:08X} ({}) not in manifest; its instances will be dropped.", id, id); not_in_manifest += 1; }
        }
    }

    // A model counts as exported if it has a plain OBJ or per-version OBJs.
    let todo: Vec<u32> = ids.iter().copied()
        .filter(|id| index_of.get(id).map_or(false, |i| model_export::exported_objs(mo.out_root, *i).is_empty()))
        .collect();
    println!("{} model(s) already exported, {} to export{}.",
        index_of.len() - todo.len(), todo.len(), if not_in_manifest > 0 { format!(", {} unknown", not_in_manifest) } else { String::new() });

    if mo.dry_run {
        for id in &todo { println!("  would export 0x{:x} ({})", id, id); }
        println!("\nDry run: no models exported, no scene files written.");
        return Ok(PathBuf::new());
    }

    if !a.script_only {
        for (id, r) in model_export::run_batch(&todo, mo) {
            match r {
                Ok(s) => println!("  0x{:x}: {} texture(s), {} missing", id, s.textures_found, s.textures_missing),
                Err(e) => eprintln!("  0x{:x}: {}", id, e),
            }
        }
    }

    // The OBJ versions of every model that has been exported.
    let exported: HashMap<u32, Vec<Version>> = ids.iter()
        .filter_map(|id| {
            let f = model_export::exported_objs(mo.out_root, *index_of.get(id)?);
            if f.is_empty() { None } else { Some((*id, versions_of(&f))) }
        })
        .collect();
    // One CSV with the details of every model in the scene: names, texture slots, original file paths, ...
    // Written before anything can bail out for lack of OBJs, so it exists whenever the models could be read.
    let mut debug: HashMap<u32, &'static str> = HashMap::new();
    {
        let mut placements: HashMap<u32, usize> = HashMap::new();
        for i in &insts {
            *placements.entry(i.model).or_default() += 1;
        }
        let _ = fs::create_dir_all(a.scenes_dir);
        let csv_name = a.name.map(|s| s.to_string()).unwrap_or_else(|| default_name(a.inputs));
        let csv_path = a.scenes_dir.join(format!("{}_models.csv", csv_name));
        match write_models_csv(&csv_path, &ids, &index_of, &placements, &exported, mo, &mut debug) {
            Ok((models, rows)) => println!("Model details -> {} ({} model(s), {} row(s))", csv_path.display(), models, rows),
            Err(e) => eprintln!("Warning: model details csv not written: {}", e),
        }
    }

    if exported.is_empty() {
        return Err("No model has an exported OBJ; nothing to write.".to_string());
    }
    let multi = exported.values().filter(|v| v.len() > 1).count();
    println!("{} model(s) have an OBJ, {} of them in several versions.", exported.len(), multi);
    if let Some(d) = default_label {
        let hit = exported.values().any(|v| v.iter().any(|(l, _)| l.eq_ignore_ascii_case(d)));
        if !hit && multi > 0 {
            println!("No model has a version called '{}'; showing the first version of each.", d);
        }
    }

    fs::create_dir_all(a.scenes_dir).map_err(|e| format!("Failed to create '{}': {}", a.scenes_dir.display(), e))?;
    let base_name = a.name.map(|s| s.to_string()).unwrap_or_else(|| default_name(a.inputs));
    let models_abs = plain_abs(mo.out_root);

    let (name, template, sidecar): (String, &str, Value) = if a.grid {
        // Grid: every model once; all of its versions stacked vertically in its cell.
        let mut list: Vec<(u32, &Vec<Version>)> = exported.iter().map(|(k, v)| (*k, v)).collect();
        list.sort_by_key(|(k, _)| *k);
        let models: Vec<Value> = list.iter().map(|(id, v)| json!([id, versions_json(v)])).collect();
        println!("\nGrid of {} model(s) ({} with several versions stacked).", models.len(), multi);
        (format!("{}_grid", base_name), GRID_TEMPLATE, json!({ "models": models }))
    } else {
        // Placed scene: one entry per model, plus the instances. Multi-version models become a choice collection
        // per placement in Blender, showing only the default version.
        let mut models = serde_json::Map::new();
        for (id, v) in &exported {
            let show = default_label
                .and_then(|d| v.iter().position(|(l, _)| l.eq_ignore_ascii_case(d)))
                .unwrap_or(0);
            models.insert(id.to_string(), json!({ "show": show, "versions": versions_json(v), "debug": debug.get(id) }));
        }
        let kept: Vec<&Inst> = insts.iter().filter(|i| exported.contains_key(&i.model)).collect();
        let dropped = insts.len() - kept.len();
        println!("\n[{}] {} model(s) have an OBJ; {} instance(s) kept, {} dropped (model missing).", base_name, models.len(), kept.len(), dropped);
        if kept.is_empty() {
            return Err("No instances have an exported OBJ; nothing to write.".to_string());
        }
        let n_debug = kept.iter().filter(|i| debug.contains_key(&i.model)).count();
        println!("{} placement(s) are debug entities (invisible walls / blockout); they get their own collections.", n_debug);
        let placements_with_choice = kept.iter().filter(|i| exported.get(&i.model).map_or(false, |v| v.len() > 1)).count();
        if placements_with_choice > 0 {
            println!("{} placement(s) have several versions: only the first is visible, pick the right one in Blender.", placements_with_choice);
        }
        let inst_json: Vec<Value> = kept.iter().map(|i| json!([i.model, i.pos[0], i.pos[1], i.pos[2], i.rot[0], i.rot[1], i.rot[2]])).collect();
        let mut side = json!({ "models": Value::Object(models), "instances": inst_json });
        if !a.water.is_empty() {
            let rects: usize = a.water.iter().map(|b| b.rects.len()).sum();
            println!("{} water/lava body(ies), {} rectangle(s), written to the scene.", a.water.len(), rects);
            side["water"] = water_json(a.water);
        }
        let lights = load_lights(&files, a.cell_size);
        if !lights.is_empty() {
            println!("{} light(s) written to the scene.", lights.len());
            // x, y, z, r, g, b, value_76, effective radius, value_84
            side["lights"] = Value::Array(lights.iter().map(|l| json!([
                l.pos[0], l.pos[1], l.pos[2], l.rgb[0], l.rgb[1], l.rgb[2],
                l.value_76, l.radius * l.radius_scale, l.value_84,
            ])).collect());
        }
        if let Some(c) = a.clutter {
            let atlas_name = format!("{}_foliage.dds", base_name);
            fs::write(a.scenes_dir.join(&atlas_name), &c.atlas).map_err(|e| format!("Failed to write foliage atlas: {}", e))?;
            println!("{} clutter plant(s) written to the scene.", c.plants.len());
            side["clutter"] = json!({ "atlas": atlas_name, "cols": c.cols, "rows": c.rows, "plants": c.plants });
        }
        (base_name.clone(), BLENDER_TEMPLATE, side)
    };

    let json_name = format!("{}.json", name);
    fs::write(a.scenes_dir.join(&json_name), serde_json::to_string(&sidecar).unwrap())
        .map_err(|e| format!("Failed to write scene json: {}", e))?;

    let script = template
        .replace("@NAME@", &name)
        .replace("@SIDECAR@", &serde_json::to_string(&json_name).unwrap())
        .replace("@MODELS_ABS@", &serde_json::to_string(&models_abs).unwrap())
        .replace("@SCENES_ABS@", &serde_json::to_string(&plain_abs(a.scenes_dir)).unwrap());
    let py_path = a.scenes_dir.join(format!("{}.py", name));
    fs::write(&py_path, script).map_err(|e| format!("Failed to write script: {}", e))?;

    println!("Scene data  -> {}", a.scenes_dir.join(&json_name).display());
    println!("Blender script -> {}", py_path.display());
    Ok(py_path)
}

const BLENDER_TEMPLATE: &str = r#"# Generated by land_export --scene. Run in Blender: Scripting tab -> Open -> Run Script.
# Imports every distinct model once, then places collection-instance empties that REFERENCE it.
# The imported library models are laid out in a grid (LIBRARY_GRID) so you can inspect them; each collection's
# instance_offset undoes that displacement, so the placed instances are unaffected.
# Models that exist in several versions (alliance banners/shields, ...) get, per placement, one collection in
# '<scene>_choices' that holds one instance empty per version, all in the same spot. Only the first (or the
# --alliance one) is visible. To pick another version for that piece: hide the visible empty and unhide the
# one you want (eye icon in the Outliner).
import bpy, json, math, os, random
from mathutils import Matrix, Euler, Vector

SCENE_NAME = '@NAME@'
SIDECAR = @SIDECAR@
BAKED_SCENES_DIR = @SCENES_ABS@
BAKED_MODELS_DIR = @MODELS_ABS@

# ---- knobs ---------------------------------------------------------------------------------
SOURCE_Y_UP = True       # game data is Y-up;
EULER_ORDER = 'ZXY'      # rot_z applied first, then rot_x, then rot_y (R = Ry*Rx*Rz, same as the addon's placementMatrix); angles in radians
UNIT_SCALE = 1.0         # multiply positions and instance size
SHOW_WATER = True        # build the flat water/lava planes (only present when exported with --scene-water)
WATER_Y_OFFSET = 0.0     # raise (+) or lower (-) every water plane, in game units, e.g. to stop it z-fighting with terrain
WATER_FLIP_Z = False     # mirror the water north-south if it comes out flipped relative to the placed models
HIDE_DEBUG = True        # start with invisible walls / blockout boxes hidden (viewport and render)
SHOW_CLUTTER = True      # ground foliage (only present when exported with --scene-clutter)
CLUTTER_SIZE = 1.2       # width and height of one plant card, in game units (a guess)
CLUTTER_FLIP_V = False   # set if the plants come out upside down
CLUTTER_FACE_CAMERA = True   # single cards that turn and tilt to face the scene camera; False = two crossed cards
SHOW_LIGHTS = True       # point lights from the placement files
LIGHT_POWER = 1.0        # overall brightness; watts = LIGHT_POWER * value_76 * radius^2 (value_76 as intensity is a guess)
LIGHT_SHADOWS = False    # shadows from these lights (slow, and EEVEE can run out of shadow memory)
LIMIT = 0                # >0: only place the first N instances
LIBRARY_GRID = True      # lay the library models out in a grid so you can inspect them; instances still line up
GAP = 0.25               # grid: space around a model, as a fraction of its own size
MIN_GAP = 0.5            # grid: smallest space between neighbours, in Blender units
STACK_GAP = 0.10         # grid: space between stacked versions, as a fraction of the version's height
ROW_WIDTH_FACTOR = 1.3   # grid: wider = fewer, longer rows
KEEP_EXISTING_MATERIALS = True   # reuse materials already in this .blend (same name + same textures) instead of the freshly imported ones
# ---------------------------------------------------------------------------------------------

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = BAKED_SCENES_DIR
if not os.path.exists(os.path.join(HERE, SIDECAR)):
    HERE = BAKED_SCENES_DIR
MODELS_DIR = os.path.normpath(os.path.join(HERE, '..', 'models'))
if not os.path.isdir(MODELS_DIR):
    MODELS_DIR = BAKED_MODELS_DIR

with open(os.path.join(HERE, SIDECAR), 'r') as fh:
    data = json.load(fh)

if SOURCE_Y_UP:
    C = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))   # (x, y, z) -> (x, -z, y), same as the OBJ importer's Y-up -> Z-up
else:
    C = Matrix.Identity(3)
C_INV = C.inverted()


import re

_ALPHA_DONE = set()


def read_alpha_modes(obj_path):
    """{material name: 'mask' | 'blend'} from the '# alpha_mode' lines the exporter writes into the .mtl."""
    modes = {}
    mtl = None
    try:
        with open(obj_path, 'r') as fh:
            for line in fh:
                if line.startswith('mtllib '):
                    mtl = line.split(None, 1)[1].strip()
                    break
        if mtl is None:
            return modes
        cur = None
        with open(os.path.join(os.path.dirname(obj_path), mtl), 'r') as fh:
            for line in fh:
                line = line.strip()
                if line.startswith('newmtl '):
                    cur = line.split(None, 1)[1].strip()
                elif line.startswith('# alpha_mode ') and cur:
                    modes[cur] = line.split()[-1]
    except OSError as e:
        print('Could not read alpha modes for', obj_path, e)
    return modes


def set_alpha_mode(mat, mode):
    """mask = hard cutout (alpha test), blend = true transparency."""
    if mat is None or mat.name in _ALPHA_DONE:
        return
    _ALPHA_DONE.add(mat.name)
    if mode == 'blend':
        if hasattr(mat, 'surface_render_method'):      # Blender 4.2+
            mat.surface_render_method = 'BLENDED'
        else:
            mat.blend_method = 'BLEND'
            if hasattr(mat, 'show_transparent_back'):
                mat.show_transparent_back = False
        return
    # mask
    if hasattr(mat, 'blend_method') and not hasattr(mat, 'surface_render_method'):   # before 4.2
        mat.blend_method = 'CLIP'
        mat.alpha_threshold = 0.5
        return
    # 4.2+ has no clip mode: threshold the alpha so a pixel is fully drawn or fully discarded
    if not mat.use_nodes:
        return
    nt = mat.node_tree
    for node in list(nt.nodes):
        if node.type != 'BSDF_PRINCIPLED':
            continue
        sock = node.inputs['Alpha']
        if not sock.is_linked:
            continue
        link = sock.links[0]
        if link.from_node.type == 'MATH' and link.from_node.operation == 'GREATER_THAN':
            continue
        th = nt.nodes.new('ShaderNodeMath')
        th.operation = 'GREATER_THAN'
        th.inputs[1].default_value = 0.5
        th.location = (node.location.x - 200, node.location.y - 300)
        nt.links.new(link.from_socket, th.inputs[0])
        nt.links.new(th.outputs[0], sock)


def apply_alpha_modes(obj_path, objs):
    modes = read_alpha_modes(obj_path)
    if not modes:
        return
    for o in objs:
        if o.type != 'MESH':
            continue
        for slot in o.material_slots:
            mat = slot.material
            if mat is None:
                continue
            base = mat.name if mat.name in modes else re.sub(r'\.\d+$', '', mat.name)
            if base in modes:
                set_alpha_mode(mat, modes[base])


_KEEP = {}   # base material name -> [materials that existed before this script ran]


def mat_base(name):
    return re.sub(r'\.\d+$', '', name)


def mat_textures(mat):
    """Set of texture file names a material uses."""
    out = set()
    if mat is not None and mat.use_nodes and mat.node_tree:
        for n in mat.node_tree.nodes:
            if n.type == 'TEX_IMAGE' and n.image:
                out.add(os.path.basename(n.image.filepath) or n.image.name)
    return out


if KEEP_EXISTING_MATERIALS:
    for _m in bpy.data.materials:
        _KEEP.setdefault(mat_base(_m.name), []).append(_m)
    for _l in _KEEP.values():
        _l.sort(key=lambda m: (mat_base(m.name) != m.name, -m.users))   # unsuffixed name first, then most used


def reuse_materials(objs, before):
    """Swap freshly imported materials for ones that already existed with the same name and textures, so
    edits made in Blender survive a delete and re-import. Materials with no match are left as imported."""
    if not _KEEP:
        return
    dropped = set()
    for o in objs:
        if o.type != 'MESH':
            continue
        for slot in o.material_slots:
            new = slot.material
            if new is None or new in before:
                continue
            want = mat_textures(new)
            if not want:
                continue
            for old in _KEEP.get(mat_base(new.name), []):
                if old is new or old.name not in bpy.data.materials:
                    continue
                if want <= mat_textures(old):
                    slot.material = old
                    old.use_fake_user = True    # survives while no model uses it
                    _ALPHA_DONE.add(old.name)   # keep its blend mode as you left it
                    dropped.add(new)
                    break
    for m in dropped:
        if m.users == 0:
            bpy.data.materials.remove(m)


# ---- detail layers: the exporter's detail_map / diffuse2_map comment lines in the .mtl, and the <name>.uv2 file ----
DETAIL_LAYERS = True
DIFFUSE2_STRENGTH = 0.15   # tiled second colour map mixed over the base colour (0 = off)
DETAIL_STRENGTH = 1.6      # tiled fine bumps added to the normal map (0 = off)


def read_layers(obj_path):
    """{material name: {'detail': file, 'diffuse2': file}} from the .mtl comments."""
    out, cur = {}, None
    mtl = os.path.splitext(obj_path)[0] + '.mtl'
    try:
        with open(mtl, 'r') as fh:
            for line in fh:
                p = line.strip().split()
                if not p:
                    continue
                if p[0] == 'newmtl':
                    cur = ' '.join(p[1:])
                elif cur and len(p) >= 3 and p[0] == '#' and p[1] in ('detail_map', 'diffuse2_map'):
                    out.setdefault(cur, {})[p[1][:-4]] = ' '.join(p[2:])
    except OSError as e:
        print('Could not read detail layers for', obj_path, e)
    return out


def add_uv1(obj_path, o):
    """Give the mesh its second UV set, matching corners by position and first UV. False if there is none."""
    from mathutils import kdtree
    path = os.path.splitext(obj_path)[0] + '.uv2'
    me = o.data
    if not os.path.exists(path) or not me.uv_layers:
        return False
    with open(path, 'r') as fh:
        rows = [[float(v) for v in line.split()] for line in fh if line.strip()]
    tree = kdtree.KDTree(len(rows))
    for i, r in enumerate(rows):
        tree.insert((r[0], -r[2], r[1]), i)      # OBJ Y-up to Blender Z-up
    tree.balance()
    first = me.uv_layers[0].name
    second = me.uv_layers.new(name='uv1').name
    a, b = me.uv_layers[first].data, me.uv_layers[second].data
    place = o.matrix_basis
    for loop in me.loops:
        pos = place @ me.vertices[loop.vertex_index].co
        near = tree.find_range(pos, 0.001 + pos.length * 1e-5) or [tree.find(pos)]
        u, v = a[loop.index].uv
        best = min(near, key=lambda h: (rows[h[1]][3] - u) ** 2 + (rows[h[1]][4] - v) ** 2)
        b[loop.index].uv = rows[best[1]][5:7]
    me.uv_layers.active_index = 0
    return True


def layer_material(mat, files, folder):
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        return
    link = nt.links.new

    def tex(file, data):
        path = os.path.join(folder, file)
        if not os.path.exists(path):
            print('Missing detail layer texture', path)
            return None
        uv = nt.nodes.new('ShaderNodeUVMap')
        uv.uv_map = 'uv1'
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = bpy.data.images.load(path, check_existing=True)
        if data:
            t.image.colorspace_settings.name = 'Non-Color'
        link(uv.outputs['UV'], t.inputs['Vector'])
        return t.outputs['Color']

    def vmath(op, *args):
        n = nt.nodes.new('ShaderNodeVectorMath')
        n.operation = op
        for sock, v in zip(n.inputs, args):
            if isinstance(v, tuple):
                sock.default_value = v
            else:
                link(v, sock)
        return n.outputs['Vector']

    base = bsdf.inputs['Base Color']
    if 'diffuse2' in files and DIFFUSE2_STRENGTH > 0 and base.is_linked:
        extra = tex(files['diffuse2'], False)
        if extra:
            below = base.links[0].from_socket
            mix = nt.nodes.new('ShaderNodeMix')
            mix.data_type = 'RGBA'
            mix.inputs[0].default_value = DIFFUSE2_STRENGTH
            link(below, mix.inputs[6])
            link(extra, mix.inputs[7])
            link(mix.outputs[2], base)

    nmap = next((n for n in nt.nodes if n.type == 'NORMAL_MAP' and n.inputs['Color'].is_linked), None)
    if 'detail' in files and DETAIL_STRENGTH > 0:
        fine = tex(files['detail'], True)
        # older exports unpacked grime masks as normal maps, which leaves green at zero everywhere
        if fine and max(fine.node.image.pixels[1::4]) < 0.02:
            print('Skipping grime mask listed as a detail normal map:', files['detail'])
            nt.nodes.remove(fine.node)
            fine = None
        if fine:
            below = nmap.inputs['Color'].links[0].from_socket if nmap else None
            if nmap is None:
                nmap = nt.nodes.new('ShaderNodeNormalMap')
                link(nmap.outputs['Normal'], bsdf.inputs['Normal'])
            n1 = vmath('MULTIPLY_ADD', below, (2, 2, 2), (-1, -1, -1)) if below else (0.0, 0.0, 1.0)
            n2 = vmath('MULTIPLY_ADD', fine, (2, 2, 2), (-1, -1, -1))
            n2 = vmath('MULTIPLY', n2, (DETAIL_STRENGTH, DETAIL_STRENGTH, 0.0))
            both = vmath('NORMALIZE', vmath('ADD', n1, n2))
            link(vmath('MULTIPLY_ADD', both, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), nmap.inputs['Color'])


def apply_layers(obj_path, objs, before):
    if not DETAIL_LAYERS:
        return
    layers = read_layers(obj_path)
    if not layers:
        return
    done = set()
    for o in objs:
        if o.type != 'MESH':
            continue
        wanted = [(s.material, layers[mat_base(s.material.name)]) for s in o.material_slots
                  if s.material and s.material not in before and mat_base(s.material.name) in layers]
        if not wanted:
            continue
        if not add_uv1(obj_path, o):
            print('No second UV set for', obj_path, '- detail layers skipped')
            continue
        for mat, files in wanted:
            if mat not in done and mat.use_nodes:
                done.add(mat)
                layer_material(mat, files, os.path.dirname(obj_path))


def fix_normal_maps(objs, before):
    """Some Blender versions import map_Bump at strength 0 and as colour, so the normal map does nothing."""
    for o in objs:
        if o.type != 'MESH':
            continue
        for slot in o.material_slots:
            mat = slot.material
            if mat is None or mat in before or not mat.use_nodes:
                continue
            for n in mat.node_tree.nodes:
                if n.type == 'NORMAL_MAP' and n.inputs['Color'].is_linked:
                    n.inputs['Strength'].default_value = 1.0
                    img = getattr(n.inputs['Color'].links[0].from_node, 'image', None)
                    if img:
                        img.colorspace_settings.name = 'Non-Color'


OVERLAY_LIFT = 0.003   # distance a painted-on layer (moss) is raised off the surface under it


def paint_overlays(objs):
    """Faces lying exactly on another material's faces are painted on: alpha 0 shows what is underneath,
    anything else shows the layer's own colour, mixed by alpha only."""
    faces, under = {}, {}   # material -> [(object, polygon, key)], key -> materials
    for o in objs:
        if o.type != 'MESH':
            continue
        place = o.matrix_basis
        for p in o.data.polygons:
            mat = o.material_slots[p.material_index].material if o.material_slots else None
            if mat is None:
                continue
            key = frozenset(tuple(round(c, 3) for c in place @ o.data.vertices[i].co) for i in p.vertices)
            faces.setdefault(mat, []).append((o, p, key))
            under.setdefault(key, set()).add(mat)
    lifted = {}   # object -> vertex indices
    for mat, own in faces.items():
        below = [m for _, _, key in own for m in under[key] if m is not mat]
        covered = sum(len(under[key]) > 1 for _, _, key in own)
        if covered < 0.95 * len(own) or len(faces[below[0]]) <= len(own) or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is None or not bsdf.inputs['Base Color'].is_linked:
            continue
        tex = bsdf.inputs['Base Color'].links[0].from_node
        if tex.type != 'TEX_IMAGE' or tex.image is None:
            continue
        nt.links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])   # replaces any hard cutoff
        if hasattr(mat, 'surface_render_method'):      # Blender 4.2+
            mat.surface_render_method = 'BLENDED'
        else:
            mat.blend_method = 'BLEND'
        for o, p, _ in own:
            lifted.setdefault(o, set()).update(p.vertices)
        print('Painted on:', mat.name, '(%d faces)' % len(own))
    for o, verts in lifted.items():
        normals = {i: o.data.vertices[i].normal.copy() for i in verts}
        for i, n in normals.items():
            o.data.vertices[i].co += n * OVERLAY_LIFT
        o.data.update()


AMBIENT = 0.2          # every surface glows this much in its own colour, so nothing is black (0 = off)
FOAM_COLOUR = (0.75, 0.82, 0.85, 1)
FOAM_STRENGTH = 0.8


def read_water(obj_path):
    """{material name: foam file or '-'} from the '# water' lines in the .mtl."""
    out, cur = {}, None
    try:
        with open(os.path.splitext(obj_path)[0] + '.mtl', 'r') as fh:
            for line in fh:
                line = line.strip()
                if line.startswith('newmtl '):
                    cur = line.split(None, 1)[1].strip()
                elif cur and line.startswith('# water '):
                    out[cur] = line.split(None, 2)[2]
    except OSError as e:
        print('Could not read water materials for', obj_path, e)
    return out


def water_material(mat, foam_path):
    """Clear water: see straight through, with reflections that grow at grazing angles. Foam sits on top."""
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if bsdf is None or out is None:
        return
    link = nt.links.new
    for n in nt.nodes:
        if n.type == 'NORMAL_MAP':
            n.inputs['Strength'].default_value = 0.6
    normal = bsdf.inputs['Normal'].links[0].from_socket if bsdf.inputs['Normal'].is_linked else None

    # the Principled shader is now only the foam
    for name, value in (('Base Color', FOAM_COLOUR), ('Alpha', 1.0), ('Roughness', 0.6)):
        for l in list(bsdf.inputs[name].links):
            nt.links.remove(l)
        bsdf.inputs[name].default_value = value

    clear = nt.nodes.new('ShaderNodeBsdfTransparent')       # white: no tint
    gloss = nt.nodes.new('ShaderNodeBsdfGlossy')
    gloss.inputs['Roughness'].default_value = 0.05
    fresnel = nt.nodes.new('ShaderNodeFresnel')
    fresnel.inputs['IOR'].default_value = 1.33
    if normal:
        link(normal, gloss.inputs['Normal'])
        link(normal, fresnel.inputs['Normal'])
    water = nt.nodes.new('ShaderNodeMixShader')
    link(fresnel.outputs[0], water.inputs[0])
    link(clear.outputs[0], water.inputs[1])
    link(gloss.outputs[0], water.inputs[2])

    top = nt.nodes.new('ShaderNodeMixShader')
    top.inputs[0].default_value = 0.0
    if foam_path and os.path.exists(foam_path):
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = bpy.data.images.load(foam_path, check_existing=True)
        t.image.colorspace_settings.name = 'Non-Color'
        amount = nt.nodes.new('ShaderNodeMath')
        amount.operation = 'MULTIPLY'
        link(t.outputs['Color'], amount.inputs[0])
        amount.inputs[1].default_value = FOAM_STRENGTH
        link(amount.outputs[0], top.inputs[0])
    link(water.outputs[0], top.inputs[1])
    link(bsdf.outputs[0], top.inputs[2])
    link(top.outputs[0], out.inputs['Surface'])
    if hasattr(mat, 'surface_render_method'):
        mat.surface_render_method = 'BLENDED'
    else:
        mat.blend_method = 'BLEND'
    _ALPHA_DONE.add(mat.name)


def apply_water(obj_path, objs, before):
    water = read_water(obj_path)
    done = set()
    for o in objs:
        if o.type != 'MESH':
            continue
        for slot in o.material_slots:
            mat = slot.material
            if mat is None or mat in before or mat in done or not mat.use_nodes:
                continue
            name = re.sub(r'\.\d+$', '', mat.name)
            if name in water:
                done.add(mat)
                foam = water[name]
                water_material(mat, None if foam == '-' else os.path.join(os.path.dirname(obj_path), foam))


def add_ambient():
    """Emission in each material's own base colour. Materials that already glow are left alone."""
    if AMBIENT <= 0:
        return
    for mat in bpy.data.materials:
        if not mat.use_nodes or mat.library or mat.get('ambient_floor'):
            continue
        for n in mat.node_tree.nodes:
            if n.type != 'BSDF_PRINCIPLED':
                continue
            colour = n.inputs.get('Emission Color') or n.inputs.get('Emission')   # 4.0+ / older
            strength = n.inputs['Emission Strength']
            if colour.is_linked or (strength.default_value > 0 and max(colour.default_value[:3]) > 0):
                continue
            base = n.inputs['Base Color']
            if base.is_linked:
                mat.node_tree.links.new(base.links[0].from_socket, colour)
            else:
                colour.default_value = base.default_value
            strength.default_value = AMBIENT
            mat['ambient_floor'] = True
            if hasattr(mat, 'cycles'):
                mat.cycles.emission_sampling = 'NONE'   # don't treat every surface as a lamp


def import_obj(path):
    before = set(bpy.data.objects)
    before_mats = set(bpy.data.materials)
    if hasattr(bpy.ops.wm, 'obj_import'):
        bpy.ops.wm.obj_import(filepath=path, forward_axis='NEGATIVE_Z', up_axis='Y')
    else:
        bpy.ops.import_scene.obj(filepath=path, axis_forward='-Z', axis_up='Y')
    new = [o for o in bpy.data.objects if o not in before]
    fix_normal_maps(new, before_mats)
    apply_layers(path, new, before_mats)   # first, so material reuse sees the layer textures
    apply_water(path, new, before_mats)
    reuse_materials(new, before_mats)
    apply_alpha_modes(path, new)
    paint_overlays(new)   # last, so it replaces the hard cutoff on painted-on layers
    return new


def make_empty(name, col, m, target):
    e = bpy.data.objects.new(name, None)
    e.instance_type = 'COLLECTION'
    e.instance_collection = col
    e.empty_display_size = 0.01
    e.matrix_world = m
    target.objects.link(e)
    return e


root = bpy.data.collections.new('%s_models' % SCENE_NAME)
bpy.context.scene.collection.children.link(root)
placed = bpy.data.collections.new('%s_instances' % SCENE_NAME)
bpy.context.scene.collection.children.link(placed)
choices = None

# editor helpers get their own collections: <scene>_debug/<group> (instances), <scene>_debug_library (their models)
debug_of = {fid: info['debug'] for fid, info in data['models'].items() if info.get('debug')}
debug_cols = {}
debug_root = debug_lib = None
if debug_of:
    debug_root = bpy.data.collections.new('%s_debug' % SCENE_NAME)
    bpy.context.scene.collection.children.link(debug_root)
    debug_lib = bpy.data.collections.new('%s_debug_library' % SCENE_NAME)
    bpy.context.scene.collection.children.link(debug_lib)
    for group in sorted(set(debug_of.values())):
        debug_cols[group] = bpy.data.collections.new('%s_%s' % (SCENE_NAME, group))
        debug_root.children.link(debug_cols[group])

# 1. one library collection per model version
col_objs = {}   # collection name -> objects imported into it
lib = {}   # fid -> (index of the version to show, [(label, collection), ...])
for fid, info in data['models'].items():
    versions = info['versions']
    cols = []
    for label, obj_name in versions:
        path = os.path.join(MODELS_DIR, obj_name)
        try:
            objs = import_obj(path)
        except Exception as e:
            print('Import failed for', path, e)
            continue
        if not objs:
            continue
        cname = 'model_%s' % fid if len(versions) == 1 else 'model_%s_%s' % (fid, label)
        col = bpy.data.collections.new(cname)
        (debug_lib if fid in debug_of else root).children.link(col)
        for o in objs:
            for c in list(o.users_collection):
                c.objects.unlink(o)
            col.objects.link(o)
        col_objs[col.name] = objs
        cols.append((label, col))
    if cols:
        lib[fid] = (min(info.get('show', 0), len(cols) - 1), cols)


def bounds(objs):
    mn = Vector((1e30, 1e30, 1e30))
    mx = Vector((-1e30, -1e30, -1e30))
    found = False
    for o in objs:
        if o.type != 'MESH':
            continue
        for corner in o.bound_box:
            w = o.matrix_world @ Vector(corner)
            for i in range(3):
                mn[i] = min(mn[i], w[i])
                mx[i] = max(mx[i], w[i])
            found = True
    if not found:
        return Vector((0, 0, 0)), Vector((0, 0, 0))
    return mn, mx


def layout_library():
    # Every model is built around the origin, so they all overlap there. Move each one to its own grid cell
    # (versions of one model stacked vertically) and set the version collection's instance_offset to the same
    # displacement. An instance draws the collection's objects minus that offset, so the instances land
    # exactly where they did before; only the library copies you inspect are spread out.
    bpy.context.view_layer.update()
    items = []
    for fid in sorted(lib, key=lambda k: int(k)):
        vs = []
        for label, col in lib[fid][1]:
            objs = col_objs.get(col.name, [])
            mn, mx = bounds(objs)
            vs.append({'col': col, 'objs': objs, 'mn': mn, 'mx': mx})
        items.append({
            'fid': fid, 'versions': vs,
            'w': max(v['mx'].x - v['mn'].x for v in vs),
            'd': max(v['mx'].y - v['mn'].y for v in vs),
        })
    if not items:
        return
    # smallest first, so similar sizes sit together, and each model's margin follows its own size
    for it in items:
        it['size'] = max(it['w'], it['d'])
        it['pad'] = max(it['size'] * GAP, MIN_GAP) / 2.0
        it['cw'] = it['w'] + 2.0 * it['pad']
        it['cd'] = it['d'] + 2.0 * it['pad']
    items.sort(key=lambda it: it['size'])   # stable: equal sizes stay in model order
    total = sum(it['cw'] * it['cd'] for it in items)
    row_limit = max(total ** 0.5 * ROW_WIDTH_FACTOR, max(it['cw'] for it in items))
    x = y = row_d = 0.0
    for it in items:
        if x > 0 and x + it['cw'] > row_limit:
            x = 0.0
            y += row_d
            row_d = 0.0
        cx = x + it['cw'] / 2.0
        cy = y + it['cd'] / 2.0
        z = 0.0
        for v in it['versions']:
            mn, mx = v['mn'], v['mx']
            delta = Vector((cx - (mn.x + mx.x) / 2.0, cy - (mn.y + mx.y) / 2.0, z - mn.z))
            for o in v['objs']:
                if o.parent is None:
                    o.matrix_world = Matrix.Translation(delta) @ o.matrix_world
            v['col'].instance_offset = delta
            h = mx.z - mn.z
            z += h + max(h * STACK_GAP, MIN_GAP)
        marker = bpy.data.objects.new('model_%s' % it['fid'], None)
        marker.empty_display_type = 'PLAIN_AXES'
        marker.empty_display_size = max(it['size'] * 0.1, 0.1)
        marker.location = (x + it['pad'], y + it['pad'], 0.0)
        root.objects.link(marker)      # in root itself, not in a version collection, so it is never instanced
        x += it['cw']
        row_d = max(row_d, it['cd'])


if LIBRARY_GRID:
    layout_library()
    # The library stays visible so you can inspect it. Untick it in the Outliner (exclude) to hide it;
    # instances are not affected by that.
else:
    # hide the library but keep it instanceable
    bpy.context.view_layer.layer_collection.children[root.name].exclude = True

# 2. one placement per instance
insts = data['instances']
if LIMIT > 0:
    insts = insts[:LIMIT]
count = 0
with_choice = 0
for n, (fid, px, py, pz, rx, ry, rz) in enumerate(insts):
    entry = lib.get(str(fid))
    if entry is None:
        continue
    show, cols = entry
    group = debug_of.get(str(fid))
    target = debug_cols[group] if group else placed
    R = C @ Euler((rx, ry, rz), EULER_ORDER).to_matrix() @ C_INV
    p = C @ Vector((px, py, pz))
    m = Matrix.Translation(p * UNIT_SCALE) @ (R * UNIT_SCALE).to_4x4()
    m[3][3] = 1.0
    if len(cols) == 1:
        make_empty('%s_%d' % (fid, n), cols[0][1], m, target)
    else:
        if choices is None and not group:
            choices = bpy.data.collections.new('%s_choices' % SCENE_NAME)
            bpy.context.scene.collection.children.link(choices)
        grp = bpy.data.collections.new('%s_%d' % (fid, n))
        (target if group else choices).children.link(grp)
        for k, (label, col) in enumerate(cols):
            e = make_empty('%s_%d_%s' % (fid, n, label), col, m, grp)
            if k != show:
                e.hide_set(True)
                e.hide_render = True
        with_choice += 1
    count += 1

def water_material(lava):
    name = 'scene_flat_lava' if lava else 'scene_flat_water'
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    col = (1.0, 0.22, 0.02, 1.0) if lava else (0.05, 0.28, 0.55, 0.7)
    m.diffuse_color = col
    bsdf = m.node_tree.nodes.get('Principled BSDF') if m.node_tree else None
    if bsdf is not None:
        bsdf.inputs['Base Color'].default_value = col
        if lava:
            for key in ('Emission Color', 'Emission'):
                if key in bsdf.inputs:
                    bsdf.inputs[key].default_value = col
                    break
            if 'Emission Strength' in bsdf.inputs:
                bsdf.inputs['Emission Strength'].default_value = 2.0
        else:
            bsdf.inputs['Alpha'].default_value = col[3]
    if not lava:
        set_alpha_mode(m, 'blend')
    return m


def build_water():
    """One flat, untextured mesh per water/lava body (a layer id), at its surface height, all in '<scene>_water'."""
    bodies = data.get('water') or []
    if not bodies or not SHOW_WATER:
        return
    col = bpy.data.collections.new('%s_water' % SCENE_NAME)
    bpy.context.scene.collection.children.link(col)
    zs = [r[k] * b['cell'] for b in bodies for r in b['rects'] for k in (1, 3)]
    zsum = min(zs) + max(zs)
    made = 0
    for b in bodies:
        cell, y = b['cell'], b['y'] + WATER_Y_OFFSET
        verts, faces = [], []
        for x0, z0, x1, z1 in b['rects']:
            quad = []
            for gx, gz in ((x0, z0), (x0, z1), (x1, z1), (x1, z0)):
                gx, gz = gx * cell, gz * cell
                if WATER_FLIP_Z:
                    gz = zsum - gz
                quad.append(tuple((C @ Vector((gx, y, gz))) * UNIT_SCALE))
            area = sum(quad[i][0] * quad[(i + 1) % 4][1] - quad[(i + 1) % 4][0] * quad[i][1] for i in range(4))
            if area < 0:
                quad.reverse()      # keep every face pointing up
            base = len(verts)
            verts.extend(quad)
            faces.append((base, base + 1, base + 2, base + 3))
        name = '%s_%d_y%s' % ('lava' if b['lava'] else 'water', b['id'], ('%.2f' % b['y']).rstrip('0').rstrip('.'))
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        me.update()
        me.materials.append(water_material(b['lava']))
        ob = bpy.data.objects.new(name, me)
        col.objects.link(ob)
        made += 1
    print('Built %d water/lava plane object(s) in %s_water.' % (made, SCENE_NAME))


def clutter_mesh(tile, cols, rows, mat):
    """Upright quad(s) facing -Y, origin at the base, UVs on one atlas tile."""
    u0, u1 = (tile % cols) / cols, (tile % cols + 1) / cols
    v1 = 1 - (tile // cols) / rows
    v0 = v1 - 1 / rows
    if CLUTTER_FLIP_V:
        v0, v1 = 1 - v0, 1 - v1
    s = CLUTTER_SIZE * UNIT_SCALE
    h = s / 2
    verts = [(-h, 0, 0), (h, 0, 0), (h, 0, s), (-h, 0, s),
             (0, -h, 0), (0, h, 0), (0, h, s), (0, -h, s)]
    me = bpy.data.meshes.new('%s_clutter_%d' % (SCENE_NAME, tile))
    quads = 1 if CLUTTER_FACE_CAMERA else 2
    me.from_pydata(verts[:4 * quads], [], [(0, 1, 2, 3), (4, 5, 6, 7)][:quads])
    uv = me.uv_layers.new()
    for i, co in enumerate([(u0, v0), (u1, v0), (u1, v1), (u0, v1)] * quads):
        uv.data[i].uv = co
    me.materials.append(mat)
    return me


def clutter_nodes(name, card, camera):
    """Geometry Nodes: draw `card` as an instance on every point, turned to face the camera, tilt included (or yawed at random)."""
    tree = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    tree.is_modifier = True
    tree.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    tree.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nodes, links = tree.nodes, tree.links

    def math_node(op, a, b):
        n = nodes.new('ShaderNodeMath')
        n.operation = op
        links.new(a, n.inputs[0])
        links.new(b, n.inputs[1])
        return n.outputs[0]

    points = nodes.new('NodeGroupInput')
    output = nodes.new('NodeGroupOutput')
    source = nodes.new('GeometryNodeObjectInfo')
    source.inputs['Object'].default_value = card
    place = nodes.new('GeometryNodeInstanceOnPoints')
    turn = nodes.new('ShaderNodeCombineXYZ')
    links.new(points.outputs[0], place.inputs['Points'])
    links.new(source.outputs['Geometry'], place.inputs['Instance'])
    if camera is not None:
        eye = nodes.new('GeometryNodeObjectInfo')
        eye.inputs['Object'].default_value = camera
        here = nodes.new('ShaderNodeSeparateXYZ')
        there = nodes.new('ShaderNodeSeparateXYZ')
        links.new(nodes.new('GeometryNodeInputPosition').outputs[0], here.inputs[0])
        links.new(eye.outputs['Location'], there.inputs[0])
        # the card faces -Y: tilt about X by the camera's elevation, then yaw about Z
        dx = math_node('SUBTRACT', there.outputs['X'], here.outputs['X'])
        dy = math_node('SUBTRACT', here.outputs['Y'], there.outputs['Y'])
        dz = math_node('SUBTRACT', here.outputs['Z'], there.outputs['Z'])   # negative when the camera is higher
        flat = nodes.new('ShaderNodeVectorMath')
        flat.operation = 'LENGTH'
        offset = nodes.new('ShaderNodeCombineXYZ')
        links.new(dx, offset.inputs['X'])
        links.new(dy, offset.inputs['Y'])
        links.new(offset.outputs[0], flat.inputs[0])
        links.new(math_node('ARCTAN2', dz, flat.outputs['Value']), turn.inputs['X'])
        links.new(math_node('ARCTAN2', dx, dy), turn.inputs['Z'])
    else:
        rand = nodes.new('FunctionNodeRandomValue')   # default data type is float
        rand.inputs[3].default_value = 2 * math.pi    # float "Max"
        links.new(rand.outputs[1], turn.inputs['Z'])
    links.new(turn.outputs[0], place.inputs['Rotation'])
    links.new(place.outputs['Instances'], output.inputs[0])
    return tree


def build_lights():
    """One point light per game light in '<scene>_lights'. The radius becomes the cutoff distance (EEVEE only)."""
    lights = data.get('lights') or []
    if not lights or not SHOW_LIGHTS:
        return
    col = bpy.data.collections.new('%s_lights' % SCENE_NAME)
    bpy.context.scene.collection.children.link(col)
    for n, (x, y, z, r, g, b, intensity, radius, falloff) in enumerate(lights):
        name = '%s_light_%d' % (SCENE_NAME, n)
        light = bpy.data.lights.new(name, 'POINT')
        light.color = (r, g, b)
        radius *= UNIT_SCALE
        light.energy = LIGHT_POWER * intensity * radius * radius
        light.use_custom_distance = True
        light.cutoff_distance = radius
        light.use_shadow = LIGHT_SHADOWS
        ob = bpy.data.objects.new(name, light)
        ob.location = (C @ Vector((x, y, z))) * UNIT_SCALE
        ob['value_76'], ob['radius'], ob['value_84'] = intensity, radius, falloff
        col.objects.link(ob)
    print('Added %d light(s) in %s_lights.' % (len(lights), SCENE_NAME))


def build_clutter():
    """One point cloud per atlas tile in '<scene>_clutter'; Geometry Nodes instances the plant card on every point."""
    c = data.get('clutter')
    if not c or not SHOW_CLUTTER:
        return
    mat = bpy.data.materials.new('%s_foliage' % SCENE_NAME)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(os.path.join(HERE, c['atlas']))
    tex.extension = 'CLIP'
    links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])
    bsdf.inputs['Roughness'].default_value = 1.0
    set_alpha_mode(mat, 'mask')
    col = bpy.data.collections.new('%s_clutter' % SCENE_NAME)
    bpy.context.scene.collection.children.link(col)
    camera = bpy.context.scene.camera
    if CLUTTER_FACE_CAMERA and camera is None:
        # no camera yet: add one looking straight along +Y at the first spawn point
        camera = bpy.data.objects.new('%s_camera' % SCENE_NAME, bpy.data.cameras.new('%s_camera' % SCENE_NAME))
        if c['plants']:
            x, y, z = c['plants'][0][1:4]
            camera.location = (C @ Vector((x, y, z))) * UNIT_SCALE + Vector((0, -15, 4)) * UNIT_SCALE
        camera.rotation_euler = (math.radians(75), 0, 0)
        bpy.context.scene.collection.objects.link(camera)
        bpy.context.scene.camera = camera
    points = {}   # tile -> positions, already scattered and water-culled by the exporter
    for tile, x, y, z in c['plants']:
        points.setdefault(tile, []).append((C @ Vector((x, y, z))) * UNIT_SCALE)
    total = 0
    for tile, verts in sorted(points.items()):
        name = '%s_clutter_%d' % (SCENE_NAME, tile)
        # the card object is only a source for the nodes, so it is not linked to any collection
        card = bpy.data.objects.new(name + '_card', clutter_mesh(tile, c['cols'], c['rows'], mat))
        me = bpy.data.meshes.new(name + '_points')
        me.from_pydata(verts, [], [])
        ob = bpy.data.objects.new(name, me)
        col.objects.link(ob)
        mod = ob.modifiers.new('clutter', 'NODES')
        mod.node_group = clutter_nodes(name, card, camera if CLUTTER_FACE_CAMERA else None)
        total += len(verts)
    print('Placed %d clutter plant(s) in %d object(s).' % (total, len(points)))


if debug_root is not None:
    layers = bpy.context.view_layer.layer_collection.children
    # excluded library collections can still be instanced
    layers[debug_lib.name].exclude = True
    if HIDE_DEBUG:
        layers[debug_root.name].hide_viewport = True   # the eye icon in the Outliner
        debug_root.hide_render = True                  # the camera icon
    for group, col in debug_cols.items():
        print('Debug collection %s: %d object(s).' % (col.name, len(col.all_objects)))

build_water()
build_clutter()
build_lights()
print('Placed %d instance(s) of %d model(s); %d placement(s) have several versions (one visible, the rest hidden in place).' % (count, len(lib), with_choice))
add_ambient()   # last: covers terrain, sea and clutter too
"#;

const GRID_TEMPLATE: &str = r#"# Generated by land_export --scene --scene-grid. Run in Blender: Scripting tab -> Open -> Run Script.
# Lays out every model once. All versions of one model (alliance banners/shields, ...) sit in the same cell,
# stacked vertically with a small gap, so you can see each of them and know they come from one model file.
# Each model has a collection 'model_<fileindex>' (with one sub-collection per version) and a small axes empty
# named 'model_<fileindex>' at the corner of its cell.
import bpy, json, os
from mathutils import Vector

SCENE_NAME = '@NAME@'
SIDECAR = @SIDECAR@
BAKED_SCENES_DIR = @SCENES_ABS@
BAKED_MODELS_DIR = @MODELS_ABS@

# ---- knobs ---------------------------------------------------------------------------------
GAP = 0.25               # space around a model, as a fraction of its own size
MIN_GAP = 0.5            # smallest space between neighbours, in Blender units
STACK_GAP = 0.10         # space between stacked versions, as a fraction of the version's height
ROW_WIDTH_FACTOR = 1.3   # wider = fewer, longer rows
KEEP_EXISTING_MATERIALS = True   # reuse materials already in this .blend (same name + same textures) instead of the freshly imported ones
# ---------------------------------------------------------------------------------------------

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = BAKED_SCENES_DIR
if not os.path.exists(os.path.join(HERE, SIDECAR)):
    HERE = BAKED_SCENES_DIR
MODELS_DIR = os.path.normpath(os.path.join(HERE, '..', 'models'))
if not os.path.isdir(MODELS_DIR):
    MODELS_DIR = BAKED_MODELS_DIR

with open(os.path.join(HERE, SIDECAR), 'r') as fh:
    data = json.load(fh)


import re

_ALPHA_DONE = set()


def read_alpha_modes(obj_path):
    """{material name: 'mask' | 'blend'} from the '# alpha_mode' lines the exporter writes into the .mtl."""
    modes = {}
    mtl = None
    try:
        with open(obj_path, 'r') as fh:
            for line in fh:
                if line.startswith('mtllib '):
                    mtl = line.split(None, 1)[1].strip()
                    break
        if mtl is None:
            return modes
        cur = None
        with open(os.path.join(os.path.dirname(obj_path), mtl), 'r') as fh:
            for line in fh:
                line = line.strip()
                if line.startswith('newmtl '):
                    cur = line.split(None, 1)[1].strip()
                elif line.startswith('# alpha_mode ') and cur:
                    modes[cur] = line.split()[-1]
    except OSError as e:
        print('Could not read alpha modes for', obj_path, e)
    return modes


def set_alpha_mode(mat, mode):
    """mask = hard cutout (alpha test), blend = true transparency."""
    if mat is None or mat.name in _ALPHA_DONE:
        return
    _ALPHA_DONE.add(mat.name)
    if mode == 'blend':
        if hasattr(mat, 'surface_render_method'):      # Blender 4.2+
            mat.surface_render_method = 'BLENDED'
        else:
            mat.blend_method = 'BLEND'
            if hasattr(mat, 'show_transparent_back'):
                mat.show_transparent_back = False
        return
    # mask
    if hasattr(mat, 'blend_method') and not hasattr(mat, 'surface_render_method'):   # before 4.2
        mat.blend_method = 'CLIP'
        mat.alpha_threshold = 0.5
        return
    # 4.2+ has no clip mode: threshold the alpha so a pixel is fully drawn or fully discarded
    if not mat.use_nodes:
        return
    nt = mat.node_tree
    for node in list(nt.nodes):
        if node.type != 'BSDF_PRINCIPLED':
            continue
        sock = node.inputs['Alpha']
        if not sock.is_linked:
            continue
        link = sock.links[0]
        if link.from_node.type == 'MATH' and link.from_node.operation == 'GREATER_THAN':
            continue
        th = nt.nodes.new('ShaderNodeMath')
        th.operation = 'GREATER_THAN'
        th.inputs[1].default_value = 0.5
        th.location = (node.location.x - 200, node.location.y - 300)
        nt.links.new(link.from_socket, th.inputs[0])
        nt.links.new(th.outputs[0], sock)


def apply_alpha_modes(obj_path, objs):
    modes = read_alpha_modes(obj_path)
    if not modes:
        return
    for o in objs:
        if o.type != 'MESH':
            continue
        for slot in o.material_slots:
            mat = slot.material
            if mat is None:
                continue
            base = mat.name if mat.name in modes else re.sub(r'\.\d+$', '', mat.name)
            if base in modes:
                set_alpha_mode(mat, modes[base])


_KEEP = {}   # base material name -> [materials that existed before this script ran]


def mat_base(name):
    return re.sub(r'\.\d+$', '', name)


def mat_textures(mat):
    """Set of texture file names a material uses."""
    out = set()
    if mat is not None and mat.use_nodes and mat.node_tree:
        for n in mat.node_tree.nodes:
            if n.type == 'TEX_IMAGE' and n.image:
                out.add(os.path.basename(n.image.filepath) or n.image.name)
    return out


if KEEP_EXISTING_MATERIALS:
    for _m in bpy.data.materials:
        _KEEP.setdefault(mat_base(_m.name), []).append(_m)
    for _l in _KEEP.values():
        _l.sort(key=lambda m: (mat_base(m.name) != m.name, -m.users))   # unsuffixed name first, then most used


def reuse_materials(objs, before):
    """Swap freshly imported materials for ones that already existed with the same name and textures, so
    edits made in Blender survive a delete and re-import. Materials with no match are left as imported."""
    if not _KEEP:
        return
    dropped = set()
    for o in objs:
        if o.type != 'MESH':
            continue
        for slot in o.material_slots:
            new = slot.material
            if new is None or new in before:
                continue
            want = mat_textures(new)
            if not want:
                continue
            for old in _KEEP.get(mat_base(new.name), []):
                if old is new or old.name not in bpy.data.materials:
                    continue
                if want <= mat_textures(old):
                    slot.material = old
                    old.use_fake_user = True    # survives while no model uses it
                    _ALPHA_DONE.add(old.name)   # keep its blend mode as you left it
                    dropped.add(new)
                    break
    for m in dropped:
        if m.users == 0:
            bpy.data.materials.remove(m)


# ---- detail layers: the exporter's detail_map / diffuse2_map comment lines in the .mtl, and the <name>.uv2 file ----
DETAIL_LAYERS = True
DIFFUSE2_STRENGTH = 0.15   # tiled second colour map mixed over the base colour (0 = off)
DETAIL_STRENGTH = 1.6      # tiled fine bumps added to the normal map (0 = off)


def read_layers(obj_path):
    """{material name: {'detail': file, 'diffuse2': file}} from the .mtl comments."""
    out, cur = {}, None
    mtl = os.path.splitext(obj_path)[0] + '.mtl'
    try:
        with open(mtl, 'r') as fh:
            for line in fh:
                p = line.strip().split()
                if not p:
                    continue
                if p[0] == 'newmtl':
                    cur = ' '.join(p[1:])
                elif cur and len(p) >= 3 and p[0] == '#' and p[1] in ('detail_map', 'diffuse2_map'):
                    out.setdefault(cur, {})[p[1][:-4]] = ' '.join(p[2:])
    except OSError as e:
        print('Could not read detail layers for', obj_path, e)
    return out


def add_uv1(obj_path, o):
    """Give the mesh its second UV set, matching corners by position and first UV. False if there is none."""
    from mathutils import kdtree
    path = os.path.splitext(obj_path)[0] + '.uv2'
    me = o.data
    if not os.path.exists(path) or not me.uv_layers:
        return False
    with open(path, 'r') as fh:
        rows = [[float(v) for v in line.split()] for line in fh if line.strip()]
    tree = kdtree.KDTree(len(rows))
    for i, r in enumerate(rows):
        tree.insert((r[0], -r[2], r[1]), i)      # OBJ Y-up to Blender Z-up
    tree.balance()
    first = me.uv_layers[0].name
    second = me.uv_layers.new(name='uv1').name
    a, b = me.uv_layers[first].data, me.uv_layers[second].data
    place = o.matrix_basis
    for loop in me.loops:
        pos = place @ me.vertices[loop.vertex_index].co
        near = tree.find_range(pos, 0.001 + pos.length * 1e-5) or [tree.find(pos)]
        u, v = a[loop.index].uv
        best = min(near, key=lambda h: (rows[h[1]][3] - u) ** 2 + (rows[h[1]][4] - v) ** 2)
        b[loop.index].uv = rows[best[1]][5:7]
    me.uv_layers.active_index = 0
    return True


def layer_material(mat, files, folder):
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        return
    link = nt.links.new

    def tex(file, data):
        path = os.path.join(folder, file)
        if not os.path.exists(path):
            print('Missing detail layer texture', path)
            return None
        uv = nt.nodes.new('ShaderNodeUVMap')
        uv.uv_map = 'uv1'
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = bpy.data.images.load(path, check_existing=True)
        if data:
            t.image.colorspace_settings.name = 'Non-Color'
        link(uv.outputs['UV'], t.inputs['Vector'])
        return t.outputs['Color']

    def vmath(op, *args):
        n = nt.nodes.new('ShaderNodeVectorMath')
        n.operation = op
        for sock, v in zip(n.inputs, args):
            if isinstance(v, tuple):
                sock.default_value = v
            else:
                link(v, sock)
        return n.outputs['Vector']

    base = bsdf.inputs['Base Color']
    if 'diffuse2' in files and DIFFUSE2_STRENGTH > 0 and base.is_linked:
        extra = tex(files['diffuse2'], False)
        if extra:
            below = base.links[0].from_socket
            mix = nt.nodes.new('ShaderNodeMix')
            mix.data_type = 'RGBA'
            mix.inputs[0].default_value = DIFFUSE2_STRENGTH
            link(below, mix.inputs[6])
            link(extra, mix.inputs[7])
            link(mix.outputs[2], base)

    nmap = next((n for n in nt.nodes if n.type == 'NORMAL_MAP' and n.inputs['Color'].is_linked), None)
    if 'detail' in files and DETAIL_STRENGTH > 0:
        fine = tex(files['detail'], True)
        # older exports unpacked grime masks as normal maps, which leaves green at zero everywhere
        if fine and max(fine.node.image.pixels[1::4]) < 0.02:
            print('Skipping grime mask listed as a detail normal map:', files['detail'])
            nt.nodes.remove(fine.node)
            fine = None
        if fine:
            below = nmap.inputs['Color'].links[0].from_socket if nmap else None
            if nmap is None:
                nmap = nt.nodes.new('ShaderNodeNormalMap')
                link(nmap.outputs['Normal'], bsdf.inputs['Normal'])
            n1 = vmath('MULTIPLY_ADD', below, (2, 2, 2), (-1, -1, -1)) if below else (0.0, 0.0, 1.0)
            n2 = vmath('MULTIPLY_ADD', fine, (2, 2, 2), (-1, -1, -1))
            n2 = vmath('MULTIPLY', n2, (DETAIL_STRENGTH, DETAIL_STRENGTH, 0.0))
            both = vmath('NORMALIZE', vmath('ADD', n1, n2))
            link(vmath('MULTIPLY_ADD', both, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), nmap.inputs['Color'])


def apply_layers(obj_path, objs, before):
    if not DETAIL_LAYERS:
        return
    layers = read_layers(obj_path)
    if not layers:
        return
    done = set()
    for o in objs:
        if o.type != 'MESH':
            continue
        wanted = [(s.material, layers[mat_base(s.material.name)]) for s in o.material_slots
                  if s.material and s.material not in before and mat_base(s.material.name) in layers]
        if not wanted:
            continue
        if not add_uv1(obj_path, o):
            print('No second UV set for', obj_path, '- detail layers skipped')
            continue
        for mat, files in wanted:
            if mat not in done and mat.use_nodes:
                done.add(mat)
                layer_material(mat, files, os.path.dirname(obj_path))


def fix_normal_maps(objs, before):
    """Some Blender versions import map_Bump at strength 0 and as colour, so the normal map does nothing."""
    for o in objs:
        if o.type != 'MESH':
            continue
        for slot in o.material_slots:
            mat = slot.material
            if mat is None or mat in before or not mat.use_nodes:
                continue
            for n in mat.node_tree.nodes:
                if n.type == 'NORMAL_MAP' and n.inputs['Color'].is_linked:
                    n.inputs['Strength'].default_value = 1.0
                    img = getattr(n.inputs['Color'].links[0].from_node, 'image', None)
                    if img:
                        img.colorspace_settings.name = 'Non-Color'


OVERLAY_LIFT = 0.003   # distance a painted-on layer (moss) is raised off the surface under it


def paint_overlays(objs):
    """Faces lying exactly on another material's faces are painted on: alpha 0 shows what is underneath,
    anything else shows the layer's own colour, mixed by alpha only."""
    faces, under = {}, {}   # material -> [(object, polygon, key)], key -> materials
    for o in objs:
        if o.type != 'MESH':
            continue
        place = o.matrix_basis
        for p in o.data.polygons:
            mat = o.material_slots[p.material_index].material if o.material_slots else None
            if mat is None:
                continue
            key = frozenset(tuple(round(c, 3) for c in place @ o.data.vertices[i].co) for i in p.vertices)
            faces.setdefault(mat, []).append((o, p, key))
            under.setdefault(key, set()).add(mat)
    lifted = {}   # object -> vertex indices
    for mat, own in faces.items():
        below = [m for _, _, key in own for m in under[key] if m is not mat]
        covered = sum(len(under[key]) > 1 for _, _, key in own)
        if covered < 0.95 * len(own) or len(faces[below[0]]) <= len(own) or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is None or not bsdf.inputs['Base Color'].is_linked:
            continue
        tex = bsdf.inputs['Base Color'].links[0].from_node
        if tex.type != 'TEX_IMAGE' or tex.image is None:
            continue
        nt.links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])   # replaces any hard cutoff
        if hasattr(mat, 'surface_render_method'):      # Blender 4.2+
            mat.surface_render_method = 'BLENDED'
        else:
            mat.blend_method = 'BLEND'
        for o, p, _ in own:
            lifted.setdefault(o, set()).update(p.vertices)
        print('Painted on:', mat.name, '(%d faces)' % len(own))
    for o, verts in lifted.items():
        normals = {i: o.data.vertices[i].normal.copy() for i in verts}
        for i, n in normals.items():
            o.data.vertices[i].co += n * OVERLAY_LIFT
        o.data.update()


AMBIENT = 0.2          # every surface glows this much in its own colour, so nothing is black (0 = off)
FOAM_COLOUR = (0.75, 0.82, 0.85, 1)
FOAM_STRENGTH = 0.8


def read_water(obj_path):
    """{material name: foam file or '-'} from the '# water' lines in the .mtl."""
    out, cur = {}, None
    try:
        with open(os.path.splitext(obj_path)[0] + '.mtl', 'r') as fh:
            for line in fh:
                line = line.strip()
                if line.startswith('newmtl '):
                    cur = line.split(None, 1)[1].strip()
                elif cur and line.startswith('# water '):
                    out[cur] = line.split(None, 2)[2]
    except OSError as e:
        print('Could not read water materials for', obj_path, e)
    return out


def water_material(mat, foam_path):
    """Clear water: see straight through, with reflections that grow at grazing angles. Foam sits on top."""
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if bsdf is None or out is None:
        return
    link = nt.links.new
    for n in nt.nodes:
        if n.type == 'NORMAL_MAP':
            n.inputs['Strength'].default_value = 0.6
    normal = bsdf.inputs['Normal'].links[0].from_socket if bsdf.inputs['Normal'].is_linked else None

    # the Principled shader is now only the foam
    for name, value in (('Base Color', FOAM_COLOUR), ('Alpha', 1.0), ('Roughness', 0.6)):
        for l in list(bsdf.inputs[name].links):
            nt.links.remove(l)
        bsdf.inputs[name].default_value = value

    clear = nt.nodes.new('ShaderNodeBsdfTransparent')       # white: no tint
    gloss = nt.nodes.new('ShaderNodeBsdfGlossy')
    gloss.inputs['Roughness'].default_value = 0.05
    fresnel = nt.nodes.new('ShaderNodeFresnel')
    fresnel.inputs['IOR'].default_value = 1.33
    if normal:
        link(normal, gloss.inputs['Normal'])
        link(normal, fresnel.inputs['Normal'])
    water = nt.nodes.new('ShaderNodeMixShader')
    link(fresnel.outputs[0], water.inputs[0])
    link(clear.outputs[0], water.inputs[1])
    link(gloss.outputs[0], water.inputs[2])

    top = nt.nodes.new('ShaderNodeMixShader')
    top.inputs[0].default_value = 0.0
    if foam_path and os.path.exists(foam_path):
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = bpy.data.images.load(foam_path, check_existing=True)
        t.image.colorspace_settings.name = 'Non-Color'
        amount = nt.nodes.new('ShaderNodeMath')
        amount.operation = 'MULTIPLY'
        link(t.outputs['Color'], amount.inputs[0])
        amount.inputs[1].default_value = FOAM_STRENGTH
        link(amount.outputs[0], top.inputs[0])
    link(water.outputs[0], top.inputs[1])
    link(bsdf.outputs[0], top.inputs[2])
    link(top.outputs[0], out.inputs['Surface'])
    if hasattr(mat, 'surface_render_method'):
        mat.surface_render_method = 'BLENDED'
    else:
        mat.blend_method = 'BLEND'
    _ALPHA_DONE.add(mat.name)


def apply_water(obj_path, objs, before):
    water = read_water(obj_path)
    done = set()
    for o in objs:
        if o.type != 'MESH':
            continue
        for slot in o.material_slots:
            mat = slot.material
            if mat is None or mat in before or mat in done or not mat.use_nodes:
                continue
            name = re.sub(r'\.\d+$', '', mat.name)
            if name in water:
                done.add(mat)
                foam = water[name]
                water_material(mat, None if foam == '-' else os.path.join(os.path.dirname(obj_path), foam))


def add_ambient():
    """Emission in each material's own base colour. Materials that already glow are left alone."""
    if AMBIENT <= 0:
        return
    for mat in bpy.data.materials:
        if not mat.use_nodes or mat.library or mat.get('ambient_floor'):
            continue
        for n in mat.node_tree.nodes:
            if n.type != 'BSDF_PRINCIPLED':
                continue
            colour = n.inputs.get('Emission Color') or n.inputs.get('Emission')   # 4.0+ / older
            strength = n.inputs['Emission Strength']
            if colour.is_linked or (strength.default_value > 0 and max(colour.default_value[:3]) > 0):
                continue
            base = n.inputs['Base Color']
            if base.is_linked:
                mat.node_tree.links.new(base.links[0].from_socket, colour)
            else:
                colour.default_value = base.default_value
            strength.default_value = AMBIENT
            mat['ambient_floor'] = True
            if hasattr(mat, 'cycles'):
                mat.cycles.emission_sampling = 'NONE'   # don't treat every surface as a lamp


def import_obj(path):
    before = set(bpy.data.objects)
    before_mats = set(bpy.data.materials)
    if hasattr(bpy.ops.wm, 'obj_import'):
        bpy.ops.wm.obj_import(filepath=path, forward_axis='NEGATIVE_Z', up_axis='Y')
    else:
        bpy.ops.import_scene.obj(filepath=path, axis_forward='-Z', axis_up='Y')
    new = [o for o in bpy.data.objects if o not in before]
    fix_normal_maps(new, before_mats)
    apply_layers(path, new, before_mats)   # first, so material reuse sees the layer textures
    apply_water(path, new, before_mats)
    reuse_materials(new, before_mats)
    apply_alpha_modes(path, new)
    paint_overlays(new)   # last, so it replaces the hard cutoff on painted-on layers
    return new


def bounds(objs):
    mn = Vector((1e30, 1e30, 1e30))
    mx = Vector((-1e30, -1e30, -1e30))
    found = False
    for o in objs:
        if o.type != 'MESH':
            continue
        for corner in o.bound_box:
            w = o.matrix_world @ Vector(corner)
            for i in range(3):
                mn[i] = min(mn[i], w[i])
                mx[i] = max(mx[i], w[i])
            found = True
    if not found:
        return Vector((0, 0, 0)), Vector((0, 0, 0))
    return mn, mx


root = bpy.data.collections.new(SCENE_NAME)
bpy.context.scene.collection.children.link(root)

# 1. import every version of every model
items = []
for fid, versions in data['models']:
    grp = bpy.data.collections.new('model_%s' % fid)
    root.children.link(grp)
    vs = []
    for label, obj_name in versions:
        path = os.path.join(MODELS_DIR, obj_name)
        try:
            objs = import_obj(path)
        except Exception as e:
            print('Import failed for', path, e)
            continue
        if not objs:
            continue
        col = bpy.data.collections.new('model_%s_%s' % (fid, label))
        grp.children.link(col)
        for o in objs:
            for c in list(o.users_collection):
                c.objects.unlink(o)
            col.objects.link(o)
        vs.append({'label': label, 'objs': objs})
    if vs:
        items.append({'fid': fid, 'grp': grp, 'versions': vs})

bpy.context.view_layer.update()
if not items:
    raise RuntimeError('Nothing could be imported from %s' % MODELS_DIR)

for it in items:
    it['w'] = 0.0
    it['d'] = 0.0
    for v in it['versions']:
        v['mn'], v['mx'] = bounds(v['objs'])
        it['w'] = max(it['w'], v['mx'].x - v['mn'].x)
        it['d'] = max(it['d'], v['mx'].y - v['mn'].y)

# 2. lay the cells out in rows, smallest first, so similar sizes sit together and each gets room to match
for it in items:
    it['size'] = max(it['w'], it['d'])
    it['pad'] = max(it['size'] * GAP, MIN_GAP) / 2.0   # margin on every side of the cell
    it['cw'] = it['w'] + 2.0 * it['pad']
    it['cd'] = it['d'] + 2.0 * it['pad']
items.sort(key=lambda it: it['size'])
total = sum(it['cw'] * it['cd'] for it in items)
row_limit = max(total ** 0.5 * ROW_WIDTH_FACTOR, max(it['cw'] for it in items))

x = y = row_d = 0.0
for it in items:
    if x > 0 and x + it['cw'] > row_limit:
        x = 0.0
        y += row_d
        row_d = 0.0
    cx = x + it['cw'] / 2.0
    cy = y + it['cd'] / 2.0
    z = 0.0
    for v in it['versions']:
        mn, mx = v['mn'], v['mx']
        delta = Vector((cx - (mn.x + mx.x) / 2.0, cy - (mn.y + mx.y) / 2.0, z - mn.z))
        for o in v['objs']:
            o.location = o.location + delta
        h = mx.z - mn.z
        z += h + max(h * STACK_GAP, MIN_GAP)
    marker = bpy.data.objects.new('model_%s' % it['fid'], None)
    marker.empty_display_type = 'PLAIN_AXES'
    marker.empty_display_size = max(it['size'] * 0.1, 0.1)
    marker.location = (x + it['pad'], y + it['pad'], 0.0)
    it['grp'].objects.link(marker)
    x += it['cw']
    row_d = max(row_d, it['cd'])

print('Laid out %d model(s); %d have several versions stacked vertically.' % (len(items), sum(1 for it in items if len(it['versions']) > 1)))
add_ambient()
"#;