//! `--unused-models`: 3D world models that no world places.
//!
//!   1. Read every placement file of every world: primary (0x02), secondary (0x01) and per-cell (0x15).
//!   2. Collect the models that game tables give to creatures, items, furniture and keeps.
//!   3. Read every plain file (Unk1 == 0), keep the .gr2 ones, and give each a category.
//!
//! Output, in `out_dir`:
//!   unused_world_models.csv  the answer: models in category `unused_world`
//!   all_models.csv           every model with its category, to check what was filtered out and why
//!   unused_folders.csv       the unused models counted by source art folder
//!
//! Every file has to be read to find out which ones are models, so a full run is slow.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use crate::archive::{self, Archive};
use crate::{creature, items, keep_export, manifest, model, model_export};

// ---- filters to tune ------------------------------------------------------------------------------------------------

/// A model with any source path containing one of these (lower case, `\` separators) is not a world model.
/// These are first guesses at the art tree: check them against all_models.csv.
const EXCLUDED_PATHS: &[&str] = &[
    "\\armor\\", "\\armour\\", "\\weapons\\", "\\characters\\", "\\creatures\\", "\\monsters\\", "\\costumes\\", "\\hair\\",
];
/// More skeleton bones than this = treated as a character / worn model.
const MAX_WORLD_BONES: usize = 1;

// ---------------------------------------------------------------------------------------------------------------------

const UNUSED: &str = "unused_world";
const HEADER: &str = "model_id,model_id_hex,category,mnf_index,arch,bytes,meshes,bones,triangles,size_x,size_y,size_z,mesh_name,source_path,source_scene,same_name_placed\n";

pub struct RunArgs<'a> {
    pub archive: &'a Archive,
    pub rows: &'a model_export::RowMap,
    pub out_dir: &'a Path,
    pub dry_run: bool,
}

#[derive(Default)]
struct Refs {
    creature: HashSet<u32>,
    item: HashSet<u32>,
    furniture: HashSet<u32>,
    keep: HashSet<u32>,
}

struct Model {
    id: u32,
    index: u32,
    arch: u32,
    bytes: u32,
    parsed: bool,
    meshes: usize,
    bones: usize,
    triangles: u64,
    size: [f32; 3],
    mesh_name: String,
    /// Texture art paths, then the .max scene, then any other path in the file.
    paths: Vec<String>,
    source_scene: String,
}

fn available(arch: u32) -> bool {
    arch < manifest::UNAVAILABLE_ARCHIVE_THRESHOLD
}

/// Every placement file of every world, and how many are in archives that can't be read.
fn placement_files(archive: &Archive) -> (Vec<u32>, usize) {
    let entries = archive.entries();
    let mut worlds: HashSet<u32> = manifest::list_worlds_with_cells(entries).iter().map(|w| w.world).collect();
    let per_world = manifest::filter_placement_manifest_all(
        entries,
        &[manifest::PLACEMENT_TYPE, manifest::PLACEMENT_TYPE_SECONDARY],
    );
    // a world can have a placement file without any terrain cells
    worlds.extend(per_world.keys().map(|(w, _)| *w));

    let mut found: Vec<(u32, u32)> = per_world.values().map(|p| (p.index, p.arch)).collect();
    for &w in &worlds {
        found.extend(manifest::filter_cell_placement_manifest(entries, w).iter().map(|c| (c.index, c.arch)));
    }
    found.sort_unstable();
    found.dedup();
    let total = found.len();
    let readable: Vec<u32> = found.into_iter().filter(|f| available(f.1)).map(|f| f.0).collect();
    let skipped = total - readable.len();
    (readable, skipped)
}

/// Same header and 96-byte records for world and cell files; the model id is at +68.
fn placed_ids(b: &[u8], out: &mut HashSet<u32>) -> Option<()> {
    let count = u32::from_le_bytes(b.get(4..8)?.try_into().ok()?) as usize;
    let records = b.get(8..count.checked_mul(96)?.checked_add(8)?)?;
    for r in records.chunks_exact(96) {
        out.insert(u32::from_le_bytes(r[68..72].try_into().ok()?));
    }
    Some(())
}

/// Any failure here is fatal: a missing table would list all of its models as unused.
fn table_refs(archive: &Archive, out_dir: &Path) -> Result<Refs, String> {
    let mut refs = Refs::default();
    let io = |e: std::io::Error| e.to_string();
    let load = |which: &[(u32, &str)]| -> Result<Vec<creature::Table>, String> {
        crate::table_matches(archive, which)?.iter().map(|m| crate::load_table(archive, m, "reference")).collect()
    };
    let number = |p: &[String], i: usize| p.get(i).and_then(|s| s.parse::<u32>().ok()).filter(|n| *n != 0);
    let tmp = out_dir.join("_refs.tmp.csv");

    // table_id,creature_id,model,skeleton,diffuse,normal,specular,name
    let t = load(&crate::CREATURE_TABLES)?;
    creature::build_csv(&t[0], &t[1], &t[2], &t[3], &HashMap::new(), &tmp).map_err(io)?;
    for line in std::fs::read_to_string(&tmp).map_err(io)?.lines().skip(1) {
        let p = items::split_csv(line);
        refs.creature.extend([2, 3].iter().filter_map(|&i| number(&p, i)));
    }

    // template_id,part,model,diffuse,tint,normal,specular,name,model2
    let t = load(&crate::ITEM_TABLES)?;
    let no_mesh_names = |_: &[u32]| HashMap::new();
    items::build_csv(&t[2], &t[1], &t[0], &t[3], &HashMap::new(), &no_mesh_names, &tmp).map_err(io)?;
    for line in std::fs::read_to_string(&tmp).map_err(io)?.lines().skip(1) {
        let p = items::split_csv(line);
        refs.item.extend([2, 8].iter().filter_map(|&i| number(&p, i)));
    }
    let _ = std::fs::remove_file(&tmp);

    let data = |fi: u32, label: &str| -> Result<Vec<u8>, String> {
        let m = crate::table_match(archive, fi, label)?;
        crate::table_bytes(archive, &m, label)
    };
    let furniture = model::parse(&data(manifest::MODEL_LIST_FILE_INDEX, "model list")?).map_err(io)?;
    refs.furniture.extend(furniture.iter().map(|r| r.value_a));
    let pieces = keep_export::parse_pieces(&data(keep_export::PIECES_FILE_INDEX, "keep pieces")?)?;
    refs.keep.extend(pieces.values().copied());

    println!(
        "Table references: {} creature, {} item, {} furniture, {} keep piece model ids.",
        refs.creature.len(), refs.item.len(), refs.furniture.len(), refs.keep.len()
    );
    Ok(refs)
}

fn describe(id: u32, index: u32, arch: u32, bytes: &[u8]) -> Model {
    let mut m = Model {
        id, index, arch, bytes: bytes.len() as u32, parsed: false, meshes: 0, bones: 0, triangles: 0,
        size: [0.0; 3], mesh_name: String::new(), paths: Vec::new(), source_scene: String::new(),
    };
    let Ok(Some(d)) = catch_unwind(AssertUnwindSafe(|| model_export::model_details(bytes))) else { return m };
    m.parsed = true;
    m.meshes = d.meshes.len();
    m.bones = d.bones;
    m.triangles = d.triangles;
    if let Some((mn, mx)) = d.bbox {
        m.size = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]];
    }
    m.mesh_name = d.meshes.iter().find(|n| !n.is_empty()).cloned().unwrap_or_default();
    m.paths = d.materials.iter().flat_map(|x| x.maps.iter().map(|t| t.original_path.clone())).collect();
    if d.from_file_name.to_ascii_lowercase().ends_with(".max") {
        m.source_scene = d.from_file_name.clone();
        m.paths.push(d.from_file_name);
    }
    m.paths.extend(d.other_paths);
    m.paths.retain(|p| !p.is_empty());
    m
}

/// First match wins, so a placed model is `placed` whatever else uses it.
fn category(m: &Model, placed: &HashSet<u32>, refs: &Refs) -> &'static str {
    let excluded_path = || {
        m.paths.iter().any(|p| {
            let p = p.replace('/', "\\").to_ascii_lowercase();
            EXCLUDED_PATHS.iter().any(|x| p.contains(x))
        })
    };
    if placed.contains(&m.id) { "placed" }
    else if refs.creature.contains(&m.id) { "creature" }
    else if refs.item.contains(&m.id) { "item" }
    else if refs.furniture.contains(&m.id) { "furniture" }
    else if refs.keep.contains(&m.id) { "keep_piece" }
    else if !m.parsed { "unparsed" }
    else if m.meshes == 0 || m.triangles == 0 { "no_geometry" }
    else if excluded_path() { "excluded_path" }
    else if m.bones > MAX_WORLD_BONES { "skinned" }
    else { UNUSED }
}

fn quoted(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

fn write(path: &Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|e| format!("failed to write '{}': {}", path.display(), e))
}

pub fn run(a: &RunArgs) -> Result<(), String> {
    let (placements, unreadable) = placement_files(a.archive);
    let mut plain: Vec<u32> = a.rows.values().flatten().filter(|r| available(r.arch)).map(|r| r.index).collect();
    plain.sort_unstable();
    println!(
        "{} placement file(s) to read ({} in unavailable archives), {} plain file(s) to search for models.",
        placements.len(), unreadable, plain.len()
    );
    if a.dry_run {
        println!("Dry run complete; nothing was read or written.");
        return Ok(());
    }
    std::fs::create_dir_all(a.out_dir).map_err(|e| format!("failed to create '{}': {}", a.out_dir.display(), e))?;

    // tables first: quick, and fails before the slow passes
    let refs = table_refs(a.archive, a.out_dir)?;

    let mut placed: HashSet<u32> = HashSet::new();
    let (mut read, mut failed) = (0usize, 0usize);
    a.archive.read_each(&placements, |e, data| {
        match data {
            Ok(b) if placed_ids(&b, &mut placed).is_some() => read += 1,
            Ok(_) => { eprintln!("  placement file {}: layout did not fit", e.index); failed += 1; }
            Err(msg) => { eprintln!("  placement file {}: {}", e.index, msg); failed += 1; }
        }
    });
    println!("Read {} placement file(s): {} distinct models placed.", read, placed.len());

    // Panics from odd files are caught in `describe`; don't print each one.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut models: Vec<Model> = Vec::new();
    let (mut done, mut model_failures) = (0usize, 0usize);
    a.archive.read_each(&plain, |e, data| {
        match data {
            Ok(b) => {
                if archive::guess_extension(&b) == "gr2" {
                    models.push(describe(e.file_index, e.index, e.archive_index as u32, &b));
                }
            }
            Err(_) => model_failures += 1,
        }
        done += 1;
        if done % 20_000 == 0 {
            println!("  {} / {} files, {} models", done, plain.len(), models.len());
        }
    });
    std::panic::set_hook(hook);

    // one row per id: references resolve to the first entry with that FileIndex
    models.sort_by_key(|m| (m.id, m.index));
    models.dedup_by_key(|m| m.id);

    let placed_names: HashSet<String> = models.iter()
        .filter(|m| placed.contains(&m.id) && !m.mesh_name.is_empty())
        .map(|m| m.mesh_name.to_ascii_lowercase())
        .collect();

    let mut all = String::from(HEADER);
    let mut unused = String::from(HEADER);
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut folders: BTreeMap<String, usize> = BTreeMap::new();
    for m in &models {
        let c = category(m, &placed, &refs);
        *counts.entry(c).or_insert(0) += 1;
        let source = m.paths.first().map(String::as_str).unwrap_or("");
        let mut line = String::new();
        let _ = writeln!(
            line,
            "{},0x{:X},{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{},{},{},{}",
            m.id, m.id, c, m.index, m.arch, m.bytes, m.meshes, m.bones, m.triangles,
            m.size[0], m.size[1], m.size[2], quoted(&m.mesh_name), quoted(source), quoted(&m.source_scene),
            if c != "placed" && placed_names.contains(&m.mesh_name.to_ascii_lowercase()) { "yes" } else { "" }
        );
        all.push_str(&line);
        if c == UNUSED {
            unused.push_str(&line);
            let folder = source.rfind(|ch| ch == '\\' || ch == '/').map_or("(no path)", |i| &source[..i]);
            *folders.entry(folder.to_ascii_lowercase()).or_insert(0) += 1;
        }
    }

    let mut folders: Vec<(String, usize)> = folders.into_iter().collect();
    folders.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
    let mut folder_csv = String::from("folder,unused_models\n");
    for (f, n) in &folders {
        let _ = writeln!(folder_csv, "{},{}", quoted(f), n);
    }

    write(&a.out_dir.join("all_models.csv"), &all)?;
    write(&a.out_dir.join("unused_world_models.csv"), &unused)?;
    write(&a.out_dir.join("unused_folders.csv"), &folder_csv)?;

    println!("\n{} models found:", models.len());
    for (c, n) in &counts {
        println!("  {:<14} {:>7}", c, n);
    }
    let known: HashSet<u32> = models.iter().map(|m| m.id).collect();
    println!("{} placed model id(s) matched no .gr2 that was read.", placed.difference(&known).count());
    println!("Results -> {}", a.out_dir.display());
    if failed > 0 || unreadable > 0 || model_failures > 0 {
        eprintln!(
            "WARNING: incomplete data. {} placement file(s) failed, {} were unavailable, {} plain file(s) could not be read. \
             Some models listed as unused may be placed in the missing files.",
            failed, unreadable, model_failures
        );
    }
    Ok(())
}
