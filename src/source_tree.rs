//! `--source-tree`: browse the archive by the artists' own paths (`C:\EsoGameData\...\foo_D.dds`).
//!
//! Every file is scanned for such paths. A model's material maps give both the path and the FileIndex of the texture,
//! which ties the two together exactly; other mentions of the same path (or, failing that, the same file name, if only
//! one texture has it) are matched to those. Models and collision files also record the `.max` scene they came from:
//! those scenes become folders holding what was exported from them.
//!
//! Output:
//!   _files/<Unk1+FileIndex>.<ext>   one real copy of each file that is needed
//!   tree/C/EsoGameData/...          hard links to those copies (no extra disk space; NTFS needs no admin rights)
//!   paths.csv                       every path found, what it resolved to and who mentions it

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use eso_common::mnf::MnfFileEntry;

use crate::archive::{self, Archive};
use crate::{hk_tagfile, manifest, model_export, oodle1};

pub struct RunArgs<'a> {
    pub archive: &'a Archive,
    pub skip: usize,
    pub out_dir: &'a Path,
    /// Keep only paths containing this (ignoring case).
    pub filter: Option<String>,
    /// Scan and write paths.csv, but export nothing.
    pub dry_run: bool,
}

#[derive(Default)]
struct Found {
    path: String,
    /// entries tied to this path by a FileIndex
    exact: BTreeSet<u32>,
    /// models / collision files made from this scene, with the name to give each
    made_from_it: BTreeMap<u32, String>,
    mentioned_by: BTreeSet<u32>,
    /// models that belong at this path, worked out from where their texture is, with the name to give each
    models: BTreeMap<u32, String>,
}

#[derive(Default)]
struct Index {
    /// keyed by the path in lower case with `\` separators
    paths: BTreeMap<String, Found>,
    filter: Option<String>,
    /// models with no usable texture path, and their names
    unplaced: BTreeMap<u32, String>,
}

impl Index {
    fn entry(&mut self, path: &str) -> Option<&mut Found> {
        let path = normalise(path)?;
        let key = path.to_lowercase();
        if self.filter.as_ref().map_or(false, |f| !key.contains(f.as_str())) {
            return None;
        }
        let f = self.paths.entry(key).or_default();
        if f.path.is_empty() {
            f.path = path;
        }
        Some(f)
    }

    fn mention(&mut self, path: &str, by: u32) {
        if let Some(f) = self.entry(path) {
            if f.mentioned_by.len() < 5 {
                f.mentioned_by.insert(by);
            }
        }
    }
}

/// `C:\a\b.ext` with single backslashes, or `None` if this is not an absolute path to a file.
fn normalise(p: &str) -> Option<String> {
    let b = p.trim().as_bytes();
    if b.len() < 4 || !b[0].is_ascii_alphabetic() || b[1] != b':' || (b[2] != b'\\' && b[2] != b'/') {
        return None;
    }
    let parts: Vec<&str> = p.trim()[3..].split(['\\', '/']).filter(|s| !s.is_empty() && *s != ".").collect();
    let name = parts.last()?;
    name.rsplit_once('.')?;
    Some(format!("{}:\\{}", (b[0] as char).to_ascii_uppercase(), parts.join("\\")))
}

const TEXTURE_EXTENSIONS: &[&str] = &["dds", "tga", "psd", "png", "tiff", "tif", "jpeg", "jpg", "bmp", "exr", "hdr"];
/// Other source files worth listing. Longer spellings come before their prefixes.
const OTHER_EXTENSIONS: &[&str] = &["max", "fbx", "obj", "gr2", "hkx", "hkt", "xml", "txt", "hlsl", "fxh", "fx", "lua", "wav", "bik", "swf", "ma", "mb"];

/// Length of the known extension that `s` (the text after a dot) starts with. Random bytes often look like
/// `X:\7`.p`, so anything else is noise. Extensions of 3+ letters may have junk stuck on the end; shorter may not.
fn known_extension(s: &[u8]) -> Option<usize> {
    let run = s.iter().take_while(|c| c.is_ascii_alphanumeric()).count();
    TEXTURE_EXTENSIONS.iter().chain(OTHER_EXTENSIONS)
        .find(|e| run >= e.len() && s[..e.len()].eq_ignore_ascii_case(e.as_bytes()) && (e.len() >= 3 || run == e.len()))
        .map(|e| e.len())
}

fn is_texture_path(p: &str) -> bool {
    p.rsplit_once('.').map_or(false, |(_, ext)| TEXTURE_EXTENSIONS.iter().any(|e| ext.eq_ignore_ascii_case(e)))
}

/// Every `X:\...\name.ext` in raw bytes. Text is cut after the last thing that looks like an extension, because
/// some formats put no terminator after a string.
fn scan_paths(b: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 3 < b.len() {
        let starts = b[i].is_ascii_alphabetic()
            && b[i + 1] == b':'
            && (b[i + 2] == b'\\' || b[i + 2] == b'/')
            && (i == 0 || !b[i - 1].is_ascii_alphanumeric());
        if !starts {
            i += 1;
            continue;
        }
        let len = b[i + 3..].iter().take(512).take_while(|&&c| (32..127).contains(&c) && !b"<>:\"|?*".contains(&c)).count();
        let s = &b[i..i + 3 + len];
        let mut end = None;
        for (dot, _) in s.iter().enumerate().filter(|(_, &c)| c == b'.') {
            if let Some(ext) = known_extension(&s[dot + 1..]) {
                end = Some(dot + 1 + ext);
            }
        }
        if let Some(end) = end {
            out.push(String::from_utf8_lossy(&s[..end]).into_owned());
        }
        i += 3 + len;
    }
    out
}

/// `...\Ruins\textures\x_D.dds` + `Column` -> `...\Ruins\Column.gr2`
fn model_path(texture: &str, mesh: &str) -> Option<String> {
    let texture = normalise(texture)?;
    let (mut dir, _) = texture.rsplit_once('\\')?;
    if let Some((up, last)) = dir.rsplit_once('\\') {
        if last.eq_ignore_ascii_case("textures") {
            dir = up;
        }
    }
    Some(format!("{}\\{}.gr2", dir, mesh.replace(['\\', '/'], "_")))
}

/// Records a model at the path its texture implies, or as unplaced if there is none. The texture and mesh name
/// are chosen the same way as for the "source texture" text in --manifest-table.
fn place_model(index: &mut Index, row: u32, d: Option<&model_export::ModelDetails>) {
    let mesh = d.and_then(|d| d.meshes.iter().find(|m| !m.is_empty())).map_or("model", String::as_str);
    let texture = d.and_then(|d| {
        let mut maps = d.materials.iter().flat_map(|m| &m.maps).map(|m| &m.original_path);
        maps.find(|p| !p.is_empty()).or_else(|| d.other_paths.iter().find(|p| is_texture_path(p)))
    });
    match texture.and_then(|t| model_path(t, mesh)) {
        // `entry` returns None only when --source-filter excludes the path
        Some(path) => {
            if let Some(f) = index.entry(&path) {
                f.models.insert(row, mesh.to_string());
            }
        }
        None if index.filter.is_none() => {
            index.unplaced.insert(row, mesh.to_string());
        }
        None => {}
    }
}

fn full_index(e: &MnfFileEntry) -> String {
    format!("{:016X}", ((e.unknown1 as u64) << 32) | e.file_index as u64)
}

fn scan_file(index: &mut Index, row: u32, bytes: &[u8], by_file_index: &HashMap<u32, u32>) {
    let ext = archive::guess_extension(&bytes.to_vec());
    if matches!(ext.as_str(), "dds" | "xv4" | "wem" | "bnk" | "ogg" | "riff") {
        return;
    }
    if hk_tagfile::is_tagfile(bytes) {
        // strings here are length-prefixed, so take them from the parser
        if let Ok(file) = hk_tagfile::parse(bytes) {
            let name = file.objects.iter().find(|(c, _)| c == "hkpRigidBody").and_then(|(_, v)| v.get("name")?.text());
            let scene = file.objects.iter().filter(|(c, _)| c == "hkxScene").find_map(|(_, v)| v.get("asset")?.text());
            if let Some(f) = scene.and_then(|s| index.entry(s)) {
                f.made_from_it.insert(row, name.unwrap_or("collision").to_string());
            }
        }
        return;
    }
    let bytes = oodle1::expand_gr2(bytes);
    for p in scan_paths(&bytes) {
        index.mention(&p, row);
    }
    if ext != "gr2" {
        return;
    }
    let details = model_export::model_details(&bytes);
    place_model(index, row, details.as_ref());
    let Some(d) = details else { return };
    for map in d.materials.iter().flat_map(|m| &m.maps) {
        if let (Some(&target), Some(f)) = (by_file_index.get(&map.file_index), index.entry(&map.original_path)) {
            f.exact.insert(target);
        }
    }
    let name = d.meshes.first().cloned().unwrap_or_else(|| "model".into());
    if d.from_file_name.to_ascii_lowercase().ends_with(".max") {
        if let Some(f) = index.entry(&d.from_file_name) {
            f.made_from_it.insert(row, name);
        }
    }
}

/// Makes one path component safe to create on Windows. The text comes from game data, so `..` must not survive.
fn safe(part: &str) -> String {
    let s: String = part.chars().map(|c| if c < ' ' || "<>:\"/\\|?*".contains(c) { '_' } else { c }).collect();
    let s = s.trim_end_matches(['.', ' ']);
    let stem = s.split('.').next().unwrap_or("").to_ascii_uppercase();
    let device = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (stem.len() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT")) && stem.ends_with(|c: char| c.is_ascii_digit()));
    if s.is_empty() || device {
        format!("_{}", s)
    } else {
        s.to_string()
    }
}

#[derive(Default)]
struct Tree {
    /// lower-case folder path -> the spelling used first, so `Art` and `art` become one folder
    folders: HashMap<String, PathBuf>,
}

impl Tree {
    fn folder(&mut self, root: &Path, parts: &[&str]) -> PathBuf {
        let mut at = root.to_path_buf();
        let mut key = String::new();
        for part in parts {
            let part = safe(part);
            key.push('/');
            key.push_str(&part.to_lowercase());
            at = self.folders.entry(key.clone()).or_insert_with(|| at.join(&part)).clone();
        }
        at
    }
}

/// What `run` would write for these bytes: (kind, size). Matches the export step, which drops the xv4 header.
fn exported_size(bytes: &[u8]) -> (&'static str, u64) {
    let len = bytes.len() as u64;
    if hk_tagfile::is_tagfile(bytes) {
        return ("collision", len);
    }
    match archive::guess_extension(&bytes.to_vec()).as_str() {
        "gr2" => ("models", len),
        "dds" => ("textures", len),
        "xv4" => ("textures", len.saturating_sub(12)),
        _ => ("other", len),
    }
}

fn human(n: u64) -> String {
    format!("{:.2} GB ({} bytes)", n as f64 / (1u64 << 30) as f64, n)
}

/// Prints how much disk the exported files need. `files` has one item per real file in `_files`.
fn print_sizes<'a>(files: impl Iterator<Item = &'a (&'static str, u64)>) {
    // NTFS allocates whole clusters, normally 4 KB
    let mut totals: BTreeMap<&str, (usize, u64, u64)> = BTreeMap::new();
    for &(kind, len) in files {
        let t = totals.entry(kind).or_default();
        t.0 += 1;
        t.1 += len;
        t.2 += len.div_ceil(4096) * 4096;
    }
    let (mut count, mut size, mut on_disk) = (0, 0, 0);
    println!("Disk space needed:");
    for (kind, &(n, s, d)) in &totals {
        println!("  {:<10} {:>8} files  {}", kind, n, human(d));
        count += n;
        size += s;
        on_disk += d;
    }
    println!("  {:<10} {:>8} files  {}", "TOTAL", count, human(on_disk));
    println!("  (file contents alone: {})", human(size));
}

fn csv(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

pub fn run(a: &RunArgs) -> Result<(), String> {
    let all = a.archive.entries();
    let entries = &all[a.skip.min(all.len())..];
    let readable = |e: &&MnfFileEntry| (e.archive_index as u32) < manifest::UNAVAILABLE_ARCHIVE_THRESHOLD;

    let mut by_file_index: HashMap<u32, u32> = HashMap::new();
    for e in entries.iter().filter(readable).filter(|e| e.unknown1 == 0) {
        by_file_index.entry(e.file_index).or_insert(e.index);
    }

    let mut index = Index { filter: a.filter.as_ref().map(|f| f.to_lowercase().replace('/', "\\")), ..Index::default() };
    let wanted: Vec<u32> = entries.iter().filter(readable).map(|e| e.index).collect();
    println!("Scanning {} files for source paths...", wanted.len());
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let (mut done, mut failed) = (0usize, 0usize);
    let mut sizes: HashMap<u32, (&str, u64)> = HashMap::new();
    a.archive.read_each(&wanted, |e, data| {
        match data {
            Ok(b) => {
                sizes.insert(e.index, exported_size(&b));
                let ok = catch_unwind(AssertUnwindSafe(|| scan_file(&mut index, e.index, &b, &by_file_index)));
                failed += ok.is_err() as usize;
            }
            Err(_) => failed += 1,
        }
        done += 1;
        if done % 10000 == 0 {
            println!("  {} / {} files, {} paths so far", done, wanted.len(), index.paths.len());
        }
    });
    std::panic::set_hook(hook);
    println!("{} distinct paths ({} files could not be read or parsed).", index.paths.len(), failed);

    // file name -> the entries an exact path with that name points at
    let file_name = |key: &str| key.rsplit('\\').next().unwrap_or(key).to_string();
    let mut by_name: HashMap<String, BTreeSet<u32>> = HashMap::new();
    for (key, f) in &index.paths {
        if !f.exact.is_empty() {
            by_name.entry(file_name(key)).or_default().extend(&f.exact);
        }
    }

    let entry = |row: u32| &all[row as usize];
    fs::create_dir_all(a.out_dir).map_err(|e| format!("cannot create '{}': {}", a.out_dir.display(), e))?;
    let csv_path = a.out_dir.join("paths.csv");
    let mut report = std::io::BufWriter::new(fs::File::create(&csv_path).map_err(|e| format!("cannot write '{}': {}", csv_path.display(), e))?);
    writeln!(report, "path,status,file_indexes,mentioned_by").map_err(|e| e.to_string())?;

    // row -> the (folder, name without extension) places it has to appear
    let mut links: BTreeMap<u32, Vec<(Vec<String>, String)>> = BTreeMap::new();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for (key, f) in &index.paths {
        let (drive, rest) = f.path.split_at(1);
        let mut parts: Vec<String> = vec![drive.to_string()];
        parts.extend(rest.trim_start_matches([':', '\\']).split('\\').map(str::to_string));
        let (status, targets): (&str, Vec<u32>) = if !f.models.is_empty() {
            parts.pop();
            for (&row, name) in &f.models {
                // several models with one name in one folder are told apart by FileIndex
                let stem = if f.models.len() > 1 { format!("{}~{:X}", name, entry(row).file_index) } else { name.clone() };
                links.entry(row).or_default().push((parts.clone(), stem));
            }
            ("model", f.models.keys().copied().collect())
        } else if !f.made_from_it.is_empty() {
            for (&row, name) in &f.made_from_it {
                links.entry(row).or_default().push((parts.clone(), format!("{}~{:X}", name, entry(row).file_index)));
            }
            ("source-folder", f.made_from_it.keys().copied().collect())
        } else {
            let named = by_name.get(&file_name(key)).filter(|s| s.len() == 1);
            let (status, targets) = match (f.exact.is_empty(), named) {
                (false, _) => ("linked", f.exact.iter().copied().collect()),
                (true, Some(s)) => ("name-match", s.iter().copied().collect()),
                (true, None) => ("not-resolved", Vec::new()),
            };
            let name = parts.pop().unwrap_or_default();
            let stem = name.rsplit_once('.').map_or(name.as_str(), |(s, _)| s);
            for &row in &targets {
                // one path, several textures (different models disagree): keep them all, told apart by FileIndex
                let stem = if targets.len() > 1 { format!("{}~{:X}", stem, entry(row).file_index) } else { stem.to_string() };
                links.entry(row).or_default().push((parts.clone(), stem));
            }
            (status, targets)
        };
        *counts.entry(status).or_default() += 1;
        let ids = |rows: &[u32]| rows.iter().map(|&r| format!("0x{}", full_index(entry(r)))).collect::<Vec<_>>().join(" ");
        let by: Vec<u32> = f.mentioned_by.iter().copied().collect();
        writeln!(report, "{},{},{},{}", csv(&f.path), status, ids(&targets), ids(&by)).map_err(|e| e.to_string())?;
    }
    for (&row, name) in &index.unplaced {
        let stem = format!("{}~{:X}", name, entry(row).file_index);
        let shown = format!("_no_texture_path\\{}.gr2", stem);
        writeln!(report, "{},no-texture-path,0x{},", csv(&shown), full_index(entry(row))).map_err(|e| e.to_string())?;
        links.entry(row).or_default().push((vec!["_no_texture_path".to_string()], stem));
        *counts.entry("no-texture-path").or_default() += 1;
    }
    report.flush().map_err(|e| e.to_string())?;
    for (status, n) in &counts {
        println!("  {:<14} {}", status, n);
    }
    println!("Wrote {}", csv_path.display());
    if a.dry_run {
        println!("Dry run: {} files would be exported.", links.len());
        // entries with the same full index share one file in _files, so count it once
        let files: HashMap<String, (&str, u64)> =
            links.keys().filter_map(|&row| Some((full_index(entry(row)), *sizes.get(&row)?))).collect();
        print_sizes(files.values());
        return Ok(());
    }

    // canonical form so that Windows accepts paths longer than 260 characters
    let out = fs::canonicalize(a.out_dir).map_err(|e| e.to_string())?;
    let (store, root) = (out.join("_files"), out.join("tree"));
    fs::create_dir_all(&store).map_err(|e| e.to_string())?;

    println!("Exporting {} files...", links.len());
    let rows: Vec<u32> = links.keys().copied().collect();
    let mut tree = Tree::default();
    let (mut exported, mut linked, mut errors) = (0usize, 0usize, 0usize);
    a.archive.read_each(&rows, |e, data| {
        let result = data.and_then(|bytes| {
            let mut ext = if hk_tagfile::is_tagfile(&bytes) { "hkx".to_string() } else { archive::guess_extension(&bytes) };
            let bytes = if ext == "dds" || ext == "xv4" {
                ext = "dds".into();
                archive::dds_from_bytes(bytes)?
            } else {
                bytes
            };
            let real = store.join(format!("{}.{}", full_index(e), ext));
            if fs::metadata(&real).map_or(true, |m| m.len() != bytes.len() as u64) {
                fs::write(&real, &bytes).map_err(|x| format!("{}: {}", real.display(), x))?;
            }
            exported += 1;
            for (parts, stem) in links.get(&e.index).into_iter().flatten() {
                let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
                let folder = tree.folder(&root, &parts);
                fs::create_dir_all(&folder).map_err(|x| format!("{}: {}", folder.display(), x))?;
                let link = folder.join(format!("{}.{}", safe(stem), ext));
                let link = match fs::metadata(&link) {
                    // already there: the same content from an earlier run, or another file wanting this name
                    Ok(_) if fs::read(&link).map_or(false, |old| old == bytes) => continue,
                    Ok(_) => folder.join(format!("{}~{:X}.{}", safe(stem), e.file_index, ext)),
                    Err(_) => link,
                };
                if !link.exists() {
                    fs::hard_link(&real, &link)
                        .map_err(|x| format!("hard link {}: {} (the output folder must be on NTFS or similar)", link.display(), x))?;
                }
                linked += 1;
            }
            Ok(())
        });
        if let Err(msg) = result {
            if errors < 10 {
                eprintln!("  Warning: {}", msg);
            }
            errors += 1;
        }
    });
    println!("{} files exported, {} links made, {} problems. Browse {}", exported, linked, errors, root.display());
    Ok(())
}