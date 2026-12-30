//! `--manifest-table`: the whole MNF file table as CSV, every row labelled as far as this tool can interpret it.
//!
//! Three sources, in this order:
//!   1. the manifest ids (`Unk1` / `FileIndex`): per-world cell files, placement files, tables, audio, ...
//!   2. the file's own bytes (unless `--no-read`): land heights, texture size, model meshes and texture paths,
//!      particle effect emitters, collision meshes, ...
//!   3. cross-references: which models / creatures / items / terrain layers use a file, which worlds place a model.
//!
//! `status` column:
//!   identified   we know what the file is for, or it has a ZOSFT file name
//!   format-only  we know the file format (a texture, a bank, ...) but nothing says what uses it
//!   unknown      neither; the summary then carries the first bytes and any readable text
//!   unavailable  unknown from the ids, and in an archive that is not in the client files
//!
//! `basis` column: `content` (the bytes were parsed), `id` (manifest ids only), `reference` (something else points
//! at it), `name` (identified by the ZOSFT file name), empty (nothing).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{BufWriter, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use eso_common::mnf::MnfFileEntry;

use crate::archive::{self, Archive};
use crate::landfile::{LandFile, RawTile};
use crate::manifest::{self, TYPE_MASK, WORLD_MASK};
use crate::model_export::{self, RowMap};
use crate::out::Scratch;
use crate::worldlut::csv_field;
use crate::{audio, audio_index, find_ids, hk_tagfile, items, keep_export, lodmesh, model, oodle1, psb2, terrain_textures, worldlut};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Status {
    Identified,
    FormatOnly,
    Unknown,
    Unavailable,
}

impl Status {
    fn as_str(self) -> &'static str {
        match self {
            Status::Identified => "identified",
            Status::FormatOnly => "format-only",
            Status::Unknown => "unknown",
            Status::Unavailable => "unavailable",
        }
    }
}

#[derive(Debug, Clone)]
struct Label {
    kind: String,
    status: Status,
    basis: &'static str,
    summary: String,
    world: Option<u32>,
    cell: Option<(u32, u32)>,
}

impl Label {
    fn new(kind: impl Into<String>, status: Status, basis: &'static str, summary: impl Into<String>) -> Label {
        Label { kind: kind.into(), status, basis, summary: summary.into(), world: None, cell: None }
    }
}

/// At most `keep` distinct notes, plus how many there were in total.
#[derive(Default)]
struct Notes {
    shown: Vec<String>,
    total: usize,
}

impl Notes {
    fn add(&mut self, s: String) {
        if self.shown.contains(&s) {
            return;
        }
        self.total += 1;
        if self.shown.len() < 3 {
            self.shown.push(s);
        }
    }
    fn text(&self) -> String {
        let mut s = self.shown.join(" / ");
        if self.total > self.shown.len() {
            s.push_str(&format!(" (+{} more)", self.total - self.shown.len()));
        }
        s
    }
}

/// Everything learnt from tables and from other files, keyed by MNF FileIndex (of an `Unk1 == 0` entry) unless noted.
#[derive(Default)]
struct Refs {
    used_by: HashMap<u32, Notes>,
    placed_in: HashMap<u32, BTreeSet<u32>>,
    /// Wwise media id (== FileIndex of a .wem entry) -> "GROUP=VALUE".
    sounds: HashMap<u32, Notes>,
    worlds: HashMap<u32, String>,
    /// world -> (cell count, grid width, grid height)
    world_grid: HashMap<u32, (usize, u32, u32)>,
}

impl Refs {
    fn use_by(&mut self, file_index: u32, note: impl Into<String>) {
        if file_index != 0 {
            self.used_by.entry(file_index).or_default().add(note.into());
        }
    }

    fn world(&self, w: u32) -> String {
        match self.worlds.get(&w) {
            Some(n) => format!("world 0x{:x} ({})", w, n),
            None => format!("world 0x{:x}", w),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------------------------------

/// The full file index: `Unk1` in the high half, `FileIndex` in the low half (the same value `manifest.rs` matches on).
/// Hex, so spreadsheets keep every digit.
fn full_index(unk1: u32, file_index: u32) -> String {
    format!("0x{:016X}", ((unk1 as u64) << 32) | file_index as u64)
}

fn le32(b: &[u8], o: usize) -> u32 {
    b.get(o..o + 4).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn be32(b: &[u8], o: usize) -> u32 {
    b.get(o..o + 4).map_or(0, |s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn clip(s: &str, max: usize) -> String {
    let clean: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    if clean.chars().count() <= max {
        clean
    } else {
        format!("{}...", clean.chars().take(max).collect::<String>())
    }
}

/// First bytes as hex plus a few readable strings: the clues for working out an unknown file by hand.
fn clues(b: &[u8]) -> String {
    let head: Vec<String> = b.iter().take(16).map(|x| format!("{:02x}", x)).collect();
    let mut s = format!("starts {}", head.join(" "));
    let text = find_ids::strings(&b[..b.len().min(4096)], 5);
    if !text.is_empty() {
        s.push_str(&format!("; text: {}", clip(&text.into_iter().take(5).collect::<Vec<_>>().join(" | "), 120)));
    }
    s
}

/// The text itself when the file is (nearly) all printable.
fn as_text(b: &[u8]) -> Option<String> {
    let head = &b[..b.len().min(512)];
    let head = head.strip_prefix(&[0xEF, 0xBB, 0xBF][..]).unwrap_or(head);
    if head.len() < 4 {
        return None;
    }
    let printable = head.iter().filter(|&&c| matches!(c, b'\t' | b'\r' | b'\n') || (0x20..0x7F).contains(&c)).count();
    (printable * 100 >= head.len() * 95).then(|| String::from_utf8_lossy(head).split_whitespace().collect::<Vec<_>>().join(" "))
}

fn file_name(path: &str) -> &str {
    path.rsplit(|c| c == '/' || c == '\\').next().unwrap_or(path)
}

fn split_csv(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut it = line.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '"' if quoted && it.peek() == Some(&'"') => {
                cur.push('"');
                it.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. Labels from the manifest ids
// ---------------------------------------------------------------------------------------------------------------------

fn table_name(file_index: u32) -> Option<&'static str> {
    Some(match file_index {
        0x05 => "materials / creature textures",
        0x06 => "creature links",
        0x07 => "creature models",
        0x08 => "creatures",
        0x1B => "FxDef (effect components)",
        0x1E => "FxSoundDef (effect -> sound)",
        0x29 => "terrain textures",
        0x3C => "worlds",
        0x42 => "fixtures (effects per state)",
        0x44 => "terrain layer masks (zones, water, ...)",
        0x45 => "surfaces (water height, lava)",
        0x50 => "item part materials",
        0x55 => "PSBToAudioMappingDef (effect -> sound)",
        0x58 => "item visual templates",
        0x5A => "keeps",
        0x5B => "keep pieces",
        0x5C => "rooms",
        0x67 => "LightDef (light colour)",
        0x6D => "FxLightDef (light node)",
        0x86 => "GlobalAudioDef (creature voice intervals)",
        0x145 => "model list (furniture names)",
        0x171 => "item names",
        _ => return None,
    })
}

/// Guesses from the readable text inside tables that have no confirmed name: (confidence, guess).
/// Move an entry into `table_name` once it is confirmed.
fn table_guess(file_index: u32) -> Option<(&'static str, &'static str)> {
    Some(match file_index {
        0x1C | 0x1D | 0x20 | 0x21 | 0x8A | 0x17F => ("medium", "effects attached to skeleton nodes (FX_Hand_R, FX_Head, ...)"),
        0x1F | 0x4D | 0x63 | 0x6A | 0x6E | 0x136 => ("medium", "animation name lists (c_ attack, l_ idle, e_ emote clips)"),
        0x27 => ("medium", "attack animation data"),
        0x28 => ("low", "creature kinds (Giantbat, Lamia, ...)"),
        0x31 => ("low", "art object / material names (TRE_DEC_..., Material #23)"),
        0x43 => ("low", "named objects, including destructibles"),
        0x48 => ("high", "maps (zone/map_base paths)"),
        0x6B => ("low", "body types (Breton_M, Zombie, Monkey, ...)"),
        0x82 | 0x9F | 0x102 | 0x155 | 0x160 | 0xC5 => ("low", "rig / bone name settings"),
        0x8D => ("medium", "alliance banner states"),
        0xB3 => ("medium", "keep wall models"),
        0xB5 => ("high", "cinematic videos (.bik paths)"),
        0xBC | 0x140 | 0x18D => ("medium", "player animations (torch, mount, aim)"),
        0xDB | 0x125 | 0x1F9 => ("medium", "UI settings (fonts, text animations)"),
        0xE0 => ("medium", "provisioning ingredient categories"),
        0xE3 => ("high", "runestones (enchanting)"),
        0x107 => ("medium", "main quest keys (QUESTMQ...)"),
        0x130 | 0x139 => ("medium", "assassination paired animations"),
        0x138 => ("high", "NPC equipment loadouts (e.g. Breton Light Robe w/Staff)"),
        0x185 => ("high", "store / upgrade web links"),
        0x1FC => ("medium", "seasons"),
        _ => return None,
    })
}

fn cell_type_name(ty: u32) -> Option<(&'static str, &'static str)> {
    Some(match ty {
        0x01 => ("land", "terrain cell (heightmap, blend weights, normals, holes, clutter)"),
        0x0A => ("terrain-lod", "low-detail terrain mesh covering 2x2 cells"),
        0x0C => ("colourmap", "terrain colour map texture"),
        0x0D => ("colourmap-overlay", "terrain colour overlay texture"),
        0x15 => ("cell-placement", "objects placed in this cell"),
        _ => return None,
    })
}

fn label_from_ids(e: &MnfFileEntry, refs: &Refs) -> Label {
    use Status::*;
    let (u, fi) = (e.unknown1, e.file_index);

    if (u == audio::AUDIO_ID_A && fi == audio::AUDIO_ID_B) || (u == audio::AUDIO_ID_B && fi == audio::AUDIO_ID_A) {
        return Label::new("audio-names", Identified, "id", "audio name table (events, switches, states)");
    }

    match u >> 16 {
        0x4000 => {
            let (w, ty) = ((u >> 5) & WORLD_MASK, u & TYPE_MASK);
            let (x, z) = (fi >> 16, fi & 0xFFFF);
            let mut l = match cell_type_name(ty) {
                Some((kind, what)) => Label::new(kind, Identified, "id", format!("{}: cell ({},{}) of {}", what, x, z, refs.world(w))),
                None => Label::new(
                    format!("cell-type-0x{:02x}", ty), Unknown, "id",
                    format!("unknown per-cell file type 0x{:02x}: cell ({},{}) of {}", ty, x, z, refs.world(w)),
                ),
            };
            l.world = Some(w);
            l.cell = Some((x, z));
            return l;
        }
        0x4400 => {
            let mut l = Label::new("world-toc", Identified, "id", format!("table of contents for {}", refs.world(fi)));
            if let Some((n, gw, gh)) = refs.world_grid.get(&fi) {
                l.summary.push_str(&format!(", {} terrain cells in a {}x{} grid", n, gw, gh));
            }
            l.world = Some(fi);
            return l;
        }
        0x4800 => {
            let (w, ty) = ((u >> 5) & WORLD_MASK, u & TYPE_MASK);
            let mut l = match (ty, fi) {
                (manifest::PLACEMENT_TYPE, 0) => Label::new("placement", Identified, "id", format!("main object placement list of {}", refs.world(w))),
                (manifest::PLACEMENT_TYPE_SECONDARY, 0) => Label::new("placement-2", Identified, "id", format!("secondary object placement list of {}", refs.world(w))),
                (0, _) => Label::new("foliage-grid", Identified, "id", format!("foliage billboard texture grid of {}", refs.world(w))),
                _ => Label::new(
                    format!("world-type-0x{:02x}", ty), Unknown, "id",
                    format!("unknown per-world file type 0x{:02x} (FileIndex {}) of {}", ty, fi, refs.world(w)),
                ),
            };
            l.world = Some(w);
            return l;
        }
        _ => {}
    }

    if u == manifest::TABLE_HIGH | 1 {
        let what = table_name(fi).map(|n| format!(" ({})", n)).unwrap_or_default();
        return Label::new("table-companion", FormatOnly, "id", format!("probably the companion record stream of data table 0x{:x}{}", fi, what));
    }

    if u >> 28 == 0x6 {
        let variant = if u != manifest::TABLE_HIGH || e.id1 != 0 { format!(" (variant: Unk1 0x{:08X}, ID1 {})", u, e.id1) } else { String::new() };
        return match table_name(fi) {
            Some(n) => Label::new("table", Identified, "id", format!("data table 0x{:x}: {}{}", fi, n, variant)),
            None => {
                let guess = table_guess(fi).map(|(c, g)| format!(", guess ({} confidence): {}", c, g)).unwrap_or_default();
                Label::new("table", Unknown, "id", format!("unnamed data table 0x{:x}{}{}", fi, guess, variant))
            }
        };
    }

    match u {
        audio_index::UNK1_BANK => Label::new("soundbank", FormatOnly, "id", format!("Wwise sound bank {}", fi)),
        audio_index::UNK1_MEDIA_BANK => Label::new("voice-or-media-bank", FormatOnly, "id", format!("voice table or media bank {}", fi)),
        audio_index::UNK1_SPECIAL => Label::new("audio-special", FormatOnly, "id", format!("audio system file {} (name table / init bank / event bank group)", fi)),
        audio_index::UNK1_WEM => Label::new("sound", FormatOnly, "id", format!("audio clip, media id {}", fi)),
        0 => Label::new("asset", Unknown, "", ""),
        _ => Label::new(format!("unk1-0x{:08x}", u), Unknown, "", format!("unrecognised id group: Unk1 0x{:08X}, FileIndex {}", u, fi)),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Labels from the bytes
// ---------------------------------------------------------------------------------------------------------------------

/// Put what the bytes say on top of what the ids said.
fn refine(l: &mut Label, kind: Option<&str>, status: Status, detail: String) {
    l.basis = "content";
    let generic = l.kind == "asset" || l.kind.starts_with("unk1-");
    // Recognising the format of an unknown per-cell / per-world type or table does not explain what it is for.
    if status == Status::Identified || generic {
        l.status = l.status.min(status);
    }
    if let Some(k) = kind {
        if generic {
            l.kind = k.to_string();
        }
    }
    if !detail.is_empty() {
        if !l.summary.is_empty() {
            l.summary.push_str(" | ");
        }
        l.summary.push_str(&detail);
    }
}

fn describe_land(l: &mut Label, b: &[u8]) {
    let file = match LandFile::from_bytes(b, "manifest table") {
        Ok(Some(f)) => f,
        _ => return refine(l, Some("land"), Status::FormatOnly, "land file that did not parse".into()),
    };
    let channels = file.available_channels();
    let names: Vec<String> = channels.iter().map(|&c| crate::channel_label(c)).collect();
    let mut s = format!("layers: {}", names.join(" "));
    if let Some(RawTile::Scalar { values, .. }) = file.channel_tile_raw(0) {
        let (lo, hi) = values.iter().filter(|v| v.is_finite()).fold((f32::MAX, f32::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
        if lo <= hi {
            s = format!("height {:.1}..{:.1}; {}", lo, hi, s);
        }
    }
    refine(l, Some("land"), Status::Identified, s);
}

/// Havok tagfile (`u32 size, "TAG0"`, then `SDKV`, `DATA`, `TYPE`, ... sections). The art tool leaves the source
/// scene path and the object's name in `DATA`; `TYPE` lists class names, so it is not searched for names.
fn describe_havok(b: &[u8]) -> String {
    let mut data: &[u8] = b;
    let mut version = String::new();
    let mut o = 8;
    while o + 8 <= b.len() {
        let size = (be32(b, o) & 0x3FFF_FFFF) as usize;
        if size < 8 || o + size > b.len() {
            break;
        }
        match &b[o + 4..o + 8] {
            b"SDKV" => version = String::from_utf8_lossy(&b[o + 8..o + size]).into_owned(),
            b"DATA" => data = &b[o + 8..o + size],
            _ => {}
        }
        o += size;
    }
    let text = find_ids::strings(data, 4);
    let physics = text.iter().any(|t| t == "hknpPhysicsSceneData");
    let mut s = format!("Havok {} {}", version, if physics { "physics / collision data" } else { "data" });
    // the object's name follows the physics system's default name
    if let Some(name) = text.iter().skip_while(|t| *t != "Default Physics System").nth(1) {
        s.push_str(&format!(" for '{}'", clip(name, 80)));
    }
    if let Some(src) = text.iter().find(|t| t.to_ascii_lowercase().ends_with(".max")) {
        s.push_str(&format!("; source {}", src));
    }
    s
}

/// Emitter names, then the textures and meshes they use (file names only; the file holds no FileIndex for them).
fn describe_particles(b: &[u8]) -> Result<String, String> {
    let emitters = psb2::parse(b)?;
    let mut names = Vec::new();
    let mut textures = BTreeSet::new();
    let mut meshes = BTreeSet::new();
    for e in &emitters {
        names.push(e.name.as_str());
        for a in &e.assets {
            let file = file_name(a);
            let lower = file.to_ascii_lowercase();
            if lower.ends_with(".dds") || lower.ends_with(".tga") {
                textures.insert(file);
            } else {
                meshes.insert(file);
            }
        }
    }
    let mut s = format!("particle effect, {} emitter(s): {}", emitters.len(), names.join(", "));
    for (what, set) in [("textures", textures), ("meshes", meshes)] {
        if !set.is_empty() {
            s.push_str(&format!("; {}: {}", what, set.into_iter().collect::<Vec<_>>().join(", ")));
        }
    }
    Ok(s)
}

/// The same facts as `describe_havok`, for the older binary tagfile container.
fn describe_hk_tagfile(b: &[u8]) -> Result<String, String> {
    let file = hk_tagfile::parse(b)?;
    let of = |class: &'static str| file.objects.iter().filter(move |(c, _)| c == class).map(|(_, v)| v);
    let text = |v: &hk_tagfile::Value, member: &str| v.get(member).and_then(hk_tagfile::Value::text).map(str::to_string);

    let bodies: Vec<String> = of("hkpRigidBody").filter_map(|v| text(v, "name")).collect();
    let (mut vertices, mut triangles) = (0usize, 0usize);
    for mesh in of("hkpSimpleMeshShape") {
        vertices += mesh.get("vertices").map_or(0, hk_tagfile::Value::len);
        triangles += mesh.get("triangles").map_or(0, hk_tagfile::Value::len);
    }

    let physics = file.objects.iter().any(|(c, _)| c == "hkpPhysicsData");
    let mut s = format!("Havok {} {}", file.sdk, if physics { "physics / collision data" } else { "data" });
    if let Some(name) = bodies.first() {
        s.push_str(&format!(" for '{}'", clip(name, 80)));
    }
    if bodies.len() > 1 {
        s.push_str(&format!(" (+{} more bodies)", bodies.len() - 1));
    }
    if triangles > 0 {
        s.push_str(&format!("; mesh of {} vertices, {} triangles", vertices, triangles));
    } else {
        // some other kind of shape: name the classes so they can be looked at
        let shapes: BTreeSet<&str> = file.objects.iter().map(|(c, _)| c.as_str()).filter(|c| c.ends_with("Shape")).collect();
        if !shapes.is_empty() {
            s.push_str(&format!("; shapes: {}", shapes.into_iter().collect::<Vec<_>>().join(" ")));
        }
    }
    if let Some(src) = of("hkxScene").find_map(|v| text(v, "asset")).filter(|p| !p.is_empty()) {
        s.push_str(&format!("; source {}", src));
    }
    Ok(s)
}

fn describe_dds(b: &[u8]) -> String {
    let four = &b[84.min(b.len())..88.min(b.len())];
    let format = if four.iter().all(|c| c.is_ascii_alphanumeric()) && four.len() == 4 {
        String::from_utf8_lossy(four).into_owned()
    } else {
        format!("{}-bit", le32(b, 88))
    };
    format!("{}x{} {} texture, {} mip(s)", le32(b, 16), le32(b, 12), format, le32(b, 28).max(1))
}

fn describe_model(l: &mut Label, b: &[u8], id: u32, refs: &mut Refs) {
    // expand once here rather than in every reader below
    let b: &[u8] = &oodle1::expand_gr2(b);
    let refs_in_file = model_export::texture_refs(b);
    let Some(d) = model_export::model_details(b) else {
        let paths = model_export::path_like_strings(b);
        for t in refs_in_file {
            refs.use_by(t, format!("texture of model {}", id));
        }
        let detail = format!("model (.gr2) that could not be fully parsed{}", paths.first().map(|p| format!("; path {}", p)).unwrap_or_default());
        return refine(l, Some("model"), Status::FormatOnly, detail);
    };
    let mesh = d.meshes.iter().find(|m| !m.is_empty()).cloned().unwrap_or_else(|| "(unnamed mesh)".into());
    let mut s = format!("model '{}': {} mesh(es), {} tris", mesh, d.meshes.len(), d.triangles);
    if d.bones > 1 {
        s.push_str(&format!(", {} bones", d.bones));
    }
    let mut first_path = None;
    let mut named = BTreeSet::new();
    for m in &d.materials {
        for map in &m.maps {
            named.insert(map.file_index);
            let original = if map.original_path.is_empty() { String::new() } else { format!(" ({})", file_name(&map.original_path)) };
            refs.use_by(map.file_index, format!("{} of model {} '{}'{}", map.usage.trim(), id, mesh, original));
            if first_path.is_none() && !map.original_path.is_empty() {
                first_path = Some(map.original_path.clone());
            }
        }
    }
    // texture records that the material table did not account for
    for t in refs_in_file.iter().filter(|t| !named.contains(t)) {
        refs.use_by(*t, format!("texture of model {} '{}'", id, mesh));
    }
    match first_path.or_else(|| d.other_paths.first().cloned()) {
        Some(p) => s.push_str(&format!("; source texture {}", p)),
        None if !refs_in_file.is_empty() => s.push_str(&format!("; texture FileIndex {}", refs_in_file[0])),
        None => s.push_str("; no textures referenced"),
    }
    // some files keep the art scene they were exported from, which names the thing (e.g. the armour set)
    if d.from_file_name.to_ascii_lowercase().ends_with(".max") {
        s.push_str(&format!("; source scene {}", d.from_file_name));
    }
    refine(l, Some("model"), Status::Identified, s);
}

/// Model ids of a placement file (world or cell): u32 tag, u32 count, count x 96-byte records, model id at +68.
fn placed_models(b: &[u8]) -> Option<Vec<u32>> {
    let n = le32(b, 4) as usize;
    let end = n.checked_mul(96)?.checked_add(8)?;
    (b.len() >= 8 && end <= b.len()).then(|| (0..n).map(|i| le32(b, 8 + i * 96 + 68)).collect())
}

fn describe_table(l: &mut Label, b: &[u8]) {
    // Without the table magic these are still-encoded bytes: row counts or "text" read from them would be noise.
    let rows = find_ids::parse_rows(b);
    if rows.is_empty() {
        if l.kind == "table" {
            l.kind = "table-undecoded".into();
        }
        l.summary.push_str(" | contents could not be decoded by this reader");
        return;
    }
    let lo = rows.iter().map(|r| r.payload.len()).min().unwrap_or(0);
    let hi = rows.iter().map(|r| r.payload.len()).max().unwrap_or(0);
    let mut text: Vec<String> = Vec::new();
    for r in rows.iter().take(200) {
        for s in find_ids::strings(r.payload, 5) {
            if text.len() < 4 && !text.contains(&s) {
                text.push(s);
            }
        }
    }
    let mut s = format!("{} rows of {}..{} bytes", rows.len(), lo, hi);
    if !text.is_empty() {
        s.push_str(&format!("; sample text: {}", clip(&text.join(" | "), 140)));
    }
    // a table is "identified" by its id alone; reading it does not name an unnamed one
    let status = l.status;
    refine(l, None, status, s);
}

fn describe(l: &mut Label, e: &MnfFileEntry, b: &Vec<u8>, refs: &mut Refs) {
    use Status::*;
    if b.is_empty() {
        return refine(l, Some("empty"), Identified, "empty file".into());
    }
    if l.kind == "placement" || l.kind == "placement-2" || l.kind == "cell-placement" {
        return match placed_models(b) {
            Some(ids) => {
                let world = l.world.unwrap_or(0);
                let distinct: BTreeSet<u32> = ids.iter().copied().collect();
                for &m in &distinct {
                    refs.placed_in.entry(m).or_default().insert(world);
                }
                refine(l, None, Identified, format!("{} objects using {} different models", ids.len(), distinct.len()));
            }
            None => refine(l, None, FormatOnly, format!("placement layout did not fit; {}", clues(b))),
        };
    }
    if l.kind == "world-toc" {
        let text = find_ids::strings(b, 4);
        return refine(l, None, Identified, if text.is_empty() { String::new() } else { format!("lists: {}", clip(&text.join(" "), 200)) });
    }

    // Containers that start with a recognisable magic.
    if b.len() >= 4 && b[..4] == [0xFA, 0xFA, 0xEB, 0xEB] {
        if l.kind == "asset" {
            l.kind = "table".into();
            l.status = FormatOnly;
        }
        return describe_table(l, b);
    }
    if b.starts_with(b"PSB2") {
        return match describe_particles(b) {
            Ok(s) => refine(l, Some("particle-effect"), Identified, s),
            Err(err) => refine(l, Some("particle-effect"), FormatOnly, format!("PSB2 that did not parse: {}", err)),
        };
    }
    if hk_tagfile::is_tagfile(b) {
        return match describe_hk_tagfile(b) {
            Ok(s) => refine(l, Some("havok"), Identified, s),
            Err(err) => refine(l, Some("havok"), FormatOnly, format!("Havok tagfile that did not parse: {}", err)),
        };
    }
    if b.get(4..8) == Some(&b"TAG0"[..]) {
        return refine(l, Some("havok"), Identified, describe_havok(b));
    }
    if le32(b, 0) == 0xBEEF_000C {
        return describe_land(l, b);
    }
    if le32(b, 0) == lodmesh::FILE_MAGIC {
        let fi = le32(b, 5);
        return refine(l, Some("terrain-lod"), Identified, format!("LOD mesh for block at cell ({},{})", fi >> 16, fi & 0xFFFF));
    }
    if b.starts_with(b"DDS ") && b.len() >= 128 {
        return refine(l, Some("texture"), FormatOnly, describe_dds(b));
    }
    if b.len() >= 140 && &b[12..16] == b"DDS " {
        return refine(l, Some("texture"), FormatOnly, describe_dds(&b[12..]));
    }
    if b.starts_with(b"BKHD") {
        let detail = match audio_index::parse_bank(b) {
            Ok(k) => format!("bank id {}: {} embedded clip(s), {} object(s)", k.id, k.media.len(), k.objs.len()),
            Err(_) => "bank that did not parse".into(),
        };
        return refine(l, Some("soundbank"), FormatOnly, detail);
    }
    if (b.starts_with(b"RIFF") || b.starts_with(b"RIFX")) && b.get(8..12) == Some(&b"WAVE"[..]) {
        let mut s = "Wwise audio".to_string();
        if b.starts_with(b"RIFF") && b.get(12..16) == Some(&b"fmt "[..]) && b.len() >= 32 {
            let channels = u16::from_le_bytes([b[22], b[23]]);
            let (rate, per_second) = (le32(b, 24), le32(b, 28));
            s = format!("audio, {} channel(s), {} Hz", channels, rate);
            if per_second > 0 {
                s.push_str(&format!(", about {:.1}s", b.len() as f64 / per_second as f64));
            }
        }
        return refine(l, Some("sound"), FormatOnly, s);
    }

    let ext = archive::guess_extension(b);
    if ext == "gr2" {
        return describe_model(l, b, e.file_index, refs);
    }
    if let Some(t) = as_text(b) {
        return refine(l, Some("text"), FormatOnly, format!("text: {}", clip(&t, 160)));
    }
    if ext != "bin" {
        return refine(l, Some(&ext), FormatOnly, format!("looks like .{}; {}", ext, clues(b)));
    }
    let status = l.status;
    refine(l, None, status, clues(b));
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. References from tables
// ---------------------------------------------------------------------------------------------------------------------

/// Every source is optional: a failure costs some labels, not the run.
fn optional(what: &str, f: impl FnOnce() -> Result<(), String>) {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {}
        Ok(Err(e)) => eprintln!("Warning: {} not used for labels: {}", what, e),
        Err(_) => eprintln!("Warning: {} not used for labels: the parser failed.", what),
    }
}

fn table_data(archive: &Archive, fi: u32, label: &str) -> Result<Vec<u8>, String> {
    let m = crate::table_match(archive, fi, label)?;
    crate::table_bytes(archive, &m, label)
}

fn collect_refs(archive: &Archive, read: bool) -> Refs {
    let mut refs = Refs::default();

    for w in manifest::list_worlds_with_cells(archive.entries()) {
        refs.world_grid.insert(w.world, (w.cell_count, w.grid_w(), w.grid_h()));
    }

    optional("world table", || {
        let data = table_data(archive, manifest::WORLD_LUT_FILE_INDEX, "world table")?;
        let zones = crate::lang_group(archive, worldlut::ZONE_NAME_GROUP);
        for w in worldlut::parse(&data).map_err(|e| e.to_string())?.0 {
            let name = match zones.get(&w.zone_id) {
                Some(z) if !z.is_empty() => format!("{} / {}", z, w.name),
                _ => w.name.clone(),
            };
            refs.worlds.insert(w.world_id, name);
        }
        Ok(())
    });

    optional("model list", || {
        let data = table_data(archive, manifest::MODEL_LIST_FILE_INDEX, "model list")?;
        let names = crate::lang_group(archive, model::MODEL_NAME_GROUP);
        for r in model::parse(&data).map_err(|e| e.to_string())? {
            if let Some(n) = names.get(&r.value_b).filter(|n| !n.is_empty()) {
                refs.use_by(r.value_a, format!("furniture '{}'", n));
            }
        }
        Ok(())
    });

    optional("terrain textures", || {
        let data = table_data(archive, terrain_textures::TERRAIN_TEXTURE_FILE_INDEX, "terrain textures table")?;
        for t in terrain_textures::parse(&data)? {
            refs.use_by(t.tex1, format!("terrain texture {} (first map)", t.id));
            refs.use_by(t.tex2, format!("terrain texture {} (second map)", t.id));
        }
        Ok(())
    });

    optional("keep pieces", || {
        let data = table_data(archive, keep_export::PIECES_FILE_INDEX, "keep pieces")?;
        for (piece, m) in keep_export::parse_pieces(&data)? {
            refs.use_by(m, format!("keep piece {}", piece));
        }
        Ok(())
    });

    optional("creatures", || {
        let found = crate::table_matches(archive, &crate::CREATURE_TABLES)?;
        let t: Vec<_> = found
            .iter()
            .map(|m| crate::load_table(archive, m, "creature"))
            .collect::<Result<_, _>>()?;
        let names = crate::lang_group(archive, crate::creature::CREATURE_NAME_GROUP);
        let scratch = Scratch::new("table_creatures").map_err(|e| e.to_string())?;
        let path = scratch.path().join("creatures.csv");
        crate::creature::build_csv(&t[0], &t[1], &t[2], &t[3], &names, &path).map_err(|e| e.to_string())?;
        // table_id,creature_id,model,skeleton,diffuse,normal,specular,name
        for line in std::fs::read_to_string(&path).map_err(|e| e.to_string())?.lines().skip(1) {
            let p = split_csv(line);
            if p.len() < 8 {
                continue;
            }
            let n = |i: usize| p[i].parse::<u32>().unwrap_or(0);
            let who = if p[7].is_empty() { format!("creature {}", n(0)) } else { format!("creature '{}'", p[7]) };
            for (i, role) in [(2, "model"), (3, "skeleton"), (4, "diffuse"), (5, "normal"), (6, "specular")] {
                refs.use_by(n(i), format!("{} of {}", role, who));
            }
        }
        Ok(())
    });

    optional("items", || {
        let found = crate::table_matches(archive, &crate::ITEM_TABLES)?;
        let t: Vec<_> = found
            .iter()
            .map(|m| crate::load_table(archive, m, "item"))
            .collect::<Result<_, _>>()?;
        let names = crate::lang_group(archive, items::ITEM_NAME_GROUP);
        let scratch = Scratch::new("table_items").map_err(|e| e.to_string())?;
        let path = scratch.path().join("items.csv");
        // Unnamed parts would be named from their mesh; the read pass labels those models itself.
        let no_mesh_names = |_: &[u32]| HashMap::new();
        items::build_csv(&t[2], &t[1], &t[0], &t[3], &names, &no_mesh_names, &path).map_err(|e| e.to_string())?;
        for r in std::fs::read_to_string(&path).map_err(|e| e.to_string())?.lines().skip(1) {
            let p = split_csv(r);
            if p.len() < 9 {
                continue;
            }
            let n = |i: usize| p[i].parse::<u32>().unwrap_or(0);
            let who = if p[7].is_empty() { format!("item template {}", n(0)) } else { format!("item '{}'", p[7]) };
            for (i, role) in [(2, "model"), (8, "second model"), (3, "diffuse"), (4, "tint"), (5, "normal"), (6, "specular")] {
                refs.use_by(n(i), format!("{} of {}", role, who));
            }
        }
        Ok(())
    });

    // The audio join reads every sound bank, so it is skipped with --no-read.
    if read {
        optional("sound names", || {
            let scratch = Scratch::new("table_audio").map_err(|e| e.to_string())?;
            crate::build_audio_index(archive, scratch.path())?;
            let csv = std::fs::read_to_string(scratch.path().join("audio_name_to_media.csv")).map_err(|e| e.to_string())?;
            // switch_group,switch_value,n_paths,media_id,...
            for line in csv.lines().skip(1) {
                let p = split_csv(line);
                if p.len() > 3 {
                    if let Ok(media) = p[3].parse::<u32>() {
                        refs.sounds.entry(media).or_default().add(format!("{}={}", p[0], p[1]));
                    }
                }
            }
            Ok(())
        });
    }

    refs
}

/// Add what other tables / files say about this entry.
fn apply_refs(l: &mut Label, e: &MnfFileEntry, rows: &RowMap, refs: &Refs) {
    let add = |l: &mut Label, text: String| {
        // the "who uses it" part goes first: it is the most readable thing about an asset
        l.summary = if l.summary.is_empty() { text } else { format!("{} | {}", text, l.summary) };
        l.status = Status::Identified;
        if l.basis != "content" {
            l.basis = "reference";
        }
    };

    if e.unknown1 == audio_index::UNK1_WEM {
        if let Some(n) = refs.sounds.get(&e.file_index) {
            add(l, format!("sound for {}", n.text()));
        }
    }
    if e.unknown1 != 0 {
        return;
    }
    // References are by FileIndex and the exporters take the first entry that has it.
    if rows.get(&e.file_index).and_then(|v| v.first()).map(|r| r.index) != Some(e.index) {
        return;
    }
    if let Some(n) = refs.used_by.get(&e.file_index) {
        add(l, n.text());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------------------------------------------------

/// Entries at the start of the manifest that are left out of the table altogether (`--skip-first` overrides).
pub const SKIP_FIRST: usize = 1149;

pub struct RunArgs<'a> {
    pub archive: &'a Archive,
    /// Number of leading entries to ignore: not listed, not read, never the target of a reference.
    pub skip: usize,
    pub out_dir: &'a Path,
    pub read: bool,
    pub dry_run: bool,
}

pub fn run(a: &RunArgs) -> Result<(), String> {
    let all = a.archive.entries();
    let skip = a.skip.min(all.len());
    let entries = &all[skip..];
    // built from what is kept, so a FileIndex never resolves to an ignored entry
    let rows = model_export::build_rows(entries);
    println!("Ignoring the first {} manifest entries.", skip);
    let available = |e: &MnfFileEntry| (e.archive_index as u32) < manifest::UNAVAILABLE_ARCHIVE_THRESHOLD;
    let is_table = |e: &MnfFileEntry| e.unknown1 >> 28 == 0x6;

    if a.dry_run {
        let n = entries.iter().filter(|e| available(e)).count();
        let bytes: u64 = entries.iter().filter(|e| available(e)).map(|e| e.size as u64).sum();
        println!("Dry run: {} rows; {} would be read ({:.1} GB uncompressed). --no-read skips that.", entries.len(), n, bytes as f64 / 1e9);
        return Ok(());
    }

    println!("Collecting names and references from the tables...");
    let mut refs = collect_refs(a.archive, a.read);
    let mut labels: Vec<Label> = entries.iter().map(|e| label_from_ids(e, &refs)).collect();

    if a.read {
        // Parsers can panic on a file that only looks like their format: keep going and keep the console readable.
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));

        let (tables, plain): (Vec<u32>, Vec<u32>) = entries
            .iter()
            .filter(|e| available(e))
            .map(|e| e.index)
            .partition(|&i| is_table(&all[i as usize]));
        println!("Reading {} files and {} tables...", plain.len(), tables.len());

        for &i in &tables {
            let l = &mut labels[i as usize - skip];
            if l.kind == "table-companion" {
                continue;
            }
            let ok = catch_unwind(AssertUnwindSafe(|| {
                a.archive.table(i).or_else(|_| a.archive.read(i)).map(|b| describe_table(l, &b))
            }));
            match ok {
                Ok(Ok(())) => {}
                Ok(Err(msg)) => l.summary.push_str(&format!(" | read failed: {}", clip(&msg, 100))),
                Err(_) => l.summary.push_str(" | parser failed on this file"),
            }
        }

        let (mut done, mut failed) = (0usize, 0usize);
        let total = plain.len();
        a.archive.read_each(&plain, |e, data| {
            let l = &mut labels[e.index as usize - skip];
            match data {
                Ok(b) => {
                    if catch_unwind(AssertUnwindSafe(|| describe(l, e, &b, &mut refs))).is_err() {
                        l.summary.push_str(" | parser failed on this file");
                        failed += 1;
                    }
                }
                Err(msg) => {
                    l.summary.push_str(&format!(" | read failed: {}", clip(&msg, 100)));
                    let extra = e.compressed_size.wrapping_sub(e.size);
                    if e.compress_type == 1 && extra > 0 && extra <= 64 && extra % 2 == 0 {
                        l.summary.push_str(&format!("; stored {} bytes larger than its size, so maybe Oodle rather than zlib", extra));
                    }
                    failed += 1;
                }
            }
            done += 1;
            if done % 20_000 == 0 {
                println!("  {} / {}", done, total);
            }
        });
        std::panic::set_hook(hook);
        if failed > 0 {
            println!("{} file(s) could not be read or parsed (noted in their summary).", failed);
        }
    }

    for (e, l) in entries.iter().zip(labels.iter_mut()) {
        apply_refs(l, e, &rows, &refs);
        if let Some(name) = a.archive.name(e) {
            // a ZOSFT file name is enough to count as identified
            if l.status != Status::Identified {
                l.status = Status::Identified;
                l.basis = "name";
            }
            if l.summary.is_empty() {
                l.summary = format!("file named {}", file_name(name));
            }
        }
        if !available(e) {
            if l.status == Status::Unknown {
                l.status = Status::Unavailable;
            }
            l.summary.push_str(if l.summary.is_empty() { "in an archive that is not in the client files" } else { " | archive not in the client files" });
        }
        if l.summary.is_empty() {
            l.summary = format!("art/data file (Unk1 0), FileIndex {}{}", e.file_index, if a.read { "" } else { "; not read" });
        }
    }

    write_outputs(a, entries, &labels, &refs)
}

fn write_outputs(a: &RunArgs, entries: &[MnfFileEntry], labels: &[Label], refs: &Refs) -> Result<(), String> {
    std::fs::create_dir_all(a.out_dir).map_err(|e| format!("failed to create '{}': {}", a.out_dir.display(), e))?;
    let all_path = a.out_dir.join("manifest_table.csv");
    let unknown_path = a.out_dir.join("manifest_unknown.csv");
    let groups_path = a.out_dir.join("manifest_groups.csv");
    let io = |e: std::io::Error| format!("failed to write into '{}': {}", a.out_dir.display(), e);

    let mut all = BufWriter::new(std::fs::File::create(&all_path).map_err(io)?);
    let mut unknown = BufWriter::new(std::fs::File::create(&unknown_path).map_err(io)?);
    let header = "file_index,status,type,summary,world,world_name,cell_x,cell_z,basis,id1,unk1,size,zsize,hash,offset,ztype,arch,unk2,filename";
    writeln!(all, "{}", header).map_err(io)?;
    writeln!(unknown, "{}", header).map_err(io)?;

    let mut counts: BTreeMap<Status, usize> = BTreeMap::new();
    // (type, status) -> (rows, total size, example FileIndexes)
    let mut groups: BTreeMap<(String, Status), (usize, u64, Vec<String>)> = BTreeMap::new();

    for (e, l) in entries.iter().zip(labels) {
        let world = l.world.map(|w| format!("0x{:x}", w)).unwrap_or_default();
        let world_name = l.world.and_then(|w| refs.worlds.get(&w)).map(String::as_str).unwrap_or("");
        let (x, z) = l.cell.map(|(x, z)| (x.to_string(), z.to_string())).unwrap_or_default();
        let line = format!(
            "{},{},{},{},{},{},{},{},{},0x{:08X},0x{:08X},{},{},0x{:08X},0x{:08X},{},{},0x{:04X},{}",
            full_index(e.unknown1, e.file_index), l.status.as_str(), l.kind, csv_field(&clip(&l.summary, 500)), world, csv_field(world_name), x, z, l.basis,
            e.id1, e.unknown1, e.size, e.compressed_size, e.hash, e.offset,
            e.compress_type, e.archive_index, e.unknown2, csv_field(a.archive.name(e).unwrap_or(""))
        );
        writeln!(all, "{}", line).map_err(io)?;
        if l.status == Status::Unknown {
            writeln!(unknown, "{}", line).map_err(io)?;
        }
        *counts.entry(l.status).or_default() += 1;
        let g = groups.entry((l.kind.clone(), l.status)).or_default();
        g.0 += 1;
        g.1 += e.size as u64;
        let id = full_index(e.unknown1, e.file_index);
        if g.2.len() < 5 && !g.2.contains(&id) {
            g.2.push(id);
        }
    }
    all.flush().map_err(io)?;
    unknown.flush().map_err(io)?;

    let mut order: Vec<_> = groups.into_iter().collect();
    order.sort_by_key(|((_, s), (n, _, _))| (*s != Status::Unknown, std::cmp::Reverse(*n)));
    let mut g = BufWriter::new(std::fs::File::create(&groups_path).map_err(io)?);
    writeln!(g, "type,status,rows,total_bytes,example_file_indexes").map_err(io)?;
    for ((kind, status), (n, size, ex)) in order {
        writeln!(g, "{},{},{},{},{}", kind, status.as_str(), n, size, ex.join(" ")).map_err(io)?;
    }
    g.flush().map_err(io)?;

    println!();
    for (s, n) in counts {
        println!("{:>12}: {}", s.as_str(), n);
    }
    println!("Wrote {}\n      {}\n      {}", all_path.display(), unknown_path.display(), groups_path.display());
    if labels.len() >= 1_048_576 {
        println!("Note: manifest_table.csv has more rows than a spreadsheet can open (1,048,576); start from the other two files.");
    }
    Ok(())
}