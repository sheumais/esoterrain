//! Audio name table (manifest Unk1/FileIndex pair 0x00000003 + 0x20000008).
//!
//! The entry is a raw file (read with `Archive::read`, not an EsoFileData table). Layout, all little-endian:
//!
//! ```text
//! u32 version (4)
//! u32 event_count
//!   event_count  x  Name
//! u32 n, n x Group     (switch groups: ZCONTENTREGISTRY, AMBIENCEDISTANCE, ..._AMBIENCES, ...)
//! u32 n, n x Name      (game parameters / RTPCs: AZIMUTH, COMBATMUSICSCORE, ...)
//! u32 n, n x Name      (buses / fx: _DSP_REVERB_..., _DELAY_..., _DB_...)
//! u32 n, n x Group     (always 0 in the PTS dump seen so far)
//! u32 n, n x Group     (state groups: GAMEPLAYSTATE, LOCATIONTYPE, ...)
//!
//! Name  = u32 hash, u16 len, len bytes of ASCII, NUL
//! Group = Name, u32 member_count, member_count x Name
//! ```
//!
//! `hash` is the 32-bit FNV-1 (multiply, then xor) of the lower-cased name, i.e. the Wwise short id.
//! The section names below are inferred from the contents, so rename them if you know better.
//!
//! Three Def tables (EsoFileData, read with `Archive::table`, file_index = Def type id) reference these names by hash.
//! They are decoded below and written next to `audio.csv` with the hashes resolved to names:
//!
//! * `FxSoundDef` (0x1E)             -> `audio_fx_sound.csv`:   effect -> Wwise (switch group, switch value)
//! * `PSBToAudioMappingDef` (0x55)   -> `audio_psb_mapping.csv`: `.psb` key hash -> Wwise (switch group, switch value)
//! * `GlobalAudioDef` (0x86)         -> `audio_global.csv`:     (animation tag, creature) -> min/max interval
//!
//! Everything in those tables is big-endian (floats excepted, which are little-endian). Offsets below are from the start of
//! the entry, i.e. the 32-byte `####` entry header is included. Each result is marked confirmed / inferred / unknown.

use std::collections::HashMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::creature::Table;
use crate::model::be32;
use crate::worldlut::csv_field;

/// Manifest `Unk1` / `FileIndex` values of the entry. They are matched in either column order.
pub const AUDIO_ID_A: u32 = 0x0000_0003;
pub const AUDIO_ID_B: u32 = 0x2000_0008;

const SECTION_NAMES: [&str; 6] = ["event", "switch", "game_parameter", "bus_fx", "unused", "state"];

#[derive(Debug, Clone)]
pub struct Name {
    pub hash: u32,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct Group {
    pub head: Name,
    pub members: Vec<Name>,
}

#[derive(Debug, Default)]
pub struct AudioTable {
    pub version: u32,
    pub events: Vec<Name>,
    pub switches: Vec<Group>,
    pub game_parameters: Vec<Name>,
    pub buses: Vec<Name>,
    pub unused: Vec<Group>,
    pub states: Vec<Group>,
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn bad(&self, what: &str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, format!("audio table: {} at 0x{:x}", what, self.p))
    }

    fn u32(&mut self) -> io::Result<u32> {
        let s = self.b.get(self.p..self.p + 4).ok_or_else(|| self.bad("short u32"))?;
        self.p += 4;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn name(&mut self) -> io::Result<Name> {
        let hash = self.u32()?;
        let s = self.b.get(self.p..self.p + 2).ok_or_else(|| self.bad("short length"))?;
        let len = u16::from_le_bytes([s[0], s[1]]) as usize;
        self.p += 2;
        let text = self.b.get(self.p..self.p + len).ok_or_else(|| self.bad("name runs past end"))?;
        if self.b.get(self.p + len) != Some(&0) {
            return Err(self.bad("missing NUL after name"));
        }
        self.p += len + 1;
        Ok(Name { hash, name: String::from_utf8_lossy(text).into_owned() })
    }

    fn names(&mut self) -> io::Result<Vec<Name>> {
        let n = self.u32()? as usize;
        (0..n).map(|_| self.name()).collect()
    }

    fn groups(&mut self) -> io::Result<Vec<Group>> {
        let n = self.u32()? as usize;
        (0..n)
            .map(|_| {
                let head = self.name()?;
                let members = self.names()?;
                Ok(Group { head, members })
            })
            .collect()
    }
}

pub fn parse(data: &[u8]) -> io::Result<AudioTable> {
    let mut c = Cur { b: data, p: 0 };
    let version = c.u32()?;
    let t = AudioTable {
        version,
        events: c.names()?,
        switches: c.groups()?,
        game_parameters: c.names()?,
        buses: c.names()?,
        unused: c.groups()?,
        states: c.groups()?,
    };
    if c.p != data.len() {
        eprintln!("Warning: audio table has {} trailing byte(s).", data.len() - c.p);
    }
    Ok(t)
}

/// Wwise short id: FNV-1 (32 bit) of the lower-cased name.
pub fn fnv1_lower(s: &str) -> u32 {
    s.bytes().fold(0x811C_9DC5u32, |h, c| h.wrapping_mul(0x0100_0193) ^ c.to_ascii_lowercase() as u32)
}

fn row(f: &mut impl Write, kind: &str, group: &str, n: &Name) -> io::Result<()> {
    writeln!(f, "{},{},{},0x{:08X},{}", kind, csv_field(group), n.hash, n.hash, csv_field(&n.name))
}

/// `kind,group,id,id_hex,name`. Plain tables have an empty `group`; a group's own row has an empty `group`
/// and kind `<section>_group`, followed by one row per member with kind `<section>` and `group` = its name.
pub fn write_csv(t: &AudioTable, out_path: &Path) -> io::Result<usize> {
    let mut f = io::BufWriter::new(std::fs::File::create(out_path)?);
    writeln!(f, "kind,group,id,id_hex,name")?;
    let mut rows = 0usize;

    let mut plain = |f: &mut io::BufWriter<_>, kind: &str, v: &[Name]| -> io::Result<()> {
        for n in v {
            row(f, kind, "", n)?;
            rows += 1;
        }
        Ok(())
    };
    plain(&mut f, SECTION_NAMES[0], &t.events)?;
    plain(&mut f, SECTION_NAMES[2], &t.game_parameters)?;
    plain(&mut f, SECTION_NAMES[3], &t.buses)?;

    for (kind, groups) in [(SECTION_NAMES[1], &t.switches), (SECTION_NAMES[4], &t.unused), (SECTION_NAMES[5], &t.states)] {
        for g in groups {
            row(&mut f, &format!("{}_group", kind), "", &g.head)?;
            rows += 1;
            for m in &g.members {
                row(&mut f, kind, &g.head.name, m)?;
                rows += 1;
            }
        }
    }
    f.flush()?;
    Ok(rows)
}

#[allow(dead_code)]
pub fn parse_and_write(data: &[u8], out_path: &Path) -> io::Result<usize> {
    export(data, out_path).map(|(n, _)| n)
}

/// Parse the name table, write `audio.csv` and return a hash -> name index for the Def tables.
pub fn export(data: &[u8], out_path: &Path) -> io::Result<(usize, NameIndex)> {
    let t = parse(data)?;
    let bad = t
        .events
        .iter()
        .chain(&t.game_parameters)
        .chain(&t.buses)
        .filter(|n| fnv1_lower(&n.name) != n.hash)
        .count();
    if bad > 0 {
        eprintln!("Note: {} name(s) do not hash to their stored id.", bad);
    }
    let rows = write_csv(&t, out_path)?;
    Ok((rows, NameIndex::new(&t)))
}

// ---------------------------------------------------------------------------------------------------------------------
// Name index
// ---------------------------------------------------------------------------------------------------------------------

/// hash -> name for every name in the audio table, plus which switch groups each switch value belongs to
/// (a value such as `_EFFECT_MUTE_` is a member of many groups).
pub struct NameIndex {
    names: HashMap<u32, String>,
    groups_of: HashMap<u32, Vec<u32>>,
    group_ids: std::collections::HashSet<u32>,
    event_ids: Vec<u32>,
}

impl NameIndex {
    pub fn new(t: &AudioTable) -> Self {
        let mut names: HashMap<u32, String> = HashMap::new();
        let mut groups_of: HashMap<u32, Vec<u32>> = HashMap::new();
        for n in t.events.iter().chain(&t.game_parameters).chain(&t.buses) {
            names.entry(n.hash).or_insert_with(|| n.name.clone());
        }
        for g in t.switches.iter().chain(&t.unused).chain(&t.states) {
            names.entry(g.head.hash).or_insert_with(|| g.head.name.clone());
            for m in &g.members {
                names.entry(m.hash).or_insert_with(|| m.name.clone());
            }
        }
        for g in &t.switches {
            for m in &g.members {
                groups_of.entry(m.hash).or_default().push(g.head.hash);
            }
        }
        let group_ids = t.switches.iter().chain(&t.unused).chain(&t.states).map(|g| g.head.hash).collect();
        let event_ids = t.events.iter().map(|n| n.hash).collect();
        NameIndex { names, groups_of, group_ids, event_ids }
    }

    /// True when `hash` is the head of a switch / state group.
    pub fn is_group(&self, hash: u32) -> bool {
        self.group_ids.contains(&hash)
    }

    /// Hashes of every event in the audio table.
    pub fn events(&self) -> &[u32] {
        &self.event_ids
    }

    /// Empty string when the hash is not in the audio table.
    pub fn name(&self, hash: u32) -> &str {
        self.names.get(&hash).map(String::as_str).unwrap_or("")
    }

    pub fn known(&self, hash: u32) -> bool {
        self.names.contains_key(&hash)
    }

    /// True when `value` is a member of switch group `group`.
    pub fn in_group(&self, value: u32, group: u32) -> bool {
        self.groups_of.get(&value).map_or(false, |g| g.contains(&group))
    }
}

fn hex(h: u32) -> String {
    format!("0x{:08X}", h)
}

fn u16_at(b: &[u8], o: usize) -> Option<u16> {
    b.get(o..o + 2).map(|s| u16::from_be_bytes([s[0], s[1]]))
}

fn note_resolution(label: &str, total: usize, group: usize, value: usize, consistent: usize) {
    eprintln!(
        "Note: {}: {} rows, switch group named in {}, switch value named in {}, value is a member of that group in {}.",
        label, total, group, value, consistent
    );
}

// ---------------------------------------------------------------------------------------------------------------------
// Def tables
// ---------------------------------------------------------------------------------------------------------------------

pub const FX_SOUND_DEF: u32 = 0x1E;
pub const PSB_TO_AUDIO_MAPPING_DEF: u32 = 0x55;
pub const GLOBAL_AUDIO_DEF: u32 = 0x86;

/// (file_index, label, csv file name)
pub const DEF_TABLES: [(u32, &str, &str); 3] = [
    (FX_SOUND_DEF, "FxSoundDef", "audio_fx_sound.csv"),
    (PSB_TO_AUDIO_MAPPING_DEF, "PSBToAudioMappingDef", "audio_psb_mapping.csv"),
    (GLOBAL_AUDIO_DEF, "GlobalAudioDef", "audio_global.csv"),
];

/// Entry header word holding the row id. Unique in both per-record tables (confirmed: 8,933 of 8,933 and 13,817 of 13,817).
const ROW_ID: usize = 20;

// FxSoundDef, 116-byte entries (confirmed on 8,933 records).
const FX_KEY: usize = 53;
const FX_FIELD_A: usize = 63;
const FX_FIELD_B: usize = 65;
const FX_VALUE: usize = 69;
const FX_GROUP: usize = 73;

// PSBToAudioMappingDef, 81-byte entries (a handful are 85 or 89 bytes; the fields below are in the same place).
const PSB_KEY: usize = 53;
const PSB_VALUE: usize = 57;
const PSB_GROUP: usize = 61;

/// One `FxSoundDef` record: the effect plays the Wwise switch `value` of switch group `group`.
///
/// Confirmed: group and value hash to names in `audio.csv` (8,839 / 8,813 of 8,933) and the value is a member of the
/// group in 8,807. Unknown: the meaning of `key` (a hash-like id that is NOT unique: 119 values occur twice or more, and
/// it is not shared with the `PSBToAudioMappingDef` keys) and of `field_a` / `field_b` (never both non-zero; they may be
/// one packed number).
#[derive(Debug, Clone)]
pub struct FxSoundRow {
    pub row: u32,
    pub key: u32,
    pub field_a: u16,
    pub field_b: u32,
    pub group: u32,
    pub value: u32,
}

pub fn parse_fx_sound(t: &Table) -> Vec<FxSoundRow> {
    let mut out = Vec::with_capacity(t.len());
    for i in 0..t.len() {
        let e = t.entry_at(i);
        let r = (|| -> Option<FxSoundRow> {
            Some(FxSoundRow {
                row: be32(e, ROW_ID)?,
                key: be32(e, FX_KEY)?,
                field_a: u16_at(e, FX_FIELD_A)?,
                field_b: be32(e, FX_FIELD_B)?,
                group: be32(e, FX_GROUP)?,
                value: be32(e, FX_VALUE)?,
            })
        })();
        match r {
            Some(r) => out.push(r),
            None => eprintln!("Warning: FxSoundDef entry {} is too short ({} bytes), skipped.", i, e.len()),
        }
    }
    out
}

pub fn write_fx_sound_csv(rows: &[FxSoundRow], idx: &NameIndex, path: &Path) -> io::Result<usize> {
    let mut f = io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "def_id,key_hash,field_a,field_b,group_hash,group,value_hash,value,value_in_group")?;
    let (mut g_ok, mut v_ok, mut both) = (0, 0, 0);
    for r in rows {
        let member = idx.in_group(r.value, r.group);
        g_ok += idx.known(r.group) as usize;
        v_ok += idx.known(r.value) as usize;
        both += member as usize;
        writeln!(
            f, "{},{},{},{},{},{},{},{},{}",
            r.row, hex(r.key), r.field_a, r.field_b,
            hex(r.group), csv_field(idx.name(r.group)), hex(r.value), csv_field(idx.name(r.value)), member as u8
        )?;
    }
    f.flush()?;
    note_resolution("FxSoundDef", rows.len(), g_ok, v_ok, both);
    Ok(rows.len())
}

/// One `PSBToAudioMappingDef` record. `key` is probably a hash of a `.psb` effect name or path (inferred from the table
/// name; not verified, and it is not in the audio table). Confirmed: the value / group hashes resolve (11,025 / 11,032 of
/// 13,817) and agree with each other in 11,022. 2,785 records have `group == 0`.
#[derive(Debug, Clone)]
pub struct PsbMappingRow {
    pub row: u32,
    pub key: u32,
    pub group: u32,
    pub value: u32,
}

pub fn parse_psb_mapping(t: &Table) -> Vec<PsbMappingRow> {
    let mut out = Vec::with_capacity(t.len());
    for i in 0..t.len() {
        let e = t.entry_at(i);
        let r = (|| -> Option<PsbMappingRow> {
            Some(PsbMappingRow { row: be32(e, ROW_ID)?, key: be32(e, PSB_KEY)?, group: be32(e, PSB_GROUP)?, value: be32(e, PSB_VALUE)? })
        })();
        match r {
            Some(r) => out.push(r),
            None => eprintln!("Warning: PSBToAudioMappingDef entry {} is too short ({} bytes), skipped.", i, e.len()),
        }
    }
    out
}

pub fn write_psb_mapping_csv(rows: &[PsbMappingRow], idx: &NameIndex, path: &Path) -> io::Result<usize> {
    let mut f = io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "def_id,psb_key_hash,group_hash,group,value_hash,value,value_in_group")?;
    let (mut g_ok, mut v_ok, mut both) = (0, 0, 0);
    for r in rows {
        let member = idx.in_group(r.value, r.group);
        g_ok += idx.known(r.group) as usize;
        v_ok += idx.known(r.value) as usize;
        both += member as usize;
        let flag = if r.group == 0 { String::new() } else { (member as u8).to_string() };
        writeln!(
            f, "{},{},{},{},{},{},{}",
            r.row, hex(r.key), hex(r.group), csv_field(idx.name(r.group)), hex(r.value), csv_field(idx.name(r.value)), flag
        )?;
    }
    f.flush()?;
    note_resolution("PSBToAudioMappingDef", rows.len(), g_ok, v_ok, both);
    Ok(rows.len())
}

// GlobalAudioDef: a single record. 41 rows of 16 bytes, `[u32 animtag][u32 creature][u32 min][u32 max]`, preceded by a
// u8 row count at entry offset 677 (confirmed on the one build seen; the row count and the offset are searched for when
// the fixed offset does not validate). `animtag` is an animation-tag value (ATTACK, IDLE1_LO, ROAR, ...), `creature` a
// model / creature name (BAT, TITAN, PLAYER_WEREWOLF, ...) or 0 for "any"; `min` / `max` are round multiples of 1000
// (0 to 65000), read as milliseconds between repeats of that sound (inferred, not verified).
const GA_COUNT_OFFSET: usize = 677;
const GA_ROW_LEN: usize = 16;
const GA_MAX_MS: u32 = 1_000_000;

#[derive(Debug, Clone)]
pub struct VoiceInterval {
    pub animtag: u32,
    pub creature: u32,
    pub min_ms: u32,
    pub max_ms: u32,
}

fn global_rows_at(e: &[u8], count_off: usize, idx: &NameIndex) -> Option<Vec<VoiceInterval>> {
    let n = *e.get(count_off)? as usize;
    if n == 0 || e.len() < count_off + 1 + n * GA_ROW_LEN {
        return None;
    }
    let mut rows = Vec::with_capacity(n);
    for k in 0..n {
        let o = count_off + 1 + k * GA_ROW_LEN;
        let r = VoiceInterval { animtag: be32(e, o)?, creature: be32(e, o + 4)?, min_ms: be32(e, o + 8)?, max_ms: be32(e, o + 12)? };
        if r.min_ms > r.max_ms || r.max_ms > GA_MAX_MS {
            return None;
        }
        rows.push(r);
    }
    // most animtag hashes must be known names, otherwise this is just bytes that happen to look like rows
    let named = rows.iter().filter(|r| idx.known(r.animtag)).count();
    (named * 2 >= n).then_some(rows)
}

pub fn parse_global_audio(t: &Table, idx: &NameIndex) -> Vec<VoiceInterval> {
    if t.len() == 0 {
        return Vec::new();
    }
    if t.len() > 1 {
        eprintln!("Warning: GlobalAudioDef has {} entries, only the first is read.", t.len());
    }
    let e = t.entry_at(0);
    if let Some(r) = global_rows_at(e, GA_COUNT_OFFSET, idx) {
        return r;
    }
    eprintln!("Note: GlobalAudioDef rows not at the expected offset 0x{:x}, searching.", GA_COUNT_OFFSET);
    for off in 32..e.len().saturating_sub(1 + GA_ROW_LEN) {
        if let Some(r) = global_rows_at(e, off, idx) {
            if r.len() >= 4 {
                eprintln!("Note: GlobalAudioDef: {} rows found at 0x{:x}.", r.len(), off);
                return r;
            }
        }
    }
    eprintln!("Warning: GlobalAudioDef: no voice interval rows found.");
    Vec::new()
}

pub fn write_global_audio_csv(rows: &[VoiceInterval], idx: &NameIndex, path: &Path) -> io::Result<usize> {
    let mut f = io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "animtag_hash,animtag,creature_hash,creature,min_ms,max_ms")?;
    for r in rows {
        writeln!(
            f, "{},{},{},{},{},{}",
            hex(r.animtag), csv_field(idx.name(r.animtag)), hex(r.creature), csv_field(idx.name(r.creature)), r.min_ms, r.max_ms
        )?;
    }
    f.flush()?;
    let named = rows.iter().filter(|r| idx.known(r.animtag)).count();
    eprintln!("Note: GlobalAudioDef: {} rows, animtag named in {}.", rows.len(), named);
    Ok(rows.len())
}

/// Decode one Def table (by its file_index) and write its CSV into `out_dir`. Returns the path and the row count.
pub fn export_def(file_index: u32, table: &Table, idx: &NameIndex, out_dir: &Path) -> io::Result<(PathBuf, usize)> {
    let name = DEF_TABLES
        .iter()
        .find(|d| d.0 == file_index)
        .map(|d| d.2)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("0x{:x} is not an audio Def table", file_index)))?;
    let path = out_dir.join(name);
    let n = match file_index {
        FX_SOUND_DEF => write_fx_sound_csv(&parse_fx_sound(table), idx, &path)?,
        PSB_TO_AUDIO_MAPPING_DEF => write_psb_mapping_csv(&parse_psb_mapping(table), idx, &path)?,
        _ => write_global_audio_csv(&parse_global_audio(table, idx), idx, &path)?,
    };
    Ok((path, n))
}