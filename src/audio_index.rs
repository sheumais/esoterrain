//! Audio name -> file index (`--audio-index`).
//!
//! `audio.rs` decodes the NAME side (events, switch groups / values, ...). This module decodes the FILE side and joins them:
//!
//! ```text
//! event -> action(Play) -> [switch container -> ]* [random/seq container | actor-mixer ]* -> sound -> media id
//! media id == manifest FileIndex of the .wem entry (Unk1 0x20000010)      ("streamed", stream_type 2)
//!           | an entry of the owning bank's DIDX/DATA                      ("in bank",  stream_type 0)
//! ```
//!
//! The 800 banks in archive 238 hold no events, only switch containers, so the primary result is
//! (switch group, switch value) -> media id -> manifest entry. Events are resolved wherever a bank has them.
//! Everything here is plain `&[u8]` code (no `eso_common`) so it can be unit-tested on its own.
//!
//! Bank / HIRC layout is Wwise 2019.2 (bank version 140), see `eso_audio_findings.md`. The shared node-parameter block is NOT
//! decoded; containers are parsed from their fixed-shape tails and every guess is validated against the set of ids that
//! really exist (object ids, names in the audio table), which is what keeps the heuristics honest.

use std::collections::{HashMap, HashSet};
use std::io::{self, Write};
use std::path::Path;

pub const UNK1_BANK: u32 = 0x2000_0002;
pub const UNK1_MEDIA_BANK: u32 = 0x2000_0028; // entries 2 and 3 are media banks (DIDX + DATA); 0 and 1 are voice tables
pub const UNK1_SPECIAL: u32 = 0x2000_0008; // name table, init bank and the big 140 MB bank live here
pub const UNK1_WEM: u32 = 0x2000_0010;
pub const UNAVAILABLE_ARCHIVE: u32 = 242; // same cut-off as manifest::UNAVAILABLE_ARCHIVE_THRESHOLD

const ACTION_PLAY: u16 = 0x0403;
const MAX_DEPTH: usize = 24;

// ---------------------------------------------------------------------------------------------------------------------
// Bank
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RawObj {
    pub ty: u8,
    pub id: u32,
    pub body: Vec<u8>, // starts with the id
}

#[derive(Debug, Default)]
pub struct Bank {
    pub version: u32,
    pub id: u32,
    /// (media id, offset in the DATA payload, size)
    pub media: Vec<(u32, u32, u32)>,
    /// Offset of the DATA payload from the start of the bank entry.
    pub data_start: Option<u64>,
    pub objs: Vec<RawObj>,
}

fn le32(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..o + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn le16(b: &[u8], o: usize) -> Option<u16> {
    b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]]))
}

/// Chunk walk: 4-byte tag, u32 size, payload. Unknown chunks are skipped. A bank without HIRC just has no objects.
pub fn parse_bank(b: &[u8]) -> Result<Bank, String> {
    let mut bank = Bank::default();
    let mut p = 0usize;
    let mut saw = false;
    while p + 8 <= b.len() {
        let tag = &b[p..p + 4];
        let size = le32(b, p + 4).unwrap() as usize;
        let start = p + 8;
        if !tag.iter().all(|c| c.is_ascii_uppercase()) {
            return if saw { Ok(bank) } else { Err(format!("not a bank (chunk tag {:02x?} at 0x{:x})", tag, p)) };
        }
        saw = true;
        // DATA may be cut short in a truncated upload; clamp every chunk to the buffer.
        let end = start.saturating_add(size).min(b.len());
        let pay = &b[start..end];
        match tag {
            b"BKHD" => {
                bank.version = le32(pay, 0).unwrap_or(0);
                bank.id = le32(pay, 4).unwrap_or(0);
            }
            b"DIDX" => {
                for c in pay.chunks_exact(12) {
                    bank.media.push((le32(c, 0).unwrap(), le32(c, 4).unwrap(), le32(c, 8).unwrap()));
                }
            }
            b"DATA" => bank.data_start = Some(start as u64),
            b"HIRC" => bank.objs = parse_hirc(pay)?,
            _ => {}
        }
        p = start.saturating_add(size);
    }
    Ok(bank)
}

fn parse_hirc(pay: &[u8]) -> Result<Vec<RawObj>, String> {
    let n = le32(pay, 0).ok_or("short HIRC")? as usize;
    let mut out = Vec::with_capacity(n.min(1 << 20));
    let mut p = 4usize;
    for _ in 0..n {
        let (Some(&ty), Some(size)) = (pay.get(p), le32(pay, p + 1)) else { return Err(format!("HIRC object runs past end at 0x{:x}", p)) };
        let size = size as usize;
        let body = pay.get(p + 5..p + 5 + size).ok_or_else(|| format!("HIRC object body runs past end at 0x{:x}", p))?;
        let id = le32(body, 0).unwrap_or(0);
        out.push(RawObj { ty, id, body: body.to_vec() });
        p += 5 + size;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------------------
// Nodes
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    Sound { media: u32, stream: u8, bank: u32 },
    Action { kind: u16, target: u32 },
    Event { actions: Vec<u32> },
    /// Random / sequence container.
    Rand { children: Vec<u32> },
    /// `group` is the switch group id (0 when the layout did not validate); `maps` is (switch value id, node ids).
    Switch { group: u32, children: Vec<u32>, maps: Vec<(u32, Vec<u32>)> },
    Mixer { children: Vec<u32> },
    Other,
}

/// Validation hooks, so the parser never accepts an offset that does not point at real data.
pub struct Known<'a> {
    pub object: &'a dyn Fn(u32) -> bool,
    pub switch_value: &'a dyn Fn(u32) -> bool,
    pub switch_group: &'a dyn Fn(u32) -> bool,
}

/// `u32 count, count x u32` ending at `end` (exclusive). Returns (start, ids). Smallest valid count wins; ids must all exist.
fn list_ending_at(b: &[u8], end: usize, known: &dyn Fn(u32) -> bool) -> Option<(usize, Vec<u32>)> {
    for c in 1..=4096usize {
        let Some(start) = end.checked_sub(4 + 4 * c) else { break };
        if le32(b, start) != Some(c as u32) {
            continue;
        }
        let ids: Vec<u32> = (0..c).map(|i| le32(b, start + 4 + 4 * i).unwrap()).collect();
        if ids.iter().all(|&i| known(i)) {
            return Some((start, ids));
        }
    }
    // an empty list is just `u32 0`; only tried last so that it cannot hide a real list
    if end >= 4 && le32(b, end - 4) == Some(0) {
        return Some((end - 4, Vec::new()));
    }
    None
}

/// Playlist at the end (`u16 n, n x (u32 id, s32 weight)`), children list just before it; playlist ids must be children.
fn parse_rand(b: &[u8], k: &Known) -> Option<Vec<u32>> {
    let max_p = b.len().saturating_sub(2) / 8;
    for p in 0..=max_p {
        let pos = b.len().checked_sub(2 + 8 * p)?;
        if le16(b, pos)? as usize != p {
            continue;
        }
        let Some((_, kids)) = list_ending_at(b, pos, k.object) else { continue };
        let ok = (0..p).all(|i| le32(b, pos + 2 + 8 * i).map_or(false, |id| kids.contains(&id)));
        if ok {
            return Some(kids);
        }
    }
    // lenient: some containers list playlist entries that are missing from (or absent in) the children list. The playlist
    // itself is the truth then; accept it when every weight is plausible. Smallest count first, which is the real one:
    // a shorter tail would put the count inside the previous item's weight, whose high half is 0.
    for p in 1..=max_p {
        let pos = b.len() - (2 + 8 * p);
        if le16(b, pos) != Some(p as u16) {
            continue;
        }
        let items: Vec<(u32, u32)> = (0..p).filter_map(|i| Some((le32(b, pos + 2 + 8 * i)?, le32(b, pos + 6 + 8 * i)?))).collect();
        if items.len() == p && items.iter().all(|&(_, w)| w <= 1_000_000) {
            return Some(items.into_iter().map(|(id, _)| id).collect());
        }
    }
    None
}

/// Actor-mixer: the object ends with its children list.
fn parse_mixer(b: &[u8], k: &Known) -> Option<Vec<u32>> {
    list_ending_at(b, b.len(), k.object).map(|(_, v)| v)
}

/// Tail is `u32 K, K x 14 bytes`; before it `u32 groups, groups x (u32 switch id, u32 n, n x node id)`, before that the
/// children list, `u32 default switch`, `u32 group id` and two flag bytes. The group-table start is searched for: the one
/// offset where the table ends exactly at the tail and every switch value / node id exists.
fn parse_switch(b: &[u8], k: &Known) -> Option<(u32, Vec<u32>, Vec<(u32, Vec<u32>)>)> {
    // strict: every node id must exist in a loaded bank. lenient: ids may point into banks we do not have (other archives),
    // the exact fit of the table against the tail and the known switch values / group id still have to validate.
    parse_switch_with(b, k, true).or_else(|| parse_switch_with(b, k, false)).or_else(|| empty_switch(b))
}

/// No groups, no params: the body ends in two zero words. Last resort: a real container also ends in zeros, so this must
/// never run before the real parses.
fn empty_switch(b: &[u8]) -> Option<(u32, Vec<u32>, Vec<(u32, Vec<u32>)>)> {
    let n = b.len();
    (n >= 8 && le32(b, n - 4) == Some(0) && le32(b, n - 8) == Some(0)).then(|| (0, Vec::new(), Vec::new()))
}

fn parse_switch_with(b: &[u8], k: &Known, strict: bool) -> Option<(u32, Vec<u32>, Vec<(u32, Vec<u32>)>)> {
    let max_k = b.len() / 14;
    for kk in 0..=max_k {
        let Some(tail) = b.len().checked_sub(4 + 14 * kk) else { break };
        if le32(b, tail) != Some(kk as u32) {
            continue;
        }
        for s in 4..tail {
            let Some(maps) = switch_table(b, s, tail, k, strict) else { continue };
            let gid_at = |start: usize| start.checked_sub(9).and_then(|o| le32(b, o)).filter(|&g| (k.switch_group)(g));
            // group id: u8 type, u32 group, u32 default, u8 flag precede the children list
            if strict {
                if let Some((st, ids)) = list_ending_at(b, s, k.object) {
                    return Some((gid_at(st).unwrap_or(0), ids, maps));
                }
            } else {
                for c in 0..=4096usize {
                    let Some(st) = s.checked_sub(4 + 4 * c) else { break };
                    if le32(b, st) == Some(c as u32) {
                        if let Some(g) = gid_at(st) {
                            return Some((g, (0..c).filter_map(|i| le32(b, st + 4 + 4 * i)).collect(), maps));
                        }
                    }
                }
            }
            return Some((0, Vec::new(), maps));
        }
    }
    None
}

fn switch_table(b: &[u8], s: usize, end: usize, k: &Known, strict: bool) -> Option<Vec<(u32, Vec<u32>)>> {
    let n = le32(b, s)? as usize;
    if n > 4096 {
        return None;
    }
    if n == 0 {
        return None; // empty containers are handled by `empty_switch`, only after every real parse has failed
    }
    let mut p = s + 4;
    let mut maps = Vec::with_capacity(n);
    for _ in 0..n {
        let sw = le32(b, p)?;
        let cnt = le32(b, p + 4)? as usize;
        if !(k.switch_value)(sw) || cnt > 4096 {
            return None;
        }
        p += 8;
        let mut ids = Vec::with_capacity(cnt);
        for _ in 0..cnt {
            let id = le32(b, p)?;
            if strict && !(k.object)(id) {
                return None;
            }
            ids.push(id);
            p += 4;
        }
        maps.push((sw, ids));
    }
    (p == end).then_some(maps)
}

pub fn parse_node(o: &RawObj, bank: u32, k: &Known) -> Node {
    let b = &o.body[..];
    match o.ty {
        2 => match (b.get(8), le32(b, 9)) {
            (Some(&stream), Some(media)) => Node::Sound { media, stream, bank },
            _ => Node::Other,
        },
        3 => match (le16(b, 4), le32(b, 6)) {
            (Some(kind), Some(target)) => Node::Action { kind, target },
            _ => Node::Other,
        },
        4 => {
            // action count is a Wwise varint (1 byte below 128)
            let (n, off) = match b.get(4) {
                Some(&c) if c & 0x80 == 0 => (c as usize, 5),
                Some(&c) => (((c as usize & 0x7F) << 8) | b.get(5).copied().unwrap_or(0) as usize, 6),
                None => return Node::Other,
            };
            let actions: Vec<u32> = (0..n).filter_map(|i| le32(b, off + 4 * i)).collect();
            Node::Event { actions }
        }
        5 => parse_rand(b, k).map_or(Node::Other, |children| Node::Rand { children }),
        6 => parse_switch(b, k).map_or(Node::Other, |(group, children, maps)| Node::Switch { group, children, maps }),
        7 => parse_mixer(b, k).map_or(Node::Other, |children| Node::Mixer { children }),
        _ => Node::Other,
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Graph walk
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Leaf {
    pub media: u32,
    pub stream: u8,
    pub bank: u32,
    /// (switch group id, switch value id) choices taken on the way down; value 0 = child not bound to any value.
    pub path: Vec<(u32, u32)>,
}

pub struct Graph {
    pub nodes: HashMap<u32, Node>,
}

impl Graph {
    pub fn leaves(&self, start: u32) -> Vec<Leaf> {
        let mut out = Vec::new();
        self.walk(start, &mut Vec::new(), &mut Vec::new(), &mut out);
        out
    }

    fn walk(&self, id: u32, path: &mut Vec<(u32, u32)>, stack: &mut Vec<u32>, out: &mut Vec<Leaf>) {
        if stack.len() > MAX_DEPTH || stack.contains(&id) {
            return;
        }
        let Some(n) = self.nodes.get(&id) else { return };
        stack.push(id);
        match n {
            Node::Sound { media, stream, bank } => out.push(Leaf { media: *media, stream: *stream, bank: *bank, path: path.clone() }),
            Node::Action { kind, target } if *kind == ACTION_PLAY => self.walk(*target, path, stack, out),
            Node::Event { actions } => actions.iter().for_each(|a| self.walk(*a, path, stack, out)),
            Node::Rand { children } | Node::Mixer { children } => children.iter().for_each(|c| self.walk(*c, path, stack, out)),
            Node::Switch { group, children, maps } => {
                let mut bound: HashSet<u32> = HashSet::new();
                for (sw, ids) in maps {
                    for c in ids {
                        bound.insert(*c);
                        path.push((*group, *sw));
                        self.walk(*c, path, stack, out);
                        path.pop();
                    }
                }
                for c in children.iter().filter(|c| !bound.contains(c)) {
                    path.push((*group, 0));
                    self.walk(*c, path, stack, out);
                    path.pop();
                }
            }
            _ => {}
        }
        stack.pop();
    }

    /// Switch containers that no other container lists as a child: the entry points of a bank without events.
    pub fn root_switches(&self) -> Vec<u32> {
        let mut referenced: HashSet<u32> = HashSet::new();
        for n in self.nodes.values() {
            match n {
                Node::Rand { children } | Node::Mixer { children } => referenced.extend(children),
                Node::Switch { children, maps, .. } => {
                    referenced.extend(children);
                    maps.iter().for_each(|(_, v)| referenced.extend(v));
                }
                _ => {}
            }
        }
        let mut v: Vec<u32> = self.nodes.iter().filter(|(id, n)| matches!(n, Node::Switch { .. }) && !referenced.contains(id)).map(|(id, _)| *id).collect();
        v.sort_unstable();
        v
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Whole archive
// ---------------------------------------------------------------------------------------------------------------------

/// The columns of a manifest entry the join needs (kept free of `eso_common` types).
#[derive(Debug, Clone, Copy)]
pub struct MnfRow {
    pub index: u32,
    pub file_index: u32,
    pub unk1: u32,
    pub size: u32,
    pub offset: u64,
    pub arch: u32,
}

/// One parsed bank plus where it lives.
pub struct LoadedBank {
    pub entry: MnfRow,
    pub bank: Bank,
}

pub struct Names<'a> {
    /// hash -> name ("" when unknown)
    pub name: &'a dyn Fn(u32) -> String,
    pub known: &'a dyn Fn(u32) -> bool,
    /// event ids of the audio table
    pub events: &'a [u32],
    /// switch group ids / switch value ids of the audio table
    pub is_group: &'a dyn Fn(u32) -> bool,
}

pub struct Report {
    pub rows: usize,
    pub compact_rows: usize,
    pub compact_names: usize,
    /// for media not found as a .wem / in a loaded bank: (manifest Unk1, how many of those ids exist as that entry's FileIndex)
    pub missing_elsewhere: Vec<(u32, usize)>,
    pub events_found: usize,
    pub banks_with_hirc: usize,
    pub unparsed_containers: usize,
    /// (HIRC type, count) of containers that did not validate
    pub unparsed_by_type: Vec<(u8, usize)>,
    /// distinct media ids, by sound stream_type, that are in neither the manifest nor a loaded bank's DIDX
    pub missing_by_stream: Vec<(u8, usize)>,
    pub missing_media: usize,
    pub inaccessible_media: usize,
    pub total_media: usize,
}

/// Build the graph from every loaded bank, then write into `out_dir`:
/// * `audio_name_to_media.csv`   one row per (outermost switch group=value, media id): the compact name -> file index
/// * `audio_name_to_file.csv`    the same with every full switch path (nested switches multiply out, so it is large)
/// * `audio_event_to_file.csv`   events, wherever a bank has them
/// * `audio_index_unparsed.csv`  raw bytes of containers whose layout did not validate (for fixing the parser)
pub fn build(banks: &[LoadedBank], wems: &[MnfRow], names: &Names, out_dir: &Path) -> io::Result<Report> {
    let all_ids: HashSet<u32> = banks.iter().flat_map(|b| b.bank.objs.iter().map(|o| o.id)).collect();
    let obj = |i: u32| all_ids.contains(&i);
    let known = Known { object: &obj, switch_value: names.known, switch_group: names.is_group };
    std::fs::create_dir_all(out_dir)?;

    let mut graph = Graph { nodes: HashMap::new() };
    let mut unparsed_by_type: HashMap<u8, usize> = HashMap::new();
    let mut diag = io::BufWriter::new(std::fs::File::create(out_dir.join("audio_index_unparsed.csv"))?);
    writeln!(diag, "hirc_type,object_id,bank_id,body_len,head_hex_first_160,tail_hex_last_96")?;
    const DIAG_PER_TYPE: usize = 60;
    for lb in banks {
        for o in &lb.bank.objs {
            if graph.nodes.contains_key(&o.id) {
                continue; // shared objects are repeated in many banks
            }
            let n = parse_node(o, lb.bank.id, &known);
            if n == Node::Other && matches!(o.ty, 5 | 6 | 7) {
                let c = unparsed_by_type.entry(o.ty).or_default();
                *c += 1;
                if *c <= DIAG_PER_TYPE {
                    let b = &o.body;
                    let hex = |s: &[u8]| s.iter().map(|x| format!("{:02x}", x)).collect::<String>();
                    writeln!(diag, "{},0x{:08X},0x{:08X},{},{},{}", o.ty, o.id, lb.bank.id, b.len(), hex(&b[..b.len().min(160)]), hex(&b[b.len().saturating_sub(96)..]))?;
                }
            }
            graph.nodes.insert(o.id, n);
        }
    }
    diag.flush()?;

    let wem_by_media: HashMap<u32, MnfRow> = wems.iter().filter(|w| w.unk1 == UNK1_WEM).map(|w| (w.file_index, *w)).collect();
    // media id -> (bank entry, offset of the media from the start of the bank entry, size)
    let mut in_bank: HashMap<u32, (MnfRow, u64, u32)> = HashMap::new();
    for lb in banks {
        if let Some(ds) = lb.bank.data_start {
            for &(id, off, size) in &lb.bank.media {
                in_bank.entry(id).or_insert((lb.entry, ds + off as u64, size));
            }
        }
    }

    let mut rep = Report {
        rows: 0, compact_rows: 0, compact_names: 0, missing_elsewhere: Vec::new(), events_found: 0, banks_with_hirc: banks.iter().filter(|b| !b.bank.objs.is_empty()).count(),
        unparsed_containers: unparsed_by_type.values().sum(), unparsed_by_type: Vec::new(), missing_by_stream: Vec::new(),
        missing_media: 0, inaccessible_media: 0, total_media: 0,
    };
    let mut ubt: Vec<(u8, usize)> = unparsed_by_type.into_iter().collect();
    ubt.sort_unstable();
    rep.unparsed_by_type = ubt;

    let mut used: HashMap<u32, (u8, u32, String)> = HashMap::new(); // media id -> (stream type, bank id, example path), for the distinct counts below
    let header = "media_id,storage,mnf_index,archive,offset,size,accessible,bank_entry,bank_id,wem_name";
    let loc = |l: &Leaf| -> String {
        let (storage, idx, arch, off, size, bank_entry) = if let Some(w) = wem_by_media.get(&l.media) {
            ("streamed", w.index.to_string(), w.arch, w.offset, w.size, String::new())
        } else if let Some((be, off, size)) = in_bank.get(&l.media) {
            ("in_bank", be.index.to_string(), be.arch, *off, *size, be.index.to_string())
        } else {
            ("not_found", String::new(), 0, 0, 0, String::new())
        };
        let ok = storage != "not_found" && arch < UNAVAILABLE_ARCHIVE;
        let (idx, arch_s) = if storage == "not_found" { (String::new(), String::new()) } else { (idx, arch.to_string()) };
        format!("{},{},{},{},{},{},{},{},0x{:08X},{}.wem", l.media, storage, idx, arch_s, off, size, ok as u8, bank_entry, l.bank, l.media)
    };
    let path_str = |path: &[(u32, u32)]| -> String {
        path.iter()
            .map(|(g, v)| format!("{}={}", (names.name)(*g), if *v == 0 { "*".to_string() } else { (names.name)(*v) }))
            .collect::<Vec<_>>()
            .join(";")
    };

    // 1. switch containers without a parent
    let mut full = io::BufWriter::new(std::fs::File::create(out_dir.join("audio_name_to_file.csv"))?);
    writeln!(full, "switch_path,switch_group,switch_value,container_id,{}", header)?;
    let mut seen: HashSet<(u32, Vec<(u32, u32)>, u32)> = HashSet::new();
    // outermost (group, value) -> media id -> (leaf, number of paths)
    let mut compact: std::collections::BTreeMap<(String, String), std::collections::BTreeMap<u32, (Leaf, usize)>> = Default::default();
    for root in graph.root_switches() {
        for l in graph.leaves(root) {
            used.entry(l.media).or_insert_with(|| (l.stream, l.bank, path_str(&l.path)));
            if !seen.insert((root, l.path.clone(), l.media)) {
                continue;
            }
            let first = l.path.first().copied().unwrap_or((0, 0));
            let (g, v) = ((names.name)(first.0), if first.1 == 0 { "*".to_string() } else { (names.name)(first.1) });
            writeln!(full, "{},{},{},0x{:08X},{}", csv(&path_str(&l.path)), csv(&g), csv(&v), root, loc(&l))?;
            rep.rows += 1;
            compact.entry((g, v)).or_default().entry(l.media).or_insert_with(|| (l.clone(), 0)).1 += 1;
        }
    }
    full.flush()?;

    let mut cf = io::BufWriter::new(std::fs::File::create(out_dir.join("audio_name_to_media.csv"))?);
    writeln!(cf, "switch_group,switch_value,n_paths,{}", header)?;
    for ((g, v), medias) in &compact {
        for (leaf, n) in medias.values() {
            writeln!(cf, "{},{},{},{}", csv(g), csv(v), n, loc(leaf))?;
            rep.compact_rows += 1;
        }
    }
    cf.flush()?;
    rep.compact_names = compact.len();

    // 2. events (wherever a bank has them)
    let mut f = io::BufWriter::new(std::fs::File::create(out_dir.join("audio_event_to_file.csv"))?);
    writeln!(f, "event,event_hash,switch_path,{}", header)?;
    for &ev in names.events {
        if matches!(graph.nodes.get(&ev), Some(Node::Event { .. })) {
            rep.events_found += 1;
            for l in graph.leaves(ev) {
                used.entry(l.media).or_insert_with(|| (l.stream, l.bank, format!("{}:{}", (names.name)(ev), path_str(&l.path))));
                writeln!(f, "{},0x{:08X},{},{}", csv(&(names.name)(ev)), ev, csv(&path_str(&l.path)), loc(&l))?;
            }
        }
    }
    f.flush()?;

    // distinct media ids (not rows)
    rep.total_media = used.len();
    let mut by_stream: HashMap<u8, usize> = HashMap::new();
    let mut missing: Vec<(u32, u8, u32, String)> = Vec::new();
    for (&m, (st, bank, path)) in &used {
        if let Some(w) = wem_by_media.get(&m) {
            if w.arch >= UNAVAILABLE_ARCHIVE { rep.inaccessible_media += 1; }
        } else if let Some((be, _, _)) = in_bank.get(&m) {
            if be.arch >= UNAVAILABLE_ARCHIVE { rep.inaccessible_media += 1; }
        } else {
            rep.missing_media += 1;
            *by_stream.entry(*st).or_default() += 1;
            missing.push((m, *st, *bank, path.clone()));
        }
    }
    let mut mbs: Vec<(u8, usize)> = by_stream.into_iter().collect();
    mbs.sort_unstable();
    rep.missing_by_stream = mbs;

    // Are the missing ids the FileIndex of some OTHER kind of manifest entry? (diagnostic only; nothing is joined on this)
    missing.sort_by_key(|m| m.0);
    let miss_set: HashSet<u32> = missing.iter().map(|m| m.0).collect();
    let mut elsewhere: HashMap<u32, Vec<u32>> = HashMap::new();
    for w in wems {
        if miss_set.contains(&w.file_index) {
            let v = elsewhere.entry(w.file_index).or_default();
            if !v.contains(&w.unk1) { v.push(w.unk1); }
        }
    }
    let mut hist: HashMap<u32, usize> = HashMap::new();
    elsewhere.values().flatten().for_each(|u| *hist.entry(*u).or_default() += 1);
    let mut h: Vec<(u32, usize)> = hist.into_iter().collect();
    h.sort_by_key(|x| std::cmp::Reverse(x.1));
    rep.missing_elsewhere = h;
    let mut mf = io::BufWriter::new(std::fs::File::create(out_dir.join("audio_index_missing_media.csv"))?);
    writeln!(mf, "media_id,stream_type,sound_bank_id,example_path,manifest_unk1_with_same_file_index")?;
    for (m, st, bank, path) in &missing {
        let u = elsewhere.get(m).map(|v| v.iter().map(|x| format!("0x{:08X}", x)).collect::<Vec<_>>().join(";")).unwrap_or_default();
        writeln!(mf, "{},{},0x{:08X},{},{}", m, st, bank, csv(path), u)?;
    }
    mf.flush()?;
    Ok(rep)
}

fn csv(s: &str) -> String {
    if s.contains([',', '"', '\n']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.to_string() }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tests (synthetic banks in the layout described in eso_audio_findings.md)
// ---------------------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn u(v: u32) -> Vec<u8> { v.to_le_bytes().to_vec() }
    fn obj(ty: u8, body: Vec<u8>) -> Vec<u8> { let mut o = vec![ty]; o.extend(u(body.len() as u32)); o.extend(body); o }
    fn cat(parts: &[Vec<u8>]) -> Vec<u8> { parts.concat() }
    fn chunk(tag: &[u8; 4], p: Vec<u8>) -> Vec<u8> { cat(&[tag.to_vec(), u(p.len() as u32), p]) }

    const SND_A: u32 = 0x1001; const SND_B: u32 = 0x1002; const RAND: u32 = 0x2001; const SWC: u32 = 0x3001;
    const ACT: u32 = 0x4001; const EVT: u32 = 0x5001; const MIX: u32 = 0x6001;
    const GRP: u32 = 0xAAAA_0001; const SW1: u32 = 0xBBBB_0001; const SW2: u32 = 0xBBBB_0002;

    fn sound(id: u32, media: u32, stream: u8) -> Vec<u8> {
        obj(2, cat(&[u(id), u(0x00040001), vec![stream], u(media), u(0), vec![0, 0, 0, 0, 0]]))
    }
    fn make_bank() -> Vec<u8> {
        let rand = obj(5, cat(&[u(RAND), vec![9, 9, 9, 9, 9, 9], u(2), u(SND_A), u(SND_B), 2u16.to_le_bytes().to_vec(), u(SND_A), u(50), u(SND_B), u(50)]));
        let mix = obj(7, cat(&[u(MIX), vec![1, 2, 3], u(1), u(RAND)]));
        // switch: junk, type, group, default, flag, children, groups table, K=1 params
        let swc = obj(6, cat(&[
            u(SWC), vec![7, 7, 7, 7, 7],
            vec![0], u(GRP), u(SW1), vec![0],
            u(2), u(MIX), u(SND_A),
            u(2), u(SW1), u(1), u(MIX), u(SW2), u(1), u(SND_A),
            u(1), vec![0u8; 14],
        ]));
        let act = obj(3, cat(&[u(ACT), 0x0403u16.to_le_bytes().to_vec(), u(SWC), vec![0; 6]]));
        let evt = obj(4, cat(&[u(EVT), vec![1], u(ACT)]));
        let objs = [sound(SND_A, 111, 2), sound(SND_B, 222, 0), rand, mix, swc, act, evt];
        let hirc = cat(&[u(objs.len() as u32), objs.concat()]);
        let didx = cat(&[u(222), u(0), u(4)]);
        cat(&[chunk(b"BKHD", cat(&[u(140), u(77)])), chunk(b"DIDX", didx), chunk(b"DATA", vec![1, 2, 3, 4]), chunk(b"HIRC", hirc)])
    }

    #[test]
    fn walks_event_through_switch_to_media() {
        let bytes = make_bank();
        let bank = parse_bank(&bytes).unwrap();
        assert_eq!((bank.version, bank.id, bank.media.len()), (140, 77, 1));
        let ids: HashSet<u32> = bank.objs.iter().map(|o| o.id).collect();
        let (o, sv, sg) = (|i: u32| ids.contains(&i), |i: u32| i == SW1 || i == SW2, |i: u32| i == GRP);
        let k = Known { object: &o, switch_value: &sv, switch_group: &sg };
        let mut g = Graph { nodes: HashMap::new() };
        for ob in &bank.objs { g.nodes.insert(ob.id, parse_node(ob, bank.id, &k)); }
        assert_eq!(g.nodes[&RAND], Node::Rand { children: vec![SND_A, SND_B] });
        assert_eq!(g.nodes[&MIX], Node::Mixer { children: vec![RAND] });
        match &g.nodes[&SWC] {
            Node::Switch { group, maps, .. } => { assert_eq!(*group, GRP); assert_eq!(maps.len(), 2); }
            n => panic!("switch container not parsed: {:?}", n),
        }
        assert_eq!(g.root_switches(), vec![SWC]);
        let mut l = g.leaves(EVT);
        l.sort_by_key(|x| (x.media, x.path.clone()));
        let got: Vec<(u32, u8, u32)> = l.iter().map(|x| (x.media, x.stream, x.path[0].1)).collect();
        assert_eq!(got, vec![(111, 2, SW1), (111, 2, SW2), (222, 0, SW1)]);
    }

    #[test]
    fn empty_mixer_and_end_to_end_build() {
        let k = Known { object: &|_| false, switch_value: &|_| false, switch_group: &|_| false };
        let empty = RawObj { ty: 7, id: 9, body: cat(&[u(9), vec![1, 2, 3], u(0)]) };
        assert_eq!(parse_node(&empty, 0, &k), Node::Mixer { children: vec![] });

        let bank = parse_bank(&make_bank()).unwrap();
        let media_bank = LoadedBank { entry: MnfRow { index: 5, file_index: 77, unk1: UNK1_BANK, size: 100, offset: 1000, arch: 238 }, bank };
        let wems = [MnfRow { index: 9, file_index: 111, unk1: UNK1_WEM, size: 50, offset: 4096, arch: 12 }];
        let nm = |h: u32| format!("N{:X}", h);
        let t = |_: u32| true;
        let names = Names { name: &nm, known: &t, events: &[EVT], is_group: &t };
        let dir = std::env::temp_dir().join("audio_index_test");
        let rep = build(&[media_bank], &wems, &names, &dir).unwrap();
        assert_eq!((rep.events_found, rep.compact_rows, rep.total_media, rep.missing_media), (1, 3, 2, 0));
        let c = std::fs::read_to_string(dir.join("audio_name_to_media.csv")).unwrap();
        assert!(c.contains("N1,streamed,9,12,4096,50,1") || c.contains(",111,streamed,9,12,4096,50,1,"), "{}", c);
        assert!(c.contains(",222,in_bank,5,238,"), "{}", c); // DATA payload starts after BKHD/DIDX chunks
    }

    #[test]
    fn switch_with_children_in_banks_we_do_not_have() {
        let ids: HashSet<u32> = [SND_A, SND_B].into_iter().collect();
        let (o, sv, sg) = (|i: u32| ids.contains(&i), |i: u32| i == SW1 || i == SW2, |i: u32| i == GRP);
        let k = Known { object: &o, switch_value: &sv, switch_group: &sg };
        let body = cat(&[u(0x3002), vec![7; 9], vec![0], u(GRP), u(SW1), vec![0], u(2), u(0x7777), u(SND_A),
                         u(2), u(SW1), u(2), u(0x7777), u(0x7778), u(SW2), u(1), u(SND_B), u(2), vec![0u8; 28]]);
        match parse_node(&RawObj { ty: 6, id: 0x3002, body }, 1, &k) {
            Node::Switch { group, maps, children } => {
                assert_eq!(group, GRP);
                assert_eq!(children, vec![0x7777, SND_A]);
                assert_eq!(maps, vec![(SW1, vec![0x7777, 0x7778]), (SW2, vec![SND_B])]);
            }
            n => panic!("{:?}", n),
        }
    }

    #[test]
    fn real_bodies_from_the_game_that_failed_before() {
        let hex = |h: &str| -> Vec<u8> { (0..h.len()).step_by(2).map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap()).collect() };
        let none = Known { object: &|_| false, switch_value: &|_| false, switch_group: &|_| false };
        // random container whose playlist names an id that is not in its children list
        let rand = hex("f50ba2240000000000000000006bbfde3302050007080e46000040c1000084420000e0c10000c841e846af2b0100000040c000000000030a0200000000000100000100000000000100000000000000c842000000000000000001000501011a01000000a2bcf2080200a2bcf20850c30000d847110d50c30000");
        assert_eq!(parse_node(&RawObj { ty: 5, id: 0x24A20BF5, body: rand }, 0, &none), Node::Rand { children: vec![0x08F2BCA2, 0x0D1147D8] });
        // empty switch container (no groups, no children)
        let sw = hex("d39b91280000000000000000004ad7150a0000000000000000000001000000000000000000000000000000000000000000000000000000000000");
        assert_eq!(parse_node(&RawObj { ty: 6, id: 0x28919BD3, body: sw }, 0, &none), Node::Switch { group: 0, children: vec![], maps: vec![] });
    }

    #[test]
    fn garbage_container_is_other_not_a_wrong_answer() {
        let k = Known { object: &|_| false, switch_value: &|_| false, switch_group: &|_| false };
        let o = RawObj { ty: 6, id: 1, body: vec![1, 0, 0, 0, 5, 5, 5, 5, 5, 5, 5, 5] };
        assert_eq!(parse_node(&o, 0, &k), Node::Other);
    }

    #[test]
    fn truncated_data_chunk_is_clamped() {
        let mut b = make_bank();
        b.truncate(b.len() - 3); // cuts into HIRC
        assert!(parse_bank(&b).is_err());
        let mut c = chunk(b"BKHD", cat(&[u(140), u(5)]));
        c.extend(cat(&[b"DATA".to_vec(), u(1000), vec![1, 2, 3]]));
        assert_eq!(parse_bank(&c).unwrap().id, 5);
    }
}