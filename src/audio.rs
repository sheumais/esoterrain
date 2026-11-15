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

use std::io::{self, Write};
use std::path::Path;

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

pub fn parse_and_write(data: &[u8], out_path: &Path) -> io::Result<usize> {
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
    write_csv(&t, out_path)
}