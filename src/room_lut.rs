//! Room table (file index 0x5C) -> luts/room_lut.csv.
//!
//! Layout: 16-byte header (magic FA FA EB EB, big-endian u32 record count at +8),
//! then records, each `####` + 28-byte header + body (the u32 at +8 is the body size,
//! so a record spans 32 + size bytes, same as the model table).
//! Offsets below are relative to the first byte after `####`:
//!   +0   u32  record number (1-based)
//!   +16  u32  room id
//!   +53  u16  name length, followed by the name (ASCII; length 0 = unnamed room)
use std::io::{self, Write};
use std::path::Path;

const MAGIC: [u8; 4] = [0xFA, 0xFA, 0xEB, 0xEB];
const DELIM: &[u8; 4] = b"####";
const HEADER_LEN: usize = 16;
const ENTRY_HEADER_LEN: usize = 32;

const OFF_RECORD: usize = 0;
const OFF_ROOM: usize = 16;
const OFF_NAME_LEN: usize = 53;
const OFF_NAME: usize = 55;

#[derive(Debug, Clone)]
pub struct RoomEntry {
    pub record: u32,
    pub room_id: u32,
    pub name: String,
}

fn be_u32(b: &[u8], o: usize) -> Option<u32> {
    let s = b.get(o..o + 4)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn be_u16(b: &[u8], o: usize) -> Option<u16> {
    let s = b.get(o..o + 2)?;
    Some(u16::from_be_bytes([s[0], s[1]]))
}

pub fn parse(data: &[u8]) -> io::Result<Vec<RoomEntry>> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    if data.len() < HEADER_LEN || data[..4] != MAGIC {
        return Err(bad("not a room table (bad magic)".into()));
    }
    let count = be_u32(data, 8).ok_or_else(|| bad("short header".into()))? as usize;

    let mut out = Vec::with_capacity(count);
    let mut pos = HEADER_LEN;
    for i in 0..count {
        if data.get(pos..pos + 4) != Some(&DELIM[..]) {
            return Err(bad(format!("record {}: missing #### separator at 0x{:x}", i, pos)));
        }
        let size = be_u32(data, pos + 8).ok_or_else(|| bad("short entry".into()))? as usize;
        let end = pos + ENTRY_HEADER_LEN + size;
        let r = data.get(pos + 4..end).ok_or_else(|| bad(format!("record {}: truncated", i)))?;

        let name_len = be_u16(r, OFF_NAME_LEN).ok_or_else(|| bad(format!("record {}: short", i)))? as usize;
        let name_bytes = r
            .get(OFF_NAME..OFF_NAME + name_len)
            .ok_or_else(|| bad(format!("record {}: name runs past the record", i)))?;
        out.push(RoomEntry {
            record: be_u32(r, OFF_RECORD).ok_or_else(|| bad(format!("record {}: short", i)))?,
            room_id: be_u32(r, OFF_ROOM).ok_or_else(|| bad(format!("record {}: short", i)))?,
            name: String::from_utf8_lossy(name_bytes).into_owned(),
        });
        pos = end;
    }
    Ok(out)
}

fn csv_field(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

pub fn write_csv(entries: &[RoomEntry], out_path: &Path) -> io::Result<()> {
    let mut sorted: Vec<&RoomEntry> = entries.iter().collect();
    sorted.sort_by_key(|e| (e.room_id, e.record));

    let mut f = io::BufWriter::new(std::fs::File::create(out_path)?);
    writeln!(f, "room_id,room_id_hex,record,room_name")?;
    for e in sorted {
        writeln!(f, "{},0x{:04X},{},{}", e.room_id, e.room_id, e.record, csv_field(&e.name))?;
    }
    f.flush()
}

pub fn parse_and_write(data: &[u8], out_path: &Path) -> io::Result<usize> {
    let entries = parse(data)?;
    let unnamed = entries.iter().filter(|e| e.name.is_empty()).count();
    if unnamed > 0 {
        eprintln!("Note: {} room(s) have no name.", unnamed);
    }
    write_csv(&entries, out_path)?;
    Ok(entries.len())
}