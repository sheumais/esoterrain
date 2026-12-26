//! `.psb2` particle effects (little-endian). Inferred from 13,957 effects; "?" marks guesses.
//!
//! File header:
//!   0   "PSB2"
//!   4   u32 1            version
//!   8   u16 3            number of compressed blocks?
//!   10  u32 4            unknown
//!   14  u32 slots        size of the hash table (389, 769, 1543 seen; 0 = no blocks)
//!   18  u32 pairs, u32 pairs
//!   26  three blocks (or none), each [u32 uncompressed size][u32 compressed size][zlib]:
//!         0: slots x u32 hash table; a used slot is 0x80000000 | pair number (hash function unknown)
//!         1: pairs x (u32 frame, u32 emitter), one per texture frame (none for meshes)
//!         2: pairs x 4 f32: left, bottom, right, top of the visible part of that frame? (v points down)
//!   then "PSB\0", u16 100, u16 (varies), u32 data size, u32 header size (64), u32 16, zeros up to 64
//!
//! The data is a chain of records: name[256], u32 record size, u32 272 (body offset), body.
//!
//! Emitter record. Offsets are from the record start; the STORED offsets are relative to byte 272.
//!   288..352     four groups of f32 r, g, b, unknown (0..1)
//!   372          f32 speed? (the bounding box grows with it)
//!   440          f32 r, g, b: a fifth colour
//!   480          f32 vertical acceleration or velocity, +y up (moves the box up or down)
//!   484..496     f32 x, y, z: spawn volume size?
//!   508 / 520    f32 x, y, z: bounding box min / max? (+100000 / -100000 when empty)
//!   540          u32 blend mode? 6 is usual for glows (additive?), 0 for dust and debris
//!   504          u8 unknown, u8 at 505: 2 = trail
//!   548 / 580    count / offset of 32-byte entries (contents unknown)
//!   564 / 572    count / offset of asset slots (one per flipbook frame, 64 for an 8x8 sheet)
//!   640, 644     describe the curve data? (652 = 2096, its offset)
//!   660          offset of the record end
//!   676 / 680    count / offset of emitter references
//!   1088 + 256*k  k < 5: material setting as text, "name value"; a NUL first byte = cleared entry?
//!   2368         curve data (often empty), then asset slots, 32-byte entries and references
//!
//! Asset slot (288): u32 kind (1 texture, 2 mesh), path[260] (may be a bare file name), f32 u0, v0, u1, v1 (flipbook cell), 2 words.
//! Reference (288): u32 junk, path[260], 24 unused. The last path component names another emitter in the file.
//!
//! List record (288 bytes in total), after all emitters: one per non-trail emitter. Byte 264 is 4,
//! byte 265 is 1 on the last one.
//!
//! Unused bytes are uninitialised memory, so never search a whole record for strings.

use std::io::Read;

const BODY: usize = 272;
const SLOTS: usize = 2368;
const SLOT_LEN: usize = 288;

#[derive(Debug, Default)]
pub struct Emitter {
    pub name: String,
    pub is_trail: bool,
    /// Distinct texture and mesh source paths, as the art tool wrote them (repeated `\` collapsed).
    /// No FileIndex is stored next to them.
    pub assets: Vec<String>,
    /// One entry per asset slot; several entries are flipbook frames.
    pub frames: Vec<Frame>,
    /// RGB stored at 288, 304, 320, 336 and 440. When each one applies is not known.
    pub colors: [[f32; 3]; 5],
    /// Probably the initial speed.
    pub speed: f32,
    /// Vertical acceleration or velocity; negative pulls down.
    pub vertical: f32,
    /// Probably the size of the spawn volume.
    pub spawn_size: [f32; 3],
    /// Material settings such as ("brightness", "10").
    pub settings: Vec<(String, String)>,
    /// Probably the blend mode: 6 looks additive, 0 ordinary.
    pub blend: u32,
    /// Probably the bounding box (min, max). `None` if it was never filled in.
    pub bounds: Option<([f32; 3], [f32; 3])>,
    /// Names of other emitters this one refers to (trails, so far).
    pub references: Vec<String>,
}

#[derive(Debug)]
pub struct Frame {
    pub kind: AssetKind,
    pub path: String,
    /// u0, v0, u1, v1 within the texture.
    pub uv: [f32; 4],
    /// Block 2 entry: left, bottom, right, top. Absent for meshes.
    pub trim: Option<[f32; 4]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetKind {
    Texture,
    Mesh,
    Other(u32),
}

fn bytes(b: &[u8], o: usize, len: usize) -> Result<&[u8], String> {
    b.get(o..)
        .and_then(|r| r.get(..len))
        .ok_or_else(|| format!("truncated at offset {} (wanted {} bytes)", o, len))
}

fn le32(b: &[u8], o: usize) -> Result<u32, String> {
    bytes(b, o, 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rect(b: &[u8], o: usize) -> Result<[f32; 4], String> {
    let mut out = [0.0; 4];
    for (i, v) in out.iter_mut().enumerate() {
        *v = f32::from_bits(le32(b, o + i * 4)?);
    }
    Ok(out)
}

fn vec3(b: &[u8], o: usize) -> Result<[f32; 3], String> {
    let [x, y, z, _] = rect(b, o)?;
    Ok([x, y, z])
}

fn c_string(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

fn path(b: &[u8]) -> String {
    let mut s = c_string(b);
    while s.contains("\\\\") {
        s = s.replace("\\\\", "\\");
    }
    s
}

/// The `count` entries of `size` bytes whose (count, body-relative offset) are stored in `rec`.
fn array(rec: &[u8], count_at: usize, offset_at: usize, size: usize) -> Result<std::slice::ChunksExact<'_, u8>, String> {
    let count = le32(rec, count_at)? as usize;
    let offset = le32(rec, offset_at)? as usize;
    let len = count.checked_mul(size).ok_or("array count overflows")?;
    let start = offset.checked_add(BODY).ok_or("array offset overflows")?;
    Ok(bytes(rec, start, len)?.chunks_exact(size))
}

fn inflate(data: &[u8], size: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    flate2::read::ZlibDecoder::new(data)
        .take(1 << 20)
        .read_to_end(&mut out)
        .map_err(|e| format!("zlib error: {}", e))?;
    if out.len() != size {
        return Err("block size mismatch".into());
    }
    Ok(out)
}

fn settings(rec: &[u8]) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for k in 0..5 {
        let text = c_string(bytes(rec, 1088 + 256 * k, 256)?);
        if let Some((name, value)) = text.split_once(' ') {
            // unused slots hold leftover memory: accept only a plain name followed by a number
            let plain = name.starts_with(|c: char| c.is_ascii_alphabetic()) && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            if plain && value.split_whitespace().next().map_or(false, |v| v.parse::<f32>().is_ok()) {
                out.push((name.to_string(), value.trim().to_string()));
            }
        }
    }
    Ok(out)
}

fn emitter(rec: &[u8], index: u32, pairs: &[u8], trims: &[u8]) -> Result<Emitter, String> {
    let mut e = Emitter {
        name: c_string(&rec[..256]),
        is_trail: bytes(rec, 505, 1)?[0] == 2,
        blend: le32(rec, 540)?,
        speed: f32::from_bits(le32(rec, 372)?),
        vertical: f32::from_bits(le32(rec, 480)?),
        spawn_size: vec3(rec, 484)?,
        settings: settings(rec)?,
        ..Default::default()
    };
    for (color, at) in e.colors.iter_mut().zip([288, 304, 320, 336, 440]) {
        *color = vec3(rec, at)?;
    }
    let (min, max) = (vec3(rec, 508)?, vec3(rec, 520)?);
    if (0..3).all(|i| min[i] <= max[i]) && (min != [0.0; 3] || max != [0.0; 3]) {
        e.bounds = Some((min, max));
    }
    for (i, slot) in array(rec, 564, 572, SLOT_LEN)?.enumerate() {
        let kind = match le32(slot, 0)? {
            1 => AssetKind::Texture,
            2 => AssetKind::Mesh,
            n => AssetKind::Other(n),
        };
        let asset = path(&slot[4..264]);
        let mut trim = None;
        for (n, pair) in pairs.chunks_exact(8).enumerate() {
            if le32(pair, 0)? as usize == i && le32(pair, 4)? == index {
                trim = Some(rect(trims, n * 16)?);
            }
        }
        if !asset.is_empty() && !e.assets.contains(&asset) {
            e.assets.push(asset.clone());
        }
        e.frames.push(Frame { kind, path: asset, uv: rect(slot, 264)?, trim });
    }
    for entry in array(rec, 676, 680, SLOT_LEN)? {
        let target = path(&entry[4..264]);
        e.references.push(target.rsplit('\\').next().unwrap_or_default().to_string());
    }
    Ok(e)
}

pub fn parse(b: &[u8]) -> Result<Vec<Emitter>, String> {
    if !b.starts_with(b"PSB2") || le32(b, 4)? != 1 {
        return Err("not a version 1 PSB2 file".into());
    }
    let mut o = 26;
    let mut blocks = Vec::new();
    while bytes(b, o, 4)? != b"PSB\0" {
        let size = le32(b, o)? as usize;
        let packed = le32(b, o + 4)? as usize;
        blocks.push(inflate(bytes(b, o + 8, packed)?, size)?);
        o += 8 + packed;
    }
    // a file with an empty hash table has no blocks at all
    if blocks.is_empty() {
        blocks = vec![Vec::new(); 3];
    }
    let [_hash, pairs, trims] = <[Vec<u8>; 3]>::try_from(blocks).map_err(|_| "expected 0 or 3 blocks")?;
    let data = bytes(b, o + 64, le32(b, o + 8)? as usize)?;

    let mut emitters = Vec::new();
    let mut r = 0;
    while r < data.len() {
        let len = le32(data, r + 256)? as usize;
        if le32(data, r + 260)? as usize != BODY || len < BODY || len > data.len() - r {
            return Err(format!("bad record at data offset {}", r));
        }
        // shorter records are the list entries
        if len >= SLOTS {
            let index = emitters.len() as u32;
            emitters.push(emitter(&data[r..r + len], index, &pairs, &trims)?);
        }
        r += len;
    }
    Ok(emitters)
}