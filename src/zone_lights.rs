//! Placed lights -> `luts/worlds/world_0x<id>_lights.csv`, one row per light.
//!
//! Every placement file (per cell, and the two per world) has the same block between its instances and the first
//! R-tree. Little endian:
//!
//!   u32 n, n * 312-byte light records
//!   u32 m, m * 88-byte records        (purpose unknown, not exported)
//!   u32 g, g * { u32 group id, u32 k, k * 8 bytes (object id, 0) }   (not exported)
//!
//! An empty block is the three zero counts (12 bytes). The layout consumed two sample cell files exactly; a file
//! where it does not end at "RTRE" is rejected rather than guessed at.
//!
//! Light record: +0 u32 id, +28 position (3 x f32), +60 colour RGBA (4 x f32), +76, +80 radius, +84, +96 radius
//! scale (all f32). Every light in the sample cells has an R-tree box centred on it with half-width
//! radius * radius_scale. +76 (perhaps intensity) and +84 (perhaps falloff exponent) are unconfirmed guesses.
//!
//! Positions in a cell file are local to the cell: add (cell x * cell size, cell z * cell size).

use std::fmt::Write as _;
use std::io;
use std::path::Path;

const INSTANCE_SIZE: usize = 96;
const LIGHT_SIZE: usize = 312;
const SECOND_SIZE: usize = 88;
const MEMBER_SIZE: usize = 8;

/// Where a light was read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    World,
    WorldSecondary,
    Cell(u32, u32),
}

#[derive(Debug, Clone)]
pub struct Light {
    pub source: Source,
    pub id: u32,
    pub pos: [f32; 3],
    pub rgb: [f32; 3],
    pub value_76: f32,
    pub radius: f32,
    pub radius_scale: f32,
    pub value_84: f32,
}

fn take<'a>(b: &'a [u8], o: &mut usize, n: usize) -> Result<&'a [u8], String> {
    let end = o.checked_add(n).filter(|&e| e <= b.len());
    let end = end.ok_or_else(|| format!("light block: unexpected end of file at 0x{:x}", *o))?;
    let s = &b[*o..end];
    *o = end;
    Ok(s)
}

fn u32_next(b: &[u8], o: &mut usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(take(b, o, 4)?.try_into().unwrap()))
}

/// `count` records of `size` bytes.
fn array<'a>(b: &'a [u8], o: &mut usize, size: usize) -> Result<&'a [u8], String> {
    let count = u32_next(b, o)? as usize;
    take(b, o, count.saturating_mul(size))
}

fn f32x3(r: &[u8], at: usize) -> [f32; 3] {
    std::array::from_fn(|i| f32::from_le_bytes(r[at + 4 * i..at + 4 * i + 4].try_into().unwrap()))
}

/// The light block at the start of `b`: (lights, bytes the whole block takes). Positions are as stored.
pub fn parse_block(b: &[u8], source: Source) -> Result<(Vec<Light>, usize), String> {
    let mut o = 0;
    let lights = array(b, &mut o, LIGHT_SIZE)?;
    array(b, &mut o, SECOND_SIZE)?;
    for _ in 0..u32_next(b, &mut o)? {
        u32_next(b, &mut o)?; // group id
        array(b, &mut o, MEMBER_SIZE)?;
    }
    let lights = lights
        .chunks_exact(LIGHT_SIZE)
        .map(|r| {
            let f = |at: usize| f32::from_le_bytes(r[at..at + 4].try_into().unwrap());
            Light {
                source,
                id: u32::from_le_bytes(r[0..4].try_into().unwrap()),
                pos: f32x3(r, 28),
                rgb: f32x3(r, 60),
                value_76: f(76),
                radius: f(80),
                value_84: f(84),
                radius_scale: f(96),
            }
        })
        .collect();
    Ok((lights, o))
}

/// Move cell-local positions into world space. World files are left as they are.
pub fn to_world(lights: &mut [Light], cell_size: f64) {
    for l in lights {
        if let Source::Cell(x, z) = l.source {
            l.pos[0] += (x as f64 * cell_size) as f32;
            l.pos[2] += (z as f64 * cell_size) as f32;
        }
    }
}

/// Lights of one whole placement file (header, instances, light block, R-trees). Positions are as stored.
pub fn parse(file: &[u8], source: Source) -> Result<Vec<Light>, String> {
    let mut o = 4; // format tag
    let instances = u32_next(file, &mut o)? as usize;
    take(file, &mut o, instances.saturating_mul(INSTANCE_SIZE))?;

    let (lights, len) = parse_block(&file[o..], source)?;
    if !file[o + len..].starts_with(b"RTRE") {
        return Err(format!("light block: does not end at the R-tree (0x{:x})", o + len));
    }
    Ok(lights)
}

/// Rounded to `scale`, without trailing zeros and without "-0".
fn num(v: f32, scale: f64) -> String {
    let r = (v as f64 * scale).round() / scale;
    format!("{}", if r == 0.0 { 0.0 } else { r })
}

/// Sorted by position, then colour and settings, so a patch changes only the affected lines in `git diff`.
pub fn write_csv(path: &Path, lights: &[Light]) -> io::Result<()> {
    let mut lines: Vec<([i64; 3], String)> = lights
        .iter()
        .map(|l| {
            let mut s = String::new();
            for p in l.pos {
                let _ = write!(s, "{},", num(p, 100.0));
            }
            for v in l.rgb.iter().chain(&[l.value_76, l.radius, l.radius_scale, l.value_84]) {
                let _ = write!(s, "{},", num(*v, 1000.0));
            }
            let _ = write!(s, "{},", l.id);
            match l.source {
                Source::World => s.push_str("world"),
                Source::WorldSecondary => s.push_str("world2"),
                Source::Cell(x, z) => {
                    let _ = write!(s, "cell_x{}_z{}", x, z);
                }
            }
            (l.pos.map(|p| (p as f64 * 100.0).round() as i64), s)
        })
        .collect();
    lines.sort_unstable();

    let mut s = String::from("x,y,z,r,g,b,value_76,radius,radius_scale,value_84,light_id,source\n");
    for (_, line) in lines {
        s.push_str(&line);
        s.push('\n');
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, s)
}