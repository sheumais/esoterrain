//! Readable world images for the terrain blend weights and the foliage clutter, each with a legend strip at the
//! bottom showing what it places.
//!
//! The raw stitched blend PNGs cannot be read by eye: every land file has its own palette, so the same byte means a
//! different texture from cell to cell. Here every pixel is coloured by the texture it really uses.
//!
//! * `terrain_colour.png`    ground preview: average colour of each texture, mixed by weight, times the tint
//! * `02..05_blend#_rgba.png` slots 4n..4n+3 only, one key colour per texture id (the same in every image and
//!                            world); brightness = how much of the pixel those textures cover
//! * `08_clutter_rgba.png`    one key colour per foliage atlas tile; dark = no foliage
//!
//! Legend entries are sorted by coverage: thumbnail framed in the key colour, then the id and the share of the map.
//! Images keep the orientation of the other stitched maps (row 0 = lowest z).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use image::{imageops, Rgb, RgbImage, Rgba, RgbaImage};

const EMPTY: [u8; 3] = [24, 24, 24];
const PANEL: [u8; 3] = [40, 40, 40];
/// Maps narrower than this are scaled up (whole factor) so the legend fits.
const MIN_WIDTH: u32 = 1024;

pub struct Entry {
    pub id: u32,
    pub key: [u8; 3],
    /// Fraction of the whole map, 0..1.
    pub share: f64,
    pub thumb: Option<RgbImage>,
}

/// A well separated colour that depends only on the id.
pub fn key_colour(id: u32) -> [u8; 3] {
    let h = (id as f64 * 0.618_033_988_749_895).fract() * 6.0;
    let (v, s) = (if id % 3 == 0 { 0.75 } else { 0.95 }, if id % 2 == 0 { 0.55 } else { 0.85 });
    let f = h - h.floor();
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    let (r, g, b) = match h as u32 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [r, g, b].map(|c| (c * 255.0).round() as u8)
}

// 3x5 digits, '.' and '%': one row per 3 bits, top row in the high bits.
fn glyph(c: char) -> u16 {
    match c {
        '0' => 0b111_101_101_101_111,
        '1' => 0b010_110_010_010_111,
        '2' => 0b111_001_111_100_111,
        '3' => 0b111_001_111_001_111,
        '4' => 0b101_101_111_001_001,
        '5' => 0b111_100_111_001_111,
        '6' => 0b111_100_111_101_111,
        '7' => 0b111_001_001_001_001,
        '8' => 0b111_101_111_101_111,
        '9' => 0b111_101_111_001_111,
        '.' => 0b000_000_000_000_010,
        '%' => 0b101_001_010_100_101,
        '<' => 0b001_010_100_010_001,
        _ => 0,
    }
}

fn fill(img: &mut RgbImage, x: u32, y: u32, w: u32, h: u32, c: [u8; 3]) {
    for j in y..(y + h).min(img.height()) {
        for i in x..(x + w).min(img.width()) {
            img.put_pixel(i, j, Rgb(c));
        }
    }
}

fn text(img: &mut RgbImage, x: u32, y: u32, scale: u32, s: &str) {
    for (n, ch) in s.chars().enumerate() {
        let bits = glyph(ch);
        for k in 0..15 {
            if bits >> (14 - k) & 1 != 0 {
                fill(img, x + (n as u32 * 4 + k % 3) * scale, y + k / 3 * scale, scale, scale, [235, 235, 235]);
            }
        }
    }
}

/// `map` (scaled up if small) with the legend below it.
pub fn with_legend(map: RgbImage, entries: &[Entry]) -> RgbImage {
    let factor = MIN_WIDTH.div_ceil(map.width().max(1)).max(1);
    let map = if factor > 1 {
        imageops::resize(&map, map.width() * factor, map.height() * factor, imageops::FilterType::Nearest)
    } else {
        map
    };
    if entries.is_empty() {
        return map;
    }
    let width = map.width();
    let swatch = (width / 20).clamp(64, 192);
    let scale = (swatch / 32).max(2);
    let (border, gap) = (swatch / 16, swatch / 8);
    let cell_w = swatch + 2 * border + gap;
    let cell_h = swatch + 2 * border + 14 * scale + gap;
    let cols = ((width - gap) / cell_w).max(1);
    let rows = (entries.len() as u32).div_ceil(cols);
    let mut out = RgbImage::from_pixel(width, map.height() + rows * cell_h + gap, Rgb(PANEL));
    imageops::replace(&mut out, &map, 0, 0);
    for (n, e) in entries.iter().enumerate() {
        let x = gap + (n as u32 % cols) * cell_w;
        let y = map.height() + gap + (n as u32 / cols) * cell_h;
        fill(&mut out, x, y, swatch + 2 * border, swatch + 2 * border, e.key);
        match &e.thumb {
            Some(t) => {
                let t = imageops::resize(t, swatch, swatch, imageops::FilterType::Triangle);
                imageops::replace(&mut out, &t, (x + border) as i64, (y + border) as i64);
            }
            // no texture file: the key colour with a dark centre
            None => fill(&mut out, x + swatch / 3, y + swatch / 3, swatch / 3, swatch / 3, EMPTY),
        }
        let pct = e.share * 100.0;
        let share = if pct < 0.1 { "<0.1%".to_string() } else { format!("{:.1}%", pct) };
        let ty = y + swatch + 2 * border + scale;
        text(&mut out, x, ty, scale, &e.id.to_string());
        text(&mut out, x, ty + 7 * scale, scale, &share);
    }
    out
}

// ---- terrain ---------------------------------------------------------------------------------

pub struct Cell {
    pub x: u32,
    pub z: u32,
    pub stem: String,
    pub ids: [u32; 16],
    pub tint: bool,
}

struct Texture {
    average: [u8; 3],
    thumb: Option<RgbImage>,
}

/// Texture id -> diffuse file name, from `terrain_textures_lut.csv`.
fn lut_files(lut_csv: &Path) -> HashMap<u32, String> {
    let Ok(text) = std::fs::read_to_string(lut_csv) else { return HashMap::new() };
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap_or("").split(',').collect();
    let col = |name: &str| head.iter().position(|h| *h == name);
    let (Some(id), Some(file)) = (col("id"), col("tex1_file")) else { return HashMap::new() };
    lines
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            Some((f.get(id)?.parse().ok()?, f.get(file)?.to_string()))
        })
        .collect()
}

fn load_texture(id: u32, path: Option<&Path>) -> Texture {
    let img = path.and_then(|p| image::open(p).map_err(|e| eprintln!("\tWarning: {}: {}", p.display(), e)).ok());
    let Some(img) = img else {
        return Texture { average: key_colour(id), thumb: None };
    };
    // alpha is data in these files, not opacity
    let thumb = imageops::resize(&img.to_rgb8(), 192, 192, imageops::FilterType::Triangle);
    let mut sum = [0u64; 3];
    for p in thumb.pixels() {
        for c in 0..3 {
            sum[c] += p[c] as u64;
        }
    }
    let n = (thumb.width() * thumb.height()) as u64;
    Texture { average: sum.map(|s| (s / n) as u8), thumb: Some(thumb) }
}

/// Writes `terrain_colour.png` and the four per-group blend images into `world_dir`.
/// `splat_dir` holds the per-cell splat/tint PNGs; `byte_of_slot` is the detected byte order.
pub fn write_terrain(world_dir: &Path, splat_dir: &Path, cells: &[Cell], byte_of_slot: [usize; 4],
                     lut_csv: &Path, texture_dir: &Path) -> Result<(), String> {
    if cells.is_empty() {
        return Ok(());
    }
    let files = lut_files(lut_csv);
    if files.is_empty() {
        eprintln!("\tWarning: no terrain texture LUT at {} (run --terrain-textures); blend images will have no thumbnails.", lut_csv.display());
    }
    let mut textures: BTreeMap<u32, Texture> = BTreeMap::new();
    for &id in cells.iter().flat_map(|c| c.ids.iter()).filter(|&&i| i != 0) {
        textures.entry(id).or_insert_with(|| {
            let path = files.get(&id).filter(|f| !f.is_empty()).map(|f| texture_dir.join(f));
            load_texture(id, path.as_deref())
        });
    }

    let open = |name: String| -> Option<RgbaImage> {
        let p = splat_dir.join(name);
        p.is_file().then(|| image::open(&p).ok().map(|i| i.to_rgba8())).flatten()
    };
    let splat = |cell: &Cell, group: usize| open(format!("{}_splat{}.png", cell.stem, group));
    let size = cells.iter().find_map(|c| (0..4).find_map(|g| splat(c, g))).map(|i| i.dimensions());
    let Some((cw, ch)) = size else { return Ok(()) };
    let min_x = cells.iter().map(|c| c.x).min().unwrap();
    let min_z = cells.iter().map(|c| c.z).min().unwrap();
    let w = (cells.iter().map(|c| c.x).max().unwrap() - min_x + 1) * cw;
    let h = (cells.iter().map(|c| c.z).max().unwrap() - min_z + 1) * ch;
    let total_pixels = (cells.len() as u32 * cw * ch) as f64;

    // None = the mixed ground preview, Some(n) = slots 4n..4n+3 in key colours
    for only in [None, Some(0), Some(1), Some(2), Some(3)] {
        let mut map = RgbImage::from_pixel(w, h, Rgb(EMPTY));
        let mut cover: BTreeMap<u32, f64> = BTreeMap::new();
        for cell in cells {
            let groups: Vec<Option<RgbaImage>> =
                (0..4).map(|g| if only.map_or(true, |o| o == g) { splat(cell, g) } else { None }).collect();
            let tint = if only.is_none() && cell.tint { open(format!("{}_tint.png", cell.stem)) } else { None };
            let (ox, oy) = ((cell.x - min_x) * cw, (cell.z - min_z) * ch);
            for j in 0..ch {
                for i in 0..cw {
                    let mut colour = [0f64; 3];
                    let mut total = 0f64;
                    for (slot, &id) in cell.ids.iter().enumerate() {
                        let Some(img) = groups[slot / 4].as_ref().filter(|m| m.dimensions() == (cw, ch)) else { continue };
                        let weight = img.get_pixel(i, j)[byte_of_slot[slot % 4]] as f64 / 255.0;
                        if id == 0 || weight == 0.0 {
                            continue;
                        }
                        let tex = &textures[&id];
                        let base = if only.is_some() { key_colour(id) } else { tex.average };
                        for c in 0..3 {
                            colour[c] += weight * base[c] as f64;
                        }
                        total += weight;
                        *cover.entry(id).or_insert(0.0) += weight;
                    }
                    if total == 0.0 {
                        continue;
                    }
                    let mut px = [0u8; 3];
                    for c in 0..3 {
                        let v = match only {
                            None => {
                                let t = tint.as_ref().map_or(1.0, |t| {
                                    t.get_pixel(i * t.width() / cw, j * t.height() / ch)[c] as f64 / 255.0
                                });
                                colour[c] / total * t
                            }
                            Some(_) => colour[c] / total.max(1.0) + EMPTY[c] as f64 * (1.0 - total.min(1.0)),
                        };
                        px[c] = v.round().clamp(0.0, 255.0) as u8;
                    }
                    map.put_pixel(ox + i, oy + j, Rgb(px));
                }
            }
        }
        let mut entries: Vec<Entry> = cover
            .iter()
            .map(|(&id, &sum)| Entry { id, key: key_colour(id), share: sum / total_pixels, thumb: textures[&id].thumb.clone() })
            .collect();
        entries.sort_by(|a, b| b.share.total_cmp(&a.share));
        let name = match only {
            None => "terrain_colour.png".to_string(),
            Some(n) => format!("{:02}_blend{}_rgba.png", n + 2, n),
        };
        let path = world_dir.join(&name);
        with_legend(map, &entries).save(&path).map_err(|e| format!("failed to save '{}': {}", path.display(), e))?;
        println!("Saved {} ({} texture(s) in the legend)", path.display(), entries.len());
    }
    Ok(())
}

// ---- foliage clutter -------------------------------------------------------------------------

/// `cells` holds byte 0 of land record 8 (64x64, 255 = nothing) per cell. `atlas` is the decoded foliage atlas
/// with `cols` tiles per row, if it could be read.
pub fn write_clutter(out: &Path, cells: &BTreeMap<(u32, u32), Vec<u8>>, atlas: Option<(RgbaImage, u32)>) -> Result<(), String> {
    const N: u32 = 64;
    if cells.is_empty() {
        return Ok(());
    }
    let min_x = cells.keys().map(|k| k.0).min().unwrap();
    let min_z = cells.keys().map(|k| k.1).min().unwrap();
    let w = (cells.keys().map(|k| k.0).max().unwrap() - min_x + 1) * N;
    let h = (cells.keys().map(|k| k.1).max().unwrap() - min_z + 1) * N;
    let mut map = RgbImage::from_pixel(w, h, Rgb(EMPTY));
    let mut counts = [0u64; 256];
    for (&(x, z), tiles) in cells {
        for (i, &t) in tiles.iter().enumerate().take((N * N) as usize) {
            if t != 255 {
                counts[t as usize] += 1;
                map.put_pixel((x - min_x) * N + i as u32 % N, (z - min_z) * N + i as u32 / N, Rgb(key_colour(t as u32)));
            }
        }
    }

    let thumb = |tile: u32| -> Option<RgbImage> {
        let (img, cols) = atlas.as_ref()?;
        let size = img.width() / cols.max(&1);
        let (x, y) = ((tile % cols) * size, (tile / cols) * size);
        if size == 0 || y + size > img.height() {
            return None;
        }
        let mut t = RgbImage::new(size, size);
        for (i, j, p) in t.enumerate_pixels_mut() {
            let Rgba([r, g, b, a]) = *img.get_pixel(x + i, y + j);
            let mix = |c: u8, bg: u8| ((c as u32 * a as u32 + bg as u32 * (255 - a as u32)) / 255) as u8;
            *p = Rgb([mix(r, EMPTY[0]), mix(g, EMPTY[1]), mix(b, EMPTY[2])]);
        }
        Some(t)
    };
    let all = (cells.len() as u32 * N * N) as f64;
    let mut entries: Vec<Entry> = (0..255u32)
        .filter(|&t| counts[t as usize] > 0)
        .map(|t| Entry { id: t, key: key_colour(t), share: counts[t as usize] as f64 / all, thumb: thumb(t) })
        .collect();
    entries.sort_by(|a, b| b.share.total_cmp(&a.share));
    with_legend(map, &entries).save(out).map_err(|e| format!("failed to save '{}': {}", out.display(), e))?;
    println!("Saved {} ({} foliage tile(s) in the legend)", out.display(), entries.len());
    Ok(())
}
