//! `--scene-clutter`: ground foliage for the Blender scene. Byte 0 of land record 8 is read as a tile of the world's
//! foliage atlas (255 = nothing); the height comes from land record 0. Row 0 of a record is the low-Z edge.
//! Plants are scattered here, and the ones below a water or lava surface are dropped.

use std::collections::{BTreeMap, HashMap};

use crate::archive::{self, Archive};
use crate::landfile::{LandFile, RawTile};
use crate::lodmesh::TERRAIN_CELL_SIZE;
use crate::manifest;
use crate::terrain_layers::WaterBody;

const SAMPLES: usize = 64;
const TILE_PIXELS: u32 = 256;
/// The game draws this many plants at each spawn point.
const PER_SPAWN: usize = 4;
/// How far from the spawn point they scatter, in game units (a guess).
const SPREAD: f64 = 0.6;
/// Size of one bucket of the water lookup, in game units.
const WATER_BUCKET: f64 = 100.0;

pub struct Clutter {
    /// The foliage atlas, as a DDS file.
    pub atlas: Vec<u8>,
    pub cols: u32,
    pub rows: u32,
    /// (tile, x, y, z) in game units, one per plant.
    pub plants: Vec<(u8, f64, f64, f64)>,
}

/// Water and lava rectangles bucketed on a coarse grid, so each plant only tests the water nearby.
struct WaterGrid(HashMap<(i64, i64), Vec<([f64; 4], f64)>>);

impl WaterGrid {
    fn new(water: &[WaterBody]) -> Self {
        let mut grid: HashMap<(i64, i64), Vec<([f64; 4], f64)>> = HashMap::new();
        let bucket = |v: f64| (v / WATER_BUCKET).floor() as i64;
        for body in water {
            for r in &body.rects {
                let rect = r.map(|v| v as f64 * body.cell);
                for i in bucket(rect[0])..=bucket(rect[2]) {
                    for j in bucket(rect[1])..=bucket(rect[3]) {
                        grid.entry((i, j)).or_default().push((rect, body.height));
                    }
                }
            }
        }
        WaterGrid(grid)
    }

    /// Is (x, y, z) below a water or lava surface?
    fn covers(&self, x: f64, y: f64, z: f64) -> bool {
        let key = ((x / WATER_BUCKET).floor() as i64, (z / WATER_BUCKET).floor() as i64);
        self.0.get(&key).map_or(false, |near| {
            near.iter().any(|&([x0, z0, x1, z1], h)| x >= x0 && x < x1 && z >= z0 && z < z1 && y < h)
        })
    }
}

/// Deterministic pseudo-random numbers in [0, 1) (splitmix64), so a re-export gives the same plants.
fn random(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut v = *state;
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((v ^ (v >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Terrain height at (u, v), in samples within a 4x4 block of heightmap samples stored row by row (Z).
fn ground_height(ground: &[f32; 16], u: f64, v: f64) -> f64 {
    let (u, v) = (u.clamp(0.0, 3.0), v.clamp(0.0, 3.0));
    let (i, j) = ((u as usize).min(2), (v as usize).min(2));
    let (fu, fv) = (u - i as f64, v - j as f64);
    let at = |k: usize| ground[k] as f64;
    let near = at(j * 4 + i) * (1.0 - fu) + at(j * 4 + i + 1) * fu;
    let far = at(j * 4 + i + 4) * (1.0 - fu) + at(j * 4 + i + 5) * fu;
    near * (1.0 - fv) + far * fv
}

pub fn atlas(archive: &Archive, world: u32) -> Result<(Vec<u8>, u32, u32), String> {
    let entry = archive
        .entries()
        .iter()
        .filter(|e| {
            (e.unknown1 >> 16) == (manifest::PLACEMENT_CATEGORY >> 16)
                && ((e.unknown1 >> 5) & manifest::WORLD_MASK) == world
                && (e.unknown1 & manifest::TYPE_MASK) == 0
        })
        .min_by_key(|e| e.file_index)
        .ok_or_else(|| format!("world 0x{:x} has no foliage atlas", world))?;
    let dds = archive::dds_from_bytes(archive.read(entry.index)?)?;
    let dim = |at: usize| dds.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    match (dim(16), dim(12)) {
        (Some(w), Some(h)) if w >= TILE_PIXELS && h >= TILE_PIXELS => Ok((dds, w / TILE_PIXELS, h / TILE_PIXELS)),
        _ => Err("foliage atlas has an unexpected size".to_string()),
    }
}

pub fn load(archive: &Archive, world: u32, water: &[WaterBody]) -> Result<Clutter, String> {
    let (atlas, cols, rows) = atlas(archive, world)?;

    let mut at_index: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    for c in manifest::filter_manifest(archive.entries(), world).cell_matches {
        at_index.entry(c.index).or_default().push((c.x, c.z));
    }
    let wanted: Vec<u32> = at_index.keys().copied().collect();

    // cell (x, z) -> (heightmap row length, heights, record 8 byte 0). The heightmap may carry a shared 65th sample.
    let mut cells: BTreeMap<(u32, u32), (usize, Vec<f32>, Vec<f32>)> = BTreeMap::new();
    let mut failed = 0usize;
    archive.read_each(&wanted, |e, data| {
        for &(x, z) in at_index.get(&e.index).into_iter().flatten() {
            let file = data.as_ref().ok().and_then(|d| LandFile::from_bytes(d, "land").ok().flatten());
            let Some(file) = file else { failed += 1; continue };
            match (file.channel_tile_raw(0), file.channel_tile_raw(8)) {
                (Some(RawTile::Scalar { values, width, height }), Some(RawTile::Planes4 { p0, width: 64, height: 64, .. }))
                    if width >= 64 && height >= 64 =>
                {
                    cells.insert((x, z), (width as usize, values, p0));
                }
                _ => failed += 1,
            }
        }
    });
    if failed > 0 {
        eprintln!("Warning: clutter: {} terrain cell(s) could not be used.", failed);
    }

    // Height at a sample counted from the world origin. Exactly 0.0 is taken to mean "no data".
    let sample = |x: usize, z: usize| -> Option<f32> {
        let (stride, h, _) = cells.get(&((x / SAMPLES) as u32, (z / SAMPLES) as u32))?;
        Some(h[(z % SAMPLES) * stride + x % SAMPLES]).filter(|v| *v != 0.0)
    };

    let unit = TERRAIN_CELL_SIZE / SAMPLES as f64;
    if cells.is_empty() {
        return Err("clutter: no terrain cell had both a heightmap and record 8".to_string());
    }
    let mut plants = Vec::new();
    let mut unknown = 0usize;
    let mut drowned = 0usize;
    let water = WaterGrid::new(water);
    let mut rng = 0u64;
    for (&(cx, cz), (_, _, tiles)) in &cells {
        for (i, &t) in tiles.iter().enumerate() {
            let tile = t as u32;
            if tile == 255 {
                continue;
            }
            if tile >= cols * rows {
                unknown += 1;
                continue;
            }
            let x = cx as usize * SAMPLES + i % SAMPLES;
            let z = cz as usize * SAMPLES + i / SAMPLES;
            // middle of the texel: mean of the surrounding samples that exist
            let near: Vec<f32> = [(x, z), (x + 1, z), (x, z + 1), (x + 1, z + 1)]
                .iter()
                .filter_map(|&(a, b)| sample(a, b))
                .collect();
            if near.is_empty() {
                continue;
            }
            let y = near.iter().sum::<f32>() / near.len() as f32;
            let mut ground = [y; 16];
            for (k, h) in ground.iter_mut().enumerate() {
                if let (Some(a), Some(b)) = ((x + k % 4).checked_sub(1), (z + k / 4).checked_sub(1)) {
                    *h = sample(a, b).unwrap_or(y);
                }
            }
            for _ in 0..PER_SPAWN {
                // uniform over a disc around the spawn point, each plant at the ground height under it
                let r = SPREAD * random(&mut rng).sqrt();
                let a = std::f64::consts::TAU * random(&mut rng);
                let (dx, dz) = (r * a.cos(), r * a.sin());
                let (px, pz) = ((x as f64 + 0.5) * unit + dx, (z as f64 + 0.5) * unit + dz);
                // the spawn point is at (1.5, 1.5) in the block
                let py = ground_height(&ground, dx / unit + 1.5, dz / unit + 1.5);
                if water.covers(px, py, pz) {
                    drowned += 1;
                    continue;
                }
                plants.push((t as u8, px, py, pz));
            }
        }
    }
    if unknown > 0 {
        eprintln!("Warning: clutter: {} texel(s) name a tile outside the {}x{} atlas.", unknown, cols, rows);
    }
    if drowned > 0 {
        println!("Clutter: skipped {} plant(s) below a water or lava surface.", drowned);
    }
    Ok(Clutter { atlas, cols, rows, plants })
}