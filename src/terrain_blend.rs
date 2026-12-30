//! Per-cell terrain blend data for Blender.
//!
//! Every land file has its own palette: `Header::texture_ids[s]` is the terrain texture id (table 0x29) painted by
//! weight slot `s`. Slots 0..16 are stored four to a 32-bit texel in land channels 2..=5 (128x128, total ~255).
//! The same slot means different textures in different cells, so the weights are written per cell, never stitched.
//!
//! Output (`<world>/terrain_blend/`): `x#_z#_splat#.png` (R,G,B,A = bytes 0..3 of the texel), `x#_z#_tint.png`
//! (channel 1), `x#_z#_height.f32` (65x65 f32 LE, channel 0), `terrain_blend.json` and `build_terrain.py`.
//! All images and grids are in file row order: row 0 = lowest z. Nothing is flipped.
//!
//! Which byte is the first slot of a group is not known from one file. `finish` tests both candidates against every
//! cell: weight must never land on a slot whose texture id is 0.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::landfile::{LandFile, RawTile};
use crate::lodmesh::TERRAIN_CELL_SIZE;
use crate::terrain_legend::{self, Cell};

/// `ORDERS[o][k]` = byte of the texel that holds the k-th slot of a group.
const ORDERS: [(&str, [usize; 4]); 2] = [("rgba", [0, 1, 2, 3]), ("bgra", [2, 1, 0, 3])];

pub struct BlendExport {
    dir: PathBuf,
    cells: Vec<Value>,
    /// Weight that fell on empty palette slots, per candidate order.
    stray: [u64; 2],
}

fn planes(file: &LandFile, channel: usize) -> Option<([Vec<f32>; 4], u32, u32)> {
    match file.channel_tile_raw(channel)? {
        RawTile::Planes4 { p0, p1, p2, p3, width, height } => Some(([p0, p1, p2, p3], width, height)),
        _ => None,
    }
}

fn save_png(path: &Path, buf: Vec<u8>, w: u32, h: u32) -> Result<(), String> {
    image::RgbaImage::from_raw(w, h, buf)
        .ok_or_else(|| "image size mismatch".to_string())?
        .save(path)
        .map_err(|e| format!("failed to save '{}': {}", path.display(), e))
}

impl BlendExport {
    pub fn new(world_dir: &Path) -> Self {
        Self { dir: world_dir.join("terrain_blend"), cells: Vec::new(), stray: [0; 2] }
    }

    pub fn add_cell(&mut self, x: u32, z: u32, file: &LandFile) -> Result<(), String> {
        let Some(RawTile::Scalar { values, width, height }) = file.channel_tile_raw(0) else {
            return Ok(()); // no heightmap, nothing to build
        };
        fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
        let stem = format!("x{}_z{}", x, z);
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(self.dir.join(format!("{}_height.f32", stem)), bytes).map_err(|e| e.to_string())?;

        let ids = file.texture_ids();
        let mut totals = [0u64; 16];
        let mut splats = Vec::new();
        for n in 0..4 {
            let Some((p, w, h)) = planes(file, 2 + n) else { continue };
            for k in 0..4 {
                totals[n * 4 + k] = p[k].iter().map(|&v| v as u64).sum();
            }
            if (0..4).all(|k| totals[n * 4 + k] == 0) {
                continue;
            }
            let buf = (0..p[0].len()).flat_map(|i| [p[0][i] as u8, p[1][i] as u8, p[2][i] as u8, p[3][i] as u8]).collect();
            save_png(&self.dir.join(format!("{}_splat{}.png", stem, n)), buf, w, h)?;
            splats.push(n);
        }
        for (o, (_, map)) in ORDERS.iter().enumerate() {
            for slot in 0..16 {
                if ids[slot] == 0 {
                    self.stray[o] += totals[slot / 4 * 4 + map[slot % 4]];
                }
            }
        }

        let mut tint = false;
        if let Some((p, w, h)) = planes(file, 1) {
            // stored BGRA, like the existing channel 1 export
            let buf = (0..p[0].len()).flat_map(|i| [p[2][i] as u8, p[1][i] as u8, p[0][i] as u8, 255]).collect();
            save_png(&self.dir.join(format!("{}_tint.png", stem)), buf, w, h)?;
            tint = true;
        }

        self.cells.push(json!({
            "x": x, "z": z, "stem": stem, "grid_w": width, "grid_h": height,
            "ids": ids, "byte_totals": totals, "splats": splats, "tint": tint,
        }));
        Ok(())
    }

    /// Writes the JSON and the Blender script. `lut_csv` and `texture_dir` come from `--terrain-textures`.
    pub fn finish(mut self, lut_csv: &Path, texture_dir: &Path) -> Result<(), String> {
        if self.cells.is_empty() {
            return Ok(());
        }
        let pick = if self.stray[1] < self.stray[0] { 1 } else { 0 };
        let (order, map) = ORDERS[pick];
        if self.stray[0] == self.stray[1] {
            eprintln!("\tWarning: splat byte order could not be determined (stray weight {} either way); assuming {}.", self.stray[0], order);
        } else {
            println!("Splat byte order: {} (stray weight rgba={}, bgra={})", order, self.stray[0], self.stray[1]);
        }
        self.cells.sort_by_key(|c| (c["z"].as_u64(), c["x"].as_u64()));
        let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()).to_string_lossy().replace('\\', "/");
        let doc = json!({
            "cell_size": TERRAIN_CELL_SIZE,
            "byte_of_slot": map,
            "lut_csv": abs(lut_csv),
            "texture_dir": abs(texture_dir),
            "cells": self.cells,
        });
        let write = |name: &str, text: &str| {
            fs::write(self.dir.join(name), text).map_err(|e| format!("failed to write {}: {}", name, e))
        };
        write("terrain_blend.json", &doc.to_string())?;
        write("build_terrain.py", &SCRIPT.replace("__DATA_DIR__", &abs(&self.dir)))?;

        // readable world images with texture legends (they replace the raw stitched 02..05 blend PNGs)
        let cells: Vec<Cell> = doc["cells"].as_array().into_iter().flatten().map(|c| Cell {
            x: c["x"].as_u64().unwrap_or(0) as u32,
            z: c["z"].as_u64().unwrap_or(0) as u32,
            stem: c["stem"].as_str().unwrap_or("").to_string(),
            ids: std::array::from_fn(|i| c["ids"][i].as_u64().unwrap_or(0) as u32),
            tint: c["tint"].as_bool().unwrap_or(false),
        }).collect();
        if let Some(world_dir) = self.dir.parent() {
            terrain_legend::write_terrain(world_dir, &self.dir, &cells, map, lut_csv, texture_dir)?;
        }
        println!("Saved blend data for {} cell(s) -> {}", doc["cells"].as_array().map_or(0, |a| a.len()), self.dir.display());
        Ok(())
    }
}

const SCRIPT: &str = r#"# Generated by land_export. Blender: Scripting tab -> Open -> Run Script.
import bpy, csv, json, os, sys
from array import array

DATA_DIR = r"__DATA_DIR__"
TILE_SCALE = 1.0      # texture repeat length = LUT 'scale' * TILE_SCALE game units (a guess, tune by eye)
UNIT_SCALE = 1.0      # keep equal to UNIT_SCALE in the scene script
TINT = 1.0            # strength of the channel 1 multiply, 0 = off
SATURATION = 1.3      # colour strength of the finished ground; 1 = the textures as stored
CONTRAST = 0.12       # extra contrast; 0 = none
NORMAL_STRENGTH = 2.0 # scales the slope of the normal maps; 1 = as stored, 0 = no normal maps
BLEND_SHARPNESS = 1.5 # >1 makes the dominant texture stand out where layers mix; 1 = the raw weights
STANDARD_VIEW = True  # Blender's default AgX view transform washes colours out; use 'Standard' instead
NORMAL_LAYOUT = None  # force 'RGB', 'AG' or 'RG' if the auto-detection printed in the console is wrong
FLIP_GREEN = True     # DirectX-style normal maps; set False if bumps look like dents
ONLY = None           # e.g. (10, 12, 20, 22) = x0, x1, z0, z1 inclusive; None = every cell

with open(os.path.join(DATA_DIR, 'terrain_blend.json')) as f:
    D = json.load(f)
LUT = {}
if os.path.isfile(D['lut_csv']):
    with open(D['lut_csv'], newline='') as f:
        LUT = {int(r['id']): r for r in csv.DictReader(f)}
else:
    print('WARNING: texture LUT not found, run --terrain-textures first:', D['lut_csv'])

def image(path, data=False):
    img = bpy.data.images.load(path, check_existing=True)
    # alpha in these files is data, never opacity; otherwise Blender darkens the colour where alpha is low
    img.alpha_mode = 'CHANNEL_PACKED'
    img.colorspace_settings.name = 'Non-Color' if data else 'sRGB'
    return img

_LAYOUT = {}
def normal_layout(img):
    """Which channels hold x and y: 'RGB', 'AG' (x in alpha), 'RG', or None if it does not look like a normal map."""
    if NORMAL_LAYOUT:
        return NORMAL_LAYOUT
    if img.name not in _LAYOUT:
        px = array('f', [0.0]) * len(img.pixels)
        img.pixels.foreach_get(px)
        step = 4 * max(1, len(px) // 4 // 20000)
        picks = range(0, len(px), step)
        r, g, b, a = (sum(px[i + k] for i in picks) / len(picks) for k in range(4))
        mid = lambda v: abs(v - 0.5) < 0.2
        alpha = [px[i + 3] for i in picks]
        alpha_varies = max(alpha) - min(alpha) > 0.15
        if mid(r) and mid(g) and b > 0.75:
            kind = 'RGB'
        elif mid(a) and mid(g) and (r > 0.8 or r < 0.05 or alpha_varies):
            kind = 'AG'
        elif mid(r) and mid(g):
            kind = 'RG'
        else:
            kind = None
        _LAYOUT[img.name] = kind
        print('normal map %s: layout %s (mean rgba %.2f %.2f %.2f %.2f)' % (img.name, kind, r, g, b, a))
    return _LAYOUT[img.name]

def material(cell):
    mat = bpy.data.materials.new('terrain_' + cell['stem'])
    mat.use_nodes = True
    nt = mat.node_tree
    N, link = nt.nodes.new, nt.links.new
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs['Roughness'].default_value = 0.9

    def tex(img, vector=None, extend='REPEAT'):
        n = N('ShaderNodeTexImage')
        n.image, n.extension = img, extend
        if vector:
            link(vector, n.inputs['Vector'])
        return n

    def math(op, a, b):
        n = N('ShaderNodeMath')
        n.operation = op
        for sock, v in zip(n.inputs, (a, b)):
            if isinstance(v, (int, float)):
                sock.default_value = v
            else:
                link(v, sock)
        return n.outputs[0]

    def vmath(op, a, b=None, scale=None):
        n = N('ShaderNodeVectorMath')
        n.operation = op
        link(a, n.inputs[0])
        if b:
            link(b, n.inputs[1])
        if scale is not None:
            if isinstance(scale, float):
                n.inputs['Scale'].default_value = scale
            else:
                link(scale, n.inputs['Scale'])
        return n.outputs['Vector']

    position = N('ShaderNodeNewGeometry').outputs['Position']  # world space, so tiling crosses cell edges
    stem = os.path.join(DATA_DIR, cell['stem'])
    colour, total, splats, normal = None, None, {}, None

    def split(socket):
        n = N('ShaderNodeSeparateColor')
        link(socket, n.inputs[0])
        return n.outputs

    def combine(x, y, z):
        n = N('ShaderNodeCombineXYZ')
        for sock, v in zip(n.inputs, (x, y, z)):
            if isinstance(v, (int, float)):
                sock.default_value = v
            else:
                link(v, sock)
        return n.outputs[0]
    for slot, tid in enumerate(cell['ids']):
        group, byte = slot // 4, D['byte_of_slot'][slot % 4]
        if tid == 0 or cell['byte_totals'][group * 4 + byte] == 0:
            continue
        if group not in splats:
            t = tex(image('%s_splat%d.png' % (stem, group), data=True), extend='EXTEND')
            sep = N('ShaderNodeSeparateColor')
            link(t.outputs['Color'], sep.inputs[0])
            splats[group] = [sep.outputs[0], sep.outputs[1], sep.outputs[2], t.outputs['Alpha']]
        weight = splats[group][byte]
        if BLEND_SHARPNESS != 1.0:
            weight = math('POWER', weight, BLEND_SHARPNESS)

        row = LUT.get(tid)
        path = os.path.join(D['texture_dir'], row['tex1_file']) if row and row['tex1_file'] else ''
        if os.path.isfile(path):
            tile = (float(row['scale']) or 1.0) * TILE_SCALE * UNIT_SCALE
            layer = tex(image(path), vmath('SCALE', position, scale=1.0 / tile)).outputs['Color']
        else:
            print('WARNING: no texture for id', tid, '(shown magenta)')
            rgb = N('ShaderNodeRGB')
            rgb.outputs[0].default_value = (1.0, 0.0, 1.0, 1.0)
            layer = rgb.outputs[0]

        if NORMAL_STRENGTH > 0:
            bump = combine(0.0, 0.0, 1.0)   # flat unless this layer has a usable normal map
            npath = os.path.join(D['texture_dir'], row['tex2_file']) if row and row.get('tex2_file') else ''
            if os.path.isfile(npath):
                nimg = image(npath, data=True)
                kind = normal_layout(nimg)
                if kind:
                    tile = (float(row['scale']) or 1.0) * TILE_SCALE * UNIT_SCALE
                    t = tex(nimg, vmath('SCALE', position, scale=1.0 / tile))
                    ch = split(t.outputs['Color'])
                    xs = t.outputs['Alpha'] if kind == 'AG' else ch[0]
                    x = math('SUBTRACT', math('MULTIPLY', xs, 2.0), 1.0)
                    y = math('SUBTRACT', math('MULTIPLY', ch[1], 2.0), 1.0)
                    if FLIP_GREEN:
                        y = math('MULTIPLY', y, -1.0)
                    zz = math('SUBTRACT', 1.0, math('ADD', math('MULTIPLY', x, x), math('MULTIPLY', y, y)))
                    bump = combine(math('MULTIPLY', x, NORMAL_STRENGTH), math('MULTIPLY', y, NORMAL_STRENGTH),
                                   math('SQRT', math('MAXIMUM', zz, 0.0), 0.0))
            bump = vmath('SCALE', bump, scale=weight)
            normal = bump if normal is None else vmath('ADD', normal, bump)

        part = vmath('SCALE', layer, scale=weight)
        colour = part if colour is None else vmath('ADD', colour, part)
        total = weight if total is None else math('ADD', total, weight)

    if colour is None:
        return mat
    # weights do not always add up to exactly 1, so normalise (the floor is tiny: sharpened weights can be small)
    colour = vmath('SCALE', colour, scale=math('DIVIDE', 1.0, math('MAXIMUM', total, 0.000001)))
    if cell['tint'] and TINT > 0:
        t = tex(image(stem + '_tint.png'), extend='EXTEND')
        mix = N('ShaderNodeMix')
        mix.data_type, mix.blend_type = 'RGBA', 'MULTIPLY'
        sockets = [s for s in mix.inputs if s.type == 'RGBA']
        mix.inputs[0].default_value = TINT
        link(colour, sockets[0])
        link(t.outputs['Color'], sockets[1])
        colour = next(s for s in mix.outputs if s.type == 'RGBA')
    if SATURATION != 1.0:
        hsv = N('ShaderNodeHueSaturation')
        hsv.inputs['Saturation'].default_value = SATURATION
        link(colour, hsv.inputs['Color'])
        colour = hsv.outputs['Color']
    if CONTRAST != 0.0:
        bc = N('ShaderNodeBrightContrast')
        bc.inputs['Contrast'].default_value = CONTRAST
        link(colour, bc.inputs['Color'])
        colour = bc.outputs['Color']
    link(colour, bsdf.inputs['Base Color'])

    if normal is not None:
        unit = vmath('NORMALIZE', normal)
        half = combine(0.5, 0.5, 0.5)
        nm = N('ShaderNodeNormalMap')
        nm.uv_map = 'cell'   # its tangents run along +X / +Y, the same directions as the world-space tiling
        nm.inputs['Strength'].default_value = 1.0   # NORMAL_STRENGTH is already in the x/y slopes
        link(vmath('ADD', vmath('SCALE', unit, scale=0.5), half), nm.inputs['Color'])
        link(nm.outputs['Normal'], bsdf.inputs['Normal'])
    return mat

if STANDARD_VIEW:
    bpy.context.scene.view_settings.view_transform = 'Standard'
collection = bpy.data.collections.new('terrain_blend')
bpy.context.scene.collection.children.link(collection)
size = D['cell_size']
for cell in D['cells']:
    x, z, w, h = cell['x'], cell['z'], cell['grid_w'], cell['grid_h']
    if ONLY and not (ONLY[0] <= x <= ONLY[1] and ONLY[2] <= z <= ONLY[3]):
        continue
    heights = array('f')
    with open(os.path.join(DATA_DIR, cell['stem'] + '_height.f32'), 'rb') as f:
        heights.frombytes(f.read())
    if sys.byteorder != 'little':
        heights.byteswap()
    # game (x, y, z) -> Blender (x, -z, y), the same convention as the scene script
    verts = [((x + c / (w - 1)) * size * UNIT_SCALE, -(z + r / (h - 1)) * size * UNIT_SCALE, heights[r * w + c] * UNIT_SCALE)
             for r in range(h) for c in range(w)]
    faces = [(r * w + c, (r + 1) * w + c, (r + 1) * w + c + 1, r * w + c + 1)
             for r in range(h - 1) for c in range(w - 1)]
    mesh = bpy.data.meshes.new('terrain_' + cell['stem'])
    mesh.from_pydata(verts, [], faces)
    uv = mesh.uv_layers.new(name='cell')
    for loop in mesh.loops:
        r, c = divmod(loop.vertex_index, w)
        uv.data[loop.index].uv = (c / (w - 1), 1.0 - r / (h - 1))  # v = 1 is image row 0 (lowest z)
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.materials.append(material(cell))
    collection.objects.link(bpy.data.objects.new(mesh.name, mesh))
print('terrain_blend: built %d cell(s)' % len(collection.objects))
"#;