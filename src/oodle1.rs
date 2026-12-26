// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was not
// distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Rust port of the Oodle-1 decompressor in https://github.com/arves100/opengr2 (libopengrn/oodle1.c), which is itself
// derived from https://github.com/Arbos/nwn2mdk (gr2_decompress.cpp).

//! Granny section compression type 2: an adaptive arithmetic coder over LZ77. Each section is three 12-byte parameter
//! blocks followed by one bit stream; block `i` applies up to `stop0`, `stop1` and the section's full size.
//! [`expand_gr2`] rewrites a compressed `.gr2` into an uncompressed one so the ordinary reader can use it.

use std::borrow::Cow;

const COMPRESSION_OODLE1: u32 = 2;
const MAX_SECTION: usize = 256 << 20;

type R<T> = Result<T, &'static str>;

struct Decoder<'a> {
    stream: &'a [u8],
    pos: usize,
    numer: u32,
    denom: u32,
    next_denom: u32,
}

impl<'a> Decoder<'a> {
    fn byte(&self, i: usize) -> u32 {
        // the coder looks a little past the last byte
        self.stream.get(i).copied().unwrap_or(0) as u32
    }

    fn new(stream: &'a [u8]) -> Decoder<'a> {
        let mut d = Decoder { stream, pos: 0, numer: 0, denom: 0x80, next_denom: 0 };
        d.numer = d.byte(0) >> 1;
        d
    }

    fn decode(&mut self, max: u32) -> R<u32> {
        while self.denom <= 0x80_0000 {
            if self.denom == 0 || self.pos > self.stream.len() + 8 {
                return Err("bit stream exhausted");
            }
            self.denom <<= 8;
            self.numer = (self.numer << 8) | ((self.byte(self.pos) << 7) & 0x80) | ((self.byte(self.pos + 1) >> 1) & 0x7F);
            self.pos += 1;
        }
        self.next_denom = self.denom.checked_div(max).filter(|&n| n != 0).ok_or("bad symbol range")?;
        Ok((self.numer / self.next_denom).min(max - 1))
    }

    fn commit(&mut self, max: u32, val: u32, err: u32) {
        let used = self.next_denom.wrapping_mul(val);
        self.numer = self.numer.wrapping_sub(used);
        self.denom = if val + err < max { self.next_denom.wrapping_mul(err) } else { self.denom.wrapping_sub(used) };
    }

    fn decode_commit(&mut self, max: u32) -> R<u32> {
        let v = self.decode(max)?;
        self.commit(max, v, 1);
        Ok(v)
    }
}

/// Adaptive frequency table of the values seen so far; slot 0 means "a value not in the table".
#[derive(Clone)]
struct Window {
    count_cap: usize,
    ranges: Vec<u16>,
    values: Vec<u16>,
    weights: Vec<u16>,
    total: u16,
    increase: u16,
    increase_cap: u16,
    range_rebuild: u16,
    weight_rebuild: u16,
}

/// A decoded value, or the slot the caller has to fill with a freshly read one.
enum Symbol {
    Known(u32),
    New(usize),
}

impl Window {
    fn new(max_value: u32, count_cap: u32) -> Window {
        let weight_rebuild = max_value.saturating_mul(32).min(15160).max(256) as u16;
        let increase_cap =
            if max_value > 64 { max_value.saturating_mul(2).min(weight_rebuild as u32 / 2 - 32) as u16 } else { 128 };
        Window {
            count_cap: count_cap as usize + 1,
            ranges: vec![0, 0x4000],
            values: vec![0],
            weights: vec![4],
            total: 4,
            increase: 4,
            increase_cap,
            range_rebuild: 8,
            weight_rebuild,
        }
    }

    fn rebuild_ranges(&mut self) -> R<()> {
        let per_weight = (0x20000u32.checked_div(self.total as u32).ok_or("empty window")?) as u16 as u32;
        let mut start = 0u16;
        self.ranges.clear();
        for &w in &self.weights {
            self.ranges.push(start);
            start = start.wrapping_add((w as u32 * per_weight / 8) as u16);
        }
        self.ranges.push(0x4000);
        if self.increase > self.increase_cap / 2 {
            self.range_rebuild = self.total.wrapping_add(self.increase_cap);
        } else {
            self.increase *= 2;
            self.range_rebuild = self.total.wrapping_add(self.increase);
        }
        Ok(())
    }

    fn rebuild_weights(&mut self) {
        let mut total = 0u16;
        for w in &mut self.weights {
            *w /= 2;
            total = total.wrapping_add(*w);
        }
        self.total = total;
        // drop values whose weight reached zero, filling each hole from the end
        let mut i = 1;
        while i < self.weights.len() {
            while i < self.weights.len() && self.weights[i] == 0 {
                self.weights.swap_remove(i);
                self.values.swap_remove(i);
            }
            i += 1;
        }
        // the (first) heaviest value goes last
        let (mut best, mut at) = (0u16, 1usize);
        for (i, &w) in self.weights.iter().enumerate().skip(1) {
            if w > best {
                best = w;
                at = i;
            }
        }
        if at < self.weights.len() {
            let last = self.weights.len() - 1;
            self.weights.swap(at, last);
            self.values.swap(at, last);
        }
        if self.weights.len() < self.count_cap && self.weights[0] == 0 {
            self.weights[0] = 1;
            self.total = self.total.wrapping_add(1);
        }
    }

    fn next(&mut self, d: &mut Decoder) -> R<Symbol> {
        if self.total >= self.range_rebuild {
            if self.range_rebuild >= self.weight_rebuild {
                self.rebuild_weights();
            }
            self.rebuild_ranges()?;
        }
        let v = d.decode(0x4000)?;
        let above = self.ranges.iter().position(|&r| r as u32 > v).unwrap_or(self.ranges.len() - 1);
        let index = above.checked_sub(1).ok_or("bad range table")?;
        let (lo, hi) = (self.ranges[index] as u32, self.ranges[index + 1] as u32);
        d.commit(0x4000, lo, hi.wrapping_sub(lo));
        *self.weights.get_mut(index).ok_or("bad symbol")? += 1;
        self.total = self.total.wrapping_add(1);
        if index > 0 {
            return Ok(Symbol::Known(self.values[index] as u32));
        }
        // either a value added since the ranges were last built, or a brand new one
        if self.weights.len() >= self.ranges.len() && d.decode_commit(2)? == 1 {
            let extra = (self.weights.len() - self.ranges.len() + 1) as u32;
            let index = self.ranges.len() + d.decode_commit(extra)? as usize - 1;
            *self.weights.get_mut(index).ok_or("bad symbol")? += 2;
            self.total = self.total.wrapping_add(2);
            return Ok(Symbol::Known(self.values[index] as u32));
        }
        self.values.push(0);
        self.weights.push(2);
        self.total = self.total.wrapping_add(2);
        if self.weights.len() == self.count_cap {
            self.total = self.total.wrapping_sub(self.weights[0]);
            self.weights[0] = 0;
        }
        Ok(Symbol::New(self.values.len() - 1))
    }

    /// The next value; one not seen before is read as a number below `max`.
    fn value(&mut self, d: &mut Decoder, max: u32) -> R<u32> {
        Ok(match self.next(d)? {
            Symbol::Known(v) => v,
            Symbol::New(slot) => {
                let v = d.decode_commit(max)?;
                self.values[slot] = v as u16;
                v
            }
        })
    }
}

struct Dictionary {
    decoded_size: u32,
    backref_size: u32,
    decoded_value_max: u32,
    backref_value_max: u32,
    lowbit_value_max: u32,
    low: Window,
    high: Window,
    /// one per high value, made on first use
    mid: Vec<Option<Window>>,
    mid_max: u32,
    literals: [Window; 4],
    sizes: Vec<Window>,
}

impl Dictionary {
    fn new(p: &[u8]) -> Dictionary {
        let a = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        let b = u32::from_le_bytes([p[4], p[5], p[6], p[7]]);
        let (decoded_value_max, backref_value_max) = (a & 0x1FF, a >> 9);
        let (decoded_count, highbit_count) = (b & 0x1FF, b >> 19);
        let counts = [p[8] as u32, p[9] as u32, p[10] as u32, p[11] as u32];
        let lowbit_value_max = (backref_value_max + 1).min(4);
        let mid_max = (backref_value_max / 4 + 1).min(256);
        let highbit_value_max = backref_value_max / 1024 + 1;
        let literal = Window::new(decoded_value_max.saturating_sub(1), decoded_count);
        let mut sizes = Vec::with_capacity(65);
        for i in 0..4 {
            sizes.extend((0..16).map(|_| Window::new(64, counts[3 - i])));
        }
        sizes.push(Window::new(64, counts[0]));
        Dictionary {
            decoded_size: 0,
            backref_size: 0,
            decoded_value_max,
            backref_value_max,
            lowbit_value_max,
            low: Window::new(lowbit_value_max - 1, lowbit_value_max),
            high: Window::new(highbit_value_max - 1, highbit_count + 1),
            mid: vec![None; highbit_value_max as usize],
            mid_max,
            literals: [literal.clone(), literal.clone(), literal.clone(), literal],
            sizes,
        }
    }

    /// One literal byte or one back reference at `out[pos..]`; returns the bytes written.
    fn step(&mut self, d: &mut Decoder, out: &mut [u8], pos: usize) -> R<usize> {
        let size = self.sizes.get_mut(self.backref_size as usize).ok_or("bad length code")?.value(d, 65)?;
        self.backref_size = size;
        if size == 0 {
            let v = self.literals[pos % 4].value(d, self.decoded_value_max)?;
            out[pos] = v as u8;
            self.decoded_size += 1;
            return Ok(1);
        }
        let len = if size < 61 { size + 1 } else { *[128, 192, 256, 512].get(size as usize - 61).ok_or("bad length")? };
        let range = self.backref_value_max.min(self.decoded_size);
        let low = self.low.value(d, self.lowbit_value_max)?;
        let high = self.high.value(d, range / 1024 + 1)?;
        let mid_max = self.mid_max;
        let mid = self
            .mid
            .get_mut(high as usize)
            .ok_or("bad offset")?
            .get_or_insert_with(|| Window::new(mid_max - 1, mid_max))
            .value(d, (range / 4 + 1).min(256))?;
        let back = ((high as usize) << 10) + ((mid as usize) << 2) + low as usize + 1;
        let len = len as usize;
        if back > pos || len > out.len() - pos {
            return Err("back reference out of range");
        }
        for i in pos..pos + len {
            out[i] = out[i - back];
        }
        self.decoded_size += len as u32;
        Ok(len)
    }
}

pub fn decompress(data: &[u8], size: usize, stop0: usize, stop1: usize) -> Result<Vec<u8>, &'static str> {
    if size > MAX_SECTION || data.len() < 36 {
        return Err("bad section");
    }
    let mut out = vec![0u8; size];
    let mut decoder = Decoder::new(&data[36..]);
    let mut pos = 0;
    for (i, stop) in [stop0, stop1, size].into_iter().enumerate() {
        let mut dictionary = Dictionary::new(&data[i * 12..i * 12 + 12]);
        while pos < stop.min(size) {
            pos += dictionary.step(&mut decoder, &mut out, pos)?;
        }
    }
    Ok(out)
}

fn le32(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..o.checked_add(4)?).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn try_expand(blob: &[u8]) -> Option<Vec<u8>> {
    const BASE: usize = 32;
    if le32(blob, 20)? != 0 {
        return None;
    }
    let table = BASE + le32(blob, BASE + 12)? as usize;
    let count = le32(blob, BASE + 16)? as usize;
    if count > 64 {
        return None;
    }
    let mut out: Option<Vec<u8>> = None;
    for s in 0..count {
        let h = table + s * 44;
        let (kind, off, packed, size) = (le32(blob, h)?, le32(blob, h + 4)? as usize, le32(blob, h + 8)? as usize, le32(blob, h + 12)? as usize);
        if kind != COMPRESSION_OODLE1 || size == 0 {
            continue;
        }
        let (stop0, stop1) = (le32(blob, h + 20)? as usize, le32(blob, h + 24)? as usize);
        let data = blob.get(off..off.checked_add(packed)?)?;
        let plain = decompress(data, size, stop0, stop1).ok()?;
        // append the plain bytes and point the section header at them; fixup tables stay where they are
        let out = out.get_or_insert_with(|| blob.to_vec());
        let at = (out.len() + 3) & !3;
        out.resize(at, 0);
        out.extend_from_slice(&plain);
        for (field, v) in [(0, 0u32), (4, u32::try_from(at).ok()?), (8, size as u32)] {
            out[h + field..h + field + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// The same `.gr2` with Oodle-1 sections decompressed. Anything else (not a Granny file, nothing compressed, another
/// codec, damaged data) comes back unchanged.
pub fn expand_gr2(blob: &[u8]) -> Cow<'_, [u8]> {
    match try_expand(blob) {
        Some(v) => Cow::Owned(v),
        None => Cow::Borrowed(blob),
    }
}