//! Havok binary tagfile (magic `1E 0D B0 CA CE FA 11 D0`), the older sibling of the `TAG0` container. Self-describing:
//! class definitions come before the objects that use them.
//!
//! Integers are variable-length: bit 0 of the first byte is the sign, bits 1..6 the low value bits, bit 7 "more";
//! following bytes add 7 bits each. Strings are [int length][bytes], or zero / negative to reuse an earlier string.
//! Tags: 1 file info, 2 class, 3 object, 4 referenced object, 7 end. An object starts with its class number and a
//! bit per member (parent classes first) saying which members follow. Arrays of structs are stored by column.
//! An object reference `n` means the n-th object, counting from 1.

const MAGIC: [u8; 8] = [0x1E, 0x0D, 0xB0, 0xCA, 0xCE, 0xFA, 0x11, 0xD0];
const MAX_DEPTH: u32 = 32;

#[derive(Debug, Clone)]
pub enum Value {
    Int(i64),
    Real(f32),
    Vector(Vec<f32>),
    Text(String),
    Ref(i64),
    Bytes(Vec<u8>),
    Array(Vec<Value>),
    Struct(Vec<(String, Value)>),
}

impl Value {
    pub fn get(&self, name: &str) -> Option<&Value> {
        match self {
            Value::Struct(m) => m.iter().find(|(n, _)| n == name).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn text(&self) -> Option<&str> {
        match self {
            Value::Text(s) => Some(s),
            _ => None,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Value::Array(a) => a.len(),
            Value::Bytes(b) => b.len(),
            _ => 0,
        }
    }
}

#[derive(Clone)]
struct Member {
    name: String,
    ty: u8,
    class: String,
    tuple: usize,
}

struct Class {
    name: String,
    parent: usize,
    members: Vec<Member>,
}

pub struct TagFile {
    pub sdk: String,
    /// (class name, members)
    pub objects: Vec<(String, Value)>,
}

pub fn is_tagfile(b: &[u8]) -> bool {
    b.starts_with(&MAGIC)
}

struct Reader<'a> {
    b: &'a [u8],
    o: usize,
    version: i64,
    strings: Vec<String>,
    /// class number 0 means "none"
    classes: Vec<Class>,
}

type R<T> = Result<T, String>;

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        let s = self.b.get(self.o..).and_then(|r| r.get(..n)).ok_or("unexpected end of tagfile")?;
        self.o += n;
        Ok(s)
    }

    fn int(&mut self) -> R<i64> {
        let mut byte = self.take(1)?[0];
        let negative = byte & 1 != 0;
        let mut v = ((byte >> 1) & 0x3F) as i64;
        let mut shift = 6;
        while byte & 0x80 != 0 {
            if shift > 55 {
                return Err("integer too long".into());
            }
            byte = self.take(1)?[0];
            v |= ((byte & 0x7F) as i64) << shift;
            shift += 7;
        }
        Ok(if negative { -v } else { v })
    }

    /// An element count. Nothing can have more elements than the file has bytes.
    fn count(&mut self) -> R<usize> {
        let n = self.int()?;
        usize::try_from(n).ok().filter(|&n| n <= self.b.len()).ok_or_else(|| format!("bad count {}", n))
    }

    fn string(&mut self) -> R<String> {
        let n = self.int()?;
        if n <= 0 {
            return self.strings.get(n.unsigned_abs() as usize).cloned().ok_or_else(|| "bad string reference".into());
        }
        let s = String::from_utf8_lossy(self.take(n as usize)?).into_owned();
        self.strings.push(s.clone());
        Ok(s)
    }

    fn floats(&mut self, n: usize) -> R<Value> {
        let raw = self.take(n * 4)?;
        Ok(Value::Vector(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()))
    }

    /// Members of a class, inherited ones first.
    fn members(&self, class: usize, depth: u32) -> R<Vec<Member>> {
        if depth > MAX_DEPTH {
            return Err("class chain too deep".into());
        }
        let c = self.classes.get(class).filter(|_| class != 0).ok_or("unknown class")?;
        let mut m = if c.parent != 0 { self.members(c.parent, depth + 1)? } else { Vec::new() };
        m.extend(c.members.iter().cloned());
        Ok(m)
    }

    fn class_members(&self, name: &str) -> R<Vec<Member>> {
        let i = self.classes.iter().position(|c| c.name == name).ok_or_else(|| format!("class '{}' not defined", name))?;
        self.members(i, 0)
    }

    fn present(&mut self, n: usize) -> R<Vec<bool>> {
        let raw = self.take((n + 7) / 8)?;
        Ok((0..n).map(|i| raw[i / 8] >> (i % 8) & 1 != 0).collect())
    }

    fn value(&mut self, m: &Member, depth: u32) -> R<Value> {
        if m.ty & 0x10 != 0 {
            let n = self.count()?;
            return self.array(m, n, depth);
        }
        if m.ty & 0x20 != 0 {
            return self.array(m, m.tuple, depth);
        }
        Ok(match m.ty {
            1 => Value::Int(self.take(1)?[0] as i64),
            2 => Value::Int(self.int()?),
            3 => {
                let r = self.take(4)?;
                Value::Real(f32::from_le_bytes([r[0], r[1], r[2], r[3]]))
            }
            4 => self.floats(4)?,
            5 => self.floats(8)?,
            6 => self.floats(12)?,
            7 => self.floats(16)?,
            8 => Value::Ref(self.int()?),
            9 => self.object(self.class_members(&m.class)?, depth + 1)?,
            10 => Value::Text(self.string()?),
            t => return Err(format!("unknown member type {}", t)),
        })
    }

    fn object(&mut self, members: Vec<Member>, depth: u32) -> R<Value> {
        if depth > MAX_DEPTH {
            return Err("structs nested too deep".into());
        }
        let present = self.present(members.len())?;
        let mut out = Vec::new();
        for (m, _) in members.iter().zip(present).filter(|(_, p)| *p) {
            out.push((m.name.clone(), self.value(m, depth)?));
        }
        Ok(Value::Struct(out))
    }

    fn array(&mut self, m: &Member, n: usize, depth: u32) -> R<Value> {
        if depth > MAX_DEPTH || n > self.b.len() {
            return Err("array too large or too deep".into());
        }
        let base = m.ty & 0x0F;
        let element = Member { ty: base, ..m.clone() };
        Ok(match base {
            1 => Value::Bytes(self.take(n)?.to_vec()),
            2 => {
                if self.version >= 3 {
                    self.int()?; // element width
                }
                Value::Array((0..n).map(|_| self.int().map(Value::Int)).collect::<R<_>>()?)
            }
            4 => {
                let width = if self.version >= 3 { self.count()? } else { 4 };
                if width > 16 {
                    return Err("bad vector width".into());
                }
                Value::Array((0..n).map(|_| self.floats(width)).collect::<R<_>>()?)
            }
            9 => {
                let members = self.class_members(&m.class)?;
                let present = self.present(members.len())?;
                let mut rows: Vec<Vec<(String, Value)>> = vec![Vec::new(); n];
                for (column, _) in members.iter().zip(present).filter(|(_, p)| *p) {
                    let values = match column.ty {
                        // ints, vectors and structs are one array per column, everything else one value per row
                        2 | 4 | 9 => match self.array(&Member { ty: column.ty | 0x10, ..column.clone() }, n, depth + 1)? {
                            Value::Array(a) => a,
                            _ => return Err("bad struct column".into()),
                        },
                        _ => (0..n).map(|_| self.value(column, depth + 1)).collect::<R<_>>()?,
                    };
                    for (row, v) in rows.iter_mut().zip(values) {
                        row.push((column.name.clone(), v));
                    }
                }
                Value::Array(rows.into_iter().map(Value::Struct).collect())
            }
            _ => Value::Array((0..n).map(|_| self.value(&element, depth + 1)).collect::<R<_>>()?),
        })
    }
}

pub fn parse(b: &[u8]) -> Result<TagFile, String> {
    if !is_tagfile(b) {
        return Err("not a Havok binary tagfile".into());
    }
    let none = Class { name: String::new(), parent: 0, members: Vec::new() };
    let mut r = Reader { b, o: 8, version: 0, strings: vec!["string".into(), String::new()], classes: vec![none] };
    let mut file = TagFile { sdk: String::new(), objects: Vec::new() };
    loop {
        match r.int()? {
            1 => {
                r.version = r.int()?;
                if r.version >= 4 {
                    file.sdk = r.string()?;
                }
            }
            2 => {
                let name = r.string()?;
                r.int()?; // class version
                let parent = r.count()?;
                // a parent is always defined first, which also rules out cycles
                if parent >= r.classes.len() {
                    return Err("class parent not defined yet".into());
                }
                let mut members = Vec::new();
                for _ in 0..r.count()? {
                    let name = r.string()?;
                    let ty = r.int()? as u8;
                    let tuple = if ty & 0x20 != 0 { r.count()? } else { 0 };
                    let class = if matches!(ty & 0x0F, 8 | 9) { r.string()? } else { String::new() };
                    members.push(Member { name, ty, class, tuple });
                }
                r.classes.push(Class { name, parent, members });
            }
            3 | 4 => {
                let class = r.count()?;
                let value = r.object(r.members(class, 0)?, 0)?;
                file.objects.push((r.classes[class].name.clone(), value));
            }
            7 => return Ok(file),
            t => return Err(format!("unsupported tag {}", t)),
        }
    }
}