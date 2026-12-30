use std::{collections::{HashMap, HashSet}, io::{self, Write}, path::Path};

const HEADER_LEN: usize = 16;
const ENTRY_HEADER_LEN: usize = 32;

pub struct ModelRecord {
    pub row_id: u32,
    pub value_a: u32,
    pub value_b: u32,
    /// Payload +29. Meaning unconfirmed (901 on Harbingers candles).
    pub type_code: u32,
    /// Payload +33. Fixture id (row key in table 0x42, see light_lut.rs); 0 = none.
    pub fixture_id: u32,
}

pub fn be32(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..o + 4).map(|s| u32::from_be_bytes(s.try_into().unwrap()))
}

pub fn parse(data: &[u8]) -> io::Result<Vec<ModelRecord>> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());

    if data.len() < HEADER_LEN || data[0..4] != [0xFA, 0xFA, 0xEB, 0xEB] {
        return Err(bad("bad magic"));
    }
    let count = be32(&data, 8).ok_or_else(|| bad("short header"))? as usize;

    let mut out = Vec::with_capacity(count);
    let mut pos = HEADER_LEN;
    for _ in 0..count {
        if data.get(pos..pos + 4) != Some(b"####") {
            return Err(bad(&format!("missing #### separator at 0x{:x}", pos)));
        }
        let size = be32(&data, pos + 8).ok_or_else(|| bad("short entry"))? as usize;
        let len = ENTRY_HEADER_LEN + size;
        out.push(ModelRecord {
            row_id: be32(&data, pos + 20).ok_or_else(|| bad("short entry"))?,
            value_a: be32(&data, pos + 57).ok_or_else(|| bad("short entry"))?,
            value_b: be32(&data, pos + len - 8).ok_or_else(|| bad("short entry"))?,
            type_code: be32(&data, pos + 61).ok_or_else(|| bad("short entry"))?,
            fixture_id: be32(&data, pos + 65).ok_or_else(|| bad("short entry"))?,
        });
        pos += len;
    }
    Ok(out)
}

pub const MODEL_NAME_GROUP: &str = "242841733";

/// An identifiable name for every row (row id -> name), in this order: the lang file name, the mesh name in the
/// model's .gr2, the model's file name in the archive, and last `model_<FileIndex>`.
/// `mesh_names` is only asked for the models of rows without a lang name.
pub fn display_names(
    records: &[ModelRecord],
    lang: &HashMap<u32, String>,
    mesh_names: &dyn Fn(&[u32]) -> HashMap<u32, String>,
    file_name: &dyn Fn(u32) -> Option<String>,
) -> HashMap<u32, String> {
    let lang_name = |r: &ModelRecord| lang.get(&r.value_b).filter(|n| !n.trim().is_empty());
    let mut blank: Vec<u32> = records.iter().filter(|r| lang_name(r).is_none() && r.value_a != 0).map(|r| r.value_a).collect();
    blank.sort_unstable();
    blank.dedup();
    let meshes = if blank.is_empty() { HashMap::new() } else { mesh_names(&blank) };

    let mut from = [0usize; 3]; // mesh, file, id only
    let mut ids_only = HashSet::new();
    let out = records
        .iter()
        .map(|r| {
            let name = if let Some(n) = lang_name(r) {
                n.clone()
            } else if let Some(n) = meshes.get(&r.value_a) {
                from[0] += 1;
                n.clone()
            } else if let Some(n) = file_name(r.value_a) {
                from[1] += 1;
                n
            } else {
                from[2] += 1;
                ids_only.insert(r.value_a);
                format!("model_{:08}", r.value_a)
            };
            (r.row_id, name)
        })
        .collect();
    if from.iter().any(|&n| n > 0) {
        println!(
            "Models without a lang name: {} row(s) named from the mesh, {} from the file name, {} by id only ({} model(s)).",
            from[0], from[1], from[2], ids_only.len()
        );
    }
    out
}

/// `names` is row id -> name, from `display_names`.
pub fn parse_and_write(
    data: &[u8],
    names: &HashMap<u32, String>,
    out_path: &Path,
) -> io::Result<usize> {
    let records = parse(data)?;

    let mut f = io::BufWriter::new(std::fs::File::create(out_path)?);
    writeln!(
        f,
        "furniture_id,model_id,lang_file_id,name,type_code,fixture_id"
    )?;
    for r in &records {
        let name = names.get(&r.row_id).map(String::as_str).unwrap_or("").replace('"', "\"\"");
        writeln!(
            f,
            "{},{:08},{:08},\"{}\",{},{}",
            r.row_id, r.value_a, r.value_b, name, r.type_code, r.fixture_id
        )?;
    }
    f.flush()?;
    Ok(records.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unnamed_models_get_an_identifiable_name() {
        let rec = |row_id, value_a, value_b| ModelRecord { row_id, value_a, value_b, type_code: 0, fixture_id: 0 };
        let records = [rec(1, 10, 100), rec(2, 20, 0), rec(3, 30, 101), rec(4, 40, 0)];
        let lang = HashMap::from([(100, "Lantern".to_string()), (101, " ".to_string())]);
        let meshes = |ids: &[u32]| {
            assert_eq!(ids, [20, 30, 40]);
            HashMap::from([(20, "LIG_Lamp".to_string())])
        };
        let names = display_names(&records, &lang, &meshes, &|fi| (fi == 30).then(|| "post".to_string()));
        assert_eq!([&names[&1], &names[&2], &names[&3], &names[&4]], ["Lantern", "LIG_Lamp", "post", "model_00000040"]);
    }
}
