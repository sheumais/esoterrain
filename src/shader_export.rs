//! `--shader-export`: the game's shader sources, after "ESO Shader Extraction.py" from eso-shader-tools
//! (MIT, (c) 2022 Tim), read straight from the archive instead of through EsoExtractData.
//!
//! Exported: every `.fxh` and `.hlsl` file (the GLSL folder is left out), `MaterialDefinitions.xml` and
//! `ZoShaderTechniques.xml`, with the leading `shaders/` folder removed, plus `index.csv`.
//!
//! The manifest's names are not in the original capitalisation. It is taken back from the places that spell it:
//! the `<ShaderName value="...">` entries of MaterialDefinitions.xml and the `#include` lines of the sources.
//!
//! Shaders are in the client manifest (`game.mnf`), so pass it with `--mnf`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use crate::archive::Archive;
use crate::mnf_diff::safe_file_name;

const XML_FILES: [&str; 2] = ["MaterialDefinitions.xml", "ZoShaderTechniques.xml"];
/// Included by the sources but only shipped with the console toolchain.
const EXTERNAL_INCLUDES: [&str; 1] = ["hlsl_to_pssl.h"];

pub struct RunArgs<'a> {
    pub archive: &'a Archive,
    pub out_dir: &'a Path,
    /// List what would be written; nothing is read.
    pub dry_run: bool,
}

/// The output path (folders, then file name) of a manifest name, or `None` if it is not wanted.
fn wanted_path(name: &str) -> Option<Vec<String>> {
    let mut parts: Vec<&str> = name.split(['/', '\\']).filter(|p| !p.is_empty() && *p != ".").collect();
    let file = parts.last()?.to_ascii_lowercase();
    let source = file.ends_with(".fxh") || file.ends_with(".hlsl");
    if !source && !XML_FILES.iter().any(|x| x.eq_ignore_ascii_case(&file)) {
        return None;
    }
    if parts.iter().any(|p| p.eq_ignore_ascii_case("glsl") || *p == "..") {
        return None;
    }
    if parts.len() > 1 && parts[0].eq_ignore_ascii_case("shaders") {
        parts.remove(0);
    }
    Some(parts.iter().map(|p| safe_file_name(p)).collect())
}

/// Text of a source or XML file; the XML may be UTF-16.
fn text(bytes: &[u8]) -> String {
    let utf16 = |le: bool| {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| if le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) })
            .collect();
        String::from_utf16_lossy(&units)
    };
    match bytes {
        [0xFF, 0xFE, ..] => utf16(true),
        [0xFE, 0xFF, ..] => utf16(false),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

/// `value` of every `<ShaderName value="...">` element outside comments.
fn shader_names(xml: &str) -> Vec<String> {
    let mut plain = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(start) = rest.find("<!--") {
        plain.push_str(&rest[..start]);
        rest = rest[start..].find("-->").map_or("", |end| &rest[start + end + 3..]);
    }
    plain.push_str(rest);

    let mut out = Vec::new();
    for tag in plain.split("<ShaderName").skip(1) {
        if !tag.starts_with(char::is_whitespace) {
            continue;
        }
        let tag = tag.split('>').next().unwrap_or("");
        let Some(at) = tag.find("value") else { continue };
        let after = tag[at + 5..].trim_start();
        let Some(after) = after.strip_prefix('=') else { continue };
        let after = after.trim_start();
        let Some(quote) = after.chars().next().filter(|&c| c == '"' || c == '\'') else { continue };
        if let Some(value) = after[1..].split(quote).next().filter(|v| !v.is_empty()) {
            out.push(value.to_string());
        }
    }
    out
}

/// File names (without folders) named by the `#include` lines of one source file.
fn includes(source: &str) -> Vec<String> {
    source
        .lines()
        .filter_map(|line| {
            let rest = line.trim_start().strip_prefix('#')?.trim_start().strip_prefix("include")?.trim_start();
            let close = match rest.chars().next()? {
                '"' => '"',
                '<' => '>',
                _ => return None,
            };
            let path = rest[1..].split(close).next()?;
            path.rsplit(['/', '\\']).next().filter(|n| !n.is_empty()).map(str::to_string)
        })
        .collect()
}

/// lower-case file name -> original spelling. A ShaderName wins over `#include` lines, which vote among themselves.
fn original_names(files: &[(Vec<String>, Vec<u8>)]) -> HashMap<String, String> {
    let mut votes: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut listed = Vec::new();
    for (path, bytes) in files {
        let file = path.last().map_or("", String::as_str);
        if file.eq_ignore_ascii_case(XML_FILES[0]) {
            listed.extend(shader_names(&text(bytes)));
        } else if !file.to_ascii_lowercase().ends_with(".xml") {
            for name in includes(&text(bytes)) {
                *votes.entry(name.to_ascii_lowercase()).or_default().entry(name).or_insert(0) += 1;
            }
        }
    }
    let mut names: HashMap<String, String> = votes
        .into_iter()
        .filter_map(|(key, spellings)| Some((key, spellings.into_iter().max_by_key(|(_, n)| *n)?.0)))
        .collect();
    for shader in listed {
        let file = format!("{}.hlsl", safe_file_name(&shader));
        names.insert(file.to_ascii_lowercase(), file);
    }
    for xml in XML_FILES {
        names.insert(xml.to_ascii_lowercase(), xml.to_string());
    }
    names
}

fn csv(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

/// `stem~index.ext`, for a second file of the same name.
fn numbered(file: &str, index: u32) -> String {
    match file.rsplit_once('.') {
        Some((stem, ext)) => format!("{}~{}.{}", stem, index, ext),
        None => format!("{}~{}", file, index),
    }
}

pub fn run(a: &RunArgs) -> Result<(), String> {
    // entry index -> (output path, manifest name)
    let mut found: BTreeMap<u32, (Vec<String>, String)> = BTreeMap::new();
    for e in a.archive.entries() {
        let Some(name) = a.archive.name(e) else { continue };
        if let Some(path) = wanted_path(name) {
            found.insert(e.index, (path, name.to_string()));
        }
    }
    if found.is_empty() {
        return Err("No shader files found by name. Shaders are in the client manifest: pass --mnf <...>/game.mnf \
                    (its file names must load too, so check for a ZOSFT warning above)."
            .to_string());
    }
    println!("{} shader file(s) in the manifest.", found.len());
    if a.dry_run {
        for (path, _) in found.values() {
            println!("  {}", path.join("/"));
        }
        println!("Dry run: nothing read or written. Names are shown as the manifest spells them.");
        return Ok(());
    }

    let wanted: Vec<u32> = found.keys().copied().collect();
    let mut data: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    let mut failed = 0usize;
    a.archive.read_each(&wanted, |e, r| match r {
        Ok(bytes) => {
            data.insert(e.index, bytes);
        }
        Err(msg) => {
            eprintln!("Warning: {}", msg);
            failed += 1;
        }
    });
    if data.is_empty() {
        return Err("none of the shader files could be read (see the warnings above).".to_string());
    }

    let indexes: Vec<u32> = data.keys().copied().collect();
    let files: Vec<(Vec<String>, Vec<u8>)> =
        data.into_iter().map(|(i, bytes)| (found[&i].0.clone(), bytes)).collect();
    let names = original_names(&files);

    // Several entries can share one name. The last one gets the plain name; the others are kept
    // beside it only if their contents differ.
    let key = |path: &[String]| path.join("/").to_ascii_lowercase();
    let mut last: HashMap<String, usize> = HashMap::new();
    for (n, (path, _)) in files.iter().enumerate() {
        last.insert(key(path), n);
    }

    fs::create_dir_all(a.out_dir).map_err(|e| format!("cannot create '{}': {}", a.out_dir.display(), e))?;
    let mut report = String::from("file,mnf_index,bytes,manifest_name\n");
    // lower-case folder -> spelling used first, so one folder is not listed two ways
    let mut folders: HashMap<String, PathBuf> = HashMap::new();
    let (mut written, mut copies, mut versions, mut unrestored) = (0usize, 0usize, 0usize, 0usize);
    let mut present = BTreeSet::new();
    for (n, (path, bytes)) in files.iter().enumerate() {
        let index = indexes[n];
        let Some((file, dirs)) = path.split_last() else { continue };
        let restored = names.get(&file.to_ascii_lowercase());
        let mut name = restored.cloned().unwrap_or_else(|| file.clone());
        let keeper = last[&key(path)];
        if keeper != n {
            if files[keeper].1 == *bytes {
                copies += 1;
                continue;
            }
            name = numbered(&name, index);
            versions += 1;
        }
        unrestored += restored.is_none() as usize;
        present.insert(file.to_ascii_lowercase());

        let mut folder = a.out_dir.to_path_buf();
        let mut folder_key = String::new();
        for dir in dirs {
            folder_key.push('/');
            folder_key.push_str(&dir.to_ascii_lowercase());
            folder = folders.entry(folder_key.clone()).or_insert_with(|| folder.join(dir)).clone();
        }
        fs::create_dir_all(&folder).map_err(|e| format!("cannot create '{}': {}", folder.display(), e))?;
        let target = folder.join(&name);
        // Windows keeps the old capitalisation when a file is overwritten, so remove it first.
        let _ = fs::remove_file(&target);
        fs::write(&target, bytes).map_err(|e| format!("cannot write '{}': {}", target.display(), e))?;
        written += 1;
        let shown = target.strip_prefix(a.out_dir).unwrap_or(&target).to_string_lossy().replace('\\', "/");
        report.push_str(&format!("{},{},{},{}\n", csv(&shown), index, bytes.len(), csv(&found[&index].1)));
    }
    let report_path = a.out_dir.join("index.csv");
    fs::write(&report_path, report).map_err(|e| format!("cannot write '{}': {}", report_path.display(), e))?;

    println!("Wrote {} file(s) -> {}", written, a.out_dir.display());
    if copies + versions > 0 {
        println!("  repeated names: {} identical copy(ies) skipped, {} differing version(s) saved as <name>~<index>.", copies, versions);
    }
    if unrestored > 0 {
        println!("  {} file(s) are not named by any #include or ShaderName and keep the manifest's spelling.", unrestored);
    }
    let missing: Vec<&String> = names
        .iter()
        .filter(|(k, _)| !present.contains(*k) && !EXTERNAL_INCLUDES.contains(&k.as_str()))
        .map(|(_, v)| v)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if !missing.is_empty() {
        let shown: Vec<&str> = missing.iter().take(10).map(|s| s.as_str()).collect();
        println!("  {} referenced file(s) were not extracted, e.g. {}", missing.len(), shown.join(", "));
    }
    if failed > 0 {
        return Err(format!("{} shader file(s) could not be read.", failed));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_shader_sources_and_drops_glsl() {
        assert_eq!(wanted_path("/shaders/common/a.fxh"), Some(vec!["common".into(), "a.fxh".into()]));
        assert_eq!(wanted_path("shaders\\materialdefinitions.xml"), Some(vec!["materialdefinitions.xml".into()]));
        assert_eq!(wanted_path("shaders/glsl/a.hlsl"), None);
        assert_eq!(wanted_path("shaders/../a.hlsl"), None);
        assert_eq!(wanted_path("art/a.dds"), None);
    }

    #[test]
    fn restores_capitalisation() {
        let file = |name: &str, body: &str| (vec![name.to_string()], body.as_bytes().to_vec());
        let files = [
            file("materialdefinitions.xml", "<a><!-- <ShaderName value=\"Old\"/> --><ShaderName value=\"ZoRockPS\"><Flag/></ShaderName></a>"),
            file("zorockps.hlsl", "#include \"Common.fxh\"\n  # include <sub/Light.fxh>\n// #include \"COMMON.fxh\"\n"),
        ];
        let names = original_names(&files);
        assert_eq!(names["zorockps.hlsl"], "ZoRockPS.hlsl");
        assert_eq!(names["common.fxh"], "Common.fxh");
        assert_eq!(names["light.fxh"], "Light.fxh");
        assert_eq!(names["materialdefinitions.xml"], "MaterialDefinitions.xml");
        assert!(!names.contains_key("old.hlsl"));
    }
}