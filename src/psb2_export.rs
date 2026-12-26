//! `--export-psb2`: write every particle effect in the archive to one folder.
//!
//! Output:
//!   <manifest index>.psb2   the decompressed file
//!   index.csv               one row per file: ids, name, and what `psb2::parse` found in it

use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::archive::Archive;
use crate::{manifest, psb2};

pub struct RunArgs<'a> {
    pub archive: &'a Archive,
    pub out_dir: &'a Path,
    /// Only say how much would be scanned.
    pub dry_run: bool,
}

fn csv(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

pub fn run(a: &RunArgs) -> Result<(), String> {
    // PSB2 files are only recognisable by their first bytes, so every readable entry has to be opened.
    let wanted: Vec<u32> = a.archive.entries().iter()
        .filter(|e| (e.archive_index as u32) < manifest::UNAVAILABLE_ARCHIVE_THRESHOLD)
        .map(|e| e.index)
        .collect();
    if a.dry_run {
        println!("Dry run: would scan {} entries for PSB2 files.", wanted.len());
        return Ok(());
    }

    fs::create_dir_all(a.out_dir).map_err(|e| format!("cannot create '{}': {}", a.out_dir.display(), e))?;
    let csv_path = a.out_dir.join("index.csv");
    let csv_err = |e: std::io::Error| format!("cannot write '{}': {}", csv_path.display(), e);
    let mut report = BufWriter::new(fs::File::create(&csv_path).map_err(csv_err)?);
    writeln!(report, "entry_index,file_index,unk1,size,name,status,emitters,assets").map_err(csv_err)?;

    println!("Scanning {} files for particle effects...", wanted.len());
    let (mut done, mut found, mut unparsed, mut unread, mut bytes) = (0usize, 0usize, 0usize, 0usize, 0u64);
    // the callback cannot return an error: keep the first one and report it afterwards
    let mut write_error: Option<String> = None;
    a.archive.read_each(&wanted, |e, data| {
        done += 1;
        if done % 10000 == 0 {
            println!("  {} / {} files, {} particle effects so far", done, wanted.len(), found);
        }
        let Ok(b) = data else {
            unread += 1;
            return;
        };
        if write_error.is_some() || !b.starts_with(b"PSB2") {
            return;
        }
        let file = a.out_dir.join(format!("{}.psb2", e.index));
        if let Err(err) = fs::write(&file, &b) {
            write_error = Some(format!("cannot write '{}': {}", file.display(), err));
            return;
        }
        found += 1;
        bytes += b.len() as u64;

        let (status, emitters, assets) = match psb2::parse(&b) {
            Ok(list) => {
                let names: Vec<&str> = list.iter().map(|m| m.name.as_str()).collect();
                let mut assets: Vec<&str> = Vec::new();
                for p in list.iter().flat_map(|m| &m.assets) {
                    if !assets.contains(&p.as_str()) {
                        assets.push(p);
                    }
                }
                ("ok".to_string(), names.join(";"), assets.join(";"))
            }
            Err(err) => {
                unparsed += 1;
                (err, String::new(), String::new())
            }
        };
        let row = writeln!(report, "{},{},0x{:08X},{},{},{},{},{}",
            e.index, e.file_index, e.unknown1, b.len(), csv(a.archive.name(e).unwrap_or("")),
            csv(&status), csv(&emitters), csv(&assets));
        if let Err(err) = row {
            write_error = Some(csv_err(err));
        }
    });
    if let Some(e) = write_error {
        return Err(e);
    }
    report.flush().map_err(csv_err)?;

    println!("Wrote {} particle effects ({:.1} MB) -> {}", found, bytes as f64 / 1e6, a.out_dir.display());
    println!("{} of them did not parse; {} entries could not be read.", unparsed, unread);
    Ok(())
}