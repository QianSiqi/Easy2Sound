use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct OtoEntry {
    pub filename: String,
    pub alias: String,
    pub offset: f32,
    pub consonant: f32,
    pub cutoff: f32,
    pub preutterance: f32,
    pub overlap: f32,
}

pub fn parse_oto_ini<P: AsRef<Path>>(path: P) -> std::io::Result<HashMap<String, Vec<OtoEntry>>> {
    let bytes = std::fs::read(path)?;
    let (decoded, _, _) = encoding_rs::SHIFT_JIS.decode(&bytes);

    let mut groups: HashMap<String, Vec<OtoEntry>> = HashMap::new();
    for line in decoded.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some((filename, rest)) = line.split_once('=') {
            let parts: Vec<&str> = rest.split(',').collect();
            if parts.len() >= 6 {
                let alias = parts[0].to_string();
                let offset = parts[1].trim().parse().unwrap_or(0.0);
                let consonant = parts[2].trim().parse().unwrap_or(0.0);
                let cutoff = parts[3].trim().parse().unwrap_or(0.0);
                let preutterance = parts[4].trim().parse().unwrap_or(0.0);
                let overlap = parts[5].trim().parse().unwrap_or(0.0);

                groups.entry(filename.to_string()).or_default().push(OtoEntry {
                    filename: filename.to_string(),
                    alias,
                    offset,
                    consonant,
                    cutoff,
                    preutterance,
                    overlap,
                });
            }
        }
    }
    Ok(groups)
}

pub fn write_textgrid_file<P: AsRef<Path>>(
    path: P,
    intervals: &[(f32, f32, String)],
    total_duration: f32,
) -> std::io::Result<()> {
    let mut file = File::create(path)?;
    writeln!(file, "File type = \"ooTextFile\"")?;
    writeln!(file, "Object class = \"TextGrid\"\n")?;
    writeln!(file, "xmin = 0")?;
    writeln!(file, "xmax = {:.6}", total_duration)?;
    writeln!(file, "tiers? <exists>")?;
    writeln!(file, "size = 1")?;
    writeln!(file, "item []:")?;
    writeln!(file, "    item [1]:")?;
    writeln!(file, "        class = \"IntervalTier\"")?;
    writeln!(file, "        name = \"phones\"")?;
    writeln!(file, "        xmin = 0")?;
    writeln!(file, "        xmax = {:.6}", total_duration)?;
    writeln!(file, "        intervals: size = {}", intervals.len())?;

    for (i, (x0, x1, text)) in intervals.iter().enumerate() {
        writeln!(file, "        intervals [{}]:", i + 1)?;
        writeln!(file, "            xmin = {:.6}", x0)?;
        writeln!(file, "            xmax = {:.6}", x1)?;
        writeln!(file, "            text = \"{}\"", text)?;
    }
    Ok(())
}

pub fn make_lab_for_dir<P: AsRef<Path>>(file_dir: P, output_dir: P) -> std::io::Result<usize> {
    std::fs::create_dir_all(output_dir.as_ref())?;
    let mut count = 0;
    for entry in std::fs::read_dir(file_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                let phonemes: Vec<&str> = stem.split('_').collect();
                let lab_path = output_dir.as_ref().join(format!("{}.lab", stem));
                let mut f = File::create(lab_path)?;
                write!(f, "{}", phonemes.join(" "))?;
                count += 1;
            }
        }
    }
    Ok(count)
}
