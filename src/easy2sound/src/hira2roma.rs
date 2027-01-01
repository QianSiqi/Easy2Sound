use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub fn to_hiragana(c: char) -> char {
    let code = c as u32;
    if (0x30A1..=0x30F6).contains(&code) {
        char::from_u32(code - 0x60).unwrap_or(c)
    } else {
        c
    }
}

pub struct RomaDict {
    pub mapping: HashMap<String, String>,
    pub sorted_keys: Vec<String>,
}

impl RomaDict {
    pub fn new() -> Self {
        Self {
            mapping: HashMap::new(),
            sorted_keys: Vec::new(),
        }
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut mapping = HashMap::new();

        for line_res in reader.lines() {
            let mut line = line_res?;
            if line.starts_with('\u{feff}') {
                line.remove(0);
            }
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some((k, v)) = line.split_once(',') {
                let k = k.trim();
                let v = v.trim();
                if !k.is_empty() && !v.is_empty() {
                    mapping.insert(k.to_string(), v.to_string());
                }
            }
        }

        // Add katakana fallbacks
        let orig: Vec<(String, String)> = mapping.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        for (k, v) in orig {
            let norm_k: String = k.chars().map(to_hiragana).collect();
            mapping.entry(norm_k).or_insert(v);
        }

        let mut sorted_keys: Vec<String> = mapping.keys().cloned().collect();
        sorted_keys.sort_by(|a, b| b.len().cmp(&a.len()));

        Ok(Self { mapping, sorted_keys })
    }

    pub fn hira2roma(&self, text: &str) -> (String, Vec<char>) {
        let mut result = String::new();
        let mut unknown = Vec::new();
        let norm_chars: Vec<char> = text.chars().map(to_hiragana).collect();
        let orig_chars: Vec<char> = text.chars().collect();
        let len = orig_chars.len();
        let mut i = 0;

        while i < len {
            let sub_orig: String = orig_chars[i..].iter().collect();
            let sub_norm: String = norm_chars[i..].iter().collect();

            // Match exact or normalized
            let mut matched_key = None;
            for k in &self.sorted_keys {
                if sub_orig.starts_with(k) {
                    matched_key = Some(k.clone());
                    break;
                }
            }

            // Small tsu handling
            if matched_key.is_none() && norm_chars[i] == 'っ' {
                // Check if compound mapping exists
                for k in &self.sorted_keys {
                    if k.len() > 1 && sub_norm.starts_with(k) {
                        matched_key = Some(k.clone());
                        break;
                    }
                }
                if matched_key.is_none() && i + 1 < len {
                    let next_norm: String = norm_chars[i + 1..].iter().collect();
                    let mut next_k = None;
                    for k in &self.sorted_keys {
                        if next_norm.starts_with(k) {
                            next_k = Some(k);
                            break;
                        }
                    }
                    if let Some(nk) = next_k {
                        if let Some(target) = self.mapping.get(nk) {
                            let t_lower = target.trim_end_matches('_').to_lowercase();
                            if t_lower.starts_with("ch") || t_lower.starts_with("ts") {
                                result.push('t');
                                i += 1;
                                continue;
                            } else if t_lower.starts_with("sh") {
                                result.push('s');
                                i += 1;
                                continue;
                            } else if let Some(first_c) = t_lower.chars().next() {
                                if !"aiueon".contains(first_c) {
                                    result.push(first_c);
                                    i += 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            if matched_key.is_none() {
                for k in &self.sorted_keys {
                    if sub_norm.starts_with(k) {
                        matched_key = Some(k.clone());
                        break;
                    }
                }
            }

            if let Some(k) = matched_key {
                if let Some(roma) = self.mapping.get(&k) {
                    result.push_str(roma);
                }
                i += k.chars().count();
                continue;
            }

            let c = orig_chars[i];
            let code = c as u32;
            if (0x3040..=0x30FF).contains(&code) || (0x31F0..=0x31FF).contains(&code) {
                unknown.push(c);
            }
            result.push(c);
            i += 1;
        }

        (result, unknown)
    }
}

pub fn convert_oto_ini<P: AsRef<Path>>(
    oto_path: P,
    out_path: P,
    dict: &RomaDict,
) -> std::io::Result<usize> {
    let bytes = std::fs::read(oto_path.as_ref())?;
    let (decoded, _, _) = encoding_rs::SHIFT_JIS.decode(&bytes);

    let mut out_lines = Vec::new();
    let mut converted_count = 0;

    for line in decoded.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some((wav, rest)) = line.split_once('=') {
            if let Some((alias, params)) = rest.split_once(',') {
                let (roma_alias, _) = dict.hira2roma(alias);
                if roma_alias != alias {
                    converted_count += 1;
                }
                out_lines.push(format!("{}={},{}", wav, roma_alias, params));
            } else {
                out_lines.push(line.to_string());
            }
        } else {
            out_lines.push(line.to_string());
        }
    }

    let joined = out_lines.join("\r\n");
    let (encoded_bytes, _, _) = encoding_rs::SHIFT_JIS.encode(&joined);
    std::fs::write(out_path.as_ref(), encoded_bytes)?;

    Ok(converted_count)
}
