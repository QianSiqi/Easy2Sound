use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const SHORT_NOTE_MAX_FRAMES: usize = 12;
pub const SHORT_NOTE_MIN_VOWEL_RATIO: f32 = 0.50;

pub fn phone_class(phone: &str) -> &'static str {
    match phone {
        "yue:a" | "yue:aa" | "yue:e" | "yue:eo" | "yue:i" | "yue:o"
        | "yue:oe" | "yue:u" | "yue:yu" | "en:AA" | "en:AE" | "en:AH"
        | "en:AO" | "en:EH" | "en:ER" | "en:IH" | "en:IY" | "en:UH"
        | "en:UW" | "en:AW" | "en:AY" | "en:EY" | "en:OW" | "en:OY" => "vowel",
        "en:L" | "en:R" | "yue:l" => "liquid",
        "en:NG" | "yue:ng" => "nasal",
        "en:TH" | "en:DH" | "en:ZH" => "fricative",
        "yue:gw" | "yue:kw" => "stop",
        "" | "<sil>" | "sil" | "sp" | "pau" | "SP" | "AP" | "EP" => "silence",
        // Romaji + X-SAMPA vowels
        "a" | "i" | "u" | "e" | "o"
        | "a:" | "A" | "A:" | "E" | "E:" | "I" | "i:" | "O" | "O:" | "U" | "u:"
        | "M" | "V" | "{" | "@" | "@`" | "3`" | "6" | "7" | "8" | "9:" | "y" | "y:"
        | "z=" | "z`=" => "vowel",
        "N\\" | "m=" => "syllabic_nasal",
        "p" | "b" | "t" | "d" | "k" | "g" | "py" | "by" | "ty" | "dy" | "ky" | "gy"
        | "p_h" | "t_h" | "k_h" | "k_w" | "k_w_h" | "p_}" | "t_}" | "k_}" | "cl" | "?" => "stop",
        "ts" | "ch" | "j" | "ts_h" | "ts\\" | "ts\\_h" | "ts`" | "ts`_h" | "tS" | "dZ" | "dz\\" => "affricate",
        "f" | "h" | "hy" | "s" | "sh" | "v" | "z"
        | "x" | "s\\" | "s`" | "z`" | "S" | "Z" | "T" | "D" | "p\\" | "C" => "fricative",
        "m" | "my" | "n" | "ny" | "N" => "nasal",
        "r" | "ry" | "l" | "4" | "r\\" => "liquid",
        "w" | "H" => "glide",
        _ => "other",
    }
}

pub fn is_unvoiced(phone: &str) -> bool {
    matches!(
        phone,
        "en:TH" | "yue:kw" | "p" | "t" | "k" | "py" | "ty" | "ky" | "ts" | "ch" | "f" | "h" | "hy" | "s" | "sh"
        | "p_h" | "t_h" | "k_h" | "k_w" | "k_w_h" | "p_}" | "t_}" | "k_}" | "cl" | "?"
        | "ts_h" | "ts\\" | "ts\\_h" | "ts`" | "ts`_h" | "tS"
        | "x" | "s\\" | "s`" | "S" | "T" | "p\\" | "C"
    )
}

pub fn is_silence(phone: &str) -> bool {
    matches!(phone, "" | "<sil>" | "sil" | "sp" | "pau" | "SP" | "AP" | "EP")
}

pub fn min_consonant_frames(p_class: &str) -> usize {
    match p_class {
        "stop" => 2,
        "affricate" => 3,
        "fricative" => 4,
        "nasal" => 2,
        "liquid" => 2,
        "glide" => 2,
        _ => 2,
    }
}

pub fn allocate_phone_frames(
    parts: &[String],
    frame_count: usize,
    phone_durations_ms: &HashMap<String, f32>,
    frame_ms: f32,
    phone_onset_ratios: Option<&HashMap<(String, String), f32>>,
) -> Vec<usize> {
    if parts.is_empty() {
        return Vec::new();
    }
    if parts.len() == 1 {
        return vec![frame_count];
    }
    if frame_count == 0 {
        return vec![0; parts.len()];
    }

    let is_vowel = |p: &str| -> bool {
        let c = phone_class(p);
        c == "vowel" || c == "syllabic_nasal"
    };

    // In this bank "y" is a glide before a language-tagged nucleus.
    if let Some(core) = parts.iter().position(|p| {
        (p.starts_with("yue:") || p.starts_with("en:")) && phone_class(p) == "vowel"
    }) {
        let tail = &parts[core + 1..];
        if core <= 1 && tail.len() <= 1 {
            let mut counts = vec![0; parts.len()];
            let mut free = frame_count / 2;
            if core == 1 {
                let onset = &parts[0];
                let ms = phone_durations_ms.get(onset).copied().unwrap_or(60.0);
                let preferred = (ms.clamp(25.0, 110.0) / frame_ms).round() as usize;
                let reserve = usize::from(!tail.is_empty() && free >= 3);
                counts[0] = preferred.max(1).min(free.saturating_sub(reserve));
                free -= counts[0];
            }
            if let Some(last) = tail.first() {
                // A final closure is shorter than a nasal or an offglide.
                let ms = match phone_class(last) {
                    "stop" => 32.0,
                    "nasal" => 60.0,
                    _ => 75.0,
                };
                counts[core + 1] = free.min((ms / frame_ms).round() as usize)
                    .min((frame_count / 5).max(1));
            }
            counts[core] = frame_count - counts.iter().sum::<usize>();
            return counts;
        }
    }

    // 优先选第一个真元音作为音节主核（保证复韵母 a,i / a,U / o,U 拉长主元音而非尾滑音）
    let vowel_idx = parts
        .iter()
        .position(|p| phone_class(p) == "vowel")
        .or_else(|| parts.iter().rposition(|p| is_vowel(p)))
        .unwrap_or(parts.len() - 1);

    let consonant_indices: Vec<usize> = (0..parts.len()).filter(|&i| i != vowel_idx).collect();
    let mut counts = vec![0; parts.len()];

    let vowel_floor = if frame_count <= SHORT_NOTE_MAX_FRAMES {
        ((frame_count as f32 * SHORT_NOTE_MIN_VOWEL_RATIO).round() as usize).max(1)
    } else {
        1
    };

    if frame_count <= vowel_floor {
        counts[vowel_idx] = frame_count;
        return counts;
    }
    let mut consonant_budget = (frame_count - 1).min(frame_count - vowel_floor);
    if consonant_budget == 0 {
        counts[vowel_idx] = frame_count;
        return counts;
    }

    let minimum_budget: usize = consonant_indices
        .iter()
        .map(|&idx| min_consonant_frames(phone_class(&parts[idx])))
        .sum();

    if let Some(ratios) = phone_onset_ratios {
        let vowel = &parts[vowel_idx];
        let mut onset_odds = Vec::new();
        for &idx in &consonant_indices {
            let key = (parts[idx].clone(), vowel.clone());
            let ratio = if let Some(&r) = ratios.get(&key) {
                r
            } else {
                let cons_ms = *phone_durations_ms.get(&parts[idx]).unwrap_or(&50.0);
                let vow_ms = *phone_durations_ms.get(vowel).unwrap_or(&450.0);
                cons_ms / frame_ms.max(cons_ms + vow_ms)
            };
            let clamped = ratio.clamp(0.01, 0.75);
            onset_odds.push(clamped / (1.0 - clamped));
        }
        let odds_sum: f32 = onset_odds.iter().sum();
        let onset_ratio = odds_sum / (1.0 + odds_sum);
        let ratio_budget = ((frame_count as f32 * onset_ratio).round() as usize).max(1);
        consonant_budget = consonant_budget.min(ratio_budget.max(minimum_budget));
    } else {
        consonant_budget = (frame_count - 1)
            .min(frame_count - vowel_floor)
            .min(consonant_budget.max(minimum_budget));
    }

    if consonant_indices.len() > consonant_budget {
        for &idx in &consonant_indices[..consonant_budget] {
            counts[idx] = 1;
        }
        counts[vowel_idx] = frame_count - consonant_budget;
        return counts;
    }

    let minimums_vec: Vec<usize> = consonant_indices
        .iter()
        .map(|&idx| min_consonant_frames(phone_class(&parts[idx])))
        .collect();

    let sum_minimums: usize = minimums_vec.iter().sum();

    if sum_minimums > consonant_budget {
        let mut allocations = vec![1; consonant_indices.len()];
        let mut remaining = consonant_budget - allocations.len();
        while remaining > 0 {
            let candidates: Vec<usize> = (0..allocations.len())
                .filter(|&i| allocations[i] < minimums_vec[i])
                .collect();
            if candidates.is_empty() {
                break;
            }
            let best = *candidates
                .iter()
                .max_by(|&&a, &&b| {
                    let score_a = (minimums_vec[a] - allocations[a]) as f32 / minimums_vec[a] as f32;
                    let score_b = (minimums_vec[b] - allocations[b]) as f32 / minimums_vec[b] as f32;
                    score_a.partial_cmp(&score_b).unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();
            allocations[best] += 1;
            remaining -= 1;
        }
        for (i, &idx) in consonant_indices.iter().enumerate() {
            counts[idx] = allocations[i];
        }
        let total_cons: usize = counts.iter().sum();
        counts[vowel_idx] = frame_count.saturating_sub(total_cons);
        return counts;
    }

    let mut desired = Vec::new();
    for &idx in &consonant_indices {
        let dur = phone_durations_ms.get(&parts[idx]).copied().unwrap_or(50.0);
        let clamped_dur = dur.clamp(frame_ms, 150.0);
        let class_min = min_consonant_frames(phone_class(&parts[idx]));
        let d = ((clamped_dur / frame_ms).round() as usize).max(class_min);
        desired.push(d);
    }

    let allocations: Vec<usize> = if desired.iter().sum::<usize>() <= consonant_budget {
        desired
    } else {
        let extra_budget = consonant_budget.saturating_sub(sum_minimums);
        let extra_desired: Vec<usize> = desired
            .iter()
            .zip(&minimums_vec)
            .map(|(&d, &m)| d.saturating_sub(m))
            .collect();
        let total_extra_desired: usize = extra_desired.iter().sum();
        let mut extras = vec![0; minimums_vec.len()];
        if extra_budget > 0 && total_extra_desired > 0 {
            let exact: Vec<f32> = extra_desired
                .iter()
                .map(|&ed| ed as f32 * extra_budget as f32 / total_extra_desired as f32)
                .collect();
            extras = exact.iter().map(|&v| v as usize).collect();
            let remainder = extra_budget - extras.iter().sum::<usize>();

            let mut sorted_indices: Vec<usize> = (0..exact.len()).collect();
            sorted_indices.sort_by(|&a, &b| {
                let frac_a = exact[a] - extras[a] as f32;
                let frac_b = exact[b] - extras[b] as f32;
                frac_b.partial_cmp(&frac_a).unwrap_or(std::cmp::Ordering::Equal)
            });
            for &idx in sorted_indices.iter().take(remainder) {
                extras[idx] += 1;
            }
        }
        minimums_vec.iter().zip(extras).map(|(&m, e)| m + e).collect()
    };

    for (i, &idx) in consonant_indices.iter().enumerate() {
        counts[idx] = allocations[i];
    }
    let total_cons: usize = counts.iter().sum();
    counts[vowel_idx] = frame_count.saturating_sub(total_cons);
    counts
}

pub fn split_phoneme(phoneme: &str, vocabulary: &HashSet<String>) -> Vec<String> {
    let raw = phoneme.trim();
    if raw.is_empty() {
        return vec!["<sil>".to_string()];
    }
    // 1. 支持逗号/空格显式分隔的多音素（如 X-SAMPA: "ts`_h,w,A,N"）并保留大小写
    if raw.contains(',') || raw.contains(' ') {
        let mut parts = Vec::new();
        for seg in raw.split(|c| c == ',' || c == ' ') {
            let s = seg.trim();
            if s.is_empty() {
                continue;
            }
            if vocabulary.contains(s) {
                parts.push(s.to_string());
            } else {
                let low = s.to_lowercase();
                if vocabulary.contains(&low) {
                    parts.push(low);
                }
            }
        }
        return if parts.is_empty() {
            vec!["<sil>".to_string()]
        } else {
            parts
        };
    }

    // 2. 精确匹配（优先保留大小写，其次兼容小写词表）
    if vocabulary.contains(raw) {
        return vec![raw.to_string()];
    }
    let p_lower = raw.to_lowercase();
    if vocabulary.contains(&p_lower) {
        return vec![p_lower];
    }

    // 3. 无分隔符时按词表最长前缀贪心切分（兼容 romaji 词表）
    let mut tokens: Vec<&String> = vocabulary.iter().filter(|s| s.as_str() != "<sil>").collect();
    tokens.sort_by(|a, b| b.len().cmp(&a.len()));

    for candidate in [raw, p_lower.as_str()] {
        let mut parts = Vec::new();
        let mut offset = 0;
        let mut ok = true;
        while offset < candidate.len() {
            let remaining = &candidate[offset..];
            let mut matched = None;
            for tok in &tokens {
                if remaining.starts_with(tok.as_str()) {
                    matched = Some((*tok).clone());
                    break;
                }
            }
            match matched {
                Some(tok) => {
                    offset += tok.len();
                    parts.push(tok);
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && !parts.is_empty() {
            return parts;
        }
    }
    vec!["<sil>".to_string()]
}

pub fn read_textgrid_intervals<P: AsRef<Path>>(path: P) -> std::io::Result<Vec<(f32, f32, String)>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut intervals = Vec::new();

    let mut in_interval = false;
    let mut xmin: Option<f32> = None;
    let mut xmax: Option<f32> = None;
    let mut text: Option<String> = None;

    for line_result in reader.lines() {
        let line = line_result?;
        let line = line.trim();
        if line.starts_with("intervals [") || line.starts_with("intervals:") {
            if in_interval {
                if let (Some(x0), Some(x1), Some(t)) = (xmin, xmax, text.take()) {
                    intervals.push((x0, x1, t));
                }
            }
            in_interval = true;
            xmin = None;
            xmax = None;
            text = None;
            continue;
        }
        if !in_interval {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let k = k.trim();
            let v = v.trim().trim_matches('"');
            match k {
                "xmin" => xmin = v.parse().ok(),
                "xmax" => xmax = v.parse().ok(),
                "text" => text = Some(v.to_string()),
                _ => {}
            }
        }
    }
    if in_interval {
        if let (Some(x0), Some(x1), Some(t)) = (xmin, xmax, text) {
            intervals.push((x0, x1, t));
        }
    }
    Ok(intervals)
}

pub fn load_phone_durations_from_dir<P: AsRef<Path>>(
    textgrid_dir: P,
) -> (HashMap<String, f32>, HashMap<(String, String), f32>) {
    let mut durations: HashMap<String, Vec<f32>> = HashMap::new();
    let mut onset_ratios: HashMap<(String, String), Vec<f32>> = HashMap::new();

    if let Ok(entries) = std::fs::read_dir(textgrid_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().map_or(false, |ext| ext.eq_ignore_ascii_case("textgrid")) {
                if let Ok(intervals) = read_textgrid_intervals(&p) {
                    for (x0, x1, phone) in &intervals {
                        let dur = (x1 - x0) * 1000.0;
                        durations.entry(phone.clone()).or_default().push(dur);
                    }
                    for pair in intervals.windows(2) {
                        let (curr_x0, curr_x1, curr_phone) = &pair[0];
                        let (next_x0, next_x1, next_phone) = &pair[1];
                        let c_class = phone_class(curr_phone);
                        let n_class = phone_class(next_phone);
                        if c_class == "silence" || c_class == "vowel" || c_class == "syllabic_nasal" {
                            continue;
                        }
                        if n_class != "vowel" && n_class != "syllabic_nasal" {
                            continue;
                        }
                        let c_ms = (curr_x1 - curr_x0) * 1000.0;
                        let v_ms = (next_x1 - next_x0) * 1000.0;
                        if c_ms > 0.0 && v_ms > 0.0 {
                            let ratio = c_ms / (c_ms + v_ms);
                            onset_ratios
                                .entry((curr_phone.clone(), next_phone.clone()))
                                .or_default()
                                .push(ratio);
                        }
                    }
                }
            }
        }
    }

    fn median(v: &mut [f32]) -> f32 {
        if v.is_empty() {
            return 50.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mid = v.len() / 2;
        if v.len() % 2 == 1 {
            v[mid]
        } else {
            (v[mid - 1] + v[mid]) * 0.5
        }
    }

    let mut final_durations = HashMap::new();
    for (k, mut vals) in durations {
        final_durations.insert(k, median(&mut vals));
    }
    let mut final_ratios = HashMap::new();
    for (k, mut vals) in onset_ratios {
        final_ratios.insert(k, median(&mut vals));
    }

    (final_durations, final_ratios)
}
