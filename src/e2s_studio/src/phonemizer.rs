// 日语假名 VCV / CV 音素解析器（兼容 prefix.map、character.yaml 子声库后缀与 Renri C/W 前缀组合）
use crate::project::{tick_to_ms, Note};
use crate::voicebank::{OtoEntry, Voicebank};

#[derive(Clone, Debug)]
pub struct ResolvedNote {
    pub note_id: u64,
    pub alias: String,
    pub oto: Option<OtoEntry>,
    pub is_rest: bool,
}

/// 片假名转平假名
pub fn katakana_to_hiragana(s: &str) -> String {
    s.chars()
        .map(|c| {
            let u = c as u32;
            if (0x30A1..=0x30F6).contains(&u) {
                char::from_u32(u - 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

/// 返回日语假名串的末尾元音（a/i/u/e/o/n/-）
pub fn kana_tail_vowel(lyric: &str) -> &'static str {
    let h = katakana_to_hiragana(lyric.trim());
    if h.is_empty() {
        return "-";
    }
    let last_token = h.split_whitespace().last().unwrap_or(&h);
    let trimmed = last_token.trim_end_matches(|c| matches!(c, 'ー' | '—' | '-' | '~' | '～'));
    let last_char = match trimmed.chars().last() {
        Some(c) => c,
        None => return "-",
    };
    match last_char {
        'あ' | 'ぁ' | 'か' | 'が' | 'さ' | 'ざ' | 'た' | 'だ' | 'な' | 'は' | 'ば' | 'ぱ' | 'ま'
        | 'や' | 'ゃ' | 'ら' | 'わ' | 'ゎ' => "a",
        'い' | 'ぃ' | 'き' | 'ぎ' | 'し' | 'じ' | 'ち' | 'ぢ' | 'に' | 'ひ' | 'び' | 'ぴ' | 'み'
        | 'り' | 'ゐ' => "i",
        'う' | 'ぅ' | 'ゔ' | 'く' | 'ぐ' | 'す' | 'ず' | 'つ' | 'づ' | 'ぬ' | 'ふ' | 'ぶ' | 'ぷ'
        | 'む' | 'ゆ' | 'ゅ' | 'る' => "u",
        'え' | 'ぇ' | 'け' | 'げ' | 'せ' | 'ぜ' | 'て' | 'で' | 'ね' | 'へ' | 'べ' | 'ぺ' | 'め'
        | 'れ' | 'ゑ' => "e",
        'お' | 'ぉ' | 'こ' | 'ご' | 'そ' | 'ぞ' | 'と' | 'ど' | 'の' | 'ほ' | 'ぼ' | 'ぽ' | 'も'
        | 'よ' | 'ょ' | 'ろ' | 'を' => "o",
        'ん' => "n",
        'a' | 'A' => "a",
        'i' | 'I' => "i",
        'u' | 'U' => "u",
        'e' | 'E' => "e",
        'o' | 'O' => "o",
        'n' | 'N' => "n",
        _ => "-",
    }
}

fn vowel_to_kana(v: &str) -> &'static str {
    match v {
        "a" => "あ",
        "i" => "い",
        "u" => "う",
        "e" => "え",
        "o" => "お",
        "n" => "ん",
        _ => "あ",
    }
}

fn is_rest_lyric(lyric: &str) -> bool {
    let t = lyric.trim();
    t.is_empty() || t == "R" || t == "r" || t == "・"
}

fn is_sustain_lyric(lyric: &str) -> bool {
    matches!(lyric.trim(), "-" | "+" | "ー" | "—" | "~" | "～")
}

fn is_breath_lyric(lyric: &str) -> bool {
    let t = lyric.trim().to_ascii_lowercase();
    t == "br" || t == "息" || t == "吸" || t.starts_with("br ")
}

/// 生成待匹配的 (prefix, suffix) 组合列表（兼容 prefix.map + character.yaml + Renri C/W 色标）
fn affix_candidates(
    pm_pre: &str,
    pm_suf: &str,
    color_pre: &str,
    color_suf: &str,
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut push = |p: String, s: String| {
        if !out.iter().any(|(ep, es)| ep == &p && es == &s) {
            out.push((p, s));
        }
    };

    if color_pre.is_empty() && color_suf.is_empty() {
        push(pm_pre.to_string(), pm_suf.to_string());
        if !pm_pre.is_empty() || !pm_suf.is_empty() {
            push(String::new(), pm_suf.to_string());
            push(String::new(), String::new());
        }
    } else {
        // 1. Renri 等声库：音色标 "C"/"W" 与音高后缀 "G4" 组合为 "CG4"/"WG4"
        if !pm_suf.is_empty() && !color_suf.is_empty() {
            push(color_pre.to_string(), format!("{color_suf}{pm_suf}"));
            push(pm_pre.to_string(), format!("{pm_suf}{color_suf}"));
        }
        // 2. 重音テト 等 character.yaml 声库：直接用子声库前后缀（如 "'"、"囁"、"↑"）
        push(color_pre.to_string(), color_suf.to_string());
        if !pm_pre.is_empty() || !pm_suf.is_empty() {
            push(pm_pre.to_string(), pm_suf.to_string());
        }
        // 3. 基础无修饰回退
        push(String::new(), String::new());
    }
    out
}

/// 将整条轨道音符解析为对应声库的 VCV/CV OtoEntry
pub fn resolve_track_notes(
    notes: &[Note],
    vb: &Voicebank,
    bpm: f32,
    resolution: i64,
    color_prefix: &str,
    color_suffix: &str,
) -> Vec<ResolvedNote> {
    let mut out = Vec::with_capacity(notes.len());
    let mut prev_vowel: &'static str = "-";
    let mut prev_end_ms = f32::NEG_INFINITY;

    for note in notes {
        let start_ms = tick_to_ms(note.pos_tick, bpm, resolution);
        let dur_ms = tick_to_ms(note.dur_tick, bpm, resolution);
        let raw_lyric = note.lyric.trim();

        if is_rest_lyric(raw_lyric) {
            prev_vowel = "-";
            prev_end_ms = start_ms + dur_ms;
            out.push(ResolvedNote {
                note_id: note.id,
                alias: "R".into(),
                oto: None,
                is_rest: true,
            });
            continue;
        }

        // 间隔超过 120ms 自动重置为起音 "-"
        if prev_end_ms.is_finite() && (start_ms - prev_end_ms) > 120.0 {
            prev_vowel = "-";
        }

        let (pm_pre, pm_suf) = vb
            .prefix_map
            .get(&note.tone)
            .map(|p| (p.prefix.as_str(), p.suffix.as_str()))
            .unwrap_or(("", ""));
        let affixes = affix_candidates(pm_pre, pm_suf, color_prefix.trim(), color_suffix.trim());

        let mut candidates: Vec<String> = Vec::with_capacity(20);
        let mut push_cand = |s: String| {
            if !s.is_empty() && !candidates.iter().any(|x| x == &s) {
                candidates.push(s);
            }
        };

        if is_breath_lyric(raw_lyric) {
            for (p, s) in &affixes {
                push_cand(format!("{p}{raw_lyric}{s}"));
                push_cand(format!("{p}br{s}"));
            }
            push_cand(raw_lyric.to_string());
            push_cand("br".into());
            push_cand("息".into());
            prev_vowel = "-";
            prev_end_ms = start_ms + dur_ms;
        } else if is_sustain_lyric(raw_lyric) {
            let vk = vowel_to_kana(prev_vowel);
            for (p, s) in &affixes {
                push_cand(format!("{p}{prev_vowel} {vk}{s}"));
            }
            if prev_vowel != "-" {
                for (p, s) in &affixes {
                    push_cand(format!("{p}- {vk}{s}"));
                }
            }
            for (p, s) in &affixes {
                push_cand(format!("{p}{vk}{s}"));
            }
            if prev_vowel == "-" {
                prev_vowel = "a";
            }
            prev_end_ms = start_ms + dur_ms;
        } else {
            if raw_lyric.contains(' ') || raw_lyric.starts_with('-') {
                for (p, s) in &affixes {
                    push_cand(format!("{p}{raw_lyric}{s}"));
                }
                push_cand(raw_lyric.to_string());
            }

            let kana = katakana_to_hiragana(raw_lyric);
            // 1. VCV 连续音（按前后缀优先级）
            for (p, s) in &affixes {
                push_cand(format!("{p}{prev_vowel} {kana}{s}"));
            }
            // 2. 起音 VCV 回退
            if prev_vowel != "-" {
                for (p, s) in &affixes {
                    push_cand(format!("{p}- {kana}{s}"));
                }
            }
            // 3. CV 单独音回退
            for (p, s) in &affixes {
                push_cand(format!("{p}{kana}{s}"));
            }
            // 4. 原始字符串最后兜底
            if raw_lyric != kana {
                for (p, s) in &affixes {
                    push_cand(format!("{p}{raw_lyric}{s}"));
                }
            }

            prev_vowel = kana_tail_vowel(&kana);
            prev_end_ms = start_ms + dur_ms;
        }

        let mut matched: Option<OtoEntry> = None;
        let mut chosen_alias = candidates.first().cloned().unwrap_or_else(|| raw_lyric.to_string());
        for c in &candidates {
            if let Some(entry) = vb.lookup(c) {
                chosen_alias = entry.alias.clone();
                matched = Some(entry.clone());
                break;
            }
        }

        out.push(ResolvedNote {
            note_id: note.id,
            alias: chosen_alias,
            oto: matched,
            is_rest: false,
        });
    }

    out
}
