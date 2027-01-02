use std::collections::HashMap;
use std::env;
use std::fs::{read_to_string, write};
use std::sync::OnceLock;
use pinyin::ToPinyin;

// 嵌入 TIFA 官方词典与粤语汉字表，编译后单 exe 零外部依赖
const ZH_DICT_RAW: &str = include_str!("../../../python/TIFA/dictionaries/ds-zh-pinyin-lite.txt");
const YUE_DICT_RAW: &str = include_str!("../../../python/TIFA/dictionaries/jyutping_dict.txt");
const YUE_HANZI_RAW: &str = include_str!("../data/yue_hanzi.txt");
const JA_DICT_RAW: &str = include_str!("../../../python/TIFA/dictionaries/japanese_dict_full.txt");
const EN_DICT_RAW: &str = include_str!("../../../python/TIFA/dictionaries/ds_cmudict-07b.txt");

#[derive(Clone, Copy, Debug)]
pub enum Language {
    Zh,
    Yue,
    Ja,
    En,
}

fn parse_tsv_dict(raw: &'static str) -> HashMap<&'static str, &'static str> {
    let mut map = HashMap::new();
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('\t') {
            let k = k.trim();
            let v = v.trim();
            if !k.is_empty() && !v.is_empty() {
                map.entry(k).or_insert(v);
            }
        }
    }
    map
}

fn zh_dict() -> &'static HashMap<&'static str, &'static str> {
    static D: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    D.get_or_init(|| parse_tsv_dict(ZH_DICT_RAW))
}

fn yue_dict() -> &'static HashMap<&'static str, &'static str> {
    static D: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    D.get_or_init(|| parse_tsv_dict(YUE_DICT_RAW))
}

fn yue_hanzi_dict() -> &'static HashMap<char, &'static str> {
    static D: OnceLock<HashMap<char, &'static str>> = OnceLock::new();
    D.get_or_init(|| {
        let mut map = HashMap::new();
        for line in YUE_HANZI_RAW.lines() {
            if let Some((k, v)) = line.split_once('\t') {
                if let Some(ch) = k.chars().next() {
                    map.insert(ch, v.trim());
                }
            }
        }
        map
    })
}

fn ja_dict() -> &'static HashMap<&'static str, &'static str> {
    static D: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    D.get_or_init(|| parse_tsv_dict(JA_DICT_RAW))
}

fn en_dict() -> &'static HashMap<&'static str, &'static str> {
    static D: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    D.get_or_init(|| parse_tsv_dict(EN_DICT_RAW))
}

// ============================================================================
// TIFA -> X-SAMPA 精确映射表 (与 python/TIFA/dictionaries/tifa_xsampa_table.yaml 100% 一致)
// ============================================================================

fn map_zh_tifa_to_xsampa(ph: &str) -> &'static str {
    match ph {
        "b" => "p",
        "p" => "p_h",
        "m" => "m",
        "f" => "f",
        "d" => "t",
        "t" => "t_h",
        "n" => "n",
        "l" => "l",
        "g" => "k",
        "k" => "k_h",
        "h" => "x",
        "j" => "ts\\",
        "q" => "ts\\_h",
        "x" => "s\\",
        "zh" => "ts`",
        "ch" => "ts`_h",
        "sh" => "s`",
        "r" => "z`",
        "z" => "ts",
        "c" => "ts_h",
        "s" => "s",
        "y" => "j",
        "w" => "w",
        "y0" => "H",
        "a" => "a",
        "o" => "o",
        "e" => "7",
        "i" => "i",
        "i0" => "z=",
        "ir" => "z`=",
        "u" => "u",
        "v" => "y",
        "er" => "@`",
        "ai" => "a i",
        "ei" => "e i",
        "ao" => "a U",
        "ou" => "o U",
        "an" => "a n",
        "en" => "@ n",
        "ang" => "A N",
        "eng" => "@ N",
        "ong" => "U N",
        "ia" => "j a",
        "ie" => "j E",
        "iao" => "j a U",
        "iu" => "j o U",
        "io" => "j o",
        "ian" => "j E n",
        "in" => "i n",
        "iang" => "j A N",
        "ing" => "i N",
        "iong" => "j U N",
        "ua" => "w a",
        "uo" => "w o",
        "uai" => "w a i",
        "ui" => "w e i",
        "uan" => "w a n",
        "un" => "w @ n",
        "uang" => "w A N",
        "ueng" => "w @ N",
        "ve" => "y E",
        "van" => "y E n",
        "vn" => "y n",
        _ => "",
    }
}

fn map_yue_tifa_to_xsampa(ph: &str) -> &'static str {
    match ph {
        "b" => "p",
        "p" => "p_h",
        "m" => "m",
        "f" => "f",
        "d" => "t",
        "t" => "t_h",
        "n" => "n",
        "l" => "l",
        "g" => "k",
        "k" => "k_h",
        "ng" => "N",
        "h" => "h",
        "gw" => "k_w",
        "kw" => "k_w_h",
        "w" => "w",
        "z" => "ts",
        "c" => "ts_h",
        "s" => "s",
        "j" => "j",
        "aa" => "a:",
        "aai" => "a: i",
        "aau" => "a: u",
        "aam" => "a: m",
        "aan" => "a: n",
        "aang" => "a: N",
        "aap" => "a: p_}",
        "aat" => "a: t_}",
        "aak" => "a: k_}",
        "ai" => "6 i",
        "au" => "6 u",
        "am" => "6 m",
        "an" => "6 n",
        "ang" => "6 N",
        "ap" => "6 p_}",
        "at" => "6 t_}",
        "ak" => "6 k_}",
        "e" => "E:",
        "ei" => "e i",
        "eu" => "E: u",
        "em" => "E: m",
        "eng" => "E: N",
        "ep" => "E: p_}",
        "ek" => "E: k_}",
        "i" => "i:",
        "iu" => "i: u",
        "im" => "i: m",
        "in" => "i: n",
        "ing" => "I N",
        "ip" => "i: p_}",
        "it" => "i: t_}",
        "ik" => "I k_}",
        "o" => "O:",
        "oi" => "O: i",
        "ou" => "o u",
        "on" => "O: n",
        "ong" => "O: N",
        "ot" => "O: t_}",
        "ok" => "O: k_}",
        "u" => "u:",
        "ui" => "u: i",
        "un" => "u: n",
        "ung" => "U N",
        "ut" => "u: t_}",
        "uk" => "U k_}",
        "oe" => "9:",
        "oeng" => "9: N",
        "oek" => "9: k_}",
        "eoi" => "8 y",
        "eon" => "8 n",
        "eot" => "8 t_}",
        "yu" => "y:",
        "yun" => "y: n",
        "yut" => "y: t_}",
        _ => "",
    }
}

fn map_ja_tifa_to_xsampa(ph: &str) -> &'static str {
    match ph {
        "a" => "a",
        "i" => "i",
        "u" => "M",
        "e" => "e",
        "o" => "o",
        "N" => "N\\",
        "cl" => "cl",
        "k" => "k",
        "g" => "g",
        "s" => "s",
        "z" => "z",
        "sh" => "s\\",
        "j" => "dz\\",
        "t" => "t",
        "d" => "d",
        "ch" => "ts\\",
        "ts" => "ts",
        "n" => "n",
        "h" => "h",
        "f" => "p\\",
        "b" => "b",
        "p" => "p",
        "m" => "m",
        "y" => "j",
        "r" => "4",
        "w" => "w",
        "v" => "v",
        "ky" => "k j",
        "gy" => "g j",
        "ny" => "n j",
        "hy" => "C",
        "by" => "b j",
        "py" => "p j",
        "my" => "m j",
        "ry" => "4 j",
        "ty" => "t j",
        "dy" => "d j",
        "kw" => "k w",
        "gw" => "g w",
        _ => "",
    }
}

fn map_en_tifa_to_xsampa(ph: &str) -> &'static str {
    match ph {
        "aa" => "A:",
        "ae" => "{",
        "ah" => "V",
        "ao" => "O:",
        "aw" => "a U",
        "ax" => "@",
        "ay" => "a I",
        "eh" => "E",
        "er" => "3`",
        "ey" => "e I",
        "ih" => "I",
        "iy" => "i:",
        "ow" => "o U",
        "oy" => "O I",
        "uh" => "U",
        "uw" => "u:",
        "p" => "p_h",
        "b" => "b",
        "t" => "t_h",
        "d" => "d",
        "k" => "k_h",
        "g" => "g",
        "ch" => "tS",
        "jh" => "dZ",
        "f" => "f",
        "v" => "v",
        "th" => "T",
        "dh" => "D",
        "s" => "s",
        "z" => "z",
        "sh" => "S",
        "zh" => "Z",
        "hh" => "h",
        "m" => "m",
        "n" => "n",
        "ng" => "N",
        "l" => "l",
        "r" => "r\\",
        "_r" => "r\\",
        "dx" => "4",
        "w" => "w",
        "y" => "j",
        _ => "",
    }
}

fn push_xsampa_atoms(out: &mut Vec<String>, mapped: &str) {
    for atom in mapped.split_whitespace() {
        // 避免零声母介音重叠（如 zh: w + uai -> w,w,a,i -> w,a,i；j + ia -> j,j,a -> j,a）
        if matches!(atom, "w" | "j" | "H") && out.last().map(|s| s.as_str()) == Some(atom) {
            continue;
        }
        out.push(atom.to_string());
    }
}

fn check_special_symbol(lyric: &str) -> Option<&'static str> {
    match lyric.trim() {
        "sil" | "SP" | "pau" | "R" => Some("SP"),
        "AP" | "br" => Some("AP"),
        "EP" => Some("EP"),
        "-" => Some("-"),
        _ => None,
    }
}

fn is_hanzi(ch: char) -> bool {
    matches!(ch as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF |
        0x20000..=0x2EBEF | 0x2F800..=0x2FA1F)
}

fn fallback_pinyin_to_xsampa(pinyin: &str) -> Vec<String> {
    let syllable = pinyin.to_lowercase().replace('ü', "v");
    let initials = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w"];
    let initial = initials.iter().find(|initial| syllable.starts_with(**initial)).copied();
    let final_part = initial.map(|initial| &syllable[initial.len()..]).unwrap_or(&syllable);
    let mut atoms = Vec::new();
    if let Some(initial) = initial {
        let mapped = map_zh_tifa_to_xsampa(initial);
        if mapped.is_empty() { return vec!["SP".into()]; }
        push_xsampa_atoms(&mut atoms, mapped);
    }
    let mapped_final = map_zh_tifa_to_xsampa(final_part);
    if mapped_final.is_empty() { return vec!["SP".into()]; }
    push_xsampa_atoms(&mut atoms, mapped_final);
    if atoms.is_empty() { vec!["SP".into()] } else { atoms }
}

// ============================================================================
// 四语种转换实现
// ============================================================================

pub fn convert_zh(lyric: &str) -> String {
    if let Some(sp) = check_special_symbol(lyric) {
        return sp.to_string();
    }
    let dict = zh_dict();
    let mut atoms = Vec::new();
    let mut ascii_buf = String::new();

    let flush_ascii = |buf: &mut String, atoms: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        let key = buf.to_lowercase();
        let key_clean: String = key.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        if let Some(tifa_rhs) = dict.get(key_clean.as_str()) {
            for ph in tifa_rhs.split_whitespace() {
                let xs = map_zh_tifa_to_xsampa(ph);
                if !xs.is_empty() {
                    push_xsampa_atoms(atoms, xs);
                }
            }
        } else if !key_clean.is_empty() {
            atoms.extend(fallback_pinyin_to_xsampa(&key_clean));
        }
        buf.clear();
    };

    for ch in lyric.chars() {
        if let Some(p) = ch.to_pinyin() {
            flush_ascii(&mut ascii_buf, &mut atoms);
            let py = p.plain().replace('ü', "v");
            if let Some(tifa_rhs) = dict.get(py.as_str()) {
                for ph in tifa_rhs.split_whitespace() {
                    let xs = map_zh_tifa_to_xsampa(ph);
                    if !xs.is_empty() {
                        push_xsampa_atoms(&mut atoms, xs);
                    }
                }
            } else {
                atoms.extend(fallback_pinyin_to_xsampa(&py));
            }
        } else if ch.is_ascii_alphabetic() {
            ascii_buf.push(ch);
        } else {
            flush_ascii(&mut ascii_buf, &mut atoms);
            if is_hanzi(ch) { atoms.push("SP".into()); }
        }
    }
    flush_ascii(&mut ascii_buf, &mut atoms);

    if atoms.is_empty() {
        lyric.trim().to_string()
    } else {
        atoms.join(",")
    }
}

pub fn convert_yue(lyric: &str) -> String {
    if let Some(sp) = check_special_symbol(lyric) {
        return sp.to_string();
    }
    let dict = yue_dict();
    let hanzi = yue_hanzi_dict();
    let mut atoms = Vec::new();
    let mut ascii_buf = String::new();

    let flush_jyutping = |buf: &mut String, atoms: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        let key: String = buf
            .to_lowercase()
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .collect();
        if let Some(tifa_rhs) = dict.get(key.as_str()) {
            for ph in tifa_rhs.split_whitespace() {
                let xs = map_yue_tifa_to_xsampa(ph);
                if !xs.is_empty() {
                    push_xsampa_atoms(atoms, xs);
                }
            }
        } else if !key.is_empty() {
            atoms.push(key);
        }
        buf.clear();
    };

    for ch in lyric.chars() {
        if let Some(&jp) = hanzi.get(&ch) {
            flush_jyutping(&mut ascii_buf, &mut atoms);
            if let Some(tifa_rhs) = dict.get(jp) {
                for ph in tifa_rhs.split_whitespace() {
                    let xs = map_yue_tifa_to_xsampa(ph);
                    if !xs.is_empty() {
                        push_xsampa_atoms(&mut atoms, xs);
                    }
                }
            } else {
                atoms.push(jp.to_string());
            }
        } else if ch.is_ascii_alphanumeric() {
            ascii_buf.push(ch);
        } else {
            flush_jyutping(&mut ascii_buf, &mut atoms);
            if is_hanzi(ch) { atoms.push("SP".into()); }
        }
    }
    flush_jyutping(&mut ascii_buf, &mut atoms);

    if atoms.is_empty() {
        lyric.trim().to_string()
    } else {
        atoms.join(",")
    }
}

fn normalize_ja_romaji(s: &str) -> String {
    let mut r = s.to_lowercase();
    // 常见训令式/特殊写法转 TIFA 词典兼容罗马音
    r = r.replace("si", "shi");
    r = r.replace("ti", "chi");
    r = r.replace("tu", "tsu");
    r = r.replace("hu", "fu");
    r = r.replace("zi", "ji");
    r = r.replace("di", "ji");
    r = r.replace("du", "zu");
    r = r.replace('\'', "");
    r
}

pub fn convert_ja(lyric: &str) -> String {
    if let Some(sp) = check_special_symbol(lyric) {
        return sp.to_string();
    }
    let dict = ja_dict();
    // 若包含非 ASCII（假名/汉字），用 kakasi 转为罗马音
    let romaji_raw = if lyric.chars().any(|c| !c.is_ascii()) {
        kakasi::convert(lyric).romaji
    } else {
        lyric.to_string()
    };

    let mut atoms = Vec::new();
    for word in romaji_raw.split_whitespace() {
        let norm = normalize_ja_romaji(word);
        let bytes = norm.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if !bytes[i].is_ascii_alphabetic() {
                i += 1;
                continue;
            }
            // 处理促音双辅音 (kk, tt, pp, ss, cc, 等，排除 nn)
            if i + 1 < bytes.len()
                && bytes[i] == bytes[i + 1]
                && !matches!(bytes[i], b'a' | b'i' | b'u' | b'e' | b'o' | b'n')
            {
                atoms.push("cl".to_string());
                i += 1;
                continue;
            }
            // 优先贪心最长匹配 japanese_dict_full.txt (最大长度 4，如 tsu/chi/kya/sha)
            let mut matched = false;
            let max_len = (bytes.len() - i).min(4);
            for len in (1..=max_len).rev() {
                let sub = &norm[i..i + len];
                // 单独的 'n' 如果后面紧跟元音或 y，不在这里匹配为拨音 N
                if sub == "n"
                    && i + 1 < bytes.len()
                    && matches!(bytes[i + 1], b'a' | b'i' | b'u' | b'e' | b'o' | b'y')
                {
                    continue;
                }
                if let Some(tifa_rhs) = dict.get(sub) {
                    for ph in tifa_rhs.split_whitespace() {
                        let xs = map_ja_tifa_to_xsampa(ph);
                        if !xs.is_empty() {
                            push_xsampa_atoms(&mut atoms, xs);
                        }
                    }
                    i += len;
                    matched = true;
                    break;
                }
            }
            if !matched {
                if bytes[i] == b'n' {
                    atoms.push("N\\".to_string());
                }
                i += 1;
            }
        }
    }

    if atoms.is_empty() {
        lyric.trim().to_string()
    } else {
        atoms.join(",")
    }
}

pub fn convert_en(lyric: &str) -> String {
    if let Some(sp) = check_special_symbol(lyric) {
        return sp.to_string();
    }
    let dict = en_dict();
    let mut atoms = Vec::new();

    for raw_word in lyric.split_whitespace() {
        let cleaned: String = raw_word
            .to_lowercase()
            .chars()
            .filter(|c| c.is_ascii_alphabetic() || *c == '\'')
            .collect();
        if cleaned.is_empty() {
            continue;
        }
        if let Some(tifa_rhs) = dict.get(cleaned.as_str()) {
            for ph in tifa_rhs.split_whitespace() {
                let xs = map_en_tifa_to_xsampa(ph);
                if !xs.is_empty() {
                    push_xsampa_atoms(&mut atoms, xs);
                }
            }
        } else {
            // 简易规则回退，确保生僻英文词也有合法 X-SAMPA 输出
            for ch in cleaned.chars() {
                let fb = match ch {
                    'a' => "{",
                    'e' => "E",
                    'i' => "I",
                    'o' => "O:",
                    'u' => "V",
                    'b' => "b",
                    'c' | 'k' => "k_h",
                    'd' => "d",
                    'f' => "f",
                    'g' => "g",
                    'h' => "h",
                    'j' => "dZ",
                    'l' => "l",
                    'm' => "m",
                    'n' => "n",
                    'p' => "p_h",
                    'r' => "r\\",
                    's' => "s",
                    't' => "t_h",
                    'v' => "v",
                    'w' => "w",
                    'y' => "j",
                    'z' => "z",
                    _ => "",
                };
                if !fb.is_empty() {
                    atoms.push(fb.to_string());
                }
            }
        }
    }

    if atoms.is_empty() {
        lyric.trim().to_string()
    } else {
        atoms.join(",")
    }
}

pub fn convert_lyric(lang: Language, lyric: &str) -> String {
    match lang {
        Language::Zh => convert_zh(lyric),
        Language::Yue => convert_yue(lyric),
        Language::Ja => convert_ja(lyric),
        Language::En => convert_en(lyric),
    }
}

// ============================================================================
// 通用 .e2s 文件处理器 (与 ch-ddy-ysq / jp-ddy-ysq / ipa-ysq 协议完全一致)
// ============================================================================

fn process_note_block(block: &str, lang: Language) -> String {
    let mut result = String::new();
    let mut lines = block.lines();

    if let Some(note_header) = lines.next() {
        result.push_str(note_header);
        result.push('\n');
    }

    let mut lyric = String::new();
    for line in block.lines() {
        if let Some(val) = line.strip_prefix("lyric=") {
            lyric = val.trim().to_string();
            break;
        }
    }

    for line in lines {
        if line.starts_with("lyric=") {
            result.push_str(line);
            result.push('\n');
        } else if line.starts_with("phoneme=") {
            if !lyric.is_empty() {
                let xs = convert_lyric(lang, &lyric);
                result.push_str(&format!("phoneme={}", xs));
            } else {
                result.push_str("phoneme=");
            }
            result.push('\n');
        } else {
            result.push_str(line);
            result.push('\n');
        }
    }

    result
}

pub fn process_e2s_content(file_content: &str, lang: Language) -> String {
    let mut result = String::new();
    let mut current_block = String::new();
    let mut in_note_section = false;

    for line in file_content.lines() {
        if line.chars().next().map_or(false, |c| c.is_ascii_digit()) && line.contains(':') {
            if !current_block.is_empty() {
                if in_note_section {
                    result.push_str(&process_note_block(&current_block, lang));
                } else {
                    result.push_str(&current_block);
                }
            }
            current_block.clear();
            current_block.push_str(line);
            current_block.push('\n');
            in_note_section = true;
        } else {
            current_block.push_str(line);
            current_block.push('\n');
        }
    }

    if !current_block.is_empty() {
        if in_note_section {
            result.push_str(&process_note_block(&current_block, lang));
        } else {
            result.push_str(&current_block);
        }
    }

    result
}

pub fn run_cli(lang: Language) {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: {} <temp.e2s_file_path>", args[0]);
        std::process::exit(1);
    }

    let file_path = &args[1];
    let file_content = match read_to_string(file_path) {
        Ok(content) => content,
        Err(e) => {
            eprintln!("Error reading file '{}': {}", file_path, e);
            std::process::exit(1);
        }
    };

    let processed = process_e2s_content(&file_content, lang);
    if let Err(e) = write(file_path, processed) {
        eprintln!("Error writing file '{}': {}", file_path, e);
        std::process::exit(1);
    }
}
