// 核心渲染管线：与 server_onnx.py 的 Resampler 类对齐
// 主流程：读 wav → mel 分析 → 时间拉伸/插值 → pitch 曲线 → vocoder 推理 → 后处理
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::config::Config;
use crate::hnsep::HnsepModel;
use crate::mel::{highpass_2nd_order, MelAnalysis};
use crate::pitch::{midi_to_hz, note_to_midi, pitch_string_to_cents};
use crate::wav::read_wav;

const FLAG_LIST: &[&str] = &["fe", "fl", "fo", "fv", "fp", "ve", "vo", "g", "t",
                              "A", "B", "G", "P", "S", "p", "R", "D", "C", "Z",
                              "Hv", "Hb", "Ht", "He", "H"];

fn parse_flags(s: &str) -> HashMap<String, Option<i32>> {
    let s = s.replace('/', "");
    let bytes = s.as_bytes();
    let mut flags: HashMap<String, Option<i32>> = HashMap::new();
    let mut i = 0;
    while i < bytes.len() {
        let mut matched: Option<&str> = None;
        for name in FLAG_LIST {
            let n = name.as_bytes();
            if bytes.len() - i >= n.len() && &bytes[i..i + n.len()] == n {
                matched = Some(name);
                break;
            }
        }
        let Some(name) = matched else {
            i += 1;
            continue;
        };
        i += name.len();
        let mut val: Option<i32> = None;
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_digit()
            || (i == start && (bytes[i] == b'+' || bytes[i] == b'-'))) {
            i += 1;
        }
        if i > start {
            val = s[start..i].parse().ok();
        }
        flags.insert(name.to_string(), val);
    }
    flags
}

// ---- 插值 ----

/// scipy interp1d(kind='linear')：x 严格递增，xq 在范围内
fn interp1d_linear(x: &[f32], y: &[f32], xq: &[f32]) -> Vec<f32> {
    if x.len() == 0 { return vec![0.0; xq.len()]; }
    if x.len() == 1 { return vec![y[0]; xq.len()]; }
    xq.iter()
        .map(|&q| {
            if q <= x[0] { return y[0]; }
            if q >= x[x.len() - 1] { return *y.last().unwrap(); }
            let mut lo = 0usize;
            let mut hi = x.len() - 1;
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if x[mid] <= q { lo = mid; } else { hi = mid; }
            }
            let t = (q - x[lo]) / (x[hi] - x[lo]);
            y[lo] + (y[hi] - y[lo]) * t
        })
        .collect()
}

/// scipy Akima1DInterpolator（修正 Akima，端点斜率 = 端点段斜率，三次 Hermite 求值）
fn akima_interp1d(x: &[f32], y: &[f32], xq: &[f32]) -> Vec<f32> {
    let n = x.len();
    // 边界保护：0 或 1 个控制点时返回常量（平直音高），避免越界
    if n == 0 { return vec![0.0; xq.len()]; }
    if n == 1 { return vec![y[0]; xq.len()]; }
    let mut d = vec![0f32; n - 1];
    for i in 0..n - 1 {
        d[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
    }
    let mut m = vec![0f32; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for i in 1..n - 1 {
        let denom = d[i - 1].abs() + d[i].abs();
        m[i] = if denom > 0.0 {
            (d[i] * d[i - 1].abs() + d[i - 1] * d[i].abs()) / denom
        } else {
            0.0
        };
    }
    xq.iter()
        .map(|&q| {
            if q <= x[0] { return y[0]; }
            if q >= x[n - 1] { return y[n - 1]; }
            let mut lo = 0usize;
            let mut hi = n - 1;
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if x[mid] <= q { lo = mid; } else { hi = mid; }
            }
            let h = x[hi] - x[lo];
            // scipy PPoly 约定：局部坐标 t = x - x[i]（系数已按 dx 归一化，不要除以 h）
            let t = q - x[lo];
            let c2 = (3.0 * d[lo] - 2.0 * m[lo] - m[hi]) / h;
            let c3 = (m[lo] + m[hi] - 2.0 * d[lo]) / (h * h);
            y[lo] + m[lo] * t + c2 * t * t + c3 * t * t * t
        })
        .collect()
}

/// 抗混叠 + 保单调三次 mel 时间重采样：
/// - 压缩/常速（每输出帧跨越 >1.2 个源帧）：三角窗加权平均，避免点采样丢帧混叠
/// - 拉伸长音（每输出帧跨越 <=1.2 个源帧）：钳位 Catmull-Rom 三次插值，平滑共振峰过渡且不产生振铃过冲
fn resample_mel_row(x: &[f32], y: &[f32], xq: &[f32]) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return vec![0.0; xq.len()];
    }
    if n == 1 {
        return vec![y[0]; xq.len()];
    }
    let dx_src = (x[1] - x[0]).abs().max(1e-9);
    let out_len = xq.len();
    let mut out = Vec::with_capacity(out_len);

    for (qi, &q) in xq.iter().enumerate() {
        // 估计当前输出采样点对应的源帧步长（兼容辅音变速段与元音拉伸段）
        let step_src = if out_len == 1 {
            1.0
        } else if qi == 0 {
            ((xq[1] - q).abs() / dx_src).max(0.0)
        } else if qi + 1 == out_len {
            ((q - xq[qi - 1]).abs() / dx_src).max(0.0)
        } else {
            (0.5 * (xq[qi + 1] - xq[qi - 1]).abs() / dx_src).max(0.0)
        };

        if step_src > 1.2 {
            // 三角低通核（半宽 0.5 * step_src = 恰好覆盖单输出帧步长，保持爆破音/辅音清晰咬字并抑制丢帧混叠）
            let half_w = 0.5 * step_src * dx_src;
            let lo_t = q - half_w;
            let hi_t = q + half_w;
            let start_idx = (((lo_t - x[0]) / dx_src).floor() as isize).max(0) as usize;
            let end_idx = (((hi_t - x[0]) / dx_src).ceil() as isize).clamp(0, (n - 1) as isize) as usize;
            let mut acc = 0.0f32;
            let mut wsum = 0.0f32;
            for k in start_idx..=end_idx {
                let d = (x[k] - q).abs() / half_w;
                if d < 1.0 {
                    let w = 1.0 - d;
                    acc += y[k] * w;
                    wsum += w;
                }
            }
            if wsum > 1e-8 {
                out.push(acc / wsum);
                continue;
            }
        }

        // 拉伸段：钳位 Catmull-Rom 三次插值
        if q <= x[0] {
            out.push(y[0]);
            continue;
        }
        if q >= x[n - 1] {
            out.push(y[n - 1]);
            continue;
        }
        let mut lo = 0usize;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if x[mid] <= q { lo = mid; } else { hi = mid; }
        }
        let t = (q - x[lo]) / (x[hi] - x[lo]);
        let y0 = y[lo.saturating_sub(1)];
        let y1 = y[lo];
        let y2 = y[hi];
        let y3 = y[(hi + 1).min(n - 1)];
        let t2 = t * t;
        let t3 = t2 * t;
        let cubic = 0.5
            * ((2.0 * y1)
                + (-y0 + y2) * t
                + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
                + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3);
        let lo_v = y1.min(y2);
        let hi_v = y1.max(y2);
        out.push(cubic.clamp(lo_v, hi_v));
    }
    out
}
fn high_soft_factor(midi: f32, start_midi: f32, full_midi: f32) -> f32 {
    let span = (full_midi - start_midi).max(0.5);
    let t = ((midi - start_midi) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 计算指定 mel bin 集合在单帧的 log-RMS（dB，与声学频段能量严格对齐）
fn log_rms_mel_db(mel: &[Vec<f32>], bins: &[usize], frame: usize) -> f32 {
    if bins.is_empty() {
        return -180.0;
    }
    let mut mx = f32::NEG_INFINITY;
    for &m in bins {
        let v = mel[m][frame];
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f32;
    for &m in bins {
        sum += (2.0 * (mel[m][frame] - mx)).exp();
    }
    let lse = mx + 0.5 * (sum / bins.len() as f32).max(1e-12).ln();
    lse * (20.0 / std::f32::consts::LN_10)
}

/// 软拐点动态压缩衰减量（返回 >= 0 dB）
fn soft_knee_gr(val_db: f32, thr_db: f32, knee_db: f32, slope: f32, max_cut: f32) -> f32 {
    let x = val_db - thr_db;
    let hk = 0.5 * knee_db;
    let over = if x <= -hk {
        0.0
    } else if x >= hk {
        x
    } else {
        let t = x + hk;
        (t * t) / (2.0 * knee_db)
    };
    (over * slope).min(max_cut)
}

/// 两遍零相位 5 点对称平滑（约 35ms 过渡，消除帧间抽吸感）
fn smooth_5tap_2pass(vals: &mut [f32]) {
    let n = vals.len();
    if n < 3 {
        return;
    }
    let w = [0.10f32, 0.20, 0.40, 0.20, 0.10];
    let mut tmp = vec![0.0f32; n];
    for _ in 0..2 {
        for i in 0..n {
            let mut acc = 0.0f32;
            for (k, &wk) in w.iter().enumerate() {
                let idx = (i as isize + k as isize - 2).clamp(0, (n - 1) as isize) as usize;
                acc += wk * vals[idx];
            }
            tmp[i] = acc;
        }
        vals.copy_from_slice(&tmp);
    }
}

fn reflect_tail_idx(k: usize, n: usize) -> usize {
    if n <= 1 { return 0; }
    let period = 2 * n - 2;
    let r = k % period;
    if r <= n - 2 { n - 2 - r } else { period - r }
}

/// 在元音段内自动挑选最平稳、首尾最接近的循环核心窗，避免切到过渡段或下一音节辅音导致尾音晃动
fn select_stationary_loop_window(
    mel_origin: &[Vec<f32>],
    raw_start: usize,
    raw_end: usize,
) -> (usize, usize) {
    let n_mels = mel_origin.len();
    let max_t = mel_origin.first().map(|r| r.len()).unwrap_or(0);
    let rs = raw_start.min(max_t.saturating_sub(1));
    let re = raw_end.min(max_t).max((rs + 1).min(max_t));
    let raw_len = re.saturating_sub(rs);
    if raw_len < 24 || n_mels == 0 {
        return (rs, re);
    }
    let trim_l = (raw_len * 10) / 100;
    let trim_r = (raw_len * 14) / 100;
    let inner_s = rs + trim_l;
    let inner_e = re.saturating_sub(trim_r).max((inner_s + 12).min(re));
    let inner_len = inner_e.saturating_sub(inner_s);
    if inner_len < 24 {
        return (inner_s, inner_e);
    }

    // 候选子窗取内段 60%~72%，避开首尾能量或共振峰漂移区
    let win_len = ((inner_len as f32 * 0.65).round() as usize).clamp(18, inner_len);
    if inner_len <= win_len + 2 {
        return (inner_s, inner_e);
    }
    let step = (inner_len / 20).max(1);
    let m0 = 6.min(n_mels);
    let m1 = 96.min(n_mels);
    let mut best = (inner_s, inner_s + win_len);
    let mut best_cost = f32::INFINITY;

    let mut s = inner_s;
    while s + win_len <= inner_e {
        let e = s + win_len;
        let mut diff_sum = 0.0f32;
        let mut end_diff = 0.0f32;
        let stride = 2usize;
        let mut cnt = 0usize;
        for row in &mel_origin[m0..m1] {
            let mut t = s;
            while t + stride < e {
                diff_sum += (row[t + stride] - row[t]).abs();
                cnt += 1;
                t += stride;
            }
            // 比较窗口首尾与自身中点的频谱一致性
            let mid = (s + e) / 2;
            end_diff += (row[e - 1] - row[s]).abs()
                + 0.5 * (row[e - 1] - row[mid]).abs()
                + 0.5 * (row[s] - row[mid]).abs();
        }
        let avg_var = if cnt > 0 { diff_sum / cnt as f32 } else { 0.0 };
        let avg_end = end_diff / ((m1 - m0).max(1) as f32);
        let cost = avg_var + 1.8 * avg_end;
        if cost < best_cost {
            best_cost = cost;
            best = (s, e);
        }
        s += step;
    }
    best
}

pub struct Resampler<'a> {
    cfg: &'a Config,
    mel_analysis: &'a MelAnalysis,
    session: &'a Arc<Mutex<ort::session::Session>>,
    hnsep: Option<&'a HnsepModel>,
}

impl<'a> Resampler<'a> {
    pub fn new(cfg: &'a Config, mel_analysis: &'a MelAnalysis, session: &'a Arc<Mutex<ort::session::Session>>,
               hnsep: Option<&'a HnsepModel>) -> Self {
        Resampler { cfg, mel_analysis, session, hnsep }
    }

    pub fn render(&self, args: &RenderArgs) -> Result<Vec<f32>, String> {
        let t_render_start = std::time::Instant::now();
        let full_wave = read_wav(&args.in_file, self.cfg.sample_rate).map_err(|e| format!("read wav failed: {e}"))?;
        if full_wave.is_empty() {
            return Err("input wav is empty".into());
        }
        let sr = self.cfg.sample_rate;
        let full_total_time = full_wave.len() as f32 / sr as f32;
        crate::log::info(&format!("read wav: {} samples ({:.2}s)", full_wave.len(), full_total_time));
        let flags = parse_flags(&args.flags);

        // 全文件峰值缩放（保持原始响度比例）
        let wave_max = full_wave.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let scale: f32 = if wave_max >= 0.5 { 0.5 / wave_max } else { 1.0 };

        // 计算原始文件时间边界（安全钳位）
        let start_full = (args.offset / 1000.0).clamp(0.0, (full_total_time - 0.02).max(0.0));
        let raw_end_full = if args.cutoff < 0.0 {
            start_full - args.cutoff / 1000.0
        } else {
            full_total_time - args.cutoff / 1000.0
        };
        let end_full = raw_end_full.clamp((start_full + 0.02).min(full_total_time), full_total_time);
        let con_full = (start_full + args.consonant / 1000.0).clamp(start_full, end_full);

        // 裁剪前基于完整音频估计稳态底噪谱（按 scale 同比例缩放，并屏蔽 HPF 以下频段）
        let noise_spec: Option<Vec<f32>> = if self.cfg.denoise_strength > 0.0 {
            self.mel_analysis.estimate_noise_spectrum(&full_wave).map(|mut ns| {
                for (k, v) in ns.iter_mut().enumerate() {
                    let freq_hz = k as f32 * sr as f32 / self.cfg.n_fft as f32;
                    if freq_hz < self.cfg.hpf_hz {
                        *v = 0.0;
                    } else if scale != 1.0 {
                        *v *= scale;
                    }
                }
                ns
            })
        } else {
            None
        };

        // ROI 裁剪（前后各留 0.30s 余量），显著加快 mel 分析与 HN-SEP 推理
        let margin = 0.30f32;
        let roi_start_s = (start_full - margin).max(0.0);
        let roi_end_s = (end_full + margin).min(full_total_time);
        let s0 = ((roi_start_s * sr as f32).floor() as usize).min(full_wave.len().saturating_sub(1));
        let min_s1 = (s0 + 2048).min(full_wave.len());
        let s1 = ((roi_end_s * sr as f32).ceil() as usize).min(full_wave.len()).max(min_s1);
        let mut wave = full_wave[s0..s1].to_vec();
        let roi_offset_s = s0 as f32 / sr as f32;
        let start = (start_full - roi_offset_s).max(0.0);
        let end = (end_full - roi_offset_s).max(start + 0.02);
        let con = (con_full - roi_offset_s).clamp(start, end);

        // 65Hz 二阶 Butterworth 高通滤波，去除低频嗡鸣/喷麦轰鸣
        highpass_2nd_order(&mut wave, sr, self.cfg.hpf_hz);

        // HN-SEP 呼吸/发声分离（Hb/Hv/Ht flags），已按 ROI 裁剪提速
        let breath = flags.get("Hb").and_then(|v| *v).unwrap_or(100);
        let voicing = flags.get("Hv").and_then(|v| *v).unwrap_or(100);
        let tension = flags.get("Ht").and_then(|v| *v).unwrap_or(0);
        if breath != 100 || voicing != 100 || tension != 0 {
            crate::log::info(&format!("Hb={breath} Hv={voicing} Ht={tension}: running HN-SEP separation"));
            let hnsep = self.hnsep.ok_or("HN-SEP model not loaded (check hnsep_model_path)")?;
            let t_hnsep = std::time::Instant::now();
            let cache_key = match std::fs::metadata(&args.in_file) {
                Ok(m) => {
                    let mtime = m.modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    format!("{}|{}|{}|{s0}..{s1}", args.in_file.to_string_lossy(), m.len(), mtime)
                }
                Err(_) => format!("{}|{s0}..{s1}", args.in_file.to_string_lossy()),
            };
            let seg_output = hnsep.predict_cached(&cache_key, &wave)?;
            crate::log::info(&format!("hnsep predict: {} samples in {:.3}s", seg_output.len(), t_hnsep.elapsed().as_secs_f32()));
            let breath_c = (breath.clamp(0, 500)) as f32 / 100.0;
            let voicing_c = (voicing.clamp(0, 150)) as f32 / 100.0;
            if tension != 0 {
                let tension_c = tension.clamp(-100, 100);
                let voicing_wave: Vec<f32> = seg_output.iter().map(|&v| voicing_c * v).collect();
                let tension_wave = hnsep.pre_emphasis_base_tension(&voicing_wave, -(tension_c as f32) / 50.0);
                wave = wave
                    .iter()
                    .zip(seg_output.iter())
                    .map(|(&w, &s)| breath_c * (w - s))
                    .zip(tension_wave.iter())
                    .map(|(a, &b)| a + b)
                    .collect();
            } else {
                wave = wave
                    .iter()
                    .zip(seg_output.iter())
                    .map(|(&w, &s)| breath_c * (w - s) + voicing_c * s)
                    .collect();
            }
        }

        if scale != 1.0 {
            for v in wave.iter_mut() { *v *= scale; }
        }

        // mel 分析（gender flag 为半音偏移，对齐 server_onnx.py 钳位 [-600, 600]；H flag 为高频柔和滚降）
        let gender = flags.get("g").and_then(|v| *v).unwrap_or(0).clamp(-600, 600);
        let h_flag = flags.get("H").and_then(|v| *v).unwrap_or(0);
        let key_shift = gender as f32 / 100.0;
        let mut mel_origin = self.mel_analysis.call_clean(
            &wave,
            key_shift,
            1.0,
            noise_spec.as_deref(),
            self.cfg.denoise_strength,
            h_flag,
        );
        for row in mel_origin.iter_mut() {
            self.mel_analysis.dynamic_range_compression(row);
        }
        let n_mels = mel_origin.len();
        crate::log::info(&format!(
            "mel analysis: {n_mels}x{} (gender={gender}, H={h_flag}, denoise={})",
            mel_origin[0].len(),
            if noise_spec.is_some() { "on" } else { "off" }
        ));

        let thop_origin = self.cfg.origin_hop_size as f32 / sr as f32;
        let thop = self.cfg.hop_size as f32 / sr as f32;
        let t_origin = mel_origin[0].len();
        let mut t_area_origin: Vec<f32> = (0..t_origin).map(|i| i as f32 * thop_origin + thop_origin / 2.0).collect();
        let mut total_time = t_area_origin[t_origin - 1] + thop_origin / 2.0;

        // 修正 UTAU/OpenUtau length 语义：args.length 是总时长（辅音 + 元音），不再重复叠加 consonant
        let vel = 2f32.powf(1.0 - args.velocity / 100.0);
        let cons_out = (con - start) * vel;
        let total_req = (args.length as f32 / 1000.0).max(0.01);
        let vowel_req = (total_req - cons_out).max(0.05);
        let mut stretch_length = (end - con).max(0.02);

        // 智能循环模式（He flag / 全局 loop_mode / 超长拉伸自动启用）：
        // 截取元音稳态核心段并用余弦交叉淡化构建无缝 C1 往返循环
        let need_auto_loop = self.cfg.auto_loop
            && stretch_length >= 0.08
            && vowel_req > stretch_length * self.cfg.auto_loop_ratio;
        if self.cfg.loop_mode || flags.contains_key("He") || need_auto_loop {
            let raw_start = ((con + thop_origin / 2.0) / thop_origin) as usize;
            let raw_end = ((end + thop_origin / 2.0) / thop_origin) as usize;
            let (loop_start, loop_end) = select_stationary_loop_window(&mel_origin, raw_start, raw_end);
            let pad_loop_size = ((vowel_req + 0.15) / thop_origin).ceil() as usize + 1;
            let mut mel_new: Vec<Vec<f32>> = Vec::with_capacity(mel_origin.len());
            for row in &mel_origin {
                let ls = loop_start.min(row.len().saturating_sub(1));
                let le = loop_end.min(row.len()).max((ls + 1).min(row.len()));
                let core = &row[ls..le];
                let l = core.len();
                let mut r = row[..ls].to_vec();
                if l >= 12 {
                    // 较长余弦交叉淡化（约 33% 窗宽，上限 24 帧 ≈ 35ms）消除往返循环时的包络颤动
                    let xf = ((l - 2) / 3).clamp(4, 24);
                    // 对循环主体轻度去线性斜率，让正反向共振峰和能量起伏平稳对齐
                    let mean_v: f32 = core.iter().sum::<f32>() / l as f32;
                    let flat_core: Vec<f32> = core
                        .iter()
                        .enumerate()
                        .map(|(idx, &v)| {
                            let u = idx as f32 / (l - 1) as f32;
                            let lin = core[0] + (core[l - 1] - core[0]) * u;
                            v - 0.55 * (lin - mean_v)
                        })
                        .collect();
                    let blend_in = xf.min(l);
                    for j in 0..blend_in {
                        let a = 0.5 * (1.0 - (std::f32::consts::PI * (j + 1) as f32 / (blend_in + 1) as f32).cos());
                        r.push((1.0 - a) * core[j] + a * flat_core[j]);
                    }
                    let mut cycle = Vec::with_capacity(2 * l - 2 * xf);
                    cycle.extend_from_slice(&flat_core[xf..l - xf]);
                    for j in 0..xf {
                        let a = 0.5 * (1.0 - (std::f32::consts::PI * (j + 1) as f32 / (xf + 1) as f32).cos());
                        cycle.push((1.0 - a) * flat_core[l - xf + j] + a * flat_core[l - 1 - j]);
                    }
                    for idx in (xf..l - xf).rev() {
                        cycle.push(flat_core[idx]);
                    }
                    for j in 0..xf {
                        let a = 0.5 * (1.0 - (std::f32::consts::PI * (j + 1) as f32 / (xf + 1) as f32).cos());
                        cycle.push((1.0 - a) * flat_core[xf - 1 - j] + a * flat_core[j]);
                    }
                    let target_len = ls + pad_loop_size;
                    while r.len() < target_len {
                        let need = target_len - r.len();
                        let take = need.min(cycle.len());
                        r.extend_from_slice(&cycle[..take]);
                    }
                } else {
                    for k in 0..pad_loop_size {
                        let src = if l == 0 {
                            row.len().saturating_sub(1)
                        } else {
                            ls + reflect_tail_idx(k, l)
                        };
                        r.push(row[src]);
                    }
                }
                mel_new.push(r);
            }
            mel_origin = mel_new;
            stretch_length = (pad_loop_size as f32 * thop_origin).max(0.02);
            t_area_origin = (0..mel_origin[0].len()).map(|i| i as f32 * thop_origin + thop_origin / 2.0).collect();
            total_time = t_area_origin[t_area_origin.len() - 1] + thop_origin / 2.0;
        }

        // 拉伸（仅对元音段按 vowel_req 拉伸，避免重复计入辅音导致过度拉伸“卡痰”）
        let scaling_ratio = if stretch_length < vowel_req { vowel_req / stretch_length } else { 1.0 };
        let stretch = |t: f32| if t < vel * con { t / vel } else { con + (t - vel * con) / scaling_ratio };

        let stretched_n_frames = ((con * vel + (total_time - con).max(0.0) * scaling_ratio) / thop) as usize + 1;
        let mut stretched_t_mel: Vec<f32> = (0..stretched_n_frames).map(|i| i as f32 * thop + thop / 2.0).collect();

        let start_left_mel_frames = ((start * vel + thop / 2.0) / thop) as usize;
        let cut_left_mel_frames = if start_left_mel_frames > self.cfg.fill { start_left_mel_frames - self.cfg.fill } else { 0 };
        let end_right_mel_frames = stretched_n_frames.saturating_sub(((vowel_req + con * vel + thop / 2.0) / thop) as usize);
        let cut_right_mel_frames = if end_right_mel_frames > self.cfg.fill { end_right_mel_frames - self.cfg.fill } else { 0 };

        if cut_right_mel_frames > 0 {
            stretched_t_mel.truncate(stretched_n_frames.saturating_sub(cut_right_mel_frames));
        }
        if cut_left_mel_frames > 0 {
            if cut_left_mel_frames >= stretched_t_mel.len() {
                stretched_t_mel.clear();
            } else {
                stretched_t_mel.drain(..cut_left_mel_frames);
            }
        }

        if stretched_t_mel.is_empty() {
            return Err("render range empty (offset/length/velocity parameters invalid)".into());
        }

        let max_t = t_area_origin[t_area_origin.len() - 1];
        let stretch_t_mel: Vec<f32> = stretched_t_mel.iter().map(|&t| stretch(t).clamp(0.0, max_t)).collect();

        let new_start = start * vel - cut_left_mel_frames as f32 * thop;
        let new_end = (vowel_req + con * vel) - cut_left_mel_frames as f32 * thop;

        // mel 抗混叠 + 平滑三次重采样（每行）
        let t_render = stretch_t_mel.len();
        let mut mel_render: Vec<Vec<f32>> = Vec::with_capacity(n_mels);
        for row in &mel_origin {
            mel_render.push(resample_mel_row(&t_area_origin, row, &stretch_t_mel));
        }

        // pitch 时间轴对齐到 mel 帧中心（消除半帧 5.8ms 偏差）
        let t_mel: Vec<f32> = (0..t_render).map(|i| i as f32 * thop + thop * 0.5).collect();
        let mut pitch: Vec<f32> = args
            .pitchbend
            .iter()
            .map(|&c| c as f32 / 100.0 + args.pitch as f32)
            .collect();
        if let Some(t) = flags.get("t").and_then(|v| *v) {
            for p in pitch.iter_mut() { *p += t as f32 / 100.0; }
        }
        let t_pitch: Vec<f32> = (0..pitch.len()).map(|i| 60.0 * i as f32 / (args.tempo * 96.0) + new_start).collect();
        let t_clip: Vec<f32> = t_mel.iter().map(|&t| t.clamp(new_start, t_pitch[t_pitch.len() - 1])).collect();
        let pitch_render = akima_interp1d(&t_pitch, &pitch, &t_clip);
        let f0: Vec<f32> = pitch_render.iter().map(|&p| midi_to_hz(p)).collect();

        // 高音柔化与动态控制（按音高平滑过渡，<= G#4 完全不动）
        let mut post_soft_gain_at_mel = vec![1.0f32; t_render];
        let mut high_soft_applied = false;
        if (self.cfg.high_soft_harsh_db > 0.0 || self.cfg.high_soft_gain_db > 0.0)
            && self.mel_analysis.mel_centers_hz.len() == n_mels
        {
            let mut warm_w = vec![0.0f32; n_mels];
            let mut bell_w = vec![0.0f32; n_mels];
            let ln_650 = 650.0f32.ln();
            let ln_3300 = 3300.0f32.ln();
            for m in 0..n_mels {
                let f = self.mel_analysis.mel_centers_hz[m].max(1.0);
                let lf = f.ln();
                warm_w[m] = (-0.5 * ((lf - ln_650) / 0.55).powi(2)).exp();
                bell_w[m] = (-0.5 * ((lf - ln_3300) / 0.42).powi(2)).exp();
            }
            let db_to_ln = std::f32::consts::LN_10 / 20.0;
            for i in 0..t_render {
                let s = high_soft_factor(
                    pitch_render[i],
                    self.cfg.high_soft_start_midi,
                    self.cfg.high_soft_full_midi,
                );
                if s > 0.0 {
                    high_soft_applied = true;
                    let extra = ((pitch_render[i] - self.cfg.high_soft_full_midi) / 4.0).clamp(0.0, 1.0);
                    let total_gain_db = self.cfg.high_soft_gain_db * s + 1.0 * extra;
                    let mel_drive_db = 0.5 * total_gain_db;
                    post_soft_gain_at_mel[i] = 10f32.powf(-(0.5 * total_gain_db) / 20.0);
                    for m in 0..n_mels {
                        let delta_db = 0.35 * s * warm_w[m]
                            - self.cfg.high_soft_harsh_db * s * bell_w[m]
                            - mel_drive_db;
                        mel_render[m][i] += delta_db * db_to_ln;
                    }
                }
            }
        }
        let _ = high_soft_applied;

        // 全声库通用动态频谱平衡：
        // 1) 多段动态去刺耳/去齿音（1.8-3.0k 上中频、2.6-5.0k 刺耳峰、4.8-9.0k 齿音/金属毛刺）
        //    以各帧 150-1500Hz 主体能量（并锚定本音符元音峰值）为参考，柔和/暗声库 0dB 不误伤，尖刺帧自动压平；
        // 2) 丝滑空气感 high-shelf（7.2k->11.5k 平滑抬升，避开 4.5-7k 刺耳带，仅在空气感偏暗且非齿音帧生效）。
        let deharsh_str = self.cfg.dyn_deharsh.clamp(0.0, 2.0);
        if (deharsh_str > 1e-3 || self.cfg.high_bright_db.abs() > 1e-3)
            && self.mel_analysis.mel_centers_hz.len() == n_mels
            && t_render > 0
        {
            // 音符级绝对能量门控（防止纯静音/底噪切片误触发动态均衡或高频提亮）
            let seg_l = ((start * sr as f32).floor() as usize).min(wave.len());
            let seg_r = ((end * sr as f32).ceil() as usize).min(wave.len()).max(seg_l);
            let seg = &wave[seg_l..seg_r];
            let win_n = (sr / 50).max(1); // 20ms
            let mut note_rms_peak = 0.0f32;
            if !seg.is_empty() {
                if seg.len() <= win_n {
                    let s2: f32 = seg.iter().map(|&v| v * v).sum();
                    note_rms_peak = (s2 / seg.len() as f32).sqrt();
                } else {
                    let step = (win_n / 2).max(1);
                    let mut pos = 0usize;
                    while pos + win_n <= seg.len() {
                        let s2: f32 = seg[pos..pos + win_n].iter().map(|&v| v * v).sum();
                        let r = (s2 / win_n as f32).sqrt();
                        if r > note_rms_peak {
                            note_rms_peak = r;
                        }
                        pos += step;
                    }
                }
            }
            let ref_peak = (wave_max * scale).max(0.10);
            let note_rel_db = 20.0 * (note_rms_peak / ref_peak).max(1e-6).log10();
            let t_abs = ((note_rel_db + 36.0) / 12.0).clamp(0.0, 1.0);
            let note_abs_act = t_abs * t_abs * (3.0 - 2.0 * t_abs);

            if note_abs_act > 0.0 {
                let mut body_bins = Vec::new();
                let mut um_bins = Vec::new();
                let mut hrsh_bins = Vec::new();
                let mut sib_bins = Vec::new();
                let mut air_bins = Vec::new();

                let mut w_um = vec![0.0f32; n_mels];
                let mut w_hrsh = vec![0.0f32; n_mels];
                let mut w_sib = vec![0.0f32; n_mels];
                let mut w_air = vec![0.0f32; n_mels];

                let ln_2300 = 2300.0f32.ln();
                let ln_3650 = 3650.0f32.ln();
                let ln_6500 = 6500.0f32.ln();
                for m in 0..n_mels {
                    let f = self.mel_analysis.mel_centers_hz[m].max(1.0);
                    let lf = f.ln();
                    if (150.0..=1500.0).contains(&f) { body_bins.push(m); }
                    if (1800.0..=3000.0).contains(&f) { um_bins.push(m); }
                    if (2600.0..=5000.0).contains(&f) { hrsh_bins.push(m); }
                    if (4800.0..=9000.0).contains(&f) { sib_bins.push(m); }
                    if (8500.0..=14500.0).contains(&f) { air_bins.push(m); }

                    w_um[m] = (-0.5 * ((lf - ln_2300) / 0.30).powi(2)).exp();
                    w_hrsh[m] = (-0.5 * ((lf - ln_3650) / 0.36).powi(2)).exp();
                    w_sib[m] = (-0.5 * ((lf - ln_6500) / 0.34).powi(2)).exp();

                    // 丝滑空气感从 7.2kHz 起步到 11.5kHz 达满，彻底避开 4.5-7kHz 刺耳齿音带
                    let t_up = ((f - 7200.0) / 4300.0).clamp(0.0, 1.0);
                    let up = t_up * t_up * (3.0 - 2.0 * t_up);
                    let top_taper = 1.0 - 0.45 * ((f - 14000.0) / 2500.0).clamp(0.0, 1.0);
                    w_air[m] = up * top_taper;
                }

                if !body_bins.is_empty() {
                    let mut body_db = vec![0.0f32; t_render];
                    let mut body_peak = f32::NEG_INFINITY;
                    for i in 0..t_render {
                        let b = log_rms_mel_db(&mel_render, &body_bins, i);
                        body_db[i] = b;
                        if b > body_peak {
                            body_peak = b;
                        }
                    }

                    let mut gr_um = vec![0.0f32; t_render];
                    let mut gr_hrsh = vec![0.0f32; t_render];
                    let mut gr_sib = vec![0.0f32; t_render];
                    let mut air_bst = vec![0.0f32; t_render];

                    for i in 0..t_render {
                        let rel_body = body_db[i] - body_peak;
                        let t_voiced = ((rel_body + 32.0) / 16.0).clamp(0.0, 1.0);
                        let voiced_act = t_voiced * t_voiced * (3.0 - 2.0 * t_voiced);
                        // 参考电平锚定在 max(当前帧主体, 本音符峰值 - 10dB)，避免清辅音 s/sh 被误判为无限过载
                        let ref_db = body_db[i].max(body_peak - 10.0);

                        if deharsh_str > 1e-3 {
                            let um_rel = log_rms_mel_db(&mel_render, &um_bins, i) - ref_db;
                            let hrsh_rel = log_rms_mel_db(&mel_render, &hrsh_bins, i) - ref_db;
                            let sib_rel = log_rms_mel_db(&mel_render, &sib_bins, i) - ref_db;

                            gr_um[i] = soft_knee_gr(um_rel, -10.0, 4.0, 0.55, 4.5) * deharsh_str * note_abs_act;
                            gr_hrsh[i] = soft_knee_gr(hrsh_rel, -13.5, 4.0, 0.65, 7.5) * deharsh_str * note_abs_act;
                            gr_sib[i] = soft_knee_gr(sib_rel, -19.5, 4.0, 0.60, 5.5) * deharsh_str * note_abs_act;
                        }

                        if self.cfg.high_bright_db.abs() > 1e-3 && voiced_act > 0.0 {
                            let air_rel = log_rms_mel_db(&mel_render, &air_bins, i) - ref_db;
                            // 仅当空气感偏暗（<-20dB）且当前帧未触发强齿音压制时，给予纯净丝滑高频抬升
                            let air_room = if self.cfg.high_bright_db > 0.0 {
                                ((-20.0 - air_rel) / 8.0).clamp(0.0, 1.0)
                            } else {
                                1.0
                            };
                            let sib_guard = (1.0 - gr_sib[i] / 3.0).clamp(0.0, 1.0);
                            air_bst[i] = self.cfg.high_bright_db * voiced_act * note_abs_act * air_room * sib_guard;
                        }
                    }

                    smooth_5tap_2pass(&mut gr_um);
                    smooth_5tap_2pass(&mut gr_hrsh);
                    smooth_5tap_2pass(&mut gr_sib);
                    smooth_5tap_2pass(&mut air_bst);

                    let db_to_ln = std::f32::consts::LN_10 / 20.0;
                    let max_total_cut = 8.5 * deharsh_str.max(1.0);
                    for i in 0..t_render {
                        let g_um = gr_um[i];
                        let g_hrsh = gr_hrsh[i];
                        let g_sib = gr_sib[i];
                        let a_b = air_bst[i];
                        if g_um > 1e-4 || g_hrsh > 1e-4 || g_sib > 1e-4 || a_b.abs() > 1e-4 {
                            for m in 0..n_mels {
                                let cut = (g_um * w_um[m] + g_hrsh * w_hrsh[m] + g_sib * w_sib[m]).min(max_total_cut);
                                let delta_db = -cut + a_b * w_air[m];
                                if delta_db.abs() > 1e-4 {
                                    mel_render[m][i] += delta_db * db_to_ln;
                                }
                            }
                        }
                    }
                }
            }
        }

        // ── vocoder 推理（mel: [1, T, n_mels] 列主序转置，f0: [1, T]） ──
        let mut mel_flat = Vec::with_capacity(n_mels * t_render);
        for i in 0..t_render {
            for m in 0..n_mels {
                mel_flat.push(mel_render[m][i]);
            }
        }
        let mut inputs: HashMap<&str, ort::value::DynTensor> = HashMap::new();
        inputs.insert(
            "mel",
            ort::value::Tensor::from_array((vec![1i64, t_render as i64, n_mels as i64], mel_flat))
                .map_err(|e| e.to_string())?
                .upcast(),
        );
        inputs.insert(
            "f0",
            ort::value::Tensor::from_array((vec![1i64, t_render as i64], f0)).map_err(|e| e.to_string())?.upcast(),
        );
        let mut session = self.session.lock().map_err(|_| "session lock poisoned")?;
        let t_infer = std::time::Instant::now();
        let outputs = session.run(inputs).map_err(|e| e.to_string())?;
        let (_shape, wav_con) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        crate::log::info(&format!(
            "vocoder infer: {t_render} frames -> {} samples in {:.3}s",
            wav_con.len(), t_infer.elapsed().as_secs_f32()
        ));

        // 切片（防止越界 panic）
        let cut_l = ((new_start.max(0.0) * self.cfg.sample_rate as f32) as usize).min(wav_con.len());
        let cut_r = ((new_end.max(0.0) * self.cfg.sample_rate as f32) as usize)
            .min(wav_con.len())
            .max(cut_l);
        let mut render: Vec<f32> = wav_con[cut_l..cut_r].to_vec();

        // A flag：幅度调制（np.gradient 中心差分 + np.interp 线性插值）
        if let Some(a) = flags.get("A").and_then(|v| *v) {
            if a != 0 && pitch_render.len() > 1 && t_mel.len() > 1 {
                let a_clamped = (a as f32).clamp(-100.0, 100.0);
                let mut deriv = vec![0f32; pitch_render.len()];
                for i in 0..pitch_render.len() {
                    deriv[i] = if i == 0 {
                        (pitch_render[1] - pitch_render[0]) / (t_mel[1] - t_mel[0])
                    } else if i == pitch_render.len() - 1 {
                        (pitch_render[i] - pitch_render[i - 1]) / (t_mel[i] - t_mel[i - 1])
                    } else {
                        (pitch_render[i + 1] - pitch_render[i - 1]) / (t_mel[i + 1] - t_mel[i - 1])
                    };
                }
                let gain_at_mel: Vec<f32> = deriv.iter().map(|&d| 5f32.powf(1e-4 * a_clamped * d)).collect();
                let n_samples = render.len();
                for (n, g) in render.iter_mut().enumerate() {
                    let tt = new_start + (new_end - new_start) * n as f32 / n_samples as f32;
                    *g *= interp1d_linear(&t_mel, &gain_at_mel, &[tt])[0];
                }
            }
        }

        // 高音平滑动态控制（与 A flag 相同时间映射，滑音跨音区无咔哒声）
        if !render.is_empty()
            && t_mel.len() > 1
            && post_soft_gain_at_mel.iter().any(|&g| g < 0.999)
        {
            let n_samples = render.len();
            for (n, s) in render.iter_mut().enumerate() {
                let tt = new_start + (new_end - new_start) * n as f32 / n_samples as f32;
                *s *= interp1d_linear(&t_mel, &post_soft_gain_at_mel, &[tt])[0];
            }
        }

        // 去除微量直流偏移（避免音符拼接时出现低频爆音）
        if !render.is_empty() {
            let mean = render.iter().map(|&v| v as f64).sum::<f64>() / render.len() as f64;
            if mean.abs() > 1e-4 {
                let dc = mean as f32;
                for v in render.iter_mut() {
                    *v -= dc;
                }
            }
        }

        // 恢复 scale + soft clip（留出微量余量避免 OpenUtau 重叠相加时削波失真）
        for v in render.iter_mut() { *v /= scale; }
        let safe_limit = self.cfg.peak_limit.min(0.95);
        let new_max = render.iter().fold(0f32, |a, &v| a.max(v.abs()));
        if new_max > safe_limit {
            let threshold = 0.8f32.min(safe_limit * 0.85);
            for v in render.iter_mut() {
                if v.abs() > threshold {
                    let sign = v.signum();
                    let over = v.abs() - threshold;
                    *v = sign * (threshold + (safe_limit - threshold) * (over / (safe_limit - threshold)).tanh());
                }
            }
            let peak = render.iter().fold(0f32, |a, &v| a.max(v.abs()));
            if peak > safe_limit {
                let k = safe_limit / peak * 0.98;
                for v in render.iter_mut() { *v *= k; }
            }
        }

        let peak = render.iter().fold(0f32, |a, &v| a.max(v.abs()));
        crate::log::info(&format!(
            "render done: {} samples ({:.2}s), peak {:.4}, total {:.3}s",
            render.len(),
            render.len() as f32 / self.cfg.sample_rate as f32,
            peak,
            t_render_start.elapsed().as_secs_f32()
        ));
        Ok(render)
    }
}

pub struct RenderArgs {
    pub in_file: std::path::PathBuf,
    pub out_file: std::path::PathBuf,
    pub pitch: i32,
    pub velocity: f32,
    pub flags: String,
    pub offset: f32,
    pub length: i32,
    pub consonant: f32,
    pub cutoff: f32,
    pub volume: f32,
    pub modulation: f32,
    pub tempo: f32,
    pub pitchbend: Vec<i32>,
}

fn split_wav_paths(file_part: &str) -> Result<(String, String), String> {
    let bytes = file_part.as_bytes();
    let mut candidates = Vec::new();
    if bytes.len() >= 5 {
        for i in 0..=bytes.len() - 5 {
            if bytes[i] == b'.'
                && bytes[i + 1].eq_ignore_ascii_case(&b'w')
                && bytes[i + 2].eq_ignore_ascii_case(&b'a')
                && bytes[i + 3].eq_ignore_ascii_case(&b'v')
                && bytes[i + 4] == b' '
            {
                let left = file_part[..i + 4].trim_matches('"');
                let right = file_part[i + 5..].trim_matches('"');
                if !left.is_empty() && !right.is_empty() {
                    candidates.push((left.to_string(), right.to_string()));
                }
            }
        }
    }
    if let Some(found) = candidates.iter().find(|(l, _)| Path::new(l).exists()) {
        return Ok(found.clone());
    }
    if let Some(first) = candidates.into_iter().next() {
        return Ok(first);
    }
    Err(format!("cannot split in_file/out_file paths: {file_part}"))
}

impl RenderArgs {
    /// 从 HTTP 参数串构造（与 server_onnx.py 的 split_arguments 对齐）
    /// 保留空 flags，并支持路径中包含空格与中文
    /// 格式：in_file out_file pitch velocity flags offset length consonant cutoff volume modulation tempo pitch_string
    pub fn from_str(s: &str) -> Result<RenderArgs, String> {
        let s = s.trim_matches(|c| c == '\r' || c == '\n');
        let parts: Vec<&str> = s.split(' ').collect();
        if parts.len() < 13 {
            return Err(format!("expected >=13 args, got {}: {s}", parts.len()));
        }
        let n = parts.len();
        let file_part = parts[..n - 11].join(" ");
        let (in_str, out_str) = split_wav_paths(&file_part)?;
        let in_file = std::path::PathBuf::from(in_str);
        let out_file = std::path::PathBuf::from(out_str);
        let pitch = note_to_midi(parts[n - 11])?;
        let velocity: f32 = parts[n - 10].parse().map_err(|_| format!("bad velocity: {}", parts[n - 10]))?;
        let flags = parts[n - 9].to_string();
        let offset: f32 = parts[n - 8].parse().map_err(|_| format!("bad offset: {}", parts[n - 8]))?;
        let length: i32 = parts[n - 7]
            .parse::<f32>()
            .map(|v| v.round() as i32)
            .map_err(|_| format!("bad length: {}", parts[n - 7]))?;
        let consonant: f32 = parts[n - 6].parse().map_err(|_| format!("bad consonant: {}", parts[n - 6]))?;
        let cutoff: f32 = parts[n - 5].parse().map_err(|_| format!("bad cutoff: {}", parts[n - 5]))?;
        let volume: f32 = parts[n - 4].parse().map_err(|_| format!("bad volume: {}", parts[n - 4]))?;
        let modulation: f32 = parts[n - 3].parse().map_err(|_| format!("bad modulation: {}", parts[n - 3]))?;
        let tempo: f32 = parts[n - 2]
            .trim_start_matches('!')
            .parse()
            .map_err(|_| format!("bad tempo: {}", parts[n - 2]))?;
        let pitchbend = pitch_string_to_cents(parts[n - 1])?;
        Ok(RenderArgs {
            in_file, out_file, pitch, velocity, flags, offset, length,
            consonant, cutoff, volume, modulation, tempo, pitchbend,
        })
    }
}

pub fn save_wav(path: &Path, x: &[f32], sample_rate: usize) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sample_rate as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).map_err(|e| e.to_string())?;
    for &v in x {
        let s = (v.clamp(-1.0, 1.0) * 32767.0) as i16;
        writer.write_sample(s).map_err(|e| e.to_string())?;
    }
    writer.finalize().map_err(|e| e.to_string())
}
