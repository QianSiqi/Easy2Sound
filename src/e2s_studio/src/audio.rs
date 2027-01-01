// rodio audio playback & pitch preview thread
// Uses lock-free AtomicU64 sample-accurate ClockedSource counter (zero drift on underrun, O(1) UI read).
// Persistent preview_sink prevents WASAPI teardown crashes during rapid note dragging.
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use e2s_engine::pitch::midi_to_hz;
use rodio::buffer::SamplesBuffer;
use rodio::{OutputStream, Sink, Source};

/// Shared lock-free live mix parameters for a single track stem.
struct LiveTrackParams {
    gain_bits: AtomicU32,
    pan_bits: AtomicU32,
}

impl LiveTrackParams {
    fn new(gain: f32, pan: f32) -> Self {
        Self {
            gain_bits: AtomicU32::new(gain.to_bits()),
            pan_bits: AtomicU32::new(pan.to_bits()),
        }
    }
    #[inline]
    fn get(&self) -> (f32, f32) {
        let g = f32::from_bits(self.gain_bits.load(Ordering::Relaxed));
        let p = f32::from_bits(self.pan_bits.load(Ordering::Relaxed));
        (
            if g.is_finite() { g.clamp(0.0, 4.0) } else { 1.0 },
            if p.is_finite() { p.clamp(-1.0, 1.0) } else { 0.0 },
        )
    }
    #[inline]
    fn set(&self, gain: f32, pan: f32) {
        self.gain_bits.store(gain.clamp(0.0, 4.0).to_bits(), Ordering::Relaxed);
        self.pan_bits.store(pan.clamp(-1.0, 1.0).to_bits(), Ordering::Relaxed);
    }
}

#[inline]
fn stem_lr_gains(gain: f32, pan: f32, is_audio_balance: bool) -> (f32, f32) {
    if is_audio_balance {
        let bl = if pan <= 0.0 { 1.0 } else { (1.0 - pan).clamp(0.0, 1.0) } * gain;
        let br = if pan >= 0.0 { 1.0 } else { (1.0 + pan).clamp(0.0, 1.0) } * gain;
        (bl, br)
    } else {
        let angle = (pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
        (
            angle.cos() * std::f32::consts::SQRT_2 * gain,
            angle.sin() * std::f32::consts::SQRT_2 * gain,
        )
    }
}

#[inline]
fn soft_ceiling_sample(x: f32) -> f32 {
    const THRESH: f32 = 0.88;
    const HEADROOM: f32 = 0.08;
    let a = x.abs();
    if a > THRESH {
        let sign = if x >= 0.0 { 1.0 } else { -1.0 };
        sign * (THRESH + HEADROOM * ((a - THRESH) / HEADROOM).tanh())
    } else {
        x
    }
}

struct LiveStemChunk {
    params: Arc<LiveTrackParams>,
    is_audio_balance: bool,
    pcm: Vec<f32>, // interleaved stereo
    cur_gl: f32,
    cur_gr: f32,
}

/// Real-time lock-free stereo stem mixer source.
/// Allows live per-track Volume, Pan, Mute, and Solo updates with ~3ms smoothing (zero zipper noise)
/// while maintaining the exact hardware sample-clock counter.
struct LiveMixerSource {
    stems: Vec<LiveStemChunk>,
    frame_idx: usize,
    total_frames: usize,
    out_ch: u8, // 0 = emit L, 1 = emit R
    pending_r: f32,
    sr: u32,
    played_samples: Arc<AtomicU64>,
    pending_samples: u64,
}

impl LiveMixerSource {
    fn new(stems: Vec<LiveStemChunk>, sr: u32, played_samples: Arc<AtomicU64>) -> Self {
        let total_frames = stems.iter().map(|s| s.pcm.len() / 2).max().unwrap_or(0);
        Self {
            stems,
            frame_idx: 0,
            total_frames,
            out_ch: 0,
            pending_r: 0.0,
            sr: sr.max(1),
            played_samples,
            pending_samples: 0,
        }
    }

    #[inline]
    fn flush_pending(&mut self) {
        if self.pending_samples > 0 {
            self.played_samples.fetch_add(self.pending_samples, Ordering::Relaxed);
            self.pending_samples = 0;
        }
    }
}

impl Iterator for LiveMixerSource {
    type Item = f32;

    #[inline]
    fn next(&mut self) -> Option<f32> {
        if self.out_ch == 1 {
            self.out_ch = 0;
            self.pending_samples += 1;
            if self.pending_samples >= 256 {
                self.flush_pending();
            }
            return Some(self.pending_r);
        }
        if self.frame_idx >= self.total_frames {
            self.flush_pending();
            return None;
        }
        let fi = self.frame_idx;
        let mut l = 0.0_f32;
        let mut r = 0.0_f32;
        // ~3ms 1-pole gain smoother at 44.1kHz prevents clicks/zipper noise while turning knobs
        const SMOOTH: f32 = 0.008;
        for s in &mut self.stems {
            let (g, p) = s.params.get();
            let (tgl, tgr) = stem_lr_gains(g, p, s.is_audio_balance);
            s.cur_gl += (tgl - s.cur_gl) * SMOOTH;
            s.cur_gr += (tgr - s.cur_gr) * SMOOTH;
            let base = fi * 2;
            if base + 1 < s.pcm.len() {
                l += s.pcm[base] * s.cur_gl;
                r += s.pcm[base + 1] * s.cur_gr;
            }
        }
        self.frame_idx += 1;
        self.out_ch = 1;
        self.pending_r = soft_ceiling_sample(r);
        self.pending_samples += 1;
        Some(soft_ceiling_sample(l))
    }
}

impl Drop for LiveMixerSource {
    fn drop(&mut self) {
        self.flush_pending();
    }
}

impl Source for LiveMixerSource {
    #[inline]
    fn current_frame_len(&self) -> Option<usize> {
        let rem = self.total_frames.saturating_sub(self.frame_idx) * 2 + usize::from(self.out_ch == 1);
        Some(rem)
    }

    #[inline]
    fn channels(&self) -> u16 {
        2
    }

    #[inline]
    fn sample_rate(&self) -> u32 {
        self.sr
    }

    #[inline]
    fn total_duration(&self) -> Option<Duration> {
        Some(Duration::from_secs_f64(self.total_frames as f64 / self.sr.max(1) as f64))
    }
}

/// Wraps a `SamplesBuffer<f32>` and increments a shared atomic sample counter as the
/// audio hardware callback actually consumes samples (batched every 256 samples for ~0% overhead).
struct ClockedSource {
    inner: SamplesBuffer<f32>,
    played_samples: Arc<AtomicU64>,
    pending: u64,
    flush_every: u64,
}

impl ClockedSource {
    fn new(inner: SamplesBuffer<f32>, played_samples: Arc<AtomicU64>) -> Self {
        Self {
            inner,
            played_samples,
            pending: 0,
            flush_every: 256,
        }
    }

    #[inline]
    fn flush_pending(&mut self) {
        if self.pending > 0 {
            self.played_samples.fetch_add(self.pending, Ordering::Relaxed);
            self.pending = 0;
        }
    }
}

impl Iterator for ClockedSource {
    type Item = f32;

    #[inline]
    fn next(&mut self) -> Option<f32> {
        match self.inner.next() {
            Some(s) => {
                self.pending += 1;
                if self.pending >= self.flush_every {
                    self.flush_pending();
                }
                Some(s)
            }
            None => {
                self.flush_pending();
                None
            }
        }
    }
}

impl Drop for ClockedSource {
    fn drop(&mut self) {
        self.flush_pending();
    }
}

impl Source for ClockedSource {
    #[inline]
    fn current_frame_len(&self) -> Option<usize> {
        self.inner.current_frame_len()
    }

    #[inline]
    fn channels(&self) -> u16 {
        self.inner.channels()
    }

    #[inline]
    fn sample_rate(&self) -> u32 {
        self.inner.sample_rate()
    }

    #[inline]
    fn total_duration(&self) -> Option<Duration> {
        self.inner.total_duration()
    }
}

enum AudioCmd {
    StartStream { pcm: Vec<f32>, sr: u32, channels: u16, start_ms: f32, total_dur_ms: f32, volume: f32 },
    AppendStream { pcm: Vec<f32>, sr: u32, channels: u16 },
    StartStemStream { stems: Vec<(u64, bool, Vec<f32>)>, sr: u32, start_ms: f32, total_dur_ms: f32, volume: f32 },
    AppendStemStream { stems: Vec<(u64, bool, Vec<f32>)>, sr: u32 },
    FinishStream,
    Stop,
    SetVolume(f32),
    PreviewPitch { midi: i32, volume: f32 },
    HoldPitch { midi: i32, volume: f32 },
    ReleasePitch,
    Shutdown,
}

/// Lock-free persistent piano preview oscillator state (never calls `sink.clear()`, zero clicks/buzz).
struct HoldSynthState {
    mode: std::sync::atomic::AtomicU8, // 0=release/idle, 1=hold sustain, 2=one-shot preview
    freq_bits: AtomicU32,
    vol_bits: AtomicU32,
    trigger: AtomicU64,
}

impl HoldSynthState {
    fn new(freq: f32, vol: f32, mode: u8) -> Self {
        Self {
            mode: std::sync::atomic::AtomicU8::new(mode),
            freq_bits: AtomicU32::new(freq.to_bits()),
            vol_bits: AtomicU32::new(vol.to_bits()),
            trigger: AtomicU64::new(1),
        }
    }
}

/// Native-sample-rate, f64-phase, click-free warm piano preview oscillator.
/// Bypasses rodio's linear SampleRateConverter & ChannelCountConverter to eliminate resampling buzz.
struct HoldPitchSource {
    state: Arc<HoldSynthState>,
    sr: u32,
    channels: u16,
    ch_idx: u16,
    cur_sample: f32,
    phase: f64,
    cur_freq: f64,
    env: f64,
    harm_env: f64,
    oneshot_t: f64,
    last_trigger: u64,
    glide_alpha: f64,
    atk_step: f64,
    rel_step: f64,
    harm_decay: f64,
}

impl HoldPitchSource {
    fn new(state: Arc<HoldSynthState>, sr: u32, channels: u16, init_freq: f32) -> Self {
        let sr = sr.max(8000);
        let sr_f = sr as f64;
        Self {
            state,
            sr,
            channels: channels.clamp(1, 2),
            ch_idx: 0,
            cur_sample: 0.0,
            phase: 0.0,
            cur_freq: init_freq.max(20.0) as f64,
            env: 0.0,
            harm_env: 1.0,
            oneshot_t: 0.0,
            last_trigger: 0,
            glide_alpha: 1.0 - (-1.0 / (sr_f * 0.0045)).exp(),
            atk_step: 1.0 / (sr_f * 0.010),
            rel_step: 1.0 / (sr_f * 0.048),
            harm_decay: (-1.0 / (sr_f * 0.45)).exp(),
        }
    }
}

impl Iterator for HoldPitchSource {
    type Item = f32;

    #[inline]
    fn next(&mut self) -> Option<f32> {
        if self.ch_idx > 0 {
            self.ch_idx += 1;
            if self.ch_idx >= self.channels {
                self.ch_idx = 0;
            }
            return Some(self.cur_sample);
        }

        let mode = self.state.mode.load(Ordering::Relaxed);
        let trig = self.state.trigger.load(Ordering::Relaxed);
        let tgt_freq = (f32::from_bits(self.state.freq_bits.load(Ordering::Relaxed)) as f64).clamp(20.0, 8000.0);
        let vol = (f32::from_bits(self.state.vol_bits.load(Ordering::Relaxed)) as f64).clamp(0.0, 2.0);

        if trig != self.last_trigger {
            self.last_trigger = trig;
            self.oneshot_t = 0.0;
            self.harm_env = 1.0;
            // Snap cleanly to target pitch when re-triggered from silence (no unwanted swoop)
            if self.env < 0.01 {
                self.cur_freq = tgt_freq;
                self.phase = 0.0;
            }
        }

        let amp = match mode {
            1 => {
                // Smooth hold sustain (cosine-curved attack avoids edge click)
                self.env = (self.env + self.atk_step).min(1.0);
                self.harm_env *= self.harm_decay;
                let shaped = 0.5 * (1.0 - (std::f64::consts::PI * self.env).cos());
                shaped * 0.22
            }
            2 => {
                // One-shot note click/drag preview (~240ms warm decay)
                self.oneshot_t += 1.0 / self.sr as f64;
                let atk = (self.oneshot_t / 0.008).min(1.0);
                let atk_s = 0.5 * (1.0 - (std::f64::consts::PI * atk).cos());
                let dec = (-self.oneshot_t * 11.0).exp();
                let target_e = atk_s * dec;
                self.env += (target_e - self.env) * 0.08;
                self.harm_env = dec;
                if self.oneshot_t > 0.42 && self.env < 1e-4 {
                    self.env = 0.0;
                    self.state.mode.store(0, Ordering::Relaxed);
                }
                self.env * 0.26
            }
            _ => {
                // Smooth release fade to exact digital silence (keeps source alive, zero sink.clear pops)
                if self.env <= 1e-5 {
                    self.env = 0.0;
                    self.cur_sample = 0.0;
                    if self.channels > 1 {
                        self.ch_idx = 1;
                    }
                    return Some(0.0);
                }
                self.env = (self.env - self.rel_step).max(0.0);
                let shaped = 0.5 * (1.0 - (std::f64::consts::PI * self.env).cos());
                shaped * 0.22
            }
        };

        self.cur_freq += (tgt_freq - self.cur_freq) * self.glide_alpha;
        self.phase += self.cur_freq / self.sr as f64;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
        }
        let w = self.phase * std::f64::consts::TAU;
        // Warm sine-dominant timbre; upper partials gently taper away on sustain to avoid electric buzz
        let h2 = 0.13 * self.harm_env;
        let h3 = 0.02 * self.harm_env * self.harm_env;
        let s = 0.85 * w.sin() + h2 * (2.0 * w).sin() + h3 * (3.0 * w).sin();
        self.cur_sample = (s * amp * vol) as f32;
        if self.channels > 1 {
            self.ch_idx = 1;
        }
        Some(self.cur_sample)
    }
}

impl Source for HoldPitchSource {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }
    fn channels(&self) -> u16 {
        self.channels
    }
    fn sample_rate(&self) -> u32 {
        self.sr
    }
    fn total_duration(&self) -> Option<Duration> {
        None
    }
}

#[derive(Clone, Copy, Debug)]
struct PlayState {
    start_ms: f32,
    duration_ms: f32,
    sr: u32,
    channels: u16,
    active: bool,
}

pub struct AudioPlayer {
    tx: Sender<AudioCmd>,
    playing: Arc<AtomicBool>,
    played_samples: Arc<AtomicU64>,
    state: Arc<Mutex<PlayState>>,
    track_mix: Arc<Mutex<HashMap<u64, Arc<LiveTrackParams>>>>,
    pub available: Arc<AtomicBool>,
    last_preview: Mutex<Option<(i32, Instant)>>,
    handle: Option<JoinHandle<()>>,
}

impl AudioPlayer {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let playing = Arc::new(AtomicBool::new(false));
        let played_samples = Arc::new(AtomicU64::new(0));
        let track_mix: Arc<Mutex<HashMap<u64, Arc<LiveTrackParams>>>> = Arc::new(Mutex::new(HashMap::new()));
        let available = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(PlayState {
            start_ms: 0.0,
            duration_ms: 0.0,
            sr: 44100,
            channels: 2,
            active: false,
        }));

        let playing_bg = Arc::clone(&playing);
        let played_bg = Arc::clone(&played_samples);
        let state_bg = Arc::clone(&state);
        let mix_bg = Arc::clone(&track_mix);
        let available_bg = Arc::clone(&available);

        let handle = std::thread::Builder::new()
            .name("e2s-audio".into())
            .spawn(move || {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    audio_thread(rx, playing_bg, played_bg, state_bg, mix_bg, available_bg)
                }));
                if res.is_err() {
                    e2s_engine::log::error("audio thread panicked safely and stopped");
                }
            })
            .ok();

        Self {
            tx,
            playing,
            played_samples,
            state,
            track_mix,
            available,
            last_preview: Mutex::new(None),
            handle,
        }
    }

    pub fn play_pcm(&self, pcm: Vec<f32>, sr: u32, channels: u16, start_ms: f32, volume: f32) {
        let ch = channels.max(1) as usize;
        let duration = if sr > 0 { pcm.len() as f32 / ch as f32 * 1000.0 / sr as f32 } else { 0.0 };
        self.start_stream(pcm, sr, channels, start_ms, duration, volume);
        self.finish_stream();
    }

    /// Update a track's live gain (linear) and pan (-1..1) with zero latency during playback.
    pub fn set_track_mix(&self, track_key: u64, gain: f32, pan: f32) {
        if let Ok(mut map) = self.track_mix.lock() {
            if let Some(p) = map.get(&track_key) {
                p.set(gain, pan);
            } else {
                map.insert(track_key, Arc::new(LiveTrackParams::new(gain, pan)));
            }
        }
    }

    pub fn start_stem_stream(
        &self,
        stems: Vec<(u64, bool, Vec<f32>)>,
        sr: u32,
        start_ms: f32,
        total_dur_ms: f32,
        volume: f32,
    ) {
        let _ = self.tx.send(AudioCmd::StartStemStream {
            stems,
            sr,
            start_ms,
            total_dur_ms,
            volume,
        });
    }

    pub fn append_stem_stream(&self, stems: Vec<(u64, bool, Vec<f32>)>, sr: u32) {
        let _ = self.tx.send(AudioCmd::AppendStemStream { stems, sr });
    }

    pub fn start_stream(
        &self,
        pcm: Vec<f32>,
        sr: u32,
        channels: u16,
        start_ms: f32,
        total_dur_ms: f32,
        volume: f32,
    ) {
        let _ = self.tx.send(AudioCmd::StartStream {
            pcm,
            sr,
            channels: channels.max(1),
            start_ms,
            total_dur_ms,
            volume,
        });
    }

    pub fn append_stream(&self, pcm: Vec<f32>, sr: u32, channels: u16) {
        let _ = self.tx.send(AudioCmd::AppendStream {
            pcm,
            sr,
            channels: channels.max(1),
        });
    }

    pub fn finish_stream(&self) {
        let _ = self.tx.send(AudioCmd::FinishStream);
    }

    pub fn stop(&self) {
        self.playing.store(false, Ordering::Relaxed);
        self.played_samples.store(0, Ordering::Relaxed);
        if let Ok(mut st) = self.state.lock() {
            st.active = false;
        }
        let _ = self.tx.send(AudioCmd::Stop);
    }

    pub fn set_volume(&self, vol: f32) {
        let _ = self.tx.send(AudioCmd::SetVolume(vol));
    }

    pub fn preview_pitch(&self, midi: i32, volume: f32) {
        let safe_midi = midi.clamp(12, 120);
        let now = Instant::now();
        if let Ok(mut lp) = self.last_preview.lock() {
            if let Some((last_m, t0)) = *lp {
                if now.duration_since(t0) < Duration::from_millis(32) && last_m == safe_midi {
                    return;
                }
                if now.duration_since(t0) < Duration::from_millis(24) {
                    return;
                }
            }
            *lp = Some((safe_midi, now));
        }
        let _ = self.tx.send(AudioCmd::PreviewPitch {
            midi: safe_midi,
            volume: if volume.is_finite() { volume } else { 0.8 },
        });
    }

    pub fn hold_pitch(&self, midi: i32, volume: f32) {
        let safe_midi = midi.clamp(12, 120);
        let _ = self.tx.send(AudioCmd::HoldPitch {
            midi: safe_midi,
            volume: if volume.is_finite() { volume } else { 0.8 },
        });
    }

    pub fn release_pitch(&self) {
        let _ = self.tx.send(AudioCmd::ReleasePitch);
    }

    pub fn is_playing(&self) -> bool {
        self.playing.load(Ordering::Relaxed)
    }

    /// Lock-free hardware sample-clock playhead position in milliseconds.
    /// Zero drift even if a streamed chunk stalls / underruns.
    pub fn current_playhead_ms(&self) -> Option<f32> {
        if !self.is_playing() {
            return None;
        }
        let st = self.state.lock().ok()?;
        if !st.active || st.sr == 0 {
            return None;
        }
        let samples = self.played_samples.load(Ordering::Relaxed);
        let frames = samples as f64 / st.channels.max(1) as f64;
        let elapsed_ms = (frames * 1000.0 / st.sr as f64) as f32;
        if elapsed_ms >= st.duration_ms + 40.0 {
            None
        } else {
            Some(st.start_ms + elapsed_ms.min(st.duration_ms))
        }
    }
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        let _ = self.tx.send(AudioCmd::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn build_stem_chunks(
    raw: Vec<(u64, bool, Vec<f32>)>,
    mix_map: &Arc<Mutex<HashMap<u64, Arc<LiveTrackParams>>>>,
) -> Vec<LiveStemChunk> {
    let mut guard = mix_map.lock().ok();
    let mut out = Vec::with_capacity(raw.len());
    for (key, is_audio_balance, pcm) in raw {
        let params = if let Some(ref mut m) = guard {
            Arc::clone(m.entry(key).or_insert_with(|| Arc::new(LiveTrackParams::new(1.0, 0.0))))
        } else {
            Arc::new(LiveTrackParams::new(1.0, 0.0))
        };
        let (g, p) = params.get();
        let (cur_gl, cur_gr) = stem_lr_gains(g, p, is_audio_balance);
        out.push(LiveStemChunk {
            params,
            is_audio_balance,
            pcm,
            cur_gl,
            cur_gr,
        });
    }
    out
}

fn audio_thread(
    rx: Receiver<AudioCmd>,
    playing: Arc<AtomicBool>,
    played_samples: Arc<AtomicU64>,
    state: Arc<Mutex<PlayState>>,
    track_mix: Arc<Mutex<HashMap<u64, Arc<LiveTrackParams>>>>,
    available: Arc<AtomicBool>,
) {
    let disable_audio = std::env::var("E2S_NO_AUDIO")
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"))
        .unwrap_or(false);
    if disable_audio {
        e2s_engine::log::trace_sync("audio: disabled by E2S_NO_AUDIO=1");
        e2s_engine::log::info("audio output disabled by E2S_NO_AUDIO=1");
        return;
    }

    e2s_engine::log::trace_sync("audio: OutputStream::try_default start");
    let (out_sr, out_ch) = {
        use rodio::cpal::traits::HostTrait;
        use rodio::DeviceTrait;
        rodio::cpal::default_host()
            .default_output_device()
            .and_then(|d| d.default_output_config().ok())
            .map(|c| (c.sample_rate().0.max(8000), c.channels().clamp(1, 2)))
            .unwrap_or((44100, 2))
    };
    let stream_res = OutputStream::try_default();
    let (_stream, handle) = match stream_res {
        Ok(pair) => {
            available.store(true, Ordering::Relaxed);
            e2s_engine::log::trace_sync(&format!("audio: OutputStream::try_default ok sr={out_sr} ch={out_ch}"));
            pair
        }
        Err(e) => {
            available.store(false, Ordering::Relaxed);
            e2s_engine::log::trace_sync(&format!("audio: OutputStream unavailable: {e}"));
            e2s_engine::log::warn(&format!("audio output unavailable: {e}"));
            return;
        }
    };

    let mut current_sink: Option<Sink> = None;
    let mut current_clock: Option<Arc<AtomicU64>> = None;
    // Lazy preview sink: avoid keeping an idle WASAPI stream open before any note is clicked
    let mut preview_sink: Option<Sink> = None;
    let mut hold_state: Option<Arc<HoldSynthState>> = None;
    let mut streaming_active = false;
    let mut last_hb = Instant::now();

    loop {
        match rx.recv_timeout(Duration::from_millis(40)) {
            Ok(AudioCmd::StartStream { pcm, sr, channels, start_ms, total_dur_ms, volume }) => {
                if let Some(s) = current_sink.take() {
                    s.stop();
                }
                if pcm.is_empty() || sr == 0 {
                    streaming_active = false;
                    current_clock = None;
                    playing.store(false, Ordering::Relaxed);
                    continue;
                }
                let ch = channels.max(1);
                let frames = pcm.len() / ch as usize;
                let chunk_dur_ms = frames as f32 * 1000.0 / sr as f32;
                let session_clock = Arc::new(AtomicU64::new(0));
                played_samples.store(0, Ordering::Relaxed);
                e2s_engine::log::trace_sync(&format!(
                    "audio: StartStream frames={frames} sr={sr} start={start_ms:.0}ms total={total_dur_ms:.0}ms"
                ));
                match Sink::try_new(&handle) {
                    Ok(sink) => {
                        sink.set_volume(volume.clamp(0.0, 2.0));
                        let buf = SamplesBuffer::new(ch, sr, pcm);
                        sink.append(ClockedSource::new(buf, Arc::clone(&session_clock)));
                        if let Ok(mut st) = state.lock() {
                            st.start_ms = start_ms;
                            st.duration_ms = total_dur_ms.max(chunk_dur_ms);
                            st.sr = sr;
                            st.channels = ch;
                            st.active = true;
                        }
                        current_clock = Some(session_clock);
                        streaming_active = true;
                        playing.store(true, Ordering::Relaxed);
                        current_sink = Some(sink);
                        last_hb = Instant::now();
                        e2s_engine::log::trace_sync("audio: StartStream ok");
                    }
                    Err(e) => {
                        e2s_engine::log::trace_sync(&format!("audio: StartStream sink err: {e}"));
                        e2s_engine::log::warn(&format!("failed to create stream sink: {e}"));
                        streaming_active = false;
                        current_clock = None;
                        playing.store(false, Ordering::Relaxed);
                    }
                }
            }
            Ok(AudioCmd::AppendStream { pcm, sr, channels }) => {
                if let (Some(sink), Some(clock)) = (&current_sink, &current_clock) {
                    if !pcm.is_empty() && sr > 0 {
                        let ch = channels.max(1);
                        let frames = pcm.len() / ch as usize;
                        let buf = SamplesBuffer::new(ch, sr, pcm);
                        sink.append(ClockedSource::new(buf, Arc::clone(clock)));
                        e2s_engine::log::trace_sync(&format!("audio: AppendStream frames={frames}"));
                    }
                }
            }
            Ok(AudioCmd::StartStemStream { stems, sr, start_ms, total_dur_ms, volume }) => {
                if let Some(s) = current_sink.take() {
                    e2s_engine::log::trace_sync("audio: stopping prior sink");
                    s.stop();
                }
                let stem_cnt = stems.len();
                let built = build_stem_chunks(stems, &track_mix);
                let max_frames = built.iter().map(|s| s.pcm.len() / 2).max().unwrap_or(0);
                if max_frames == 0 || sr == 0 {
                    streaming_active = false;
                    current_clock = None;
                    playing.store(false, Ordering::Relaxed);
                    continue;
                }
                let chunk_dur_ms = max_frames as f32 * 1000.0 / sr as f32;
                let session_clock = Arc::new(AtomicU64::new(0));
                played_samples.store(0, Ordering::Relaxed);
                e2s_engine::log::trace_sync(&format!(
                    "audio: StartStemStream stems={stem_cnt} frames={max_frames} sr={sr} start={start_ms:.0}ms total={total_dur_ms:.0}ms"
                ));
                match Sink::try_new(&handle) {
                    Ok(sink) => {
                        sink.set_volume(volume.clamp(0.0, 2.0));
                        sink.append(LiveMixerSource::new(built, sr, Arc::clone(&session_clock)));
                        if let Ok(mut st) = state.lock() {
                            st.start_ms = start_ms;
                            st.duration_ms = total_dur_ms.max(chunk_dur_ms);
                            st.sr = sr;
                            st.channels = 2;
                            st.active = true;
                        }
                        current_clock = Some(session_clock);
                        streaming_active = true;
                        playing.store(true, Ordering::Relaxed);
                        current_sink = Some(sink);
                        last_hb = Instant::now();
                        e2s_engine::log::trace_sync("audio: StartStemStream ok");
                    }
                    Err(e) => {
                        e2s_engine::log::trace_sync(&format!("audio: StartStemStream sink err: {e}"));
                        e2s_engine::log::warn(&format!("failed to create live stem sink: {e}"));
                        streaming_active = false;
                        current_clock = None;
                        playing.store(false, Ordering::Relaxed);
                    }
                }
            }
            Ok(AudioCmd::AppendStemStream { stems, sr }) => {
                if let (Some(sink), Some(clock)) = (&current_sink, &current_clock) {
                    let stem_cnt = stems.len();
                    let built = build_stem_chunks(stems, &track_mix);
                    let max_frames = built.iter().map(|s| s.pcm.len() / 2).max().unwrap_or(0);
                    if max_frames > 0 && sr > 0 {
                        sink.append(LiveMixerSource::new(built, sr, Arc::clone(clock)));
                        e2s_engine::log::trace_sync(&format!(
                            "audio: AppendStemStream stems={stem_cnt} frames={max_frames}"
                        ));
                    }
                }
            }
            Ok(AudioCmd::FinishStream) => {
                streaming_active = false;
                e2s_engine::log::trace_sync("audio: FinishStream");
            }
            Ok(AudioCmd::Stop) => {
                streaming_active = false;
                if let Some(s) = current_sink.take() {
                    e2s_engine::log::trace_sync("audio: Stop sink");
                    s.stop();
                }
                current_clock = None;
                playing.store(false, Ordering::Relaxed);
                played_samples.store(0, Ordering::Relaxed);
                if let Ok(mut st) = state.lock() {
                    st.active = false;
                }
            }
            Ok(AudioCmd::SetVolume(vol)) => {
                if let Some(s) = &current_sink {
                    s.set_volume(vol.clamp(0.0, 2.0));
                }
            }
            Ok(AudioCmd::PreviewPitch { midi, volume }) => {
                let freq = midi_to_hz(midi.clamp(12, 120) as f32);
                let vol = volume.clamp(0.0, 2.0);
                if let Some(st) = &hold_state {
                    st.freq_bits.store(freq.to_bits(), Ordering::Relaxed);
                    st.vol_bits.store(vol.to_bits(), Ordering::Relaxed);
                    st.mode.store(2, Ordering::Relaxed);
                    st.trigger.fetch_add(1, Ordering::Relaxed);
                } else {
                    if preview_sink.is_none() {
                        e2s_engine::log::trace_sync(&format!(
                            "audio: creating lazy preview_sink sr={out_sr} ch={out_ch}"
                        ));
                        preview_sink = Sink::try_new(&handle).ok();
                    }
                    if let Some(sink) = &preview_sink {
                        sink.set_volume(1.0);
                        let st = Arc::new(HoldSynthState::new(freq, vol, 2));
                        sink.append(HoldPitchSource::new(Arc::clone(&st), out_sr, out_ch, freq));
                        sink.play();
                        hold_state = Some(st);
                    }
                }
            }
            Ok(AudioCmd::HoldPitch { midi, volume }) => {
                let freq = midi_to_hz(midi.clamp(12, 120) as f32);
                let vol = volume.clamp(0.0, 2.0);
                if let Some(st) = &hold_state {
                    let prev_mode = st.mode.swap(1, Ordering::Relaxed);
                    st.freq_bits.store(freq.to_bits(), Ordering::Relaxed);
                    st.vol_bits.store(vol.to_bits(), Ordering::Relaxed);
                    if prev_mode != 1 {
                        st.trigger.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    if preview_sink.is_none() {
                        e2s_engine::log::trace_sync(&format!(
                            "audio: creating lazy preview_sink sr={out_sr} ch={out_ch}"
                        ));
                        preview_sink = Sink::try_new(&handle).ok();
                    }
                    if let Some(sink) = &preview_sink {
                        sink.set_volume(1.0);
                        let st = Arc::new(HoldSynthState::new(freq, vol, 1));
                        sink.append(HoldPitchSource::new(Arc::clone(&st), out_sr, out_ch, freq));
                        sink.play();
                        hold_state = Some(st);
                    }
                }
            }
            Ok(AudioCmd::ReleasePitch) => {
                if let Some(st) = &hold_state {
                    st.mode.store(0, Ordering::Relaxed);
                }
            }
            Ok(AudioCmd::Shutdown) => {
                if let Some(st) = &hold_state {
                    st.mode.store(0, Ordering::Relaxed);
                }
                e2s_engine::log::trace_sync("audio: Shutdown");
                if let Some(s) = current_sink.take() {
                    s.stop();
                }
                if let Some(s) = preview_sink.take() {
                    s.stop();
                }
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // Mirror per-session clock into shared AudioPlayer atomic (no stale cross-job bleed!)
                let mut samp = 0u64;
                if let Some(clock) = &current_clock {
                    samp = clock.load(Ordering::Relaxed);
                    played_samples.store(samp, Ordering::Relaxed);
                }
                if let Some(s) = &current_sink {
                    let is_empty = s.empty();
                    if last_hb.elapsed() >= Duration::from_secs(2) {
                        last_hb = Instant::now();
                        e2s_engine::log::trace_sync(&format!(
                            "audio: hb samples={samp} streaming={streaming_active} empty={is_empty}"
                        ));
                    }
                    if !streaming_active && is_empty {
                        e2s_engine::log::trace_sync(&format!("audio: stream drained samples={samp}"));
                        playing.store(false, Ordering::Relaxed);
                        current_sink = None;
                        current_clock = None;
                        if let Ok(mut st) = state.lock() {
                            st.active = false;
                        }
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        // Keep shared sample counter fresh immediately after every command cycle too
        if let Some(clock) = &current_clock {
            played_samples.store(clock.load(Ordering::Relaxed), Ordering::Relaxed);
        }
    }
}
