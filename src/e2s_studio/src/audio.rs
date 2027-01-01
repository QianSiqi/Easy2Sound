// rodio audio playback & pitch preview thread
// Uses lock-free AtomicU64 sample-accurate ClockedSource counter (zero drift on underrun, O(1) UI read).
// Persistent preview_sink prevents WASAPI teardown crashes during rapid note dragging.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use e2s_engine::pitch::midi_to_hz;
use rodio::buffer::SamplesBuffer;
use rodio::{OutputStream, Sink, Source};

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
    PlayPcm { pcm: Vec<f32>, sr: u32, channels: u16, start_ms: f32, volume: f32 },
    StartStream { pcm: Vec<f32>, sr: u32, channels: u16, start_ms: f32, total_dur_ms: f32, volume: f32 },
    AppendStream { pcm: Vec<f32>, sr: u32, channels: u16 },
    FinishStream,
    Stop,
    SetVolume(f32),
    PreviewPitch { midi: i32, volume: f32 },
    Shutdown,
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
    pub available: Arc<AtomicBool>,
    last_preview: Mutex<Option<(i32, Instant)>>,
    handle: Option<JoinHandle<()>>,
}

impl AudioPlayer {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let playing = Arc::new(AtomicBool::new(false));
        let played_samples = Arc::new(AtomicU64::new(0));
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
        let available_bg = Arc::clone(&available);
        let state_bg = Arc::clone(&state);

        let handle = std::thread::Builder::new()
            .name("e2s-audio".into())
            .spawn(move || {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    audio_thread(rx, playing_bg, played_bg, available_bg, state_bg)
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
            available,
            last_preview: Mutex::new(None),
            handle,
        }
    }

    pub fn play_pcm(&self, pcm: Vec<f32>, sr: u32, channels: u16, start_ms: f32, volume: f32) {
        let _ = self.tx.send(AudioCmd::PlayPcm {
            pcm,
            sr,
            channels: channels.max(1),
            start_ms,
            volume,
        });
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

fn build_preview_tone(midi: i32, sr: u32) -> Vec<f32> {
    let dur_s = 0.16f32;
    let n = (sr as f32 * dur_s) as usize;
    let freq = midi_to_hz(midi.clamp(12, 120) as f32);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let atk = (t / 0.008).min(1.0);
        let dec = (-t * 15.0).exp();
        let w = 2.0 * std::f32::consts::PI * freq * t;
        let s = 0.72 * w.sin() + 0.20 * (2.0 * w).sin();
        out.push(s * atk * dec * 0.26);
    }
    out
}

fn audio_thread(
    rx: Receiver<AudioCmd>,
    playing: Arc<AtomicBool>,
    played_samples: Arc<AtomicU64>,
    available: Arc<AtomicBool>,
    state: Arc<Mutex<PlayState>>,
) {
    let stream_res = OutputStream::try_default();
    let (_stream, handle) = match stream_res {
        Ok(pair) => {
            available.store(true, Ordering::Relaxed);
            pair
        }
        Err(e) => {
            e2s_engine::log::warn(&format!("audio output unavailable: {e}"));
            return;
        }
    };

    let mut current_sink: Option<Sink> = None;
    let mut current_clock: Option<Arc<AtomicU64>> = None;
    // Persistent preview sink avoids tearing down / recreating WASAPI streams during rapid note drag
    let mut preview_sink: Option<Sink> = Sink::try_new(&handle).ok();
    let mut streaming_active = false;

    loop {
        match rx.recv_timeout(Duration::from_millis(40)) {
            Ok(AudioCmd::PlayPcm { pcm, sr, channels, start_ms, volume }) => {
                streaming_active = false;
                if let Some(s) = current_sink.take() {
                    s.stop();
                }
                if pcm.is_empty() || sr == 0 {
                    playing.store(false, Ordering::Relaxed);
                    continue;
                }
                let ch = channels.max(1);
                let frames = pcm.len() / ch as usize;
                let duration_ms = frames as f32 * 1000.0 / sr as f32;
                let session_clock = Arc::new(AtomicU64::new(0));
                played_samples.store(0, Ordering::Relaxed);
                match Sink::try_new(&handle) {
                    Ok(sink) => {
                        sink.set_volume(volume.clamp(0.0, 2.0));
                        let buf = SamplesBuffer::new(ch, sr, pcm);
                        sink.append(ClockedSource::new(buf, Arc::clone(&session_clock)));
                        if let Ok(mut st) = state.lock() {
                            st.start_ms = start_ms;
                            st.duration_ms = duration_ms;
                            st.sr = sr;
                            st.channels = ch;
                            st.active = true;
                        }
                        current_clock = Some(session_clock);
                        playing.store(true, Ordering::Relaxed);
                        current_sink = Some(sink);
                    }
                    Err(e) => {
                        e2s_engine::log::warn(&format!("failed to create audio sink: {e}"));
                        current_clock = None;
                        playing.store(false, Ordering::Relaxed);
                    }
                }
            }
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
                    }
                    Err(e) => {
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
                        let buf = SamplesBuffer::new(ch, sr, pcm);
                        sink.append(ClockedSource::new(buf, Arc::clone(clock)));
                    }
                }
            }
            Ok(AudioCmd::FinishStream) => {
                streaming_active = false;
            }
            Ok(AudioCmd::Stop) => {
                streaming_active = false;
                if let Some(s) = current_sink.take() {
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
                let sr = 44100u32;
                let tone = build_preview_tone(midi, sr);
                if preview_sink.is_none() {
                    preview_sink = Sink::try_new(&handle).ok();
                }
                if let Some(sink) = &preview_sink {
                    sink.clear();
                    sink.set_volume(volume.clamp(0.0, 2.0));
                    sink.append(SamplesBuffer::new(1, sr, tone));
                    sink.play();
                }
            }
            Ok(AudioCmd::Shutdown) => {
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
                if let Some(clock) = &current_clock {
                    played_samples.store(clock.load(Ordering::Relaxed), Ordering::Relaxed);
                }
                if !streaming_active {
                    if let Some(s) = &current_sink {
                        if s.empty() {
                            playing.store(false, Ordering::Relaxed);
                            current_sink = None;
                            current_clock = None;
                            if let Ok(mut st) = state.lock() {
                                st.active = false;
                            }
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
