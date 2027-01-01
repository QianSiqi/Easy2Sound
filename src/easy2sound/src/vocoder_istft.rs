use ort::session::Session;
use rand::Rng;
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::HashMap;
use crate::audio::{SAMPLE_RATE, HOP_LENGTH};

/// Python-compatible NSF excitation and centered 64-point iSTFT synthesis.
pub fn synthesize(session: &mut Session, mel: &[f32], f0: &[f32], bands: usize) -> Result<Vec<f32>, String> {
    let frames = f0.len();
    if frames == 0 { return Ok(Vec::new()); }
    if mel.len() != frames * bands { return Err("iSTFT mel shape mismatch".into()); }
    let samples = frames * HOP_LENGTH;
    let mut source = vec![0.0f32; samples];
    let mut phase = 0.0f64;
    let mut rng = rand::thread_rng();
    for (i, out) in source.iter_mut().enumerate() {
        let pos = i as f64 * (frames - 1) as f64 / (samples - 1).max(1) as f64;
        let left = pos.floor() as usize;
        let right = (left + 1).min(frames - 1);
        let mix = (pos - left as f64) as f32;
        let hz = f0[left] * (1.0 - mix) + f0[right] * mix;
        let uv = (if f0[left] > 40.0 {1.0} else {0.0}) * (1.0-mix)
            + (if f0[right] > 40.0 {1.0} else {0.0}) * mix;
        phase += (2.0 * std::f32::consts::PI * hz / SAMPLE_RATE as f32) as f64;
        let angle = phase as f32;
        let (s, c) = angle.sin_cos();
        let (mut sk, mut ck) = (s, c);
        let mut harmonics = s;
        for k in 2..=24 {
            let next_c = ck * c - sk * s;
            sk = sk * c + ck * s;
            ck = next_c;
            let aa = ((14000.0 - hz * k as f32) / 1500.0).clamp(0.0, 1.0);
            harmonics += sk / (k as f32).powf(0.65) * aa;
        }
        let u1: f32 = rng.gen_range(1e-7..1.0);
        let u2: f32 = rng.gen_range(0.0..1.0);
        let noise = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
        *out = harmonics * 0.12 * uv + noise * (0.002 * uv + 0.02 * (1.0 - uv));
    }
    let mut transposed = vec![0.0; mel.len()];
    for t in 0..frames { for b in 0..bands { transposed[b*frames+t] = mel[t*bands+b]; } }
    let mut inputs: HashMap<&str, ort::value::DynTensor> = HashMap::new();
    inputs.insert("mel", ort::value::Tensor::from_array((vec![1i64,bands as i64,frames as i64],transposed)).map_err(|e|e.to_string())?.upcast());
    inputs.insert("source", ort::value::Tensor::from_array((vec![1i64,1,samples as i64],source)).map_err(|e|e.to_string())?.upcast());
    let outputs = session.run(inputs).map_err(|e| e.to_string())?;
    let (shape, mag) = outputs["mag"].try_extract_tensor::<f32>().map_err(|e|e.to_string())?;
    let (cs, cos) = outputs["cos_p"].try_extract_tensor::<f32>().map_err(|e|e.to_string())?;
    let (ss, sin) = outputs["sin_p"].try_extract_tensor::<f32>().map_err(|e|e.to_string())?;
    if shape.len()!=3 || shape[0]!=1 || shape[1]!=33 || cs!=shape || ss!=shape || shape[2]<=0 { return Err("Invalid iSTFT output shape".into()); }
    let n = shape[2] as usize;
    let window: Vec<f32> = (0..64).map(|i|0.5-0.5*(2.0*std::f32::consts::PI*i as f32/63.0).cos()).collect();
    let mut wav = vec![0.0f32; n*16+64];
    let mut norm = vec![0.0f32; wav.len()];
    let fft = FftPlanner::<f32>::new().plan_fft_inverse(64);
    let mut spectrum = vec![Complex::new(0.0,0.0);64];
    for t in 0..=n {
        let src = t.min(n-1);
        for b in 0..33 { let idx=b*n+src; spectrum[b]=Complex::new(mag[idx]*cos[idx],mag[idx]*sin[idx]); }
        spectrum[0].im=0.0; spectrum[32].im=0.0;
        for b in 1..32 { spectrum[64-b]=spectrum[b].conj(); }
        fft.process(&mut spectrum);
        for j in 0..64 { let idx=t*16+j; wav[idx]+=spectrum[j].re/64.0*window[j]; norm[idx]+=window[j]*window[j]; }
    }
    if samples+32 > wav.len() { return Err("iSTFT output is shorter than requested waveform".into()); }
    Ok((32..samples+32).map(|i|wav[i]/norm[i].max(1e-6)).collect())
}
