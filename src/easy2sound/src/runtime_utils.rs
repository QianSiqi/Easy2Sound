use rand::Rng;
use rand::SeedableRng;

pub fn apply_f0_deviation(
    midi_curve: &mut [f32],
    predicted_log_deviation: &[f32],
    voiced: &[f32],
    strength: f32,
    max_cents: f32,
) {
    let n = midi_curve.len();
    if predicted_log_deviation.len() != n || voiced.len() != n {
        return;
    }
    let factor = (1200.0 / 2.0f32.ln()) * strength;
    let mut cents = vec![0.0f32; n];
    for i in 0..n {
        let mut val = predicted_log_deviation[i];
        if val.is_nan() || val.is_infinite() {
            val = 0.0;
        }
        cents[i] = (val * factor).clamp(-max_cents.abs(), max_cents.abs());
    }

    let kernel = [1.0f32 / 9.0, 2.0 / 9.0, 3.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0];

    // Find contiguous voiced segments
    let mut i = 0;
    while i < n {
        if voiced[i] <= 0.5 {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && voiced[i] > 0.5 {
            i += 1;
        }
        let end = i;
        let len = end - start;
        if len == 0 {
            continue;
        }

        // Edge pad by 2
        let mut padded = vec![0.0f32; len + 4];
        padded[0] = cents[start];
        padded[1] = cents[start];
        padded[2..2 + len].copy_from_slice(&cents[start..end]);
        padded[2 + len] = cents[end - 1];
        padded[2 + len + 1] = cents[end - 1];

        // Valid 5-tap convolution
        for j in 0..len {
            let conv = padded[j] * kernel[0]
                + padded[j + 1] * kernel[1]
                + padded[j + 2] * kernel[2]
                + padded[j + 3] * kernel[3]
                + padded[j + 4] * kernel[4];
            midi_curve[start + j] += conv / 100.0;
        }
    }
}

pub fn sample_ot_cfm<F>(
    mut denoiser_fn: F,
    cond: &[f32],
    seq_len: usize,
    _cond_dim: usize,
    out_channels: usize,
    steps: usize,
    temperature: f32,
    seed: Option<u64>,
    init_x: Option<&[f32]>,
    t_start: f32,
    noise_smooth_kernel: usize,
) -> Vec<f32>
where
    F: FnMut(&[f32], f32, &[f32], &mut [f32]),
{
    let total_elements = seq_len * out_channels;
    // Reuse the output buffer for noise. At zero temperature the flow starts
    // directly from the coarse estimate, so no noise buffer is needed.
    let mut x = vec![0.0f32; total_elements];

    if temperature > 0.0 {
        let mut rng: Box<dyn rand::RngCore> = match seed {
            Some(s) => Box::new(rand::rngs::StdRng::seed_from_u64(s)),
            None => Box::new(rand::thread_rng()),
        };

        // Box-Muller standard normal
        let mut i = 0;
        while i < total_elements {
            let u1: f32 = rng.gen_range(1e-7..1.0);
            let u2: f32 = rng.gen_range(0.0..1.0);
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            x[i] = r * theta.cos();
            if i + 1 < total_elements {
                x[i + 1] = r * theta.sin();
            }
            i += 2;
        }

        // Noise smoothing across time axis
        let k = noise_smooth_kernel;
        if k > 1 && seq_len >= k {
            let pad = k / 2;
            let scale = (k as f32).sqrt() / (k as f32);
            for c in 0..out_channels {
                let mut channel_in = Vec::with_capacity(seq_len + 2 * pad);
                for _ in 0..pad {
                    channel_in.push(0.0f32);
                }
                for t in 0..seq_len {
                    channel_in.push(x[t * out_channels + c]);
                }
                for _ in 0..pad {
                    channel_in.push(0.0f32);
                }

                let mut cumsum = vec![0.0f32; channel_in.len() + 1];
                for (idx, &v) in channel_in.iter().enumerate() {
                    cumsum[idx + 1] = cumsum[idx] + v;
                }

                for t in 0..seq_len {
                    let diff = cumsum[t + k] - cumsum[t];
                    x[t * out_channels + c] = diff * scale;
                }
            }
        }

        for v in &mut x {
            *v *= temperature;
        }
    }

    let t0_base = t_start.clamp(0.0, 0.95);
    if let Some(init) = init_x {
        if t0_base > 0.0 && init.len() == total_elements {
            for idx in 0..total_elements {
                x[idx] = t0_base * init[idx] + (1.0 - t0_base) * x[idx];
            }
        }
    }

    let n_steps = steps.max(1);
    let dt = (1.0 - t0_base) / (n_steps as f32);
    let mut velocity = vec![0.0f32; total_elements];

    for step_idx in 0..n_steps {
        let t = t0_base + (step_idx as f32) * dt;
        denoiser_fn(&x, t, cond, &mut velocity);
        for idx in 0..total_elements {
            x[idx] += dt * velocity[idx];
        }
    }

    x
}
