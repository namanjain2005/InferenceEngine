// Numerical edge check for the FlashAttention-2 prefill path. Runs the public
// FP16 prefill entry point against a CPU FP32 reference for small batches that
// cross the 64-row CTA tile, the 32-key K/V tile, and a non-zero start_pos
// (KV-cache growth). This is a diagnostic example, not a Cargo test, because it
// requires a CUDA device.
use cudarc::driver::{CudaContext, CudaStream};
use inference_engine::kernels::ops::{AttentionKernel, PrefillAttentionBackend};
use std::sync::Arc;

fn to_f16(value: f32) -> u16 {
    half::f16::from_f32(value).to_bits()
}

fn from_f16(value: u16) -> f32 {
    half::f16::from_bits(value).to_f32()
}

#[allow(clippy::too_many_arguments)]
fn reference(
    q: &[f32],
    k: &[u16],
    v: &[u16],
    batch: usize,
    start_pos: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let kv_dim = kv_heads * head_dim;
    let heads_per_kv = q_heads / kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut output = vec![0.0f32; batch * q_heads * head_dim];
    for row in 0..batch {
        let key_count = start_pos + row + 1;
        for head in 0..q_heads {
            let kv_head = head / heads_per_kv;
            let mut scores = vec![0.0f32; key_count];
            let mut max_score = f32::NEG_INFINITY;
            for key in 0..key_count {
                let mut dot = 0.0f32;
                for dim in 0..head_dim {
                    dot += q[(row * q_heads + head) * head_dim + dim]
                        * from_f16(k[key * kv_dim + kv_head * head_dim + dim]);
                }
                scores[key] = dot * scale;
                max_score = max_score.max(scores[key]);
            }
            let mut sum = 0.0f32;
            for score in &mut scores {
                *score = (*score - max_score).exp();
                sum += *score;
            }
            for dim in 0..head_dim {
                let mut value = 0.0f32;
                for key in 0..key_count {
                    value += scores[key] * from_f16(v[key * kv_dim + kv_head * head_dim + dim]);
                }
                output[(row * q_heads + head) * head_dim + dim] = value / sum;
            }
        }
    }
    output
}

#[allow(clippy::too_many_arguments)]
fn check(
    attention: &AttentionKernel,
    stream: &Arc<CudaStream>,
    backend: PrefillAttentionBackend,
    name: &str,
    batch: usize,
    start_pos: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<f64, Box<dyn std::error::Error>> {
    let total = start_pos + batch;
    let kv_dim = kv_heads * head_dim;
    let q_host: Vec<f32> = (0..batch * q_heads * head_dim)
        .map(|i| ((i * 37 % 211) as f32 - 105.0) / 128.0)
        .collect();
    let k_host: Vec<u16> = (0..total * kv_dim)
        .map(|i| to_f16(((i * 41 % 223) as f32 - 111.0) / 128.0))
        .collect();
    let v_host: Vec<u16> = (0..total * kv_dim)
        .map(|i| to_f16(((i * 43 % 227) as f32 - 113.0) / 128.0))
        .collect();
    let expected = reference(
        &q_host, &k_host, &v_host, batch, start_pos, q_heads, kv_heads, head_dim,
    );
    let q = stream.clone_htod(&q_host)?;
    let k = stream.clone_htod(&k_host)?;
    let v = stream.clone_htod(&v_host)?;
    attention.set_prefill_backend(backend);
    let output = attention.forward_prefill_f16(
        stream, &q, &k, &v, start_pos, batch, q_heads, kv_heads, head_dim,
    )?;
    stream.synchronize()?;
    let actual = stream.clone_dtoh(&output)?;
    let max_diff = expected
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "{name}\tbatch={batch}\tstart={start_pos}\tq={q_heads}\tkv={kv_heads}\td={head_dim}\tmax_abs_diff={max_diff:.3e}"
    );
    Ok(max_diff as f64)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let ctx = CudaContext::new(gpu)?;
    let stream = ctx.default_stream();
    let attention = AttentionKernel::new(&ctx, &stream)?;
    let mut worst_v2 = 0.0f64;
    let mut worst_flash = 0.0f64;
    for (q_heads, kv_heads, head_dim) in [(14usize, 2usize, 64usize), (12, 2, 128)] {
        for start_pos in [0usize, 96] {
            for batch in [1usize, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129] {
                worst_flash = worst_flash.max(check(
                    &attention,
                    &stream,
                    PrefillAttentionBackend::Flash,
                    "flash",
                    batch,
                    start_pos,
                    q_heads,
                    kv_heads,
                    head_dim,
                )?);
                worst_v2 = worst_v2.max(check(
                    &attention,
                    &stream,
                    PrefillAttentionBackend::FlashV2,
                    "flash-v2",
                    batch,
                    start_pos,
                    q_heads,
                    kv_heads,
                    head_dim,
                )?);
            }
        }
    }
    println!("worst flash max_abs_diff={worst_flash:.3e}");
    println!("worst flash-v2 max_abs_diff={worst_v2:.3e}");
    // The CPU reference uses FP32 accumulation; FP16 outputs are expected to
    // agree within roughly 1e-3 for these small cases.
    if worst_v2 > 2.0e-3 {
        return Err(format!("FlashAttention-2 edge check failed: {worst_v2:.3e}").into());
    }
    Ok(())
}
