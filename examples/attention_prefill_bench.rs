// Reproducible single-layer causal prefill-attention benchmark. Measures the
// public AttentionKernel::forward_prefill_f16 path (allocations, Q/output
// casts, launches, and stream synchronization) and checks every backend
// against the reference Flash path.
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use inference_engine::kernels::ops::{AttentionKernel, PrefillAttentionBackend};
use std::sync::Arc;

#[allow(clippy::too_many_arguments)]
fn run(
    attention: &AttentionKernel,
    stream: &Arc<CudaStream>,
    backend: PrefillAttentionBackend,
    q: &CudaSlice<f32>,
    k: &CudaSlice<u16>,
    v: &CudaSlice<u16>,
    batch: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<CudaSlice<f32>, String> {
    attention.set_prefill_backend(backend);
    attention.forward_prefill_f16(stream, q, k, v, 0, batch, q_heads, kv_heads, head_dim)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let iterations: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let q_heads: usize = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(14);
    let kv_heads: usize = std::env::args()
        .nth(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let head_dim: usize = std::env::args()
        .nth(5)
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    if iterations == 0 {
        return Err("iteration count must be non-zero".into());
    }
    if q_heads == 0 || kv_heads == 0 || head_dim == 0 || !q_heads.is_multiple_of(kv_heads) {
        return Err(
            "head counts and head dimension must be non-zero, with Q heads divisible by KV heads"
                .into(),
        );
    }
    let contexts: Vec<usize> = std::env::args()
        .nth(6)
        .map(|s| {
            s.split(',')
                .filter_map(|part| part.parse::<usize>().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![512, 1024, 2048, 4096, 8192]);
    if contexts.contains(&0) {
        return Err("context lengths must be non-zero".into());
    }
    let backends = [
        PrefillAttentionBackend::Flash,
        PrefillAttentionBackend::FlashV2,
        PrefillAttentionBackend::SplitKv,
        PrefillAttentionBackend::CutlassFmha,
    ];
    let kv_dim = kv_heads * head_dim;
    let ctx = CudaContext::new(gpu)?;
    let stream = ctx.default_stream();
    let attention = AttentionKernel::new(&ctx, &stream)?;

    println!(
        "GPU {gpu}; head shape ({q_heads} Q, {kv_heads} KV, D={head_dim}); {iterations} iterations/sample"
    );
    println!("context\tbackend\tms\tvs flash\tmax abs diff");
    for &batch in &contexts {
        let q_len = batch * q_heads * head_dim;
        let cache_len = batch * kv_dim;
        let q_host: Vec<f32> = (0..q_len)
            .map(|i| ((i * 17 % 101) as f32 - 50.0) / 250.0)
            .collect();
        let k_host: Vec<u16> = (0..cache_len)
            .map(|i| {
                let value = ((i * 29 % 127) as f32 - 63.0) / 300.0;
                half::f16::from_f32(value).to_bits()
            })
            .collect();
        let v_host: Vec<u16> = (0..cache_len)
            .map(|i| {
                let value = ((i * 31 % 113) as f32 - 56.0) / 280.0;
                half::f16::from_f32(value).to_bits()
            })
            .collect();
        let q = stream.clone_htod(&q_host)?;
        let k = stream.clone_htod(&k_host)?;
        let v = stream.clone_htod(&v_host)?;

        let reference = run(
            &attention,
            &stream,
            PrefillAttentionBackend::Flash,
            &q,
            &k,
            &v,
            batch,
            q_heads,
            kv_heads,
            head_dim,
        )?;
        stream.synchronize()?;
        let reference_host = stream.clone_dtoh(&reference)?;
        let mut outputs = Vec::new();
        for backend in backends {
            let output = run(
                &attention, &stream, backend, &q, &k, &v, batch, q_heads, kv_heads, head_dim,
            )?;
            stream.synchronize()?;
            outputs.push(stream.clone_dtoh(&output)?);
        }

        // Warm all paths, then alternate measurement order to reduce drift.
        for _ in 0..3 {
            for backend in backends {
                let _ = run(
                    &attention, &stream, backend, &q, &k, &v, batch, q_heads, kv_heads, head_dim,
                )?;
            }
        }
        stream.synchronize()?;
        let mut samples: Vec<Vec<f64>> = vec![Vec::new(); backends.len()];
        for round in 0..5 {
            let order: Vec<usize> = if round % 2 == 0 {
                (0..backends.len()).collect()
            } else {
                (0..backends.len()).rev().collect()
            };
            for &index in &order {
                let start = std::time::Instant::now();
                for _ in 0..iterations {
                    let _ = run(
                        &attention,
                        &stream,
                        backends[index],
                        &q,
                        &k,
                        &v,
                        batch,
                        q_heads,
                        kv_heads,
                        head_dim,
                    )?;
                }
                stream.synchronize()?;
                samples[index].push(start.elapsed().as_secs_f64() * 1000.0 / iterations as f64);
            }
        }
        let mut medians = Vec::new();
        for values in &mut samples {
            values.sort_by(f64::total_cmp);
            medians.push(values[values.len() / 2]);
        }
        for (index, backend) in backends.iter().enumerate() {
            let max_diff = reference_host
                .iter()
                .zip(&outputs[index])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let name = match backend {
                PrefillAttentionBackend::Flash => "flash",
                PrefillAttentionBackend::FlashV2 => "flash-v2",
                PrefillAttentionBackend::SplitKv => "split-kv",
                PrefillAttentionBackend::CutlassFmha => "cutlass-fmha",
                PrefillAttentionBackend::FlashLegacy => "flash-legacy",
            };
            println!(
                "{batch}\t{name}\t{:.4}\t{:.2}x\t{max_diff:.3e}",
                medians[index],
                medians[0] / medians[index]
            );
        }
    }
    Ok(())
}
