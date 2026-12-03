// Reproducible single-layer decode-attention benchmark. Measures the public
// AttentionKernel path (including allocations, launches, split reduction, and
// stream synchronization) and checks split-KV output against the baseline.
use cudarc::driver::CudaContext;
use inference_engine::kernels::ops::{AttentionKernel, DecodeAttentionBackend};

fn run(
    attention: &AttentionKernel,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    backend: DecodeAttentionBackend,
    q: &cudarc::driver::CudaSlice<f32>,
    k: &cudarc::driver::CudaSlice<f32>,
    v: &cudarc::driver::CudaSlice<f32>,
    seq_len: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<cudarc::driver::CudaSlice<f32>, String> {
    attention.set_decode_backend(backend);
    attention.forward(stream, q, k, v, seq_len, q_heads, kv_heads, head_dim)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let iterations: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);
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
    if q_heads == 0 || kv_heads == 0 || head_dim == 0 || q_heads % kv_heads != 0 {
        return Err(
            "head counts and head dimension must be non-zero, with Q heads divisible by KV heads"
                .into(),
        );
    }
    let context_lengths = [1023usize, 1024, 1025, 2048, 4096, 8192];
    let kv_dim = kv_heads * head_dim;
    let ctx = CudaContext::new(gpu)?;
    let stream = ctx.default_stream();
    let attention = AttentionKernel::new(&ctx, &stream)?;

    println!(
        "GPU {gpu}; head shape ({q_heads} Q, {kv_heads} KV, D={head_dim}); {iterations} iterations/sample"
    );
    println!("sequence\tbaseline ms\tsplit-KV ms\tspeedup\tmax abs diff");
    for seq_len in context_lengths {
        let q_len = q_heads * head_dim;
        let cache_len = seq_len * kv_dim;
        let q_host: Vec<f32> = (0..q_len)
            .map(|i| ((i * 17 % 101) as f32 - 50.0) / 250.0)
            .collect();
        let k_host: Vec<f32> = (0..cache_len)
            .map(|i| ((i * 29 % 127) as f32 - 63.0) / 300.0)
            .collect();
        let v_host: Vec<f32> = (0..cache_len)
            .map(|i| ((i * 31 % 113) as f32 - 56.0) / 280.0)
            .collect();
        let q = stream.clone_htod(&q_host)?;
        let k = stream.clone_htod(&k_host)?;
        let v = stream.clone_htod(&v_host)?;

        let baseline = run(
            &attention,
            &stream,
            DecodeAttentionBackend::Baseline,
            &q,
            &k,
            &v,
            seq_len,
            q_heads,
            kv_heads,
            head_dim,
        )?;
        let split = run(
            &attention,
            &stream,
            DecodeAttentionBackend::SplitKv,
            &q,
            &k,
            &v,
            seq_len,
            q_heads,
            kv_heads,
            head_dim,
        )?;
        stream.synchronize()?;
        let baseline_host = stream.clone_dtoh(&baseline)?;
        let split_host = stream.clone_dtoh(&split)?;
        let max_diff = baseline_host
            .iter()
            .zip(&split_host)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        // Warm both modes, then alternate measurement order to reduce drift.
        for _ in 0..5 {
            let _ = run(
                &attention,
                &stream,
                DecodeAttentionBackend::Baseline,
                &q,
                &k,
                &v,
                seq_len,
                q_heads,
                kv_heads,
                head_dim,
            )?;
            let _ = run(
                &attention,
                &stream,
                DecodeAttentionBackend::SplitKv,
                &q,
                &k,
                &v,
                seq_len,
                q_heads,
                kv_heads,
                head_dim,
            )?;
        }
        stream.synchronize()?;
        let mut baseline_samples = Vec::with_capacity(5);
        let mut split_samples = Vec::with_capacity(5);
        for round in 0..5 {
            let order = if round % 2 == 0 {
                [
                    DecodeAttentionBackend::Baseline,
                    DecodeAttentionBackend::SplitKv,
                ]
            } else {
                [
                    DecodeAttentionBackend::SplitKv,
                    DecodeAttentionBackend::Baseline,
                ]
            };
            for backend in order {
                let start = std::time::Instant::now();
                for _ in 0..iterations {
                    let _ = run(
                        &attention, &stream, backend, &q, &k, &v, seq_len, q_heads, kv_heads,
                        head_dim,
                    )?;
                }
                stream.synchronize()?;
                let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0 / iterations as f64;
                match backend {
                    DecodeAttentionBackend::Baseline => baseline_samples.push(elapsed_ms),
                    DecodeAttentionBackend::SplitKv => split_samples.push(elapsed_ms),
                    DecodeAttentionBackend::Auto => unreachable!(),
                }
            }
        }
        baseline_samples.sort_by(f64::total_cmp);
        split_samples.sort_by(f64::total_cmp);
        let baseline_ms = baseline_samples[2];
        let split_ms = split_samples[2];
        println!(
            "{seq_len}\t{baseline_ms:.4}\t{split_ms:.4}\t{:.2}x\t{max_diff:.3e}",
            baseline_ms / split_ms
        );
    }
    Ok(())
}
