use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx, compile_ptx_with_opts};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const RMS_NORM_CUDA: &str = include_str!("RMSNorm.cu");
const SWIGLU_CUDA: &str = include_str!("SWiGLU.cu");
const ATTENTION_CUDA: &str = include_str!("../layer/attention.cu");
const VECTOR_CUDA: &str = include_str!("vector.cu");
const ARGMAX_CUDA: &str = include_str!("argmax.cu");
const THREADS: u32 = 256;
const SPLIT_KV_PREFILL_CHUNK_SIZE: usize = 2048;
const SPLIT_KV_PREFILL_QUERY_ROWS: usize = 256;

fn load_kernel(
    context: &Arc<CudaContext>,
    source: &str,
    function_name: &str,
) -> Result<(Arc<CudaModule>, CudaFunction), String> {
    let ptx = compile_ptx(source)
        .map_err(|e| format!("Compiling {function_name} CUDA kernel failed: {e}"))?;
    let module = context
        .load_module(ptx)
        .map_err(|e| format!("Loading {function_name} CUDA module failed: {e}"))?;
    let function = module
        .load_function(function_name)
        .map_err(|e| format!("Loading {function_name} CUDA function failed: {e}"))?;
    Ok((module, function))
}

fn checked_i32(value: usize, name: &str) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("{name} exceeds CUDA kernel index range"))
}

pub struct RmsNormKernel {
    _module: Arc<CudaModule>,
    function: CudaFunction,
}

impl RmsNormKernel {
    pub fn new(context: &Arc<CudaContext>) -> Result<Self, String> {
        let (module, function) = load_kernel(context, RMS_NORM_CUDA, "rmsnorm")?;
        Ok(Self {
            _module: module,
            function,
        })
    }

    /// Batched prefill variant: one block per row, shared `weight` vector.
    /// Input/output are `[batch, width]` row-major slices.
    pub fn forward_batch(
        &self,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        batch: usize,
        width: usize,
        eps: f32,
    ) -> Result<CudaSlice<f32>, String> {
        if batch == 0 || width == 0 {
            return Err("Batched RMSNorm dimensions must be non-zero".into());
        }
        let expected = batch
            .checked_mul(width)
            .ok_or("Batched RMSNorm size overflow")?;
        if input.len() != expected || weight.len() != width {
            return Err(format!(
                "Batched RMSNorm shape mismatch: input {}, weight {}; expected {expected}, {width}",
                input.len(),
                weight.len()
            ));
        }
        let func = self
            ._module
            .load_function("rmsnorm_batch")
            .map_err(|e| format!("Loading rmsnorm_batch failed: {e}"))?;
        let mut output_dev = stream
            .alloc_zeros::<f32>(expected)
            .map_err(|e| format!("Allocating batched RMSNorm output failed: {e}"))?;
        let n = checked_i32(width, "RMSNorm width")?;
        let b = checked_i32(batch, "RMSNorm batch")?;
        let mut launch = stream.launch_builder(&func);
        launch.arg(input);
        launch.arg(weight);
        launch.arg(&mut output_dev);
        launch.arg(&n);
        launch.arg(&b);
        launch.arg(&eps);
        let grid = u32::try_from(batch).map_err(|_| "RMSNorm batch exceeds CUDA grid range")?;
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: THREADS * 4,
        };
        unsafe { launch.launch(cfg) }
            .map_err(|e| format!("Launching batched RMSNorm kernel failed: {e}"))?;
        Ok(output_dev)
    }

    pub fn forward(
        &self,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        eps: f32,
    ) -> Result<CudaSlice<f32>, String> {
        if input.is_empty() || input.len() != weight.len() {
            return Err(format!(
                "RMSNorm shape mismatch: input has {}, weight has {}",
                input.len(),
                weight.len()
            ));
        }
        checked_i32(input.len(), "RMSNorm width")?;
        let mut output_dev = stream
            .alloc_zeros::<f32>(input.len())
            .map_err(|e| format!("Allocating RMSNorm output failed: {e}"))?;
        let n = input.len() as i32;
        let mut launch = stream.launch_builder(&self.function);
        launch.arg(input);
        launch.arg(weight);
        launch.arg(&mut output_dev);
        launch.arg(&n);
        launch.arg(&eps);
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: THREADS * 4,
        };
        unsafe { launch.launch(cfg) }
            .map_err(|e| format!("Launching RMSNorm CUDA kernel failed: {e}"))?;
        Ok(output_dev)
    }
}

pub struct SwiGluKernel {
    _module: Arc<CudaModule>,
    function: CudaFunction,
}

impl SwiGluKernel {
    pub fn new(context: &Arc<CudaContext>) -> Result<Self, String> {
        let (module, function) = load_kernel(context, SWIGLU_CUDA, "SWiGLU")?;
        Ok(Self {
            _module: module,
            function,
        })
    }

    /// Computes `silu(gate[i]) * up[i]` from concatenated `[gate, up]` input.
    pub fn forward(
        &self,
        stream: &Arc<CudaStream>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
    ) -> Result<CudaSlice<f32>, String> {
        if gate.is_empty() || gate.len() != up.len() {
            return Err(format!(
                "SwiGLU shape mismatch: gate has {}, up has {}",
                gate.len(),
                up.len()
            ));
        }
        let half_n = checked_i32(gate.len(), "SwiGLU width")?;
        let total_i32 = half_n;
        let mut output_dev = stream
            .alloc_zeros::<f32>(gate.len())
            .map_err(|e| format!("Allocating SwiGLU output failed: {e}"))?;
        let mut launch = stream.launch_builder(&self.function);
        launch.arg(gate);
        launch.arg(up);
        launch.arg(&mut output_dev);
        launch.arg(&half_n);
        let grid = ((total_i32 + THREADS as i32 - 1) / THREADS as i32) as u32;
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { launch.launch(cfg) }
            .map_err(|e| format!("Launching SwiGLU CUDA kernel failed: {e}"))?;
        Ok(output_dev)
    }
}

pub struct AttentionKernel {
    _module: Arc<CudaModule>,
    decode_flash_256: CudaFunction,
    decode_flash_128: CudaFunction,
    decode_flash_64: CudaFunction,
    decode_flash_32: CudaFunction,
    decode_flash_16: CudaFunction,
    decode_flash_8: CudaFunction,
    decode_flash_4: CudaFunction,
    prefill_flash_256: CudaFunction,
    prefill_flash_128: CudaFunction,
    prefill_flash_64: CudaFunction,
    prefill_flash_32: CudaFunction,
    prefill_flash_16: CudaFunction,
    prefill_flash_8: CudaFunction,
    prefill_flash_4: CudaFunction,
    decode_flash_f16: [CudaFunction; 7],
    decode_flash_v2_f16_64: CudaFunction,
    decode_flash_v2_f16_128: CudaFunction,
    decode_split_kv_f32: CudaFunction,
    decode_split_kv_f16: CudaFunction,
    decode_split_kv_reduce_f32: CudaFunction,
    decode_split_kv_reduce_f16: CudaFunction,
    decode_split_kv_v2_f16_64: CudaFunction,
    decode_split_kv_v2_f16_128: CudaFunction,
    prefill_split_kv_f32: CudaFunction,
    prefill_split_kv_f16: CudaFunction,
    prefill_split_kv_reduce_f32: CudaFunction,
    prefill_split_kv_reduce_f16: CudaFunction,
    prefill_flash_f16: [CudaFunction; 7],
    prefill_flash_gqa_f16: CudaFunction,
    prefill_flash_v2_f16_64: CudaFunction,
    prefill_flash_v2_f16_128: CudaFunction,
    cast_f32_to_f16: CudaFunction,
    cast_f16_to_f32: CudaFunction,
    _cutlass_module: Arc<CudaModule>,
    cutlass_prefill_f16: CudaFunction,
    cutlass_shared_bytes: u32,
    prefill_backend: AtomicU8,
    decode_backend: AtomicU8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PrefillAttentionBackend {
    Flash = 0,
    CutlassFmha = 1,
    FlashLegacy = 2,
    SplitKv = 3,
    FlashV2 = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DecodeAttentionBackend {
    Auto = 0,
    Baseline = 1,
    SplitKv = 2,
}

pub struct ArgmaxKernel {
    _module: Arc<CudaModule>,
    function: CudaFunction,
    batch_function: CudaFunction,
}

impl ArgmaxKernel {
    pub fn new(context: &Arc<CudaContext>) -> Result<Self, String> {
        let (module, function) = load_kernel(context, ARGMAX_CUDA, "argmax_f32")?;
        let batch_function = module
            .load_function("argmax_batch_f32")
            .map_err(|e| format!("Loading argmax_batch_f32 failed: {e}"))?;
        Ok(Self {
            _module: module,
            function,
            batch_function,
        })
    }

    /// Reduces a device logits vector to a device-side token ID.
    pub fn forward(
        &self,
        stream: &Arc<CudaStream>,
        values: &CudaSlice<f32>,
    ) -> Result<CudaSlice<i32>, String> {
        if values.is_empty() {
            return Err("Argmax input must not be empty".into());
        }
        let n = checked_i32(values.len(), "Argmax input length")?;
        let mut result = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| format!("Allocating argmax result failed: {e}"))?;
        let mut launch = stream.launch_builder(&self.function);
        launch.arg(values);
        launch.arg(&mut result);
        launch.arg(&n);
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Launching argmax CUDA kernel failed: {e}"))?;
        Ok(result)
    }

    pub fn forward_batch(
        &self,
        stream: &Arc<CudaStream>,
        values: &CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<CudaSlice<i32>, String> {
        if rows == 0
            || cols == 0
            || values.len() != rows.checked_mul(cols).ok_or("Argmax batch size overflow")?
        {
            return Err("Batched argmax shape mismatch".into());
        }
        let (r, c) = (
            checked_i32(rows, "Argmax rows")?,
            checked_i32(cols, "Argmax columns")?,
        );
        let mut result = stream
            .alloc_zeros::<i32>(rows)
            .map_err(|e| format!("Allocating batched argmax output failed: {e}"))?;
        let mut launch = stream.launch_builder(&self.batch_function);
        launch.arg(values);
        launch.arg(&mut result);
        launch.arg(&r);
        launch.arg(&c);
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (r as u32, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Launching batched argmax failed: {e}"))?;
        Ok(result)
    }
}

impl AttentionKernel {
    pub fn new(context: &Arc<CudaContext>, stream: &Arc<CudaStream>) -> Result<Self, String> {
        // The in-repo fused GQA kernel uses Volta WMMA instructions. Compile
        // for SM70 so NVRTC exposes those APIs and V100 can execute the PTX.
        let cuda_root = std::env::var_os("CUDA_HOME")
            .or_else(|| std::env::var_os("CUDA_PATH"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"));
        let attention_ptx = compile_ptx_with_opts(
            ATTENTION_CUDA,
            CompileOptions {
                arch: Some("compute_70"),
                include_paths: vec![cuda_root.join("include").display().to_string()],
                ..Default::default()
            },
        )
        .map_err(|e| format!("Compiling attention CUDA kernels failed: {e}"))?;
        let module = context
            .load_module(attention_ptx)
            .map_err(|e| format!("Loading attention CUDA module failed: {e}"))?;
        let decode_flash_256 = module
            .load_function("attention_decode_flash_256")
            .map_err(|e| format!("Loading attention_decode_flash_256 failed: {e}"))?;
        let load = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| format!("Loading {name} failed: {e}"))
        };
        let decode_flash_128 = load("attention_decode_flash_128")?;
        let decode_flash_64 = load("attention_decode_flash_64")?;
        let decode_flash_32 = load("attention_decode_flash_32")?;
        let decode_flash_16 = load("attention_decode_flash_16")?;
        let decode_flash_8 = load("attention_decode_flash_8")?;
        let decode_flash_4 = load("attention_decode_flash_4")?;
        let prefill_flash_256 = load("attention_prefill_flash_256")?;
        let prefill_flash_128 = load("attention_prefill_flash_128")?;
        let prefill_flash_64 = load("attention_prefill_flash_64")?;
        let prefill_flash_32 = load("attention_prefill_flash_32")?;
        let prefill_flash_16 = load("attention_prefill_flash_16")?;
        let prefill_flash_8 = load("attention_prefill_flash_8")?;
        let prefill_flash_4 = load("attention_prefill_flash_4")?;
        let load_f16 = |prefix: &str| -> Result<Vec<CudaFunction>, String> {
            [256, 128, 64, 32, 16, 8, 4]
                .into_iter()
                .map(|tile| load(&format!("{prefix}_{tile}")))
                .collect()
        };
        let decode_flash_f16 = load_f16("attention_decode_flash_f16")?
            .try_into()
            .map_err(|_| "Unexpected FP16 decode kernel count")?;
        let decode_flash_v2_f16_64 = load("attention_decode_flash_v2_f16_64")?;
        let decode_flash_v2_f16_128 = load("attention_decode_flash_v2_f16_128")?;
        let decode_split_kv_f32 = load("attention_decode_split_kv_f32")?;
        let decode_split_kv_f16 = load("attention_decode_split_kv_f16")?;
        let decode_split_kv_reduce_f32 = load("attention_decode_split_kv_reduce_f32")?;
        let decode_split_kv_reduce_f16 = load("attention_decode_split_kv_reduce_f16")?;
        let decode_split_kv_v2_f16_64 = load("attention_decode_split_kv_v2_f16_64")?;
        let decode_split_kv_v2_f16_128 = load("attention_decode_split_kv_v2_f16_128")?;
        let prefill_split_kv_f32 = load("attention_prefill_split_kv_f32")?;
        let prefill_split_kv_f16 = load("attention_prefill_split_kv_f16")?;
        let prefill_split_kv_reduce_f32 = load("attention_prefill_split_kv_reduce_f32")?;
        let prefill_split_kv_reduce_f16 = load("attention_prefill_split_kv_reduce_f16")?;
        let prefill_flash_f16 = load_f16("attention_prefill_flash_f16")?
            .try_into()
            .map_err(|_| "Unexpected FP16 prefill kernel count")?;
        let prefill_flash_gqa_f16 = load("attention_prefill_flash_gqa_f16")?;
        let prefill_flash_v2_f16_64 = load("attention_prefill_flash_v2_gqa_f16_64")?;
        let prefill_flash_v2_f16_128 = load("attention_prefill_flash_v2_gqa_f16_128")?;
        let cast_f32_to_f16 = load("cast_f32_to_f16")?;
        let cast_f16_to_f32 = load("cast_f16_to_f32")?;

        let cutlass_ptx = Ptx::from_src(include_str!(env!("CUTLASS_ATTENTION_PTX")));
        let cutlass_module = context
            .load_module(cutlass_ptx)
            .map_err(|e| format!("Loading CUTLASS attention PTX failed: {e}"))?;
        let cutlass_prefill_f16 = cutlass_module
            .load_function("cutlass_fmha_prefill_f16")
            .map_err(|e| format!("Loading CUTLASS FMHA kernel failed: {e}"))?;
        let shared_symbol = cutlass_module
            .get_global("cutlass_attention_shared_bytes", stream)
            .map_err(|e| format!("Reading CUTLASS shared-memory size failed: {e}"))?;
        let shared_bytes_raw = stream
            .clone_dtoh(&shared_symbol)
            .map_err(|e| format!("Copying CUTLASS shared-memory size failed: {e}"))?;
        if shared_bytes_raw.len() != std::mem::size_of::<u32>() {
            return Err(format!(
                "CUTLASS shared-memory symbol has {} bytes, expected {}",
                shared_bytes_raw.len(),
                std::mem::size_of::<u32>()
            ));
        }
        let cutlass_shared_bytes = u32::from_ne_bytes(
            shared_bytes_raw
                .try_into()
                .map_err(|_| "Invalid CUTLASS shared-memory size symbol")?,
        );
        cutlass_prefill_f16
            .set_attribute(
                cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                i32::try_from(cutlass_shared_bytes)
                    .map_err(|_| "CUTLASS shared memory exceeds CUDA function limit")?,
            )
            .map_err(|e| format!("Setting CUTLASS dynamic shared-memory size failed: {e}"))?;
        Ok(Self {
            _module: module,
            decode_flash_256,
            decode_flash_128,
            decode_flash_64,
            decode_flash_32,
            decode_flash_16,
            decode_flash_8,
            decode_flash_4,
            prefill_flash_256,
            prefill_flash_128,
            prefill_flash_64,
            prefill_flash_32,
            prefill_flash_16,
            prefill_flash_8,
            prefill_flash_4,
            decode_flash_f16,
            decode_flash_v2_f16_64,
            decode_flash_v2_f16_128,
            decode_split_kv_f32,
            decode_split_kv_f16,
            decode_split_kv_reduce_f32,
            decode_split_kv_reduce_f16,
            decode_split_kv_v2_f16_64,
            decode_split_kv_v2_f16_128,
            prefill_split_kv_f32,
            prefill_split_kv_f16,
            prefill_split_kv_reduce_f32,
            prefill_split_kv_reduce_f16,
            prefill_flash_f16,
            prefill_flash_gqa_f16,
            prefill_flash_v2_f16_64,
            prefill_flash_v2_f16_128,
            cast_f32_to_f16,
            cast_f16_to_f32,
            _cutlass_module: cutlass_module,
            cutlass_prefill_f16,
            cutlass_shared_bytes,
            prefill_backend: AtomicU8::new(PrefillAttentionBackend::Flash as u8),
            decode_backend: AtomicU8::new(DecodeAttentionBackend::Auto as u8),
        })
    }

    pub fn set_prefill_backend(&self, backend: PrefillAttentionBackend) {
        self.prefill_backend.store(backend as u8, Ordering::Relaxed);
    }

    pub fn set_decode_backend(&self, backend: DecodeAttentionBackend) {
        self.decode_backend.store(backend as u8, Ordering::Relaxed);
    }

    pub fn decode_backend(&self) -> DecodeAttentionBackend {
        match self.decode_backend.load(Ordering::Relaxed) {
            1 => DecodeAttentionBackend::Baseline,
            2 => DecodeAttentionBackend::SplitKv,
            _ => DecodeAttentionBackend::Auto,
        }
    }

    fn use_split_kv(&self, seq_len: usize) -> bool {
        match self.decode_backend() {
            DecodeAttentionBackend::Baseline => false,
            DecodeAttentionBackend::SplitKv => true,
            DecodeAttentionBackend::Auto => seq_len >= 2048,
        }
    }

    fn decode_split_config(seq_len: usize, num_q_heads: usize) -> (usize, usize) {
        // Target enough CTAs to fill V100 SMs while keeping chunks large enough
        // for efficient tile reuse and small enough to reduce tail waste.
        let target_splits = 80usize.div_ceil(num_q_heads.max(1)).clamp(1, 64);
        let chunk = seq_len.div_ceil(target_splits).clamp(256, 1024);
        let splits = seq_len.div_ceil(chunk).max(1);
        (splits, chunk)
    }

    pub fn prefill_backend(&self) -> PrefillAttentionBackend {
        match self.prefill_backend.load(Ordering::Relaxed) {
            1 => PrefillAttentionBackend::CutlassFmha,
            2 => PrefillAttentionBackend::FlashLegacy,
            3 => PrefillAttentionBackend::SplitKv,
            4 => PrefillAttentionBackend::FlashV2,
            _ => PrefillAttentionBackend::Flash,
        }
    }

    fn tile_size(head_dim: usize) -> Result<usize, String> {
        match head_dim {
            1..=128 => Ok(256),
            129..=256 => Ok(128),
            257..=512 => Ok(64),
            513..=1024 => Ok(32),
            1025..=2048 => Ok(16),
            2049..=4096 => Ok(8),
            4097..=12_283 => Ok(4),
            _ => Err(format!(
                "FlashAttention head dimension {head_dim} exceeds the shared-memory limit"
            )),
        }
    }

    fn shared_bytes(tile_size: usize, head_dim: usize) -> Result<u32, String> {
        let floats = tile_size
            .checked_add(1)
            .and_then(|n| n.checked_add(head_dim))
            .ok_or("FlashAttention shared memory size overflow")?;
        let bytes = floats
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or("FlashAttention shared memory size overflow")?;
        u32::try_from(bytes).map_err(|_| "FlashAttention shared memory exceeds CUDA range".into())
    }

    fn decode_function(&self, tile_size: usize) -> &CudaFunction {
        match tile_size {
            256 => &self.decode_flash_256,
            128 => &self.decode_flash_128,
            64 => &self.decode_flash_64,
            32 => &self.decode_flash_32,
            16 => &self.decode_flash_16,
            8 => &self.decode_flash_8,
            4 => &self.decode_flash_4,
            _ => unreachable!("tile size selected by tile_size"),
        }
    }

    fn prefill_function(&self, tile_size: usize) -> &CudaFunction {
        match tile_size {
            256 => &self.prefill_flash_256,
            128 => &self.prefill_flash_128,
            64 => &self.prefill_flash_64,
            32 => &self.prefill_flash_32,
            16 => &self.prefill_flash_16,
            8 => &self.prefill_flash_8,
            4 => &self.prefill_flash_4,
            _ => unreachable!("tile size selected by tile_size"),
        }
    }

    fn decode_function_f16(&self, tile_size: usize) -> &CudaFunction {
        let index = match tile_size {
            256 => 0,
            128 => 1,
            64 => 2,
            32 => 3,
            16 => 4,
            8 => 5,
            4 => 6,
            _ => unreachable!("tile size selected by tile_size"),
        };
        &self.decode_flash_f16[index]
    }

    fn prefill_function_f16(&self, tile_size: usize) -> &CudaFunction {
        let index = match tile_size {
            256 => 0,
            128 => 1,
            64 => 2,
            32 => 3,
            16 => 4,
            8 => 5,
            4 => 6,
            _ => unreachable!("tile size selected by tile_size"),
        };
        &self.prefill_flash_f16[index]
    }

    fn cast_query_f16(
        &self,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<f32>,
    ) -> Result<CudaSlice<u16>, String> {
        let n = checked_i32(input.len(), "FP16 attention cast length")?;
        let mut output = stream
            .alloc_zeros::<u16>(input.len())
            .map_err(|e| format!("Allocating FP16 attention query failed: {e}"))?;
        let mut launch = stream.launch_builder(&self.cast_f32_to_f16);
        launch.arg(input);
        launch.arg(&mut output);
        launch.arg(&n);
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: ((n as u32).div_ceil(THREADS), 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Casting attention query to FP16 failed: {e}"))?;
        Ok(output)
    }

    fn cast_output_f32(
        &self,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<u16>,
    ) -> Result<CudaSlice<f32>, String> {
        let n = checked_i32(input.len(), "FP16 attention output cast length")?;
        let mut output = stream
            .alloc_zeros::<f32>(input.len())
            .map_err(|e| format!("Allocating FP32 attention output failed: {e}"))?;
        let mut launch = stream.launch_builder(&self.cast_f16_to_f32);
        launch.arg(input);
        launch.arg(&mut output);
        launch.arg(&n);
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: ((n as u32).div_ceil(THREADS), 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Casting attention output to FP32 failed: {e}"))?;
        Ok(output)
    }

    pub fn forward(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        k_cache: &CudaSlice<f32>,
        v_cache: &CudaSlice<f32>,
        seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<CudaSlice<f32>, String> {
        if seq_len == 0 || num_q_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err("Attention dimensions must be non-zero".into());
        }
        if num_q_heads % num_kv_heads != 0 {
            return Err(
                "Attention query head count must be divisible by key/value head count".into(),
            );
        }
        let kv_dim = num_kv_heads
            .checked_mul(head_dim)
            .ok_or("Attention KV dimension overflow")?;
        let q_len = num_q_heads
            .checked_mul(head_dim)
            .ok_or("Attention query size overflow")?;
        let cache_len = seq_len
            .checked_mul(kv_dim)
            .ok_or("Attention cache size overflow")?;
        if q.len() != q_len || k_cache.len() < cache_len || v_cache.len() < cache_len {
            return Err(format!(
                "Attention shape mismatch: q {}, k {}, v {}; expected {}, {}, {}",
                q.len(),
                k_cache.len(),
                v_cache.len(),
                q_len,
                cache_len,
                cache_len
            ));
        }
        let seq_i32 = checked_i32(seq_len, "Attention sequence length")?;
        let kv_i32 = checked_i32(kv_dim, "Attention KV dimension")?;
        let head_i32 = checked_i32(head_dim, "Attention head dimension")?;
        let heads_per_kv = checked_i32(num_q_heads / num_kv_heads, "Attention heads per KV head")?;
        let num_q_heads_i32 = checked_i32(num_q_heads, "Attention query head count")?;
        let tile_size = Self::tile_size(head_dim)?;
        let shared_mem_bytes = Self::shared_bytes(tile_size, head_dim)?;

        let mut output_dev = stream
            .alloc_zeros::<f32>(q_len)
            .map_err(|e| format!("Allocating attention output failed: {e}"))?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        if self.use_split_kv(seq_len) {
            let (splits, chunk) = Self::decode_split_config(seq_len, num_q_heads);
            let splits_i32 = checked_i32(splits, "Split-KV split count")?;
            let chunk_i32 = checked_i32(chunk, "Split-KV chunk size")?;
            let splits_u32 =
                u32::try_from(splits).map_err(|_| "Split-KV grid exceeds CUDA range")?;
            let partial_output_len = splits
                .checked_mul(q_len)
                .ok_or("Split-KV partial output size overflow")?;
            let partial_stats_len = splits
                .checked_mul(num_q_heads)
                .and_then(|n| n.checked_mul(2))
                .ok_or("Split-KV partial statistics size overflow")?;
            let mut partial_output = stream
                .alloc_zeros::<f32>(partial_output_len)
                .map_err(|e| format!("Allocating split-KV partial output failed: {e}"))?;
            let mut partial_stats = stream
                .alloc_zeros::<f32>(partial_stats_len)
                .map_err(|e| format!("Allocating split-KV partial statistics failed: {e}"))?;
            let mut launch = stream.launch_builder(&self.decode_split_kv_f32);
            launch.arg(q);
            launch.arg(k_cache);
            launch.arg(v_cache);
            launch.arg(&mut partial_output);
            launch.arg(&mut partial_stats);
            launch.arg(&seq_i32);
            launch.arg(&kv_i32);
            launch.arg(&head_i32);
            launch.arg(&heads_per_kv);
            launch.arg(&scale);
            launch.arg(&chunk_i32);
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (num_q_heads as u32, splits_u32, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: Self::shared_bytes(256, head_dim)?,
                })
            }
            .map_err(|e| format!("Launching split-KV FP32 attention failed: {e}"))?;
            let mut reduce = stream.launch_builder(&self.decode_split_kv_reduce_f32);
            reduce.arg(&partial_output);
            reduce.arg(&partial_stats);
            reduce.arg(&mut output_dev);
            reduce.arg(&splits_i32);
            reduce.arg(&num_q_heads_i32);
            reduce.arg(&head_i32);
            unsafe {
                reduce.launch(LaunchConfig {
                    grid_dim: (num_q_heads as u32, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 2 * std::mem::size_of::<f32>() as u32,
                })
            }
            .map_err(|e| format!("Launching split-KV FP32 attention reduction failed: {e}"))?;
            return Ok(output_dev);
        }
        let mut launch = stream.launch_builder(self.decode_function(tile_size));
        launch.arg(q);
        launch.arg(k_cache);
        launch.arg(v_cache);
        launch.arg(&mut output_dev);
        launch.arg(&seq_i32);
        launch.arg(&kv_i32);
        launch.arg(&head_i32);
        launch.arg(&heads_per_kv);
        launch.arg(&scale);
        let cfg = LaunchConfig {
            grid_dim: (num_q_heads as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes,
        };
        unsafe { launch.launch(cfg) }
            .map_err(|e| format!("Launching attention CUDA kernel failed: {e}"))?;
        Ok(output_dev)
    }

    /// FlashAttention decode using FP16 Q/K/V storage and FP32 softmax/output
    /// accumulation. The returned vector is converted back to FP32 for the
    /// model's existing output projection.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_f16(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        k_cache: &CudaSlice<u16>,
        v_cache: &CudaSlice<u16>,
        seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<CudaSlice<f32>, String> {
        if seq_len == 0 || num_q_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err("FP16 attention dimensions must be non-zero".into());
        }
        if num_q_heads % num_kv_heads != 0 {
            return Err(
                "Attention query head count must be divisible by key/value head count".into(),
            );
        }
        let kv_dim = num_kv_heads
            .checked_mul(head_dim)
            .ok_or("Attention KV dimension overflow")?;
        let q_len = num_q_heads
            .checked_mul(head_dim)
            .ok_or("Attention query size overflow")?;
        let cache_len = seq_len
            .checked_mul(kv_dim)
            .ok_or("Attention cache size overflow")?;
        if q.len() != q_len || k_cache.len() < cache_len || v_cache.len() < cache_len {
            return Err("FP16 attention tensor/cache shape mismatch".into());
        }
        let query = self.cast_query_f16(stream, q)?;
        let mut output_half = stream
            .alloc_zeros::<u16>(q_len)
            .map_err(|e| format!("Allocating FP16 attention output failed: {e}"))?;
        let (seq, kv, hd, hpkv) = (
            checked_i32(seq_len, "Attention sequence length")?,
            checked_i32(kv_dim, "Attention KV dimension")?,
            checked_i32(head_dim, "Attention head dimension")?,
            checked_i32(num_q_heads / num_kv_heads, "Attention heads per KV head")?,
        );
        let tile_size = Self::tile_size(head_dim)?;
        let shared_mem_bytes = Self::shared_bytes(tile_size, head_dim)?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        if self.use_split_kv(seq_len) {
            let (splits, chunk) = Self::decode_split_config(seq_len, num_q_heads);
            let splits_i32 = checked_i32(splits, "Split-KV split count")?;
            let chunk_i32 = checked_i32(chunk, "Split-KV chunk size")?;
            let splits_u32 =
                u32::try_from(splits).map_err(|_| "Split-KV grid exceeds CUDA range")?;
            let partial_output_len = splits
                .checked_mul(q_len)
                .ok_or("Split-KV partial output size overflow")?;
            let partial_stats_len = splits
                .checked_mul(num_q_heads)
                .and_then(|n| n.checked_mul(2))
                .ok_or("Split-KV partial statistics size overflow")?;
            let mut partial_output = stream
                .alloc_zeros::<f32>(partial_output_len)
                .map_err(|e| format!("Allocating split-KV partial output failed: {e}"))?;
            let mut partial_stats = stream
                .alloc_zeros::<f32>(partial_stats_len)
                .map_err(|e| format!("Allocating split-KV partial statistics failed: {e}"))?;
            let use_v2 = head_dim == 64;
            let (split_kernel, block_dim, shared_mem_bytes) = if use_v2 {
                let smem = (2 * 64 + 2 * 256 * 64 + 4 * 256 + 8) as u32;
                (&self.decode_split_kv_v2_f16_64, 128u32, smem)
            } else {
                (
                    &self.decode_split_kv_f16,
                    THREADS,
                    Self::shared_bytes(256, head_dim)?,
                )
            };
            let mut launch = stream.launch_builder(split_kernel);
            launch.arg(&query);
            launch.arg(k_cache);
            launch.arg(v_cache);
            launch.arg(&mut partial_output);
            launch.arg(&mut partial_stats);
            launch.arg(&seq);
            launch.arg(&kv);
            launch.arg(&hd);
            launch.arg(&hpkv);
            launch.arg(&scale);
            launch.arg(&chunk_i32);
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (num_q_heads as u32, splits_u32, 1),
                    block_dim: (block_dim, 1, 1),
                    shared_mem_bytes,
                })
            }
            .map_err(|e| format!("Launching split-KV FP16 attention failed: {e}"))?;
            let nqh = checked_i32(num_q_heads, "Attention query head count")?;
            let mut reduce = stream.launch_builder(&self.decode_split_kv_reduce_f16);
            reduce.arg(&partial_output);
            reduce.arg(&partial_stats);
            reduce.arg(&mut output_half);
            reduce.arg(&splits_i32);
            reduce.arg(&nqh);
            reduce.arg(&hd);
            unsafe {
                reduce.launch(LaunchConfig {
                    grid_dim: (num_q_heads as u32, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 2 * std::mem::size_of::<f32>() as u32,
                })
            }
            .map_err(|e| format!("Launching split-KV FP16 attention reduction failed: {e}"))?;
            return self.cast_output_f32(stream, &output_half);
        }
        if head_dim == 64 {
            let smem = (2 * 64 + 2 * 256 * 64 + 4 * 256 + 8) as u32;
            let mut launch = stream.launch_builder(&self.decode_flash_v2_f16_64);
            launch.arg(&query);
            launch.arg(k_cache);
            launch.arg(v_cache);
            launch.arg(&mut output_half);
            launch.arg(&seq);
            launch.arg(&kv);
            launch.arg(&hd);
            launch.arg(&hpkv);
            launch.arg(&scale);
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (num_q_heads as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: smem,
                })
            }
            .map_err(|e| format!("Launching FP16 FlashAttention-v2 decode failed: {e}"))?;
        } else {
            let mut launch = stream.launch_builder(self.decode_function_f16(tile_size));
            launch.arg(&query);
            launch.arg(k_cache);
            launch.arg(v_cache);
            launch.arg(&mut output_half);
            launch.arg(&seq);
            launch.arg(&kv);
            launch.arg(&hd);
            launch.arg(&hpkv);
            launch.arg(&scale);
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (num_q_heads as u32, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes,
                })
            }
            .map_err(|e| format!("Launching FP16 FlashAttention decode failed: {e}"))?;
        }
        self.cast_output_f32(stream, &output_half)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_prefill_split_kv<T: cudarc::driver::DeviceRepr>(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<T>,
        k_cache: &CudaSlice<T>,
        v_cache: &CudaSlice<T>,
        output: &mut CudaSlice<T>,
        start_pos: usize,
        batch: usize,
        num_q_heads: usize,
        kv_dim: usize,
        head_dim: usize,
        heads_per_kv: usize,
        split_kernel: &CudaFunction,
        reduce_kernel: &CudaFunction,
        precision_name: &str,
    ) -> Result<(), String> {
        let total_seq_len = start_pos
            .checked_add(batch)
            .ok_or("Split-KV prefill sequence length overflow")?;
        let num_splits = total_seq_len.div_ceil(SPLIT_KV_PREFILL_CHUNK_SIZE);
        let partial_rows = SPLIT_KV_PREFILL_QUERY_ROWS;
        let partial_output_len = num_splits
            .checked_mul(partial_rows)
            .and_then(|n| n.checked_mul(num_q_heads))
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or("Split-KV prefill partial output size overflow")?;
        let partial_stats_len = num_splits
            .checked_mul(partial_rows)
            .and_then(|n| n.checked_mul(num_q_heads))
            .and_then(|n| n.checked_mul(2))
            .ok_or("Split-KV prefill partial statistics size overflow")?;
        let mut partial_output = stream
            .alloc_zeros::<f32>(partial_output_len)
            .map_err(|e| format!("Allocating split-KV prefill partial output failed: {e}"))?;
        let mut partial_stats = stream
            .alloc_zeros::<f32>(partial_stats_len)
            .map_err(|e| format!("Allocating split-KV prefill partial statistics failed: {e}"))?;
        let (start_pos_i32, partial_rows_i32, nqh_i32, kv_i32, hd_i32, hpkv_i32, splits_i32) = (
            checked_i32(start_pos, "Prefill start")?,
            checked_i32(partial_rows, "Split-KV prefill query tile")?,
            checked_i32(num_q_heads, "Attention query head count")?,
            checked_i32(kv_dim, "Attention KV dimension")?,
            checked_i32(head_dim, "Attention head dimension")?,
            checked_i32(heads_per_kv, "Attention heads per KV head")?,
            checked_i32(num_splits, "Split-KV prefill split count")?,
        );
        let splits_u32 =
            u32::try_from(num_splits).map_err(|_| "Split-KV prefill grid exceeds CUDA range")?;
        let shared_mem_bytes = Self::shared_bytes(256, head_dim)?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        for query_row_start in (0..batch).step_by(partial_rows) {
            let active_rows = (batch - query_row_start).min(partial_rows);
            let query_row_start_i32 = checked_i32(query_row_start, "Prefill query row")?;
            let mut launch = stream.launch_builder(split_kernel);
            launch.arg(q);
            launch.arg(k_cache);
            launch.arg(v_cache);
            launch.arg(&mut partial_output);
            launch.arg(&mut partial_stats);
            launch.arg(&start_pos_i32);
            launch.arg(&query_row_start_i32);
            launch.arg(&partial_rows_i32);
            launch.arg(&nqh_i32);
            launch.arg(&kv_i32);
            launch.arg(&hd_i32);
            launch.arg(&hpkv_i32);
            launch.arg(&scale);
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (active_rows as u32, num_q_heads as u32, splits_u32),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes,
                })
            }
            .map_err(|e| format!("Launching split-KV {precision_name} prefill failed: {e}"))?;

            let mut reduce = stream.launch_builder(reduce_kernel);
            reduce.arg(&partial_output);
            reduce.arg(&partial_stats);
            reduce.arg(&mut *output);
            reduce.arg(&query_row_start_i32);
            reduce.arg(&splits_i32);
            reduce.arg(&partial_rows_i32);
            reduce.arg(&nqh_i32);
            reduce.arg(&hd_i32);
            unsafe {
                reduce.launch(LaunchConfig {
                    grid_dim: (active_rows as u32, num_q_heads as u32, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 2 * std::mem::size_of::<f32>() as u32,
                })
            }
            .map_err(|e| {
                format!("Launching split-KV {precision_name} prefill merge failed: {e}")
            })?;
        }
        Ok(())
    }

    /// Tiled causal prefill attention. `q` is `[batch, q_heads*head_dim]`
    /// (already RoPE'd); caches already contain the prompt rows at
    /// `[start_pos, start_pos+batch)`. Returns `[batch, q_heads*head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        k_cache: &CudaSlice<f32>,
        v_cache: &CudaSlice<f32>,
        start_pos: usize,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<CudaSlice<f32>, String> {
        if batch == 0 || num_q_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err("Prefill attention dimensions must be non-zero".into());
        }
        if num_q_heads % num_kv_heads != 0 {
            return Err(
                "Attention query head count must be divisible by key/value head count".into(),
            );
        }
        let kv_dim = num_kv_heads
            .checked_mul(head_dim)
            .ok_or("Attention KV dimension overflow")?;
        let q_len = batch
            .checked_mul(num_q_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or("Prefill attention query size overflow")?;
        let need = start_pos
            .checked_add(batch)
            .and_then(|n| n.checked_mul(kv_dim))
            .ok_or("Prefill attention cache size overflow")?;
        if q.len() != q_len || k_cache.len() < need || v_cache.len() < need {
            return Err(format!(
                "Prefill attention shape mismatch: q {}, k {}, v {}; expected {q_len}, {need}, {need}",
                q.len(),
                k_cache.len(),
                v_cache.len()
            ));
        }
        let (sp, b) = (
            checked_i32(start_pos, "Prefill start")?,
            checked_i32(batch, "Prefill batch")?,
        );
        let nqh = checked_i32(num_q_heads, "Attention query head count")?;
        let kv_i32 = checked_i32(kv_dim, "Attention KV dimension")?;
        let head_i32 = checked_i32(head_dim, "Attention head dimension")?;
        let heads_per_kv = checked_i32(num_q_heads / num_kv_heads, "Attention heads per KV head")?;
        let mut output_dev = stream
            .alloc_zeros::<f32>(q_len)
            .map_err(|e| format!("Allocating prefill attention output failed: {e}"))?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        if self.prefill_backend() == PrefillAttentionBackend::SplitKv {
            self.launch_prefill_split_kv(
                stream,
                q,
                k_cache,
                v_cache,
                &mut output_dev,
                start_pos,
                batch,
                num_q_heads,
                kv_dim,
                head_dim,
                num_q_heads / num_kv_heads,
                &self.prefill_split_kv_f32,
                &self.prefill_split_kv_reduce_f32,
                "FP32",
            )?;
            return Ok(output_dev);
        }
        let tile_size = Self::tile_size(head_dim)?;
        let shared_mem_bytes = Self::shared_bytes(tile_size, head_dim)?;
        let mut launch = stream.launch_builder(self.prefill_function(tile_size));
        launch.arg(q);
        launch.arg(k_cache);
        launch.arg(v_cache);
        launch.arg(&mut output_dev);
        launch.arg(&sp);
        launch.arg(&b);
        launch.arg(&nqh);
        launch.arg(&kv_i32);
        launch.arg(&head_i32);
        launch.arg(&heads_per_kv);
        launch.arg(&scale);
        let cfg = LaunchConfig {
            grid_dim: (batch as u32, num_q_heads as u32, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes,
        };
        unsafe { launch.launch(cfg) }
            .map_err(|e| format!("Launching prefill attention kernel failed: {e}"))?;
        Ok(output_dev)
    }

    /// Causal prefill over an FP16 KV cache. FlashAttention and CUTLASS both
    /// consume FP16 Q/K/V, accumulate softmax and output in FP32, then round
    /// output to FP16 before the common FP32 model interface.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefill_f16(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        k_cache: &CudaSlice<u16>,
        v_cache: &CudaSlice<u16>,
        start_pos: usize,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<CudaSlice<f32>, String> {
        if batch == 0 || num_q_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err("FP16 prefill attention dimensions must be non-zero".into());
        }
        if num_q_heads % num_kv_heads != 0 {
            return Err(
                "Attention query head count must be divisible by key/value head count".into(),
            );
        }
        let kv_dim = num_kv_heads
            .checked_mul(head_dim)
            .ok_or("Attention KV dimension overflow")?;
        let q_len = batch
            .checked_mul(num_q_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or("Prefill attention query size overflow")?;
        let need = start_pos
            .checked_add(batch)
            .and_then(|n| n.checked_mul(kv_dim))
            .ok_or("Prefill attention cache size overflow")?;
        if q.len() != q_len || k_cache.len() < need || v_cache.len() < need {
            return Err(format!(
                "FP16 prefill attention shape mismatch: q {}, k {}, v {}; expected {q_len}, {need}, {need}",
                q.len(),
                k_cache.len(),
                v_cache.len()
            ));
        }
        let query = self.cast_query_f16(stream, q)?;
        let mut output_half = stream
            .alloc_zeros::<u16>(q_len)
            .map_err(|e| format!("Allocating FP16 prefill attention output failed: {e}"))?;
        let (sp, b, nqh, kv, hd, hpkv) = (
            checked_i32(start_pos, "Prefill start")?,
            checked_i32(batch, "Prefill batch")?,
            checked_i32(num_q_heads, "Attention query heads")?,
            checked_i32(kv_dim, "Attention KV dimension")?,
            checked_i32(head_dim, "Attention head dimension")?,
            checked_i32(num_q_heads / num_kv_heads, "Attention heads per KV head")?,
        );
        let backend = self.prefill_backend();
        if backend == PrefillAttentionBackend::SplitKv {
            self.launch_prefill_split_kv(
                stream,
                &query,
                k_cache,
                v_cache,
                &mut output_half,
                start_pos,
                batch,
                num_q_heads,
                kv_dim,
                head_dim,
                num_q_heads / num_kv_heads,
                &self.prefill_split_kv_f16,
                &self.prefill_split_kv_reduce_f16,
                "FP16",
            )?;
        } else if backend == PrefillAttentionBackend::CutlassFmha {
            let n_kv_heads = checked_i32(num_kv_heads, "Attention KV heads")?;
            let mut output_accum = stream
                .alloc_zeros::<f32>(q_len)
                .map_err(|e| format!("Allocating CUTLASS FMHA output accumulator failed: {e}"))?;
            let mut launch = stream.launch_builder(&self.cutlass_prefill_f16);
            launch.arg(&query);
            launch.arg(k_cache);
            launch.arg(v_cache);
            launch.arg(&mut output_half);
            launch.arg(&mut output_accum);
            launch.arg(&sp);
            launch.arg(&b);
            launch.arg(&nqh);
            launch.arg(&n_kv_heads);
            launch.arg(&hd);
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (batch.div_ceil(32) as u32, num_q_heads as u32, 1),
                    block_dim: (32, 2, 1),
                    shared_mem_bytes: self.cutlass_shared_bytes,
                })
            }
            .map_err(|e| format!("Launching CUTLASS FMHA FP16 prefill failed: {e}"))?;
        } else if backend == PrefillAttentionBackend::FlashV2 && (head_dim == 64 || head_dim == 128)
        {
            // Query-tiled FlashAttention-2 path: four warps own 16 packed
            // (position, head) rows each, Q and O stay in registers, and the
            // online softmax is warp-local.
            let n_kv_heads = checked_i32(num_kv_heads, "Attention KV heads")?;
            let heads_per_kv = num_q_heads / num_kv_heads;
            let total_rows = batch
                .checked_mul(heads_per_kv)
                .ok_or("FlashAttention-v2 packed row count overflow")?;
            let grid_x = u32::try_from(total_rows.div_ceil(64))
                .map_err(|_| "FlashAttention-v2 grid exceeds CUDA range")?;
            let kernel = if head_dim == 64 {
                &self.prefill_flash_v2_f16_64
            } else {
                &self.prefill_flash_v2_f16_128
            };
            let mut launch = stream.launch_builder(kernel);
            launch.arg(&query);
            launch.arg(k_cache);
            launch.arg(v_cache);
            launch.arg(&mut output_half);
            launch.arg(&sp);
            launch.arg(&b);
            launch.arg(&nqh);
            launch.arg(&n_kv_heads);
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (grid_x, num_kv_heads as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| format!("Launching FlashAttention-v2 FP16 prefill failed: {e}"))?;
        } else if (backend == PrefillAttentionBackend::Flash
            || backend == PrefillAttentionBackend::FlashV2)
            && head_dim <= 128
            && head_dim % 16 == 0
            && num_q_heads / num_kv_heads <= 8
        {
            // One CTA reuses every 32-key K/V tile across four query positions
            // and all query heads that share this KV head.
            let n_kv_heads = checked_i32(num_kv_heads, "Attention KV heads")?;
            let mut launch = stream.launch_builder(&self.prefill_flash_gqa_f16);
            launch.arg(&query);
            launch.arg(k_cache);
            launch.arg(v_cache);
            launch.arg(&mut output_half);
            launch.arg(&sp);
            launch.arg(&b);
            launch.arg(&nqh);
            launch.arg(&n_kv_heads);
            launch.arg(&hd);
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (batch.div_ceil(4) as u32, num_kv_heads as u32, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| format!("Launching fused GQA FlashAttention FP16 prefill failed: {e}"))?;
        } else {
            let tile_size = Self::tile_size(head_dim)?;
            let shared_mem_bytes = Self::shared_bytes(tile_size, head_dim)?;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let mut launch = stream.launch_builder(self.prefill_function_f16(tile_size));
            launch.arg(&query);
            launch.arg(k_cache);
            launch.arg(v_cache);
            launch.arg(&mut output_half);
            launch.arg(&sp);
            launch.arg(&b);
            launch.arg(&nqh);
            launch.arg(&kv);
            launch.arg(&hd);
            launch.arg(&hpkv);
            launch.arg(&scale);
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (batch as u32, num_q_heads as u32, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes,
                })
            }
            .map_err(|e| format!("Launching FP16 FlashAttention prefill failed: {e}"))?;
        }
        self.cast_output_f32(stream, &output_half)
    }
}

pub struct VectorKernels {
    _module: Arc<CudaModule>,
    add: CudaFunction,
    embed: CudaFunction,
    rope: CudaFunction,
    append_cache: CudaFunction,
    embed_batch: CudaFunction,
    rope_batch: CudaFunction,
    rope_batch_positions: CudaFunction,
    append_cache_batch: CudaFunction,
    append_cache_batch_f16: CudaFunction,
    gather_row: CudaFunction,
}

impl VectorKernels {
    pub fn new(context: &Arc<CudaContext>) -> Result<Self, String> {
        let (module, _) = load_kernel(context, VECTOR_CUDA, "vector_add")?;
        let add = module
            .load_function("vector_add")
            .map_err(|e| format!("Loading vector_add failed: {e}"))?;
        let embed = module
            .load_function("embedding_lookup")
            .map_err(|e| format!("Loading embedding_lookup failed: {e}"))?;
        let rope = module
            .load_function("apply_rope")
            .map_err(|e| format!("Loading apply_rope failed: {e}"))?;
        let append_cache = module
            .load_function("append_cache")
            .map_err(|e| format!("Loading append_cache failed: {e}"))?;
        let embed_batch = module
            .load_function("embedding_batch")
            .map_err(|e| format!("Loading embedding_batch failed: {e}"))?;
        let rope_batch = module
            .load_function("apply_rope_batch")
            .map_err(|e| format!("Loading apply_rope_batch failed: {e}"))?;
        let rope_batch_positions = module
            .load_function("apply_rope_batch_positions")
            .map_err(|e| format!("Loading apply_rope_batch_positions failed: {e}"))?;
        let append_cache_batch = module
            .load_function("append_cache_batch")
            .map_err(|e| format!("Loading append_cache_batch failed: {e}"))?;
        let append_cache_batch_f16 = module
            .load_function("append_cache_batch_f16")
            .map_err(|e| format!("Loading append_cache_batch_f16 failed: {e}"))?;
        let gather_row = module
            .load_function("gather_row")
            .map_err(|e| format!("Loading gather_row failed: {e}"))?;
        Ok(Self {
            _module: module,
            add,
            embed,
            rope,
            append_cache,
            embed_batch,
            rope_batch,
            rope_batch_positions,
            append_cache_batch,
            append_cache_batch_f16,
            gather_row,
        })
    }

    pub fn add(
        &self,
        stream: &Arc<CudaStream>,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
    ) -> Result<CudaSlice<f32>, String> {
        if a.len() != b.len() || a.is_empty() {
            return Err("Vector add shape mismatch".into());
        }
        let n = checked_i32(a.len(), "Vector add length")?;
        let mut out = stream
            .alloc_zeros::<f32>(a.len())
            .map_err(|e| format!("Allocating vector add output failed: {e}"))?;
        let mut launch = stream.launch_builder(&self.add);
        launch.arg(a);
        launch.arg(b);
        launch.arg(&mut out);
        launch.arg(&n);
        let grid = (a.len().div_ceil(THREADS as usize)) as u32;
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Launching vector add failed: {e}"))?;
        Ok(out)
    }

    pub fn embedding(
        &self,
        stream: &Arc<CudaStream>,
        table: &CudaSlice<f32>,
        token: usize,
        hidden: usize,
    ) -> Result<CudaSlice<f32>, String> {
        if hidden == 0 || table.len() % hidden != 0 || token >= table.len() / hidden {
            return Err("Embedding token or table shape is invalid".into());
        }
        let token = checked_i32(token, "Token id")?;
        let n = checked_i32(hidden, "Hidden size")?;
        let mut out = stream
            .alloc_zeros::<f32>(hidden)
            .map_err(|e| format!("Allocating embedding output failed: {e}"))?;
        let mut launch = stream.launch_builder(&self.embed);
        launch.arg(table);
        launch.arg(&mut out);
        launch.arg(&token);
        launch.arg(&n);
        let grid = (hidden.div_ceil(THREADS as usize)) as u32;
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Launching embedding lookup failed: {e}"))?;
        Ok(out)
    }

    pub fn rope(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        pos: usize,
        q_heads: usize,
        kv_heads: usize,
        dim: usize,
        theta: f32,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), String> {
        if dim % 2 != 0 || q.len() != q_heads * dim || k.len() != kv_heads * dim {
            return Err("RoPE tensor shape mismatch".into());
        }
        let mut q_out = stream
            .alloc_zeros::<f32>(q.len())
            .map_err(|e| format!("Allocating RoPE query failed: {e}"))?;
        let mut k_out = stream
            .alloc_zeros::<f32>(k.len())
            .map_err(|e| format!("Allocating RoPE key failed: {e}"))?;
        let (pos, qh, kh, d) = (
            checked_i32(pos, "RoPE position")?,
            checked_i32(q_heads, "query heads")?,
            checked_i32(kv_heads, "KV heads")?,
            checked_i32(dim, "head dimension")?,
        );
        let mut launch = stream.launch_builder(&self.rope);
        launch.arg(q);
        launch.arg(k);
        launch.arg(&mut q_out);
        launch.arg(&mut k_out);
        launch.arg(&pos);
        launch.arg(&qh);
        launch.arg(&kh);
        launch.arg(&d);
        launch.arg(&theta);
        let total = q.len().max(k.len());
        let grid = (total.div_ceil(THREADS as usize)) as u32;
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Launching RoPE failed: {e}"))?;
        Ok((q_out, k_out))
    }

    pub fn append_cache(
        &self,
        stream: &Arc<CudaStream>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        cache_k: &mut CudaSlice<f32>,
        cache_v: &mut CudaSlice<f32>,
        pos: usize,
        kv_dim: usize,
    ) -> Result<(), String> {
        if k.len() != kv_dim
            || v.len() != kv_dim
            || pos
                .checked_add(1)
                .and_then(|n| n.checked_mul(kv_dim))
                .map_or(true, |n| n > cache_k.len() || n > cache_v.len())
        {
            return Err("KV cache capacity or shape is invalid".into());
        }
        let pos = checked_i32(pos, "KV cache position")?;
        let n = checked_i32(kv_dim, "KV dimension")?;
        let mut launch = stream.launch_builder(&self.append_cache);
        launch.arg(k);
        launch.arg(v);
        launch.arg(cache_k);
        launch.arg(cache_v);
        launch.arg(&pos);
        launch.arg(&n);
        let grid = (kv_dim.div_ceil(THREADS as usize)) as u32;
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Appending KV cache failed: {e}"))?;
        Ok(())
    }

    /// Gather `tokens.len()` embedding rows into one `[batch, hidden]` buffer.
    pub fn embedding_batch(
        &self,
        stream: &Arc<CudaStream>,
        table: &CudaSlice<f32>,
        tokens: &[usize],
        hidden: usize,
    ) -> Result<CudaSlice<f32>, String> {
        if tokens.is_empty() || hidden == 0 || table.len() % hidden != 0 {
            return Err("Batched embedding inputs are invalid".into());
        }
        let vocab = table.len() / hidden;
        let ids: Vec<i32> = tokens
            .iter()
            .map(|&t| if t >= vocab { -1 } else { t as i32 })
            .collect();
        if ids.iter().any(|&t| t < 0) {
            return Err("Batched embedding token id out of range".into());
        }
        let batch = tokens.len();
        let total = batch
            .checked_mul(hidden)
            .ok_or("Batched embedding size overflow")?;
        checked_i32(batch, "Embedding batch")?;
        checked_i32(hidden, "Hidden size")?;
        let dev_tokens = stream
            .clone_htod(&ids)
            .map_err(|e| format!("Uploading batched token ids failed: {e}"))?;
        let mut out = stream
            .alloc_zeros::<f32>(total)
            .map_err(|e| format!("Allocating batched embedding output failed: {e}"))?;
        let (b, h) = (batch as i32, hidden as i32);
        let mut launch = stream.launch_builder(&self.embed_batch);
        launch.arg(table);
        launch.arg(&dev_tokens);
        launch.arg(&mut out);
        launch.arg(&b);
        launch.arg(&h);
        let grid = (total.div_ceil(THREADS as usize)) as u32;
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Launching batched embedding lookup failed: {e}"))?;
        Ok(out)
    }

    /// Batched RoPE over `[batch, q_dim]` / `[batch, kv_dim]` with positions
    /// `start_pos..start_pos+batch`. Same rotation math as `rope`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_batch(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        start_pos: usize,
        batch: usize,
        q_heads: usize,
        kv_heads: usize,
        dim: usize,
        theta: f32,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), String> {
        if dim % 2 != 0 || batch == 0 {
            return Err("Batched RoPE tensor shape mismatch".into());
        }
        if q.len() != batch * q_heads * dim || k.len() != batch * kv_heads * dim {
            return Err("Batched RoPE tensor shape mismatch".into());
        }
        let mut q_out = stream
            .alloc_zeros::<f32>(q.len())
            .map_err(|e| format!("Allocating batched RoPE query failed: {e}"))?;
        let mut k_out = stream
            .alloc_zeros::<f32>(k.len())
            .map_err(|e| format!("Allocating batched RoPE key failed: {e}"))?;
        let (sp, b, qh, kh, d) = (
            checked_i32(start_pos, "RoPE start position")?,
            checked_i32(batch, "RoPE batch")?,
            checked_i32(q_heads, "query heads")?,
            checked_i32(kv_heads, "KV heads")?,
            checked_i32(dim, "head dimension")?,
        );
        let mut launch = stream.launch_builder(&self.rope_batch);
        launch.arg(q);
        launch.arg(k);
        launch.arg(&mut q_out);
        launch.arg(&mut k_out);
        launch.arg(&sp);
        launch.arg(&b);
        launch.arg(&qh);
        launch.arg(&kh);
        launch.arg(&d);
        launch.arg(&theta);
        let width = (q_heads * dim).max(k_heads_mul(kv_heads, dim));
        let total = batch
            .checked_mul(width)
            .ok_or("Batched RoPE size overflow")?;
        let grid = (total.div_ceil(THREADS as usize)) as u32;
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Launching batched RoPE failed: {e}"))?;
        Ok((q_out, k_out))
    }

    /// Batched RoPE where every request row has its own absolute token position.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_batch_positions(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        positions: &[usize],
        q_heads: usize,
        kv_heads: usize,
        dim: usize,
        theta: f32,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), String> {
        let batch = positions.len();
        if dim % 2 != 0
            || batch == 0
            || q.len() != batch * q_heads * dim
            || k.len() != batch * kv_heads * dim
        {
            return Err("Per-request batched RoPE tensor shape mismatch".into());
        }
        let pos_i32 = positions
            .iter()
            .map(|&p| checked_i32(p, "RoPE position"))
            .collect::<Result<Vec<_>, _>>()?;
        let dev_positions = stream
            .clone_htod(&pos_i32)
            .map_err(|e| format!("Uploading RoPE positions failed: {e}"))?;
        let mut q_out = stream
            .alloc_zeros::<f32>(q.len())
            .map_err(|e| format!("Allocating batched RoPE query failed: {e}"))?;
        let mut k_out = stream
            .alloc_zeros::<f32>(k.len())
            .map_err(|e| format!("Allocating batched RoPE key failed: {e}"))?;
        let (b, qh, kh, d) = (
            checked_i32(batch, "RoPE batch")?,
            checked_i32(q_heads, "query heads")?,
            checked_i32(kv_heads, "KV heads")?,
            checked_i32(dim, "head dimension")?,
        );
        let mut launch = stream.launch_builder(&self.rope_batch_positions);
        launch.arg(q);
        launch.arg(k);
        launch.arg(&dev_positions);
        launch.arg(&mut q_out);
        launch.arg(&mut k_out);
        launch.arg(&b);
        launch.arg(&qh);
        launch.arg(&kh);
        launch.arg(&d);
        launch.arg(&theta);
        let width = (q_heads * dim).max(kv_heads * dim);
        let total = batch.checked_mul(width).ok_or("RoPE batch size overflow")?;
        let grid = u32::try_from(total.div_ceil(THREADS as usize))
            .map_err(|_| "RoPE grid exceeds CUDA range")?;
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Launching per-request batched RoPE failed: {e}"))?;
        Ok((q_out, k_out))
    }

    /// Copy row `row` of `[batch, width]` into a fresh `[width]` buffer.
    pub fn gather_row(
        &self,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<f32>,
        row: usize,
        batch: usize,
        width: usize,
    ) -> Result<CudaSlice<f32>, String> {
        if batch == 0 || width == 0 || row >= batch || input.len() != batch * width {
            return Err("Gather row shape mismatch".into());
        }
        let mut out = stream
            .alloc_zeros::<f32>(width)
            .map_err(|e| format!("Allocating gather output failed: {e}"))?;
        let (r, b, w) = (
            checked_i32(row, "Gather row")?,
            checked_i32(batch, "Gather batch")?,
            checked_i32(width, "Gather width")?,
        );
        let mut launch = stream.launch_builder(&self.gather_row);
        launch.arg(input);
        launch.arg(&mut out);
        launch.arg(&r);
        launch.arg(&b);
        launch.arg(&w);
        let grid = (width.div_ceil(THREADS as usize)) as u32;
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Launching gather_row failed: {e}"))?;
        Ok(out)
    }

    pub fn append_cache_batch(
        &self,
        stream: &Arc<CudaStream>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        cache_k: &mut CudaSlice<f32>,
        cache_v: &mut CudaSlice<f32>,
        start_pos: usize,
        batch: usize,
        kv_dim: usize,
    ) -> Result<(), String> {
        if batch == 0 || kv_dim == 0 {
            return Err("Batched KV cache dimensions must be non-zero".into());
        }
        let rows = batch
            .checked_mul(kv_dim)
            .ok_or("Batched KV cache size overflow")?;
        if k.len() != rows || v.len() != rows {
            return Err("Batched KV cache shape mismatch".into());
        }
        let end = start_pos
            .checked_add(batch)
            .ok_or("Batched KV cache position overflow")?;
        if end
            .checked_mul(kv_dim)
            .map_or(true, |n| n > cache_k.len() || n > cache_v.len())
        {
            return Err("KV cache capacity or shape is invalid".into());
        }
        let (sp, b, n) = (
            checked_i32(start_pos, "KV cache start")?,
            checked_i32(batch, "KV cache batch")?,
            checked_i32(kv_dim, "KV dimension")?,
        );
        let mut launch = stream.launch_builder(&self.append_cache_batch);
        launch.arg(k);
        launch.arg(v);
        launch.arg(cache_k);
        launch.arg(cache_v);
        launch.arg(&sp);
        launch.arg(&b);
        launch.arg(&n);
        let grid = (rows.div_ceil(THREADS as usize)) as u32;
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Appending batched KV cache failed: {e}"))?;
        Ok(())
    }

    pub fn append_cache_batch_f16(
        &self,
        stream: &Arc<CudaStream>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        cache_k: &mut CudaSlice<u16>,
        cache_v: &mut CudaSlice<u16>,
        start_pos: usize,
        batch: usize,
        kv_dim: usize,
    ) -> Result<(), String> {
        let total = batch.checked_mul(kv_dim).ok_or("KV append size overflow")?;
        let end = start_pos
            .checked_add(batch)
            .and_then(|rows| rows.checked_mul(kv_dim))
            .ok_or("KV cache append range overflow")?;
        if batch == 0
            || kv_dim == 0
            || k.len() != total
            || v.len() != total
            || end > cache_k.len()
            || end > cache_v.len()
        {
            return Err("FP16 KV cache capacity or shape is invalid".into());
        }
        let (start, rows, dim, n) = (
            checked_i32(start_pos, "KV cache position")?,
            checked_i32(batch, "KV cache batch")?,
            checked_i32(kv_dim, "KV dimension")?,
            checked_i32(total, "KV append size")?,
        );
        let mut launch = stream.launch_builder(&self.append_cache_batch_f16);
        launch.arg(k);
        launch.arg(v);
        launch.arg(cache_k);
        launch.arg(cache_v);
        launch.arg(&start);
        launch.arg(&rows);
        launch.arg(&dim);
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: ((n as u32).div_ceil(THREADS), 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("Launching FP16 KV cache append failed: {e}"))?;
        Ok(())
    }
}

#[inline]
fn k_heads_mul(heads: usize, dim: usize) -> usize {
    heads * dim
}
