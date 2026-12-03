// CUDA-core online-softmax attention for decode and the FP32 fallback. Each
// CTA owns one query head and streams bounded K/V tiles.
#include <cuda_fp16.h>
constexpr int WARP_SIZE = 32;

template <typename T>
__device__ float attention_to_float(T value) {
    return static_cast<float>(value);
}

template <>
__device__ float attention_to_float<unsigned short>(unsigned short value) {
    float converted;
    asm("cvt.f32.f16 %0, %1;" : "=f"(converted) : "h"(value));
    return converted;
}

template <typename T>
__device__ T attention_from_float(float value) {
    return static_cast<T>(value);
}

template <>
__device__ unsigned short attention_from_float<unsigned short>(float value) {
    unsigned short converted;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(converted) : "f"(value));
    return converted;
}

template <int TILE_SIZE, typename T>
__device__ void attention_flash_one_query(
    const T* __restrict__ q,
    const T* __restrict__ k_cache,
    const T* __restrict__ v_cache,
    T*       __restrict__ output,
    int query_row,
    int query_head,
    int num_query_heads,
    int seq_len,
    int kv_dim,
    int head_dim,
    int heads_per_kv,
    float scale,
    float* shared)
{
    float* scores = shared;
    float* reduction = scores + TILE_SIZE;
    float* output_acc = reduction + 1;

    const int tid = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const int kv_head = query_head / heads_per_kv;
    const int row_offset = query_row * num_query_heads * head_dim;
    const T* q_head = q + row_offset + query_head * head_dim;
    float running_max = -1.0e30f;
    float running_sum = 0.0f;

    for (int d = tid; d < head_dim; d += blockDim.x)
        output_acc[d] = 0.0f;
    __syncthreads();

    for (int tile_start = 0; tile_start < seq_len; tile_start += TILE_SIZE) {
        const int remaining = seq_len - tile_start;
        const int tile_len = remaining < TILE_SIZE ? remaining : TILE_SIZE;

        // A warp computes each Q.K score, reducing over contiguous dimensions.
        for (int j = warp; j < tile_len; j += warps_per_block) {
            float dot = 0.0f;
            const T* k_row = k_cache + (tile_start + j) * kv_dim + kv_head * head_dim;
            for (int d = lane; d < head_dim; d += WARP_SIZE)
                dot = fmaf(attention_to_float(q_head[d]), attention_to_float(k_row[d]), dot);
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
                dot += __shfl_down_sync(0xffffffff, dot, offset);
            if (lane == 0)
                scores[j] = dot * scale;
        }
        __syncthreads();

        // One warp reduces strided partials for the tile's scores. This avoids
        // a 256-thread block reduction and its barriers for every key tile.
        if (tid < WARP_SIZE) {
            float local_max = -1.0e30f;
            for (int j = tid; j < tile_len; j += WARP_SIZE)
                local_max = fmaxf(local_max, scores[j]);
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
                local_max = fmaxf(
                    local_max,
                    __shfl_down_sync(0xffffffff, local_max, offset));
            if (tid == 0)
                reduction[0] = local_max;
        }
        __syncthreads();
        const float tile_max = reduction[0];
        // All threads read tile_max before reduction[] is reused for the sum.
        __syncthreads();

        for (int j = tid; j < tile_len; j += blockDim.x) {
            scores[j] = expf(scores[j] - tile_max);
        }
        __syncthreads();
        if (tid < WARP_SIZE) {
            float local_sum = 0.0f;
            for (int j = tid; j < tile_len; j += WARP_SIZE)
                local_sum += scores[j];
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
                local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
            if (tid == 0)
                reduction[0] = local_sum;
        }
        __syncthreads();

        const float tile_sum = reduction[0];
        const float next_max = fmaxf(running_max, tile_max);
        const float old_scale = expf(running_max - next_max);
        const float tile_scale = expf(tile_max - next_max);
        const float next_sum = old_scale * running_sum + tile_scale * tile_sum;

        for (int d = tid; d < head_dim; d += blockDim.x) {
            float acc = old_scale * output_acc[d];
            for (int j = 0; j < tile_len; ++j)
                acc = fmaf(
                    tile_scale * scores[j],
                    attention_to_float(v_cache[(tile_start + j) * kv_dim + kv_head * head_dim + d]),
                    acc);
            output_acc[d] = acc;
        }
        running_max = next_max;
        running_sum = next_sum;
        // Finish reading scores before reusing their shared-memory storage.
        __syncthreads();
    }

    const int output_offset = query_row * num_query_heads * head_dim + query_head * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x)
        output[output_offset + d] = attention_from_float<T>(output_acc[d] / running_sum);
}

#define DEFINE_FLASH_DECODE(TILE) \
extern "C" __global__ void attention_decode_flash_##TILE( \
    const float* q, const float* k_cache, const float* v_cache, float* output, \
    int seq_len, int kv_dim, int head_dim, int heads_per_kv, float scale) \
{ \
    extern __shared__ float shared[]; \
    const int h = blockIdx.x; \
    attention_flash_one_query<TILE, float>(q, k_cache, v_cache, output, 0, h, (int)gridDim.x, \
        seq_len, kv_dim, head_dim, heads_per_kv, scale, shared); \
}

#define DEFINE_FLASH_PREFILL(TILE) \
extern "C" __global__ void attention_prefill_flash_##TILE( \
    const float* q, const float* k_cache, const float* v_cache, float* output, \
    int start_pos, int batch, int num_q_heads, int kv_dim, int head_dim, \
    int heads_per_kv, float scale) \
{ \
    extern __shared__ float shared[]; \
    const int row = blockIdx.x; \
    const int h = blockIdx.y; \
    if (row >= batch) return; \
    const int seq_len = start_pos + row + 1; \
    attention_flash_one_query<TILE, float>(q, k_cache, v_cache, output, row, h, num_q_heads, \
        seq_len, kv_dim, head_dim, heads_per_kv, scale, shared); \
}

DEFINE_FLASH_DECODE(256)
DEFINE_FLASH_DECODE(128)
DEFINE_FLASH_DECODE(64)
DEFINE_FLASH_DECODE(32)
DEFINE_FLASH_DECODE(16)
DEFINE_FLASH_DECODE(8)
DEFINE_FLASH_DECODE(4)
DEFINE_FLASH_PREFILL(256)
DEFINE_FLASH_PREFILL(128)
DEFINE_FLASH_PREFILL(64)
DEFINE_FLASH_PREFILL(32)
DEFINE_FLASH_PREFILL(16)
DEFINE_FLASH_PREFILL(8)
DEFINE_FLASH_PREFILL(4)

#define DEFINE_FLASH_DECODE_F16(TILE) \
extern "C" __global__ void attention_decode_flash_f16_##TILE( \
    const unsigned short* q, const unsigned short* k_cache, const unsigned short* v_cache, unsigned short* output, \
    int seq_len, int kv_dim, int head_dim, int heads_per_kv, float scale) \
{ \
    extern __shared__ float shared[]; \
    const int h = blockIdx.x; \
    attention_flash_one_query<TILE, unsigned short>(q, k_cache, v_cache, output, 0, h, (int)gridDim.x, \
        seq_len, kv_dim, head_dim, heads_per_kv, scale, shared); \
}

#define DEFINE_FLASH_PREFILL_F16(TILE) \
extern "C" __global__ void attention_prefill_flash_f16_##TILE( \
    const unsigned short* q, const unsigned short* k_cache, const unsigned short* v_cache, unsigned short* output, \
    int start_pos, int batch, int num_q_heads, int kv_dim, int head_dim, \
    int heads_per_kv, float scale) \
{ \
    extern __shared__ float shared[]; \
    const int row = blockIdx.x; \
    const int h = blockIdx.y; \
    if (row >= batch) return; \
    const int seq_len = start_pos + row + 1; \
    attention_flash_one_query<TILE, unsigned short>(q, k_cache, v_cache, output, row, h, num_q_heads, \
        seq_len, kv_dim, head_dim, heads_per_kv, scale, shared); \
}

DEFINE_FLASH_DECODE_F16(256)
DEFINE_FLASH_DECODE_F16(128)
DEFINE_FLASH_DECODE_F16(64)
DEFINE_FLASH_DECODE_F16(32)
DEFINE_FLASH_DECODE_F16(16)
DEFINE_FLASH_DECODE_F16(8)
DEFINE_FLASH_DECODE_F16(4)
DEFINE_FLASH_PREFILL_F16(256)
DEFINE_FLASH_PREFILL_F16(128)
DEFINE_FLASH_PREFILL_F16(64)
DEFINE_FLASH_PREFILL_F16(32)
DEFINE_FLASH_PREFILL_F16(16)
DEFINE_FLASH_PREFILL_F16(8)
DEFINE_FLASH_PREFILL_F16(4)

// Split-KV decode: each CTA owns one query head and a bounded sequence chunk.
// The CTA writes an online-softmax numerator, denominator, and max; a second
// kernel combines those partial results using the same stable softmax identity.
constexpr int SPLIT_KV_CHUNK_SIZE = 1024;
constexpr int SPLIT_KV_PREFILL_CHUNK_SIZE = 2048;
constexpr int SPLIT_KV_PREFILL_QUERY_ROWS = 256;

template <int TILE_SIZE, typename T>
__device__ void attention_flash_one_query_split(
    const T* __restrict__ q,
    const T* __restrict__ k_cache,
    const T* __restrict__ v_cache,
    int query_head,
    int query_row,
    int partial_row,
    int partial_rows,
    int partial_split,
    int num_query_heads,
    int kv_dim,
    int head_dim,
    int heads_per_kv,
    float scale,
    int chunk_start,
    int chunk_end,
    float* __restrict__ partial_output,
    float* __restrict__ partial_stats,
    float* shared)
{
    float* scores = shared;
    float* reduction = scores + TILE_SIZE;
    float* output_acc = reduction + 1;
    const int tid = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const int kv_head = query_head / heads_per_kv;
    const T* q_head = q + (query_row * num_query_heads + query_head) * head_dim;
    float running_max = -1.0e30f;
    float running_sum = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) output_acc[d] = 0.0f;
    __syncthreads();

    for (int tile_start = chunk_start; tile_start < chunk_end; tile_start += TILE_SIZE) {
        const int tile_len = min(TILE_SIZE, chunk_end - tile_start);
        for (int j = warp; j < tile_len; j += warps_per_block) {
            float dot = 0.0f;
            const T* k_row = k_cache + (tile_start + j) * kv_dim + kv_head * head_dim;
            for (int d = lane; d < head_dim; d += WARP_SIZE)
                dot = fmaf(attention_to_float(q_head[d]), attention_to_float(k_row[d]), dot);
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
                dot += __shfl_down_sync(0xffffffff, dot, offset);
            if (lane == 0) scores[j] = dot * scale;
        }
        __syncthreads();
        if (tid < WARP_SIZE) {
            float local_max = -1.0e30f;
            for (int j = tid; j < tile_len; j += WARP_SIZE)
                local_max = fmaxf(local_max, scores[j]);
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
                local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
            if (tid == 0) reduction[0] = local_max;
        }
        __syncthreads();
        const float tile_max = reduction[0];
        __syncthreads();
        for (int j = tid; j < tile_len; j += blockDim.x)
            scores[j] = expf(scores[j] - tile_max);
        __syncthreads();
        if (tid < WARP_SIZE) {
            float local_sum = 0.0f;
            for (int j = tid; j < tile_len; j += WARP_SIZE) local_sum += scores[j];
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
                local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
            if (tid == 0) reduction[0] = local_sum;
        }
        __syncthreads();
        const float tile_sum = reduction[0];
        const float next_max = fmaxf(running_max, tile_max);
        const float old_scale = expf(running_max - next_max);
        const float tile_scale = expf(tile_max - next_max);
        const float next_sum = old_scale * running_sum + tile_scale * tile_sum;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            float acc = old_scale * output_acc[d];
            for (int j = 0; j < tile_len; ++j)
                acc = fmaf(tile_scale * scores[j],
                    attention_to_float(v_cache[(tile_start + j) * kv_dim + kv_head * head_dim + d]), acc);
            output_acc[d] = acc;
        }
        running_max = next_max;
        running_sum = next_sum;
        __syncthreads();
    }

    const int partial_index = partial_split * partial_rows * num_query_heads
        + partial_row * num_query_heads + query_head;
    const int stats_offset = partial_index * 2;
    if (tid == 0) {
        partial_stats[stats_offset] = running_max;
        partial_stats[stats_offset + 1] = running_sum;
    }
    const int output_offset = partial_index * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x)
        partial_output[output_offset + d] = output_acc[d];
}

#define DEFINE_SPLIT_KV(T, SUFFIX) \
extern "C" __global__ void attention_decode_split_kv_##SUFFIX( \
    const T* q, const T* k_cache, const T* v_cache, float* partial_output, \
    float* partial_stats, int seq_len, int kv_dim, int head_dim, int heads_per_kv, float scale, int chunk_size) \
{ \
    extern __shared__ float shared[]; \
    const int query_head = blockIdx.x; \
    const int chunk_start = blockIdx.y * chunk_size; \
    const int chunk_end = min(seq_len, chunk_start + chunk_size); \
    attention_flash_one_query_split<256, T>(q, k_cache, v_cache, query_head, 0, 0, 1, \
        blockIdx.y, (int)gridDim.x, kv_dim, head_dim, heads_per_kv, scale, chunk_start, chunk_end, \
        partial_output, partial_stats, shared); \
}

DEFINE_SPLIT_KV(float, f32)
DEFINE_SPLIT_KV(unsigned short, f16)

#define DEFINE_SPLIT_KV_PREFILL(T, SUFFIX) \
extern "C" __global__ void attention_prefill_split_kv_##SUFFIX( \
    const T* q, const T* k_cache, const T* v_cache, float* partial_output, \
    float* partial_stats, int start_pos, int query_row_start, int partial_rows, \
    int num_q_heads, int kv_dim, int head_dim, int heads_per_kv, float scale) \
{ \
    extern __shared__ float shared[]; \
    const int local_row = blockIdx.x; \
    const int query_row = query_row_start + local_row; \
    const int query_head = blockIdx.y; \
    const int seq_len = start_pos + query_row + 1; \
    const int chunk_start = blockIdx.z * SPLIT_KV_PREFILL_CHUNK_SIZE; \
    const int chunk_end = min(seq_len, chunk_start + SPLIT_KV_PREFILL_CHUNK_SIZE); \
    attention_flash_one_query_split<256, T>(q, k_cache, v_cache, query_head, \
        query_row, local_row, partial_rows, blockIdx.z, num_q_heads, kv_dim, head_dim, \
        heads_per_kv, scale, chunk_start, chunk_end, partial_output, partial_stats, shared); \
}

DEFINE_SPLIT_KV_PREFILL(float, f32)
DEFINE_SPLIT_KV_PREFILL(unsigned short, f16)

template <typename T>
__device__ void attention_prefill_split_kv_reduce_body(
    const float* __restrict__ partial_output,
    const float* __restrict__ partial_stats,
    T* __restrict__ output,
    int query_row_start,
    int num_splits,
    int partial_rows,
    int num_query_heads,
    int head_dim,
    float* merged)
{
    float& merged_max = merged[0];
    float& merged_sum = merged[1];
    const int local_row = blockIdx.x;
    const int query_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int partial_index = local_row * num_query_heads + query_head;
    if (tid == 0) {
        float max_value = -1.0e30f;
        for (int split = 0; split < num_splits; ++split) {
            const int stats_offset = (split * partial_rows * num_query_heads + partial_index) * 2;
            max_value = fmaxf(max_value, partial_stats[stats_offset]);
        }
        float sum = 0.0f;
        for (int split = 0; split < num_splits; ++split) {
            const int stats_offset = (split * partial_rows * num_query_heads + partial_index) * 2;
            sum += expf(partial_stats[stats_offset] - max_value)
                * partial_stats[stats_offset + 1];
        }
        merged_max = max_value;
        merged_sum = sum;
    }
    __syncthreads();
    const int query_row = query_row_start + local_row;
    for (int dim = tid; dim < head_dim; dim += blockDim.x) {
        float value = 0.0f;
        for (int split = 0; split < num_splits; ++split) {
            const int partial_index = split * partial_rows * num_query_heads
                + local_row * num_query_heads + query_head;
            const int stats_offset = partial_index * 2;
            const int output_offset = partial_index * head_dim + dim;
            value += expf(partial_stats[stats_offset] - merged_max)
                * partial_output[output_offset];
        }
        output[(query_row * num_query_heads + query_head) * head_dim + dim]
            = attention_from_float<T>(value / merged_sum);
    }
}

#define DEFINE_SPLIT_KV_PREFILL_REDUCE(T, SUFFIX) \
extern "C" __global__ void attention_prefill_split_kv_reduce_##SUFFIX( \
    const float* partial_output, const float* partial_stats, T* output, \
    int query_row_start, int num_splits, int partial_rows, \
    int num_query_heads, int head_dim) \
{ \
    __shared__ float merged[2]; \
    attention_prefill_split_kv_reduce_body<T>(partial_output, partial_stats, output, \
        query_row_start, num_splits, partial_rows, num_query_heads, head_dim, merged); \
}

DEFINE_SPLIT_KV_PREFILL_REDUCE(float, f32)
DEFINE_SPLIT_KV_PREFILL_REDUCE(unsigned short, f16)

template <typename T>
__device__ void attention_decode_split_kv_reduce_body(
    const float* __restrict__ partial_output,
    const float* __restrict__ partial_stats,
    T* __restrict__ output,
    int num_splits,
    int num_query_heads,
    int head_dim,
    float* merged)
{
    float& merged_max = merged[0];
    float& merged_sum = merged[1];
    const int query_head = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid == 0) {
        float max_value = -1.0e30f;
        for (int split = 0; split < num_splits; ++split)
            max_value = fmaxf(max_value, partial_stats[(split * num_query_heads + query_head) * 2]);
        float sum = 0.0f;
        for (int split = 0; split < num_splits; ++split) {
            const int offset = (split * num_query_heads + query_head) * 2;
            sum += expf(partial_stats[offset] - max_value) * partial_stats[offset + 1];
        }
        merged_max = max_value;
        merged_sum = sum;
    }
    __syncthreads();
    for (int dim = tid; dim < head_dim; dim += blockDim.x) {
        float value = 0.0f;
        for (int split = 0; split < num_splits; ++split) {
            const int stats_offset = (split * num_query_heads + query_head) * 2;
            const int output_offset = (split * num_query_heads + query_head) * head_dim + dim;
            value += expf(partial_stats[stats_offset] - merged_max) * partial_output[output_offset];
        }
        output[query_head * head_dim + dim] = attention_from_float<T>(value / merged_sum);
    }
}

extern "C" __global__ void attention_decode_split_kv_reduce_f32(
    const float* partial_output, const float* partial_stats, float* output,
    int num_splits, int num_query_heads, int head_dim)
{
    __shared__ float merged[2];
    attention_decode_split_kv_reduce_body<float>(partial_output, partial_stats, output,
        num_splits, num_query_heads, head_dim, merged);
}

extern "C" __global__ void attention_decode_split_kv_reduce_f16(
    const float* partial_output, const float* partial_stats, unsigned short* output,
    int num_splits, int num_query_heads, int head_dim)
{
    __shared__ float merged[2];
    attention_decode_split_kv_reduce_body<unsigned short>(partial_output, partial_stats, output,
        num_splits, num_query_heads, head_dim, merged);
}

// Optimized FP16 decode: 1 CTA per query head, 128 threads. Each thread owns
// one output dimension (for D=64/128), keeping the FP32 output accumulator in
// registers. K/V tiles are loaded cooperatively into shared memory with
// vectorized 16-byte loads. Online softmax uses warp shuffles. Shared layout:
// q_sh[D] + kv_tile[TILE*D] + scores[TILE] + reduce[2].
template <int HEAD_DIM, int TILE_SIZE>
__device__ void attention_decode_flash_v2_f16_body(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    unsigned short* __restrict__ output,
    float* __restrict__ partial_output,
    float* __restrict__ partial_stats,
    int query_row,
    int query_head,
    int num_query_heads,
    int kv_dim,
    int heads_per_kv,
    float scale,
    int chunk_start,
    int chunk_end,
    int split_index,
    int num_splits,
    int partial_rows,
    int local_row) {
  constexpr int kThreads = 128;
  constexpr int kVecsPerRow = HEAD_DIM / 8; // 8 halfs per uint4
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps_per_block = kThreads / WARP_SIZE;
  const int kv_head = query_head / heads_per_kv;
  const bool active_dim = tid < HEAD_DIM;
  const int d_out = tid;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* q_sh = reinterpret_cast<__half*>(smem_raw);                          // [HEAD_DIM]
  __half* kv_tile = q_sh + HEAD_DIM;                                            // [TILE_SIZE, HEAD_DIM]
  float* scores = reinterpret_cast<float*>(kv_tile + TILE_SIZE * HEAD_DIM);    // [TILE_SIZE]
  float* reduce = scores + TILE_SIZE;                                           // [2]

  // Load Q once.
  for (int d = tid; d < HEAD_DIM; d += kThreads)
    q_sh[d] = reinterpret_cast<const __half*>(q)[(query_row * num_query_heads + query_head) * HEAD_DIM + d];

  float acc = 0.0f;
  float running_max = -1.0e30f;
  float running_sum = 0.0f;
  __syncthreads();

  for (int tile_start = chunk_start; tile_start < chunk_end; tile_start += TILE_SIZE) {
    const int tile_len = min(TILE_SIZE, chunk_end - tile_start);

    // Cooperative K load.
    const int vecs_total = TILE_SIZE * kVecsPerRow;
    for (int vec = tid; vec < vecs_total; vec += kThreads) {
      const int key = vec / kVecsPerRow;
      const int col = vec - key * kVecsPerRow;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (key < tile_len) {
        const int key_pos = tile_start + key;
        const int offset = key_pos * kv_dim + kv_head * HEAD_DIM + col * 8;
        val = *reinterpret_cast<const uint4*>(reinterpret_cast<const unsigned short*>(k_cache) + offset);
      }
      reinterpret_cast<uint4*>(kv_tile)[vec] = val;
    }
    __syncthreads();

    // Scores: each warp owns keys, lanes reduce over D.
    for (int j = warp; j < tile_len; j += warps_per_block) {
      float dot = 0.0f;
      const __half* k_row = kv_tile + j * HEAD_DIM;
      for (int d = lane; d < HEAD_DIM; d += WARP_SIZE)
        dot = fmaf(__half2float(q_sh[d]), __half2float(k_row[d]), dot);
      for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        dot += __shfl_down_sync(0xffffffff, dot, offset);
      if (lane == 0) scores[j] = dot * scale;
    }
    __syncthreads();

    // Online softmax: one warp finds max and sum of exp.
    float tile_max = -1.0e30f;
    if (tid < WARP_SIZE) {
      float local_max = -1.0e30f;
      for (int j = tid; j < tile_len; j += WARP_SIZE) local_max = fmaxf(local_max, scores[j]);
      for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
      if (lane == 0) reduce[0] = local_max;
    }
    __syncthreads();
    tile_max = reduce[0];

    if (tid < WARP_SIZE) {
      float local_sum = 0.0f;
      for (int j = tid; j < tile_len; j += WARP_SIZE) {
        float p = expf(scores[j] - tile_max);
        scores[j] = p;
        local_sum += p;
      }
      for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
      if (lane == 0) reduce[1] = local_sum;
    }
    __syncthreads();
    const float tile_sum = reduce[1];

    const float next_max = fmaxf(running_max, tile_max);
    const float old_scale = expf(running_max - next_max);
    const float tile_scale = expf(tile_max - next_max);
    running_sum = old_scale * running_sum + tile_scale * tile_sum;
    running_max = next_max;

    // Load V over kv_tile.
    for (int vec = tid; vec < vecs_total; vec += kThreads) {
      const int key = vec / kVecsPerRow;
      const int col = vec - key * kVecsPerRow;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (key < tile_len) {
        const int key_pos = tile_start + key;
        const int offset = key_pos * kv_dim + kv_head * HEAD_DIM + col * 8;
        val = *reinterpret_cast<const uint4*>(reinterpret_cast<const unsigned short*>(v_cache) + offset);
      }
      reinterpret_cast<uint4*>(kv_tile)[vec] = val;
    }
    __syncthreads();

    // Accumulate output in registers. All threads read scores; active dim reads V column.
    if (active_dim) {
      float a = old_scale * acc;
      for (int j = 0; j < tile_len; ++j)
        a = fmaf(tile_scale * scores[j], __half2float(kv_tile[j * HEAD_DIM + d_out]), a);
      acc = a;
    }
    __syncthreads(); // scores/kv_tile reused next iteration
  }

  if (partial_output != nullptr) {
    const int partial_index = split_index * partial_rows * num_query_heads + local_row * num_query_heads + query_head;
    if (tid == 0) {
      partial_stats[partial_index * 2] = running_max;
      partial_stats[partial_index * 2 + 1] = running_sum;
    }
    if (active_dim)
      partial_output[partial_index * HEAD_DIM + d_out] = acc;
  } else if (active_dim) {
    const int out_base = (query_row * num_query_heads + query_head) * HEAD_DIM;
    reinterpret_cast<__half*>(output)[out_base + d_out] = __float2half(acc / running_sum);
  }
}

extern "C" __global__ void attention_decode_flash_v2_f16_64(
    const unsigned short* q, const unsigned short* k_cache, const unsigned short* v_cache,
    unsigned short* output, int seq_len, int kv_dim, int head_dim_unused, int heads_per_kv, float scale) {
  (void)head_dim_unused;
  attention_decode_flash_v2_f16_body<64, 256>(
      q, k_cache, v_cache, output, nullptr, nullptr, 0, blockIdx.x, gridDim.x, kv_dim,
      heads_per_kv, scale, 0, seq_len, 0, 1, 1, 0);
}

extern "C" __global__ void attention_decode_flash_v2_f16_128(
    const unsigned short* q, const unsigned short* k_cache, const unsigned short* v_cache,
    unsigned short* output, int seq_len, int kv_dim, int head_dim_unused, int heads_per_kv, float scale) {
  (void)head_dim_unused;
  attention_decode_flash_v2_f16_body<128, 128>(
      q, k_cache, v_cache, output, nullptr, nullptr, 0, blockIdx.x, gridDim.x, kv_dim,
      heads_per_kv, scale, 0, seq_len, 0, 1, 1, 0);
}

extern "C" __global__ void attention_decode_split_kv_v2_f16_64(
    const unsigned short* q, const unsigned short* k_cache, const unsigned short* v_cache,
    float* partial_output, float* partial_stats, int seq_len, int kv_dim,
    int head_dim_unused, int heads_per_kv, float scale, int chunk_size) {
  (void)head_dim_unused;
  const int split = blockIdx.y;
  const int splits = gridDim.y;
  const int chunk_start = split * chunk_size;
  const int chunk_end = min(seq_len, chunk_start + chunk_size);
  attention_decode_flash_v2_f16_body<64, 256>(
      q, k_cache, v_cache, nullptr, partial_output, partial_stats, 0, blockIdx.x, gridDim.x, kv_dim,
      heads_per_kv, scale, chunk_start, chunk_end, split, splits, 1, 0);
}

extern "C" __global__ void attention_decode_split_kv_v2_f16_128(
    const unsigned short* q, const unsigned short* k_cache, const unsigned short* v_cache,
    float* partial_output, float* partial_stats, int seq_len, int kv_dim,
    int head_dim_unused, int heads_per_kv, float scale, int chunk_size) {
  (void)head_dim_unused;
  const int split = blockIdx.y;
  const int splits = gridDim.y;
  const int chunk_start = split * chunk_size;
  const int chunk_end = min(seq_len, chunk_start + chunk_size);
  attention_decode_flash_v2_f16_body<128, 128>(
      q, k_cache, v_cache, nullptr, partial_output, partial_stats, 0, blockIdx.x, gridDim.x, kv_dim,
      heads_per_kv, scale, chunk_start, chunk_end, split, splits, 1, 0);
}

// V100-compatible, Tensor Core FlashAttention-style prefill. A CTA owns four
// query positions for every query head sharing one KV head. It stages one
// 32-key K/V tile, reuses it across those query rows/heads, computes QK and PV
// with FP16 WMMA, and updates the softmax and output online. The output stays
// in shared memory until the complete key sequence has been consumed.
#include <mma.h>

extern "C" __global__ void attention_prefill_flash_gqa_f16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    unsigned short* __restrict__ output,
    int start_pos,
    int batch,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {
  using namespace nvcuda;
  constexpr int kQueryRows = 32;
  constexpr int kKeyTile = 32;
  constexpr int kMaxHeadDim = 128;
  constexpr int kQueryTileRows = 4;

  __shared__ __align__(16) __half q_tile[kQueryRows * kMaxHeadDim];
  // This buffer holds K in row-major form for QK, then V transposed for PV.
  // Reusing it keeps the complete CTA footprint below V100's shared-memory
  // limit without rereading either tensor from global memory.
  __shared__ __align__(16) __half kv_tile[kKeyTile * kMaxHeadDim];
  __shared__ __align__(16) float scores[kQueryRows * kKeyTile];
  __shared__ __align__(16) __half probabilities[kQueryRows * kKeyTile];
  __shared__ __align__(16) float output_acc[kQueryRows * kMaxHeadDim];
  __shared__ float row_max[kQueryRows];
  __shared__ float row_sum[kQueryRows];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int query_start = blockIdx.x * kQueryTileRows;
  const int kv_head = blockIdx.y;
  const int heads_per_kv = num_q_heads / num_kv_heads;
  const int active_rows = min(kQueryRows, kQueryTileRows * heads_per_kv);
  const int kv_dim = num_kv_heads * head_dim;
  const int total_kv_len = start_pos + batch;
  const int query_kv_limit = start_pos + min(batch, query_start + kQueryTileRows);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  // Pack four query positions and all heads in this GQA group into WMMA rows.
  for (int index = tid; index < kQueryRows * kMaxHeadDim; index += blockDim.x) {
    const int row = index / kMaxHeadDim;
    const int dim = index % kMaxHeadDim;
    const int query_row = query_start + row / heads_per_kv;
    const int query_head = kv_head * heads_per_kv + row % heads_per_kv;
    if (row < active_rows && query_row < batch && dim < head_dim) {
      const int offset = (query_row * num_q_heads + query_head) * head_dim + dim;
      q_tile[index] = reinterpret_cast<const __half*>(q)[offset];
    } else {
      q_tile[index] = __float2half(0.0f);
    }
  }
  for (int index = tid; index < kQueryRows * kMaxHeadDim; index += blockDim.x)
    output_acc[index] = 0.0f;
  for (int row = tid; row < kQueryRows; row += blockDim.x) {
    row_max[row] = -1.0e30f;
    row_sum[row] = 0.0f;
  }
  __syncthreads();

  for (int tile_start = 0; tile_start < query_kv_limit; tile_start += kKeyTile) {
    for (int index = tid; index < kKeyTile * kMaxHeadDim; index += blockDim.x) {
      const int key = index / kMaxHeadDim;
      const int dim = index % kMaxHeadDim;
      const int key_pos = tile_start + key;
      if (key_pos < total_kv_len && dim < head_dim) {
        const int offset = key_pos * kv_dim + kv_head * head_dim + dim;
        kv_tile[index] = reinterpret_cast<const __half*>(k_cache)[offset];
      } else {
        kv_tile[index] = __float2half(0.0f);
      }
    }
    __syncthreads();

    // Four warps calculate two 16-row halves by two 16-key halves.
    if (warp < 4) {
      const int row_block = warp / 2;
      const int key_offset = (warp % 2) * 16;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.0f);
      for (int dim = 0; dim < head_dim; dim += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
        wmma::load_matrix_sync(a, q_tile + row_block * 16 * kMaxHeadDim + dim, kMaxHeadDim);
        wmma::load_matrix_sync(b, kv_tile + key_offset * kMaxHeadDim + dim, kMaxHeadDim);
        wmma::mma_sync(acc, a, b, acc);
      }
      wmma::store_matrix_sync(
          scores + row_block * 16 * kKeyTile + key_offset,
          acc,
          kKeyTile,
          wmma::mem_row_major);
    }
    __syncthreads();

    // A warp reduces one query row at a time and handles four rows per tile.
    for (int row = warp; row < kQueryRows; row += 8) {
      const int query_row = query_start + row / heads_per_kv;
      const bool active = row < active_rows && query_row < batch;
      const int query_pos = start_pos + query_row;
      float score = scores[row * kKeyTile + lane] * scale;
      const int key_pos = tile_start + lane;
      const bool valid = active && key_pos < total_kv_len && key_pos <= query_pos;
      if (!valid) score = -1.0e30f;
      scores[row * kKeyTile + lane] = score;
      float tile_max = score;
      for (int offset = 16; offset > 0; offset >>= 1)
        tile_max = fmaxf(tile_max, __shfl_down_sync(0xffffffff, tile_max, offset));
      tile_max = __shfl_sync(0xffffffff, tile_max, 0);
      const float old_max = row_max[row];
      const float next_max = fmaxf(old_max, tile_max);
      const float alpha = expf(old_max - next_max);
      const float probability = valid ? expf(score - next_max) : 0.0f;
      float tile_sum = probability;
      for (int offset = 16; offset > 0; offset >>= 1)
        tile_sum += __shfl_down_sync(0xffffffff, tile_sum, offset);
      tile_sum = __shfl_sync(0xffffffff, tile_sum, 0);
      __syncwarp();
      if (lane == 0) {
        row_max[row] = next_max;
        row_sum[row] = alpha * row_sum[row] + tile_sum;
      }
      probabilities[row * kKeyTile + lane] = __float2half(probability);
      for (int dim = lane; dim < kMaxHeadDim; dim += WARP_SIZE)
        output_acc[row * kMaxHeadDim + dim] *= alpha;
    }
    __syncthreads();

    // The QK phase is complete, so reuse K's shared-memory allocation for
    // transposed V. Each element is still loaded from global memory once.
    for (int index = tid; index < kKeyTile * kMaxHeadDim; index += blockDim.x) {
      const int key = index / kMaxHeadDim;
      const int dim = index % kMaxHeadDim;
      const int key_pos = tile_start + key;
      if (key_pos < total_kv_len && dim < head_dim) {
        const int offset = key_pos * kv_dim + kv_head * head_dim + dim;
        kv_tile[dim * kKeyTile + key] = reinterpret_cast<const __half*>(v_cache)[offset];
      } else {
        kv_tile[dim * kKeyTile + key] = __float2half(0.0f);
      }
    }
    __syncthreads();

    // Eight warps own output-column tiles; each handles both query-row halves.
    if (warp < kMaxHeadDim / 16) {
      const int dim_offset = warp * 16;
      for (int row_block = 0; row_block < 2; ++row_block) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::load_matrix_sync(
            acc,
            output_acc + row_block * 16 * kMaxHeadDim + dim_offset,
            kMaxHeadDim,
            wmma::mem_row_major);
        for (int key_offset = 0; key_offset < kKeyTile; key_offset += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
          wmma::load_matrix_sync(
              a,
              probabilities + row_block * 16 * kKeyTile + key_offset,
              kKeyTile);
          wmma::load_matrix_sync(b, kv_tile + dim_offset * kKeyTile + key_offset, kKeyTile);
          wmma::mma_sync(acc, a, b, acc);
        }
        wmma::store_matrix_sync(
            output_acc + row_block * 16 * kMaxHeadDim + dim_offset,
            acc,
            kMaxHeadDim,
            wmma::mem_row_major);
      }
    }
    __syncthreads();
  }

  for (int index = tid; index < kQueryRows * kMaxHeadDim; index += blockDim.x) {
    const int row = index / kMaxHeadDim;
    const int dim = index % kMaxHeadDim;
    const int query_row = query_start + row / heads_per_kv;
    if (row < active_rows && query_row < batch && dim < head_dim) {
      const int query_head = kv_head * heads_per_kv + row % heads_per_kv;
      const int offset = (query_row * num_q_heads + query_head) * head_dim + dim;
      output_acc[index] /= row_sum[row];
      reinterpret_cast<__half*>(output)[offset] = __float2half_rn(output_acc[index]);
    }
  }
}

// FlashAttention-2-style causal prefill for V100. Unlike the split-KV path,
// this splits the *query* dimension: each CTA owns 64 packed (query position,
// query head) rows and streams 32-key K/V tiles through them. Four warps each
// own 16 rows; Q and the output accumulator stay in registers for the whole
// key loop, and the online-softmax state is warp-local (shuffle reductions
// only), so there are no block-wide softmax barriers. K and V use separate
// shared buffers, which removes the transposed-V pass of the older kernel.
//
// Packed row r maps to query position r / heads_per_kv and query head
// kv_head * heads_per_kv + r % heads_per_kv. The Volta m16n16k16 accumulator
// layout (verified on sm_70 with this toolchain) lets each lane know which two
// rows and four columns per fragment element it owns; that lets the kernel
// rescale the register-resident output and write results without a
// shared-memory round trip.
__device__ __forceinline__ int wmma_acc_row_base(int lane) {
  return (lane & 1) + (((lane >> 2) & 1) << 3) + ((lane >> 4) << 2);
}

__device__ __forceinline__ int wmma_acc_col_base(int lane) {
  return (((lane >> 1) & 1) << 1) + (((lane >> 3) & 1) << 3);
}

template <int HEAD_DIM>
__device__ void attention_prefill_flash_v2_gqa_f16_body(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    unsigned short* __restrict__ output,
    int start_pos,
    int batch,
    int num_q_heads,
    int num_kv_heads) {
  using namespace nvcuda;
  constexpr int kWarps = 4;
  constexpr int kQueryRows = kWarps * 16;
  constexpr int kKeyTile = 32;
  constexpr int kDBlocks = HEAD_DIM / 16;
  constexpr int kPStride = kKeyTile + 8;
  constexpr int kVecsPerRow = HEAD_DIM / 8;

  __shared__ __align__(32) __half q_stage[16 * HEAD_DIM];
  __shared__ __align__(32) __half k_tile[kKeyTile * HEAD_DIM];
  __shared__ __align__(32) __half v_tile[kKeyTile * HEAD_DIM];
  __shared__ __align__(32) __half p_tile[kWarps * 16 * kPStride];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int kv_head = blockIdx.y;
  const int heads_per_kv = num_q_heads / num_kv_heads;
  const int kv_dim = num_kv_heads * HEAD_DIM;
  const int total_rows = batch * heads_per_kv;
  const int row_start = blockIdx.x * kQueryRows;
  const int flat_row_start = row_start + warp * 16;
  const int total_kv_len = start_pos + batch;
  const int row_end = min(row_start + kQueryRows, total_rows);
  const int max_pos = (row_end - 1) / heads_per_kv;
  const int query_limit = min(total_kv_len, start_pos + max_pos + 1);
  const float scale = rsqrtf(static_cast<float>(HEAD_DIM));

  if (row_start >= total_rows) return;

  const int row_base = wmma_acc_row_base(lane);
  const int col_base = wmma_acc_col_base(lane);
  const int flat0 = flat_row_start + row_base;
  const int flat1 = flat0 + 2;
  const int query_pos0 = start_pos + (flat0 < total_rows ? flat0 / heads_per_kv : 0);
  const int query_pos1 = start_pos + (flat1 < total_rows ? flat1 / heads_per_kv : 0);
  const int output_row0 = flat0 < total_rows
      ? (flat0 / heads_per_kv) * num_q_heads + kv_head * heads_per_kv + (flat0 % heads_per_kv)
      : -1;
  const int output_row1 = flat1 < total_rows
      ? (flat1 / heads_per_kv) * num_q_heads + kv_head * heads_per_kv + (flat1 % heads_per_kv)
      : -1;

  // Stage Q one warp at a time through a 16-row buffer, then keep the
  // fragments in registers for the complete key loop.
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[kDBlocks];
  for (int stage_warp = 0; stage_warp < kWarps; ++stage_warp) {
    if (warp == stage_warp) {
      const int stage_row_start = row_start + stage_warp * 16;
      for (int index = lane; index < 16 * HEAD_DIM; index += WARP_SIZE) {
        const int row = index / HEAD_DIM;
        const int dim = index % HEAD_DIM;
        const int flat = stage_row_start + row;
        __half value = __float2half(0.0f);
        if (flat < total_rows) {
          const int pos = flat / heads_per_kv;
          const int head = flat - pos * heads_per_kv;
          const int offset = (pos * num_q_heads + kv_head * heads_per_kv + head) * HEAD_DIM + dim;
          value = reinterpret_cast<const __half*>(q)[offset];
        }
        q_stage[index] = value;
      }
    }
    __syncthreads();
    if (warp == stage_warp) {
#pragma unroll
      for (int d = 0; d < kDBlocks; ++d)
        wmma::load_matrix_sync(q_frag[d], q_stage + d * 16, HEAD_DIM);
    }
    __syncthreads();
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[kDBlocks];
#pragma unroll
  for (int d = 0; d < kDBlocks; ++d)
    wmma::fill_fragment(o_frag[d], 0.0f);

  float running_max0 = -1.0e30f;
  float running_max1 = -1.0e30f;
  float running_sum0 = 0.0f;
  float running_sum1 = 0.0f;
  __half* p_warp = p_tile + warp * 16 * kPStride;

  for (int tile_start = 0; tile_start < query_limit; tile_start += kKeyTile) {
    // The previous tile's PV must finish reading K/V before they are reused.
    if (tile_start > 0) __syncthreads();

    for (int vec = tid; vec < kKeyTile * kVecsPerRow; vec += blockDim.x) {
      const int key = vec / kVecsPerRow;
      const int col = vec - key * kVecsPerRow;
      const int key_pos = tile_start + key;
      uint4 kval = make_uint4(0, 0, 0, 0);
      uint4 vval = make_uint4(0, 0, 0, 0);
      if (key_pos < total_kv_len) {
        const int offset = key_pos * kv_dim + kv_head * HEAD_DIM + col * 8;
        kval = *reinterpret_cast<const uint4*>(k_cache + offset);
        vval = *reinterpret_cast<const uint4*>(v_cache + offset);
      }
      reinterpret_cast<uint4*>(k_tile)[key * kVecsPerRow + col] = kval;
      reinterpret_cast<uint4*>(v_tile)[key * kVecsPerRow + col] = vval;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> score[2];
#pragma unroll
    for (int key_block = 0; key_block < 2; ++key_block)
      wmma::fill_fragment(score[key_block], 0.0f);
#pragma unroll
    for (int d = 0; d < kDBlocks; ++d) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb0;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb1;
      wmma::load_matrix_sync(kb0, k_tile + 0 * HEAD_DIM + d * 16, HEAD_DIM);
      wmma::load_matrix_sync(kb1, k_tile + 16 * HEAD_DIM + d * 16, HEAD_DIM);
      wmma::mma_sync(score[0], q_frag[d], kb0, score[0]);
      wmma::mma_sync(score[1], q_frag[d], kb1, score[1]);
    }

    // Apply the causal mask and find each row's tile max. Four lanes share a
    // row (lane bits 1 and 3 select the column group), so XOR shuffles over
    // masks 2 and 8 reduce the full 32 keys.
    unsigned int valid_mask = 0;
    float local_max0 = -1.0e30f;
    float local_max1 = -1.0e30f;
#pragma unroll
    for (int key_block = 0; key_block < 2; ++key_block) {
#pragma unroll
      for (int element = 0; element < 8; ++element) {
        const int col = col_base + (((element >> 2) & 1) << 2) + (element & 1);
        const int key_pos = tile_start + key_block * 16 + col;
        const bool valid = (element & 2) == 0
            ? (output_row0 >= 0 && key_pos <= query_pos0)
            : (output_row1 >= 0 && key_pos <= query_pos1);
        const float value = valid ? score[key_block].x[element] * scale : -1.0e30f;
        score[key_block].x[element] = value;
        if (valid) valid_mask |= 1u << (key_block * 8 + element);
        if ((element & 2) == 0)
          local_max0 = fmaxf(local_max0, value);
        else
          local_max1 = fmaxf(local_max1, value);
      }
    }
    float tile_max0 = local_max0;
    float tile_max1 = local_max1;
    tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffff, tile_max0, 2));
    tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffff, tile_max1, 2));
    tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffff, tile_max0, 8));
    tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffff, tile_max1, 8));
    const float next_max0 = fmaxf(running_max0, tile_max0);
    const float next_max1 = fmaxf(running_max1, tile_max1);
    const float alpha0 = expf(running_max0 - next_max0);
    const float alpha1 = expf(running_max1 - next_max1);

    // Convert to probabilities, write the FP16 P tile for the PV WMMA, and
    // accumulate the row sums in the same pass.
    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
#pragma unroll
    for (int key_block = 0; key_block < 2; ++key_block) {
#pragma unroll
      for (int element = 0; element < 8; ++element) {
        const int row = row_base + (((element >> 1) & 1) << 1);
        const int col = col_base + (((element >> 2) & 1) << 2) + (element & 1);
        const bool valid = ((valid_mask >> (key_block * 8 + element)) & 1u) != 0;
        const float probability = valid
            ? expf(score[key_block].x[element] - ((element & 2) == 0 ? next_max0 : next_max1))
            : 0.0f;
        p_warp[row * kPStride + key_block * 16 + col] = __float2half(probability);
        if ((element & 2) == 0)
          local_sum0 += probability;
        else
          local_sum1 += probability;
      }
    }
    float tile_sum0 = local_sum0;
    float tile_sum1 = local_sum1;
    tile_sum0 += __shfl_xor_sync(0xffffffff, tile_sum0, 2);
    tile_sum1 += __shfl_xor_sync(0xffffffff, tile_sum1, 2);
    tile_sum0 += __shfl_xor_sync(0xffffffff, tile_sum0, 8);
    tile_sum1 += __shfl_xor_sync(0xffffffff, tile_sum1, 8);
    running_sum0 = alpha0 * running_sum0 + tile_sum0;
    running_sum1 = alpha1 * running_sum1 + tile_sum1;
    running_max0 = next_max0;
    running_max1 = next_max1;

#pragma unroll
    for (int d = 0; d < kDBlocks; ++d) {
#pragma unroll
      for (int element = 0; element < 8; ++element)
        o_frag[d].x[element] *= (element & 2) == 0 ? alpha0 : alpha1;
    }

    __syncwarp();
#pragma unroll
    for (int key_block = 0; key_block < 2; ++key_block) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
      wmma::load_matrix_sync(pa, p_warp + key_block * 16, kPStride);
#pragma unroll
      for (int d = 0; d < kDBlocks; ++d) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
        wmma::load_matrix_sync(vb, v_tile + key_block * 16 * HEAD_DIM + d * 16, HEAD_DIM);
        wmma::mma_sync(o_frag[d], pa, vb, o_frag[d]);
      }
    }
  }

  // Write the normalized output. The accumulator layout gives each lane the
  // row and column of every element, so no shared-memory staging is needed.
#pragma unroll
  for (int d = 0; d < kDBlocks; ++d) {
#pragma unroll
    for (int element = 0; element < 8; ++element) {
      const int col = col_base + (((element >> 2) & 1) << 2) + (element & 1);
      const int output_row = (element & 2) == 0 ? output_row0 : output_row1;
      if (output_row >= 0) {
        const float sum = (element & 2) == 0 ? running_sum0 : running_sum1;
        reinterpret_cast<__half*>(output)[output_row * HEAD_DIM + d * 16 + col]
            = __float2half(o_frag[d].x[element] / sum);
      }
    }
  }
}

extern "C" __global__ void attention_prefill_flash_v2_gqa_f16_64(
    const unsigned short* q, const unsigned short* k_cache, const unsigned short* v_cache,
    unsigned short* output, int start_pos, int batch, int num_q_heads, int num_kv_heads) {
  attention_prefill_flash_v2_gqa_f16_body<64>(
      q, k_cache, v_cache, output, start_pos, batch, num_q_heads, num_kv_heads);
}

extern "C" __global__ void attention_prefill_flash_v2_gqa_f16_128(
    const unsigned short* q, const unsigned short* k_cache, const unsigned short* v_cache,
    unsigned short* output, int start_pos, int batch, int num_q_heads, int num_kv_heads) {
  attention_prefill_flash_v2_gqa_f16_body<128>(
      q, k_cache, v_cache, output, start_pos, batch, num_q_heads, num_kv_heads);
}

extern "C" __global__ void cast_f32_to_f16(const float* input, unsigned short* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned short converted;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(converted) : "f"(input[idx]));
        output[idx] = converted;
    }
}

extern "C" __global__ void cast_f16_to_f32(const unsigned short* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float converted;
        asm("cvt.f32.f16 %0, %1;" : "=f"(converted) : "h"(input[idx]));
        output[idx] = converted;
    }
}
