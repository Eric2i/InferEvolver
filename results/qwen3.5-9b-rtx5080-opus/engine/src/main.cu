// evo-engine v0: Qwen3.5-9B (qwen35 arch, Q8_0 GGUF) single-stream greedy inference on one CUDA GPU.
// Hybrid model: 24 Gated-DeltaNet (linear attention) layers + 8 gated full-attention layers (every 4th layer).
// Reference for the math: llama.cpp src/models/qwen35.cpp, delta-net-base.cpp, ggml-cpu ops (gated_delta_net, rope).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <map>
#include <iostream>
#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include "json.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

// ----------------------------------------------------------------------------------------------------------------
// Model constants (checked against the GGUF metadata at load time)
// ----------------------------------------------------------------------------------------------------------------
constexpr int D      = 4096;     // embedding
constexpr int FF     = 12288;    // ffn
constexpr int VOCAB  = 248320;
constexpr int NL     = 32;
constexpr int MAXT   = 2048;     // max tokens per request
// GDN
constexpr int HK     = 16;       // k heads (groups)
constexpr int HV     = 32;       // v heads
constexpr int DK     = 128;      // head k dim (state size)
constexpr int DV     = 128;      // head v dim
constexpr int CONVD  = 2 * HK * DK + HV * DV;   // 8192 conv channels (q | k | v)
constexpr int CONVK  = 4;
// full attention
constexpr int NH     = 16;
constexpr int NKV    = 4;
constexpr int HD     = 256;
constexpr int NROT   = 64;
constexpr float ROPE_BASE = 10000000.0f;
constexpr float EPS  = 9.999999974752427e-07f;

static inline bool is_recurrent(int il) { return ((il + 1) % 4) != 0; }

// ----------------------------------------------------------------------------------------------------------------
// GGUF reader
// ----------------------------------------------------------------------------------------------------------------
struct GTensor { std::string name; int nd = 0; uint64_t ne[4] = {1, 1, 1, 1}; uint32_t type = 0; uint64_t off = 0; };

struct GGUF {
    std::string path;
    FILE* f = nullptr;
    uint64_t data_off = 0;
    std::map<std::string, GTensor> tensors;
    std::map<std::string, double> num_kv;

    template <class T> T rd() { T v; if (fread(&v, sizeof(T), 1, f) != 1) die("short read"); return v; }
    [[noreturn]] void die(const char* m) { fprintf(stderr, "gguf: %s\n", m); exit(1); }
    std::string rstr() { uint64_t n = rd<uint64_t>(); std::string s(n, '\0'); if (n && fread(&s[0], 1, n, f) != n) die("short read"); return s; }
    double rscalar(uint32_t t) {
        switch (t) {
            case 0: return rd<uint8_t>(); case 1: return rd<int8_t>(); case 2: return rd<uint16_t>();
            case 3: return rd<int16_t>(); case 4: return rd<uint32_t>(); case 5: return rd<int32_t>();
            case 6: return rd<float>(); case 7: return rd<uint8_t>(); case 10: return (double)rd<uint64_t>();
            case 11: return (double)rd<int64_t>(); case 12: return rd<double>();
        }
        die("bad scalar type");
    }
    void skip_val(uint32_t t, const std::string& key) {
        if (t == 8) { rstr(); return; }
        if (t == 9) {
            uint32_t at = rd<uint32_t>(); uint64_t n = rd<uint64_t>();
            for (uint64_t i = 0; i < n; i++) skip_val(at, key);
            return;
        }
        num_kv[key] = rscalar(t);
    }
    void open(const std::string& p) {
        path = p;
        f = fopen(p.c_str(), "rb");
        if (!f) die("cannot open model");
        if (rd<uint32_t>() != 0x46554747u) die("bad magic");
        uint32_t ver = rd<uint32_t>(); (void)ver;
        uint64_t nt = rd<uint64_t>(), nkv = rd<uint64_t>();
        for (uint64_t i = 0; i < nkv; i++) { std::string k = rstr(); uint32_t t = rd<uint32_t>(); skip_val(t, k); }
        for (uint64_t i = 0; i < nt; i++) {
            GTensor t; t.name = rstr(); t.nd = rd<uint32_t>();
            for (int d = 0; d < t.nd; d++) t.ne[d] = rd<uint64_t>();
            t.type = rd<uint32_t>(); t.off = rd<uint64_t>();
            tensors[t.name] = t;
        }
        uint64_t align = num_kv.count("general.alignment") ? (uint64_t)num_kv["general.alignment"] : 32;
        uint64_t pos = ftell(f);
        data_off = (pos + align - 1) / align * align;
    }
    const GTensor& get(const std::string& n) {
        auto it = tensors.find(n);
        if (it == tensors.end()) { fprintf(stderr, "missing tensor %s\n", n.c_str()); exit(1); }
        return it->second;
    }
};

// ----------------------------------------------------------------------------------------------------------------
// Weights on the device
// ----------------------------------------------------------------------------------------------------------------
struct QW { const int8_t* q = nullptr; const half* d = nullptr; int rows = 0, K = 0; };  // Q8_0 repacked: q[rows][K], d[rows][K/32]

struct Layer {
    bool recr;
    const float *attn_norm, *post_norm;
    QW ffn_gate, ffn_up, ffn_down;
    // GDN
    QW in_proj, ssm_out;   // in_proj rows: qkv (8192) | z (4096) | beta (32) | alpha (32)
    const float *conv_w, *dt_bias, *ssm_a, *ssm_norm;
    // attention
    QW wqkv, wo;           // wqkv rows: q+gate (8192) | k (1024) | v (1024)
    const float *q_norm, *k_norm;
};

struct Model {
    QW tok_embd, output;
    const float* output_norm;
    Layer layers[NL];
};

__global__ void repack_q8_kernel(const uint8_t* __restrict__ raw, int8_t* __restrict__ q, half* __restrict__ d, size_t nblocks) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t* src = raw + b * 34;
    uint16_t dh = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
    d[b] = __ushort_as_half(dh);
    int8_t* dst = q + b * 32;
#pragma unroll
    for (int i = 0; i < 32; i++) dst[i] = (int8_t)src[2 + i];
}

struct Loader {
    GGUF g;
    int fd = -1;
    uint8_t* pinned = nullptr;
    uint8_t* dstage = nullptr;
    static constexpr size_t STAGE = 256ull << 20;
    size_t total = 0;

    void open(const std::string& p) {
        g.open(p);
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) { fprintf(stderr, "open failed\n"); exit(1); }
        CK(cudaMallocHost(&pinned, STAGE));
        CK(cudaMalloc(&dstage, STAGE));
    }
    void close() {
        CK(cudaFreeHost(pinned)); CK(cudaFree(dstage)); ::close(fd); fclose(g.f);
    }
    void read_at(uint64_t off, size_t n, uint8_t* dst) {
        size_t done = 0;
        while (done < n) {
            ssize_t r = pread(fd, dst + done, n - done, off + done);
            if (r <= 0) { fprintf(stderr, "pread failed\n"); exit(1); }
            done += r;
        }
        posix_fadvise(fd, off, n, POSIX_FADV_DONTNEED);
    }
    const float* f32(const std::string& name, size_t expect) {
        const GTensor& t = g.get(name);
        if (t.type != 0) { fprintf(stderr, "%s: expected F32\n", name.c_str()); exit(1); }
        size_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
        if (n != expect) { fprintf(stderr, "%s: size %zu != %zu\n", name.c_str(), n, expect); exit(1); }
        float* dptr; CK(cudaMalloc(&dptr, n * 4));
        read_at(g.data_off + t.off, n * 4, pinned);
        CK(cudaMemcpy(dptr, pinned, n * 4, cudaMemcpyHostToDevice));
        total += n * 4;
        return dptr;
    }
    // load several Q8_0 tensors with the same K, concatenated along rows into one matrix
    QW q8cat(const std::vector<std::pair<std::string, int>>& parts, int K) {
        int rows = 0; for (auto& pr : parts) rows += pr.second;
        int8_t* q; half* d;
        CK(cudaMalloc(&q, (size_t)rows * K));
        CK(cudaMalloc(&d, (size_t)rows * (K / 32) * sizeof(half)));
        int r = 0;
        for (auto& pr : parts) { q8_into(pr.first, K, pr.second, q + (size_t)r * K, d + (size_t)r * (K / 32)); r += pr.second; }
        QW w; w.q = q; w.d = d; w.rows = rows; w.K = K;
        return w;
    }
    QW q8(const std::string& name, int K, int rows) {
        int8_t* q; half* d;
        CK(cudaMalloc(&q, (size_t)rows * K));
        CK(cudaMalloc(&d, (size_t)rows * (K / 32) * sizeof(half)));
        q8_into(name, K, rows, q, d);
        QW w; w.q = q; w.d = d; w.rows = rows; w.K = K;
        return w;
    }
    void q8_into(const std::string& name, int K, int rows, int8_t* q, half* d) {
        const GTensor& t = g.get(name);
        if (t.type != 8) { fprintf(stderr, "%s: expected Q8_0 (type %u)\n", name.c_str(), t.type); exit(1); }
        if ((int)t.ne[0] != K || (int)t.ne[1] != rows) {
            fprintf(stderr, "%s: shape %llu x %llu, expected %d x %d\n", name.c_str(),
                    (unsigned long long)t.ne[0], (unsigned long long)t.ne[1], K, rows); exit(1);
        }
        size_t row_bytes = (size_t)K / 32 * 34;
        size_t rows_per_chunk = STAGE / row_bytes;
        for (size_t r0 = 0; r0 < (size_t)rows; r0 += rows_per_chunk) {
            size_t nr = std::min(rows_per_chunk, (size_t)rows - r0);
            size_t nb = nr * row_bytes;
            read_at(g.data_off + t.off + r0 * row_bytes, nb, pinned);
            CK(cudaMemcpy(dstage, pinned, nb, cudaMemcpyHostToDevice));
            size_t nblocks = nr * (K / 32);
            repack_q8_kernel<<<(unsigned)((nblocks + 255) / 256), 256>>>(dstage, q + r0 * K, d + r0 * (K / 32), nblocks);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
        }
        total += (size_t)rows * row_bytes;
    }
};

static void load_model(const std::string& path, Model& m) {
    Loader L; L.open(path);
    auto need = [&](const char* k, double v) {
        if (!L.g.num_kv.count(k) || std::fabs(L.g.num_kv[k] - v) > 1e-6 * std::fabs(v)) {
            fprintf(stderr, "metadata mismatch: %s\n", k); exit(1);
        }
    };
    need("qwen35.block_count", NL); need("qwen35.embedding_length", D); need("qwen35.feed_forward_length", FF);
    need("qwen35.attention.head_count", NH); need("qwen35.attention.head_count_kv", NKV);
    need("qwen35.attention.key_length", HD); need("qwen35.ssm.state_size", DK); need("qwen35.ssm.group_count", HK);
    need("qwen35.ssm.time_step_rank", HV); need("qwen35.ssm.conv_kernel", CONVK); need("qwen35.rope.dimension_count", NROT);
    need("qwen35.rope.freq_base", ROPE_BASE); need("qwen35.full_attention_interval", 4);

    m.tok_embd = L.q8("token_embd.weight", D, VOCAB);
    m.output = L.q8("output.weight", D, VOCAB);
    m.output_norm = L.f32("output_norm.weight", D);
    for (int il = 0; il < NL; il++) {
        Layer& ly = m.layers[il];
        auto n = [&](const char* s) { return "blk." + std::to_string(il) + "." + s; };
        ly.recr = is_recurrent(il);
        ly.attn_norm = L.f32(n("attn_norm.weight"), D);
        ly.post_norm = L.f32(n("post_attention_norm.weight"), D);
        ly.ffn_gate = L.q8(n("ffn_gate.weight"), D, FF);
        ly.ffn_up = L.q8(n("ffn_up.weight"), D, FF);
        ly.ffn_down = L.q8(n("ffn_down.weight"), FF, D);
        if (ly.recr) {
            ly.in_proj = L.q8cat({{n("attn_qkv.weight"), CONVD}, {n("attn_gate.weight"), HV * DV},
                                  {n("ssm_beta.weight"), HV}, {n("ssm_alpha.weight"), HV}}, D);
            ly.ssm_out = L.q8(n("ssm_out.weight"), HV * DV, D);
            ly.conv_w = L.f32(n("ssm_conv1d.weight"), (size_t)CONVK * CONVD);
            ly.dt_bias = L.f32(n("ssm_dt.bias"), HV);
            ly.ssm_a = L.f32(n("ssm_a"), HV);
            ly.ssm_norm = L.f32(n("ssm_norm.weight"), DV);
        } else {
            ly.wqkv = L.q8cat({{n("attn_q.weight"), NH * HD * 2}, {n("attn_k.weight"), NKV * HD},
                               {n("attn_v.weight"), NKV * HD}}, D);
            ly.wo = L.q8(n("attn_output.weight"), NH * HD, D);
            ly.q_norm = L.f32(n("attn_q_norm.weight"), HD);
            ly.k_norm = L.f32(n("attn_k_norm.weight"), HD);
        }
    }
    fprintf(stderr, "loaded %.2f GB of tensors\n", L.total / 1e9);
    L.close();
}

// ----------------------------------------------------------------------------------------------------------------
// Kernels
// ----------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// block-wide sum; all threads get the result. blockDim.x multiple of 32, <= 1024.
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    __shared__ float res;
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    if (w == 0) {
        float t = lane < (int)(blockDim.x >> 5) ? sh[lane] : 0.f;
        t = warp_sum(t);
        if (lane == 0) res = t;
    }
    __syncthreads();
    return res;
}
__device__ float block_max(float v) {
    __shared__ float sh[32];
    __shared__ float res;
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    if (w == 0) {
        float t = lane < (int)(blockDim.x >> 5) ? sh[lane] : -INFINITY;
        t = warp_max(t);
        if (lane == 0) res = t;
    }
    __syncthreads();
    return res;
}
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf_(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }

__device__ __forceinline__ float dot16_q8(const int4 q, const float4 a, const float4 b, const float4 c, const float4 e) {
    float s = 0.f;
    int w0 = q.x, w1 = q.y, w2 = q.z, w3 = q.w;
    s += (float)(int8_t)(w0)       * a.x; s += (float)(int8_t)(w0 >> 8)  * a.y;
    s += (float)(int8_t)(w0 >> 16) * a.z; s += (float)(int8_t)(w0 >> 24) * a.w;
    s += (float)(int8_t)(w1)       * b.x; s += (float)(int8_t)(w1 >> 8)  * b.y;
    s += (float)(int8_t)(w1 >> 16) * b.z; s += (float)(int8_t)(w1 >> 24) * b.w;
    s += (float)(int8_t)(w2)       * c.x; s += (float)(int8_t)(w2 >> 8)  * c.y;
    s += (float)(int8_t)(w2 >> 16) * c.z; s += (float)(int8_t)(w2 >> 24) * c.w;
    s += (float)(int8_t)(w3)       * e.x; s += (float)(int8_t)(w3 >> 8)  * e.y;
    s += (float)(int8_t)(w3 >> 16) * e.z; s += (float)(int8_t)(w3 >> 24) * e.w;
    return s;
}

__device__ __forceinline__ float row_dot(const QW& w, int row, const float* __restrict__ x, int lane) {
    const int4* wq = reinterpret_cast<const int4*>(w.q + (size_t)row * w.K);
    const half* wd = w.d + (size_t)row * (w.K / 32);
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc = 0.f;
    const int n16 = w.K / 16;
#pragma unroll 4
    for (int i = lane; i < n16; i += 32) {
        int4 q = __ldg(wq + i);
        float s = __half2float(wd[i >> 1]);
        float4 a = xv[i * 4 + 0], b = xv[i * 4 + 1], c = xv[i * 4 + 2], e = xv[i * 4 + 3];
        acc += s * dot16_q8(q, a, b, c, e);
    }
    return warp_sum(acc);
}

// Generalized matvec. One warp per row, grid-stride over rows.
// PRO 0: input x read from global.  PRO 1: input = rmsnorm(x) * nw (K == D), built per block in shared memory.
// PRO 2: input = per-head rmsnorm(x_h) * nw * silu(z_h) over HV heads of DV (the GDN gated norm), in shared memory.
// EPI 0: y = Wx.  EPI 1: y += Wx.  EPI 2: y = silu(Wx) * (W2 x).
constexpr int MV_WARPS = 8;
// Tail prefetch of the successor's weights (h7): the last pf.nblk blocks of a matvec, after their own rows, pull
// pf.bytes of the next matrix (pf.q1, and pf.q2 for a dual gate/up successor) plus matching scales into L2.
struct TailPF { const int8_t* q1; const half* d1; const int8_t* q2; const half* d2; unsigned bytes; int nblk; };
__device__ __forceinline__ void prefetch_l2(const void* p, unsigned bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
template <int PRO, int EPI>
__global__ void __launch_bounds__(MV_WARPS * 32)
mv_kernel(QW w, QW w2, const float* __restrict__ x, const float* __restrict__ nw, const float* __restrict__ z, float* __restrict__ y,
          TailPF pf) {
    __shared__ __align__(16) float xs[PRO == 0 ? 4 : D];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (PRO == 1) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4 v[D / 4 / (MV_WARPS * 32)];
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < D / 4 / (MV_WARPS * 32); k++) {
            v[k] = x4[threadIdx.x + k * MV_WARPS * 32];
            ss += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
        }
        ss = block_sum(ss);
        const float scale = 1.0f / sqrtf(ss / D + EPS);
        const float4* n4 = reinterpret_cast<const float4*>(nw);
        float4* xs4 = reinterpret_cast<float4*>(xs);
#pragma unroll
        for (int k = 0; k < D / 4 / (MV_WARPS * 32); k++) {
            int i = threadIdx.x + k * MV_WARPS * 32;
            float4 a = v[k], nn = n4[i];
            xs4[i] = make_float4(a.x * scale * nn.x, a.y * scale * nn.y, a.z * scale * nn.z, a.w * scale * nn.w);
        }
        __syncthreads();
    } else if (PRO == 2) {
        // warp handles heads warp, warp+8, ...; lane handles 4 consecutive elements of the head
        const float4 nn = reinterpret_cast<const float4*>(nw)[lane];
        for (int h = warp; h < HV; h += MV_WARPS) {
            int i = h * (DV / 4) + lane;
            float4 a = reinterpret_cast<const float4*>(x)[i];
            float4 g = reinterpret_cast<const float4*>(z)[i];
            float ss = warp_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w);
            float scale = 1.0f / sqrtf(ss / DV + EPS);
            reinterpret_cast<float4*>(xs)[i] = make_float4(a.x * scale * nn.x * silu(g.x), a.y * scale * nn.y * silu(g.y),
                                                           a.z * scale * nn.z * silu(g.z), a.w * scale * nn.w * silu(g.w));
        }
        __syncthreads();
    }
    const float* in = PRO == 0 ? x : xs;
    for (int row = blockIdx.x * MV_WARPS + warp; row < w.rows; row += gridDim.x * MV_WARPS) {
        float v = row_dot(w, row, in, lane);
        if (EPI == 2) {
            float u = row_dot(w2, row, in, lane);
            if (lane == 0) y[row] = silu(v) * u;
        } else if (lane == 0) {
            if (EPI == 0) y[row] = v; else y[row] += v;
        }
    }
    if (pf.q1 != nullptr && threadIdx.x == 0) {
        const int b = (int)blockIdx.x - ((int)gridDim.x - pf.nblk);
        if (b >= 0) {
            const unsigned chunk = pf.bytes / pf.nblk;   // multiple of 256
            prefetch_l2(pf.q1 + (size_t)b * chunk, chunk);
            prefetch_l2(pf.d1 + (size_t)b * chunk / 32, chunk / 16);
            if (pf.q2 != nullptr) {
                prefetch_l2(pf.q2 + (size_t)b * chunk, chunk);
                prefetch_l2(pf.d2 + (size_t)b * chunk / 32, chunk / 16);
            }
        }
    }
}

// ================================================================================================================
// Kernels of one step over T consecutive positions pos..pos+T-1 (T = 1: normal decode / score; T > 1: verification
// of draft tokens). ctl[0] = pos, ctl[1] = number of pending GDN tokens of the previous step to replay (see below).
// Every per-column computation is the same arithmetic in the same order as for T = 1, so a T-step is bit-identical
// to T single steps.
// ================================================================================================================
constexpr int TMAX  = 4;
constexpr int GPROJ = CONVD + HV * DV + 2 * HV;      // GDN in_proj rows: qkv | z | beta | alpha
constexpr int APROJ = NH * HD * 2 + 2 * NKV * HD;    // attention wqkv rows: q+gate | k | v
constexpr int RINGN = 8;                              // conv input history slots per channel (>= TMAX + 3)
constexpr int PEND  = 260;                            // pending GDN token per v head: k[128] | v[128] | eg | beta
constexpr int GDN_CL = 4;                             // blocks per v head in gdn_cluster_kernel (32 columns each)

__global__ void embed_kernel(QW w, const int* __restrict__ toks, const int* __restrict__ ctl, float* __restrict__ x) {
    const int t = blockIdx.x;
    const int tok = toks[ctl[0] + t];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        size_t idx = (size_t)tok * D + i;
        x[(size_t)t * D + i] = __half2float(w.d[idx / 32]) * (float)w.q[idx];
    }
}

// out[t] = rmsnorm(x[t]) * nw. Grid T x 256: exactly the arithmetic of the mv_kernel PRO 1 prologue.
__global__ void __launch_bounds__(256) norm_rows_kernel(const float* __restrict__ x, const float* __restrict__ nw, float* __restrict__ out) {
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)blockIdx.x * D);
    float4* o4 = reinterpret_cast<float4*>(out + (size_t)blockIdx.x * D);
    float4 v[D / 4 / 256];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < D / 4 / 256; k++) {
        v[k] = x4[threadIdx.x + k * 256];
        ss += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
    }
    ss = block_sum(ss);
    const float scale = 1.0f / sqrtf(ss / D + EPS);
    const float4* n4 = reinterpret_cast<const float4*>(nw);
#pragma unroll
    for (int k = 0; k < D / 4 / 256; k++) {
        int i = threadIdx.x + k * 256;
        float4 a = v[k], nn = n4[i];
        o4[i] = make_float4(a.x * scale * nn.x, a.y * scale * nn.y, a.z * scale * nn.z, a.w * scale * nn.w);
    }
}

// T-column matvec (input row stride ldx; output stride ldy). EPI as in mv_kernel. One row per warp.
// PRO 0: input read from global. PRO 1: input = rmsnorm(x[t]) * nw, staged per block in dynamic shared memory
// (T * D floats) with exactly the arithmetic of norm_rows_kernel / the mv_kernel PRO 1 prologue.
template <int T, int PRO, int EPI>
__global__ void __launch_bounds__(MV_WARPS * 32)
mvT_kernel(QW w, QW w2, const float* __restrict__ xin, int ldx, const float* __restrict__ nw, float* __restrict__ y, int ldy, TailPF pf) {
    extern __shared__ __align__(16) float xsT[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* x = xin;
    if (PRO == 1) {
        const float4* n4 = reinterpret_cast<const float4*>(nw);
#pragma unroll 1
        for (int t = 0; t < T; t++) {
            const float4* x4 = reinterpret_cast<const float4*>(xin + (size_t)t * D);
            float4 v[D / 4 / (MV_WARPS * 32)];
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < D / 4 / (MV_WARPS * 32); k++) {
                v[k] = x4[threadIdx.x + k * MV_WARPS * 32];
                ss += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
            }
            ss = block_sum(ss);
            const float scale = 1.0f / sqrtf(ss / D + EPS);
            float4* o4 = reinterpret_cast<float4*>(xsT + (size_t)t * D);
#pragma unroll
            for (int k = 0; k < D / 4 / (MV_WARPS * 32); k++) {
                int i = threadIdx.x + k * MV_WARPS * 32;
                float4 a = v[k], nn = n4[i];
                o4[i] = make_float4(a.x * scale * nn.x, a.y * scale * nn.y, a.z * scale * nn.z, a.w * scale * nn.w);
            }
        }
        __syncthreads();
        x = xsT; ldx = D;
    }
    const int row = blockIdx.x * MV_WARPS + warp;
    if (row < w.rows) {
        const int4* wq = reinterpret_cast<const int4*>(w.q + (size_t)row * w.K);
        const half* wd = w.d + (size_t)row * (w.K / 32);
        const int4* wq2 = reinterpret_cast<const int4*>(w2.q + (size_t)row * w2.K);
        const half* wd2 = w2.d + (size_t)row * (w2.K / 32);
        float acc[T], acc2[T];
#pragma unroll
        for (int t = 0; t < T; t++) { acc[t] = 0.f; acc2[t] = 0.f; }
        const int n16 = w.K / 16;
#pragma unroll 4
        for (int i = lane; i < n16; i += 32) {
            int4 q = __ldg(wq + i);
            float s = __half2float(wd[i >> 1]);
            int4 q2 = q; float s2 = 0.f;
            if (EPI == 2) { q2 = __ldg(wq2 + i); s2 = __half2float(wd2[i >> 1]); }
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float4* xv = reinterpret_cast<const float4*>(x + (size_t)t * ldx);
                float4 a = xv[i * 4 + 0], b = xv[i * 4 + 1], c = xv[i * 4 + 2], e = xv[i * 4 + 3];
                acc[t] += s * dot16_q8(q, a, b, c, e);
                if (EPI == 2) acc2[t] += s2 * dot16_q8(q2, a, b, c, e);
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            float v = warp_sum(acc[t]);
            float u = EPI == 2 ? warp_sum(acc2[t]) : 0.f;
            if (lane == 0) {
                float* yy = y + (size_t)t * ldy + row;
                if (EPI == 2) *yy = silu(v) * u; else if (EPI == 0) *yy = v; else *yy += v;
            }
        }
    }
    if (pf.q1 != nullptr && threadIdx.x == 0) {
        const int b = (int)blockIdx.x - ((int)gridDim.x - pf.nblk);
        if (b >= 0) {
            const unsigned chunk = pf.bytes / pf.nblk;
            prefetch_l2(pf.q1 + (size_t)b * chunk, chunk);
            prefetch_l2(pf.d1 + (size_t)b * chunk / 32, chunk / 16);
            if (pf.q2 != nullptr) {
                prefetch_l2(pf.q2 + (size_t)b * chunk, chunk);
                prefetch_l2(pf.d2 + (size_t)b * chunk / 32, chunk / 16);
            }
        }
    }
}

// T-column residual matvec (y[t] += W x[t]) with 2 rows per warp: each input load serves both rows. Per-row
// accumulation order is that of mvT_kernel / mv_kernel, so results are bit-identical. Grid = rows / (2 * MV_WARPS).
template <int T>
__global__ void __launch_bounds__(MV_WARPS * 32)
mvT2r_kernel(QW w, const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy, TailPF pf) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = (blockIdx.x * MV_WARPS + warp) * 2;
    if (row + 1 < w.rows) {
        const int4* wqa = reinterpret_cast<const int4*>(w.q + (size_t)row * w.K);
        const int4* wqb = wqa + w.K / 16;
        const half* wda = w.d + (size_t)row * (w.K / 32);
        const half* wdb = wda + w.K / 32;
        float acc[T], accb[T];
#pragma unroll
        for (int t = 0; t < T; t++) { acc[t] = 0.f; accb[t] = 0.f; }
        const int n16 = w.K / 16;
#pragma unroll 2
        for (int i = lane; i < n16; i += 32) {
            int4 qa = __ldg(wqa + i), qb = __ldg(wqb + i);
            float sa = __half2float(wda[i >> 1]), sb = __half2float(wdb[i >> 1]);
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float4* xv = reinterpret_cast<const float4*>(x + (size_t)t * ldx);
                float4 a = xv[i * 4 + 0], b = xv[i * 4 + 1], c = xv[i * 4 + 2], e = xv[i * 4 + 3];
                acc[t] += sa * dot16_q8(qa, a, b, c, e);
                accb[t] += sb * dot16_q8(qb, a, b, c, e);
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            float va = warp_sum(acc[t]), vb = warp_sum(accb[t]);
            if (lane == 0) { y[(size_t)t * ldy + row] += va; y[(size_t)t * ldy + row + 1] += vb; }
        }
    }
    if (pf.q1 != nullptr && threadIdx.x == 0) {
        const int b = (int)blockIdx.x - ((int)gridDim.x - pf.nblk);
        if (b >= 0) {
            const unsigned chunk = pf.bytes / pf.nblk;
            prefetch_l2(pf.q1 + (size_t)b * chunk, chunk);
            prefetch_l2(pf.d1 + (size_t)b * chunk / 32, chunk / 16);
            if (pf.q2 != nullptr) {
                prefetch_l2(pf.q2 + (size_t)b * chunk, chunk);
                prefetch_l2(pf.d2 + (size_t)b * chunk / 32, chunk / 16);
            }
        }
    }
}

// h16: int8-activation matvec for T columns (T = 1 and T > 1 run this same code, so a T-step is bit-identical to
// T single steps). Prologue: each column's input (PRO 1: rmsnorm(x[t]) * nw with K == D; PRO 0: x[t] as is) is
// quantized to int8 with one absmax scale per 32 elements (llama.cpp q8_1 rounding: d = amax / 127, q = round(x / d))
// into dynamic shared memory: xq[T][K] int8 | xd[T][K/32] float. Main loop: one row per warp, 16 weights per lane
// per load, 4 dp4a per column, acc += float(sumi) * (dw * dx). EPI as in mv_kernel.
template <int T, int PRO, bool PAR = true>
__device__ __forceinline__ void q8_stage(const float* __restrict__ xin, int ldx, const float* __restrict__ nw, int K,
                                         int8_t* xq, float* xd) {
    const int tid = threadIdx.x;
    if (PRO == 1 && PAR) {
        // h30: all T columns loaded and reduced behind one barrier; per-column arithmetic identical to T = 1
        constexpr int NV = D / 4 / (MV_WARPS * 32);
        __shared__ float wpart[TMAX][MV_WARPS];
        float4 v[T][NV];
        float ss[T];
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float4* x4 = reinterpret_cast<const float4*>(xin + (size_t)t * ldx);
            ss[t] = 0.f;
#pragma unroll
            for (int k = 0; k < NV; k++) {
                v[t][k] = x4[tid + k * MV_WARPS * 32];
                ss[t] += v[t][k].x * v[t][k].x + v[t][k].y * v[t][k].y + v[t][k].z * v[t][k].z + v[t][k].w * v[t][k].w;
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float w = warp_sum(ss[t]);
            if ((tid & 31) == 0) wpart[t][tid >> 5] = w;
        }
        __syncthreads();
        const float4* n4 = reinterpret_cast<const float4*>(nw);
#pragma unroll
        for (int t = 0; t < T; t++) {
            int* q4 = reinterpret_cast<int*>(xq + (size_t)t * K);
            float* dd = xd + (size_t)t * (K / 32);
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < MV_WARPS; k++) sum += wpart[t][k];
            const float scale = 1.0f / sqrtf(sum / D + EPS);
#pragma unroll
            for (int k = 0; k < NV; k++) {
                const int i = tid + k * MV_WARPS * 32;
                float4 a = v[t][k], nn = n4[i];
                a = make_float4(a.x * scale * nn.x, a.y * scale * nn.y, a.z * scale * nn.z, a.w * scale * nn.w);
                float am = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                const float d = am / 127.0f, id = am == 0.0f ? 0.0f : 127.0f / am;
                char4 q = make_char4((signed char)rintf(a.x * id), (signed char)rintf(a.y * id), (signed char)rintf(a.z * id), (signed char)rintf(a.w * id));
                q4[i] = *reinterpret_cast<int*>(&q);
                if ((i & 7) == 0) dd[i >> 3] = d;
            }
        }
    } else {
#pragma unroll 1
        for (int t = 0; t < T; t++) {
            const float4* x4 = reinterpret_cast<const float4*>(xin + (size_t)t * ldx);
            int* q4 = reinterpret_cast<int*>(xq + (size_t)t * K);
            float* dd = xd + (size_t)t * (K / 32);
            if (PRO == 1) {   // sequential columns (kept for mvq_kernel T <= 2: h30 changed its main-loop schedule)
                constexpr int NV = D / 4 / (MV_WARPS * 32);
                float4 v[NV];
                float ss = 0.f;
#pragma unroll
                for (int k = 0; k < NV; k++) {
                    v[k] = x4[tid + k * MV_WARPS * 32];
                    ss += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
                }
                {
                    __shared__ float wpart1[TMAX][MV_WARPS];
                    ss = warp_sum(ss);
                    if ((tid & 31) == 0) wpart1[t][tid >> 5] = ss;
                    __syncthreads();
                    ss = 0.f;
#pragma unroll
                    for (int k = 0; k < MV_WARPS; k++) ss += wpart1[t][k];
                }
                const float scale = 1.0f / sqrtf(ss / D + EPS);
                const float4* n4 = reinterpret_cast<const float4*>(nw);
#pragma unroll
                for (int k = 0; k < NV; k++) {
                    const int i = tid + k * MV_WARPS * 32;
                    float4 a = v[k], nn = n4[i];
                    a = make_float4(a.x * scale * nn.x, a.y * scale * nn.y, a.z * scale * nn.z, a.w * scale * nn.w);
                    float am = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                    const float d = am / 127.0f, id = am == 0.0f ? 0.0f : 127.0f / am;
                    char4 q = make_char4((signed char)rintf(a.x * id), (signed char)rintf(a.y * id), (signed char)rintf(a.z * id), (signed char)rintf(a.w * id));
                    q4[i] = *reinterpret_cast<int*>(&q);
                    if ((i & 7) == 0) dd[i >> 3] = d;
                }
            } else
            for (int i = tid; i < K / 4; i += MV_WARPS * 32) {   // K / 4 is a multiple of the block size
                float4 a = x4[i];
                float am = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                const float d = am / 127.0f, id = am == 0.0f ? 0.0f : 127.0f / am;
                char4 q = make_char4((signed char)rintf(a.x * id), (signed char)rintf(a.y * id), (signed char)rintf(a.z * id), (signed char)rintf(a.w * id));
                q4[i] = *reinterpret_cast<int*>(&q);
                if ((i & 7) == 0) dd[i >> 3] = d;
            }
        }
    }
    __syncthreads();
}
__device__ __forceinline__ int dot16_i8(const int4 q, const int4 a) {
    int s = __dp4a(q.x, a.x, 0);
    s = __dp4a(q.y, a.y, s);
    s = __dp4a(q.z, a.z, s);
    return __dp4a(q.w, a.w, s);
}
// h21: quantize one value per lane in groups of 16 consecutive lanes (formula of q8_stage) into q[idx], with the
// group scale at sc[idx / 16] (idx of lane 0 of the warp must be a multiple of 32). All 32 lanes must call it.
__device__ __forceinline__ void q16_store(float v, int8_t* __restrict__ q, float* __restrict__ sc, size_t idx) {
    float am = fabsf(v);
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    const float d = am / 127.0f, id = am == 0.0f ? 0.0f : 127.0f / am;
    q[idx] = (int8_t)rintf(v * id);
    if ((idx & 15) == 0) sc[idx >> 4] = d;
}
// h40: main-loop unroll per T and input family (PRO 1 norm-fed from smem, PRO 2 residual from L1)
#ifndef U1N
#define U1N 4
#endif
#ifndef U1R
#define U1R 4
#endif
#ifndef U2N
#define U2N 4
#endif
#ifndef U2R
#define U2R 6   // T=2 residual: 4 10.149, 5 10.062, 6 10.066, 7 10.076, 8 10.092, 12 10.276 ms/step
#endif
#ifndef U3
#define U3 4
#endif
#ifndef U4
#define U4 4
#endif
__host__ __device__ constexpr int mvq_unroll(int T, int PRO) { return T == 1 ? (PRO == 2 ? U1R : U1N) : T == 2 ? (PRO == 2 ? U2R : U2N) : 4; }
__host__ __device__ constexpr int mvq2_unroll(int T) { return T == 3 ? U3 : T == 4 ? U4 : 4; }
template <int T, int PRO, int EPI>
__global__ void __launch_bounds__(MV_WARPS * 32)
mvq_kernel(QW w, QW w2, const float* __restrict__ xin, int ldx, const float* __restrict__ nw, float* __restrict__ y, int ldy, TailPF pf) {
    extern __shared__ __align__(16) int8_t qsm[];
    const int K = w.K;
    const int8_t* xq; const float* xd;
    if (PRO == 2) {   // input already quantized in global memory: xq[TMAX][K] int8 | xd[TMAX][K/16] float (h20: one scale per 16)
        xq = reinterpret_cast<const int8_t*>(xin);
        xd = reinterpret_cast<const float*>(reinterpret_cast<const int8_t*>(xin) + (size_t)TMAX * K);
    } else {
        int8_t* sq = qsm;
        float* sd = reinterpret_cast<float*>(qsm + (size_t)T * K);
        q8_stage<T, PRO, (T >= 3)>(xin, ldx, nw, K, sq, sd);
        xq = sq; xd = sd;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int row = blockIdx.x * MV_WARPS + warp; row < w.rows; row += gridDim.x * MV_WARPS) {
        const int4* wq = reinterpret_cast<const int4*>(w.q + (size_t)row * K);
        const half* wd = w.d + (size_t)row * (K / 32);
        const int4* wq2 = reinterpret_cast<const int4*>(w2.q + (size_t)row * K);
        const half* wd2 = w2.d + (size_t)row * (K / 32);
        float acc[T], acc2[T];
#pragma unroll
        for (int t = 0; t < T; t++) { acc[t] = 0.f; acc2[t] = 0.f; }
        const int n16 = K / 16;
#pragma unroll (mvq_unroll(T, PRO))
        for (int i = lane; i < n16; i += 32) {
            const int4 q = __ldg(wq + i);
            const float s = __half2float(wd[i >> 1]);
            int4 q2 = q; float s2 = 0.f;
            if (EPI == 2) { q2 = __ldg(wq2 + i); s2 = __half2float(wd2[i >> 1]); }
#pragma unroll
            for (int t = 0; t < T; t++) {
                const int4 a = reinterpret_cast<const int4*>(xq + (size_t)t * K)[i];
                const float dx = PRO == 2 ? xd[t * (K / 16) + i] : xd[t * (K / 32) + (i >> 1)];
                acc[t] = __fmaf_rn(__int2float_rn(dot16_i8(q, a)), __fmul_rn(s, dx), acc[t]);
                if (EPI == 2) acc2[t] = __fmaf_rn(__int2float_rn(dot16_i8(q2, a)), __fmul_rn(s2, dx), acc2[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            float v = warp_sum(acc[t]);
            float u = EPI == 2 ? warp_sum(acc2[t]) : 0.f;
            if (lane == 0) {
                float* yy = y + (size_t)t * ldy + row;
                if (EPI == 2) *yy = silu(v) * u; else if (EPI == 0) *yy = v; else *yy += v;
            }
        }
    }
    if (pf.q1 != nullptr && threadIdx.x == 0) {
        const int b = (int)blockIdx.x - ((int)gridDim.x - pf.nblk);
        if (b >= 0) {
            const unsigned chunk = pf.bytes / pf.nblk;
            prefetch_l2(pf.q1 + (size_t)b * chunk, chunk);
            prefetch_l2(pf.d1 + (size_t)b * chunk / 32, chunk / 16);
            if (pf.q2 != nullptr) {
                prefetch_l2(pf.q2 + (size_t)b * chunk, chunk);
                prefetch_l2(pf.d2 + (size_t)b * chunk / 32, chunk / 16);
            }
        }
    }
}
// h36: mvq_kernel with 2 adjacent rows per warp (EPI 0 / 1 only): each activation int4 + scale load (smem for PRO
// 1, L1 for PRO 2) is shared by both rows. Per-row arithmetic (lane split, fma order, warp_sum) identical to
// mvq_kernel, so the outputs are bit-identical to the one-row kernel. Grid-stride over row pairs (rows must be even).
template <int T, int PRO, int EPI>
__global__ void __launch_bounds__(MV_WARPS * 32)
mvq2_kernel(QW w, const float* __restrict__ xin, int ldx, const float* __restrict__ nw, float* __restrict__ y, int ldy, TailPF pf) {
    extern __shared__ __align__(16) int8_t qsm[];
    const int K = w.K;
    const int8_t* xq; const float* xd;
    if (PRO == 2) {
        xq = reinterpret_cast<const int8_t*>(xin);
        xd = reinterpret_cast<const float*>(reinterpret_cast<const int8_t*>(xin) + (size_t)TMAX * K);
    } else {
        int8_t* sq = qsm;
        float* sd = reinterpret_cast<float*>(qsm + (size_t)T * K);
        q8_stage<T, PRO, (T >= 3)>(xin, ldx, nw, K, sq, sd);
        xq = sq; xd = sd;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int npairs = w.rows >> 1;
    for (int pr = blockIdx.x * MV_WARPS + warp; pr < npairs; pr += gridDim.x * MV_WARPS) {
        const int row = 2 * pr;
        const int4* wq = reinterpret_cast<const int4*>(w.q + (size_t)row * K);
        const half* wd = w.d + (size_t)row * (K / 32);
        const int4* wqb = wq + K / 16;
        const half* wdb = wd + K / 32;
        float acc[T], accb[T];
#pragma unroll
        for (int t = 0; t < T; t++) { acc[t] = 0.f; accb[t] = 0.f; }
        const int n16 = K / 16;
#pragma unroll (mvq2_unroll(T))
        for (int i = lane; i < n16; i += 32) {
            const int4 q = __ldg(wq + i), qb = __ldg(wqb + i);
            const float s = __half2float(wd[i >> 1]), sb = __half2float(wdb[i >> 1]);
#pragma unroll
            for (int t = 0; t < T; t++) {
                const int4 a = reinterpret_cast<const int4*>(xq + (size_t)t * K)[i];
                const float dx = PRO == 2 ? xd[t * (K / 16) + i] : xd[t * (K / 32) + (i >> 1)];
                acc[t] = __fmaf_rn(__int2float_rn(dot16_i8(q, a)), __fmul_rn(s, dx), acc[t]);
                accb[t] = __fmaf_rn(__int2float_rn(dot16_i8(qb, a)), __fmul_rn(sb, dx), accb[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float v = warp_sum(acc[t]), vb = warp_sum(accb[t]);
            if (lane == 0) {
                float* yy = y + (size_t)t * ldy + row;
                if (EPI == 0) { yy[0] = v; yy[1] = vb; } else { yy[0] += v; yy[1] += vb; }
            }
        }
    }
    if (pf.q1 != nullptr && threadIdx.x == 0) {
        const int b = (int)blockIdx.x - ((int)gridDim.x - pf.nblk);
        if (b >= 0) {
            const unsigned chunk = pf.bytes / pf.nblk;
            prefetch_l2(pf.q1 + (size_t)b * chunk, chunk);
            prefetch_l2(pf.d1 + (size_t)b * chunk / 32, chunk / 16);
            if (pf.q2 != nullptr) {
                prefetch_l2(pf.q2 + (size_t)b * chunk, chunk);
                prefetch_l2(pf.d2 + (size_t)b * chunk / 32, chunk / 16);
            }
        }
    }
}
// h17/h20: gate/up + swiglu that emits its output already quantized for ffn_down. 16 rows per block (2 per warp, the
// per-row arithmetic of mvq_kernel<T, 1, 2>), then one q8 group (16 rows) per column t: yq[t][FF] int8 at yq,
// scales at yq + TMAX * FF as float[TMAX][FF / 16]. Same quantization formula as q8_stage. Grid FF / 16.
template <int T>
__global__ void __launch_bounds__(MV_WARPS * 32)
mvq_gu_kernel(QW w, QW w2, const float* __restrict__ xin, const float* __restrict__ nw, int8_t* __restrict__ yq, TailPF pf) {
    extern __shared__ __align__(16) int8_t qsm[];
    __shared__ float hv[T][16];
    const int K = D;
    int8_t* xq = qsm;
    float* xd = reinterpret_cast<float*>(qsm + (size_t)T * K);
    q8_stage<T, 1>(xin, D, nw, K, xq, xd);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    {   // one row pair per warp: 4 weight streams share each activation load
        const int lr = warp * 2;
        const int row = blockIdx.x * 16 + lr;
        const int4* wqa = reinterpret_cast<const int4*>(w.q + (size_t)row * K);
        const half* wda = w.d + (size_t)row * (K / 32);
        const int4* wqa2 = reinterpret_cast<const int4*>(w2.q + (size_t)row * K);
        const half* wda2 = w2.d + (size_t)row * (K / 32);
        const int4* wqb = wqa + K / 16;  const half* wdb = wda + K / 32;
        const int4* wqb2 = wqa2 + K / 16; const half* wdb2 = wda2 + K / 32;
        float acc[T], acc2[T], accb[T], accb2[T];
#pragma unroll
        for (int t = 0; t < T; t++) { acc[t] = 0.f; acc2[t] = 0.f; accb[t] = 0.f; accb2[t] = 0.f; }
#pragma unroll (T <= 2 ? 3 : 2)   // h39: T=1 9.899->9.871, T=2 10.198->10.150 ms; 2 is better at T>=3
        for (int i = lane; i < K / 16; i += 32) {
            const int4 q = __ldg(wqa + i), q2 = __ldg(wqa2 + i), qb = __ldg(wqb + i), qb2 = __ldg(wqb2 + i);
            const float s = __half2float(wda[i >> 1]), s2 = __half2float(wda2[i >> 1]);
            const float sb = __half2float(wdb[i >> 1]), sb2 = __half2float(wdb2[i >> 1]);
#pragma unroll
            for (int t = 0; t < T; t++) {
                const int4 a = reinterpret_cast<const int4*>(xq + (size_t)t * K)[i];
                const float dx = xd[t * (K / 32) + (i >> 1)];
                acc[t] = __fmaf_rn(__int2float_rn(dot16_i8(q, a)), __fmul_rn(s, dx), acc[t]);
                acc2[t] = __fmaf_rn(__int2float_rn(dot16_i8(q2, a)), __fmul_rn(s2, dx), acc2[t]);
                accb[t] = __fmaf_rn(__int2float_rn(dot16_i8(qb, a)), __fmul_rn(sb, dx), accb[t]);
                accb2[t] = __fmaf_rn(__int2float_rn(dot16_i8(qb2, a)), __fmul_rn(sb2, dx), accb2[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float v = warp_sum(acc[t]), u = warp_sum(acc2[t]);
            const float vb = warp_sum(accb[t]), ub = warp_sum(accb2[t]);
            if (lane == 0) { hv[t][lr] = silu(v) * u; hv[t][lr + 1] = silu(vb) * ub; }
        }
    }
    __syncthreads();
    if (warp < T) {
        const int t = warp;
        const float val = lane < 16 ? hv[t][lane] : 0.0f;
        const float am = warp_max(fabsf(val));
        const float d = am / 127.0f, id = am == 0.0f ? 0.0f : 127.0f / am;
        if (lane < 16) yq[(size_t)t * FF + blockIdx.x * 16 + lane] = (int8_t)rintf(val * id);
        if (lane == 0) reinterpret_cast<float*>(yq + (size_t)TMAX * FF)[t * (FF / 16) + blockIdx.x] = d;
    }
    if (pf.q1 != nullptr && threadIdx.x == 0) {
        const int b = (int)blockIdx.x - ((int)gridDim.x - pf.nblk);
        if (b >= 0) {
            const unsigned chunk = pf.bytes / pf.nblk;
            prefetch_l2(pf.q1 + (size_t)b * chunk, chunk);
            prefetch_l2(pf.d1 + (size_t)b * chunk / 32, chunk / 16);
        }
    }
}
static inline size_t q8_smem(int T, int K) { return (size_t)T * K + (size_t)T * (K / 32) * sizeof(float); }

// One gated delta-rule update of this thread's 32 state entries S[grp*32 + r][j]. Shared by the replay and the
// new-token path so that both produce bit-identical states. Contains two __syncthreads.
__device__ __forceinline__ void delta_update(float (&sreg)[32], const float* ks, float vj, float eg, float beta,
                                             int grp, int j, float (*red)[DV]) {
    float part = 0.f;
#pragma unroll
    for (int r = 0; r < 32; r++) {
        const int i = grp * 32 + r;
        float sv = sreg[r] * eg;
        sreg[r] = sv;
        part += sv * ks[i];
    }
    red[grp][j] = part;
    __syncthreads();
    const float kv = red[0][j] + red[1][j] + red[2][j] + red[3][j];
    const float delta = (vj - kv) * beta;
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 32; r++) sreg[r] = sreg[r] + ks[grp * 32 + r] * delta;
}

// GDN layer core for T tokens. Grid HV x 512 threads; block h owns v head h (k head h % HK).
// Deferred commit for lossless rollback (T > 1): the stored state is the state BEFORE this step's tokens. The
// step's tokens are kept as "pending" (normalized k, v, exp(g), beta per v head); the next step first replays
// the ctl[1] accepted ones, then runs its own tokens. A T = 1 step commits the state after its token (nrep = 0
// for the step after it). Conv inputs live in an 8-slot ring per
// channel (slot = position & 7); a step reads only slots of positions < pos and writes slots pos..pos+T-1,
// and only block h < HK writes the q/k channels shared with block h + HK, so blocks never race.
template <int T>
__global__ void __launch_bounds__(512)
gdn_step_kernel(const float* __restrict__ proj, float* __restrict__ hist, const float* __restrict__ conv_w,
                const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, const float* __restrict__ ssm_norm,
                const int* __restrict__ ctl, float* __restrict__ state, float* __restrict__ pend, float* __restrict__ out) {
    __shared__ float qs[DK], ks[DK], vs[DV];
    __shared__ float red[4][DV];
    __shared__ float wsum[16];
    const int h = blockIdx.x, kh = h % HK, tid = threadIdx.x, lane = tid & 31;
    const int j = tid & 127, grp = tid >> 7;
    const int pos = ctl[0], nrep = ctl[1];
    float* S = state + (size_t)h * DK * DV;
    float sreg[32];
#pragma unroll
    for (int r = 0; r < 32; r++) sreg[r] = S[(grp * 32 + r) * DV + j];
    for (int rr = 0; rr < nrep; rr++) {
        const float* pe = pend + ((size_t)rr * HV + h) * PEND;
        if (tid < 128) ks[tid] = pe[tid];
        const float vj = pe[128 + j], eg = pe[256], beta = pe[257];
        __syncthreads();
        delta_update(sreg, ks, vj, eg, beta, grp, j, red);
        __syncthreads();
    }
    // T > 1: commit the state before this step's (possibly rejected) tokens. T = 1: its token is always accepted,
    // so the state after it is committed at the end instead and the next step replays nothing.
    if (T > 1) {
#pragma unroll
        for (int r = 0; r < 32; r++) S[(grp * 32 + r) * DV + j] = sreg[r];
    }

    const int part = tid >> 7, t7 = tid & 127;
    const int c = part == 0 ? kh * DK + t7 : (part == 1 ? HK * DK + kh * DK + t7 : 2 * HK * DK + h * DV + t7);
    float w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f, hm3 = 0.f, hm2 = 0.f, hm1 = 0.f;
    if (tid < 384) {
        const float* w = conv_w + (size_t)c * 4;
        w0 = w[0]; w1 = w[1]; w2 = w[2]; w3 = w[3];
        const float* hc = hist + (size_t)c * RINGN;
        if (pos >= 3) hm3 = hc[(pos - 3) & (RINGN - 1)];
        if (pos >= 2) hm2 = hc[(pos - 2) & (RINGN - 1)];
        if (pos >= 1) hm1 = hc[(pos - 1) & (RINGN - 1)];
    }
    for (int t = 0; t < T; t++) {
        const float* pt = proj + (size_t)t * GPROJ;
        if (tid < 384) {
            const float xv = pt[c];
            float v = 0.f;
            v += hm3 * w0; v += hm2 * w1; v += hm1 * w2; v += xv * w3;
            hm3 = hm2; hm2 = hm1; hm1 = xv;
            v = silu(v);
            if (part == 0) qs[t7] = v; else if (part == 1) ks[t7] = v; else vs[t7] = v;
        }
        __syncthreads();
        // l2 norm of q (warps 0-3) and k (warps 4-7): x / sqrt(sum(x^2) + eps), as ggml computes it
        if (tid < 256) {
            float v = tid < 128 ? qs[tid] : ks[tid - 128];
            float ss = warp_sum(v * v);
            if (lane == 0) wsum[tid >> 5] = ss;
        }
        __syncthreads();
        if (tid < 256) {
            const int g = tid >> 7;
            float ss = wsum[g * 4] + wsum[g * 4 + 1] + wsum[g * 4 + 2] + wsum[g * 4 + 3];
            float scale = 1.0f / sqrtf(ss / 128.0f + EPS / 128.0f) * (1.0f / sqrtf(128.0f));
            if (g == 0) qs[tid] *= scale; else ks[tid - 128] *= scale;
        }
        __syncthreads();
        const float beta = sigmoidf_(pt[CONVD + HV * DV + h]);
        const float g = softplusf_(pt[CONVD + HV * DV + HV + h] + dt_bias[h]) * ssm_a[h];
        const float eg = expf(g);
        if (T > 1) {
            float* pe = pend + ((size_t)t * HV + h) * PEND;
            if (tid < 128) { pe[tid] = ks[tid]; pe[128 + tid] = vs[tid]; }
            if (tid == 0) { pe[256] = eg; pe[257] = beta; }
        }
        delta_update(sreg, ks, vs[j], eg, beta, grp, j, red);
        float po = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r++) po += sreg[r] * qs[grp * 32 + r];
        red[grp][j] = po;
        __syncthreads();
        float o = 0.f;
        if (tid < 128) {
            o = (red[0][j] + red[1][j] + red[2][j] + red[3][j]) * (1.0f / sqrtf((float)DV));
            float ss = warp_sum(o * o);
            if (lane == 0) wsum[8 + (tid >> 5)] = ss;
        }
        __syncthreads();
        if (tid < 128) {
            float ss = wsum[8] + wsum[9] + wsum[10] + wsum[11];
            float scale = 1.0f / sqrtf(ss / DV + EPS);
            out[(size_t)t * HV * DV + h * DV + j] = o * scale * ssm_norm[j] * silu(pt[CONVD + h * DV + j]);
        }
        __syncthreads();
    }
    if (tid < 384 && (part == 2 || h < HK)) {
        for (int t = 0; t < T; t++) hist[(size_t)c * RINGN + ((pos + t) & (RINGN - 1))] = proj[(size_t)t * GPROJ + c];
    }
    if (T == 1) {
#pragma unroll
        for (int r = 0; r < 32; r++) S[(grp * 32 + r) * DV + j] = sreg[r];
    }
}

// h15: the same GDN step with each v head split over a 4-block cluster; block b of head h owns state columns
// 32b..32b+31 (128 threads: warp = row group of 32 rows, lane = column). Every per-column sum is accumulated in the
// same order as gdn_step_kernel (rows of a group sequentially, then groups 0..3); q/k conv + l2norm are recomputed
// per block with the original warp layout; the gated-norm sum of squares over the 128 columns is gathered from the
// 4 blocks through distributed shared memory in warp order, so the output is bit-identical to gdn_step_kernel.
__device__ __forceinline__ float conv4(float hm3, float hm2, float hm1, float xv, const float* w) {
    float v = 0.f;
    v += hm3 * w[0]; v += hm2 * w[1]; v += hm1 * w[2]; v += xv * w[3];
    return silu(v);
}
template <int T>
__global__ void __cluster_dims__(GDN_CL, 1, 1) __launch_bounds__(128)
gdn_cluster_kernel(const float* __restrict__ proj, float* __restrict__ hist, const float* __restrict__ conv_w,
                   const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, const float* __restrict__ ssm_norm,
                   const int* __restrict__ ctl, float* __restrict__ state, float* __restrict__ pend, float* __restrict__ out,
                   int8_t* __restrict__ oq) {
    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    __shared__ float qs[DK], ks[DK], vs[32];
    __shared__ float red[4][32];
    __shared__ float wq[4], wk[4];
    __shared__ float wss[2];
    const int h = blockIdx.x / GDN_CL, b = (int)cl.block_rank(), kh = h % HK;
    const int tid = threadIdx.x, lane = tid & 31, grp = tid >> 5;
    const int j = b * 32 + lane;            // global state column
    const int pos = ctl[0], nrep = ctl[1];
    float* S = state + (size_t)h * DK * DV;
    float sreg[32];
#pragma unroll
    for (int r = 0; r < 32; r++) sreg[r] = S[(grp * 32 + r) * DV + j];
    for (int rr = 0; rr < nrep; rr++) {
        const float* pe = pend + ((size_t)rr * HV + h) * PEND;
        ks[tid] = pe[tid];
        const float vj = pe[128 + j], eg = pe[256], beta = pe[257];
        __syncthreads();
        float part = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r++) { float sv = sreg[r] * eg; sreg[r] = sv; part += sv * ks[grp * 32 + r]; }
        red[grp][lane] = part;
        __syncthreads();
        const float delta = (vj - (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane])) * beta;
#pragma unroll
        for (int r = 0; r < 32; r++) sreg[r] = sreg[r] + ks[grp * 32 + r] * delta;
        __syncthreads();
    }
    if (T > 1) {
#pragma unroll
        for (int r = 0; r < 32; r++) S[(grp * 32 + r) * DV + j] = sreg[r];
    }
    const int cq = kh * DK + tid, ck = HK * DK + kh * DK + tid, cv = 2 * HK * DK + h * DV + j;
    float wqv[4], wkv[4], wvv[4];
#pragma unroll
    for (int i = 0; i < 4; i++) { wqv[i] = conv_w[(size_t)cq * 4 + i]; wkv[i] = conv_w[(size_t)ck * 4 + i]; wvv[i] = conv_w[(size_t)cv * 4 + i]; }
    float q3 = 0.f, q2 = 0.f, q1 = 0.f, k3 = 0.f, k2 = 0.f, k1 = 0.f, v3 = 0.f, v2 = 0.f, v1 = 0.f;
    {
        const float* hq = hist + (size_t)cq * RINGN; const float* hk = hist + (size_t)ck * RINGN;
        const float* hv = hist + (size_t)cv * RINGN;
        if (pos >= 3) { q3 = hq[(pos - 3) & (RINGN - 1)]; k3 = hk[(pos - 3) & (RINGN - 1)]; v3 = hv[(pos - 3) & (RINGN - 1)]; }
        if (pos >= 2) { q2 = hq[(pos - 2) & (RINGN - 1)]; k2 = hk[(pos - 2) & (RINGN - 1)]; v2 = hv[(pos - 2) & (RINGN - 1)]; }
        if (pos >= 1) { q1 = hq[(pos - 1) & (RINGN - 1)]; k1 = hk[(pos - 1) & (RINGN - 1)]; v1 = hv[(pos - 1) & (RINGN - 1)]; }
    }
    for (int t = 0; t < T; t++) {
        const float* pt = proj + (size_t)t * GPROJ;
        {
            const float xq = pt[cq], xk = pt[ck], xv = pt[cv];
            const float qv = conv4(q3, q2, q1, xq, wqv), kv = conv4(k3, k2, k1, xk, wkv);
            q3 = q2; q2 = q1; q1 = xq; k3 = k2; k2 = k1; k1 = xk;
            float ss = warp_sum(qv * qv), sk = warp_sum(kv * kv);
            if (lane == 0) { wq[grp] = ss; wk[grp] = sk; }
            if (grp == 0) vs[lane] = conv4(v3, v2, v1, xv, wvv);
            v3 = v2; v2 = v1; v1 = xv;
            __syncthreads();
            float sq = wq[0] + wq[1] + wq[2] + wq[3];
            float skk = wk[0] + wk[1] + wk[2] + wk[3];
            qs[tid] = qv * (1.0f / sqrtf(sq / 128.0f + EPS / 128.0f) * (1.0f / sqrtf(128.0f)));
            ks[tid] = kv * (1.0f / sqrtf(skk / 128.0f + EPS / 128.0f) * (1.0f / sqrtf(128.0f)));
            __syncthreads();
        }
        const float beta = sigmoidf_(pt[CONVD + HV * DV + h]);
        const float g = softplusf_(pt[CONVD + HV * DV + HV + h] + dt_bias[h]) * ssm_a[h];
        const float eg = expf(g);
        if (T > 1) {
            float* pe = pend + ((size_t)t * HV + h) * PEND;
            if (b == 0) pe[tid] = ks[tid];
            if (grp == 0) pe[128 + j] = vs[lane];
            if (b == 0 && tid == 0) { pe[256] = eg; pe[257] = beta; }
        }
        float part = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r++) { float sv = sreg[r] * eg; sreg[r] = sv; part += sv * ks[grp * 32 + r]; }
        red[grp][lane] = part;
        __syncthreads();
        const float delta = (vs[lane] - (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane])) * beta;
        __syncthreads();
        float po = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r++) { sreg[r] = sreg[r] + ks[grp * 32 + r] * delta; po += sreg[r] * qs[grp * 32 + r]; }
        red[grp][lane] = po;
        __syncthreads();
        float o = 0.f;
        if (grp == 0) {
            o = (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]) * (1.0f / sqrtf((float)DV));
            float ss = warp_sum(o * o);
            if (lane == 0) wss[t & 1] = ss;
        }
        cl.sync();
        if (grp == 0) {
            float ss = *cl.map_shared_rank(&wss[t & 1], 0);
#pragma unroll
            for (int r = 1; r < GDN_CL; r++) ss += *cl.map_shared_rank(&wss[t & 1], r);
            float scale = 1.0f / sqrtf(ss / DV + EPS);
            const float ov = o * scale * ssm_norm[j] * silu(pt[CONVD + h * DV + j]);
            out[(size_t)t * HV * DV + h * DV + j] = ov;
            if (oq != nullptr)
                q16_store(ov, oq, reinterpret_cast<float*>(oq + (size_t)TMAX * HV * DV), (size_t)t * HV * DV + h * DV + j);
        }
        __syncthreads();
    }
    for (int t = 0; t < T; t++) {
        const int slot = (pos + t) & (RINGN - 1);
        const float* pt = proj + (size_t)t * GPROJ;
        if (b == 0 && h < HK) { hist[(size_t)cq * RINGN + slot] = pt[cq]; hist[(size_t)ck * RINGN + slot] = pt[ck]; }
        if (grp == 0) hist[(size_t)cv * RINGN + slot] = pt[cv];
    }
    if (T == 1) {
#pragma unroll
        for (int r = 0; r < 32; r++) S[(grp * 32 + r) * DV + j] = sreg[r];
    }
    cl.sync();   // no block may exit while a peer can still read its wss
}

// Attention prep for T positions: q/k per-head rmsnorm + neox rope on the first 64 dims, k/v into the cache.
// Grid (NH + 2*NKV, T) x 256. proj rows: q+gate (8192) | k (1024) | v (1024), stride APROJ.
template <int T>
__global__ void attn_prep_kernel(const float* __restrict__ proj, const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                 const int* __restrict__ ctl, float* __restrict__ qout, float* __restrict__ kc, float* __restrict__ vc) {
    __shared__ float xs[HD];
    const int b = blockIdx.x, t = threadIdx.x, tt = blockIdx.y;
    const int pos = ctl[0] + tt;
    const float* qg = proj + (size_t)tt * APROJ;
    const float* kin = qg + NH * HD * 2;
    const float* vin = kin + NKV * HD;
    if (b >= NH + NKV) {
        int kh = b - NH - NKV;
        vc[((size_t)kh * MAXT + pos) * HD + t] = vin[kh * HD + t];
        return;
    }
    const bool isq = b < NH;
    float v = isq ? qg[b * 2 * HD + t] : kin[(b - NH) * HD + t];
    float ss = block_sum(v * v);
    float scale = 1.0f / sqrtf(ss / HD + EPS);
    v = v * scale * (isq ? q_norm[t] : k_norm[t]);
    xs[t] = v;
    __syncthreads();
    float r = v;
    if (t < NROT) {
        int i = t % (NROT / 2);
        float theta = (float)pos * powf(ROPE_BASE, -2.0f * i / NROT);
        float cs = cosf(theta), sn = sinf(theta);
        if (t < NROT / 2) r = xs[t] * cs - xs[t + NROT / 2] * sn;
        else              r = xs[t - NROT / 2] * sn + xs[t] * cs;
    }
    if (isq) qout[(size_t)tt * NH * HD + b * HD + t] = r;
    else     kc[((size_t)(b - NH) * MAXT + pos) * HD + t] = r;
}

// Split-K attention. Grid (NH, ATT_SPLIT, T) x 128 threads. Block (h, s, t) handles positions
// [s*cs, min(n,(s+1)*cs)) of query t, n = pos + t + 1, cs = ceil(n / ATT_SPLIT); writes partial max, sum, acc[HD].
constexpr int ATT_SPLIT = 32;
constexpr int ATT_CH = MAXT / ATT_SPLIT;   // max positions per chunk
template <int T>
__global__ void __launch_bounds__(128)
attn_split_kernel(const float* __restrict__ qall, const float* __restrict__ kc, const float* __restrict__ vc,
                  const int* __restrict__ ctl, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_acc) {
    __shared__ __align__(16) float qsh[HD];
    __shared__ float sc[ATT_CH];
    __shared__ float red[2];
    const int h = blockIdx.x, s = blockIdx.y, tt = blockIdx.z, kh = h / (NH / NKV);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int n = ctl[0] + tt + 1;
    const int cs = (n + ATT_SPLIT - 1) / ATT_SPLIT;
    const int t0 = s * cs, t1 = min(n, t0 + cs);
    const size_t pidx = ((size_t)tt * NH + h) * ATT_SPLIT + s;
    if (t0 >= t1) {
        if (threadIdx.x == 0) { part_m[pidx] = -INFINITY; part_l[pidx] = 0.f; }
        part_acc[pidx * HD + threadIdx.x] = 0.f; part_acc[pidx * HD + 128 + threadIdx.x] = 0.f;
        return;
    }
    const float* q = qall + (size_t)tt * NH * HD;
    qsh[threadIdx.x] = q[h * HD + threadIdx.x];
    qsh[threadIdx.x + 128] = q[h * HD + 128 + threadIdx.x];
    __syncthreads();
    const float* K = kc + (size_t)kh * MAXT * HD;
    const float* V = vc + (size_t)kh * MAXT * HD;
    const float scale = 1.0f / sqrtf((float)HD);
    const float4* qr = reinterpret_cast<const float4*>(qsh) + lane * 2;
    const float4 q0 = qr[0], q1 = qr[1];
    for (int t = t0 + w; t < t1; t += 4) {
        const float4* kr = reinterpret_cast<const float4*>(K + (size_t)t * HD) + lane * 2;
        float4 k0 = kr[0], k1 = kr[1];
        float d = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w + k1.x * q1.x + k1.y * q1.y + k1.z * q1.z + k1.w * q1.w;
        d = warp_sum(d);
        if (lane == 0) sc[t - t0] = d * scale;
    }
    __syncthreads();
    if (w == 0) {
        float m = -INFINITY;
        for (int t = lane; t < t1 - t0; t += 32) m = fmaxf(m, sc[t]);
        m = warp_max(m);
        float l = 0.f;
        for (int t = lane; t < t1 - t0; t += 32) { float e = expf(sc[t] - m); sc[t] = e; l += e; }
        l = warp_sum(l);
        if (lane == 0) { red[0] = m; red[1] = l; }
    }
    __syncthreads();
    float a0 = 0.f, a1 = 0.f;
    for (int t = t0; t < t1; t++) {
        float p = sc[t - t0];
        a0 += p * V[(size_t)t * HD + threadIdx.x];
        a1 += p * V[(size_t)t * HD + 128 + threadIdx.x];
    }
    if (threadIdx.x == 0) { part_m[pidx] = red[0]; part_l[pidx] = red[1]; }
    part_acc[pidx * HD + threadIdx.x] = a0;
    part_acc[pidx * HD + 128 + threadIdx.x] = a1;
}
// Combine the partials in a fixed order (deterministic) and apply the sigmoid gate. Grid (NH, T) x HD threads.
__global__ void attn_combine_kernel(const float* __restrict__ part_m, const float* __restrict__ part_l,
                                    const float* __restrict__ part_acc, const float* __restrict__ proj, float* __restrict__ out,
                                    int8_t* __restrict__ oq) {
    const int h = blockIdx.x, tt = blockIdx.y, d = threadIdx.x;
    const size_t base = ((size_t)tt * NH + h) * ATT_SPLIT;
    float M = -INFINITY;
    for (int s = 0; s < ATT_SPLIT; s++) M = fmaxf(M, part_m[base + s]);
    float L = 0.f, acc = 0.f;
    for (int s = 0; s < ATT_SPLIT; s++) {
        float m = part_m[base + s];
        if (m == -INFINITY) continue;
        float f = expf(m - M);
        L += part_l[base + s] * f;
        acc += part_acc[(base + s) * HD + d] * f;
    }
    float gate = proj[(size_t)tt * APROJ + h * 2 * HD + HD + d];
    const float ov = (acc / L) * sigmoidf_(gate);
    out[(size_t)tt * NH * HD + h * HD + d] = ov;
    if (oq != nullptr) q16_store(ov, oq, reinterpret_cast<float*>(oq + (size_t)TMAX * NH * HD), (size_t)tt * NH * HD + h * HD + d);
}

// argmax per column t: stage 1 grid (AM_BLOCKS, T), stage 2 grid T. Ties -> lowest index.
__device__ __forceinline__ void amax_merge(float& bv, int& bi, float v, int i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}
__global__ void argmax_stage1(const float* __restrict__ xall, int n, float* __restrict__ pv, int* __restrict__ pi) {
    const float* x = xall + (size_t)blockIdx.y * n;
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) amax_merge(bv, bi, x[i], i);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        amax_merge(bv, bi, ov, oi);
    }
    __shared__ float sv[32]; __shared__ int si[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        bv = lane < (int)(blockDim.x >> 5) ? sv[lane] : -INFINITY;
        bi = lane < (int)(blockDim.x >> 5) ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            amax_merge(bv, bi, ov, oi);
        }
        if (lane == 0) { pv[blockIdx.y * gridDim.x + blockIdx.x] = bv; pi[blockIdx.y * gridDim.x + blockIdx.x] = bi; }
    }
}
// writes the argmax of column t to out[t]; with toks != nullptr (T = 1 generation) also to toks[pos + 1]
__global__ void argmax_stage2(const float* __restrict__ pv, const int* __restrict__ pi, int n, int* __restrict__ out,
                              int* __restrict__ toks, const int* __restrict__ ctl) {
    float bv = -INFINITY; int bi = 0x7fffffff;
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += 32) amax_merge(bv, bi, pv[t * n + i], pi[t * n + i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        amax_merge(bv, bi, ov, oi);
    }
    if (threadIdx.x == 0) { out[t] = bi; if (toks) toks[ctl[0] + 1] = bi; }
}

// ----------------------------------------------------------------------------------------------------------------
// Engine state and forward step
// ----------------------------------------------------------------------------------------------------------------
constexpr int AM_BLOCKS = 128;

struct Engine {
    Model m;
    cudaStream_t st;
    // activations, TMAX columns each
    float *x, *xs, *proj, *o, *qr, *att, *ff, *logits;
    // state
    float *conv_state, *ssm_state, *pend, *kcache, *vcache;
    float *part_m, *part_l, *part_acc;   // split-K attention partials
    float* am_v; int* am_i;
    int *d_toks, *d_ctl, *d_out;   // d_toks[MAXT+TMAX]: input token of each position; d_ctl = {pos, nrep}; d_out[TMAX]
    int *h_ctl;                    // pinned [MAXT][2]: {i, i > 0}, for async single-token steps (never rewritten)
    int *h_spec;                   // pinned: {pos, nrep, tok[TMAX]} for synchronous verification steps
    int *h_out;                    // pinned [MAXT + TMAX]: argmax results
    // CUDA graphs: [0] T=1 no logits, [1] T=1 logits, [2] T=1 logits + feed next, [3..5] T=2..4 logits
    cudaGraphExec_t gexec[6] = {};
    bool use_graph = true;
    static constexpr int RING = 8;
    cudaEvent_t ring_ev[RING];
    int n_recr = 0, n_attn = 0;
    int recr_idx[NL], attn_idx[NL];

    // --- optional per-kernel profiling (EVO_PROF=1): CUDA events after every launch, aggregated by name ---
    bool prof = false;
    std::vector<cudaEvent_t> evs; std::vector<const char*> evn; std::vector<double> evb; size_t ev_i = 0;
    std::map<std::string, std::pair<double, double>> prof_acc;   // name -> (ms, bytes)
    std::map<std::string, int> prof_cnt;
    void P(const char* n, double bytes = 0) {
        if (!prof) return;
        if (ev_i >= evs.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); evs.push_back(e); evn.push_back(n); evb.push_back(0); }
        evn[ev_i] = n; evb[ev_i] = bytes;
        CK(cudaEventRecord(evs[ev_i], st)); ev_i++;
    }
    void prof_collect() {
        CK(cudaStreamSynchronize(st));
        for (size_t i = 1; i < ev_i; i++) {
            float ms; CK(cudaEventElapsedTime(&ms, evs[i - 1], evs[i]));
            auto& a = prof_acc[evn[i]]; a.first += ms; a.second += evb[i]; prof_cnt[evn[i]]++;
        }
        ev_i = 0;
    }

    void alloc() {
        auto fa = [](size_t n) { float* p; CK(cudaMalloc(&p, n * sizeof(float))); CK(cudaMemset(p, 0, n * sizeof(float))); return p; };
        x = fa(TMAX * D); xs = fa(TMAX * D);
        proj = fa((size_t)TMAX * GPROJ);   // GPROJ >= APROJ: attention layers use stride APROJ in the same buffer
        o = fa(TMAX * HV * DV); qr = fa(TMAX * NH * HD); att = fa(TMAX * NH * HD); ff = fa((size_t)TMAX * FF);
        logits = fa((size_t)TMAX * VOCAB);
        part_m = fa(TMAX * NH * ATT_SPLIT); part_l = fa(TMAX * NH * ATT_SPLIT); part_acc = fa((size_t)TMAX * NH * ATT_SPLIT * HD);
        for (int il = 0; il < NL; il++) {
            if (is_recurrent(il)) recr_idx[il] = n_recr++; else attn_idx[il] = n_attn++;
        }
        conv_state = fa((size_t)n_recr * CONVD * RINGN);
        ssm_state = fa((size_t)n_recr * HV * DK * DV);
        pend = fa((size_t)n_recr * TMAX * HV * PEND);
        kcache = fa((size_t)n_attn * NKV * MAXT * HD);
        vcache = fa((size_t)n_attn * NKV * MAXT * HD);
        am_v = fa(TMAX * AM_BLOCKS);
        CK(cudaMalloc(&am_i, TMAX * AM_BLOCKS * sizeof(int)));
        CK(cudaMalloc(&d_toks, (MAXT + TMAX) * sizeof(int))); CK(cudaMemset(d_toks, 0, (MAXT + TMAX) * sizeof(int)));
        CK(cudaMalloc(&d_ctl, 2 * sizeof(int))); CK(cudaMalloc(&d_out, TMAX * sizeof(int)));
        CK(cudaMallocHost(&h_ctl, 2 * MAXT * sizeof(int)));
        CK(cudaMallocHost(&h_spec, (2 + TMAX) * sizeof(int)));
        CK(cudaMallocHost(&h_out, (MAXT + TMAX) * sizeof(int)));
        for (int i = 0; i < MAXT; i++) { h_ctl[2 * i] = i; h_ctl[2 * i + 1] = 0; }   // T = 1 steps: nothing to replay
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        for (int i = 0; i < RING; i++) CK(cudaEventCreateWithFlags(&ring_ev[i], cudaEventDisableTiming));
        use_graph = getenv("EVO_NOGRAPH") == nullptr;
        fused_norm = getenv("EVO_FUSEDNORM") != nullptr;
        gdn_cluster = getenv("EVO_OLDGDN") == nullptr;
        two_rows = getenv("EVO_NO2R") == nullptr;   // smem-staged T-column norm: slower (occupancy), off
        allow_smem<2>(); allow_smem<3>(); allow_smem<4>();
        q8act = getenv("EVO_FP32ACT") == nullptr;
        q8res = getenv("EVO_Q8RES") != nullptr;
        if (getenv("EVO_GCAP")) gcap = atoi(getenv("EVO_GCAP"));
        if (getenv("EVO_2RT")) r2t = atoi(getenv("EVO_2RT"));
        if (getenv("EVO_GCAP2")) gcap2 = atoi(getenv("EVO_GCAP2"));
        q8ff = q8act && getenv("EVO_NOQ8FF") == nullptr;
        q8o = q8act && getenv("EVO_NOQ8O") == nullptr;
        {
            const size_t qb = (size_t)TMAX * D + (size_t)TMAX * (D / 16) * sizeof(float);
            CK(cudaMalloc(&qo, qb)); CK(cudaMemset(qo, 0, qb));
            CK(cudaMalloc(&qatt, qb)); CK(cudaMemset(qatt, 0, qb));
        }
        CK(cudaMalloc(&qff, (size_t)TMAX * FF + (size_t)TMAX * (FF / 16) * sizeof(float)));
        CK(cudaMemset(qff, 0, (size_t)TMAX * FF + (size_t)TMAX * (FF / 16) * sizeof(float)));
        allow_q8<1>(); allow_q8<2>(); allow_q8<3>(); allow_q8<4>();
        if (getenv("EVO_NPF")) pf_nblk = atoi(getenv("EVO_NPF"));
        if (getenv("EVO_PFKB")) pf_bytes = (unsigned)atoi(getenv("EVO_PFKB")) << 10;
        if (use_graph) {
            for (int k = 0; k < 6; k++) {
                cudaGraph_t g;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                launch_forward(k, false);
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&gexec[k], g, 0));
                CK(cudaGraphDestroy(g));
            }
        }
    }
    void reset() {
        CK(cudaMemsetAsync(conv_state, 0, (size_t)n_recr * CONVD * RINGN * sizeof(float), st));
        CK(cudaMemsetAsync(ssm_state, 0, (size_t)n_recr * HV * DK * DV * sizeof(float), st));
    }
    int pf_nblk = 64; unsigned pf_bytes = 2u << 20;   // h41: 64 blocks (T=3/T=4 -0.03 ms; T<=2 flat), 2 MB
    bool fused_norm = true;
    bool two_rows = true;   // mvT2r for T > 1 residual matvecs
    bool gdn_cluster = true;   // h15 cluster GDN kernel (EVO_OLDGDN=1: one 512-thread block per head)
    bool q8res = false;    // int8 activations also for the plain-input residual matvecs (slower: per-block requantization)
    bool q8act = true;
    bool q8ff = true;      // h17 gateup emits int8 ff for ffn_down (EVO_NOQ8FF=1: fp32 ff)
    int8_t* qff = nullptr;
    bool q8o = true;       // h21 GDN output / attention output emitted as int8 for ssm_out / wo (EVO_NOQ8O=1: fp32)
    int8_t *qo = nullptr, *qatt = nullptr;
    int r2t = 3;           // h36: T >= r2t uses mvq2_kernel (2 rows per warp); EVO_2RT overrides (5 = off)
    int gcap2 = 0;         // h36: grid cap of the norm-fed mvq2 launches (0 = 336, best of 168..1344); EVO_GCAP2 overrides
    int gcap = 0;          // grid cap for the norm-fed mvq launches (h23: 0 = per T: T=1 none, T=2 1344, T>=3 672; EVO_GCAP overrides)
    template <int T> void allow_q8() {
        const int mx = (int)q8_smem(T, FF);
        CK(cudaFuncSetAttribute(mvq_kernel<T, 0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
        CK(cudaFuncSetAttribute(mvq_kernel<T, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
        CK(cudaFuncSetAttribute(mvq_kernel<T, 0, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
        CK(cudaFuncSetAttribute(mvq_kernel<T, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
        CK(cudaFuncSetAttribute(mvq_kernel<T, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
        CK(cudaFuncSetAttribute(mvq_kernel<T, 1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
    }
    template <int T> void allow_smem() {
        CK(cudaFuncSetAttribute(mvT_kernel<T, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, T * D * (int)sizeof(float)));
        CK(cudaFuncSetAttribute(mvT_kernel<T, 1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, T * D * (int)sizeof(float)));
    }
    TailPF make_pf(int nb, const QW* nx1, const QW* nx2) {
        TailPF pf = {nullptr, nullptr, nullptr, nullptr, 0, 1};
        if (nx1 && pf_bytes > 0 && nb > pf_nblk) {
            unsigned bytes = (unsigned)std::min<size_t>(pf_bytes, (size_t)nx1->rows * nx1->K);
            bytes = bytes / (256u * pf_nblk) * (256u * pf_nblk);
            if (bytes > 0) pf = {nx1->q, nx1->d, nx2 ? nx2->q : nullptr, nx2 ? nx2->d : nullptr, bytes, pf_nblk};
        }
        return pf;
    }
    // single-column matvec with prologue (PRO) and epilogue (EPI)
    template <int PRO, int EPI> void mv(const QW& w, const float* in, float* out, const char* name,
                                        const float* nw = nullptr, const float* zz = nullptr, const QW* w2 = nullptr,
                                        const QW* nx1 = nullptr, const QW* nx2 = nullptr) {
        int nb = (w.rows + MV_WARPS - 1) / MV_WARPS;
        if (q8act && PRO == 1)
            mvq_kernel<1, (PRO < 2 ? PRO : 0), EPI><<<nb, MV_WARPS * 32, q8_smem(1, w.K), st>>>(w, w2 ? *w2 : w, in, 0, nw, out, 0, make_pf(nb, nx1, nx2));
        else
        mv_kernel<PRO, EPI><<<nb, MV_WARPS * 32, 0, st>>>(w, w2 ? *w2 : w, in, nw, zz, out, make_pf(nb, nx1, nx2));
        P(name, (double)w.rows * w.K * 1.0625 * (w2 ? 2 : 1));
    }
    // T-column matvec on an already-normalized input (T == 1 falls back to the PRO 0 kernel: same arithmetic)
    template <int T, int EPI> void mvt(const QW& w, const float* in, int ldx, float* out, int ldy, const char* name,
                                       const QW* w2 = nullptr, const QW* nx1 = nullptr, const QW* nx2 = nullptr) {
        int nb = (w.rows + MV_WARPS - 1) / MV_WARPS;
        if (q8act && q8res) mvq_kernel<T, 0, EPI><<<nb, MV_WARPS * 32, q8_smem(T, w.K), st>>>(w, w2 ? *w2 : w, in, ldx, nullptr, out, ldy, make_pf(nb, nx1, nx2));
        else if (T == 1) mv_kernel<0, EPI><<<nb, MV_WARPS * 32, 0, st>>>(w, w2 ? *w2 : w, in, nullptr, nullptr, out, make_pf(nb, nx1, nx2));
        else if (EPI == 1 && T >= 3 && two_rows) {
            int nb2 = (w.rows + 2 * MV_WARPS - 1) / (2 * MV_WARPS);
            mvT2r_kernel<T><<<nb2, MV_WARPS * 32, 0, st>>>(w, in, ldx, out, ldy, make_pf(nb2, nx1, nx2));
        }
        else mvT_kernel<T, 0, EPI><<<nb, MV_WARPS * 32, 0, st>>>(w, w2 ? *w2 : w, in, ldx, nullptr, out, ldy, make_pf(nb, nx1, nx2));
        P(name, (double)w.rows * w.K * 1.0625 * (w2 ? 2 : 1));
    }
    // rmsnorm-fed matvec: T == 1 uses the fused PRO 1 prologue, T > 1 a separate norm kernel (bit-identical values)
    template <int T, int EPI> void mvn(const QW& w, const float* nw, float* out, int ldy, const char* name,
                                       const QW* w2 = nullptr, const QW* nx1 = nullptr, const QW* nx2 = nullptr) {
        if (T == 1 || q8act) {
            if (T == 1 && !q8act) { mv<1, EPI>(w, x, out, name, nw, nullptr, w2, nx1, nx2); return; }
            if (EPI != 2 && T >= r2t) {   // h36
                int nb = std::min(w.rows / (2 * MV_WARPS), gcap2 > 0 ? gcap2 : 336);
                mvq2_kernel<T, 1, (EPI == 2 ? 0 : EPI)><<<nb, MV_WARPS * 32, q8_smem(T, w.K), st>>>(w, x, D, nw, out, ldy, make_pf(nb, nx1, nx2));
                P(name, (double)w.rows * w.K * 1.0625);
                return;
            }
            int nb = std::min((w.rows + MV_WARPS - 1) / MV_WARPS, gcap > 0 ? gcap : (T == 1 ? (1 << 30) : T == 2 ? 1344 : 672));
            mvq_kernel<T, 1, EPI><<<nb, MV_WARPS * 32, q8_smem(T, w.K), st>>>(w, w2 ? *w2 : w, x, D, nw, out, ldy, make_pf(nb, nx1, nx2));
            P(name, (double)w.rows * w.K * 1.0625 * (w2 ? 2 : 1));
            return;
        }
        if (!fused_norm) {
            norm_rows_kernel<<<T, 256, 0, st>>>(x, nw, xs); P("norm_rows");
            mvt<T, EPI>(w, xs, D, out, ldy, name, w2, nx1, nx2);
            return;
        }
        int nb = (w.rows + MV_WARPS - 1) / MV_WARPS;
        mvT_kernel<T, 1, EPI><<<nb, MV_WARPS * 32, T * D * sizeof(float), st>>>(w, w2 ? *w2 : w, x, D, nw, out, ldy, make_pf(nb, nx1, nx2));
        P(name, (double)w.rows * w.K * 1.0625 * (w2 ? 2 : 1));
    }
    // h36: residual int8 matvec (input already quantized in global memory, y += W q) into x
    template <int T> void mvres(const QW& w, const int8_t* qin, const QW* nx1, const QW* nx2) {
        if (T >= r2t) {
            const int nb = D / (2 * MV_WARPS);
            mvq2_kernel<T, 2, 1><<<nb, MV_WARPS * 32, 0, st>>>(w, reinterpret_cast<const float*>(qin), 0, nullptr, x, D, make_pf(nb, nx1, nx2));
        } else {
            const int nb = D / MV_WARPS;
            mvq_kernel<T, 2, 1><<<nb, MV_WARPS * 32, 0, st>>>(w, w, reinterpret_cast<const float*>(qin), 0, nullptr, x, D, make_pf(nb, nx1, nx2));
        }
    }
    // enqueue one forward step over positions ctl[0] .. ctl[0]+T-1
    template <int T>
    void forward(bool want_logits, bool feed_next) {
        P("start");
        embed_kernel<<<T, 1024, 0, st>>>(m.tok_embd, d_toks, d_ctl, x); P("embed");
        for (int il = 0; il < NL; il++) {
            const Layer& L = m.layers[il];
            if (L.recr) {
                int r = recr_idx[il];
                mvn<T, 0>(L.in_proj, L.attn_norm, proj, GPROJ, "mv_gdn_in", nullptr, &L.ssm_out);
                if (gdn_cluster)
                    gdn_cluster_kernel<T><<<HV * GDN_CL, 128, 0, st>>>(proj, conv_state + (size_t)r * CONVD * RINGN, L.conv_w,
                                                       L.dt_bias, L.ssm_a, L.ssm_norm, d_ctl, ssm_state + (size_t)r * HV * DK * DV,
                                                       pend + (size_t)r * TMAX * HV * PEND, o, q8o ? qo : nullptr);
                else
                gdn_step_kernel<T><<<HV, 512, 0, st>>>(proj, conv_state + (size_t)r * CONVD * RINGN, L.conv_w, L.dt_bias, L.ssm_a,
                                                       L.ssm_norm, d_ctl, ssm_state + (size_t)r * HV * DK * DV,
                                                       pend + (size_t)r * TMAX * HV * PEND, o);
                P("gdn_step", 2.0 * HV * DK * DV * 4);
                if (q8o && gdn_cluster) {
                    mvres<T>(L.ssm_out, qo, &L.ffn_gate, &L.ffn_up);
                    P("mv_gdn_out", (double)D * HV * DV * 1.0625);
                } else
                mvt<T, 1>(L.ssm_out, o, HV * DV, x, D, "mv_gdn_out", nullptr, &L.ffn_gate, &L.ffn_up);
            } else {
                int a = attn_idx[il];
                float* kc = kcache + (size_t)a * NKV * MAXT * HD;
                float* vc = vcache + (size_t)a * NKV * MAXT * HD;
                mvn<T, 0>(L.wqkv, L.attn_norm, proj, APROJ, "mv_att_qkv", nullptr, &L.wo);
                attn_prep_kernel<T><<<dim3(NH + 2 * NKV, T), HD, 0, st>>>(proj, L.q_norm, L.k_norm, d_ctl, qr, kc, vc); P("attn_prep");
                attn_split_kernel<T><<<dim3(NH, ATT_SPLIT, T), 128, 0, st>>>(qr, kc, vc, d_ctl, part_m, part_l, part_acc); P("attn_split");
                attn_combine_kernel<<<dim3(NH, T), HD, 0, st>>>(part_m, part_l, part_acc, proj, att, q8o ? qatt : nullptr); P("attn_combine");
                if (q8o) {
                    mvres<T>(L.wo, qatt, &L.ffn_gate, &L.ffn_up);
                    P("mv_att_o", (double)D * NH * HD * 1.0625);
                } else
                mvt<T, 1>(L.wo, att, NH * HD, x, D, "mv_att_o", nullptr, &L.ffn_gate, &L.ffn_up);
            }
            const QW* nx = il + 1 < NL ? (m.layers[il + 1].recr ? &m.layers[il + 1].in_proj : &m.layers[il + 1].wqkv)
                                       : (want_logits ? &m.output : nullptr);
            if (q8ff) {
                mvq_gu_kernel<T><<<FF / 16, MV_WARPS * 32, q8_smem(T, D), st>>>(L.ffn_gate, L.ffn_up, x, L.post_norm, qff,
                                                                              make_pf(FF / 16, &L.ffn_down, nullptr));
                P("mv_ffn_gateup_swiglu", (double)FF * D * 1.0625 * 2);
                mvres<T>(L.ffn_down, qff, nx, nullptr);
                P("mv_ffn_down", (double)D * FF * 1.0625);
            } else {
            mvn<T, 2>(L.ffn_gate, L.post_norm, ff, FF, "mv_ffn_gateup_swiglu", &L.ffn_up, &L.ffn_down);
            mvt<T, 1>(L.ffn_down, ff, FF, x, D, "mv_ffn_down", nullptr, nx);
            }
        }
        if (want_logits) {
            mvn<T, 0>(m.output, m.output_norm, logits, VOCAB, "mv_head");
            argmax_stage1<<<dim3(AM_BLOCKS, T), 1024, 0, st>>>(logits, VOCAB, am_v, am_i); P("argmax");
            argmax_stage2<<<T, 32, 0, st>>>(am_v, am_i, AM_BLOCKS, d_out, feed_next ? d_toks : (int*)nullptr, d_ctl); P("argmax");
        }
        CK(cudaGetLastError());
    }
    // graph kind k: 0 = T1 no logits, 1 = T1 logits, 2 = T1 logits + feed, 3..5 = T2..T4 logits
    void launch_forward(int k, bool allow_graph) {
        if (allow_graph && use_graph && !prof) { CK(cudaGraphLaunch(gexec[k], st)); return; }
        switch (k) {
            case 0: forward<1>(false, false); break;
            case 1: forward<1>(true, false); break;
            case 2: forward<1>(true, true); break;
            case 3: forward<2>(true, false); break;
            case 4: forward<3>(true, false); break;
            default: forward<4>(true, false); break;
        }
    }
    // upload the request's tokens (positions 0..n-1)
    void set_tokens(const std::vector<int>& t) {
        CK(cudaMemcpyAsync(d_toks, t.data(), t.size() * sizeof(int), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));   // t is pageable host memory owned by the caller
    }
    // enqueue the single-token step at position `pos` (no host sync); with logits, the argmax lands in h_out[pos].
    // Assumes the previous step (if any) was a single-token step (it committed its state: nrep = 0).
    void step_async(int pos, bool want_logits, bool feed_next) {
        CK(cudaMemcpyAsync(d_ctl, &h_ctl[2 * pos], 2 * sizeof(int), cudaMemcpyHostToDevice, st));
        launch_forward(want_logits ? (feed_next ? 2 : 1) : 0, true);
        if (want_logits) CK(cudaMemcpyAsync(&h_out[pos], d_out, sizeof(int), cudaMemcpyDeviceToHost, st));
    }
    // synchronous step; returns argmax if want_logits else -1
    int step(int pos, bool want_logits, bool feed_next) {
        step_async(pos, want_logits, feed_next);
        if (!want_logits) return -1;
        CK(cudaStreamSynchronize(st));
        return h_out[pos];
    }
    // synchronous verification step over T = 1 + ndraft positions starting at pos with the given tokens;
    // nrep = number of accepted tokens of the previous step if it had T > 1, else 0. Argmax of column t -> res[t].
    void spec_step(int pos, int nrep, const int* toks, int T, int* res) {
        h_spec[0] = pos; h_spec[1] = nrep;
        for (int t = 0; t < T; t++) h_spec[2 + t] = toks[t];
        CK(cudaMemcpyAsync(d_ctl, h_spec, 2 * sizeof(int), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_toks + pos, h_spec + 2, T * sizeof(int), cudaMemcpyHostToDevice, st));
        launch_forward(T == 1 ? 1 : T + 1, true);
        CK(cudaMemcpyAsync(h_out, d_out, T * sizeof(int), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int t = 0; t < T; t++) res[t] = h_out[t];
    }
};

// n-gram draft: find the most recent earlier occurrence of the last N tokens (N = 3, 2, 1) and propose the tokens
// that followed it: up to depth_n[N] tokens (longer matches are more reliable), never more than maxd.
static int ngram_draft(const std::vector<int>& h, int maxd_all, const int* depth_n, int* out) {
    const int L = (int)h.size();
    if (maxd_all <= 0) return 0;
    for (int N = 3; N >= 1; N--) {
        if (L <= N) continue;
        const int maxd = std::min(maxd_all, depth_n[N]);
        if (maxd <= 0) continue;
        for (int j = L - N - 1; j >= 0; j--) {
            bool eq = true;
            for (int k = 0; k < N; k++) if (h[j + k] != h[L - N + k]) { eq = false; break; }
            if (!eq) continue;
            int n = 0;
            while (n < maxd && j + N + n < L) { out[n] = h[j + N + n]; n++; }
            if (n > 0) return n;
        }
    }
    return 0;
}

// ----------------------------------------------------------------------------------------------------------------
// Protocol
// ----------------------------------------------------------------------------------------------------------------
// h28 fallback draft (1 token) for steps where no n-gram matches: a T=2 step costs only ~3% more than T=1, so any
// guess accepted more than ~3% of the time pays. Gapped contexts first, then the most frequent generated token.
// Mirrors tools/fallsim.py (s3+s+m).
static int fallback_draft(const std::vector<int>& h, int mode_tok, int* out) {
    const int L = (int)h.size();
    if (L >= 4) {   // (h[L-3], h[L-2]) seen earlier at j -> h[j+3]
        const int a = h[L - 3], b = h[L - 2];
        for (int j = L - 4; j >= 0; j--)
            if (h[j] == a && h[j + 1] == b && j + 3 <= L - 2) { out[0] = h[j + 3]; return 1; }
    }
    if (L >= 3) {   // h[L-2] seen earlier at j -> h[j+2]
        const int a = h[L - 2];
        for (int j = L - 3; j >= 0; j--)
            if (h[j] == a && j + 2 <= L - 2) { out[0] = h[j + 2]; return 1; }
    }
    if (mode_tok >= 0) { out[0] = mode_tok; return 1; }
    return 0;
}

static void emit(const std::string& s) { fputs(s.c_str(), stdout); fputc('\n', stdout); fflush(stdout); }

static bool read_tokens(const JVal* a, std::vector<int>& out, std::string& err) {
    if (!a || a->kind != JVal::ARR) { err = "missing tokens"; return false; }
    for (const JVal& v : a->arr) {
        if (v.kind != JVal::NUM) { err = "bad token"; return false; }
        double t = v.num;
        if (t < 0 || t >= VOCAB || t != std::floor(t)) { err = "token out of range"; return false; }
        out.push_back((int)t);
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: evo-engine <model.gguf>\n"); return 2; }
    CK(cudaSetDevice(0));
    Engine E;
    load_model(argv[1], E.m);
    E.alloc();
    // warm-up
    // warm-up: run every graph once (lazy module loading, clocks), then clear the state
    {
        E.reset();
        E.set_tokens(std::vector<int>(8, 0));
        int res[TMAX], tk[TMAX] = {0, 0, 0, 0};
        E.step(0, false, false); E.step(1, true, false); E.step(2, true, true);
        for (int T = 2; T <= TMAX; T++) E.spec_step(3, 0, tk, T, res);
        E.reset();
        CK(cudaStreamSynchronize(E.st));
    }
    if (getenv("EVO_STEPBENCH")) {
        // cost of one synchronous verification step per T at position ~300
        std::vector<int> t(400); for (int i = 0; i < 400; i++) t[i] = 1000 + (i * 7919) % 50000;
        E.reset(); E.set_tokens(t);
        for (int i = 0; i < 300; i++) E.step_async(i, false, false);
        CK(cudaStreamSynchronize(E.st));
        int res[TMAX];
        for (int T = 1; T <= TMAX; T++) {
            const int R = 30;
            for (int r = 0; r < 3; r++) E.spec_step(300, 0, &t[300], T, res);
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < R; r++) E.spec_step(300, 0, &t[300], T, res);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / R;
            fprintf(stderr, "spec_step T=%d: %.3f ms\n", T, ms);
        }
        if (getenv("EVO_PROF")) {
            for (int T = 2; T <= TMAX; T += 2) {
                E.prof = true; E.prof_acc.clear(); E.prof_cnt.clear();
                for (int r = 0; r < 10; r++) { E.spec_step(300, 0, &t[300], T, res); E.prof_collect(); }
                E.prof = false;
                fprintf(stderr, "--- T=%d profile (ms/step)\n", T);
                for (auto& kv : E.prof_acc) fprintf(stderr, "%-24s %9.4f\n", kv.first.c_str(), kv.second.first / 10);
            }
        }
        return 0;
    }
    if (getenv("EVO_SPECTEST")) {
        // losslessness test: teacher-forced argmax via T=1 steps vs via T-column verification steps
        std::vector<int> t(300); for (int i = 0; i < 300; i++) t[i] = 1000 + (i * 7919) % 50000;
        for (int i = 150; i < 300; i++) t[i] = t[i - 37];   // some repetition
        const int n = (int)t.size();
        E.reset(); E.set_tokens(t);
        std::vector<int> ref(n);
        for (int i = 0; i < n; i++) E.step_async(i, true, false);
        CK(cudaStreamSynchronize(E.st));
        for (int i = 0; i < n; i++) ref[i] = E.h_out[i];
        for (int T = 1; T <= TMAX; T++) {
            E.reset();
            int mism = 0, nrep = 0, res[TMAX];
            for (int p = 0; p < n; ) {
                int tt = std::min(T, n - p);
                E.spec_step(p, nrep, &t[p], tt, res);
                for (int k = 0; k < tt; k++) mism += res[k] != ref[p + k];
                // also exercise rollback: accept only part of the columns on some steps
                int acc = (p % 3 == 0) ? std::max(1, tt - 1) : tt;
                nrep = tt > 1 ? acc : 0; p += acc;
            }
            fprintf(stderr, "spectest T=%d: %d mismatches over %d positions\n", T, mism, n);
        }
        return 0;
    }
    CK(cudaStreamSynchronize(E.st));
    if (getenv("EVO_BENCH")) {
        // matvec microbenchmark: each family run back to back over all layers (distinct weights, no L2 reuse)
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        auto bench = [&](const char* name, auto fn, int ncalls, double bytes_per_call) {
            for (int rep = 0; rep < 2; rep++) fn();   // warm
            const int R = 10;
            CK(cudaEventRecord(a, E.st));
            for (int rep = 0; rep < R; rep++) fn();
            CK(cudaEventRecord(b, E.st)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b));
            double us = ms * 1000.0 / (R * ncalls);
            double ideal = bytes_per_call / 916.7e9 * 1e6;
            fprintf(stderr, "%-22s %8.2f us/call  ideal %8.2f  overhead %6.2f us  %6.1f GB/s\n", name, us, ideal, us - ideal, bytes_per_call / (us * 1e-6) / 1e9);
        };
        std::vector<int> gl, al;
        for (int il = 0; il < NL; il++) (is_recurrent(il) ? gl : al).push_back(il);
        bench("gdn_in (12352x4096)", [&] { for (int il : gl) E.mv<1, 0>(E.m.layers[il].in_proj, E.x, E.proj, "", E.m.layers[il].attn_norm); }, 24, 12352.0 * 4096 * 1.0625);
        bench("gdn_out (4096x4096)", [&] { for (int il : gl) E.mv<0, 1>(E.m.layers[il].ssm_out, E.o, E.x, ""); }, 24, 4096.0 * 4096 * 1.0625);
        bench("att_o (4096x4096) p0", [&] { for (int il : al) E.mv<0, 1>(E.m.layers[il].wo, E.att, E.x, ""); }, 8, 4096.0 * 4096 * 1.0625);
        bench("gateup (2x12288x4096)", [&] { for (int il = 0; il < NL; il++) E.mv<1, 2>(E.m.layers[il].ffn_gate, E.x, E.ff, "", E.m.layers[il].post_norm, nullptr, &E.m.layers[il].ffn_up); }, 32, 2 * 12288.0 * 4096 * 1.0625);
        bench("down (4096x12288)", [&] { for (int il = 0; il < NL; il++) E.mv<0, 1>(E.m.layers[il].ffn_down, E.ff, E.x, ""); }, 32, 4096.0 * 12288 * 1.0625);
        bench("head (248320x4096)", [&] { E.mv<1, 0>(E.m.output, E.x, E.logits, "", E.m.output_norm); }, 1, 248320.0 * 4096 * 1.0625);
        return 0;
    }
    if (getenv("EVO_PROF")) {
        // profile decode steps at positions 300.. after a synthetic 300-token prefix, print a table to stderr
        std::vector<int> t(400); for (int i = 0; i < 400; i++) t[i] = 1000 + (i * 7919) % 50000;
        E.reset(); E.set_tokens(t);
        for (int i = 0; i < 300; i++) E.step(i, false, false);
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        const int NS = 50;
        CK(cudaEventRecord(a, E.st));
        for (int i = 300; i < 300 + NS; i++) E.step(i, true, false);
        CK(cudaEventRecord(b, E.st)); CK(cudaEventSynchronize(b));
        float tot; CK(cudaEventElapsedTime(&tot, a, b));
        fprintf(stderr, "unprofiled: %.3f ms/step (%.1f tok/s)\n", tot / NS, 1000.0 * NS / tot);
        E.prof = true;
        for (int i = 300; i < 300 + NS; i++) { E.step(i, true, false); E.prof_collect(); }
        double sum = 0; for (auto& kv : E.prof_acc) sum += kv.second.first;
        fprintf(stderr, "%-24s %6s %9s %7s %8s\n", "kernel", "calls", "ms/step", "share", "GB/s");
        for (auto& kv : E.prof_acc) {
            double ms = kv.second.first / NS, gbs = kv.second.second > 0 ? kv.second.second / (kv.second.first * 1e-3) / 1e9 : 0;
            fprintf(stderr, "%-24s %6d %9.4f %6.1f%% %8.1f\n", kv.first.c_str(), E.prof_cnt[kv.first] / NS, ms, 100 * kv.second.first / sum, gbs);
        }
        fprintf(stderr, "profiled total %.3f ms/step\n", sum / NS);
        return 0;
    }
    emit("{\"ready\": true, \"engine\": \"evo-engine v0\"}");

    const bool spec_on = getenv("EVO_NOSPEC") == nullptr;
    // draft depth per match length N (index N); EVO_DEPTH="d1,d2,d3" overrides (default 1,2,2: specsim x1.083)
    int spec_depth[4] = {0, 3, 3, 3};   // h37: retuned for the h36 step costs (devtest 3,3,3 124.65 > 3,2,3 124.40 > 2,2,3 123.61)
    if (getenv("EVO_DEPTH")) sscanf(getenv("EVO_DEPTH"), "%d,%d,%d", &spec_depth[1], &spec_depth[2], &spec_depth[3]);
    for (int k = 1; k <= 3; k++) spec_depth[k] = std::max(0, std::min(TMAX - 1, spec_depth[k]));
    const int spec_dmax = TMAX - 1;
    const bool spec_fb = getenv("EVO_NOFB") == nullptr;   // h28 fallback drafts
    const bool spec_jac = getenv("EVO_NOJAC") == nullptr;   // h29 Jacobi reuse
    const bool spec_pool = getenv("EVO_NOPOOL") == nullptr;   // h32 lookahead pool
    const bool pool_all = getenv("EVO_POOLALL") != nullptr, pool_ext = getenv("EVO_NOPOOLEXT") == nullptr;   // h33 (all: null, off; ext: on)
    const bool fbstat = getenv("EVO_FBSTAT") != nullptr;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        std::string id = "null";
        try {
            JVal req = JParser(line).parse();
            const JVal* idv = req.get("id");
            if (idv) id = idv->raw;
            const JVal* opv = req.get("op");
            std::string op = opv && opv->kind == JVal::STR ? opv->str : "";
            if (op == "exit") { CK(cudaDeviceSynchronize()); return 0; }
            std::vector<int> toks; std::string err;
            if (op != "generate" && op != "score") { emit("{\"id\":" + id + ",\"error\":\"unknown op\"}"); continue; }
            if (!read_tokens(req.get("tokens"), toks, err)) { emit("{\"id\":" + id + ",\"error\":\"" + err + "\"}"); continue; }
            if (toks.empty()) { emit("{\"id\":" + id + ",\"error\":\"empty tokens\"}"); continue; }
            if (op == "generate") {
                const JVal* nv = req.get("n");
                long n = nv && nv->kind == JVal::NUM ? (long)nv->num : -1;
                if (n < 0) { emit("{\"id\":" + id + ",\"error\":\"bad n\"}"); continue; }
                if ((long)toks.size() + n > MAXT) { emit("{\"id\":" + id + ",\"error\":\"request exceeds 2048 tokens\"}"); continue; }
                E.reset();
                E.set_tokens(toks);
                int P = (int)toks.size();
                for (int i = 0; i < P - 1; i++) E.step_async(i, false, false);
                if (!spec_on) {
                    // pipelined single-token decode: up to DEPTH steps enqueued, argmax fed to the next step on device
                    const long DEPTH = 2;
                    long enq = 0, done = 0;
                    while (done < n) {
                        while (enq < n && enq - done < DEPTH) {
                            E.step_async(P - 1 + (int)enq, true, true);
                            CK(cudaEventRecord(E.ring_ev[enq % Engine::RING], E.st));
                            enq++;
                        }
                        CK(cudaEventSynchronize(E.ring_ev[done % Engine::RING]));
                        emit("{\"id\":" + id + ",\"tok\":[" + std::to_string(E.h_out[P - 1 + done]) + "]}");
                        done++;
                    }
                } else {
                    // self-speculative decode: n-gram drafts verified in one T-column step; emits the accepted prefix
                    std::vector<int> hist(toks);
                    std::unordered_map<int, int> gcount; int mode_tok = -1, mode_cnt = 0;   // h28: generated-token mode
                    if (spec_fb) gcount.reserve(1024);
                    int p = P - 1, nrep = 0;
                    long done = 0;
                    int buf[TMAX], res[TMAX];
                    int jac = -1;   // h29: argmax after the rejected draft token of the previous step (-1: none)
                    std::unordered_map<int, int> pool;   // h32: rejected draft token -> model argmax after it
                    long st_[14] = {};   // EVO_FBSTAT (n, accepted): ngram, fallback, jac used, jac shadow behind ngram, jac shadow behind fallback
                    while (done < n) {
                        long maxd = std::min(std::min((long)spec_dmax, n - done - 1), (long)(MAXT - 2 - p));
                        buf[0] = hist[p];
                        int nd = ngram_draft(hist, (int)std::max(0L, maxd), spec_depth, buf + 1);
                        const bool had_ng = nd > 0; bool used_jac = false;
                        int pool_tok = -1;
                        if (nd == 0 && (spec_pool || fbstat)) { auto it = pool.find(hist[p]); if (it != pool.end()) pool_tok = it->second; }
                        if (nd == 0 && spec_pool && pool_tok >= 0 && maxd >= 1) {
                            buf[1] = pool_tok; nd = 1;
                            if (pool_ext && maxd >= 2) {   // h33b: one more token behind a pool draft
                                auto it2 = pool.find(pool_tok);
                                if (it2 != pool.end()) { buf[2] = it2->second; nd = 2; }
                                else {
                                    hist.push_back(pool_tok);
                                    int e[TMAX];
                                    if (ngram_draft(hist, 1, spec_depth, e) > 0) { buf[2] = e[0]; nd = 2; }
                                    hist.pop_back();
                                }
                            }
                        }
                        if (nd == 0 && spec_jac && jac >= 0 && maxd >= 1) { buf[1] = jac; nd = 1; used_jac = true; }
                        if (nd == 0 && spec_fb && maxd >= 1) nd = fallback_draft(hist, mode_tok, buf + 1);
                        int T = 1 + nd;
                        E.spec_step(p, nrep, buf, T, res);
                        int acc = 1;
                        while (acc < T && buf[acc] == res[acc - 1]) acc++;
                        if (fbstat) {
                            const int src = had_ng ? 0 : (used_jac ? 4 : 2);
                            if (T > 1) { st_[src]++; st_[src + 1] += acc > 1; }
                            if (jac >= 0 && !used_jac) { const int k = had_ng ? 6 : 8; st_[k]++; st_[k + 1] += res[0] == jac; }
                            if (pool_tok >= 0) { st_[10]++; st_[11] += res[0] == pool_tok; if (jac >= 0) { st_[12]++; st_[13] += res[0] == jac; } }
                        }
                        if (acc < T) {
                            pool[buf[acc]] = res[acc];
                            if (pool_all) for (int c = acc + 1; c < T; c++) pool[buf[c]] = res[c];   // h33a
                        }
                        jac = acc < T ? res[acc] : -1;
                        int ne = (int)std::min<long>(acc, n - done);
                        std::string line = "{\"id\":" + id + ",\"tok\":[";
                        for (int k = 0; k < ne; k++) {
                            if (k) line += ",";
                            line += std::to_string(res[k]); hist.push_back(res[k]);
                            if (spec_fb) { const int c = ++gcount[res[k]]; if (c > mode_cnt) { mode_cnt = c; mode_tok = res[k]; } }
                        }
                        line += "]}";
                        emit(line);
                        done += ne; p += acc; nrep = T > 1 ? acc : 0;
                    }
                    if (fbstat) fprintf(stderr, "FBSTAT ngram %ld/%ld fb %ld/%ld jac_used %ld/%ld jac_shadow(ng) %ld/%ld jac_shadow(fb) %ld/%ld\n",
                                        st_[1], st_[0], st_[3], st_[2], st_[5], st_[4], st_[7], st_[6], st_[9], st_[8]);
                    if (fbstat) fprintf(stderr, "POOLSTAT pool %ld/%ld jac_same_steps %ld/%ld\n", st_[11], st_[10], st_[13], st_[12]);
                }
                CK(cudaStreamSynchronize(E.st));
                emit("{\"id\":" + id + ",\"done\":true}");
            } else {
                if ((long)toks.size() > MAXT) { emit("{\"id\":" + id + ",\"error\":\"request exceeds 2048 tokens\"}"); continue; }
                E.reset();
                E.set_tokens(toks);
                std::string out = "{\"id\":" + id + ",\"argmax\":[";
                for (size_t i = 0; i < toks.size(); i++) E.step_async((int)i, true, false);
                CK(cudaStreamSynchronize(E.st));
                for (size_t i = 0; i < toks.size(); i++) {
                    if (i) out += ",";
                    out += std::to_string(E.h_out[i]);
                }
                out += "]}";
                emit(out);
            }
        } catch (const std::exception& ex) {
            emit("{\"id\":" + id + ",\"error\":\"bad request\"}");
            fprintf(stderr, "request error: %s\n", ex.what());
        }
    }
    return 0;
}
