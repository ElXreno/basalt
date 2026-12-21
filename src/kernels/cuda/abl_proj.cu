#include "basalt/kernels/abl_proj.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace basalt::kernels {
namespace {

constexpr int kMaxK = 8;
constexpr int kMaxDev = 16;
constexpr int kMaxLayers = 256;
constexpr int kMaxSlots = kMaxLayers * 2;
constexpr int kVec4MaxChunks = 8;

bool g_on = false;
bool g_per_site = false;
int g_E = 0, g_kmax = 0;
int g_nl = 0;
int g_k[kMaxSlots] = {};
float g_s[kMaxSlots] = {};
float* g_q[kMaxDev] = {};
float* g_m[kMaxDev] = {};

template<typename T>
__device__ __forceinline__ float load_f32(const T* p, int i);

template<>
__device__ __forceinline__ float load_f32<float>(const float* p, int i) {
    return p[i];
}

template<>
__device__ __forceinline__ float load_f32<uint16_t>(const uint16_t* p, int i) {
    __nv_bfloat16 b;
    unsigned short raw = p[i];
    memcpy(&b, &raw, sizeof(b));
    return __bfloat162float(b);
}

template<typename T>
__device__ __forceinline__ void store_f32(T* p, int i, float v);

template<>
__device__ __forceinline__ void store_f32<float>(float* p, int i, float v) {
    p[i] = v;
}

template<>
__device__ __forceinline__ void store_f32<uint16_t>(uint16_t* p, int i, float v) {
    __nv_bfloat16 b = __float2bfloat16(v);
    unsigned short raw;
    memcpy(&raw, &b, sizeof(raw));
    p[i] = raw;
}

__global__ __launch_bounds__(256) void abl_proj_f32_k1_vec4_kernel(float* y, int ld, int E4,
                                                                   const float* __restrict__ Q, float s) {
    pdl_launch_dependents();
    pdl_wait();
    const int tid = threadIdx.x;
    float4* row4 = reinterpret_cast<float4*>(y + (size_t) blockIdx.x * (size_t) ld);
    const float4* q4 = reinterpret_cast<const float4*>(Q);
    float4 qv[kVec4MaxChunks];
    float4 vv[kVec4MaxChunks];
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < kVec4MaxChunks; ++j) {
        const int idx = tid + j * 256;
        if (idx < E4) {
            qv[j] = __ldg(q4 + idx);
            vv[j] = row4[idx];
            dot = fmaf(vv[j].x, qv[j].x,
                       fmaf(vv[j].y, qv[j].y, fmaf(vv[j].z, qv[j].z, fmaf(vv[j].w, qv[j].w, dot))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    __shared__ float red[8];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) red[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float b = lane < 8 ? red[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) b += __shfl_xor_sync(0xffffffffu, b, o);
        if (lane == 0) red[0] = b * s;
    }
    __syncthreads();
    const float t = red[0];
#pragma unroll
    for (int j = 0; j < kVec4MaxChunks; ++j) {
        const int idx = tid + j * 256;
        if (idx < E4) {
            vv[j].x = fmaf(-t, qv[j].x, vv[j].x);
            vv[j].y = fmaf(-t, qv[j].y, vv[j].y);
            vv[j].z = fmaf(-t, qv[j].z, vv[j].z);
            vv[j].w = fmaf(-t, qv[j].w, vv[j].w);
            row4[idx] = vv[j];
        }
    }
}

template<typename T, bool UsePdl>
__global__ void abl_proj_kernel(T* y, int ld, int E, const float* __restrict__ Q, int kmax, int kl, float s,
                                const float* __restrict__ M) {
    if constexpr (UsePdl) {
        pdl_launch_dependents();
        pdl_wait();
    }
    T* row = y + (size_t) blockIdx.x * (size_t) ld;
    float acc[kMaxK];
#pragma unroll
    for (int j = 0; j < kMaxK; ++j) acc[j] = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = load_f32(row, i);
#pragma unroll
        for (int j = 0; j < kMaxK; ++j)
            if (j < kl) acc[j] = fmaf(v, Q[(size_t) i * kmax + j], acc[j]);
    }
    __shared__ float red[kMaxK][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
#pragma unroll
    for (int j = 0; j < kMaxK; ++j) {
        float a = acc[j];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) red[j][warp] = a;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int j = 0; j < kMaxK; ++j) {
            float a = lane < nw ? red[j][lane] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) red[j][0] = M ? a : a * s;
        }
    }
    __syncthreads();
    float t[kMaxK];
    if (M) {
#pragma unroll
        for (int j = 0; j < kMaxK; ++j) {
            float d = 0.0f;
            for (int q = 0; q < kl; ++q) d += M[j * kmax + q] * red[q][0];
            t[j] = j < kl ? d : 0.0f;
        }
    } else {
#pragma unroll
        for (int j = 0; j < kMaxK; ++j) t[j] = j < kl ? red[j][0] : 0.0f;
    }
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < kMaxK; ++j)
            if (j < kl) d = fmaf(t[j], Q[(size_t) i * kmax + j], d);
        store_f32(row, i, load_f32(row, i) - d);
    }
}

struct StTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

bool parse_st_tensor(const core::Json& node, uint64_t data_bytes, StTensor& out) {
    if (!node.is_object()) return false;
    const core::Json* dt = node.get("dtype");
    const core::Json* sh = node.get("shape");
    const core::Json* off = node.get("data_offsets");
    if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array() || off->items.size() != 2)
        return false;
    out.dtype = dt->s;
    out.shape.clear();
    for (const core::Json& x : sh->items) out.shape.push_back(x.i64());
    out.off0 = off->items[0].u64();
    out.off1 = off->items[1].u64();
    return out.off0 <= out.off1 && out.off1 <= data_bytes;
}

bool read_st_floats(std::ifstream& f, uint64_t data_base, const StTensor& t, size_t count, std::vector<float>& out) {
    out.resize(count);
    f.seekg((std::streamoff) (data_base + t.off0), std::ios::beg);
    if (t.dtype == "F32") {
        if (t.off1 - t.off0 != count * 4) return false;
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) (count * 4));
        return (bool) f;
    }
    if (t.dtype == "BF16") {
        if (t.off1 - t.off0 != count * 2) return false;
        std::vector<uint16_t> raw(count);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) (count * 2));
        if (!f) return false;
        for (size_t i = 0; i < count; ++i) {
            uint32_t u = (uint32_t) raw[i] << 16;
            std::memcpy(&out[i], &u, sizeof(float));
        }
        return true;
    }
    return false;
}

bool parse_v_writer_key(const std::string& key, int& layer, int& site) {
    constexpr const char* kPre = "V.layers.";
    if (key.compare(0, 9, kPre) != 0) return false;
    size_t i = 9;
    int l = 0;
    while (i < key.size() && key[i] >= '0' && key[i] <= '9') l = l * 10 + (key[i++] - '0');
    if (i == 9 || l >= kMaxLayers) return false;
    if (key.compare(i, key.size() - i, ".attn.V") == 0) {
        layer = l;
        site = 0;
        return true;
    }
    if (key.compare(i, key.size() - i, ".mlp.V") == 0) {
        layer = l;
        site = 1;
        return true;
    }
    return false;
}

bool parse_b_block_key(const std::string& key, int& block) {
    if (key.size() < 3 || key[0] != 'B' || key[1] != '.') return false;
    int b = 0;
    for (size_t i = 2; i < key.size(); ++i) {
        if (key[i] < '0' || key[i] > '9') return false;
        b = b * 10 + (key[i] - '0');
        if (b >= kMaxLayers) return false;
    }
    block = b;
    return true;
}

bool load_safetensors(std::ifstream& f, uint64_t file_bytes, int n_embd, float scale, std::vector<float>& q,
                      std::vector<float>& out_m, int& out_nl, int& out_kmax, bool& out_per_site,
                      int (&out_k)[kMaxSlots], float (&out_s)[kMaxSlots], std::string& err) {
    if (file_bytes < 16) return false;
    f.seekg(0, std::ios::beg);
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len < 2 || hdr_len > 64u * 1024u * 1024u || 8u + hdr_len > file_bytes) return false;
    std::string hdr_text((size_t) hdr_len, '\0');
    f.read(hdr_text.data(), (std::streamsize) hdr_len);
    if (!f || hdr_text[0] != '{') return false;
    core::Json root;
    std::string jerr;
    if (!core::parse_json(hdr_text.data(), hdr_text.size(), root, jerr) || !root.is_object()) {
        err = "--abl-proj: safetensors header parse failed: " + jerr;
        return false;
    }
    const uint64_t data_base = 8u + hdr_len;
    const uint64_t data_bytes = file_bytes - data_base;

    struct WriterRec {
        int layer = 0;
        int site = 0;
        int kl = 0;
        StTensor v;
        bool has_s = false;
        StTensor s;
    };
    std::vector<WriterRec> writers;
    int max_l = -1, kmax = 0;
    for (const auto& [name, node] : root.members) {
        int l = 0, site = 0;
        if (!parse_v_writer_key(name, l, site)) continue;
        StTensor tv;
        if (!parse_st_tensor(node, data_bytes, tv)) {
            err = "--abl-proj: bad tensor metadata for " + name;
            return false;
        }
        int kl = 0;
        if (tv.shape.size() == 2 && tv.shape[0] == n_embd && tv.shape[1] >= 1 && tv.shape[1] <= kMaxK) {
            kl = (int) tv.shape[1];
        } else if (tv.shape.size() == 1 && tv.shape[0] == n_embd) {
            kl = 1;
        } else {
            err = "--abl-proj: shape mismatch on " + name;
            return false;
        }
        WriterRec r;
        r.layer = l;
        r.site = site;
        r.kl = kl;
        r.v = std::move(tv);
        const std::string skey = name.substr(0, name.size() - 1) + "s";
        if (const core::Json* sn = root.get(skey)) {
            if (!parse_st_tensor(*sn, data_bytes, r.s)) {
                err = "--abl-proj: bad scale tensor " + skey;
                return false;
            }
            r.has_s = true;
        }
        max_l = std::max(max_l, l);
        kmax = std::max(kmax, kl);
        writers.push_back(std::move(r));
    }
    if (writers.empty()) {
        struct BlockRec {
            int block = 0;
            int kl = 0;
            StTensor b;
            bool has_s = false;
            StTensor s;
        };
        std::vector<BlockRec> blocks;
        for (const auto& [name, node] : root.members) {
            int blk = 0;
            if (!parse_b_block_key(name, blk)) continue;
            StTensor tb;
            if (!parse_st_tensor(node, data_bytes, tb)) {
                err = "--abl-proj: bad tensor metadata for " + name;
                return false;
            }
            int kl = 0;
            if (tb.shape.size() == 2 && tb.shape[0] == n_embd && tb.shape[1] >= 1 && tb.shape[1] <= kMaxK) {
                kl = (int) tb.shape[1];
            } else if (tb.shape.size() == 1 && tb.shape[0] == n_embd) {
                kl = 1;
            } else {
                err = "--abl-proj: shape mismatch on " + name;
                return false;
            }
            BlockRec r;
            r.block = blk;
            r.kl = kl;
            r.b = std::move(tb);
            const std::string skey = "s." + std::to_string(blk);
            if (const core::Json* sn = root.get(skey)) {
                if (!parse_st_tensor(*sn, data_bytes, r.s)) {
                    err = "--abl-proj: bad scale tensor " + skey;
                    return false;
                }
                r.has_s = true;
            }
            max_l = std::max(max_l, blk);
            kmax = std::max(kmax, kl);
            blocks.push_back(std::move(r));
        }
        if (blocks.empty()) {
            err = "--abl-proj: safetensors has no V.layers.<L>.<attn|mlp>.V or B.<block> tensors";
            return false;
        }
        const int nl = max_l + 1;
        q.assign((size_t) nl * (size_t) n_embd * (size_t) kmax, 0.0f);
        out_m.clear();
        std::fill(std::begin(out_k), std::end(out_k), 0);
        std::fill(std::begin(out_s), std::end(out_s), 0.0f);
        std::vector<float> tmp, sv;
        std::vector<std::vector<float>> per_blk_s((size_t) nl);
        bool need_m = false;
        for (const BlockRec& r : blocks) {
            if (!read_st_floats(f, data_base, r.b, (size_t) n_embd * (size_t) r.kl, tmp)) {
                err = "--abl-proj: short or unsupported B tensor at block " + std::to_string(r.block);
                return false;
            }
            std::vector<float> sb((size_t) r.kl, 1.0f);
            if (r.has_s) {
                size_t sc = 1;
                if (r.s.shape.size() == 1 && r.s.shape[0] == r.kl) sc = (size_t) r.kl;
                else if (!(r.s.shape.empty() || (r.s.shape.size() == 1 && r.s.shape[0] == 1))) {
                    err = "--abl-proj: bad scale shape at block " + std::to_string(r.block);
                    return false;
                }
                if (!read_st_floats(f, data_base, r.s, sc, sv)) {
                    err = "--abl-proj: bad scale tensor at block " + std::to_string(r.block);
                    return false;
                }
                for (int j = 0; j < r.kl; ++j) sb[(size_t) j] = sc == 1 ? sv[0] : sv[(size_t) j];
            }
            for (int j = 1; j < r.kl; ++j)
                if (sb[(size_t) j] != sb[0]) need_m = true;
            float* dst = q.data() + (size_t) r.block * (size_t) n_embd * (size_t) kmax;
            if (r.kl == kmax) {
                std::memcpy(dst, tmp.data(), (size_t) n_embd * (size_t) kmax * sizeof(float));
            } else {
                for (int i = 0; i < n_embd; ++i)
                    for (int j = 0; j < r.kl; ++j)
                        dst[(size_t) i * kmax + j] = tmp[(size_t) i * r.kl + j];
            }
            out_k[r.block * 2 + 0] = out_k[r.block * 2 + 1] = r.kl;
            out_s[r.block * 2 + 0] = out_s[r.block * 2 + 1] = sb[0] * scale;
            per_blk_s[(size_t) r.block] = std::move(sb);
        }
        if (need_m) {
            out_m.assign((size_t) nl * 2 * (size_t) kmax * (size_t) kmax, 0.0f);
            for (const BlockRec& r : blocks) {
                const auto& sb = per_blk_s[(size_t) r.block];
                for (int site = 0; site < 2; ++site) {
                    float* md = out_m.data() + (size_t) (r.block * 2 + site) * (size_t) kmax * (size_t) kmax;
                    for (int j = 0; j < r.kl; ++j) md[(size_t) j * kmax + j] = sb[(size_t) j] * scale;
                    out_s[r.block * 2 + site] = 1.0f;
                }
            }
        }
        out_nl = nl;
        out_kmax = kmax;
        out_per_site = false;
        return true;
    }
    const int nl = max_l + 1;
    q.assign((size_t) nl * 2 * (size_t) n_embd * (size_t) kmax, 0.0f);
    std::fill(std::begin(out_k), std::end(out_k), 0);
    std::fill(std::begin(out_s), std::end(out_s), 0.0f);
    std::vector<float> tmp, sv;
    for (const WriterRec& r : writers) {
        if (!read_st_floats(f, data_base, r.v, (size_t) n_embd * (size_t) r.kl, tmp)) {
            err = "--abl-proj: short or unsupported V tensor at layer " + std::to_string(r.layer);
            return false;
        }
        float sl = 1.0f;
        if (r.has_s) {
            if (!read_st_floats(f, data_base, r.s, 1, sv)) {
                err = "--abl-proj: bad scale tensor at layer " + std::to_string(r.layer);
                return false;
            }
            sl = sv[0];
        }
        const int slot = r.layer * 2 + r.site;
        float* dst = q.data() + (size_t) slot * (size_t) n_embd * (size_t) kmax;
        if (r.kl == kmax) {
            std::memcpy(dst, tmp.data(), (size_t) n_embd * (size_t) kmax * sizeof(float));
        } else {
            for (int i = 0; i < n_embd; ++i)
                for (int j = 0; j < r.kl; ++j)
                    dst[(size_t) i * kmax + j] = tmp[(size_t) i * r.kl + j];
        }
        out_k[slot] = r.kl;
        out_s[slot] = sl * scale;
    }
    out_nl = nl;
    out_kmax = kmax;
    out_per_site = true;
    return true;
}

}  // namespace

void abl_proj_clear() {
    int ndev = 0, cur = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
        cudaGetDevice(&cur);
        for (int d = 0; d < ndev && d < kMaxDev; ++d) {
            if (g_q[d] != nullptr || g_m[d] != nullptr) {
                cudaSetDevice(d);
                if (g_q[d] != nullptr) { cudaFree(g_q[d]); g_q[d] = nullptr; }
                if (g_m[d] != nullptr) { cudaFree(g_m[d]); g_m[d] = nullptr; }
            }
        }
        cudaSetDevice(cur);
    }
    g_on = false;
    g_per_site = false;
    g_E = 0;
    g_kmax = 0;
    g_nl = 0;
    std::fill(std::begin(g_k), std::end(g_k), 0);
    std::fill(std::begin(g_s), std::end(g_s), 0.0f);
}

bool abl_proj_load(const std::string& spec, int n_embd, std::string& summary, std::string& err) {
    std::string path = spec;
    float s = 1.0f;
    const size_t c = spec.rfind(':');
    if (c != std::string::npos && c + 1 < spec.size()) {
        char* end = nullptr;
        const float v = std::strtof(spec.c_str() + c + 1, &end);
        if (end != nullptr && *end == '\0' && std::isfinite(v)) {
            s = v;
            path = spec.substr(0, c);
        }
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "--abl-proj: cannot open " + path;
        return false;
    }
    const uint64_t file_bytes = (uint64_t) f.tellg();
    f.seekg(0, std::ios::beg);
    char magic[4] = {};
    f.read(magic, 4);
    int32_t E = 0, k = 0, nl = 0;
    bool per_site = false;
    bool is_st = false;
    std::vector<float> q, abl4_m;
    int new_k[kMaxSlots] = {};
    float new_s[kMaxSlots] = {};

    const bool is_abl = f && std::memcmp(magic, "ABL", 3) == 0 &&
                        (magic[3] == 'Q' || magic[3] == '2' || magic[3] == '3' || magic[3] == '4' || magic[3] == '5');
    if (is_abl) {
        f.read((char*) &E, 4);
        if (magic[3] == 'Q') {
            f.read((char*) &k, 4);
            if (!f || E != n_embd || k < 1 || k > kMaxK) {
                err = "--abl-proj: bad ABLQ header in " + path;
                return false;
            }
            q.resize((size_t) E * k);
            f.read((char*) q.data(), (std::streamsize) (q.size() * sizeof(float)));
            nl = 0;
            new_k[0] = new_k[1] = k;
            new_s[0] = new_s[1] = s;
        } else if (magic[3] == '2' || magic[3] == '3') {
            const bool v3 = magic[3] == '3';
            f.read((char*) &nl, 4);
            f.read((char*) &k, 4);
            if (!f || E != n_embd || k < 1 || k > kMaxK || nl < 1 || nl > kMaxLayers) {
                err = "--abl-proj: bad ABL2/ABL3 header in " + path;
                return false;
            }
            q.assign((size_t) nl * E * k, 0.0f);
            for (int l = 0; l < nl; ++l) {
                int32_t kl = 0;
                float sl = 0.0f, sl2 = 0.0f;
                f.read((char*) &kl, 4);
                f.read((char*) &sl, 4);
                if (v3) f.read((char*) &sl2, 4);
                else sl2 = sl;
                f.read((char*) (q.data() + (size_t) l * E * k), (std::streamsize) ((size_t) E * k * sizeof(float)));
                if (!f || kl < 0 || kl > k) {
                    err = "--abl-proj: bad layer record in " + path;
                    return false;
                }
                new_k[l * 2 + 0] = new_k[l * 2 + 1] = kl;
                new_s[l * 2 + 0] = sl * s;
                new_s[l * 2 + 1] = sl2 * s;
            }
        } else if (magic[3] == '4') {
            f.read((char*) &nl, 4);
            f.read((char*) &k, 4);
            if (!f || E != n_embd || k < 1 || k > kMaxK || nl < 1 || nl > kMaxLayers) {
                err = "--abl-proj: bad ABL4 header in " + path;
                return false;
            }
            q.assign((size_t) nl * E * k, 0.0f);
            abl4_m.assign((size_t) nl * 2 * k * k, 0.0f);
            for (int l = 0; l < nl; ++l) {
                int32_t kl = 0;
                f.read((char*) &kl, 4);
                f.read((char*) (abl4_m.data() + (size_t) l * 2 * k * k), (std::streamsize) ((size_t) 2 * k * k * sizeof(float)));
                f.read((char*) (q.data() + (size_t) l * E * k), (std::streamsize) ((size_t) E * k * sizeof(float)));
                if (!f || kl < 0 || kl > k) {
                    err = "--abl-proj: bad ABL4 layer record in " + path;
                    return false;
                }
                for (int i = 0; i < 2 * k * k; ++i) abl4_m[(size_t) l * 2 * k * k + i] *= s;
                new_k[l * 2 + 0] = new_k[l * 2 + 1] = kl;
                new_s[l * 2 + 0] = new_s[l * 2 + 1] = kl > 0 ? 1.0f : 0.0f;
            }
        } else {
            f.read((char*) &nl, 4);
            f.read((char*) &k, 4);
            if (!f || E != n_embd || k < 1 || k > kMaxK || nl < 1 || nl > kMaxLayers) {
                err = "--abl-proj: bad ABL5 header in " + path;
                return false;
            }
            q.assign((size_t) nl * 2 * E * k, 0.0f);
            per_site = true;
            for (int slot = 0; slot < nl * 2; ++slot) {
                int32_t kl = 0;
                float sl = 0.0f;
                f.read((char*) &kl, 4);
                f.read((char*) &sl, 4);
                f.read((char*) (q.data() + (size_t) slot * E * k), (std::streamsize) ((size_t) E * k * sizeof(float)));
                if (!f || kl < 0 || kl > k) {
                    err = "--abl-proj: bad ABL5 writer record in " + path;
                    return false;
                }
                new_k[slot] = kl;
                new_s[slot] = sl * s;
            }
        }
        if (!f) {
            err = "--abl-proj: short file " + path;
            return false;
        }
    } else {
        std::string st_err;
        if (!load_safetensors(f, file_bytes, n_embd, s, q, abl4_m, nl, k, per_site, new_k, new_s, st_err)) {
            err = st_err.empty() ? ("--abl-proj: " + path + " is not an ABLQ/ABL2/ABL3/ABL4/ABL5 or safetensors file") : st_err;
            return false;
        }
        E = n_embd;
        is_st = true;
    }

    int ndev = 0, cur = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        err = "--abl-proj: no CUDA device";
        return false;
    }
    cudaGetDevice(&cur);
    for (int d = 0; d < ndev && d < kMaxDev; ++d) {
        cudaSetDevice(d);
        if (g_q[d] != nullptr) { cudaFree(g_q[d]); g_q[d] = nullptr; }
        if (g_m[d] != nullptr) { cudaFree(g_m[d]); g_m[d] = nullptr; }
        if (cudaMalloc(&g_q[d], q.size() * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(g_q[d], q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaSetDevice(cur);
            err = "--abl-proj: upload to CUDA" + std::to_string(d) + " failed";
            return false;
        }
        if (!abl4_m.empty() &&
            (cudaMalloc(&g_m[d], abl4_m.size() * sizeof(float)) != cudaSuccess ||
             cudaMemcpy(g_m[d], abl4_m.data(), abl4_m.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)) {
            cudaSetDevice(cur);
            err = "--abl-proj: ABL4 matrix upload to CUDA" + std::to_string(d) + " failed";
            return false;
        }
    }
    cudaSetDevice(cur);
    g_E = E;
    g_nl = nl;
    g_kmax = k;
    g_per_site = per_site;
    std::memcpy(g_k, new_k, sizeof(g_k));
    std::memcpy(g_s, new_s, sizeof(g_s));
    g_on = s != 0.0f;

    char buf[220];
    if (per_site) {
        int active = 0;
        for (int slot = 0; slot < g_nl * 2; ++slot) active += g_k[slot] > 0 && g_s[slot] != 0.0f;
        std::snprintf(buf, sizeof buf, "%s per-writer, rank <= %d, %d of %d writers (%d layers), scale x%.3f",
                      is_st ? "safetensors" : "ABL5", k, active, g_nl * 2, g_nl, s);
    } else if (g_nl) {
        int active = 0;
        for (int l = 0; l < g_nl; ++l)
            active += (g_k[l * 2] > 0 && (g_s[l * 2] != 0.0f || g_s[l * 2 + 1] != 0.0f));
        std::snprintf(buf, sizeof buf, "%sper layer, rank <= %d, %d of %d layers, scale x%.3f",
                      is_st ? "safetensors " : "", k, active, g_nl, s);
    } else {
        std::snprintf(buf, sizeof buf, "rank %d, strength %.3f, every layer", k, s);
    }
    summary = buf;
    return true;
}

bool abl_proj_on() { return g_on; }

bool abl_proj_covers(int64_t layer, int site) {
    if (!g_on || layer < 0 || (site != 0 && site != 1)) return false;
    if (g_nl && layer >= g_nl) return false;
    const int slot = g_nl ? ((int) layer * 2 + site) : site;
    return g_k[slot] > 0 && g_s[slot] != 0.0f;
}

void abl_proj_rows(float* y, int ld, int rows, int64_t layer, void* stream, int site) {
    if (!abl_proj_covers(layer, site) || rows <= 0) return;
    const int slot = g_nl ? ((int) layer * 2 + site) : site;
    const int q_idx = g_per_site ? slot : (g_nl ? (int) layer : 0);
    const int kl = g_k[slot];
    const float sl = g_s[slot];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= kMaxDev || g_q[dev] == nullptr) return;
    const float* q = g_q[dev] + (size_t) q_idx * (size_t) g_E * (size_t) g_kmax;
    const float* m = g_m[dev] ? g_m[dev] + (size_t) slot * (size_t) g_kmax * (size_t) g_kmax : nullptr;
    auto cs = static_cast<cudaStream_t>(stream);
    if (g_kmax == 1 && kl == 1 && m == nullptr && g_E <= 256 * kVec4MaxChunks * 4 &&
        (g_E & 3) == 0 && (ld & 3) == 0 && (reinterpret_cast<uintptr_t>(y) & 15) == 0) {
        launch_pdl(abl_proj_f32_k1_vec4_kernel, dim3((unsigned) rows), dim3(256), 0, cs, y, ld, g_E >> 2, q, sl);
        return;
    }
    launch_pdl(abl_proj_kernel<float, true>, dim3((unsigned) rows), dim3(256), 0, cs, y, ld, g_E, q, g_kmax, kl, sl, m);
}

void abl_proj_rows_bf16(uint16_t* y, int ld, int rows, int64_t layer, void* stream, int site) {
    if (!abl_proj_covers(layer, site) || rows <= 0) return;
    const int slot = g_nl ? ((int) layer * 2 + site) : site;
    const int q_idx = g_per_site ? slot : (g_nl ? (int) layer : 0);
    const int kl = g_k[slot];
    const float sl = g_s[slot];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= kMaxDev || g_q[dev] == nullptr) return;
    const float* q = g_q[dev] + (size_t) q_idx * (size_t) g_E * (size_t) g_kmax;
    const float* m = g_m[dev] ? g_m[dev] + (size_t) slot * (size_t) g_kmax * (size_t) g_kmax : nullptr;
    abl_proj_kernel<uint16_t, false><<<(unsigned) rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        y, ld, g_E, q, g_kmax, kl, sl, m);
}

}  // namespace basalt::kernels
