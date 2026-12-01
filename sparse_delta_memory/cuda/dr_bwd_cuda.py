# Copyright (c) Meta Platforms, Inc. and affiliates.
"""dr_bwd_cuda: the backward of the document-reset ("DR") op (memory_ops.sdm_write_read(..., cu_seqlens=, ...)).

Only DR calls reach this module; the canonical backward (gx_pa2_cuda, gx_gds_cuda, pa_dc_cuda) is untouched, in its own
modules. Reverse-sweep invariant: G = grad_memory = dL/d(stored bank row) at the current step; H = harvest = the
gradient of the initial bank M0 rows reached through stale (reset) reads, summed per expanded bank row.

Per step ti, the write groups of a slot in a chunk (Phase 1's (slot, seg) groups, sorted by seg): at most one non-stale
group A (the document the slot's stored row belongs to, or the chunk's first document while the row is still its
initial copy), then stale groups (documents starting in the chunk, or a later document's first touch). The last group
has last_w = 1 (its result is stored).

  dr_prep_k (one launch per backward): Phase A records {pay', slot, sc, cpe'} (dc_records_pa's layout and values) with
      pay' bits 0-17 = the payload's, b31 / b30 = PA-group FIRST / LAST (a PA group = a non-stale (slot, seg) group or
      the MERGED run of a slot's stale groups), b28 = Phase 1's (slot, seg) FIRST (snapshot ordinals), b27 = stale,
      b26 = slot-run head, b25 = no gdw (a non-stale group whose result is not stored); cpe' = 0 on entries of groups
      with last_w == 0; tiles snapped at slot-run heads; write_w := 0 and the token-major mask on last_w == 0 entries.
  dr_prep_q (one launch per backward): rewrites the read records' flag word in place (spay_q, and qrec word 0 when
      given): b31 / b30 = RMW-group FIRST / LAST (non-stale (slot, seg) group, or merged run of stale groups), b27 =
      stale; tiles snapped at RMW-group FIRSTs.
  drpa (per step): gx_pa2's Phase A walk; per PA group: gdw = G[s] read once at the slot-run head (no gdw for b25),
      math row = snapshot row (non-stale) or M0[s % init_rows] (stale); LAST: non-stale -> G[s] := o, bank[s] := snapshot;
      stale -> H[s] := H[s] + o and, at a slot-run head (no non-stale group), G[s] := 0, bank[s] := snapshot row.
  drgds (per step): gx_gds's walk; stale RMW groups read M0 rows and update H instead of G.
  dr_add (once): G := (H == 0) ? G : G + H.
Without stale entries and last_w == 0 groups every launch computes gx_pa2's / gx_gds's bits. Fixed-order sums, one writer
per row per launch, no atomics. Modern GPUs (sm_90 / 100 / 103) only."""

import functools

import torch

from ._build import load_cuda_extension
from ._device import headers
from ._devmemo import backend, pdl_ok as device_pdl_ok, smem_cap
from .gx_gds_cuda import ROW_HELPERS

MAX_N = 8192                  # sorted entries per chunk the prep kernels take (C * W, C * R)

_CPP = r"""
#include <torch/extension.h>
void dr_prep_k(at::Tensor kpay, at::Tensor k_idx, at::Tensor stale_k, at::Tensor k_val, at::Tensor logk,
               at::Tensor beta, at::Tensor cpe, at::Tensor rec, at::Tensor tiles, int64_t L, at::Tensor write_w,
               at::Tensor nost);
void dr_prep_q(at::Tensor spay_q, at::Tensor q_idx, at::Tensor stale_q, at::Tensor qrec16, at::Tensor tiles);
void dr_add(at::Tensor grad, at::Tensor harv);
void drpa(at::Tensor grad, at::Tensor bank, at::Tensor snap, at::Tensor dva, at::Tensor beta, at::Tensor kpay,
          at::Tensor rec, at::Tensor out_eff, at::Tensor out_g, int64_t ti, int64_t P, int64_t C, int64_t W, int64_t L,
          int64_t nw, int64_t depth, at::Tensor bpre, at::Tensor m0, at::Tensor harv, at::Tensor tiles, bool pdl);
at::Tensor drpa_plan(at::Tensor grad, at::Tensor bank, at::Tensor snap, at::Tensor dva, at::Tensor beta,
          at::Tensor kpay, at::Tensor rec, at::Tensor out_eff, at::Tensor out_g, int64_t ti_max, int64_t P, int64_t C,
          int64_t W, int64_t L, int64_t nw, int64_t depth, at::Tensor bpre, at::Tensor m0, at::Tensor harv,
          at::Tensor tiles, bool pdl);
int64_t drpa_launch_addr();
void drgds(at::Tensor bank, at::Tensor grad, at::Tensor gr, int64_t gr_step_rows, at::Tensor rec, at::Tensor spay,
           at::Tensor tb, at::Tensor dots, int64_t ti, int64_t P, int64_t C, int64_t R, int64_t K, int64_t nw,
           int64_t pdl, at::Tensor m0, at::Tensor harv);
at::Tensor drgds_plan(at::Tensor bank, at::Tensor grad, at::Tensor gr, int64_t gr_step_rows, at::Tensor rec,
           at::Tensor spay, at::Tensor tb, at::Tensor dots, int64_t ti_max, int64_t P, int64_t C, int64_t R, int64_t K,
           int64_t nw, at::Tensor m0, at::Tensor harv);
int64_t drgds_launch_addr();
"""

_HEAD = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <climits>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>
#include "sdm_plancap.cuh"
#include "sdm_copy.cuh"

// These kernels run on the modern backend only (device_ok). The portable device passes (SDM_PORTABLE_ARCH,
// sdm_copy.cuh) compile them with the sm_90+ instructions replaced by a trap.
#ifdef SDM_PORTABLE_ARCH
#define DR_SM90(...) __trap()
#else
#define DR_SM90(...) __VA_ARGS__
#endif

namespace {
constexpr uint32_t kFirst = 0x80000000u;
constexpr uint32_t kLast = 0x40000000u;
constexpr uint32_t kGFirst = 1u << 28;
constexpr uint32_t kStale = 1u << 27;
constexpr uint32_t kRunHead = 1u << 26;
constexpr uint32_t kNoGdw = 1u << 25;
constexpr uint32_t kTag0 = 1u << 24;
constexpr uint32_t kInvalid = 0x20000u;
constexpr unsigned kFull = 0xFFFFFFFFu;
@ROW_HELPERS@
__device__ __forceinline__ float f_of(float v) { return v; }
__device__ __forceinline__ float f_of(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename K>
void set_smem(K kernel, size_t bytes) {
    static std::mutex mu;
    static std::map<std::pair<const void*, int>, size_t> done;
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    std::lock_guard<std::mutex> lk(mu);
    const auto key = std::make_pair(reinterpret_cast<const void*>(kernel), dev);
    auto it = done.find(key);
    if (it != done.end() && it->second >= bytes) return;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    done[key] = bytes;
}
int optin_of(int dev) {
    static std::mutex mu;
    static std::map<int, int> cache;
    std::lock_guard<std::mutex> g(mu);
    auto it = cache.find(dev);
    if (it != cache.end()) return it->second;
    int optin = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    cache[dev] = optin;
    return optin;
}

#define PREP_T 512
"""

_PREP = r"""
// Per-chunk prep, one block of PREP_T threads per chunk, no scans: walks below stay inside one slot run of the chunk's
// sorted row (at most C entries for writes, whose W slots per token are distinct; reads are not required distinct, so a
// read run may reach C * R), always bounded by n <= 8192. Dynamic smem: pay_s[n] int32, slot_s[n]
// int32 (-1: invalid), fl_s[n] uint8 (1 valid, 2 stale, 4 (slot, seg) FIRST / RMW FIRST), aux_s[n] uint8.
constexpr uint32_t kDistMax = 4095u;
__device__ __forceinline__ int group_first(const int* pay_s, int j) {
    const uint32_t p = static_cast<uint32_t>(pay_s[j]);
    if (p & kFirst) return j;
    const uint32_t d = (p >> 18) & kDistMax;
    if (d < kDistMax) return j - static_cast<int>(d);
    int k = j - 1;
    while (k > 0 && !(static_cast<uint32_t>(pay_s[k]) & kFirst)) --k;
    return max(k, 0);
}

// Phase A records under DR (see the module docstring).
template <typename IdxT, typename ValT>
__global__ void __launch_bounds__(PREP_T) dr_prep_k_kernel(
    const int32_t* __restrict__ kpay, const IdxT* __restrict__ k_idx, const uint8_t* __restrict__ stale_k,
    const ValT* __restrict__ kv, const float* __restrict__ logk, const float* __restrict__ beta,
    const ValT* __restrict__ cpe, int4* __restrict__ rec, int32_t* __restrict__ tiles, float* __restrict__ write_w,
    uint8_t* __restrict__ nost, int n, int C, int W, int L, int TU) {
    extern __shared__ int sm[];
    int* pay_s = sm;
    int* slot_s = pay_s + n;
    uint8_t* fl_s = reinterpret_cast<uint8_t*>(slot_s + n);
    uint8_t* ns_s = fl_s + n;                      // per group FIRST: a later write group of the slot exists
    const int64_t chunk = blockIdx.x;
    const int32_t* kp = kpay + chunk * n;
    for (int j = threadIdx.x; j < n; j += PREP_T) {
        const uint32_t pay = static_cast<uint32_t>(kp[j]);
        const bool valid = !(pay & kInvalid);
        const int64_t o = chunk * n + static_cast<int64_t>((pay >> 9) & 0xFF) * W + (pay & 0xFF);
        pay_s[j] = static_cast<int>(pay);
        slot_s[j] = valid ? static_cast<int>(k_idx[o]) : -1;
        const uint8_t sk = valid ? stale_k[o] : 0;
        fl_s[j] = static_cast<uint8_t>((valid ? 1 : 0) | (sk ? 2 : 0) | ((pay & kFirst) ? 4 : 0) | (sk == 2 ? 8 : 0));
    }
    __syncthreads();
    for (int j = threadIdx.x; j < n; j += PREP_T) {          // group LASTs publish last_w == 0 at their FIRST
        const uint32_t pay = static_cast<uint32_t>(pay_s[j]);
        if ((pay & kLast) && (fl_s[j] & 1)) {
            const bool sn = j + 1 < n && (fl_s[j + 1] & 1) && slot_s[j + 1] == slot_s[j];
            ns_s[group_first(pay_s, j)] = sn ? 1 : 0;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < n; j += PREP_T) {
        const uint32_t pay = static_cast<uint32_t>(pay_s[j]);
        const bool valid = fl_s[j] & 1, st = fl_s[j] & 2;
        const int tok = (pay >> 9) & 0xFF;
        const int64_t o = chunk * n + static_cast<int64_t>(tok) * W + (pay & 0xFF);
        const int sl = slot_s[j];
        const bool sp = valid && j > 0 && (fl_s[j - 1] & 1) && slot_s[j - 1] == sl;
        const bool sn = valid && j + 1 < n && (fl_s[j + 1] & 1) && slot_s[j + 1] == sl;
        const bool k1f = (pay & kFirst) != 0, k1l = (pay & kLast) != 0;
        const bool paf = k1f && !(sp && (fl_s[j - 1] & 2) && st);
        const bool pal = k1l && !(sn && st && (fl_s[j + 1] & 2));
        const bool ns = valid && ns_s[group_first(pay_s, j)];
        const bool ng = valid && !st && ns;
        const uint32_t x = (pay & 0x3FFFFu) | (paf ? kFirst : 0u) | (pal ? kLast : 0u) | (k1f ? kGFirst : 0u) |
                           (st ? kStale : 0u) | (!sp ? kRunHead : 0u) | (ng ? kNoGdw : 0u) |
                           ((fl_s[j] & 8) ? kTag0 : 0u);
        int32_t slot = 0;
        float sc = 0.0f, c = 1.0f;
        if (valid) {                               // = dc_records_pa_kernel
            slot = sl;
            sc = -beta[chunk * C + tok] * (f_of(kv[o]) * expf(logk[o]));
            c = ns ? 0.0f : f_of(cpe[o]);
        }
        rec[chunk * n + j] = make_int4(static_cast<int32_t>(x), slot, __float_as_int(sc), __float_as_int(c));
        if (ns) {                                  // (nost is zero-initialised: no 1-byte scatter for the common case)
            nost[o] = 1;
            write_w[o] = 0.0f;
        }
    }
    for (int t = threadIdx.x; t <= TU; t += PREP_T) {        // tile bounds: the slot-run head at or before t * L
        const int64_t bpos = static_cast<int64_t>(t) * L;
        int r = n;
        if (bpos < n) {
            r = static_cast<int>(bpos);
            while (r > 0 && (fl_s[r] & 1) && (fl_s[r - 1] & 1) && slot_s[r - 1] == slot_s[r]) --r;
        }
        tiles[chunk * (TU + 1) + t] = r;
    }
}

// Read records under DR: flag word rewritten in place (spay_q; qrec16 word 0 when given), tiles at RMW-group FIRSTs.
template <typename IdxT>
__global__ void __launch_bounds__(PREP_T) dr_prep_q_kernel(
    int32_t* __restrict__ spay, const IdxT* __restrict__ q_idx, const uint8_t* __restrict__ stale_q,
    int32_t* __restrict__ qrec16, int32_t* __restrict__ tiles, int n, int R, int TU) {
    extern __shared__ int sm[];
    int* pay_s = sm;
    int* slot_s = pay_s + n;
    uint8_t* fl_s = reinterpret_cast<uint8_t*>(slot_s + n);
    uint8_t* mf_s = fl_s + n;
    const int64_t chunk = blockIdx.x;
    int32_t* sp_c = spay + chunk * n;
    for (int j = threadIdx.x; j < n; j += PREP_T) {
        const uint32_t pay = static_cast<uint32_t>(sp_c[j]);
        const bool valid = !(pay & kInvalid);
        const int64_t o = chunk * n + static_cast<int64_t>((pay >> 9) & 0xFF) * R + (pay & 0xFF);
        pay_s[j] = static_cast<int>(pay);
        slot_s[j] = valid ? static_cast<int>(q_idx[o]) : -1;
        fl_s[j] = static_cast<uint8_t>((valid ? 1 : 0) | ((valid && stale_q[o]) ? 2 : 0));
    }
    __syncthreads();
    for (int j = threadIdx.x; j < n; j += PREP_T) {
        const uint32_t pay = static_cast<uint32_t>(pay_s[j]);
        const bool valid = fl_s[j] & 1, st = fl_s[j] & 2;
        const int sl = slot_s[j];
        const bool sp = valid && j > 0 && (fl_s[j - 1] & 1) && slot_s[j - 1] == sl;
        const bool sn = valid && j + 1 < n && (fl_s[j + 1] & 1) && slot_s[j + 1] == sl;
        const bool mf = (pay & kFirst) && !(sp && (fl_s[j - 1] & 2) && st);
        const bool ml = (pay & kLast) && !(sn && st && (fl_s[j + 1] & 2));
        const int32_t lf = static_cast<int32_t>((pay & ~(kFirst | kLast | kStale)) | (mf ? kFirst : 0u) |
                                                (ml ? kLast : 0u) | (st ? kStale : 0u));
        mf_s[j] = mf ? 1 : 0;
        if (static_cast<uint32_t>(lf) != pay) {    // only changed words (each position was read before the barrier)
            sp_c[j] = lf;
            if (qrec16 != nullptr) qrec16[(chunk * n + j) * 4] = lf;
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t <= TU; t += PREP_T) {        // tile bounds: the RMW-group FIRST at or before t * n / TU
        const int64_t bpos = static_cast<int64_t>(t) * n / TU;
        int r = n;
        if (bpos < n) {
            r = static_cast<int>(bpos);
            while (r > 0 && !mf_s[r]) --r;
        }
        tiles[chunk * (TU + 1) + t] = r;
    }
}

// G := (H == 0) ? G : G + H, elementwise (bf16: f32 add, one rounding), 4 elements per thread.
template <typename E>
__global__ void __launch_bounds__(256) dr_add_kernel(E* __restrict__ g, const E* __restrict__ h, int64_t n4) {
    using RowT = typename Row4<E>::T;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float4 hv = cvt4(reinterpret_cast<const RowT*>(h)[i]);
        if (hv.x == 0.f && hv.y == 0.f && hv.z == 0.f && hv.w == 0.f) continue;
        RowT* gp = reinterpret_cast<RowT*>(g) + i;
        const RowT graw = *gp;
        const float4 gv = cvt4(graw);
        float4 o;
        o.x = hv.x == 0.f ? gv.x : __fadd_rn(gv.x, hv.x);
        o.y = hv.y == 0.f ? gv.y : __fadd_rn(gv.y, hv.y);
        o.z = hv.z == 0.f ? gv.z : __fadd_rn(gv.z, hv.z);
        o.w = hv.w == 0.f ? gv.w : __fadd_rn(gv.w, hv.w);
        // an element with h == 0 keeps its raw bits (-0 included): the rounding of an exact f32 copy of a bf16 / f32
        // value is the value itself, and only h == +-0 elements skip the add
        st4(reinterpret_cast<E*>(gp), o);
    }
}
"""

# Phase A under DR: gx_pa2_kernel<EG, EB, EB, W64, 0, D, NT, 16> (dense compact snapshot) with the DR changes
# marked "DR". Same walk, ring order and arithmetic, so a call without stale entries / last_w == 0 groups gives gx_pa2's
# bits.
_PA = r"""
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async16(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(src_bytes)
                 : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_dyn(int pending) {
    switch (pending) {
#define DR_W(k) case k: cp_wait<k>(); return;
        DR_W(0) DR_W(1) DR_W(2) DR_W(3) DR_W(4) DR_W(5) DR_W(6)
#undef DR_W
        default: break;
    }
    cp_wait<7>();
}
__device__ __forceinline__ float tr_comb(float a, float b, int off, int lane, int width) {
    const bool up = (lane & off) != 0;
    const float snd = up ? a : b;
    const float kp = up ? b : a;
    return __fadd_rn(kp, __shfl_xor_sync(kFull, snd, off, width));
}
__device__ __forceinline__ int4 load_rec(const int4* __restrict__ r, int j, int e) {
    if (j < e) return __ldg(r + j);
    return make_int4(static_cast<int32_t>(kFirst | kLast | kInvalid), 0, 0, 0);
}
#define DRPA_MINB 2
__device__ __forceinline__ void prefetch_l2(const void* p, int bytes) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uintptr_t end = a + static_cast<uintptr_t>(bytes);
    for (uintptr_t q = a & ~static_cast<uintptr_t>(127); q < end; q += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(q));
}

// DR: tab entries int4 {grad row (slot-run head) or -1, math row (snapshot ordinal >= 0, ~M0 row < 0, INT_MIN none),
// restore snapshot ordinal or -1, harvest row or -1}; a stale group takes two ring slots (its math row with the gradient
// row, and its harvest row with its restore row); tiles from dr_prep_k (slot-run heads) instead of snap_back.
template <typename EG, typename EB, bool W64, int D, int NT>
__global__ void __launch_bounds__(NT, (NT >= 512 ? 1 : DRPA_MINB)) drpa_kernel(
    EG* __restrict__ grad, EB* __restrict__ bank, const EB* __restrict__ snap,
    const float* __restrict__ dva, const float* __restrict__ beta, const int32_t* __restrict__ kpay,
    const int4* __restrict__ rec, float* __restrict__ out_eff, float* __restrict__ out_g,
    int64_t plane, int ti, int P, int C, int W, int n, int hd, int NSL, int SLW, int ctas, int L,
    const int32_t* __restrict__ bpre, int pdl_mode,
    const EB* __restrict__ m0, int m0_rows, EG* __restrict__ harv, const int32_t* __restrict__ tiles, int TU) {
    static_assert(D == 16, "DR: 16 ring slots (a stale group takes 2)");
    using RowG = typename Row4<EG>::T;
    using RowS = typename Row4<EB>::T;
    constexpr int kPG = sizeof(RowG) / 4, kPS = sizeof(RowS) / 4;
    if (!pdl_mode) DR_SM90(asm volatile("griddepcontrol.launch_dependents;" ::: "memory"));
    extern __shared__ float4 smem[];
    const int nw = blockDim.x >> 5;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned lt_mask = (1u << lane) - 1u;
    float4* tok_s = smem;
    float* beta_s = reinterpret_cast<float*>(tok_s + C * 32);
    RowG* const gring_all = reinterpret_cast<RowG*>(beta_s + ((C + 3) & ~3));
    RowG* const gring = gring_all + warp * D * 32;
    RowS* const sring_all = reinterpret_cast<RowS*>(gring_all + nw * D * 32);
    RowS* const sring = sring_all + warp * D * 32;
    int4* const tab = reinterpret_cast<int4*>(sring_all + nw * D * 32) + warp * 64;        // DR: int4
    int* const tsl = reinterpret_cast<int*>(reinterpret_cast<int4*>(sring_all + nw * D * 32) + nw * 64) + warp * 64;  // DR: slot bases
    int b = blockIdx.x;
    const int cta = b % ctas; b /= ctas;
    const int sl = b % NSL;
    const int p = b / NSL;
    const int64_t chunk = static_cast<int64_t>(ti) * P + p;
    const int64_t tok0 = chunk * C;
    const int col0 = sl * SLW + 4 * lane;
    const bool on = 4 * lane < SLW && col0 < hd;
    {
        const float* rb = dva + tok0 * hd;
        if (!pdl_mode) {
            for (int t = warp; t < C; t += nw)
                cp_async16(&tok_s[t * 32 + lane], rb + static_cast<int64_t>(t) * hd + (on ? col0 : 0), on ? 16 : 0);
            cp_commit();
        }
        for (int i = threadIdx.x; i < C; i += blockDim.x) beta_s[i] = beta[tok0 + i];
    }
    const int32_t* kp = kpay + chunk * n;
    const int4* rp = rec + chunk * n;
    const int tile = cta * nw + warp;
    const int32_t* tbc = tiles + chunk * (TU + 1);                                          // DR
    const int s = __ldg(tbc + min(tile, TU));
    const int e = __ldg(tbc + min(tile + 1, TU));
    const int pa = 16 * (lane & 7);
    const int vb = static_cast<int>(sizeof(EG)) * min(SLW, hd - sl * SLW);
    const int vbs = static_cast<int>(sizeof(EB)) * min(SLW, hd - sl * SLW);
    int nbg[kPG], nbs[kPS];
#pragma unroll
    for (int q = 0; q < kPG; ++q) nbg[q] = max(0, min(16, vb - 128 * q - pa));
#pragma unroll
    for (int q = 0; q < kPS; ++q) nbs[q] = max(0, min(16, vbs - 128 * q - pa));
    const EG* const gsl = grad + sl * SLW;
    const EG* const hsl = harv + sl * SLW;                                                  // DR
    const EB* const ssl = snap + chunk * static_cast<int64_t>(n) * hd + sl * SLW;
    const EB* const msl = m0 + sl * SLW;                                                    // DR
    float* const oeff = out_eff + (NSL == 1 ? 0 : static_cast<int64_t>(sl) * plane);
    float* const og = out_g + (NSL == 1 ? 0 : static_cast<int64_t>(sl) * plane);
    const int64_t obase = chunk * (static_cast<int64_t>(C) * W);
    int4 w0 = load_rec(rp, s + lane, e);
    int4 w1 = load_rec(rp, s + 32 + lane, e);
    int4 w2 = load_rec(rp, s + 64 + lane, e);
    int jb = s, issued = 0, seg = 0, avail = 0, avail_s = 0, seg_s = 0;
    unsigned rbits = 0u;
    int gw = 0;
    {
        const int nb = (n + 31) >> 5;
        const int bs = s >> 5;
        const uint32_t pq = (32 * bs + lane < s) ? static_cast<uint32_t>(kp[32 * bs + lane]) : 0u;
        gw = bpre[chunk * (nb + 1) + bs] + __popc(__ballot_sync(kFull, (pq & kFirst) && !(pq & kInvalid)));
    }
    // DR: PA-group FIRSTs (b31) are registered; snapshot ordinals count Phase 1's valid (slot, seg) FIRSTs (b28).
#define DR_REG(WR, J0)                                                                         \
    {                                                                                          \
        const uint32_t py_ = static_cast<uint32_t>(WR.x);                                      \
        const bool in_ = (J0) + lane < e;                                                      \
        const unsigned fm_ = __ballot_sync(kFull, (py_ & kFirst) && in_);                      \
        const unsigned o28_ = __ballot_sync(kFull, (py_ & kGFirst) && !(py_ & kInvalid) && in_); \
        const unsigned s2_ = __ballot_sync(kFull, (py_ & kFirst) && (py_ & kStale) && !(py_ & kInvalid) && in_); \
        if ((fm_ >> lane) & 1u) {                                                              \
            const bool v_ = !(py_ & kInvalid);                                                 \
            const int o_ = gw + __popc(o28_ & lt_mask);                                        \
            const bool st_ = (py_ & kStale) != 0, rh_ = (py_ & kRunHead) != 0;                 \
            const bool xs_ = v_ && st_ && rh_ && !(py_ & kTag0);   /* restore from the snapshot */ \
            const int sl_ = WR.y;                                                              \
            /* math row: the snapshot row, or M0's for a stale group whose row was stored in this call (kTag0: the  */ \
            /* stored row is the expanded M0 copy, so its snapshot row holds M0's bits)                              */ \
            const int mrow_ = !v_ ? INT_MIN                                                    \
                                  : ((st_ && !(py_ & kTag0)) ? ~static_cast<int>(static_cast<uint32_t>(sl_) % static_cast<uint32_t>(m0_rows)) : o_); \
            tsl[(avail + __popc(fm_ & lt_mask)) & 63] = avail_s + __popc(fm_ & lt_mask) + __popc(s2_ & lt_mask); \
            tab[(avail + __popc(fm_ & lt_mask)) & 63] =                                        \
                make_int4((v_ && rh_) ? sl_ : -1, mrow_, xs_ ? o_ : -1, (v_ && st_) ? sl_ : -1); \
        }                                                                                      \
        avail += __popc(fm_);                                                                  \
        avail_s += __popc(fm_) + __popc(s2_);                                                  \
        gw += __popc(o28_);                                                                    \
    }
// DR: ring slots are counted apart from groups: a non-stale group takes 1 slot {grad row, math row}, a stale group 2
// ({grad row, M0 row}, then {harvest row, restore snapshot row}); both slots of a group go in its round's commit group,
// so the waits (by group ordinal, rbits) are gx_pa2's. D = 16 slots >= 2 x 8 FIRSTs of a sub-batch, so a sub-batch's
// FIRSTs are always issued by the pump at its start.
#define DR_PUMP()                                                                              \
    if (issued < avail) {                                                                      \
        __syncwarp();                                                                          \
        do {                                                                                   \
            bool fit_ = false;                                                                 \
            if (lane < 4 && issued + lane < avail) {                                           \
                const int gi_ = (issued + lane) & 63;                                          \
                fit_ = tsl[gi_] + (tab[gi_].w >= 0 ? 2 : 1) <= seg_s + D;                      \
            }                                                                                  \
            const int k_ = __ffs(~__ballot_sync(kFull, fit_)) - 1;   /* groups fit in order */  \
            if (k_ <= 0) break;                                                                \
            const int r_ = lane >> 3;                                                          \
            if (r_ < k_) {                                                                     \
                const int4 t_ = tab[(issued + r_) & 63];                                       \
                const int bs_ = tsl[(issued + r_) & 63];                                       \
                if constexpr (!W64) {   /* gx_pa2's bf16 round (32-bit offsets), 2 pieces per row */ \
                const int ro_ = (bs_ & (D - 1)) * 256 + pa;                                    \
                const bool v_ = t_.x >= 0;                                                     \
                const EG* gr_ = gsl + static_cast<uint32_t>(v_ ? t_.x : 0) * static_cast<uint32_t>(hd); \
                const bool vm_ = t_.y != INT_MIN;                                              \
                const EB* sr_ = t_.y >= 0 ? ssl + static_cast<int64_t>(t_.y) * hd             \
                                          : (vm_ ? msl + static_cast<uint32_t>(~t_.y) * static_cast<uint32_t>(hd) : ssl); \
                char* gd_ = reinterpret_cast<char*>(gring) + ro_;                              \
                char* sd_ = reinterpret_cast<char*>(sring) + ro_;                              \
                const bool a_ = v_ && nbg[0] > 0, b_ = v_ && nbg[1] > 0;                       \
                const bool am_ = vm_ && nbs[0] > 0, bm_ = vm_ && nbs[1] > 0;                   \
                const char* z_ = reinterpret_cast<const char*>(gsl);                           \
                cp_async16(gd_, a_ ? reinterpret_cast<const char*>(gr_) + pa : z_, a_ ? nbg[0] : 0); \
                cp_async16(gd_ + 128, b_ ? reinterpret_cast<const char*>(gr_) + 128 + pa : z_, b_ ? nbg[1] : 0); \
                cp_async16(sd_, am_ ? reinterpret_cast<const char*>(sr_) + pa : z_, am_ ? nbs[0] : 0); \
                cp_async16(sd_ + 128, bm_ ? reinterpret_cast<const char*>(sr_) + 128 + pa : z_, bm_ ? nbs[1] : 0); \
                if (t_.w >= 0) {                                                               \
                    const int r2_ = ((bs_ + 1) & (D - 1)) * 256 + pa;                          \
                    const char* hr_ = reinterpret_cast<const char*>(hsl + static_cast<uint32_t>(t_.w) * static_cast<uint32_t>(hd)); \
                    cp_async16(reinterpret_cast<char*>(gring) + r2_, nbg[0] > 0 ? hr_ + pa : z_, nbg[0]); \
                    cp_async16(reinterpret_cast<char*>(gring) + r2_ + 128, nbg[1] > 0 ? hr_ + 128 + pa : z_, nbg[1]); \
                    if (t_.z >= 0) {                                                           \
                        const char* xr_ = reinterpret_cast<const char*>(ssl + static_cast<int64_t>(t_.z) * hd); \
                        cp_async16(reinterpret_cast<char*>(sring) + r2_, nbs[0] > 0 ? xr_ + pa : z_, nbs[0]); \
                        cp_async16(reinterpret_cast<char*>(sring) + r2_ + 128, nbs[1] > 0 ? xr_ + 128 + pa : z_, nbs[1]); \
                    }                                                                          \
                }                                                                              \
                } else {                                                                       \
                const int ri_ = bs_ & (D - 1);                                                 \
                const int og_ = ri_ * (32 * static_cast<int>(sizeof(RowG))) + pa;              \
                const int os_ = ri_ * (32 * static_cast<int>(sizeof(RowS))) + pa;              \
                const bool vg_ = t_.x >= 0;                                                    \
                const char* gr_ = reinterpret_cast<const char*>(gsl + row_off<W64>(static_cast<uint32_t>(vg_ ? t_.x : 0), hd)); \
                const bool vm_ = t_.y != INT_MIN;                                              \
                const char* mr_ = reinterpret_cast<const char*>(                               \
                    t_.y >= 0 ? ssl + static_cast<int64_t>(t_.y) * hd                          \
                              : (vm_ ? msl + row_off<W64>(static_cast<uint32_t>(~t_.y), hd) : ssl)); \
                const char* z_ = reinterpret_cast<const char*>(gsl);                           \
                _Pragma("unroll") for (int q_ = 0; q_ < kPG; ++q_) {                           \
                    const bool o_ = vg_ && nbg[q_] > 0;                                        \
                    cp_async16(reinterpret_cast<char*>(gring) + og_ + 128 * q_, o_ ? gr_ + 128 * q_ + pa : z_, o_ ? nbg[q_] : 0); \
                }                                                                              \
                _Pragma("unroll") for (int q_ = 0; q_ < kPS; ++q_) {                           \
                    const bool o_ = vm_ && nbs[q_] > 0;                                        \
                    cp_async16(reinterpret_cast<char*>(sring) + os_ + 128 * q_, o_ ? mr_ + 128 * q_ + pa : z_, o_ ? nbs[q_] : 0); \
                }                                                                              \
                if (t_.w >= 0) {                                                               \
                    const int r2_ = (bs_ + 1) & (D - 1);                                       \
                    const int og2_ = r2_ * (32 * static_cast<int>(sizeof(RowG))) + pa;         \
                    const int os2_ = r2_ * (32 * static_cast<int>(sizeof(RowS))) + pa;         \
                    const char* hr_ = reinterpret_cast<const char*>(hsl + row_off<W64>(static_cast<uint32_t>(t_.w), hd)); \
                    _Pragma("unroll") for (int q_ = 0; q_ < kPG; ++q_)                         \
                        cp_async16(reinterpret_cast<char*>(gring) + og2_ + 128 * q_, nbg[q_] > 0 ? hr_ + 128 * q_ + pa : z_, nbg[q_]); \
                    if (t_.z >= 0) {                                                           \
                        const char* xr_ = reinterpret_cast<const char*>(ssl + static_cast<int64_t>(t_.z) * hd); \
                        _Pragma("unroll") for (int q_ = 0; q_ < kPS; ++q_)                     \
                            cp_async16(reinterpret_cast<char*>(sring) + os2_ + 128 * q_, nbs[q_] > 0 ? xr_ + 128 * q_ + pa : z_, nbs[q_]); \
                    }                                                                          \
                }                                                                              \
                }                                                                              \
            }                                                                                  \
            cp_commit();                                                                       \
            rbits = (rbits << k_) | (1u << (k_ - 1));                                          \
            issued += k_;                                                                      \
        } while (issued < avail);                                                              \
    }
    DR_REG(w0, s)
    DR_REG(w1, s + 32)
    DR_PUMP();
    if (pdl_mode) {
        DR_SM90(asm volatile("griddepcontrol.wait;" ::: "memory"));
        DR_SM90(asm volatile("griddepcontrol.launch_dependents;" ::: "memory"));
        const float* rb = dva + tok0 * hd;
        for (int t = warp; t < C; t += nw)
            cp_async16(&tok_s[t * 32 + lane], rb + static_cast<int64_t>(t) * hd + (on ? col0 : 0), on ? 16 : 0);
        cp_commit();
        cp_wait<0>();
        __syncthreads();
    } else {
        cp_wait_dyn(__popc(rbits));
        __syncthreads();
    }

    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc = z4, gdw = z4, sn = z4, gdw_run = z4;
    RowS rr_raw{};                     // DR: the row the LAST restores (snapshot row)
    RowG h_raw{};                      // DR: the harvest row before this launch (stale groups)
    bool g_st = false, g_rh = false;   // DR: the current group's stale / slot-run-head flags
    float gp = 0.f;
    while (jb < e) {
        const unsigned inr = __ballot_sync(kFull, jb + lane < e);
        const uint32_t pay_l = static_cast<uint32_t>(w0.x);
        const unsigned fm = __ballot_sync(kFull, (pay_l & kFirst) != 0) & inr;
        const unsigned lm = __ballot_sync(kFull, (pay_l & kLast) != 0) & inr;
        const unsigned vm = __ballot_sync(kFull, !(pay_l & kInvalid)) & inr;
        const int tko_l = static_cast<int>(((pay_l >> 9) & 0xFF) * 32);
        float l3e = 0.f, l3g = 0.f, l4e = 0.f, l4g = 0.f, dot_mine = 0.f, g_mine = 0.f;
        for (int sb = 0; sb < 4; ++sb) {
            float pe[8], pg[8];
            const unsigned fsb = (fm >> (sb * 8)) & 0xFFu;
            if (fsb) {
                DR_PUMP();
                const int ahead = issued - seg - __popc(fsb);
                cp_wait_dyn(ahead > 0 ? __popc(rbits & ((1u << ahead) - 1u)) : 0);
                __syncwarp();
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int k = sb * 8 + u;
                const int tk = __shfl_sync(kFull, tko_l, k);
                const float sck = __int_as_float(__shfl_sync(kFull, w0.z, k));
                const float4 x = tok_s[tk + lane];
                if ((fsb >> u) & 1u) {
                    acc = z4;
                    const int rs = (seg_s & (D - 1)) * 32 + lane;                             // DR: slot
                    const uint32_t fp = static_cast<uint32_t>(__shfl_sync(kFull, w0.x, k));   // DR
                    g_st = (fp & kStale) != 0;
                    g_rh = (fp & kRunHead) != 0;
                    if (g_rh) gdw_run = cvt4(gring[rs]);
                    gdw = (fp & kNoGdw) ? z4 : gdw_run;
                    const RowS sn_raw = sring[rs];
                    sn = cvt4(sn_raw);
                    if (g_st) {
                        const int rs2 = ((seg_s + 1) & (D - 1)) * 32 + lane;
                        h_raw = gring[rs2];
                        // the stored row: never stored in this call (kTag0) -> the expanded M0 copy = the math row
                        if (g_rh) rr_raw = (fp & kTag0) ? sn_raw : sring[rs2];
                    } else {
                        rr_raw = sn_raw;
                    }
                    seg_s += g_st ? 2 : 1;
                    ++seg;
                    gp = __fmul_rn(gdw.x, sn.x);
                    gp = __fmaf_rn(gdw.y, sn.y, gp);
                    gp = __fmaf_rn(gdw.z, sn.z, gp);
                    gp = __fmaf_rn(gdw.w, sn.w, gp);
                }
                acc.x = __fmaf_rn(sck, x.x, acc.x);
                acc.y = __fmaf_rn(sck, x.y, acc.y);
                acc.z = __fmaf_rn(sck, x.z, acc.z);
                acc.w = __fmaf_rn(sck, x.w, acc.w);
                float part = __fmul_rn(x.x, sn.x);
                part = __fmaf_rn(x.y, sn.y, part);
                part = __fmaf_rn(x.z, sn.z, part);
                part = __fmaf_rn(x.w, sn.w, part);
                pe[u] = part;
                pg[u] = gp;
                if ((lm & vm) >> k & 1u) {
                    const uint32_t slot = static_cast<uint32_t>(__shfl_sync(kFull, w0.y, k));
                    const float cpe_l = __int_as_float(__shfl_sync(kFull, w0.w, k));
                    if (on) {
                        float4 o;
                        o.x = __fmaf_rn(gdw.x, cpe_l, acc.x);
                        o.y = __fmaf_rn(gdw.y, cpe_l, acc.y);
                        o.z = __fmaf_rn(gdw.z, cpe_l, acc.z);
                        o.w = __fmaf_rn(gdw.w, cpe_l, acc.w);
                        const auto off = row_off<W64>(slot, hd) + static_cast<uint32_t>(col0);
                        if (!g_st) {
                            st4(grad + off, o);
                            st_raw(bank + off, rr_raw);
                        } else {                                                            // DR
                            const float4 hv = cvt4(h_raw);
                            st4(harv + off, make_float4(__fadd_rn(hv.x, o.x), __fadd_rn(hv.y, o.y),
                                                        __fadd_rn(hv.z, o.z), __fadd_rn(hv.w, o.w)));
                            if (g_rh) {
                                st4(grad + off, z4);
                                st_raw(bank + off, rr_raw);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) pe[i] = tr_comb(pe[2 * i], pe[2 * i + 1], 1, lane, 32);
#pragma unroll
            for (int i = 0; i < 2; ++i) pe[i] = tr_comb(pe[2 * i], pe[2 * i + 1], 2, lane, 32);
            const float ve = tr_comb(pe[0], pe[1], 4, lane, 32);
            float vg;
            if (fsb) {
#pragma unroll
                for (int i = 0; i < 4; ++i) pg[i] = tr_comb(pg[2 * i], pg[2 * i + 1], 1, lane, 32);
#pragma unroll
                for (int i = 0; i < 2; ++i) pg[i] = tr_comb(pg[2 * i], pg[2 * i + 1], 2, lane, 32);
                vg = tr_comb(pg[0], pg[1], 4, lane, 32);
            } else {
                vg = gp;
                vg = __fadd_rn(vg, __shfl_xor_sync(kFull, vg, 1));
                vg = __fadd_rn(vg, __shfl_xor_sync(kFull, vg, 2));
                vg = __fadd_rn(vg, __shfl_xor_sync(kFull, vg, 4));
            }
            if (!(sb & 1)) {
                l3e = ve; l3g = vg;
            } else {
                const float te = tr_comb(l3e, ve, 8, lane, 32);
                const float tg = tr_comb(l3g, vg, 8, lane, 32);
                if (!(sb & 2)) {
                    l4e = te; l4g = tg;
                } else {
                    dot_mine = tr_comb(l4e, te, 16, lane, 32);
                    g_mine = tr_comb(l4g, tg, 16, lane, 32);
                }
            }
        }
        if ((inr >> lane) & 1u) {
            const int tok = (pay_l >> 9) & 0xFF;
            const int64_t o = obase + static_cast<int64_t>(tok) * W + (pay_l & 0xFF);
            const bool valid = !(pay_l & kInvalid);
            if (NSL == 1) {
                oeff[o] = valid ? -beta_s[tok] * dot_mine : 0.f;
                og[o] = valid ? __int_as_float(w0.w) * g_mine : 0.f;
            } else {
                oeff[o] = valid ? dot_mine : 0.f;
                og[o] = valid ? g_mine : 0.f;
            }
        }
        jb += 32;
        w0 = w1;
        w1 = w2;
        w2 = load_rec(rp, jb + 64 + lane, e);
        __syncwarp();
        DR_REG(w1, jb + 32)
        DR_PUMP();
    }
    cp_wait<0>();
#undef DR_PUMP
#undef DR_REG
}
"""

# GDS under DR: gx_gds_kernel<E, G, NW, REC, MODE 0 | 4 * W64> (role 0: grad RMW + dots, regular slices) with the DR
# changes marked "DR": a stale RMW group (pay' b27) reads M0[slot % m0_rows] for its dots and updates the harvest row.
_GDS = r"""
#define GX_MINB 2
#define GX_LD(T, p) __ldcg(reinterpret_cast<const T*>(p))
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    DR_SM90(asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory"));
}
__device__ __forceinline__ void fence_mbar_init() {
    DR_SM90(asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"));
}
__device__ __forceinline__ void mbar_arrive_tx(uint64_t* bar, uint32_t bytes) {
    DR_SM90(asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes)
                         : "memory"));
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    DR_SM90(asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                         ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory"));
}
__device__ __forceinline__ uint32_t mbar_wait_dep(uint64_t* bar, uint32_t parity) {
    uint32_t ok = 0;
    DR_SM90(asm volatile("{\n .reg .pred p;\n DRG_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                         " @!p bra DRG_WAIT;\n mov.u32 %0, 0;\n}\n" : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity)));
    return ok;
}
template <int REC> struct RecSrc;
template <> struct RecSrc<0> {
    const uint4* r;
    const int32_t* pay;
    __device__ __forceinline__ uint4 ld(int pos, int e) const {
        if (pos < e) return __ldg(r + pos);
        return make_uint4(kFirst | kLast | kInvalid, 0u, 0u, 0u);
    }
};
template <> struct RecSrc<1> {
    const uint2* r;
    const int32_t* pay;
    __device__ __forceinline__ uint4 ld(int pos, int e) const {
        if (pos < e) {
            const uint2 v = __ldg(r + pos);
            return make_uint4(static_cast<uint32_t>(__ldg(pay + pos)), v.x, v.y, 0u);
        }
        return make_uint4(kFirst | kLast | kInvalid, 0u, 0u, 0u);
    }
};
__device__ __forceinline__ void stage_tok_rows_spread(float* tok_s, const float* rows, int C, int SW, int hd,
                                                      uint64_t* tok_bar, int warp, int lane, int nw) {
    if (threadIdx.x == 0) mbar_arrive_tx(tok_bar, static_cast<uint32_t>(C * SW * 4));
    if (SW == hd) {
        if (threadIdx.x == 0) bulk_g2s(tok_s, rows, static_cast<uint32_t>(C * SW * 4), tok_bar);
    } else {
        for (int t = warp + nw * lane; t < C; t += nw * 32)
            bulk_g2s(tok_s + t * SW, rows + static_cast<int64_t>(t) * hd, static_cast<uint32_t>(SW * 4), tok_bar);
    }
}
struct Geo {
    int P, C, n, hd, NSL, SW, K, TU, tok_bytes;
};
constexpr int gx_minb(int nw) {
    return (8 * GX_MINB) / nw < 1 ? 1 : ((8 * GX_MINB) / nw > 32 / nw ? 32 / nw : (8 * GX_MINB) / nw);
}

template <typename E, typename G, int NW, int REC, bool kW64>
__global__ void __launch_bounds__(NW * 32, gx_minb(NW)) drgds_kernel(
    const E* __restrict__ bank, G* __restrict__ grad, const float* __restrict__ gr, int64_t gr_step_rows,
    const void* __restrict__ rec, const int32_t* __restrict__ spay, int64_t rec_chunk0,
    const int32_t* __restrict__ tb, float* __restrict__ dots, int64_t plane, int ti, Geo g, int R,
    const E* __restrict__ m0, int m0_rows, G* __restrict__ harv) {
    static_assert(kW64 || (std::is_same<E, __nv_bfloat16>::value && std::is_same<G, __nv_bfloat16>::value),
                  "float32 rows use 64-bit row offsets");
    using RowT = typename Row4<E>::T;
    using RowG = typename Row4<G>::T;
    extern __shared__ __align__(128) unsigned char smem_g[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned ub = blockIdx.x;
    const int cr = static_cast<int>(ub % static_cast<unsigned>(g.K));
    ub /= static_cast<unsigned>(g.K);
    const int sl = static_cast<int>(ub % static_cast<unsigned>(g.NSL));
    const int p = static_cast<int>(ub / static_cast<unsigned>(g.NSL));
    const int64_t chunk = static_cast<int64_t>(ti) * g.P + p;
    const int SW = g.SW, C = g.C, hd = g.hd;
    float* tok_s = reinterpret_cast<float*>(smem_g);
    uint4* rec_s = reinterpret_cast<uint4*>(smem_g + g.tok_bytes) + warp * 64;
    uint64_t* tok_bar = reinterpret_cast<uint64_t*>(smem_g + g.tok_bytes + NW * 64 * sizeof(uint4));
    uint32_t* m0_s = reinterpret_cast<uint32_t*>(smem_g + g.tok_bytes + NW * 64 * sizeof(uint4) + 16) + warp * 64;  // DR
    const int32_t* tbc = tb + chunk * (g.TU + 1);
    const int tile = cr * NW + warp;
    const int s = __ldg(tbc + tile), e = __ldg(tbc + tile + 1);
    if (threadIdx.x == 0) mbar_init(tok_bar, 1);
    fence_mbar_init();
    __syncthreads();
    stage_tok_rows_spread(tok_s, gr + (static_cast<int64_t>(ti) * gr_step_rows + static_cast<int64_t>(p) * C) * hd +
                                     static_cast<int64_t>(sl) * SW, C, SW, hd, tok_bar, warp, lane, NW);
    RecSrc<REC> kr;
    if constexpr (REC == 0) {
        kr.r = reinterpret_cast<const uint4*>(rec) + (chunk - rec_chunk0) * g.n;
        kr.pay = nullptr;
    } else {
        kr.r = reinterpret_cast<const uint2*>(rec) + (chunk - rec_chunk0) * g.n;
        kr.pay = spay + chunk * g.n;
    }
    const int c4 = 4 * lane;
    const bool on = c4 < SW && sl * SW + c4 < hd;
    const int coff = on ? c4 : 0;
    const E* const bank_col = bank + static_cast<int64_t>(sl) * SW + coff;
    G* const grad_col = grad + static_cast<int64_t>(sl) * SW + coff;
    const E* const m0_col = m0 + static_cast<int64_t>(sl) * SW + coff;                     // DR
    G* const harv_col = harv + static_cast<int64_t>(sl) * SW + coff;                       // DR
    float* const dots_sl = dots + static_cast<int64_t>(sl) * plane + chunk * (static_cast<int64_t>(C) * R);
    uint4 r0 = kr.ld(s + lane, e);
    uint4 r1 = kr.ld(s + 32 + lane, e);
    uint4 r2 = kr.ld(s + 64 + lane, e);
    uint4 r3 = kr.ld(s + 96 + lane, e);
    const int pfw = SW;
    auto stl = [&](const uint4& r) { return (r.x & (kStale | kInvalid)) == kStale; };   // DR
    auto pf_b = [&](const uint4& r) {
        if ((r.x & (kFirst | kInvalid)) == kFirst) {
            if (stl(r)) {
                prefetch_l2(m0 + static_cast<uint64_t>(r.y % static_cast<uint32_t>(m0_rows)) * static_cast<uint32_t>(hd) +
                            static_cast<int64_t>(sl) * SW, pfw * static_cast<int>(sizeof(E)));
            } else {
                prefetch_l2(bank + static_cast<uint64_t>(r.y) * static_cast<uint32_t>(hd) + static_cast<int64_t>(sl) * SW,
                            pfw * static_cast<int>(sizeof(E)));
            }
        }
    };
    auto pf_g = [&](const uint4& r) {
        if ((r.x & (kLast | kInvalid)) == kLast) {
            prefetch_l2((stl(r) ? harv : grad) + static_cast<uint64_t>(r.y) * static_cast<uint32_t>(hd) +
                            static_cast<int64_t>(sl) * SW, pfw * static_cast<int>(sizeof(G)));
        }
    };
    auto stage = [&](int buf, const uint4& r) {
        const uint32_t px = r.x;
        const uint32_t tk = (px >> 9) & 0xFFu;
        const uint32_t oidx = (tk * static_cast<uint32_t>(R) + (px & 0xFFu)) | ((px & kInvalid) ? 0x80000000u : 0u);
        rec_s[buf * 32 + lane] = make_uint4(static_cast<uint32_t>(min(static_cast<int>(tk), C - 1) * SW) * 4u, r.z,
                                            rec_val<kW64>(r.y, hd), oidx);
        uint32_t mv = 0u;
        if (stl(r)) mv = rec_val<kW64>(r.y % static_cast<uint32_t>(m0_rows), hd);
        m0_s[buf * 32 + lane] = mv;                                                         // DR
    };
    auto mask_vf = [&](const uint4& r) { return __ballot_sync(kFull, (r.x & (kFirst | kInvalid)) == kFirst); };
    auto mask_af = [&](const uint4& r) { return __ballot_sync(kFull, (r.x & kFirst) != 0u); };
    auto mask_vl = [&](const uint4& r) { return __ballot_sync(kFull, (r.x & (kLast | kInvalid)) == kLast); };
    auto mask_st = [&](const uint4& r) { return __ballot_sync(kFull, stl(r)); };            // DR

    stage(0, r0);
    uint32_t vf0 = mask_vf(r0), af0 = mask_af(r0), vl0 = mask_vl(r0), st0 = mask_st(r0);
    __syncwarp();
    pf_b(r0);
    pf_g(r0);
    pf_b(r1);
    pf_g(r1);
    DR_SM90(asm volatile("griddepcontrol.wait;" ::: "memory"));
    DR_SM90(asm volatile("griddepcontrol.launch_dependents;" ::: "memory"));
    RowT mb[8];
    RowG gb[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint64_t ro = rec_row<kW64>(rec_s[j].z, hd);
        const uint64_t mo = rec_row<kW64>(m0_s[j], hd);
        const bool sj = (st0 >> j) & 1u;
        mb[j] = ((vf0 >> j) & 1u) ? (sj ? GX_LD(RowT, m0_col + mo) : GX_LD(RowT, bank_col + ro)) : make_zero_row<RowT>();
        gb[j] = ((vl0 >> j) & 1u) ? (sj ? GX_LD(RowG, harv_col + ro) : GX_LD(RowG, grad_col + ro)) : make_zero_row<RowG>();
    }
    const uint32_t ztok = mbar_wait_dep(tok_bar, 0u);
    const unsigned char* tok = reinterpret_cast<const unsigned char*>(tok_s + ztok + coff);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 mrow = make_float4(0.f, 0.f, 0.f, 0.f);
    const int nb = (e - s + 31) >> 5;
    for (int bi = 0; bi < nb; ++bi) {
        if (bi > 0) {
            r1 = r2;
            r2 = r3;
            r3 = kr.ld(s + 32 * (bi + 3) + lane, e);
            pf_b(r1);
            pf_g(r1);
        }
        __syncwarp();
        stage((bi + 1) & 1, r1);
        const uint32_t vf1 = mask_vf(r1), af1 = mask_af(r1), vl1 = mask_vl(r1), st1 = mask_st(r1);
        __syncwarp();
        const uint4* rc = rec_s + (bi & 1) * 32;
        const uint4* rn = rec_s + ((bi + 1) & 1) * 32;
        const uint32_t* mc = m0_s + (bi & 1) * 32;
        const uint32_t* mn = m0_s + ((bi + 1) & 1) * 32;
        const int pos0 = s + 32 * bi;
        const int kend = min(32, e - pos0);
#pragma unroll 1
        for (int k8 = 0; k8 < kend; k8 += 8) {
            const uint4* rq_n = rc;
            const uint32_t* mq_n = mc;
            uint32_t fn8 = 0u, ln8 = 0u, sn8 = 0u;
            if (k8 + 8 < kend) {
                rq_n = rc + k8 + 8;
                mq_n = mc + k8 + 8;
                fn8 = vf0 >> (k8 + 8);
                ln8 = vl0 >> (k8 + 8);
                sn8 = st0 >> (k8 + 8);
            } else if (bi + 1 < nb) {
                rq_n = rn;
                mq_n = mn;
                fn8 = vf1;
                ln8 = vl1;
                sn8 = st1;
            }
            const uint4* rq = rc + k8;
            const uint32_t a8 = af0 >> k8, l8 = vl0 >> k8, s8 = st0 >> k8;
            const bool anyst_n = (sn8 & 0xFFu) != 0u;
            float pd[8];
#define DR_REFILL(j)                                                                                           \
            {                                                                                                  \
                const uint64_t no = rec_row<kW64>(rq_n[j].z, hd);                                              \
                if (!anyst_n) {                                                                                \
                    mb[j] = ((fn8 >> (j)) & 1u) ? GX_LD(RowT, bank_col + no) : make_zero_row<RowT>();          \
                    gb[j] = ((ln8 >> (j)) & 1u) ? GX_LD(RowG, grad_col + no) : make_zero_row<RowG>();          \
                } else {                                                                                       \
                    const uint64_t nm = rec_row<kW64>(mq_n[j], hd);                                            \
                    const bool sj = (sn8 >> (j)) & 1u;                                                         \
                    mb[j] = ((fn8 >> (j)) & 1u) ? (sj ? GX_LD(RowT, m0_col + nm) : GX_LD(RowT, bank_col + no))  \
                                                : make_zero_row<RowT>();                                       \
                    gb[j] = ((ln8 >> (j)) & 1u) ? (sj ? GX_LD(RowG, harv_col + no) : GX_LD(RowG, grad_col + no)) \
                                                : make_zero_row<RowG>();                                       \
                }                                                                                              \
            }
            if ((a8 & l8 & 0xFFu) == 0xFFu) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint4 rv = rq[j];
                    const float4 x = *reinterpret_cast<const float4*>(tok + rv.x);
                    const float4 m = cvt4(mb[j]);
                    const float sc = __uint_as_float(rv.y);
                    float4 a;
                    a.x = fmaf(sc, x.x, 0.f);
                    a.y = fmaf(sc, x.y, 0.f);
                    a.z = fmaf(sc, x.z, 0.f);
                    a.w = fmaf(sc, x.w, 0.f);
                    pd[j] = on ? __fmaf_rn(x.w, m.w, __fmaf_rn(x.z, m.z, __fmaf_rn(x.y, m.y, __fmul_rn(x.x, m.x))))
                               : 0.f;
                    const float4 gv = cvt4(gb[j]);
                    float4 o;
                    o.x = gv.x + a.x;
                    o.y = gv.y + a.y;
                    o.z = gv.z + a.z;
                    o.w = gv.w + a.w;
                    if (on) st4((((s8 >> j) & 1u) ? harv_col : grad_col) + rec_row<kW64>(rv.z, hd), o);
                    DR_REFILL(j)
                    if (j == 7) {
                        mrow = m;
                        acc = a;
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint4 rr = rq[j];
                    const float4 x = *reinterpret_cast<const float4*>(tok + rr.x);
                    if ((a8 >> j) & 1u) {
                        mrow = cvt4(mb[j]);
                        acc = make_float4(0.f, 0.f, 0.f, 0.f);
                    }
                    const float sc = __uint_as_float(rr.y);
                    acc.x = fmaf(sc, x.x, acc.x);
                    acc.y = fmaf(sc, x.y, acc.y);
                    acc.z = fmaf(sc, x.z, acc.z);
                    acc.w = fmaf(sc, x.w, acc.w);
                    pd[j] = on ? __fmaf_rn(x.w, mrow.w, __fmaf_rn(x.z, mrow.z, __fmaf_rn(x.y, mrow.y,
                                                                                          __fmul_rn(x.x, mrow.x))))
                               : 0.f;
                    if ((l8 >> j) & 1u) {
                        const float4 gv = cvt4(gb[j]);
                        float4 o;
                        o.x = gv.x + acc.x;
                        o.y = gv.y + acc.y;
                        o.z = gv.z + acc.z;
                        o.w = gv.w + acc.w;
                        if (on) st4((((s8 >> j) & 1u) ? harv_col : grad_col) + rec_row<kW64>(rr.z, hd), o);
                    }
                    DR_REFILL(j)
                }
            }
#undef DR_REFILL
            const bool h4 = (lane >> 4) & 1, h3 = (lane >> 3) & 1, h2 = (lane >> 2) & 1;
            float a4[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float keep = h4 ? pd[i + 4] : pd[i];
                const float send = h4 ? pd[i] : pd[i + 4];
                a4[i] = keep + __shfl_xor_sync(kFull, send, 16);
            }
            float a2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float keep = h3 ? a4[i + 2] : a4[i];
                const float send = h3 ? a4[i] : a4[i + 2];
                a2[i] = keep + __shfl_xor_sync(kFull, send, 8);
            }
            float a1;
            {
                const float keep = h2 ? a2[1] : a2[0];
                const float send = h2 ? a2[0] : a2[1];
                a1 = keep + __shfl_xor_sync(kFull, send, 4);
            }
            a1 += __shfl_xor_sync(kFull, a1, 2);
            a1 += __shfl_xor_sync(kFull, a1, 1);
            const int kk = k8 + ((lane >> 2) & 7);
            if ((lane & 3) == 0 && pos0 + kk < e) {
                const uint32_t w = rc[kk].w;
                dots_sl[w & 0x7FFFFFFFu] = (w & 0x80000000u) ? 0.f : a1;
            }
        }
        vf0 = vf1;
        af0 = af1;
        vl0 = vl1;
        st0 = st1;
    }
    (void)mbar_wait_dep(tok_bar, 0u);
}
"""

_HOST = r"""
template <typename K, typename... Args>
void dr_launch(K kernel, int blocks, int threads, size_t smem, bool pdl, Args... args) {
    if (sdm_plancap::take(kernel, dim3(blocks), dim3(threads), smem, args...)) return;
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    if (pdl) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(blocks);
        cfg.blockDim = dim3(threads);
        cfg.dynamicSmemBytes = smem;
        cfg.stream = st;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
        return;
    }
    kernel<<<blocks, threads, smem, st>>>(args...);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
bool aligned16(const at::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; }
}  // namespace

void dr_prep_k(at::Tensor kpay, at::Tensor k_idx, at::Tensor stale_k, at::Tensor k_val, at::Tensor logk,
               at::Tensor beta, at::Tensor cpe, at::Tensor rec, at::Tensor tiles, int64_t L, at::Tensor write_w,
               at::Tensor nost) {
    const at::cuda::CUDAGuard guard(kpay.device());
    TORCH_CHECK(kpay.dim() == 2 && kpay.scalar_type() == at::kInt && kpay.is_contiguous(), "dr_prep_k: kpay [N, n]");
    const int64_t N = kpay.size(0), n = kpay.size(1);
    TORCH_CHECK(stale_k.dim() == 2 && stale_k.scalar_type() == at::kByte && stale_k.is_contiguous(), "dr_prep_k: stale_k");
    const int64_t W = stale_k.size(1);
    TORCH_CHECK(W >= 1 && n % W == 0 && n >= 1 && n <= 8192 && stale_k.numel() == N * n, "dr_prep_k: shapes");
    const int64_t C = n / W;
    TORCH_CHECK(k_idx.numel() == N * n && k_val.numel() == N * n && logk.numel() == N * n && cpe.numel() == N * n &&
                beta.numel() == N * C && write_w.numel() == N * n && nost.numel() == N * n, "dr_prep_k: sizes");
    TORCH_CHECK(k_idx.is_contiguous() && k_val.is_contiguous() && logk.is_contiguous() && beta.is_contiguous() &&
                cpe.is_contiguous() && write_w.is_contiguous() && nost.is_contiguous() && rec.is_contiguous() &&
                tiles.is_contiguous(), "dr_prep_k: contiguous operands");
    TORCH_CHECK(logk.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat &&
                write_w.scalar_type() == at::kFloat && nost.scalar_type() == at::kByte &&
                cpe.scalar_type() == k_val.scalar_type() &&
                (k_val.scalar_type() == at::kBFloat16 || k_val.scalar_type() == at::kFloat) &&
                (k_idx.scalar_type() == at::kInt || k_idx.scalar_type() == at::kLong), "dr_prep_k: dtypes");
    TORCH_CHECK(rec.scalar_type() == at::kInt && rec.numel() == N * n * 4 && aligned16(rec), "dr_prep_k: rec");
    TORCH_CHECK(L >= 1 && tiles.scalar_type() == at::kInt && tiles.dim() == 2 && tiles.size(0) == N &&
                tiles.size(1) == (n + L - 1) / L + 1, "dr_prep_k: tiles [N, ceil(n / L) + 1]");
    if (N == 0) return;
    const int TU = static_cast<int>(tiles.size(1) - 1);
    const size_t smem = 3 * n * sizeof(int) + PREP_T * sizeof(int) + ((n + 15) / 16) * 16;
    auto go = [&](auto idx_tag, auto val_tag) {
        using IdxT = decltype(idx_tag);
        using ValT = decltype(val_tag);
        auto kern = dr_prep_k_kernel<IdxT, ValT>;
        set_smem(kern, smem);
        kern<<<static_cast<unsigned>(N), PREP_T, smem, at::cuda::getCurrentCUDAStream()>>>(
            kpay.data_ptr<int32_t>(), reinterpret_cast<const IdxT*>(k_idx.data_ptr()), stale_k.data_ptr<uint8_t>(),
            reinterpret_cast<const ValT*>(k_val.data_ptr()), logk.data_ptr<float>(), beta.data_ptr<float>(),
            reinterpret_cast<const ValT*>(cpe.data_ptr()), reinterpret_cast<int4*>(rec.data_ptr<int32_t>()),
            tiles.data_ptr<int32_t>(), write_w.data_ptr<float>(), nost.data_ptr<uint8_t>(), static_cast<int>(n),
            static_cast<int>(C), static_cast<int>(W), static_cast<int>(L), TU);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    const bool i64 = k_idx.scalar_type() == at::kLong, bf = k_val.scalar_type() == at::kBFloat16;
    if (i64) { if (bf) go(int64_t{}, __nv_bfloat16{}); else go(int64_t{}, float{}); }
    else { if (bf) go(int32_t{}, __nv_bfloat16{}); else go(int32_t{}, float{}); }
}

void dr_prep_q(at::Tensor spay_q, at::Tensor q_idx, at::Tensor stale_q, at::Tensor qrec16, at::Tensor tiles) {
    const at::cuda::CUDAGuard guard(spay_q.device());
    TORCH_CHECK(spay_q.dim() == 2 && spay_q.scalar_type() == at::kInt && spay_q.is_contiguous(), "dr_prep_q: spay_q");
    const int64_t N = spay_q.size(0), n = spay_q.size(1);
    TORCH_CHECK(stale_q.dim() == 2 && stale_q.scalar_type() == at::kByte && stale_q.is_contiguous(), "dr_prep_q: stale_q");
    const int64_t R = stale_q.size(1);
    TORCH_CHECK(R >= 1 && n % R == 0 && n >= 1 && n <= 8192 && stale_q.numel() == N * n && q_idx.numel() == N * n &&
                q_idx.is_contiguous() && (q_idx.scalar_type() == at::kInt || q_idx.scalar_type() == at::kLong),
                "dr_prep_q: shapes");
    TORCH_CHECK(qrec16.numel() == 0 || (qrec16.scalar_type() == at::kInt && qrec16.numel() == N * n * 4 &&
                                        qrec16.is_contiguous()), "dr_prep_q: qrec16 [N, n, 4] or empty");
    TORCH_CHECK(tiles.scalar_type() == at::kInt && tiles.dim() == 2 && tiles.size(0) == N && tiles.size(1) >= 2 &&
                tiles.is_contiguous(), "dr_prep_q: tiles [N, TU + 1]");
    if (N == 0) return;
    const int TU = static_cast<int>(tiles.size(1) - 1);
    const size_t smem = 3 * n * sizeof(int) + PREP_T * sizeof(int) + ((n + 15) / 16) * 16;
    int32_t* q16 = qrec16.numel() ? qrec16.data_ptr<int32_t>() : nullptr;
    auto go = [&](auto idx_tag) {
        using IdxT = decltype(idx_tag);
        auto kern = dr_prep_q_kernel<IdxT>;
        set_smem(kern, smem);
        kern<<<static_cast<unsigned>(N), PREP_T, smem, at::cuda::getCurrentCUDAStream()>>>(
            spay_q.data_ptr<int32_t>(), reinterpret_cast<const IdxT*>(q_idx.data_ptr()), stale_q.data_ptr<uint8_t>(),
            q16, tiles.data_ptr<int32_t>(), static_cast<int>(n), static_cast<int>(R), TU);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (q_idx.scalar_type() == at::kLong) go(int64_t{}); else go(int32_t{});
}

void dr_add(at::Tensor grad, at::Tensor harv) {
    const at::cuda::CUDAGuard guard(grad.device());
    TORCH_CHECK(grad.sizes() == harv.sizes() && grad.scalar_type() == harv.scalar_type() && grad.is_contiguous() &&
                harv.is_contiguous() && grad.numel() % 4 == 0 && aligned16(grad) && aligned16(harv) &&
                (grad.scalar_type() == at::kBFloat16 || grad.scalar_type() == at::kFloat), "dr_add: operands");
    const int64_t n4 = grad.numel() / 4;
    if (n4 == 0) return;
    const int blocks = static_cast<int>(std::min<int64_t>((n4 + 255) / 256, 65536));
    if (grad.scalar_type() == at::kBFloat16) {
        dr_add_kernel<__nv_bfloat16><<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<__nv_bfloat16*>(grad.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(harv.data_ptr()), n4);
    } else {
        dr_add_kernel<float><<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(grad.data_ptr<float>(),
                                                                                   harv.data_ptr<float>(), n4);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
size_t drpa_smem(int C, int nw, int D, size_t rowg, size_t rows) {
    return static_cast<size_t>(C) * 32 * sizeof(float4) + ((C + 3) & ~3) * sizeof(float) +
           static_cast<size_t>(nw) * D * 32 * (rowg + rows) + static_cast<size_t>(nw) * 64 * (sizeof(int4) + sizeof(int));
}
void drpa_run(at::Tensor grad, at::Tensor bank, at::Tensor snap, at::Tensor dva, at::Tensor beta, at::Tensor kpay,
              at::Tensor rec, at::Tensor out_eff, at::Tensor out_g, int64_t ti, int64_t P, int64_t C, int64_t W,
              int64_t L, int64_t nw, int64_t depth, at::Tensor bpre, at::Tensor m0, at::Tensor harv, at::Tensor tiles,
              bool pdl) {
    const at::cuda::CUDAGuard guard(bank.device());
    const bool bf = bank.scalar_type() == at::kBFloat16;
    TORCH_CHECK((bf || bank.scalar_type() == at::kFloat) && grad.scalar_type() == bank.scalar_type() &&
                snap.scalar_type() == bank.scalar_type() && m0.scalar_type() == bank.scalar_type() &&
                harv.scalar_type() == bank.scalar_type(), "drpa: bank, grad, snapshot, M0 and harvest of one dtype (bf16 / f32)");
    TORCH_CHECK(grad.dim() == 2 && bank.dim() == 2 && grad.sizes() == bank.sizes() && harv.sizes() == bank.sizes() &&
                m0.dim() == 2 && m0.size(1) == bank.size(1) && m0.size(0) >= 1 && m0.size(0) < (int64_t(1) << 31),
                "drpa: [slots, hd] operands, M0 [rows, hd]");
    TORCH_CHECK(!bf || grad.numel() < (int64_t(1) << 32), "drpa: bf16 banks below 2^32 elements");
    const int64_t hd64 = bank.size(1);
    TORCH_CHECK(hd64 > 0 && hd64 < (int64_t(1) << 20) && hd64 % (bf ? 8 : 4) == 0, "drpa: head_dim");
    const int hd = static_cast<int>(hd64);
    const int n = static_cast<int>(kpay.size(1));
    TORCH_CHECK(kpay.dim() == 2 && C <= 256 && n == C * W, "drpa: kpay [N, C * W]");
    const int nsl = 1 + (hd - 1) / 128;
    const int slw = hd / nsl;
    TORCH_CHECK(slw * nsl == hd && slw % (bf ? 8 : 4) == 0, "drpa: equal 16-byte slices");
    TORCH_CHECK(dva.scalar_type() == at::kFloat && dva.is_contiguous() && rec.scalar_type() == at::kInt &&
                rec.numel() == kpay.numel() * 4 && kpay.scalar_type() == at::kInt && beta.scalar_type() == at::kFloat,
                "drpa: operand dtypes");
    TORCH_CHECK(grad.size(0) < (int64_t(1) << 31), "drpa: rows fit 31 bits");
    for (const at::Tensor* t : {&grad, &bank, &snap, &kpay, &rec, &beta, &out_eff, &out_g, &m0, &harv, &tiles, &bpre})
        TORCH_CHECK(t->is_contiguous() && t->device() == bank.device(), "drpa: contiguous operands on the bank's device");
    TORCH_CHECK(aligned16(grad) && aligned16(bank) && aligned16(snap) && aligned16(dva) && aligned16(rec) &&
                aligned16(m0) && aligned16(harv), "drpa: 16-byte aligned rows");
    TORCH_CHECK(bpre.scalar_type() == at::kInt && bpre.numel() == kpay.size(0) * ((n + 31) / 32 + 1), "drpa: bpre");
    TORCH_CHECK(L >= 1 && L <= n && nw >= 1 && nw <= 8 && depth == 16, "drpa: L, nw <= 8, depth 16");
    const int64_t tiles64 = (static_cast<int64_t>(n) + L - 1) / L;
    TORCH_CHECK(tiles.scalar_type() == at::kInt && tiles.dim() == 2 && tiles.size(0) == kpay.size(0) &&
                tiles.size(1) == tiles64 + 1, "drpa: tiles [N, ceil(n / L) + 1]");
    const int64_t ctas64 = (tiles64 + nw - 1) / nw;
    TORCH_CHECK(P * nsl * ctas64 < (int64_t(1) << 31), "drpa: grid");
    TORCH_CHECK(kpay.size(0) >= (ti + 1) * P && dva.numel() >= (ti + 1) * P * C * hd && beta.numel() >= (ti + 1) * P * C &&
                snap.numel() / hd >= (ti + 1) * P * static_cast<int64_t>(n), "drpa: step ", ti, " out of range");
    const int64_t planes = nsl;
    TORCH_CHECK(out_eff.numel() == out_g.numel() && out_eff.numel() % planes == 0 &&
                out_eff.numel() / planes >= (ti + 1) * P * n && out_eff.scalar_type() == at::kFloat &&
                out_g.scalar_type() == at::kFloat, "drpa: output planes");
    const size_t rowg = bf ? sizeof(uint2) : sizeof(float4);
    const size_t smem = drpa_smem(static_cast<int>(C), static_cast<int>(nw), static_cast<int>(depth), rowg, rowg);
    TORCH_CHECK(smem <= static_cast<size_t>(optin_of(bank.device().index())), "drpa: shared memory");
    const int blocks = static_cast<int>(P * nsl * ctas64);
    if (blocks == 0) return;
    const int64_t plane = out_eff.numel() / planes;
    auto go = [&](auto kern, auto e_tag) {
        using E = decltype(e_tag);
        set_smem(kern, smem);
        dr_launch(kern, blocks, static_cast<int>(nw) * 32, smem, pdl, reinterpret_cast<E*>(grad.data_ptr()),
                  reinterpret_cast<E*>(bank.data_ptr()), reinterpret_cast<const E*>(snap.data_ptr()),
                  static_cast<const float*>(dva.data_ptr<float>()), static_cast<const float*>(beta.data_ptr<float>()),
                  static_cast<const int32_t*>(kpay.data_ptr<int32_t>()),
                  reinterpret_cast<const int4*>(rec.data_ptr<int32_t>()), out_eff.data_ptr<float>(),
                  out_g.data_ptr<float>(), plane, static_cast<int>(ti), static_cast<int>(P), static_cast<int>(C),
                  static_cast<int>(W), n, hd, nsl, slw, static_cast<int>(ctas64), static_cast<int>(L),
                  static_cast<const int32_t*>(bpre.data_ptr<int32_t>()), pdl ? 1 : 0,
                  reinterpret_cast<const E*>(m0.data_ptr()), static_cast<int>(m0.size(0)),
                  reinterpret_cast<E*>(harv.data_ptr()), static_cast<const int32_t*>(tiles.data_ptr<int32_t>()),
                  static_cast<int>(tiles64));
    };
    if (bf) {
        go(&drpa_kernel<__nv_bfloat16, __nv_bfloat16, false, 16, 256>, __nv_bfloat16{});
    } else {
        go(&drpa_kernel<float, float, true, 16, 256>, float{});
    }
}
constexpr uint64_t kDrpaMagic = 0x3150414452445241ull;
constexpr int kDrTiParam = 10;
struct DrpaPlan {
    uint64_t magic;
    int32_t device;
    int32_t pdl;
    int64_t ti_max;
    sdm_plancap::Launch cap;
};
int64_t drpa_plan_launch(const void* bytes, int64_t nbytes, int64_t ti, int64_t pdl, void* stream) {
    (void)pdl;
    DrpaPlan pl;
    if (!sdm_plancap::from_bytes(pl, bytes, nbytes, kDrpaMagic)) return -1;
    if (ti < 0 || ti > pl.ti_max) return -2;
    if (pl.cap.set == 0) return 0;
    if (sdm_plancap::current_device() != pl.device) return -5;
    int* tip = sdm_plancap::param<int>(pl.cap, kDrTiParam);
    if (tip == nullptr) return -7;
    *tip = static_cast<int>(ti);
    return sdm_plancap::launch(pl.cap, pl.pdl != 0, static_cast<cudaStream_t>(stream));
}
}  // namespace

void drpa(at::Tensor grad, at::Tensor bank, at::Tensor snap, at::Tensor dva, at::Tensor beta, at::Tensor kpay,
          at::Tensor rec, at::Tensor out_eff, at::Tensor out_g, int64_t ti, int64_t P, int64_t C, int64_t W, int64_t L,
          int64_t nw, int64_t depth, at::Tensor bpre, at::Tensor m0, at::Tensor harv, at::Tensor tiles, bool pdl) {
    drpa_run(grad, bank, snap, dva, beta, kpay, rec, out_eff, out_g, ti, P, C, W, L, nw, depth, bpre, m0, harv, tiles, pdl);
}
at::Tensor drpa_plan(at::Tensor grad, at::Tensor bank, at::Tensor snap, at::Tensor dva, at::Tensor beta,
                     at::Tensor kpay, at::Tensor rec, at::Tensor out_eff, at::Tensor out_g, int64_t ti_max, int64_t P,
                     int64_t C, int64_t W, int64_t L, int64_t nw, int64_t depth, at::Tensor bpre, at::Tensor m0,
                     at::Tensor harv, at::Tensor tiles, bool pdl) {
    TORCH_CHECK(ti_max >= 0 && ti_max < (int64_t(1) << 31), "drpa_plan: ti_max");
    DrpaPlan pl;
    std::memset(&pl, 0, sizeof(pl));
    {
        sdm_plancap::Scope scope(&pl.cap);
        drpa_run(grad, bank, snap, dva, beta, kpay, rec, out_eff, out_g, ti_max, P, C, W, L, nw, depth, bpre, m0, harv,
                 tiles, pdl);
    }
    pl.magic = kDrpaMagic;
    pl.device = static_cast<int32_t>(bank.get_device());
    pl.pdl = pdl ? 1 : 0;
    pl.ti_max = ti_max;
    TORCH_CHECK(pl.cap.set == 0 || sdm_plancap::param<int>(pl.cap, kDrTiParam) != nullptr, "drpa_plan: parameters");
    return sdm_plancap::to_tensor(pl);
}
int64_t drpa_launch_addr() { return reinterpret_cast<int64_t>(&drpa_plan_launch); }

namespace {
void drgds_run(at::Tensor bank, at::Tensor grad, at::Tensor gr, int64_t gr_step_rows, at::Tensor rec, at::Tensor spay,
               at::Tensor tb, at::Tensor dots, int64_t ti, int64_t P, int64_t C, int64_t R, int64_t K, int64_t nw,
               int64_t pdl, at::Tensor m0, at::Tensor harv) {
    const at::cuda::CUDAGuard guard(bank.device());
    const bool bf = bank.scalar_type() == at::kBFloat16;
    TORCH_CHECK((bf || bank.scalar_type() == at::kFloat) && grad.scalar_type() == bank.scalar_type() &&
                m0.scalar_type() == bank.scalar_type() && harv.scalar_type() == bank.scalar_type(),
                "drgds: bank, grad, M0 and harvest of one dtype (bf16 / f32)");
    TORCH_CHECK(bank.dim() == 2 && bank.is_contiguous() && grad.is_contiguous() && harv.is_contiguous() &&
                m0.is_contiguous() && grad.sizes() == bank.sizes() && harv.sizes() == bank.sizes() && m0.dim() == 2 &&
                m0.size(1) == bank.size(1) && m0.size(0) >= 1, "drgds: [slots, hd] operands");
    TORCH_CHECK(bank.size(0) <= (int64_t(1) << 31) - 1 && bank.size(1) > 0 && bank.size(1) < (int64_t(1) << 20),
                "drgds: bank shape");
    const int hd = static_cast<int>(bank.size(1));
    const int NSL = 1 + (hd - 1) / 128;
    TORCH_CHECK(hd % NSL == 0 && (hd / NSL) % 4 == 0, "drgds: regular slices only");
    const int SW = hd / NSL;
    const bool w64 = !bf || bank.numel() >= (int64_t(1) << 32);
    TORCH_CHECK(!w64 || !bf, "drgds: bf16 banks below 2^32 elements");
    TORCH_CHECK(gr.scalar_type() == at::kFloat && gr.is_contiguous(), "drgds: grad_readings f32 contiguous");
    TORCH_CHECK(aligned16(bank) && aligned16(grad) && aligned16(gr) && aligned16(m0) && aligned16(harv),
                "drgds: 16-byte alignment");
    TORCH_CHECK(dots.is_contiguous() && dots.scalar_type() == at::kFloat, "drgds: dots");
    TORCH_CHECK(tb.is_contiguous() && tb.scalar_type() == at::kInt && tb.dim() == 2, "drgds: tiles");
    TORCH_CHECK(nw == 4 || nw == 8 || nw == 16, "drgds: warps");
    TORCH_CHECK(C >= 1 && C <= 256 && R >= 1 && R <= 256, "drgds: chunk / read width");
    const int64_t N = tb.size(0);
    const int n = static_cast<int>(C * R);
    TORCH_CHECK(rec.scalar_type() == at::kInt && rec.is_contiguous() && rec.dim() == 3 && rec.size(1) == n &&
                (rec.size(2) == 4 || rec.size(2) == 2) && (rec.size(0) == N || rec.size(0) == P), "drgds: records");
    const int REC = rec.size(2) == 4 ? 0 : 1;
    TORCH_CHECK(!w64 || REC == 1, "drgds: float32 rows read 8-byte records");
    TORCH_CHECK(REC == 0 || (spay.scalar_type() == at::kInt && spay.is_contiguous() && spay.numel() == N * n),
                "drgds: rec8 needs spay_q");
    const int64_t rec_chunk0 = rec.size(0) == N ? 0 : ti * P;
    const int64_t plane = N * static_cast<int64_t>(n);
    TORCH_CHECK(dots.numel() == plane * NSL, "drgds: dots planes");
    const int TU = static_cast<int>(tb.size(1)) - 1;
    TORCH_CHECK(TU == K * nw, "drgds: tiles");
    TORCH_CHECK(ti >= 0 && P >= 1 && (ti + 1) * P <= N && N < (int64_t(1) << 31), "drgds: step out of range");
    TORCH_CHECK(gr_step_rows >= 0 && gr.numel() >= (ti * gr_step_rows + P * C) * hd, "drgds: grad_readings");
    for (const at::Tensor* t : {&grad, &gr, &rec, &tb, &dots, &m0, &harv})
        TORCH_CHECK(t->device() == bank.device(), "drgds: all operands on the bank's device");
    Geo g;
    g.P = static_cast<int>(P);
    g.C = static_cast<int>(C);
    g.n = n;
    g.hd = hd;
    g.NSL = NSL;
    g.SW = SW;
    g.K = static_cast<int>(K);
    g.TU = TU;
    g.tok_bytes = ((static_cast<int>(C) * SW * 4 + 64) + 127) / 128 * 128;
    const size_t smem = static_cast<size_t>(g.tok_bytes) + static_cast<size_t>(nw) * 64 * sizeof(uint4) + 16 +
                        static_cast<size_t>(nw) * 64 * sizeof(uint32_t);
    const int64_t blocks64 = P * static_cast<int64_t>(NSL) * K;
    TORCH_CHECK(K >= 1 && blocks64 <= 0x7FFFFFFF, "drgds: grid");
    const int blocks = static_cast<int>(blocks64);
    const int32_t* sp = REC == 1 ? spay.data_ptr<int32_t>() : nullptr;
#define DRG_L(E_, NW_, REC_, W64_)                                                                \
    {                                                                                             \
        auto kf = drgds_kernel<E_, E_, NW_, REC_, W64_>;                                          \
        set_smem(kf, smem);                                                                       \
        dr_launch(kf, blocks, NW_ * 32, smem, pdl != 0, reinterpret_cast<const E_*>(bank.data_ptr()), \
                  reinterpret_cast<E_*>(grad.data_ptr()), static_cast<const float*>(gr.data_ptr<float>()), \
                  gr_step_rows, static_cast<const void*>(rec.data_ptr()), sp, rec_chunk0,         \
                  static_cast<const int32_t*>(tb.data_ptr<int32_t>()), dots.data_ptr<float>(), plane, \
                  static_cast<int>(ti), g, static_cast<int>(R), reinterpret_cast<const E_*>(m0.data_ptr()), \
                  static_cast<int>(m0.size(0)), reinterpret_cast<E_*>(harv.data_ptr()));          \
    }
#define DRG_LN(E_, REC_, W64_) { if (nw == 4) DRG_L(E_, 4, REC_, W64_) else if (nw == 16) DRG_L(E_, 16, REC_, W64_) else DRG_L(E_, 8, REC_, W64_) }
    if (blocks == 0) return;
    if (bf) {
        if (REC == 0) DRG_LN(__nv_bfloat16, 0, false) else DRG_LN(__nv_bfloat16, 1, false)
    } else {
        DRG_LN(float, 1, true)
    }
#undef DRG_LN
#undef DRG_L
}
constexpr uint64_t kDrgdsMagic = 0x3153444752445241ull;
constexpr int kDrgRecChunk0Param = 6;
struct DrgdsPlan {
    uint64_t magic;
    int32_t device;
    int32_t rec_per_step;
    int64_t ti_max, P;
    sdm_plancap::Launch cap;
};
int64_t drgds_plan_launch(const void* bytes, int64_t nbytes, int64_t ti, int64_t pdl, void* stream) {
    DrgdsPlan pl;
    if (!sdm_plancap::from_bytes(pl, bytes, nbytes, kDrgdsMagic)) return -1;
    if (ti < 0 || ti > pl.ti_max) return -2;
    if (pl.cap.set == 0) return 0;
    if (sdm_plancap::current_device() != pl.device) return -5;
    int* tip = sdm_plancap::param<int>(pl.cap, kDrTiParam);
    int64_t* r0p = sdm_plancap::param<int64_t>(pl.cap, kDrgRecChunk0Param);
    if (tip == nullptr || r0p == nullptr) return -7;
    *tip = static_cast<int>(ti);
    *r0p = pl.rec_per_step ? ti * pl.P : 0;
    return sdm_plancap::launch(pl.cap, pdl != 0, static_cast<cudaStream_t>(stream));
}
}  // namespace

void drgds(at::Tensor bank, at::Tensor grad, at::Tensor gr, int64_t gr_step_rows, at::Tensor rec, at::Tensor spay,
           at::Tensor tb, at::Tensor dots, int64_t ti, int64_t P, int64_t C, int64_t R, int64_t K, int64_t nw,
           int64_t pdl, at::Tensor m0, at::Tensor harv) {
    drgds_run(bank, grad, gr, gr_step_rows, rec, spay, tb, dots, ti, P, C, R, K, nw, pdl, m0, harv);
}
at::Tensor drgds_plan(at::Tensor bank, at::Tensor grad, at::Tensor gr, int64_t gr_step_rows, at::Tensor rec,
                      at::Tensor spay, at::Tensor tb, at::Tensor dots, int64_t ti_max, int64_t P, int64_t C, int64_t R,
                      int64_t K, int64_t nw, at::Tensor m0, at::Tensor harv) {
    TORCH_CHECK(ti_max >= 0 && ti_max < (int64_t(1) << 31), "drgds_plan: ti_max");
    DrgdsPlan pl;
    std::memset(&pl, 0, sizeof(pl));
    {
        sdm_plancap::Scope scope(&pl.cap);
        drgds_run(bank, grad, gr, gr_step_rows, rec, spay, tb, dots, ti_max, P, C, R, K, nw, 0, m0, harv);
    }
    pl.magic = kDrgdsMagic;
    pl.device = static_cast<int32_t>(bank.get_device());
    pl.rec_per_step = (rec.dim() == 3 && rec.size(0) != tb.size(0)) ? 1 : 0;
    pl.ti_max = ti_max;
    pl.P = P;
    TORCH_CHECK(pl.cap.set == 0 || (pl.cap.nparams == 16 && sdm_plancap::param<int>(pl.cap, kDrTiParam) != nullptr &&
                                    sdm_plancap::param<int64_t>(pl.cap, kDrgRecChunk0Param) != nullptr),
                "drgds_plan: parameters");
    return sdm_plancap::to_tensor(pl);
}
int64_t drgds_launch_addr() { return reinterpret_cast<int64_t>(&drgds_plan_launch); }
"""

_CUDA = (_HEAD.replace("@ROW_HELPERS@\n", ROW_HELPERS.lstrip("\n")) + _PREP + _PA + _GDS + _HOST)


@functools.cache
def _module():
    return load_cuda_extension(
        "sdm_dr_bwd",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=("dr_prep_k", "dr_prep_q", "dr_add", "drpa", "drpa_plan", "drpa_launch_addr", "drgds", "drgds_plan",
                   "drgds_launch_addr"),
        headers=headers(),
        extra_cuda_cflags=("-O3", "-lineinfo"),
    )


def device_ok(device) -> bool:
    """DR backward kernels run on the modern backend only (sm_90 / 100 / 103: griddepcontrol, bulk copies)."""
    try:
        return backend(device) == "modern"
    except RuntimeError:
        return False


def records_pa(kpay, k_idx, k_val, log_k, beta, cpe, stale_k, write_w, L):
    """Phase A records under DR (dr_prep_k): (rec int32 [N, n, 4], tiles int32 [N, ceil(n / L) + 1], nost uint8 [N * n]
    token-major mask of last_w == 0 entries). write_w (f32, token-major [N * C, W]) is zeroed in place on those entries."""
    n = kpay.shape[-1]
    kpay = kpay.reshape(-1, n)
    N = kpay.shape[0]
    rec = torch.empty(N, n, 4, device=kpay.device, dtype=torch.int32)
    tiles = torch.empty(N, -(-n // L) + 1, device=kpay.device, dtype=torch.int32)
    nost = torch.zeros(N * n, device=kpay.device, dtype=torch.uint8)
    W = stale_k.shape[-1]
    _module().dr_prep_k(kpay.contiguous(), k_idx.contiguous(), stale_k.reshape(-1, W).contiguous(), k_val.contiguous(),
                        log_k.contiguous(), beta.contiguous().view(-1), cpe.contiguous(), rec, tiles, int(L),
                        write_w.view(-1), nost)
    return rec, tiles, nost


def add_harvest(grad, harv) -> None:
    """grad := (harv == 0) ? grad : grad + harv, in place (dr_add)."""
    _module().dr_add(grad, harv)


def pa_plan(bank, C: int):
    """(warps per CTA, ring slots) of drpa for chunks of C tokens (grad + math rings), or None: the most of 8 .. 1 warps that fit
    with 16 slots (a stale group takes 2). Outputs depend on neither."""
    rb = 2 * (8 if bank.dtype == torch.bfloat16 else 16)

    def smem(w, d):
        return C * 512 + ((C + 3) // 4) * 16 + w * d * 32 * rb + w * 64 * 20
    cap = smem_cap(bank.device)
    nw = next((w for w in (8, 7, 6, 5, 4, 3, 2, 1) if smem(w, 16) <= cap), None)
    if nw is None:
        return None
    return nw, 16


class PhaseA:
    """drpa's per-step launcher (pa(ti)) and its bwd_steps_cuda plan (plan(ti_max) -> (plan, address))."""

    def __init__(self, grad, bank, snap, dva, beta, kpay, rec, out_eff, out_g, *, P, C, W, L, nw, depth, bpre, m0, harv,
                 tiles, pdl):
        self.args = (grad, bank, snap, dva, beta, kpay, rec, out_eff, out_g)
        self.geo = (int(P), int(C), int(W), int(L), int(nw), int(depth))
        self.tail = (bpre, m0, harv, tiles, bool(pdl))

    def __call__(self, ti: int) -> None:
        _module().drpa(*self.args, int(ti), *self.geo, *self.tail)

    def plan(self, ti_max: int):
        m = _module()
        return m.drpa_plan(*self.args, int(ti_max), *self.geo, *self.tail), int(m.drpa_launch_addr())


def make_gds(bank, grad_bank, harv, m0, grad_readings, spay_q, qrec, d_q_w, q_idx, stale_q, *, chunk_size, num_parallel,
             steps):
    """The DR GDS step launcher (drgds). Rewrites the read records' flag word IN PLACE (spay_q, and qrec word 0 when the
    16-byte records are given): op-internal saved tensors that this backward consumes once. qrec: Phase 1's tensor
    records (int32 [N, n, 4] or [N, n, 2]). Returns launch(ti, pdl=False) with plan(nsteps, pdl) / done() /
    pdl_capable, like gx_gds_cuda.make_gds."""
    from . import gx_gds_cuda as gxg
    n = spay_q.shape[-1]
    R = n // chunk_size
    hd = bank.shape[-1]
    nsl, sw, tail = gxg.slices(hd)
    if tail or nsl != 1 or grad_bank.dtype != bank.dtype or not torch.is_tensor(qrec):
        raise RuntimeError("SDM DR backward: GDS outside the DR route (head_dim <= 128 in one 16-byte slice, grad dtype = "
                           "bank dtype, Phase 1's tensor read records)")
    spay2 = spay_q.reshape(-1, n)
    N = spay2.shape[0]
    P = int(num_parallel)
    if qrec.numel() == N * n * 4:
        rec_t = qrec.view(N, n, 4)
    elif qrec.numel() == N * n * 2:
        rec_t = qrec.view(N, n, 2)
    else:
        raise RuntimeError("SDM DR backward: read records of an unexpected size")
    nw, ppw = gxg.geometry(P, nsl, n, int(chunk_size), sw, bank.device)
    K = max(1, -(-n // (nw * ppw)))
    tb = torch.empty(N, K * nw + 1, device=bank.device, dtype=torch.int32)
    q16 = rec_t if rec_t.shape[-1] == 4 else torch.empty(0, device=bank.device, dtype=torch.int32)
    _module().dr_prep_q(spay2, q_idx.reshape(-1, R).contiguous(), stale_q.reshape(-1, R).contiguous(), q16, tb)
    w64 = gxg.wide_offsets(bank, grad_bank.dtype)
    if w64 and rec_t.shape[-1] == 4:
        rec_t = rec_t[:, :, 1:3].clone(memory_format=torch.contiguous_format)
    sc = P * int(chunk_size)
    if grad_readings.numel() == steps * sc * hd:
        gr_rows = sc
    elif grad_readings.numel() == sc * hd:
        gr_rows = 0
    else:
        raise ValueError("grad_readings: unexpected size")
    if grad_readings.dtype != torch.float32:
        raise RuntimeError("SDM DR backward: float32 staged grad_readings expected")
    dqw = d_q_w.view(-1)
    pdl_ok = device_pdl_ok(bank.device)
    m = _module()

    def launch(ti: int, pdl: bool = False) -> None:
        m.drgds(bank, grad_bank, grad_readings, gr_rows, rec_t, spay2, tb, dqw, int(ti), P, int(chunk_size), R, K, nw,
                1 if (pdl and pdl_ok) else 0, m0, harv)

    def plan(nsteps: int, pdl: bool = False):
        if not 1 <= int(nsteps) <= N // P:
            return None
        p = m.drgds_plan(bank, grad_bank, grad_readings, gr_rows, rec_t, spay2, tb, dqw, int(nsteps) - 1, P,
                         int(chunk_size), R, K, nw, m0, harv)
        return p, int(m.drgds_launch_addr()), (1 if (pdl and pdl_ok) else 0)

    launch.plan = plan
    launch.done = lambda: None
    launch.pdl_capable = pdl_ok
    launch.geom = dict(nw=nw, ppw=ppw, K=K, nsl=nsl, impl="dr")
    return launch
