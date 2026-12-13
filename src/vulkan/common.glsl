// Shared declarations for every Vulkan kernel.  Included via
// GL_GOOGLE_include_directive, so each .comp file must put
//
//     #extension GL_GOOGLE_include_directive : require
//     layout(local_size_...) in;
//     #include "common.glsl"
//
// at the top.  This file declares the arena views, the single push-constant
// block shared by all pipelines, and the format helpers.
//
// ---- memory model -----------------------------------------------------
// The whole device-resident working set (weights, activations, KV cache, GDN
// states) lives in ONE big storage buffer, the "arena".  sy_alloc() bump
// allocates from it and returns (mapped_base + byte_offset), so the "device
// pointers" model.h passes around are plain offsets into that buffer.
// Kernels therefore receive *byte offsets* through push constants rather than
// addresses: no buffer-device-address, variable-pointer or 8-bit-storage
// extension is needed anywhere, which keeps the backend working on ANV,
// lavapipe and discrete drivers alike.
//
// Two views of the same buffer are bound:
//   binding 0  uint    - bitcasts, byte/nibble extraction (quantized weights)
//   binding 1  float   - activations and fp32 weights
// Allocations are 256B aligned, so every float/uint offset is word aligned.

layout(std430, binding = 0) buffer UArena { uint u[]; } bu;
layout(std430, binding = 1) buffer FArena { float f[]; } bfa;

// One push-constant layout for every pipeline: 6 byte offsets, 6 ints,
// 4 floats and a flag word.  Shaders alias the members they need with
// #defines below their include, so each kernel still reads naturally.
layout(push_constant) uniform PushConstants {
    uint off_0, off_1, off_2, off_3, off_4, off_5;
    uint n_a, n_b, n_c, n_d, n_e, n_f;
    float fl_a, fl_b, fl_c, fl_d;
    uint flags;   // bit0: gl_SubgroupSize == 32 (set by the host)
} pc;

#define SG32 (pc.flags & 1u)

// ---- element access ---------------------------------------------------
float ldF(uint byteOff) { return bfa.f[byteOff >> 2u]; }
void  stF(uint byteOff, float v) { bfa.f[byteOff >> 2u] = v; }
uint  ldW(uint byteOff) { return bu.u[byteOff >> 2u]; }
void  stW(uint byteOff, uint v) { bu.u[byteOff >> 2u] = v; }

// Byte access out of the uint view.  Quantized GGML blocks are 34/144/176/210
// bytes, so rows are not always word aligned and a 16-bit field can straddle
// two words.
uint ld8(uint byteOff) {
    return (bu.u[byteOff >> 2u] >> ((byteOff & 3u) * 8u)) & 0xFFu;
}
int sd8(uint byteOff) {                 // sign-extended byte
    return int(bu.u[byteOff >> 2u] << ((3u - (byteOff & 3u)) * 8u)) >> 24;
}
// Unaligned 32-bit load.  Q6_K blocks are 210 bytes, so neither the row start nor
// the per-block start is word aligned -- without this the kernel has to assemble
// every value from single-byte reads.
uint ldw(uint byteOff) {
    uint wi = byteOff >> 2u;
    uint w = bu.u[wi];
    uint r = byteOff & 3u;
    if (r == 0u) return w;
    return (w >> (r * 8u)) | (bu.u[wi + 1u] << ((4u - r) * 8u));
}
uint ld16(uint byteOff) {
    uint w = bu.u[byteOff >> 2u];
    uint r = byteOff & 3u;
    if (r == 3u) return ((w >> 24u) | (bu.u[(byteOff >> 2u) + 1u] << 24u)) & 0xFFFFu;
    return (w >> (r * 8u)) & 0xFFFFu;
}
float f16tof(uint h) { return unpackHalf2x16(h).x; }   // h = low 16 bits
float bf16tof(uint h) { return intBitsToFloat(int(h << 16u)); }

// ---- reductions -------------------------------------------------------
// Reused by both the segmented (per-output-row) and the whole-workgroup
// reductions.  Sized for the largest workgroup any kernel uses (256 lanes).
shared float g_sh[256];

// Which output row this invocation owns, and its lane within that row.
//
// Subgroup membership is implementation-defined: Intel GPUs do not hand out
// subgroup slots in linear invocation-id order once a workgroup spans several
// subgroups, so a (32x8) or 256-wide workgroup cannot assume "ids 32k..32k+31
// are one subgroup".  Instead the row is *defined by* the subgroup, which makes
// the subgroup reduce exact on any driver.  gl_SubgroupSize is uniform across
// the workgroup, so every invocation agrees on which branch it takes -- that
// matters because the fallback path runs barriers.
// SG32 is not "the driver says 32" -- it is "the host ran subgroup_probe.comp
// and the hardware actually produced the right answer".  See that file for why
// the driver's own claim cannot be trusted on Intel Gen8-10.
uint seg_id() {
#ifdef USE_SUBGROUPS
    if (SG32 != 0u) return gl_SubgroupID;
#endif
    return gl_LocalInvocationIndex >> 5u;
}
uint seg_lane() {
#ifdef USE_SUBGROUPS
    if (SG32 != 0u) return gl_SubgroupInvocationID;
#endif
    return gl_LocalInvocationIndex & 31u;
}

// Sum over the 32 invocations owning one output row.
float seg32_sum(float v) {
#ifdef USE_SUBGROUPS
    if (SG32 != 0u) return subgroupBroadcastFirst(subgroupAdd(v));
#endif
    uint base = gl_LocalInvocationIndex & ~31u;
    uint lane = gl_LocalInvocationIndex & 31u;
    g_sh[gl_LocalInvocationIndex] = v;
    barrier();
    for (uint s = 16u; s > 0u; s >>= 1u) {
        if (lane < s) g_sh[base + lane] += g_sh[base + lane + s];
        barrier();
    }
    return g_sh[base];
}
float seg32_max(float v) {
#ifdef USE_SUBGROUPS
    if (SG32 != 0u) return subgroupBroadcastFirst(subgroupMax(v));
#endif
    uint base = gl_LocalInvocationIndex & ~31u;
    uint lane = gl_LocalInvocationIndex & 31u;
    g_sh[gl_LocalInvocationIndex] = v;
    barrier();
    for (uint s = 16u; s > 0u; s >>= 1u) {
        if (lane < s) g_sh[base + lane] = max(g_sh[base + lane], g_sh[base + lane + s]);
        barrier();
    }
    return g_sh[base];
}

// Sum / max over the whole workgroup; result available in every invocation.
// Tree-based, so it costs log2(width) barriers regardless of subgroup support.
// wg_sum / wg_max may be called twice in one dispatch (attention softmax does:
// max, then sum).  The trailing barrier makes that safe: every lane finishes
// reading the result before any lane overwrites g_sh on the next call.
float wg_sum(float v) {
    uint nw = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    uint lane = gl_LocalInvocationIndex;
    g_sh[lane] = v;
    barrier();
    for (uint s = nw / 2u; s > 0u; s >>= 1u) {
        if (lane < s) g_sh[lane] += g_sh[lane + s];
        barrier();
    }
    float r = g_sh[0];
    barrier();
    return r;
}
float wg_max(float v) {
    uint nw = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    uint lane = gl_LocalInvocationIndex;
    g_sh[lane] = v;
    barrier();
    for (uint s = nw / 2u; s > 0u; s >>= 1u) {
        if (lane < s) g_sh[lane] = max(g_sh[lane], g_sh[lane + s]);
        barrier();
    }
    float r = g_sh[0];
    barrier();
    return r;
}

float fast_sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float fast_silu(float x) { return x / (1.0 + exp(-x)); }
