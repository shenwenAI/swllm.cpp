// Vulkan implementation of the sy_* device-resident forward API.
//
// Same contract as src/cuda_sy.cu: model.h's forward_sycl() talks only to the
// portable sy_* functions declared in sycl_kernels.hpp, and a whole token is
// submitted as one stream of work with a single sync (one embedding transfer in,
// one logits transfer out).
//
// Compiled only with -DGPU_BACKEND=Vulkan (added to LLM_SOURCES in CMakeLists).
//
// ---- how this differs from CUDA, and what that buys ------------------------
// There is no CUDA-style flat device address space here.  Instead the backend
// reserves ONE large storage buffer ("the arena") and sy_alloc() bump-allocates
// from it, handing back (mapped host pointer + offset).  Because integrated
// GPUs expose HOST_VISIBLE|HOST_COHERENT memory that the device can also use as
// DEVICE_LOCAL, that single mapping is simultaneously the CPU view and the GPU
// view of every tensor.  Consequences:
//
//   * sy_h2d / sy_d2h / sy_zero are plain memcpy/memset - no staging buffer, no
//     transfer command buffer, no vkQueueSubmit for data movement.
//   * Kernels take byte offsets in push constants instead of addresses, so no
//     buffer-device-address / variable-pointer / 8-bit-storage extensions are
//     needed.  The device is created with ZERO extensions and ZERO optional
//     features, which is why this also runs on lavapipe and discrete drivers.
//   * Pointer identity is stable for the life of the arena, so sy_weight()'s
//     host-pointer -> device-pointer cache works unchanged.
//
// Ordering: ops are recorded into one command buffer and submitted at sy_wait().
// A VkPipelineBarrier is inserted before each dispatch (see launch()) because
// everything shares one buffer and the spec gives no ordering guarantee between
// dispatches; eliding barriers for provably independent ops is the obvious
// follow-up, costed at roughly 1% of a token on this hardware.

#ifdef LLM_USE_VULKAN

#include "sycl_kernels.hpp"
#include "gguf.h"
#include "vk_shaders.h"

#include <vulkan/vulkan.h>

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#define VK_SY_CHECK(expr) do { \
    VkResult vk_res_ = (expr); \
    if (vk_res_ != VK_SUCCESS) { \
        fprintf(stderr, "Vulkan(sy) error at %s:%d: %s (%d)\n", \
                __FILE__, __LINE__, vkResultName(vk_res_), (int)vk_res_); \
        g_vk_dead = true; \
    } \
} while (0)

namespace {

bool g_vk_dead = false;

// ---- push constants: must match PushConstants in src/vulkan/common.glsl ----
struct Pc {
    uint32_t off[6];
    uint32_t ni[6];
    float nf[4];
    uint32_t flags;
};
// 24 words; all members are 4-byte scalars, so std430 / std140 / scalar layout
// all agree and this struct maps onto the GLSL block byte for byte.
static_assert(sizeof(Pc) == 68, "Pc must match common.glsl PushConstants (24 words)");

inline Pc PC() {
    Pc p{};
    return p;
}

// ---- shader module lookup --------------------------------------------------
const VkSpvEntry* find_spv(const char* name) {
    for (size_t i = 0; i < kVkShaderCount; i++)
        if (strcmp(kVkShaders[i].name, name) == 0) return &kVkShaders[i];
    return nullptr;
}

const char* vkResultName(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "INITIALIZATION_FAILED";
        case VK_ERROR_LAYER_NOT_PRESENT: return "LAYER_NOT_PRESENT";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "EXTENSION_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "INCOMPATIBLE_DRIVER";
        default: return "VkResult";
    }
}

struct Ctx {
    VkInstance inst = nullptr;
    VkPhysicalDevice pd = nullptr;
    VkDevice dev = nullptr;
    uint32_t qfi = 0;
    VkQueue q = nullptr;

    VkCommandPool pool = nullptr;
    VkCommandBuffer cb = nullptr;
    VkDescriptorSetLayout dsl = nullptr;
    VkDescriptorPool dpool = nullptr;
    VkDescriptorSet dset = nullptr;
    VkPipelineLayout play = nullptr;
    VkPipelineCache pcache = nullptr;

    // arena
    VkBuffer abuf = nullptr;
    VkDeviceMemory amem = nullptr;
    unsigned char* amap = nullptr;
    uint64_t asize = 0, aused = 0;
    std::unordered_map<uint64_t, uint64_t> live;   // offset -> size, still in use
    std::unordered_map<uint64_t, uint64_t> freed;  // offset -> size, reusable

    uint32_t subgroup_size = 0;
    bool subgroup_ok = false;
    bool ready = false;
    bool recording = false;
    bool wrote_something = false;

    std::unordered_map<std::string, VkPipeline> pipes;
    std::unordered_map<const void*, void*> weights;
    std::vector<uint8_t> pcache_blob;

    char devname[128] = "?";
    uint64_t dev_total_mem = 0;
    int dev_eu = 0;
};

Ctx& C() { static Ctx c; return c; }

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

// ---------------------------------------------------------------------------
// arena allocation
// ---------------------------------------------------------------------------
void* arena_alloc(uint64_t bytes) {
    Ctx& c = C();
    if (!c.ready || bytes == 0) return nullptr;
    uint64_t need = align_up(bytes, 256);   // keeps every float/uint offset word aligned

    // best-fit out of the free list first, so repeated conversation resets do
    // not ratchet the bump pointer upward forever
    uint64_t off = 0;
    bool from_free = false;
    {
        uint64_t best = UINT64_MAX;
        uint64_t best_off = 0;
        for (auto& kv : c.freed) {
            if (kv.second >= need && kv.second < best) { best = kv.second; best_off = kv.first; }
        }
        if (best != UINT64_MAX) {
            off = best_off;
            c.freed.erase(off);
            from_free = true;
            // give back the tail so the block stays reusable for smaller asks
            if (best > need) c.freed.emplace(off + need, best - need);
        }
    }
    if (!from_free) {
        uint64_t base = align_up(c.aused, 256);
        if (base + need > c.asize) {
            fprintf(stderr, "  Vulkan: arena full (%.1f MB in use, %.1f MB free, asked %.2f MB)"
                            " - raising SWLLM_VK_ARENA_MB may help\n",
                    (double)c.aused / 1048576.0, (double)(c.asize - base) / 1048576.0,
                    (double)bytes / 1048576.0);
            return nullptr;
        }
        c.aused = base + need;
        off = base;
    }
    c.live.emplace(off, need);
    return c.amap + off;
}

// Every pointer handed back by sy_alloc/sy_weight is (amap + offset), so this is
// just a subtraction -- but checking the range turns a caller bug (a host
// pointer, or a nullptr from a failed upload) into a loud stop instead of a
// dispatch that silently reads the wrong bytes and emits noise.
uint64_t off_of(const void* p) {
    Ctx& c = C();
    if (!c.amap || !p) {
        fprintf(stderr, "Vulkan(sy): null pointer passed to a device op\n");
        g_vk_dead = true;
        return 0;
    }
    uint64_t o = (uint64_t)((const unsigned char*)p - c.amap);
    if (o >= c.asize) {
        fprintf(stderr, "Vulkan(sy): pointer %p is outside the %.1f MB arena\n",
                p, (double)c.asize / 1048576.0);
        g_vk_dead = true;
        return 0;
    }
    return o;
}

// ---------------------------------------------------------------------------
// command buffer
// ---------------------------------------------------------------------------
void cb_begin() {
    Ctx& c = C();
    if (c.recording) return;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_SY_CHECK(vkBeginCommandBuffer(c.cb, &bi));
    VkDescriptorSet ds = c.dset;
    vkCmdBindDescriptorSets(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, c.play, 0, 1, &ds, 0, nullptr);
    c.recording = true;
    c.wrote_something = false;
}

void cb_submit() {
    Ctx& c = C();
    if (!c.recording) return;
    VK_SY_CHECK(vkEndCommandBuffer(c.cb));
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &c.cb;
    VK_SY_CHECK(vkQueueSubmit(c.q, 1, &si, nullptr));
    c.recording = false;
}

void drain() {
    Ctx& c = C();
    cb_submit();
    VK_SY_CHECK(vkQueueWaitIdle(c.q));
    if (c.cb) vkResetCommandBuffer(c.cb, 0);
}

// ---------------------------------------------------------------------------
// pipelines (created lazily, held in a VkPipelineCache)
// ---------------------------------------------------------------------------
VkPipeline get_pipe(const char* name) {
    Ctx& c = C();
    auto it = c.pipes.find(name);
    if (it != c.pipes.end()) return it->second;

    const VkSpvEntry* e = find_spv(name);
    if (!e) { fprintf(stderr, "Vulkan: no embedded shader '%s'\n", name); return nullptr; }

    VkShaderModule mod;
    VkShaderModuleCreateInfo mi{};
    mi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    mi.codeSize = e->bytes;
    // SPIR-V is a little-endian word stream; on an LE host reinterpreting the
    // embedded bytes as words is exactly what the loader wants.
    mi.pCode = reinterpret_cast<const uint32_t*>(e->data);
    if (vkCreateShaderModule(c.dev, &mi, nullptr, &mod) != VK_SUCCESS) {
        fprintf(stderr, "Vulkan: shader module '%s' failed\n", name);
        return nullptr;
    }
    VkPipelineShaderStageCreateInfo ss{};
    ss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ss.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ss.module = mod;
    ss.pName = "main";

    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage = ss;
    cpi.layout = c.play;
    VkPipeline p = nullptr;
    VkResult r = vkCreateComputePipelines(c.dev, c.pcache, 1, &cpi, nullptr, &p);
    vkDestroyShaderModule(c.dev, mod, nullptr);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "Vulkan: pipeline '%s' failed (%d)\n", name, (int)r);
        return nullptr;
    }
    c.pipes.emplace(name, p);
    return p;
}

// Record one dispatch.  All kernels address the same buffer, so a
// compute->compute barrier goes in whenever an earlier dispatch in this command
// buffer may have written data this one reads.
void launch(const char* name, uint32_t gx, const Pc& pc) {
    Ctx& c = C();
    if (gx == 0 || !c.ready || g_vk_dead) return;
    cb_begin();
    VkPipeline p = get_pipe(name);
    if (!p) return;
    // SWLLM_VK_NOBAR=1 skips the barriers.  That is NOT a valid configuration --
    // the results are undefined -- it exists only to price the barrier cost when
    // profiling the pipeline.
    static const bool nobar = getenv("SWLLM_VK_NOBAR") != nullptr;
    if (c.wrote_something && !nobar) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(c.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr,
                             0, nullptr);
    }
    vkCmdBindPipeline(c.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdPushConstants(c.cb, c.play, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Pc), &pc);
    vkCmdDispatch(c.cb, gx, 1, 1);
    c.wrote_something = true;
}

// SG32 is set only if verify_subgroups() confirmed this driver actually reduces
// across 32 lanes -- see src/vulkan/subgroup_probe.comp for why the driver's own
// reported subgroup size cannot be trusted (Gen9 ANV lies).
Pc pc_with_flags(Pc p) {
    if (C().subgroup_ok && getenv("SWLLM_VK_NOSUB") == nullptr) p.flags |= 1u;
    return p;
}

// Dispatch the probe kernel with the subgroup path forced on, then check that
// every 32-lane segment summed its lane ids to 496.
bool verify_subgroups() {
    Ctx& c = C();
    if (c.subgroup_size != 32) return false;
    void* scratch = arena_alloc(8192);
    if (!scratch) return false;
    memset(scratch, 0, 8192);

    Pc p = PC();
    p.off[0] = (uint32_t)off_of(scratch);
    p.flags = 1u;                     // exercise the subgroup branch
    launch("subgroup_probe", 1, p);
    drain();

    const float* r = (const float*)scratch;
    bool ok = true;
    for (int i = 0; i < 256; i++) {
        if (r[i] != 496.0f) { ok = false; break; }
    }
    // the probe runs before anything else is allocated, so just rewind the bump
    c.aused = 0;
    c.live.clear();
    return ok;
}

// ---------------------------------------------------------------------------
// device bring-up
// ---------------------------------------------------------------------------
uint32_t find_mem_type(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags want,
                       VkMemoryPropertyFlags avoid = 0) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (int pass = 0; pass < 2; pass++) {
        // pass 0: exact `want` plus CACHED if available; pass 1: just `want`
        VkMemoryPropertyFlags req = want | (pass == 0 ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if (!(bits & (1u << i))) continue;
            VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            if ((f & req) == req && !(f & avoid)) return i;
        }
    }
    return UINT32_MAX;
}

bool create_arena(uint64_t bytes) {
    Ctx& c = C();
    VkPhysicalDeviceProperties pp{};
    vkGetPhysicalDeviceProperties(c.pd, &pp);
    if (bytes > pp.limits.maxStorageBufferRange)
        bytes = pp.limits.maxStorageBufferRange & ~0xFFFFFull;

    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(c.dev, &bi, nullptr, &c.abuf) != VK_SUCCESS) return false;

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c.dev, c.abuf, &mr);
    uint32_t ti = find_mem_type(c.pd, mr.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (ti == UINT32_MAX) {
        fprintf(stderr, "  Vulkan: no host-visible coherent memory for storage buffers\n");
        vkDestroyBuffer(c.dev, c.abuf, nullptr);
        c.abuf = nullptr;
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = ti;
    if (vkAllocateMemory(c.dev, &ai, nullptr, &c.amem) != VK_SUCCESS) {
        vkDestroyBuffer(c.dev, c.abuf, nullptr);
        c.abuf = nullptr;
        return false;
    }
    vkBindBufferMemory(c.dev, c.abuf, c.amem, 0);
    void* map = nullptr;
    if (vkMapMemory(c.dev, c.amem, 0, mr.size, 0, &map) != VK_SUCCESS) {
        vkFreeMemory(c.dev, c.amem, nullptr);
        vkDestroyBuffer(c.dev, c.abuf, nullptr);
        c.abuf = nullptr;
        c.amem = nullptr;
        return false;
    }
    c.amap = (unsigned char*)map;
    c.asize = mr.size;
    c.aused = 0;
    return true;
}

// $SWLLM_VK_CACHE_DIR (or ~/.cache) plus a device-sanitized file name.  Only the
// *name* is sanitized -- scrubbing slashes out of the whole path used to write a
// stray "_root_.cache_..." file into the current directory.
std::string cache_path() {
    std::string dir;
    const char* d = getenv("SWLLM_VK_CACHE_DIR");
    if (d && *d) dir = d;
    else if (getenv("HOME")) dir = std::string(getenv("HOME")) + "/.cache";
    else return "";
    std::string name = "swllm_vk_pipe_";
    for (const char* q = C().devname; *q; q++)
        name += (isalnum((unsigned char)*q) || *q == '.') ? *q : '_';
    for (size_t i = 0; i + 1 < name.size(); i++)   // collapse runs of '_'
        if (name[i] == '_' && name[i + 1] == '_') { name.erase(i + 1, 1); i--; }
    while (!name.empty() && name.back() == '_') name.pop_back();
    return dir + "/" + name + ".cache";
}

std::vector<uint8_t> load_pipeline_cache() {
    std::string path = cache_path();
    if (path.empty()) return {};
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return {};
    std::vector<uint8_t> blob;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n > 0 && n < (1L << 26)) {
        blob.resize((size_t)n);
        if (fread(blob.data(), 1, (size_t)n, f) != (size_t)n) blob.clear();
    }
    fclose(f);
    return blob;
}

void save_pipeline_cache() {
    Ctx& c = C();
    if (!c.dev || !c.pcache || c.amap == nullptr) return;
    size_t n = 0;
    if (vkGetPipelineCacheData(c.dev, c.pcache, &n, nullptr) != VK_SUCCESS || n == 0) return;
    std::vector<uint8_t> blob(n);
    if (vkGetPipelineCacheData(c.dev, c.pcache, &n, blob.data()) != VK_SUCCESS) return;
    std::string path = cache_path();
    if (path.empty()) return;
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return;
    fwrite(blob.data(), 1, n, f);
    fclose(f);
}

bool init_ctx() {
    Ctx& c = C();
    if (c.ready) return true;

    VkApplicationInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.apiVersion = VK_API_VERSION_1_1;
    ai.pApplicationName = "swllm.cpp";
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;
    if (vkCreateInstance(&ici, nullptr, &c.inst) != VK_SUCCESS) {
        fprintf(stderr, "  Vulkan: no loader/ICD (install a Vulkan driver)\n");
        return false;
    }

    uint32_t nd = 0;
    vkEnumeratePhysicalDevices(c.inst, &nd, nullptr);
    if (!nd) { fprintf(stderr, "  Vulkan: no physical devices\n"); return false; }
    std::vector<VkPhysicalDevice> devs(nd);
    vkEnumeratePhysicalDevices(c.inst, &nd, devs.data());

    const char* want = getenv("SWLLM_VK_DEVICE");
    auto rank = [&](VkPhysicalDevice d) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (want && *want && strstr(p.deviceName, want)) return 0;
        switch (p.deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 1;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 2;
            case VK_PHYSICAL_DEVICE_TYPE_OTHER: return 3;
            default: return 10;   // CPU (llvmpipe): only with SWLLM_VK_DEVICE
        }
    };
    int best = 100;
    for (auto d : devs) {
        int r = rank(d);
        if (r < best) { best = r; c.pd = d; }
    }
    if (!c.pd || best >= 100) {
        fprintf(stderr, "  Vulkan: no usable GPU device (set SWLLM_VK_DEVICE to pick one)\n");
        return false;
    }

    VkPhysicalDeviceProperties pp{};
    vkGetPhysicalDeviceProperties(c.pd, &pp);
    snprintf(c.devname, sizeof(c.devname), "%s", pp.deviceName);
    c.dev_total_mem = pp.limits.maxStorageBufferRange;
    c.dev_eu = (int)pp.limits.maxComputeWorkGroupCount[0];

    // subgroup width decides whether the 32-lane segment reduces use
    // subgroupAdd or fall back to shared memory
    VkPhysicalDeviceSubgroupProperties sg{};
    sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &sg;
    vkGetPhysicalDeviceProperties2(c.pd, &p2);
    c.subgroup_size = sg.subgroupSize;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi{};
    qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qi.queueCount = 1;
    qi.pQueuePriorities = &prio;
    // pick a family that can actually compute
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(c.pd, &nq, qf.data());
    bool have = false;
    for (uint32_t i = 0; i < nq; i++) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qi.queueFamilyIndex = i; c.qfi = i; have = true; break; }
    }
    if (!have) { fprintf(stderr, "  Vulkan: device has no compute queue\n"); return false; }

    VkDeviceCreateInfo di{};
    di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    if (vkCreateDevice(c.pd, &di, nullptr, &c.dev) != VK_SUCCESS) {
        fprintf(stderr, "  Vulkan: vkCreateDevice failed\n");
        return false;
    }
    vkGetDeviceQueue(c.dev, c.qfi, 0, &c.q);

    // arena: big enough for weights + activations + KV + GDN states.  2 GB holds
    // a 0.8B BF16 model; smaller quantized models need far less.  If the box
    // cannot spare it, create_arena steps down through halved sizes.
    uint64_t asize = 2048ull << 20;
    if (const char* s = getenv("SWLLM_VK_ARENA_MB")) {
        long mb = atol(s);
        if (mb > 8) asize = (uint64_t)mb << 20;
    }
    bool arena_ok = false;
    const uint64_t cands[] = {asize, asize / 2, asize / 4,
                              uint64_t(128) << 20, uint64_t(48) << 20};
    for (uint64_t cand : cands) {
        if (create_arena(cand)) { arena_ok = true; break; }
    }
    if (!arena_ok) { fprintf(stderr, "  Vulkan: could not allocate a device arena\n"); return false; }

    // one descriptor set for the whole program: both views of the arena
    VkDescriptorSetLayoutBinding bnd[2]{};
    bnd[0].binding = 0;
    bnd[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bnd[0].descriptorCount = 1;
    bnd[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bnd[1] = bnd[0];
    bnd[1].binding = 1;
    VkDescriptorSetLayoutCreateInfo dli{};
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = 2;
    dli.pBindings = bnd;
    VK_SY_CHECK(vkCreateDescriptorSetLayout(c.dev, &dli, nullptr, &c.dsl));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(Pc);
    VkPipelineLayoutCreateInfo plin{};
    plin.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plin.setLayoutCount = 1;
    plin.pSetLayouts = &c.dsl;
    plin.pushConstantRangeCount = 1;
    plin.pPushConstantRanges = &pcr;
    VK_SY_CHECK(vkCreatePipelineLayout(c.dev, &plin, nullptr, &c.play));

    VkPipelineCacheCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    std::vector<uint8_t> blob = load_pipeline_cache();
    if (!blob.empty()) { pci.initialDataSize = blob.size(); pci.pInitialData = blob.data(); }
    if (vkCreatePipelineCache(c.dev, &pci, nullptr, &c.pcache) != VK_SUCCESS) c.pcache = nullptr;

    VkDescriptorPoolSize dps{};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 2;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &dps;
    VK_SY_CHECK(vkCreateDescriptorPool(c.dev, &dpi, nullptr, &c.dpool));
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = c.dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &c.dsl;
    VK_SY_CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &c.dset));
    VkDescriptorBufferInfo dbi{};
    dbi.buffer = c.abuf;
    dbi.offset = 0;
    dbi.range = VK_WHOLE_SIZE;
    VkWriteDescriptorSet wr[2]{};
    for (int i = 0; i < 2; i++) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = c.dset;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi;
    }
    vkUpdateDescriptorSets(c.dev, 2, wr, 0, nullptr);

    VkCommandPoolCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = c.qfi;
    VK_SY_CHECK(vkCreateCommandPool(c.dev, &cpi, nullptr, &c.pool));
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = c.pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VK_SY_CHECK(vkAllocateCommandBuffers(c.dev, &cbai, &c.cb));

    c.ready = true;
    c.subgroup_ok = verify_subgroups();
    if (c.subgroup_size == 32 && !c.subgroup_ok)
        fprintf(stderr, "  Vulkan: %s reports 32-wide subgroups but fails the reduce "
                        "check (Gen9 vec4 backend); using shared-memory reductions\n",
                c.devname);
    return true;
}

}  // namespace

// ---------- sycl_* host API (shared with the CUDA/SYCL backends) ----------

bool sycl_backend_init() {
    if (C().ready) return true;
    if (!init_ctx()) return false;
    fprintf(stderr, "  Vulkan device: %s (subgroup %u, %.0f MB arena)\n",
            C().devname, C().subgroup_size, (double)C().asize / 1048576.0);
    return true;
}

bool sycl_ready() { return C().ready; }

const char* sycl_device_name() { return C().ready ? C().devname : ""; }

void sycl_print_gpu_info() {
    if (!C().ready && !sycl_backend_init()) { fprintf(stderr, "GPU:  (none detected)\n"); return; }
    Ctx& c = C();
    VkPhysicalDeviceProperties pp{};
    vkGetPhysicalDeviceProperties(c.pd, &pp);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(c.pd, &mp);
    uint64_t heap = 0;
    for (uint32_t i = 0; i < mp.memoryHeapCount; i++)
        if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            heap += mp.memoryHeaps[i].size;
    if (!heap) heap = mp.memoryHeaps[0].size;
    fprintf(stderr, "GPU:  %s (Vulkan %d.%d, %llu MB, subgroup %u)\n", pp.deviceName,
            VK_VERSION_MAJOR(pp.apiVersion), VK_VERSION_MINOR(pp.apiVersion),
            (unsigned long long)(heap >> 20), C().subgroup_size);
}

void sycl_backend_free() {
    Ctx& c = C();
    if (!c.ready) return;
    drain();
    save_pipeline_cache();
    c.weights.clear();
    for (auto& kv : c.pipes) vkDestroyPipeline(c.dev, kv.second, nullptr);
    c.pipes.clear();
    if (c.pcache) { vkDestroyPipelineCache(c.dev, c.pcache, nullptr); c.pcache = nullptr; }
    if (c.cb && c.recording) { vkEndCommandBuffer(c.cb); c.recording = false; }
    if (c.pool) { vkDestroyCommandPool(c.dev, c.pool, nullptr); c.pool = nullptr; }
    if (c.dpool) { vkDestroyDescriptorPool(c.dev, c.dpool, nullptr); c.dpool = nullptr; }
    if (c.dsl) { vkDestroyDescriptorSetLayout(c.dev, c.dsl, nullptr); c.dsl = nullptr; }
    if (c.play) { vkDestroyPipelineLayout(c.dev, c.play, nullptr); c.play = nullptr; }
    if (c.amap) { vkUnmapMemory(c.dev, c.amem); c.amap = nullptr; }
    if (c.amem) { vkFreeMemory(c.dev, c.amem, nullptr); c.amem = nullptr; }
    if (c.abuf) { vkDestroyBuffer(c.dev, c.abuf, nullptr); c.abuf = nullptr; }
    if (c.dev) { vkDestroyDevice(c.dev, nullptr); c.dev = nullptr; }
    if (c.inst) { vkDestroyInstance(c.inst, nullptr); c.inst = nullptr; }
    c.ready = false;
}

bool sycl_matmul_supported(int, int, int) { return false; }   // ping-pong unused
bool sycl_matmul_gemv(float*, const float*, const void*, int, int, int) { return false; }

// ---------- sy_* device-resident API ----------

void* sy_alloc(size_t bytes) { return arena_alloc(bytes); }

void sy_free(void* p) {
    Ctx& c = C();
    if (!p || !c.ready) return;
    uint64_t off = off_of(p);
    auto it = c.live.find(off);
    if (it == c.live.end()) return;
    uint64_t size = it->second;
    c.live.erase(it);
    if (off + size >= c.aused) c.aused = off;   // top of the bump: just roll back
    else c.freed.emplace(off, size);            // otherwise keep it reusable
}

// True if p points into the arena.  Because the arena is host-mapped, a raw
// pointer tells us which side of the host/device boundary a transfer starts on.
bool is_dev(const void* p) {
    Ctx& c = C();
    return c.amap && (const unsigned char*)p >= c.amap &&
           (const unsigned char*)p < c.amap + c.asize;
}

void sy_zero(void* p, size_t bytes) {
    if (!p || bytes == 0) return;
    // Pending dispatches may still write this region (e.g. reset() clearing GDN
    // states right after the last token), so drain before touching it.
    if (C().recording) drain();
    memset(p, 0, bytes);
}

void sy_h2d(void* d, const void* s, size_t b) {
    if (!d || !s || b == 0) return;
    if (is_dev(s)) {
        // device -> device (KV cache slot write): record a copy so the pipeline
        // stays async and the queue order does the synchronisation for us
        Pc p = PC();
        p.off[0] = (uint32_t)off_of(d);
        p.off[1] = (uint32_t)off_of(s);
        p.ni[0] = (uint32_t)(b / 4);
        launch("copy", (uint32_t)((b / 4 + 255) / 256), p);
        return;
    }
    // host -> device: the data is already in memory, and every dispatch that
    // reads it is recorded after this point and submitted at sy_wait()
    memcpy(d, s, b);
}

void sy_d2h(void* d, const void* s, size_t b) {
    if (!d || !s || b == 0) return;
    // The host needs the value now.  On CUDA this is a stream-ordered async copy
    // followed by the token's single sync; here the pending dispatches that
    // *produce* the data have to run first, or we read stale bytes.
    if (C().recording) drain();
    memcpy(d, s, b);
}

void sy_wait() { if (C().ready) drain(); }

void* sy_weight(const void* host, size_t bytes) {
    Ctx& c = C();
    if (!c.ready || bytes == 0) return nullptr;
    auto it = c.weights.find(host);
    if (it != c.weights.end()) return it->second;
    void* d = arena_alloc(bytes);
    if (d) memcpy(d, host, bytes);
    c.weights.emplace(host, d);
    return d;
}

void sy_gemv(void* out, const float* x, const void* w, int type, int N, int K) {
    uint32_t gx = (uint32_t)((N + 7) / 8);
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(out);
    p.off[1] = (uint32_t)off_of(x);
    p.off[2] = (uint32_t)off_of(w);
    p.ni[0] = (uint32_t)N;
    p.ni[1] = (uint32_t)K;
    if (type == GGML_TYPE_Q8_0) { launch("gemv_q8_0", gx, pc_with_flags(p)); return; }
    if (type == GGML_TYPE_Q4_K) { launch("gemv_q4_k", gx, pc_with_flags(p)); return; }
    if (type == GGML_TYPE_Q6_K) { launch("gemv_q6_k", gx, pc_with_flags(p)); return; }
    if (type == GGML_TYPE_Q5_K) { launch("gemv_q5_k", gx, pc_with_flags(p)); return; }
    p.ni[2] = type == GGML_TYPE_F32 ? 0u : (type == GGML_TYPE_BF16 ? 2u : 1u);
    launch("gemv", gx, pc_with_flags(p));
}

void sy_rmsnorm(void* out, const float* in, const float* w, int rows, int n, float eps) {
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(out);
    p.off[1] = (uint32_t)off_of(in);
    p.off[2] = (uint32_t)off_of(w);
    p.ni[0] = (uint32_t)n;
    p.ni[1] = (uint32_t)rows;
    p.ni[2] = 0;                       // RMSNorm
    p.nf[0] = eps;
    launch("rmsnorm", (uint32_t)rows, p);
}

void sy_l2norm(void* a, int rows, int n) {
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(a);
    p.off[1] = (uint32_t)off_of(a);
    p.off[2] = (uint32_t)off_of(a);
    p.ni[0] = (uint32_t)n;
    p.ni[1] = (uint32_t)rows;
    p.ni[2] = 1;                       // L2, in place
    launch("rmsnorm", (uint32_t)rows, p);
}

// ew.comp mode numbers (see src/vulkan/ew.comp)
enum { EW_ADD = 0, EW_BIAS = 1, EW_MULROWS = 2, EW_GATESIG = 3, EW_GATESILU = 4,
       EW_SILUMUL = 5, EW_SIGMOID = 6, EW_SOFTPLUS = 7, EW_NEGEXP = 8 };

static void ew(void* a, const void* b, const void* c3, int n, int mode, int cols) {
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(a);
    p.off[1] = b ? (uint32_t)off_of(b) : 0;
    p.off[2] = c3 ? (uint32_t)off_of(c3) : 0;
    p.ni[0] = (uint32_t)n;
    p.ni[1] = (uint32_t)mode;
    p.ni[2] = (uint32_t)(cols > 0 ? cols : n);
    launch("ew", (uint32_t)((n + 127) / 128), p);
}

void sy_add(void* out, const float* a, const float* b, int n) { ew(out, a, b, n, EW_ADD, 0); }
void sy_bias_add(void* a, const float* bias, int n) { ew(a, bias, nullptr, n, EW_BIAS, n); }
void sy_mul_rows(void* a, const float* w, int rows, int cols) {
    ew(a, w, nullptr, rows * cols, EW_MULROWS, cols);
}
void sy_gate_sigmoid(void* y, const float* g, int n) { ew(y, g, nullptr, n, EW_GATESIG, 0); }
void sy_gate_silu(void* y, const float* g, int n) { ew(y, g, nullptr, n, EW_GATESILU, 0); }
void sy_silu_mul(void* a, const float* b, int n) { ew(a, b, nullptr, n, EW_SILUMUL, 0); }
void sy_sigmoid(void* a, int n) { ew(a, nullptr, nullptr, n, EW_SIGMOID, 0); }
void sy_softplus(void* a, int n) { ew(a, nullptr, nullptr, n, EW_SOFTPLUS, 0); }
void sy_neg_exp_mul(void* g, const float* a_log, int n) { ew(g, a_log, nullptr, n, EW_NEGEXP, 0); }

void sy_rope(void* q, void* k, int nq, int nk, int head_dim, int rot,
             int pos, const float* freqs) {
    int hq = nq / head_dim, hk = nk / head_dim, half = rot / 2;
    int total = (hq + hk) * half;
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(q);
    p.off[1] = (uint32_t)off_of(k);
    p.off[2] = (uint32_t)off_of(freqs);
    p.ni[0] = (uint32_t)hq;
    p.ni[1] = (uint32_t)hk;
    p.ni[2] = (uint32_t)head_dim;
    p.ni[3] = (uint32_t)half;
    p.ni[4] = (uint32_t)pos;
    launch("rope", (uint32_t)((total + 127) / 128), p);
}

void sy_attn_scores(void* scores, const float* q, const float* kv_k, int nheads,
                    int kv_mul, int head_dim, int kv_dim, int T, float scale) {
    int items = nheads * T;
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(scores);
    p.off[1] = (uint32_t)off_of(q);
    p.off[2] = (uint32_t)off_of(kv_k);
    p.ni[0] = (uint32_t)nheads;
    p.ni[1] = (uint32_t)T;
    p.ni[2] = (uint32_t)head_dim;
    p.ni[3] = (uint32_t)kv_dim;
    p.ni[4] = (uint32_t)kv_mul;
    p.nf[0] = scale;
    launch("attn_scores", (uint32_t)((items + 7) / 8), pc_with_flags(p));
}

void sy_attn_softmax(void* scores, int nheads, int T) {
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(scores);
    p.ni[0] = (uint32_t)T;
    launch("attn_softmax", (uint32_t)nheads, p);
}

void sy_attn_av(void* out, const float* scores, const float* kv_v, int nheads,
                int kv_mul, int head_dim, int kv_dim, int T) {
    int n = nheads * head_dim;
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(out);
    p.off[1] = (uint32_t)off_of(scores);
    p.off[2] = (uint32_t)off_of(kv_v);
    p.ni[0] = (uint32_t)nheads;
    p.ni[1] = (uint32_t)kv_mul;
    p.ni[2] = (uint32_t)head_dim;
    p.ni[3] = (uint32_t)kv_dim;
    p.ni[4] = (uint32_t)T;
    launch("attn_av", (uint32_t)((n + 127) / 128), p);
}

void sy_conv_gdn(void* qkv, float* state, const float* wdev, int channels, int width) {
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(qkv);
    p.off[1] = (uint32_t)off_of(state);
    p.off[2] = (uint32_t)off_of(wdev);
    p.ni[0] = (uint32_t)channels;
    p.ni[1] = (uint32_t)width;
    launch("conv_gdn", (uint32_t)((channels + 127) / 128), p);
}

void sy_gdn_pred(void* pred, const float* S, const float* k, const float* g,
                 int nh, int kd, int vd) {
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(pred);
    p.off[1] = (uint32_t)off_of(S);
    p.off[2] = (uint32_t)off_of(k);
    p.off[3] = (uint32_t)off_of(g);
    p.ni[0] = (uint32_t)(nh * vd);
    p.ni[1] = (uint32_t)kd;
    p.ni[2] = (uint32_t)vd;
    p.ni[3] = 0;
    launch("gdn", (uint32_t)((nh * vd + 127) / 128), p);
}

void sy_gdn_update(void* S, const float* k, const float* pred, const float* v,
                   const float* beta, const float* g, int nh, int kd, int vd) {
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(S);
    p.off[1] = (uint32_t)off_of(k);
    p.off[2] = (uint32_t)off_of(pred);
    p.off[3] = (uint32_t)off_of(v);
    p.off[4] = (uint32_t)off_of(beta);
    p.off[5] = (uint32_t)off_of(g);
    p.ni[0] = (uint32_t)(nh * kd);
    p.ni[1] = (uint32_t)kd;
    p.ni[2] = (uint32_t)vd;
    p.ni[3] = 1;
    launch("gdn", (uint32_t)((nh * kd + 127) / 128), p);
}

void sy_gdn_read(void* y, const float* S, const float* q, int nh, int kd, int vd,
                 float scale) {
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(y);
    p.off[1] = (uint32_t)off_of(S);
    p.off[2] = (uint32_t)off_of(q);
    p.ni[0] = (uint32_t)(nh * vd);
    p.ni[1] = (uint32_t)kd;
    p.ni[2] = (uint32_t)vd;
    p.ni[3] = 2;
    p.nf[0] = scale;
    launch("gdn", (uint32_t)((nh * vd + 127) / 128), p);
}

void sy_gather(void* dst, const float* src, int rows, int cols, int groups) {
    int n = rows * cols;
    Pc p = PC();
    p.off[0] = (uint32_t)off_of(dst);
    p.off[1] = (uint32_t)off_of(src);
    p.ni[0] = (uint32_t)cols;
    p.ni[1] = (uint32_t)(groups > 0 ? rows / groups : 1);
    p.ni[2] = (uint32_t)n;
    launch("gather", (uint32_t)((n + 127) / 128), p);
}

// top-k: 4 dispatches with a histogram readback in the middle.  The arena is
// host-coherent, so the readback is just a pointer dereference after a drain.
int sy_topk(const float* logits, int V, int cap, int* ids_host, float* vals_host) {
    Ctx& c = C();
    if (!c.ready || V <= 0 || cap <= 0) return 0;
    if (cap > 4096) cap = 4096;

    static void* bins = nullptr;      // uint[4096]
    static void* dmax = nullptr;      // float
    static void* cnt = nullptr;       // uint
    static void* ids = nullptr;
    static void* vals = nullptr;
    static int vcap = 0;
    if (!bins) {
        bins = sy_alloc(4096 * 4);
        dmax = sy_alloc(16);
        cnt = sy_alloc(16);
    }
    if (vcap < cap) {
        sy_free(ids); sy_free(vals);
        ids = sy_alloc((size_t)cap * 4);
        vals = sy_alloc((size_t)cap * 4);
        if (!ids || !vals) return 0;
        vcap = cap;
    }
    const int ngroups = (V + 255) / 256;
    static void* gmax = nullptr;
    static int gcap = 0;
    if (gcap < ngroups) {
        sy_free(gmax);
        gmax = sy_alloc((size_t)ngroups * 4);
        if (!gmax) return 0;
        gcap = ngroups;
    }

    sy_zero(bins, 4096 * 4);
    sy_zero(cnt, 4);

    Pc p = PC();
    p.off[0] = (uint32_t)off_of(gmax);
    p.off[1] = (uint32_t)off_of(logits);
    p.ni[0] = (uint32_t)V;
    p.ni[2] = 0;                       // block_max
    launch("topk", (uint32_t)ngroups, pc_with_flags(p));

    p = PC();
    p.off[0] = (uint32_t)off_of(gmax);
    p.off[1] = (uint32_t)off_of(dmax);
    p.ni[0] = (uint32_t)ngroups;
    p.ni[2] = 1;                       // global_max, single workgroup
    launch("topk", 1, pc_with_flags(p));

    p = PC();
    p.off[0] = (uint32_t)off_of(bins);
    p.off[1] = (uint32_t)off_of(dmax);
    p.off[2] = (uint32_t)off_of(logits);
    p.ni[0] = (uint32_t)V;
    p.ni[2] = 2;                       // histogram
    launch("topk", 64, pc_with_flags(p));

    drain();

    const uint32_t* hb = (const uint32_t*)bins;
    float hi = *(const float*)dmax;
    const float lo_edge = hi - 160.0f;
    float t = lo_edge;
    {
        long acc = 0;
        for (int b = 4095; b >= 0; b--) {
            acc += hb[b];
            if (acc >= cap) { t = lo_edge + (float)b * (160.0f / 4096.0f); break; }
        }
    }

    p = PC();
    p.off[0] = (uint32_t)off_of(cnt);
    p.off[1] = (uint32_t)off_of(ids);
    p.off[2] = (uint32_t)off_of(vals);
    p.off[3] = (uint32_t)off_of(logits);
    p.ni[0] = (uint32_t)V;
    p.ni[1] = (uint32_t)cap;
    p.ni[2] = 3;                       // gather candidates
    p.nf[0] = t;
    launch("topk", 64, pc_with_flags(p));
    drain();

    int n = (int)*(const uint32_t*)cnt;
    if (n > cap) n = cap;
    memcpy(ids_host, ids, (size_t)n * 4);
    memcpy(vals_host, vals, (size_t)n * 4);
    return n;
}

#endif  // LLM_USE_VULKAN
