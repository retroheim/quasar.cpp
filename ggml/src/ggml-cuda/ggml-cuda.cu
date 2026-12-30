#include "ggml-cuda.h"
#include "ggml-cuda-kv-stream-testing.h"
#include "moe-devsort.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/graph-prefill.h"
#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/convrot.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fp8.cuh"
#include "ggml-cuda/fusion.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/internal-ops.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmv-cr.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/iqk/iqk.cuh"
#include "ggml-cuda/moe-reduce.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/l2-hint.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/gated_delta_net_replay.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/mmvq-tq.cuh"
#include "ggml-cuda/chain.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <list>
#include <map>
#include <functional>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
// Forward declarations for host-staged cross-GPU copy helpers
// (used by buffer ops before their definition site).
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static bool ggml_cuda_register_host_enabled() {
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int def = 1;
#else
    // pinning the mmap'd model hung or slowed some Linux systems (#6149), and the open kernel modules cannot pin read-only memory
    const int def = 0;
#endif
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_REGISTER_HOST", def) != 0 && !ggml_cuda_pinned_memory_disabled();
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
        // CUDA 13 dropped compute_61, so the Pascal code can only be compiled with an older toolkit
        GGML_LOG_INFO(
            "Consider compiling with CUDA 12, -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing (CUDA 13 cannot compile for compute_61).\n");
#else
        GGML_LOG_INFO(
            "Consider compiling with -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing.\n");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                    info.peer_access[id][id_other] = true;
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()),
    internal_async(std::make_unique<ggml_cuda_internal_async>()) {
}

#ifdef USE_CUDA_GRAPH
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(uint64_t graph_key, int64_t time_now) {
    // Give all cached graphs 10s to be reused after an idle period, without updating each graph.
    if (!cuda_graphs.empty() && time_now - last_graph_use_time >= 10'000'000) {
        next_graph_eviction_time = time_now + 10'000'000;
    }
    last_graph_use_time = time_now;

    // Sweep every 5s during active use, evicting graphs unused for at least 10s.
    if (time_now >= next_graph_eviction_time) {
        next_graph_eviction_time = time_now + 5'000'000;
        for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
            if (it->first != graph_key && time_now - it->second->last_used_time >= 10'000'000) {
                it = cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto it = cuda_graphs.find(graph_key);
    if (it == cuda_graphs.end()) {
        // prism: cap the number of cached graphs, evicting the least recently used
        while (cuda_graphs.size() >= max_cuda_graphs) {
            auto lru = cuda_graphs.begin();
            for (auto c = cuda_graphs.begin(); c != cuda_graphs.end(); ++c) {
                if (c->second->last_used_time < lru->second->last_used_time) {
                    lru = c;
                }
            }
            cuda_graphs.erase(lru);
        }
        it = cuda_graphs.emplace(graph_key, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    // pool blocks held across a graph go back to the pool before the pools are destroyed below
    fwht_q8_context.reset();
    // The cache buffers are raw device allocations, not pool memory: the VMM pool frees strict
    // LIFO and these are taken while transient pool allocations sit below them, so free order
    // here does not matter.
    auto free_buf = [](char * ptr, int dev) {
        if (ptr != nullptr) {
            ggml_cuda_set_device(dev);
            CUDA_CHECK(cudaFree(ptr));
        }
    };

    free_buf(q8_cache.ptr, q8_cache.dev);
    for (const auto & r : q8_cache.retired) {
        free_buf(r.ptr, r.dev);
    }
    free_buf(tq_rot_cache.ptr, tq_rot_cache.dev);
    for (const auto & r : tq_rot_cache.retired) {
        free_buf(r.ptr, r.dev);
    }

    q8_cache.ptr = nullptr;
    q8_cache.retired.clear();
    tq_rot_cache.ptr = nullptr;
    tq_rot_cache.retired.clear();

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_backend_cuda_phase_arena;
static void ggml_backend_cuda_phase_arena_release(ggml_backend_cuda_phase_arena_t arena);
static const char * ggml_backend_cuda_phase_arena_buffer_type_get_name(
    ggml_backend_buffer_type_t buft);

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    ggml_backend_cuda_phase_arena_t arena = nullptr;
    std::string name;
    std::function<void()> release; // set by the tiered (VRAM head + host tail) buffer; default cudaFree

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ggml_backend_cuda_buffer_context(
            int device, void * dev_ptr, ggml_backend_cuda_phase_arena_t arena) :
        device(device), dev_ptr(dev_ptr), arena(arena),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context();
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else if (ggml_cuda_info().peer_access[src_ctx->device][dst_ctx->device]) {
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_ctx->device, src->data, src_ctx->device, ggml_nbytes(src), cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemset(ctx->dev_ptr, value, buffer->size));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
    // tiered buffer (see ggml_backend_cuda_tier_buffer_type): the buffer is n_parts equal parts; the
    // first vram_frac of every part is backed by VRAM, the rest by pinned host memory mapped into the
    // same virtual range. vram_frac >= 1 is an ordinary device buffer.
    double vram_frac = 1.0;
    int    n_parts   = 1;
    std::string group; // tiered buffers of the same device and group share their staging buffers
};

static ggml_backend_buffer_t ggml_backend_cuda_tier_alloc(ggml_backend_buffer_type_t buft, size_t size);

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name ||
        buft->iface.get_name == ggml_backend_cuda_phase_arena_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    if (buft_ctx->vram_frac < 1.0 && size > 0) {
        return ggml_backend_cuda_tier_alloc(buft, size);
    }

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size_for_device(
        int device, const ggml_tensor * tensor) {
    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(
        ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    auto * buft_ctx = static_cast<ggml_backend_cuda_buffer_type_context *>(buft->context);
    return ggml_backend_cuda_buffer_type_get_alloc_size_for_device(buft_ctx->device, tensor);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i), 1.0, 1, std::string()},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

struct ggml_backend_cuda_phase_arena {
    int device = 0;
    void * data = nullptr;
    size_t size = 0;
    size_t compute_offset = 0;
    size_t compute_size = 0;
    bool compute_leased = false;
    size_t kv_size = 0;
    bool kv_leased = false;
    std::atomic<uint32_t> references{1};
    std::mutex mutex;
    std::string name;
    ggml_backend_buffer_type buffer_type{};
};

static void ggml_backend_cuda_phase_arena_acquire(ggml_backend_cuda_phase_arena_t arena) {
    arena->references.fetch_add(1, std::memory_order_relaxed);
}

static bool ggml_backend_cuda_phase_arena_bind_kv(
        ggml_backend_cuda_phase_arena_t arena, size_t size) {
    if (arena == nullptr || size == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(arena->mutex);
    if (arena->kv_leased || arena->compute_size == 0 || size > arena->compute_offset) {
        return false;
    }
    arena->kv_size = size;
    arena->kv_leased = true;
    ggml_backend_cuda_phase_arena_acquire(arena);
    return true;
}

static bool ggml_backend_cuda_phase_arena_can_resize_kv(
        ggml_backend_cuda_phase_arena_t arena, size_t size) {
    if (arena == nullptr || size == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(arena->mutex);
    return arena->kv_leased && size <= arena->compute_offset;
}

static void ggml_backend_cuda_phase_arena_resize_kv(
        ggml_backend_cuda_phase_arena_t arena, size_t size) {
    std::lock_guard<std::mutex> lock(arena->mutex);
    GGML_ASSERT(arena->kv_leased && size != 0 && size <= arena->compute_offset);
    arena->kv_size = size;
}

static void ggml_backend_cuda_phase_arena_unbind_kv(
        ggml_backend_cuda_phase_arena_t arena) {
    if (arena == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(arena->mutex);
        GGML_ASSERT(arena->kv_leased);
        arena->kv_size = 0;
        arena->kv_leased = false;
    }
    ggml_backend_cuda_phase_arena_release(arena);
}

static void ggml_backend_cuda_phase_arena_release(ggml_backend_cuda_phase_arena_t arena) {
    if (arena == nullptr || arena->references.fetch_sub(1, std::memory_order_acq_rel) != 1) {
        return;
    }

    ggml_cuda_set_device(arena->device);
    CUDA_CHECK(cudaFree(arena->data));
    delete arena;
}

ggml_backend_cuda_buffer_context::~ggml_backend_cuda_buffer_context() {
    if (arena == nullptr) {
        if (release) {
            release();
        } else {
            CUDA_CHECK(cudaFree(dev_ptr));
        }
        return;
    }

    {
        std::lock_guard<std::mutex> lock(arena->mutex);
        GGML_ASSERT(arena->compute_leased);
        arena->compute_leased = false;
    }
    ggml_backend_cuda_phase_arena_release(arena);
}

static const char * ggml_backend_cuda_phase_arena_buffer_type_get_name(
        ggml_backend_buffer_type_t buft) {
    auto * arena = static_cast<ggml_backend_cuda_phase_arena_t>(buft->context);
    return arena->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_cuda_phase_arena_buffer_type_alloc(
        ggml_backend_buffer_type_t buft, size_t size) {
    auto * arena = static_cast<ggml_backend_cuda_phase_arena_t>(buft->context);
    std::lock_guard<std::mutex> lock(arena->mutex);
    if (size == 0 || size > arena->compute_size || arena->compute_leased) {
        return nullptr;
    }

    arena->compute_leased = true;
    ggml_backend_cuda_phase_arena_acquire(arena);
    void * data = static_cast<char *>(arena->data) + arena->compute_offset;
    auto * context = new ggml_backend_cuda_buffer_context(arena->device, data, arena);
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, context, size);
}

static size_t ggml_backend_cuda_phase_arena_buffer_type_alignment(
        ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 128;
}

static size_t ggml_backend_cuda_phase_arena_buffer_type_alloc_size(
        ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    auto * arena = static_cast<ggml_backend_cuda_phase_arena_t>(buft->context);
    return ggml_backend_cuda_buffer_type_get_alloc_size_for_device(arena->device, tensor);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_phase_arena_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_phase_arena_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_phase_arena_buffer_type_alloc,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_cuda_phase_arena_buffer_type_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ ggml_backend_cuda_phase_arena_buffer_type_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ nullptr,
};

ggml_backend_cuda_phase_arena_t ggml_backend_cuda_phase_arena_new(int device, size_t size) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count() || size == 0) {
        return nullptr;
    }

    ggml_cuda_set_device(device);
    void * data = nullptr;
    const cudaError_t error = cudaMalloc(&data, size);
    if (error != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB phase arena on device %d failed: %s\n",
            __func__, size/1024.0/1024.0, device, cudaGetErrorString(error));
        return nullptr;
    }

    auto * arena = new ggml_backend_cuda_phase_arena;
    arena->device = device;
    arena->data = data;
    arena->size = size;
    arena->name = GGML_CUDA_NAME "_Phase_Arena" + std::to_string(device);
    arena->buffer_type = {
        /* .iface   = */ ggml_backend_cuda_phase_arena_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ arena,
    };
    return arena;
}

void ggml_backend_cuda_phase_arena_free(ggml_backend_cuda_phase_arena_t arena) {
    ggml_backend_cuda_phase_arena_release(arena);
}

size_t ggml_backend_cuda_phase_arena_size(ggml_backend_cuda_phase_arena_t arena) {
    return arena == nullptr ? 0 : arena->size;
}

bool ggml_backend_cuda_phase_arena_set_compute(
        ggml_backend_cuda_phase_arena_t arena, size_t offset, size_t size) {
    if (arena == nullptr || size == 0 || offset % 128 != 0 ||
            offset > arena->size || size > arena->size - offset) {
        return false;
    }

    std::lock_guard<std::mutex> lock(arena->mutex);
    if (arena->compute_leased || (arena->kv_leased && offset < arena->kv_size)) {
        return false;
    }
    arena->compute_offset = offset;
    arena->compute_size = size;
    return true;
}

ggml_backend_buffer_type_t ggml_backend_cuda_phase_arena_buffer_type(
        ggml_backend_cuda_phase_arena_t arena) {
    return arena == nullptr ? nullptr : &arena->buffer_type;
}

// Tiered device buffer: one contiguous device virtual range whose pages are backed partly by VRAM and
// partly by pinned host memory (cuMemCreate with a host location), so kernels address it like any
// device buffer. Used for the KV cache (llama_context_params.n_kv_vram_cells): the first vram_frac of
// every K/V tensor (the early positions) stays in VRAM, positions past that live in system RAM and are
// read over PCIe only once a sequence is that deep. Nothing in the attention kernels changes.
//
// Staging: each tiered buffer also gets a second virtual range that maps the same VRAM head pages and, in
// place of each host run, a VRAM staging buffer (one per part: K, V). An
// attention op whose K/V range reaches the host tail copies the used host rows into staging with the copy
// engine and reads the all-VRAM alias (ggml_cuda_tier_stage). GGML_CUDA_KV_TIER_STAGING=0 disables it.
// The tiered buffers of one device and group (one KV cache) share the staging buffers: their ops must run one at a time, on one stream.
void * ggml_cuda_tier_stage(int device, const void * ptr, size_t nbytes, cudaStream_t stream);

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct ggml_cuda_tier_entry {
    int         device;
    CUdeviceptr va, va2;
    size_t      total;
    std::vector<std::pair<size_t, size_t>> host_runs; // (offset, length) of the host-backed runs
};
static std::mutex                      g_tier_mutex;
static std::list<ggml_cuda_tier_entry> g_tier_entries; // a list: ggml_cuda_tier_stage uses an entry while other threads add buffers

static void ggml_cuda_tier_register(int device, CUdeviceptr va, CUdeviceptr va2, size_t total, const std::vector<std::pair<size_t, size_t>> & host_runs) {
    std::lock_guard<std::mutex> lock(g_tier_mutex);
    g_tier_entries.push_back({ device, va, va2, total, host_runs });
}

static void ggml_cuda_tier_unregister(CUdeviceptr va) {
    std::lock_guard<std::mutex> lock(g_tier_mutex);
    g_tier_entries.remove_if([va](const ggml_cuda_tier_entry & e) { return e.va == va; });
}

// VRAM staging buffers, one per (device, group, host run): run 0 is the K tail, run 1 is the V tail.
// Each tiered buffer that maps one holds a reference. The last release frees the VRAM.
struct ggml_cuda_tier_staging {
    CUmemGenericAllocationHandle h;
    size_t len;
    int    n_ref;
};
static std::map<std::tuple<int, std::string, int>, ggml_cuda_tier_staging> g_tier_staging;

static bool ggml_cuda_tier_staging_acquire(int device, const std::string & group, int slot, size_t len, CUmemGenericAllocationHandle * out) {
    std::lock_guard<std::mutex> lock(g_tier_mutex);
    const auto key = std::make_tuple(device, group, slot);
    auto it = g_tier_staging.find(key);
    if (it == g_tier_staging.end()) {
        CUmemAllocationProp pd = {};
        pd.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        pd.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        pd.location.id   = ggml_cuda_get_physical_device(device);
        CUmemGenericAllocationHandle h;
        if (cuMemCreate(&h, len, &pd, 0) != CUDA_SUCCESS) {
            return false;
        }
        GGML_LOG_INFO("%s: device %d, %s: staging buffer %d: %.2f MiB VRAM\n", __func__, device, group.c_str(), slot, len/1048576.0);
        it = g_tier_staging.emplace(key, ggml_cuda_tier_staging{ h, len, 0 }).first;
    }
    // a run longer than the staging buffer gets no alias
    if (it->second.len < len) {
        return false;
    }
    it->second.n_ref++;
    *out = it->second.h;
    return true;
}

static void ggml_cuda_tier_staging_release(int device, const std::string & group, int slot) {
    std::lock_guard<std::mutex> lock(g_tier_mutex);
    auto it = g_tier_staging.find(std::make_tuple(device, group, slot));
    if (it != g_tier_staging.end() && --it->second.n_ref == 0) {
        cuMemRelease(it->second.h);
        g_tier_staging.erase(it);
    }
}

// For a tensor range [ptr, ptr + nbytes) inside a tiered buffer with a staging alias: copy its host-backed
// bytes into the staging buffers (stream-ordered) and return the same range in the alias, whose pages are
// all VRAM. nullptr when ptr is not in such a buffer or no byte of the range is host-backed.
void * ggml_cuda_tier_stage(int device, const void * ptr, size_t nbytes, cudaStream_t stream) {
    const CUdeviceptr p = (CUdeviceptr) ptr;
    const ggml_cuda_tier_entry * e = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_tier_mutex);
        for (auto & it : g_tier_entries) {
            if (it.device == device && p >= it.va && p < it.va + it.total) {
                e = &it;
                break;
            }
        }
    }
    if (!e) {
        return nullptr;
    }
    const size_t lo = p - e->va, hi = std::min(e->total, lo + nbytes);
    bool any = false;
    for (auto & hr : e->host_runs) {
        const size_t a = std::max(lo, hr.first), b = std::min(hi, hr.first + hr.second);
        if (a < b) {
            CUDA_CHECK(cudaMemcpyAsync((void *) (e->va2 + a), (const void *) (e->va + a), b - a, cudaMemcpyDeviceToDevice, stream));
            any = true;
        }
    }
    return any ? (void *) (e->va2 + lo) : nullptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_tier_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * bctx = (ggml_backend_cuda_buffer_type_context *) buft->context;
    const int device   = bctx->device;
    const int physical = ggml_cuda_get_physical_device(device);

    CUmemAllocationProp pd = {};
    pd.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    pd.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pd.location.id   = physical;

    CUmemAllocationProp ph = {};
    ph.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    ph.location.type = CU_MEM_LOCATION_TYPE_HOST;
    ph.location.id   = 0;
#if !defined(_WIN32) && CUDA_VERSION >= 12020
    // the Linux driver does not accept CU_MEM_LOCATION_TYPE_HOST for cuMemCreate: use the GPU's host NUMA node
    {
        CUdevice cu_dev;
        int numa_id = -1;
        if (cuDeviceGet(&cu_dev, physical) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&numa_id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cu_dev) == CUDA_SUCCESS && numa_id >= 0) {
            ph.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
            ph.location.id   = numa_id;
        }
    }
#endif

    size_t gd = 0, gh = 0;
    CU_CHECK(cuMemGetAllocationGranularity(&gd, &pd, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    if (cuMemGetAllocationGranularity(&gh, &ph, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gh == 0) {
        gh = gd;
    }
    const size_t gran  = std::max(gd, gh);
    const size_t total = GGML_PAD(size, gran);
    const int    parts = std::max(1, bctx->n_parts);
    const size_t part  = size / parts;
    // the caller puts one tensor of the same size in each part, with no bytes left over
    GGML_ASSERT(size % parts == 0);

    // page p is VRAM when its start lies in the head of its part
    const size_t n_pages = total / gran;
    std::vector<bool> in_vram(n_pages);
    size_t n_vram = 0;
    for (size_t p = 0; p < n_pages; ++p) {
        const size_t off  = p * gran;
        const size_t ip   = std::min<size_t>(off / std::max<size_t>(part, 1), parts - 1);
        const size_t head = (size_t) (bctx->vram_frac * part);
        in_vram[p] = off - ip*part < head;
        n_vram += in_vram[p];
    }

    CUdeviceptr va = 0;
    CUresult r = cuMemAddressReserve(&va, total, gran, 0, 0);
    if (r != CUDA_SUCCESS) {
        GGML_LOG_ERROR("%s: cuMemAddressReserve(%.1f MiB) failed: %d\n", __func__, total/1048576.0, (int) r);
        return nullptr;
    }

    struct run { CUdeviceptr ptr; size_t len; CUmemGenericAllocationHandle h; };
    std::vector<run> runs;
    auto undo = [runs_p = &runs, va, total]() {
        for (auto & rr : *runs_p) {
            cuMemUnmap(rr.ptr, rr.len);
            cuMemRelease(rr.h);
        }
        cuMemAddressFree(va, total);
    };

    for (size_t p = 0; p < n_pages; ) {
        size_t q = p;
        while (q < n_pages && in_vram[q] == in_vram[p]) {
            ++q;
        }
        const size_t len = (q - p) * gran;
        CUmemGenericAllocationHandle h;
        r = cuMemCreate(&h, len, in_vram[p] ? &pd : &ph, 0);
        if (r != CUDA_SUCCESS) {
            const char * es = nullptr; cuGetErrorString(r, &es);
            GGML_LOG_ERROR("%s: cuMemCreate(%s, %.1f MiB) failed: %s\n", __func__, in_vram[p] ? "vram" : "host", len/1048576.0, es ? es : "?");
            undo();
            return nullptr;
        }
        r = cuMemMap(va + p*gran, len, 0, h, 0);
        if (r != CUDA_SUCCESS) {
            cuMemRelease(h);
            GGML_LOG_ERROR("%s: cuMemMap failed: %d\n", __func__, (int) r);
            undo();
            return nullptr;
        }
        runs.push_back({ va + p*gran, len, h });
        p = q;
    }

    CUmemAccessDesc ad = {};
    ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    ad.location.id   = physical;
    ad.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = cuMemSetAccess(va, total, &ad, 1);
    if (r != CUDA_SUCCESS) {
        GGML_LOG_ERROR("%s: cuMemSetAccess failed: %d\n", __func__, (int) r);
        undo();
        return nullptr;
    }

    GGML_LOG_INFO("%s: %s %.2f MiB: %.2f MiB VRAM + %.2f MiB host (%zu runs, %d parts)\n", __func__, bctx->name.c_str(),
        size/1048576.0, n_vram*gran/1048576.0, (n_pages - n_vram)*gran/1048576.0, runs.size(), parts);

    // staging alias (see the comment above ggml_cuda_tier_entry)
    CUdeviceptr va2 = 0;
    int n_staging = 0; // staging buffers that this buffer holds a reference to
    std::vector<std::pair<size_t, size_t>> host_runs;
    {
        static const bool staging = [] { const char * e = getenv("GGML_CUDA_KV_TIER_STAGING"); return !e || atoi(e) != 0; }();
        if (staging && cuMemAddressReserve(&va2, total, gran, 0, 0) == CUDA_SUCCESS) {
            bool ok = true;
            std::vector<CUdeviceptr> mapped;
            for (auto & rr : runs) {
                const size_t off = rr.ptr - va;
                CUmemGenericAllocationHandle h = rr.h;
                if (!in_vram[off / gran]) {
                    CUmemGenericAllocationHandle bh;
                    if (!ggml_cuda_tier_staging_acquire(device, bctx->group, n_staging, rr.len, &bh)) {
                        ok = false;
                        break;
                    }
                    n_staging++;
                    h = bh;
                    host_runs.push_back({ off, rr.len });
                }
                if (cuMemMap(va2 + off, rr.len, 0, h, 0) != CUDA_SUCCESS) {
                    ok = false;
                    break;
                }
                mapped.push_back(va2 + off);
            }
            ok = ok && cuMemSetAccess(va2, total, &ad, 1) == CUDA_SUCCESS;
            if (!ok) {
                for (size_t i = 0; i < mapped.size(); ++i) {
                    cuMemUnmap(mapped[i], runs[i].len);
                }
                cuMemAddressFree(va2, total);
                va2 = 0;
                host_runs.clear();
                for (; n_staging > 0; --n_staging) {
                    ggml_cuda_tier_staging_release(device, bctx->group, n_staging - 1);
                }
                GGML_LOG_WARN("%s: no staging alias for %s: its host tail is read over PCIe in place\n", __func__, bctx->name.c_str());
            } else {
                ggml_cuda_tier_register(device, va, va2, total, host_runs);
            }
        }
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(device, (void *) va);
    ctx->release = [runs, va, va2, total, device, n_staging, group = bctx->group]() {
        ggml_cuda_set_device(device);
        cudaDeviceSynchronize();
        if (va2) {
            ggml_cuda_tier_unregister(va);
            for (auto & rr : runs) {
                cuMemUnmap(va2 + (rr.ptr - va), rr.len);
            }
            cuMemAddressFree(va2, total);
            for (int i = 0; i < n_staging; ++i) {
                ggml_cuda_tier_staging_release(device, group, i);
            }
        }
        for (auto & rr : runs) {
            cuMemUnmap(rr.ptr, rr.len);
            cuMemRelease(rr.h);
        }
        cuMemAddressFree(va, total);
    };
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}
#else
void * ggml_cuda_tier_stage(int device, const void * ptr, size_t nbytes, cudaStream_t stream) {
    GGML_UNUSED(device); GGML_UNUSED(ptr); GGML_UNUSED(nbytes); GGML_UNUSED(stream);
    return nullptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_tier_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_UNUSED(size);
    GGML_LOG_ERROR("%s: tiered buffers need CUDA VMM (build without GGML_CUDA_NO_VMM)\n", __func__);
    GGML_UNUSED(buft);
    return nullptr;
}
#endif

// A device buffer type whose buffers keep vram_frac of each of n_parts equal parts in VRAM and the rest in
// pinned host memory mapped into the same device range. `tag` makes the name unique so a caller can ask
// for one buffer per tensor group. Returns nullptr when the device has no VMM.
// Buffers of types with the same device and `group` share their staging buffers.
// Lifetime: a type is never freed (one small context for each new name). The staging buffers are freed with the last buffer of their group.
ggml_backend_buffer_type_t ggml_backend_cuda_tier_buffer_type(int device, double vram_frac, int n_parts, const char * group, const char * tag) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    static std::map<std::string, ggml_backend_buffer_type *> cache;

    if (device < 0 || device >= ggml_backend_cuda_get_device_count() || !ggml_cuda_info().devices[device].vmm) {
        return nullptr;
    }
    const std::string name = std::string(GGML_CUDA_NAME) + std::to_string(device) + "_tier_" + (group ? group : "") + "_" + (tag ? tag : "") +
        "_" + std::to_string((int) (vram_frac * 1e6)) + "_" + std::to_string(n_parts);
    auto it = cache.find(name);
    if (it != cache.end()) {
        return it->second;
    }
    auto * ctx = new ggml_backend_cuda_buffer_type_context{device, name, 1.0, 1, std::string()};
    ctx->vram_frac = std::max(0.0, std::min(1.0, vram_frac));
    ctx->n_parts   = std::max(1, n_parts);
    ctx->group     = group ? group : "";
    auto * buft = new ggml_backend_buffer_type{
        /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context  = */ ctx,
    };
    cache[name] = buft;
    return buft;
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

// Whether a discrete device will accept a weight that stays in pinned host memory. Opt-in: the
// hardware can address it under unified addressing, but reads run at PCIe speed, and on the models
// measured so far leaving an embedding in plain CPU memory and gathering it there was slightly
// faster than gathering it on the GPU across the bus. It pays when the tensor is large enough that
// the VRAM matters and sparse enough that the reads do not.
static bool ggml_cuda_host_weights_enabled() {
    static const bool enabled = getenv("GGML_CUDA_ALLOW_HOST_WEIGHTS") != nullptr;
    return enabled;
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

struct ggml_backend_cuda_kv_stream_runtime {
    int device = 0;
    size_t stage_bytes = 0;
    uint32_t stage_slots = 0;
    size_t pool_bytes = 0;
    size_t maximum_pool_bytes = 0;
    size_t staging_pool_bytes = 0;
    size_t conversion_bytes = 0;
    uint32_t resident_layer_count = 0;
    void * stage_data = nullptr;
    ggml_backend_cuda_phase_arena_t phase_arena = nullptr;
    ggml_cuda_kv_stream_transfer_ring * transfer_ring = nullptr;
    ggml_cuda_kv_stream_resident_cache * resident_cache = nullptr;
    std::vector<int64_t> dirty_rows;
    uint32_t dirty_rows_remaining = 0;
    uint32_t verify_tokens = 0;
    uint32_t used_rows = UINT32_MAX;
    uint64_t staged_set_rows = 0;
    uint64_t staged_set_rows_bytes = 0;
    uint64_t generation = 0;

    std::atomic<uint32_t> references{1};
    ggml_backend_buffer_type buffer_type{};
};

// Process-wide count of live KV streaming runtimes. Lets
// ggml_cuda_graph_update_required skip its per-node kv_stream_generation
// scan entirely for the common case (no caller has ever enabled streaming),
// instead of paying that O(n_nodes * GGML_MAX_SRC) cost on every graph
// compute - including every decode step - regardless of whether streaming
// is in use at all.
static std::atomic<uint32_t> g_kv_stream_runtime_count{0};

struct ggml_backend_cuda_kv_stream_buffer_context {
    ggml_backend_cuda_kv_stream_runtime_t runtime = nullptr;
    void * host_data = nullptr;
};

static void ggml_backend_cuda_kv_stream_runtime_release(
        ggml_backend_cuda_kv_stream_runtime_t runtime) {
    if (runtime == nullptr || runtime->references.fetch_sub(1, std::memory_order_acq_rel) != 1) {
        return;
    }

    ggml_cuda_set_device(runtime->device);
    ggml_cuda_kv_stream_transfer_ring_free(runtime->transfer_ring);
    ggml_cuda_kv_stream_resident_cache_free(runtime->resident_cache);
    if (runtime->phase_arena != nullptr) {
        ggml_backend_cuda_phase_arena_unbind_kv(runtime->phase_arena);
    } else {
        CUDA_CHECK(cudaFree(runtime->stage_data));
    }
    delete runtime;
    g_kv_stream_runtime_count.fetch_sub(1, std::memory_order_acq_rel);
}

static const char * ggml_backend_cuda_kv_stream_buffer_type_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return GGML_CUDA_NAME "_KV_Stream_Host";
}

static bool ggml_backend_buft_is_cuda_kv_stream(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_cuda_kv_stream_buffer_type_name;
}

static void ggml_backend_cuda_kv_stream_buffer_free(ggml_backend_buffer_t buffer) {
    auto * context = static_cast<ggml_backend_cuda_kv_stream_buffer_context *>(buffer->context);
    CUDA_CHECK(cudaFreeHost(context->host_data));
    ggml_backend_cuda_kv_stream_runtime_release(context->runtime);
    delete context;
}

static void * ggml_backend_cuda_kv_stream_buffer_base(ggml_backend_buffer_t buffer) {
    auto * context = static_cast<ggml_backend_cuda_kv_stream_buffer_context *>(buffer->context);
    return context->host_data;
}

static void ggml_backend_cuda_kv_stream_buffer_memset(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    auto * context = static_cast<ggml_backend_cuda_kv_stream_buffer_context *>(buffer->context);
    ggml_cuda_kv_stream_resident_cache_reset(context->runtime->resident_cache);
    ++context->runtime->generation;
    memset(static_cast<char *>(tensor->data) + offset, value, size);
}

static void ggml_backend_cuda_kv_stream_buffer_set(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * context = static_cast<ggml_backend_cuda_kv_stream_buffer_context *>(buffer->context);
    ggml_cuda_kv_stream_resident_cache_reset(context->runtime->resident_cache);
    ++context->runtime->generation;
    memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

static void ggml_backend_cuda_kv_stream_buffer_get(
        ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

static void ggml_backend_cuda_kv_stream_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * context = static_cast<ggml_backend_cuda_kv_stream_buffer_context *>(buffer->context);
    ggml_cuda_kv_stream_resident_cache_reset(context->runtime->resident_cache);
    ++context->runtime->generation;
    memset(context->host_data, value, buffer->size);
}

static const ggml_backend_buffer_i ggml_backend_cuda_kv_stream_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_kv_stream_buffer_free,
    /* .get_base        = */ ggml_backend_cuda_kv_stream_buffer_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ ggml_backend_cuda_kv_stream_buffer_memset,
    /* .set_tensor      = */ ggml_backend_cuda_kv_stream_buffer_set,
    /* .get_tensor      = */ ggml_backend_cuda_kv_stream_buffer_get,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_cuda_kv_stream_buffer_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};

static ggml_backend_buffer_t ggml_backend_cuda_kv_stream_buffer_alloc(
        ggml_backend_buffer_type_t buft, size_t size) {
    auto * runtime = static_cast<ggml_backend_cuda_kv_stream_runtime_t>(buft->context);
    ggml_cuda_set_device(runtime->device);

    void * host_data = nullptr;
    // Direct GPU writes to mapped write-combined host memory can fault under
    // WDDM, including CUDA running through WSL. Keep the storage mapped, but
    // do not request write-combined memory for the authoritative KV cache.
    const unsigned int host_flags = cudaHostAllocMapped;
    const cudaError_t error = cudaHostAlloc(&host_data, size, host_flags);
    if (error != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB pinned KV storage failed: %s\n",
            __func__, size/1024.0/1024.0, cudaGetErrorString(error));
        return nullptr;
    }

    runtime->references.fetch_add(1, std::memory_order_relaxed);
    auto * context = new ggml_backend_cuda_kv_stream_buffer_context{runtime, host_data};
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_kv_stream_buffer_interface, context, size);
}

static size_t ggml_backend_cuda_kv_stream_buffer_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
}

static size_t ggml_backend_cuda_kv_stream_buffer_alloc_size(
        ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    return ggml_nbytes(tensor);
}

static bool ggml_backend_cuda_kv_stream_buffer_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_kv_stream_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_kv_stream_buffer_type_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_kv_stream_buffer_alloc,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_cuda_kv_stream_buffer_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ ggml_backend_cuda_kv_stream_buffer_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ ggml_backend_cuda_kv_stream_buffer_is_host,
};

static ggml_backend_cuda_kv_stream_runtime_t ggml_backend_cuda_kv_stream_runtime_new_impl(
        ggml_backend_cuda_kv_stream_params params,
        ggml_backend_cuda_phase_arena_t phase_arena,
        size_t maximum_pool_bytes) {
    if (params.device < 0 || params.device >= ggml_backend_cuda_get_device_count() ||
        params.stage_bytes == 0 || params.stage_slots == 0 ||
        params.stage_bytes > std::numeric_limits<size_t>::max()/params.stage_slots) {
        return nullptr;
    }

    const bool resident_enabled =
        params.pool_bytes != 0 || params.resident_layer_count != 0 || params.page_tokens != 0;
    const size_t scratch_bytes = params.stage_bytes*params.stage_slots;
    if (params.conversion_bytes > std::numeric_limits<size_t>::max() - scratch_bytes) {
        return nullptr;
    }
    const size_t minimum_pool_bytes = scratch_bytes + params.conversion_bytes;
    if (resident_enabled && (params.pool_bytes <= minimum_pool_bytes ||
            params.resident_layer_count == 0 || params.page_tokens != 256)) {
        return nullptr;
    }

    const size_t pool_bytes = resident_enabled ? params.pool_bytes : minimum_pool_bytes;
    if (phase_arena == nullptr) {
        maximum_pool_bytes = pool_bytes;
    } else if (phase_arena->device != params.device ||
            maximum_pool_bytes < pool_bytes ||
            maximum_pool_bytes > phase_arena->size ||
            params.conversion_bytes >= maximum_pool_bytes ||
            !ggml_backend_cuda_phase_arena_bind_kv(phase_arena, pool_bytes)) {
        return nullptr;
    }

    auto * runtime = new ggml_backend_cuda_kv_stream_runtime;
    runtime->device      = params.device;
    runtime->stage_bytes = params.stage_bytes;
    runtime->stage_slots = params.stage_slots;
    runtime->pool_bytes  = pool_bytes;
    runtime->maximum_pool_bytes = maximum_pool_bytes;
    runtime->conversion_bytes = params.conversion_bytes;
    runtime->staging_pool_bytes = runtime->pool_bytes - runtime->conversion_bytes;
    GGML_ASSERT(runtime->staging_pool_bytes >= scratch_bytes);
    runtime->resident_layer_count = params.resident_layer_count;
    runtime->phase_arena = phase_arena;

    ggml_cuda_set_device(params.device);
    if (phase_arena != nullptr) {
        runtime->stage_data = phase_arena->data;
    } else {
        const cudaError_t error = cudaMalloc(&runtime->stage_data, runtime->pool_bytes);
        if (error != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: allocating %.2f MiB KV staging on device %d failed: %s\n",
                __func__, runtime->pool_bytes/1024.0/1024.0,
                params.device, cudaGetErrorString(error));
            delete runtime;
            return nullptr;
        }
    }

    auto cleanup = [&]() {
        ggml_cuda_kv_stream_transfer_ring_free(runtime->transfer_ring);
        ggml_cuda_kv_stream_resident_cache_free(runtime->resident_cache);
        if (runtime->phase_arena != nullptr) {
            ggml_backend_cuda_phase_arena_unbind_kv(runtime->phase_arena);
        } else if (runtime->stage_data != nullptr) {
            CUDA_CHECK(cudaFree(runtime->stage_data));
        }
        delete runtime;
    };

    if (resident_enabled) {
        runtime->resident_cache = ggml_cuda_kv_stream_resident_cache_new(
            runtime->stage_data, runtime->staging_pool_bytes, scratch_bytes, params.stage_bytes,
            params.resident_layer_count, params.page_tokens);
        if (runtime->resident_cache == nullptr) {
            cleanup();
            return nullptr;
        }
    }

    const size_t maximum_staging_pool_bytes =
        maximum_pool_bytes - runtime->conversion_bytes;
    const size_t ring_capacity = resident_enabled ?
        maximum_staging_pool_bytes/runtime->stage_bytes : runtime->stage_slots;
    if (ring_capacity == 0 || ring_capacity > UINT32_MAX) {
        cleanup();
        return nullptr;
    }
    runtime->transfer_ring = ggml_cuda_kv_stream_transfer_ring_new(
        runtime->stage_data, runtime->stage_bytes, uint32_t(ring_capacity),
        runtime->conversion_bytes == 0 ? nullptr :
            static_cast<char *>(runtime->stage_data) + runtime->staging_pool_bytes,
        runtime->conversion_bytes,
        params.decode_span_pages);
    if (runtime->transfer_ring == nullptr) {
        cleanup();
        return nullptr;
    }
    GGML_ASSERT(ggml_cuda_kv_stream_transfer_ring_set_active_slots(
        runtime->transfer_ring, runtime->stage_slots));

    runtime->buffer_type = {
        /* .iface   = */ ggml_backend_cuda_kv_stream_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), params.device),
        /* .context = */ runtime,
    };
    g_kv_stream_runtime_count.fetch_add(1, std::memory_order_acq_rel);
    return runtime;
}

ggml_backend_cuda_kv_stream_runtime_t ggml_backend_cuda_kv_stream_runtime_new(
        ggml_backend_cuda_kv_stream_params params) {
    return ggml_backend_cuda_kv_stream_runtime_new_impl(params, nullptr, 0);
}

ggml_backend_cuda_kv_stream_runtime_t
ggml_backend_cuda_kv_stream_runtime_new_in_phase_arena(
        ggml_backend_cuda_phase_arena_t arena,
        size_t maximum_pool_bytes,
        ggml_backend_cuda_kv_stream_params params) {
    return ggml_backend_cuda_kv_stream_runtime_new_impl(
        params, arena, maximum_pool_bytes);
}

void ggml_backend_cuda_kv_stream_runtime_free(ggml_backend_cuda_kv_stream_runtime_t runtime) {
    ggml_backend_cuda_kv_stream_runtime_release(runtime);
}

ggml_backend_buffer_type_t ggml_backend_cuda_kv_stream_buffer_type(
        ggml_backend_cuda_kv_stream_runtime_t runtime) {
    return runtime == nullptr ? nullptr : &runtime->buffer_type;
}

size_t ggml_backend_cuda_kv_stream_stage_bytes(ggml_backend_cuda_kv_stream_runtime_t runtime) {
    return runtime == nullptr ? 0 : runtime->stage_bytes;
}

uint32_t ggml_backend_cuda_kv_stream_stage_slots(ggml_backend_cuda_kv_stream_runtime_t runtime) {
    return runtime == nullptr ? 0 : runtime->stage_slots;
}

uint32_t ggml_backend_cuda_kv_stream_resident_pages_per_layer(
        ggml_backend_cuda_kv_stream_runtime_t runtime) {
    return runtime == nullptr ? 0 :
        ggml_cuda_kv_stream_resident_cache_pages_per_layer(runtime->resident_cache);
}

size_t ggml_backend_cuda_kv_stream_pool_bytes(
        ggml_backend_cuda_kv_stream_runtime_t runtime) {
    return runtime == nullptr ? 0 : runtime->pool_bytes;
}

bool ggml_backend_cuda_kv_stream_resize_pool(
        ggml_backend_cuda_kv_stream_runtime_t runtime,
        size_t pool_bytes,
        uint32_t active_pages_per_layer,
        uint32_t stage_slots) {
    if (runtime == nullptr || runtime->resident_cache == nullptr ||
            pool_bytes <= runtime->conversion_bytes ||
            pool_bytes > runtime->maximum_pool_bytes ||
            stage_slots == 0 ||
            runtime->stage_bytes > std::numeric_limits<size_t>::max()/stage_slots) {
        GGML_LOG_ERROR(
            "%s: invalid resize request: pool=%zu, maximum=%zu, conversion=%zu, page=%zu, ring=%u\n",
            __func__, pool_bytes,
            runtime == nullptr ? size_t(0) : runtime->maximum_pool_bytes,
            runtime == nullptr ? size_t(0) : runtime->conversion_bytes,
            runtime == nullptr ? size_t(0) : runtime->stage_bytes,
            stage_slots);
        return false;
    }
    if (runtime->phase_arena == nullptr) {
        return pool_bytes == runtime->pool_bytes &&
            ggml_backend_cuda_kv_stream_reconfigure(
                runtime, active_pages_per_layer, stage_slots);
    }

    const size_t staging_pool_bytes = pool_bytes - runtime->conversion_bytes;
    const size_t scratch_bytes = runtime->stage_bytes*stage_slots;
    if (scratch_bytes >= staging_pool_bytes) {
        GGML_LOG_ERROR(
            "%s: ring consumes resized staging pool: scratch=%zu, staging=%zu\n",
            __func__, scratch_bytes, staging_pool_bytes);
        return false;
    }
    if (!ggml_backend_cuda_phase_arena_can_resize_kv(
            runtime->phase_arena, pool_bytes)) {
        GGML_LOG_ERROR(
            "%s: resized KV overlaps compute slice: pool=%zu, compute_offset=%zu\n",
            __func__, pool_bytes, runtime->phase_arena->compute_offset);
        return false;
    }

    const bool pool_changed = runtime->pool_bytes != pool_bytes;
    const bool ring_changed = runtime->stage_slots != stage_slots;
    const bool layout_changed =
        ggml_cuda_kv_stream_resident_cache_decode_active_pages(
            runtime->resident_cache) != active_pages_per_layer;
    if (!pool_changed && !ring_changed && !layout_changed) {
        return true;
    }

    ggml_cuda_set_device(runtime->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!ggml_cuda_kv_stream_resident_cache_reshape(
            runtime->resident_cache, staging_pool_bytes,
            scratch_bytes, active_pages_per_layer)) {
        GGML_LOG_ERROR(
            "%s: resident layout rejected resize: staging=%zu, scratch=%zu, active_pages=%u\n",
            __func__, staging_pool_bytes, scratch_bytes,
            active_pages_per_layer);
        return false;
    }
    GGML_ASSERT(ggml_cuda_kv_stream_transfer_ring_set_active_slots(
        runtime->transfer_ring, stage_slots));
    ggml_cuda_kv_stream_transfer_ring_set_conversion_data(
        runtime->transfer_ring,
        runtime->conversion_bytes == 0 ? nullptr :
            static_cast<char *>(runtime->stage_data) + staging_pool_bytes);
    ggml_cuda_kv_stream_transfer_ring_reset_span_tuner(runtime->transfer_ring);
    ggml_backend_cuda_phase_arena_resize_kv(runtime->phase_arena, pool_bytes);

    runtime->pool_bytes = pool_bytes;
    runtime->staging_pool_bytes = staging_pool_bytes;
    runtime->stage_slots = stage_slots;
    runtime->dirty_rows.clear();
    runtime->dirty_rows_remaining = 0;
    runtime->verify_tokens = 0;
    runtime->used_rows = UINT32_MAX;
    runtime->staged_set_rows = 0;
    runtime->staged_set_rows_bytes = 0;
    ++runtime->generation;
    return true;
}

bool ggml_backend_cuda_kv_stream_reconfigure(
        ggml_backend_cuda_kv_stream_runtime_t runtime,
        uint32_t active_pages_per_layer,
        uint32_t stage_slots) {
    if (runtime == nullptr || runtime->resident_cache == nullptr || stage_slots == 0 ||
            runtime->stage_bytes > std::numeric_limits<size_t>::max()/stage_slots) {
        return false;
    }

    const size_t scratch_bytes = runtime->stage_bytes*stage_slots;
    if (scratch_bytes > runtime->staging_pool_bytes) {
        return false;
    }

    const bool ring_changed = runtime->stage_slots != stage_slots;
    const bool layout_changed =
        ggml_cuda_kv_stream_resident_cache_decode_active_pages(
            runtime->resident_cache) != active_pages_per_layer;
    if (!ring_changed && !layout_changed) {
        return true;
    }

    ggml_cuda_set_device(runtime->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!ggml_cuda_kv_stream_resident_cache_reshape(
            runtime->resident_cache, KV_STREAM_KEEP_BYTES,
            scratch_bytes, active_pages_per_layer) ||
        !ggml_cuda_kv_stream_transfer_ring_set_active_slots(
            runtime->transfer_ring, stage_slots)) {
        return false;
    }
    if (layout_changed && !ring_changed) {
        ggml_cuda_kv_stream_transfer_ring_reset_span_tuner(runtime->transfer_ring);
    }

    runtime->stage_slots = stage_slots;
    runtime->dirty_rows.clear();
    runtime->dirty_rows_remaining = 0;
    runtime->verify_tokens = 0;
    runtime->used_rows = UINT32_MAX;
    runtime->staged_set_rows = 0;
    runtime->staged_set_rows_bytes = 0;
    ++runtime->generation;
    return true;
}


bool ggml_backend_cuda_kv_stream_repartition(
        ggml_backend_cuda_kv_stream_runtime_t runtime, uint32_t stage_slots) {
    if (runtime == nullptr || runtime->resident_cache == nullptr || stage_slots == 0 ||
        runtime->stage_bytes > std::numeric_limits<size_t>::max()/stage_slots) {
        return false;
    }

    const size_t scratch_bytes = runtime->stage_bytes*stage_slots;
    if (scratch_bytes > runtime->staging_pool_bytes) {
        return false;
    }

    const bool changed = runtime->stage_slots != stage_slots;
    ggml_cuda_set_device(runtime->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!ggml_cuda_kv_stream_transfer_ring_set_active_slots(runtime->transfer_ring, stage_slots) ||
        !ggml_cuda_kv_stream_resident_cache_reshape(
            runtime->resident_cache, KV_STREAM_KEEP_BYTES,
            scratch_bytes, KV_STREAM_KEEP_PAGES)) {
        return false;
    }
    runtime->stage_slots = stage_slots;
    runtime->dirty_rows.clear();
    runtime->dirty_rows_remaining = 0;
    runtime->verify_tokens = 0;
    runtime->used_rows = UINT32_MAX;
    runtime->staged_set_rows = 0;
    runtime->staged_set_rows_bytes = 0;
    runtime->generation += changed;
    return true;
}

bool ggml_backend_cuda_kv_stream_set_decode_layout(
        ggml_backend_cuda_kv_stream_runtime_t runtime,
        uint32_t active_pages_per_layer) {
    if (runtime == nullptr || runtime->resident_cache == nullptr) {
        return false;
    }
    if (ggml_cuda_kv_stream_resident_cache_decode_active_pages(
            runtime->resident_cache) == active_pages_per_layer) {
        return true;
    }

    ggml_cuda_set_device(runtime->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!ggml_cuda_kv_stream_resident_cache_reshape(
            runtime->resident_cache, KV_STREAM_KEEP_BYTES,
            KV_STREAM_KEEP_BYTES, active_pages_per_layer)) {
        return false;
    }
    ggml_cuda_kv_stream_transfer_ring_reset_span_tuner(runtime->transfer_ring);
    runtime->dirty_rows.clear();
    runtime->dirty_rows_remaining = 0;
    runtime->verify_tokens = 0;
    runtime->used_rows = UINT32_MAX;
    runtime->staged_set_rows = 0;
    runtime->staged_set_rows_bytes = 0;
    ++runtime->generation;
    return true;
}

bool ggml_backend_cuda_kv_stream_mark_dirty_rows(
        ggml_backend_cuda_kv_stream_runtime_t runtime,
        const int64_t * rows, size_t count) {
    if (runtime == nullptr || rows == nullptr || count == 0 ||
            !ggml_cuda_kv_stream_resident_cache_mark_dirty_rows(
                runtime->resident_cache, rows, count)) {
        return false;
    }
    runtime->verify_tokens = 0;
    runtime->used_rows = UINT32_MAX;
    runtime->dirty_rows.assign(rows, rows + count);
    // Every attention layer sharing this runtime updates both K and V.
    const uint64_t set_rows_uses = 2ULL*runtime->resident_layer_count;
    runtime->dirty_rows_remaining = set_rows_uses > UINT32_MAX ?
        UINT32_MAX : uint32_t(set_rows_uses);
    return true;
}

ggml_backend_cuda_kv_stream_stats ggml_backend_cuda_kv_stream_get_stats(
        ggml_backend_cuda_kv_stream_runtime_t runtime) {
    if (runtime == nullptr) {
        return {};
    }
    const auto stats = ggml_cuda_kv_stream_resident_cache_get_stats(runtime->resident_cache);
    const auto transfer_stats = ggml_cuda_kv_stream_transfer_ring_get_stats(runtime->transfer_ring);
    return {
        stats.resident_hits,
        stats.resident_misses,
        stats.streamed_pages,
        stats.host_to_device_bytes,
        stats.resident_attention_spans,
        stats.resident_pages_attended,
        stats.streamed_attention_spans,
        stats.streamed_pages_attended,
        stats.mma_prefill_attention_spans,
        transfer_stats.asynchronous_page_uploads,
        transfer_stats.host_to_device_copy_commands,
        transfer_stats.compute_stream_waits,
        transfer_stats.stage_slot_reuses,
        transfer_stats.cross_layer_prefetches,
        transfer_stats.deadline_samples,
        transfer_stats.deadline_misses,
        transfer_stats.ring_peak_occupancy,
        runtime->staged_set_rows,
        runtime->staged_set_rows_bytes,
    };
}

bool ggml_backend_cuda_kv_stream_stage_upload(
        ggml_backend_cuda_kv_stream_runtime_t runtime,
        uint32_t slot,
        size_t offset,
        const void * source,
        size_t size) {
    if (runtime == nullptr || slot >= runtime->stage_slots ||
        offset > runtime->stage_bytes || size > runtime->stage_bytes - offset ||
        (size > 0 && source == nullptr)) {
        return false;
    }

    ggml_cuda_set_device(runtime->device);
    void * destination = static_cast<char *>(runtime->stage_data) + slot*runtime->stage_bytes + offset;
    const cudaError_t error = cudaMemcpy(destination, source, size, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: staging upload failed: %s\n", __func__, cudaGetErrorString(error));
        return false;
    }
    return true;
}

bool ggml_backend_cuda_kv_stream_stage_download(
        ggml_backend_cuda_kv_stream_runtime_t runtime,
        uint32_t slot,
        size_t offset,
        void * destination,
        size_t size) {
    if (runtime == nullptr || slot >= runtime->stage_slots ||
        offset > runtime->stage_bytes || size > runtime->stage_bytes - offset ||
        (size > 0 && destination == nullptr)) {
        return false;
    }

    ggml_cuda_set_device(runtime->device);
    const void * source = static_cast<const char *>(runtime->stage_data) + slot*runtime->stage_bytes + offset;
    const cudaError_t error = cudaMemcpy(destination, source, size, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: staging download failed: %s\n", __func__, cudaGetErrorString(error));
        return false;
    }
    return true;
}

static ggml_backend_cuda_kv_stream_runtime_t ggml_cuda_kv_stream_runtime_from_tensor(
        const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr ||
            !ggml_backend_buft_is_cuda_kv_stream(tensor->buffer->buft)) {
        return nullptr;
    }

    auto * context = static_cast<ggml_backend_cuda_kv_stream_buffer_context *>(tensor->buffer->context);
    return context->runtime;
}

static bool ggml_cuda_kv_stream_fattn_fits(const ggml_tensor * dst) {
    GGML_ASSERT(dst != nullptr && dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    auto * k_runtime = ggml_cuda_kv_stream_runtime_from_tensor(k);
    auto * v_runtime = ggml_cuda_kv_stream_runtime_from_tensor(v);
    if (k_runtime == nullptr || v_runtime == nullptr || k_runtime != v_runtime) {
        return false;
    }
    return ggml_cuda_flash_attn_ext_streamed_supported(dst, k_runtime->stage_bytes);
}

static void ggml_cuda_kv_stream_fattn(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_kv_stream_fattn_fits(dst));

    const ggml_tensor * k = dst->src[1];
    auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(k);
    GGML_ASSERT(runtime->device == ctx.device);
    ggml_cuda_flash_attn_ext_streamed(
        ctx, dst, runtime->transfer_ring, runtime->resident_cache);
}

static std::vector<ggml_backend_cuda_kv_stream_runtime_t> ggml_cuda_kv_stream_prepare_graph(
        const ggml_cgraph * cgraph, cudaStream_t compute_stream) {
    std::vector<ggml_backend_cuda_kv_stream_runtime_t> runtimes;
    std::unordered_set<ggml_backend_cuda_kv_stream_runtime_t> seen;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_FLASH_ATTN_EXT) {
            continue;
        }
        auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(node->src[1]);
        if (runtime != nullptr && runtime == ggml_cuda_kv_stream_runtime_from_tensor(node->src[2]) &&
                seen.insert(runtime).second) {
            // The verification marker belongs to this submission only.
            ggml_cuda_kv_stream_graph_begin(runtime->transfer_ring, runtime->verify_tokens, runtime->used_rows);
            runtime->verify_tokens = 0;
            runtime->used_rows = UINT32_MAX;
            runtimes.push_back(runtime);
        }
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_FLASH_ATTN_EXT || !ggml_cuda_kv_stream_fattn_fits(node)) {
            continue;
        }
        auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(node->src[1]);
        (void) ggml_cuda_kv_stream_graph_add_attention(
            runtime->transfer_ring, runtime->resident_cache, node);
    }

    for (auto * runtime : runtimes) {
        ggml_cuda_kv_stream_graph_finalize(runtime->transfer_ring, compute_stream);
    }
    return runtimes;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_iqk_rows(ggml_type src_type) { return ggml_cuda_iqk_get_to_fp32_rows(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_iqk_rows(ggml_type src_type) { return ggml_cuda_iqk_get_to_bf16_rows(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_iqk_rows(ggml_type src_type) { return ggml_cuda_iqk_get_to_fp16_rows(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_row_meta_size(src0->type) != 0) {
            // ik_llama.cpp row-scaled types: rows carry a scale in front, dequantize them row by row
            GGML_ASSERT(nb01 == ggml_row_size(src0->type, ne00) && ggml_is_contiguous(src0));
            traits::convert_iqk_rows(src0->type)(src0->data, src0_alloc.get(), ggml_nrows(src0), ne00, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
        } else if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16 && src0->type != GGML_TYPE_PQ1_0) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32 || src0->type == GGML_TYPE_PQ1_0) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    // quasar: the ik_llama.cpp / PrismML types only have some of the dequantizers; fall back to a compute type
    // whose src0 converter exists (row-scaled types dequantize through convert_iqk_rows and are not affected)
    if (ggml_row_meta_size(src0->type) == 0 && src0->type != GGML_TYPE_F32) {
        const auto has_convert = [&](ggml_type ct) {
            switch (ct) {
                case GGML_TYPE_F32:  return src0->type == GGML_TYPE_F32  || ggml_get_to_fp32_cuda(src0->type) != nullptr;
                case GGML_TYPE_BF16: return src0->type == GGML_TYPE_BF16 || ggml_get_to_bf16_cuda(src0->type) != nullptr;
                case GGML_TYPE_F16:  return src0->type == GGML_TYPE_F16  || ggml_get_to_fp16_cuda(src0->type) != nullptr;
                default:             return false;
            }
        };
        if (!has_convert(compute_type)) {
            for (ggml_type ct : { GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16 }) {
                if (has_convert(ct)) {
                    compute_type = ct;
                    break;
                }
            }
        }
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_mul_mat_q1_hopper(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// PQ2_0 mat-vec for Pascal, 1-4 columns, bit-identical to the generic mmvq there. The generic kernel (4 warps,
// 32 blocks per iteration) gives thread t = 32*w + lane the 32-chunks t, t+128, ...: it sums them in order into
// v[w], then warp 0 adds ((v0 + v1) + v2) + v3 and does the warp butterfly. Here ONE warp keeps that order for a
// whole row (lane owns chunks lane + 32*w + 128*i), so there is no shared memory and no block barrier, and does 4
// rows at once. Activations use the decode-free PQ2 layout (quantize.cu): sum(q*(c-1)) = sum(q*c) - sum(q) is the
// same integer as the generic byte-perm decode, and d2*d8*sumi is the same float product.
template <int ncols>
static __global__ void __launch_bounds__(128) mul_mat_vec_pq2_0_ordered(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst) {
    constexpr int R = 4;
    const int lane = threadIdx.x & 31;
    const int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    if (row0 >= nrows_x) {
        return;
    }
    const int    nchunk    = ncols_x / QK8_1;
    const size_t col_bytes = (size_t) stride_col_y * sizeof(block_q8_1);
    const size_t ds_off    = (size_t) stride_col_y * QK8_1;
    const char * y         = (const char *) vy;

    float s[R][ncols];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        float v[R][ncols] = {};
        for (int c = 32*w + lane; c < nchunk; c += 128) {
            uint32_t w0[R], w1[R];
            float    d2[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = min(row0 + r, nrows_x - 1); // clamped rows are computed but not stored
                const block_pq2_0 * blk = (const block_pq2_0 *) vx + (int64_t) row*stride_row_x + (c >> 2);
                const uint16_t    * qp  = (const uint16_t *) (blk->qs + (c & 3)*8); // blocks are only 2-byte aligned
                d2[r] = blk->d;
                w0[r] = (uint32_t) qp[0] | ((uint32_t) qp[1] << 16);
                w1[r] = (uint32_t) qp[2] | ((uint32_t) qp[3] << 16);
            }
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                const char * yc = y + j*col_bytes;
                const int4  a0  = *(const int4 *) (yc + c*QK8_1);
                const int4  a1  = *(const int4 *) (yc + c*QK8_1 + 16);
                const half2 ds  = *(const half2 *) (yc + ds_off + c*sizeof(half2));
                const float d8  = __low2float(ds);
                const int   qs  = __half_as_short(__high2half(ds));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int sumi = 0;
                    sumi = ggml_cuda_dp4a((int) ((w0[r] >> 0) & 0x03030303u), a0.x, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w0[r] >> 2) & 0x03030303u), a0.y, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w0[r] >> 4) & 0x03030303u), a0.z, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w0[r] >> 6) & 0x03030303u), a0.w, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w1[r] >> 0) & 0x03030303u), a1.x, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w1[r] >> 2) & 0x03030303u), a1.y, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w1[r] >> 4) & 0x03030303u), a1.z, sumi);
                    sumi = ggml_cuda_dp4a((int) ((w1[r] >> 6) & 0x03030303u), a1.w, sumi);
                    sumi -= qs;
                    v[r][j] += d2[r] * d8 * sumi;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                s[r][j] = w == 0 ? v[r][j] : s[r][j] + v[r][j];
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float sum = warp_reduce_sum<WARP_SIZE>(s[r][j]);
            if (lane == 0 && row0 + r < nrows_x) {
                dst[(int64_t) j*stride_col_dst + row0 + r] = sum;
            }
        }
    }
}

static void ggml_cuda_mul_mat_pq2_0_ordered(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS
    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), ne11*ne10_padded*sizeof(block_q8_1)/QK8_1);
    quantize_row_q8_1_cuda((const float *) src1->data, nullptr, src1_q8_1.get(), GGML_CUDA_Q8_1_PQ2, ne10,
        nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float), ne10_padded, ne11, 1, 1, stream);
    const dim3 blocks((ne01 + 15) / 16), threads(128);
    const int sx = nb01/ggml_type_size(src0->type), sy = ne10_padded/QK8_1, sd = nb1/sizeof(float);
    const void * x = src0->data;
    const char * yq = src1_q8_1.get();
    float * d = (float *) dst->data;
    switch (ne11) {
        case 1: mul_mat_vec_pq2_0_ordered<1><<<blocks, threads, 0, stream>>>(x, yq, d, ne00, ne01, sx, sy, sd); break;
        case 2: mul_mat_vec_pq2_0_ordered<2><<<blocks, threads, 0, stream>>>(x, yq, d, ne00, ne01, sx, sy, sd); break;
        case 3: mul_mat_vec_pq2_0_ordered<3><<<blocks, threads, 0, stream>>>(x, yq, d, ne00, ne01, sx, sy, sd); break;
        case 4: mul_mat_vec_pq2_0_ordered<4><<<blocks, threads, 0, stream>>>(x, yq, d, ne00, ne01, sx, sy, sd); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

// GGML_CUDA_IQK_MMQ=0 sends prefill on the ik_llama.cpp quant types back to dequantize + cuBLAS (A/B knob).
bool ggml_cuda_iqk_mmq_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("GGML_CUDA_IQK_MMQ");
        return s == nullptr || atoi(s) != 0;
    }();
    return enabled;
}

// GGML_TQ_MMQ: 0 = off, unset or any other value = native TQ MMQ prefill for every TQ type with a
// config. Read once: it is a libc call per mul_mat node otherwise.
static bool ggml_cuda_tq_mmq_env() {
    static const bool env = [] {
        const char * e = getenv("GGML_TQ_MMQ");
        return e == nullptr || strcmp(e, "0") != 0;
    }();
    return env;
}

static bool ggml_cuda_tq_mmq_supported(const ggml_tensor * src0, const int cc) {
    if (!ggml_cuda_tq_mmq_env()) {
        return false;
    }

    const int id = ggml_cuda_get_device();
    return ggml_cuda_mmq_has_config(src0->type, src0->ne[1], cc, ggml_cuda_info().devices[id].smpbo);
}

// If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
// But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
static bool ggml_cuda_bad_padding_clear(const ggml_tensor * src0) {
    return ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
}

// True when this process drives multiple GPUs of differing compute archs (e.g. an
// RDNA4 gfx1201 + gfx1200 tensor-split). rocBLAS/Tensile caches a GEMM solution's code
// object process-globally without the arch in the key, so the same problem run on both
// archs reuses one arch's module on the other device -> "no kernel image is available"
// (program ISA gfx1200 not compatible with device ISA gfx1201). Used to steer float
// GEMMs onto ggml's own per-arch mmf kernel instead of cuBLAS.
static bool ggml_cuda_mixed_gpu_archs() {
#if defined(GGML_USE_HIP)
    static const bool mixed = [] {
        // a non-zero value sends float GEMMs back to rocBLAS, to test a ROCm that has
        // ROCm/rocm-libraries#4781
        const char * no_workaround = getenv("GGML_CUDA_NO_MIXED_ARCH_WORKAROUND");
        if (no_workaround != nullptr && std::atoi(no_workaround) != 0) {
            return false;
        }
        const ggml_cuda_device_info & info = ggml_cuda_info();
        for (int id = 1; id < info.device_count; ++id) {
            if (info.devices[id].cc != info.devices[0].cc) {
                return true;
            }
        }
        return false;
    }();
    return mixed;
#else
    // cuBLAS has no cross-arch code-object cache, so mixed NVIDIA archs keep the cuBLAS path.
    return false;
#endif // defined(GGML_USE_HIP)
}

// mmf can substitute for cuBLAS on the mixed-arch path, but its non-MUL_MAT_ID kernel
// only handles up to 16 dst columns per launch. Slice src1/dst along the column (ne[1])
// dimension and run mmf per <=16-column block. Requires a 2D problem (ne[2]==ne[3]==1)
// and contiguous column stride, which the caller checks via ggml_cuda_can_chunk_mmf.
static void ggml_cuda_mul_mat_f_chunked(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t ncols = src1->ne[1];
    for (int64_t c0 = 0; c0 < ncols; c0 += 16) {
        const int64_t cn = MIN((int64_t) 16, ncols - c0);
        ggml_tensor s1 = *src1;
        s1.ne[1] = cn;
        s1.data  = (char *) src1->data + c0*src1->nb[1];
        ggml_tensor d = *dst;
        d.ne[1] = cn;
        d.data  = (char *) dst->data + c0*dst->nb[1];
        ggml_cuda_mul_mat_f(ctx, src0, &s1, nullptr, &d);
    }
}

// mmf casts src1 to the src0 type, so it cannot keep the F32 precision requested for a F16/BF16 src0
static bool ggml_cuda_mul_mat_needs_f32_src1(const ggml_tensor * src0, const ggml_tensor * dst) {
    return ggml_prec_get_acc(dst) == GGML_PREC_F32 && src0->type != GGML_TYPE_F32;
}

// The mixed-arch chunked-mmf workaround applies only to a 2D float GEMM whose src0 meets
// mmf's structural preconditions (checked with a representative 16-column batch).
static bool ggml_cuda_can_chunk_mmf(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!ggml_cuda_mixed_gpu_archs()) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type)) {
        return false;
    }
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (ggml_is_transposed(src0) || ggml_is_transposed(src1) || !ggml_is_contiguous(src1)) {
        return false;
    }
    if (ggml_cuda_mul_mat_needs_f32_src1(src0, dst)) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    return ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, /*src1_ncols=*/16, /*mul_mat_id=*/false);
}

// mmvf fallback of the mixed-arch chunked-mmf workaround for a float src0 that mmf cannot
// take (e.g. an F32 MoE router on RDNA4, which has no F32 MMA, so ggml_cuda_should_use_mmf
// declines it and the cuBLAS path aborts with the rocBLAS/Tensile cross-arch mismatch).
// Slice along ne[1] and run mmvf per <=MMVF_MAX_BATCH_SIZE block.
static void ggml_cuda_mul_mat_vec_f_chunked(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // One launch instead of ncols/MMVF_MAX_BATCH_SIZE: view the full column blocks of src1/dst
    // as channels of MMVF_MAX_BATCH_SIZE columns each and let mmvf broadcast the single src0
    // channel over them (channel_x = channel_dst / channel_ratio).
    const int64_t ncols   = src1->ne[1];
    const int64_t nfull   = ncols / MMVF_MAX_BATCH_SIZE;
    const int64_t c_tail  = nfull * MMVF_MAX_BATCH_SIZE;
    if (nfull > 0) {
        ggml_tensor s1 = *src1;
        s1.ne[1] = MMVF_MAX_BATCH_SIZE;
        s1.ne[2] = nfull;
        s1.nb[2] = MMVF_MAX_BATCH_SIZE*src1->nb[1];
        s1.nb[3] = nfull*s1.nb[2];
        ggml_tensor d = *dst;
        d.ne[1] = MMVF_MAX_BATCH_SIZE;
        d.ne[2] = nfull;
        d.nb[2] = MMVF_MAX_BATCH_SIZE*dst->nb[1];
        d.nb[3] = nfull*d.nb[2];
        ggml_cuda_mul_mat_vec_f(ctx, src0, &s1, nullptr, &d);
    }
    if (c_tail < ncols) {
        ggml_tensor s1 = *src1;
        s1.ne[1] = ncols - c_tail;
        s1.data  = (char *) src1->data + c_tail*src1->nb[1];
        ggml_tensor d = *dst;
        d.ne[1] = ncols - c_tail;
        d.data  = (char *) dst->data + c_tail*dst->nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src0, &s1, nullptr, &d);
    }
}

static bool ggml_cuda_can_chunk_mmvf(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!ggml_cuda_mixed_gpu_archs()) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type)) {
        return false;
    }
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (ggml_is_transposed(src0) || ggml_is_transposed(src1) || !ggml_is_contiguous(src1)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // mmvf is the only F32-precision kernel here for a F16/BF16 src0: ne11 = 1 checks the layout only and skips the speed limit for wide weights
    const int64_t ne11 = ggml_cuda_mul_mat_needs_f32_src1(src0, dst) ? 1 : MMVF_MAX_BATCH_SIZE;
    return ggml_cuda_should_use_mmvf(src0, src1->type, cc, ggml_cuda_info().devices[ctx.device].warp_size, ne11, /*mul_mat_id=*/false);
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue or cuBLASLt fp8 fold),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0_, const ggml_tensor * src1_, ggml_tensor * dst) {
    // Q8_CR weights are stored rotated: rotate the activations with the same
    // matrix and run the standard Q8_0 kernels (the rotations cancel)
    ggml_cuda_pool_alloc<float> src1_rot_buf;
    ggml_tensor src1_rot;
    ggml_tensor src0_q8_0;
    ggml_tensor src0_q5_0;
    ggml_tensor src0_q6_K_cr;

    const ggml_tensor * src0 = src0_;
    const ggml_tensor * src1 = src1_;

    // ik_llama.cpp types: mat-vec for small batches, MMQ for larger ones (Volta+ NVIDIA), dequantize + cuBLAS otherwise
    if (ggml_cuda_is_iqk_type(src0->type)) {
        const int iqk_cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (src1->type == GGML_TYPE_F32 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE) {
            ggml_cuda_iqk_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        } else if (ggml_cuda_iqk_mmq_enabled() && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                   ggml_cuda_should_use_mmq(src0->type, iqk_cc, src1->ne[1], /*n_experts =*/ 0)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        } else {
            ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        }
        return false;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool is_cr = src0->type == GGML_TYPE_Q8_CR ||
                       src0->type == GGML_TYPE_Q5_CR ||
                       src0->type == GGML_TYPE_Q6_CR;
    if (is_cr) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        const bool direct_inverse = (cc <= GGML_CUDA_CC_PASCAL && src1->ne[1] == 1) ||
                                    src0->ne[1] <= 4;
        if (direct_inverse && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                ggml_is_contiguously_allocated(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
            if (ggml_cuda_mul_mat_vec_cr(src0->type, src0->data, (const float *) src1->data,
                    (float *) dst->data, src0->ne[1], src1->ne[1], src0->ne[0], cc, ctx.stream())) {
                return false;
            }
        }

        const bool bad_padding_clear =
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
        if (cc > GGML_CUDA_CC_PASCAL && !bad_padding_clear &&
                src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                src1->ne[0] % QK8_CR == 0 && ggml_is_contiguously_allocated(src0) &&
                ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
            const ggml_tensor * src0_fast = nullptr;
            if (src0->type == GGML_TYPE_Q8_CR) {
                src0_q8_0 = *src0;
                src0_q8_0.type = GGML_TYPE_Q8_0;
                src0_q8_0.nb[0] = sizeof(block_q8_0);
                src0_fast = &src0_q8_0;
            } else if (src0->type == GGML_TYPE_Q5_CR) {
                src0_q5_0 = *src0;
                src0_q5_0.type = GGML_TYPE_Q5_0;
                src0_q5_0.nb[0] = sizeof(block_q5_0);
                src0_fast = &src0_q5_0;
            } else {
                src0_q6_K_cr = *src0;
                src0_q6_K_cr.type = GGML_TYPE_Q6_K;
                src0_fast = &src0_q6_K_cr;
            }

            if (ggml_cuda_should_use_mmvq(src0_fast->type, cc, src1->ne[1])) {
                ggml_cuda_mul_mat_vec_q(ctx, src0_fast, src1, nullptr, dst, nullptr, true);
                return false;
            }
            if (ggml_cuda_should_use_mmq(src0_fast->type, cc, src1->ne[1], /*n_experts =*/ 0)) {
                ggml_cuda_mul_mat_q(ctx, src0_fast, src1, nullptr, dst, true);
                return false;
            }
        }
    }
#endif

    if (src0->type == GGML_TYPE_Q8_CR) {
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(src1) || src1->ne[0] % QK8_CR != 0) {
            GGML_ABORT("%s: Q8_CR requires f32 contiguous activations with rows divisible by QK8_CR", __func__);
        }

        src1_rot_buf.alloc(ctx.pool(), ggml_nelements(src1));

        src1_rot   = *src1;
        src1_rot.data = src1_rot_buf.get();
        ggml_cuda_convrot_rotate(ctx, src1, (float *) src1_rot.data);

        src0_q8_0 = *src0;
        src0_q8_0.type = GGML_TYPE_Q8_0;
        src0_q8_0.nb[0] = sizeof(block_q8_0);

        src0 = &src0_q8_0;
        src1 = &src1_rot;
    } else if (src0->type == GGML_TYPE_Q5_CR) {
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(src1) || src1->ne[0] % QK8_CR != 0) {
            GGML_ABORT("%s: Q5_CR requires f32 contiguous activations with rows divisible by QK8_CR", __func__);
        }

        src1_rot_buf.alloc(ctx.pool(), ggml_nelements(src1));

        src1_rot   = *src1;
        src1_rot.data = src1_rot_buf.get();
        ggml_cuda_convrot_rotate(ctx, src1, (float *) src1_rot.data);

        src0_q5_0 = *src0;
        src0_q5_0.type = GGML_TYPE_Q5_0;
        src0_q5_0.nb[0] = sizeof(block_q5_0);

        src0 = &src0_q5_0;
        src1 = &src1_rot;
    } else if (src0->type == GGML_TYPE_Q6_CR) {
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(src1) || src1->ne[0] % QK8_CR != 0) {
            GGML_ABORT("%s: Q6_CR requires f32 contiguous activations with rows divisible by QK8_CR", __func__);
        }

        src1_rot_buf.alloc(ctx.pool(), ggml_nelements(src1));

        src1_rot   = *src1;
        src1_rot.data = src1_rot_buf.get();
        ggml_cuda_convrot_rotate(ctx, src1, (float *) src1_rot.data);

        src0_q6_K_cr = *src0;
        src0_q6_K_cr.type = GGML_TYPE_Q6_K;

        src0 = &src0_q6_K_cr;
        src1 = &src1_rot;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales, few-row mmq for F8_E4M3
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // A padded view in a compute buffer cannot have its padding cleared (see ggml_cuda_bad_padding_clear), so use cuBLAS.
    const bool bad_padding_clear = ggml_cuda_bad_padding_clear(src0);
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // TQ weight types use the fused dp4a path (decode) or runtime q8_0 conversion + cuBLAS (prefill),
    // never mmvq/mmq (mmvq's type switch has no TQ cases and aborts).
    const bool is_tq_weight = (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S ||
                               src0->type == GGML_TYPE_TQ3_4S);

    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVF (F8_E4M3), MMVQ and MMQ
    const bool use_mmq_few = !is_tq_weight && ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);

    if (!use_mmq_few && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, /*mul_mat_id =*/ false)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return false;
    }
    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // Pascal PQ2_0 at 1-4 columns (decode, MTP verify and draft head): same sums as the generic mmvq, faster
    if (src0->type == GGML_TYPE_PQ2_0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_VOLTA &&
            !ggml_cuda_batch_invariant() && ne11 <= 4 && ne00 % QK_PQ2_0 == 0 &&
            ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 && ggml_is_contiguous(src0) && src1->type == GGML_TYPE_F32 &&
            ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        ggml_cuda_mul_mat_pq2_0_ordered(ctx, src0, src1, dst);
        return false;
    }

    if (!use_mmq_few && !is_tq_weight && ggml_cuda_should_use_mmvq(src0, src1, cc)) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
        return fold;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if ((src0->type == GGML_TYPE_Q1_0 || src0->type == GGML_TYPE_PQ2_0) && ne11 >= 128 && src1->type == GGML_TYPE_F32
            && ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)
            && ggml_cuda_mul_mat_q1_hopper(ctx, src0, src1, dst)) {
        // handled by the opt-in Hopper wgmma path (returns false to fall through when unsupported)
        return false;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    // TQ weight types: fused dp4a path (decode) or runtime q8_0 conversion + cuBLAS (prefill).
    // Note: upstream removed the fork's `!split` guard, so TQ weights on multi-GPU split layouts
    // are routed to the fused kernel like any other batch (the split layout is not specially handled).
    //
    // The fused TQ kernels index src1/dst as flat contiguous buffers (no nb[] stride handling in
    // mmvq-tq.cu), so permuted/viewed activations (e.g. DeepSeek-V4 MLA projections) must take the
    // stride-aware cuBLAS fallback below, which dequantizes TQ via ggml_get_to_fp16_cuda.
    // They also treat src1 as one [K, N] matrix. For contiguous src1 and dst against a 2D weight
    // that is exact with N = ne11*ne12*ne13, so the column count below folds the batch dims in: a
    // hybrid model's GDN output projection takes [K, n_seq_tokens, n_seqs], and with several
    // sequences in a ubatch only the first sequence's columns used to be computed. A batched
    // (3D/4D) weight is not one matrix, so it takes the cuBLAS fallback.
    const bool    tq_fast_path_ok = src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
                                    src0->ne[2] == 1 && src0->ne[3] == 1;
    const int64_t tq_ncols        = ggml_nrows(src1);

    // GGML_TYPE_TQ3_1S: the fused warp-scalar kernel (mul_mat_tq3_1s_multi /
    // tq_prerotate_activation in mmvq-tq.cu) is disabled here pending a fix.
    // Root-caused via eval-callback node-diffing on DeepSeek-V4-Flash (real
    // TQ3_1S attn/ffn weights, CUDA vs CPU-oracle): output for some MUL_MAT
    // nodes (e.g. blk.N.attn_q_a, a 4096->1024 low-rank bottleneck) diverges
    // ~2%/layer, compounding over 61 layers into incoherent generation on
    // CUDA (coherent on CPU/Metal). The math of the fused kernel (per-block
    // WHT rotation + centroid dot product) was verified bit-for-bit
    // equivalent to the (known-correct) dequantize_tq3_1s inverse-WHT used
    // by the cuBLAS fallback, and switching the pre-rotated activation
    // buffer from half to float (removing one candidate precision loss)
    // made no measurable difference — so this is very likely a reduction-
    // order/cancellation sensitivity in the kernel's per-lane accumulation
    // for real (non-synthetic) weight/activation distributions rather than
    // a simple indexing bug: test-backend-ops MUL_MAT cases at the exact
    // failing shape (tq3_1s, m=1024, n=8, k=4096) pass with random data.
    // Disabling *only* TQ3_1S here (confirmed via a direct A/B on the CUDA0
    // repro: forcing all TQ mul_mats through cuBLAS restores coherent
    // output) routes it to the verified-correct dequant+cuBLAS path below.
    // TQ4_1S (dp4a and the AMD scalar variant) is untouched — no model on
    // hand uses it and there's no evidence it shares this bug, so the fast
    // path stays enabled for that type to avoid regressing existing users.
#if defined(GGML_USE_HIP)
    // HIP A/B (gfx1100): the TQ3_1S fused-kernel disable was root-caused and
    // confirmed only on CUDA0 (DeepSeek-V4). Reduction-order cancellation is
    // hardware-specific, so test the fused path on RDNA3 rather than inheriting
    // the CUDA disable and forcing the slow dequant+hipBLAS path.
    // Toggleable for the perplexity A/B: fused-on by default on gfx1100,
    // TQ3_FUSE_OFF=1 forces the verified dequant+hipBLAS path.
    static const bool tq3_fuse_off = (getenv("TQ3_FUSE_OFF") != nullptr);
    const bool tq3_1s_fused_disabled = (src0->type == GGML_TYPE_TQ3_1S || src0->type == GGML_TYPE_TQ3_4S) && tq3_fuse_off;
#else
    const bool tq3_1s_fused_disabled = (src0->type == GGML_TYPE_TQ3_1S || src0->type == GGML_TYPE_TQ3_4S);
#endif

    if (is_tq_weight && tq_fast_path_ok && !tq3_1s_fused_disabled && tq_ncols <= MMVQ_MAX_BATCH_SIZE) {
        // Fused TQ weight mul_mat with pre-rotated activations via warp shuffle WHT
        // Handles ne[1]=1 (decode) and ne[1]≤8 (multi-token / speculative decoding)
        ggml_cuda_mul_mat_tq(ctx, src0, src1, dst);
        return false;
    }
    if (is_tq_weight && tq_fast_path_ok
            && (amd_mfma_available(cc) || amd_wmma_available(cc) || GGML_CUDA_CC_IS_RDNA2(cc))
            && ggml_cuda_tq_mmq_supported(src0, cc)) {
        // Phase 2: native int8 MMQ prefill via activation pre-rotation.
        // GGML_TQ_MMQ=0 falls back to the cuBLAS path below.
        if (src0->type == GGML_TYPE_TQ3_1S || src0->type == GGML_TYPE_TQ3_4S) {
            ggml_cuda_mul_mat_tq3_1s_mmq(ctx, src0, src1, dst);
        } else {
            ggml_cuda_mul_mat_tq4_1s_mmq(ctx, src0, src1, dst);
        }
        return false;
    }
    if (is_tq_weight && tq_fast_path_ok && src0->type == GGML_TYPE_TQ4_1S) {
        // Large prefill: runtime TQ4_1S -> q8_0 scratch conversion + cuBLAS
        ggml_cuda_mul_mat_tq4_1s_cublas(ctx, src0, src1, dst);
        return false;
    }

    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }

    if (ggml_cuda_can_chunk_mmf(ctx, src0, src1, dst)) {
        // Heterogeneous-arch multi-GPU: the cuBLAS call below aborts with a rocBLAS/Tensile
        // cross-arch code-object mismatch (see ggml_cuda_mixed_gpu_archs). Run this large-batch
        // float GEMM through ggml's own per-arch mmf kernel in <=16-column slices instead.
        ggml_cuda_mul_mat_f_chunked(ctx, src0, src1, dst);
        return false;
    }

    if (ggml_cuda_can_chunk_mmvf(ctx, src0, src1, dst)) {
        // Same mixed-arch guard, for a float src0 that mmf declines (e.g. an F32 MoE router
        // on RDNA4, which has no F32 MMA). Route it through ggml's per-arch mmvf kernel in
        // <=MMVF_MAX_BATCH_SIZE slices rather than the cross-arch-unsafe cuBLAS GEMM.
        ggml_cuda_mul_mat_vec_f_chunked(ctx, src0, src1, dst);
        return false;
    }

    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    return false;
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
// per-expert pointer table: the paths that read the table on device (no host sync). Every other table node goes
// through the sorted fallback in ggml_cuda_mul_mat_id, which copies the table to the host.
// Keep in sync with the table dispatch in ggml_cuda_mul_mat_id.
static bool ggml_cuda_mul_mat_id_table_on_device(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    const int64_t n_tokens = dst->ne[2];
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S) {
        return n_tokens <= MMVQ_MAX_BATCH_SIZE && ggml_is_contiguous(src1);
    }
    if (ggml_is_quantized(src0->type)) {
        if (n_tokens <= MMVQ_MAX_BATCH_SIZE && n_tokens <= get_mmvq_mmid_max_batch(src0->type, cc)) {
            return true;
        }
        // MMQ handles any batch; prefer it over the cuBLAS-faster heuristic because the alternative syncs the host
        return ggml_cuda_should_use_mmq(src0->type, cc, /*ne11=*/1, /*n_experts=*/src0->ne[2]);
    }
    // f32/f16/bf16 experts: the mat-vec kernel reads the table on device up to its batch limit (same layout
    // requirements as ggml_cuda_should_use_mmvf; table entries are expert base addresses, aligned by the allocator)
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) {
        return false;
    }
    const size_t ts = ggml_type_size(src0->type);
    return n_tokens <= MMVF_MAX_BATCH_SIZE && src0->ne[0] % 2 == 0 && src0->nb[0] == ts && src0->nb[1] % (2*ts) == 0;
}

static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return true;
    }

    // ik_llama.cpp types: device-routed mat-vec, or MMQ for prefill batches; both read the table on device, no host sync
    if (ggml_cuda_is_iqk_type(src0->type)) {
        return false;
    }

    // per-expert pointer table: MMVQ, MMQ and the small-batch TQ matvec read it on device, everything else takes the
    // sorted fallback
    if (ggml_mul_mat_id_get_expert_table(dst)) {
        return !ggml_cuda_mul_mat_id_table_on_device(src0, src1, dst, cc);
    }

    // TQ weights: the device-routed matvec (ggml_cuda_mul_mat_id_tq) is capture-safe at small batch with
    // contiguous src1; the TQ4_1S MMQ prefill path is opt-in, everything else synchronizes.
    // Keep in sync with the dispatch in ggml_cuda_mul_mat_id.
    if (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S) {
        return dst->ne[2] > MMVQ_MAX_BATCH_SIZE || !ggml_is_contiguous(src1);
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    // ik_llama.cpp types: MMQ for prefill-sized batches (reads the expert table on device), otherwise one mat-vec
    // block per (token, expert slot)
    if (ggml_cuda_is_iqk_type(src0->type)) {
        const int iqk_cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (ggml_cuda_iqk_mmq_enabled() && ne2 > MMVQ_MAX_BATCH_SIZE &&
                ggml_cuda_should_use_mmq(src0->type, iqk_cc, ne12, /*n_experts=*/ne02)) {
            if (ggml_mul_mat_id_get_expert_table(dst)) {
                // negative ids select no expert: the kernel skips them, so their dst rows must read as zero
                CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), ctx.stream()));
            }
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return false;
        }
        ggml_cuda_iqk_mul_mat_vec_q(ctx, src0, src1, ids, dst);
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // per-expert pointer table (ggml_mul_mat_id_set_expert_table): MMVQ, MMQ and the small-batch TQ matvec read
    // expert e from table[e] on device; every other path (large-batch TQ, MMF/MMVF, cuBLAS) goes through the sorted
    // fallback below, which reads the table on the host. Keep in sync with ggml_cuda_mul_mat_id_needs_sync.
    const ggml_tensor * expert_table = ggml_mul_mat_id_get_expert_table(dst);
    if (expert_table) {
        GGML_ASSERT(expert_table->type == GGML_TYPE_I64 && ggml_nelements(expert_table) == ne02);
        // negative ids select no expert (llama_moe_offload / upstream MoE cache convention): the kernels skip them, so
        // their dst rows must read as zero
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), ctx.stream()));
        if ((src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S) && src1->type == GGML_TYPE_F32 &&
                ne2 <= MMVQ_MAX_BATCH_SIZE && ggml_is_contiguous(src1)) {
            ggml_cuda_mul_mat_id_tq(ctx, src0, src1, ids, dst);
            return false;
        }
        if (ggml_cuda_mul_mat_id_table_on_device(src0, src1, dst, cc)) {
            if (ggml_is_quantized(src0->type)) {
                if (ne2 <= MMVQ_MAX_BATCH_SIZE && ne2 <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                } else {
                    ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
                }
            } else {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
            }
            return false;
        }
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    // TQ weights: small batch uses the capture-safe device-routed matvec (ggml_cuda_mul_mat_id_tq);
    // large batch falls through to the dequant-to-f16 cuBLAS path, which synchronizes the stream.
    const bool is_tq_weight_id = (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S ||
                                  src0->type == GGML_TYPE_TQ3_4S);
    // the TQ mat-vec and MMQ paths read an F32 src1, a BF16 src1 with TQ weights takes the sorted fallback
    if ((src1->type == GGML_TYPE_F32 || (src1->type == GGML_TYPE_BF16 && !is_tq_weight_id)) && dst->type == GGML_TYPE_F32 && !expert_table) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (is_tq_weight_id && ggml_is_contiguous(src1)) {
                // Device-side expert routing: no host sync, so the whole decode step is graph-capturable.
                ggml_cuda_mul_mat_id_tq(ctx, src0, src1, ids, dst);
                return false;
            }
            if (ggml_is_quantized(src0->type) && !is_tq_weight_id) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return false;
        }
        // Phase 2: native TQ4_1S MFMA MMQ for large-batch (prefill) MoE experts (gfx90a). Reached
        // only when ne2 > MMVQ_MAX_BATCH_SIZE (the small-batch TQ path above returns for decode).
        // Pre-rotates the activation once, then runs MMQ_ID with the TQ4_1S int8-centroid load_tiles,
        // avoiding the 2x-slower dequant-to-f16 cuBLAS fallback so native TQ4_1S experts (GGML_TQ_NATIVE=1 skips the loader's Q8_0 repack)
        // keep their ~1.7x-smaller 5bpw footprint without a prefill penalty. See ggml_cuda_tq_mmq_env.
        // ggml_cuda_mul_mat_q asserts packed ids rows (ids->nb[0] == 4) and refuses to clear the
        // padding of a padded src0 view in a compute buffer. Those two layouts keep the sorted
        // per-expert path below, as they did before MMQ was on by default.
        if (is_tq_weight_id && (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S ||
                                src0->type == GGML_TYPE_TQ3_4S)
                && (amd_mfma_available(cc) || amd_wmma_available(cc) || GGML_CUDA_CC_IS_RDNA2(cc))
                && ggml_is_contiguous(src1) && ids->nb[0] == ggml_element_size(ids)
                && !ggml_cuda_bad_padding_clear(src0) && ggml_cuda_tq_mmq_supported(src0, cc)) {
            if (src0->type == GGML_TYPE_TQ3_1S || src0->type == GGML_TYPE_TQ3_4S) {
                ggml_cuda_mul_mat_id_tq3_1s_mmq(ctx, src0, src1, ids, dst);
            } else {
                ggml_cuda_mul_mat_id_tq4_1s_mmq(ctx, src0, src1, ids, dst);
            }
            return false;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        }

        if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);
    std::vector<int32_t> tokens_per_expert(ne02, 0);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    // one zero row after the sorted rows: the slots of negative ids (no expert) read it back
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)*ne0*ts_dst_sorted);
    CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne2*n_expert_used*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));

    // per-expert pointer table: read it to the host together with the routing (both synchronize below)
    std::vector<int64_t> expert_table_host;
    if (expert_table) {
        expert_table_host.resize(ne02);
        CUDA_CHECK(cudaMemcpyAsync(expert_table_host.data(), expert_table->data, ne02*sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    }

    // Build the expert routing: ids_to_sorted | ids_from_sorted packed into ids_buf_dev,
    // plus tokens_per_expert. By default this is done on-device (a counting sort) so the
    // GPU is not left idle copying ids to the host and sorting token-slots by expert on
    // the CPU. Set GGML_MOE_HOST_ROUTE=1 to force the original host-side routing loop.
    static const bool moe_host_route = (getenv("GGML_MOE_HOST_ROUTE") != nullptr);
    if (!moe_host_route) {
        ggml_cuda_pool_alloc<int32_t> tpe_dev(ctx.pool(), ne02);
        ggml_cuda_pool_alloc<int32_t> off_dev(ctx.pool(), ne02);
        ggml_cuda_pool_alloc<int32_t> fill_dev(ctx.pool(), ne02);
        ggml_cuda_moe_build_sorted_ids(
            ids->data, (int)ne12, (int)n_expert_used, (int)ne02, (int)ne11,
            ids->nb[0], ids->nb[1],
            ids_buf_dev.ptr, ids_buf_dev.ptr + ne_get_rows,
            tpe_dev.ptr, off_dev.ptr, fill_dev.ptr, stream);
        // Only tokens_per_expert (ne02 ints) needs to reach the host, for GEMM sizing.
        CUDA_CHECK(cudaMemcpyAsync(tokens_per_expert.data(), tpe_dev.ptr, ne02*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        std::vector<int32_t> ids_to_sorted_host;
        ids_to_sorted_host.reserve(2*ne_get_rows);
        std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

        std::vector<char> ids_host(ggml_nbytes(ids));
        CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
            for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
                for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                    const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                    assert(expert_to_use < ne02); // negative: no expert, see below
                    if (expert_to_use == i02) {
                        ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                        ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                        tokens_per_expert[i02]++;
                        // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                        // break;
                    }
                }
            }
        }

        // negative ids select no expert: their slots read the zero row after the sorted rows, and the sorted rows past
        // the selected ones gather row 0, which no GEMM reads
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                if (expert_to_use < 0 || expert_to_use >= ne02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ne_get_rows;
                }
            }
        }
        GGML_ASSERT(ids_to_sorted_host.size() <= size_t(ne_get_rows));
        ids_to_sorted_host.resize(ne_get_rows, 0);

        ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

        CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // the sorted rows past the selected ones gather row 0, which no GEMM reads (see the routing above)
    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = expert_table ? (char *) (uintptr_t) expert_table_host[i02] : (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
static __global__ void mul_mat_scale_dense(float * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] *= *(const float *) ((const char *) scale + si);
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
static __global__ void mul_mat_scale_id(float * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] *= *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride);
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    float       * dst_d   = (float       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast, for MUL_MAT_ID it also goes through ids to leave the skipped slots (id -1) at zero
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (is_id) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : per_expert ? scale->nb[0] : 0);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool ggml_cuda_kv_stream_staged_set_rows_range(
        const ggml_backend_cuda_kv_stream_runtime_t runtime, const ggml_tensor * dst,
        int64_t * first_row, int64_t * row_count) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    // set_rows_cuda_turbo{2,3,4,5,6} (set-rows.cu) write F32 -> turbo K/V but
    // don't accept a row-base offset, which the true page-staging path below
    // relies on. Force turbo writes through the online_write mirror fallback
    // instead (two absolute-position ggml_cuda_op_set_rows calls, no offset
    // needed).
    if (ggml_cuda_is_turbo_type(dst->type)) {
        return false;
    }
    if (runtime == nullptr || runtime->resident_cache == nullptr ||
            runtime->dirty_rows_remaining == 0 || runtime->dirty_rows.size() <= 1 ||
            src0 == nullptr || src1 == nullptr || src0->type != GGML_TYPE_F32 ||
            src1->type != GGML_TYPE_I64 ||
            !ggml_backend_cuda_kv_stream_get_type_capabilities(
                dst->type).online_write ||
            src0->ne[1] != int64_t(runtime->dirty_rows.size()) ||
            ggml_nelements(src1) != int64_t(runtime->dirty_rows.size()) ||
            src0->ne[2] != 1 || src0->ne[3] != 1 ||
            dst->nb[1] != ggml_row_size(dst->type, dst->ne[0])) {
        return false;
    }

    const int64_t first = runtime->dirty_rows.front();
    const int64_t count = int64_t(runtime->dirty_rows.size());
    if (first < 0 || first + count > dst->ne[1]) {
        return false;
    }
    for (int64_t i = 1; i < count; ++i) {
        if (runtime->dirty_rows[size_t(i)] != first + i) {
            return false;
        }
    }

    *first_row = first;
    *row_count = count;
    return true;
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS: {
            bool staged = false;
            bool mirrored = false;
            if (auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(dst);
                    runtime != nullptr && runtime->resident_cache != nullptr) {
                ggml_cuda_kv_stream_resident_cache_mark_dirty(
                    runtime->resident_cache, dst, dst->src[1]);
                int64_t first_row = 0;
                int64_t row_count = 0;
                staged = ggml_cuda_kv_stream_staged_set_rows_range(
                    runtime, dst, &first_row, &row_count);
                if (runtime->dirty_rows_remaining > 0) {
                    --runtime->dirty_rows_remaining;
                }
                if (staged) {
                    void * mirror_data = nullptr;
                    ggml_cuda_kv_stream_resident_cache_get_mirror(
                        runtime->resident_cache, dst, &mirror_data);
                    ggml_cuda_op_set_rows_staged(
                        ctx, dst, first_row, row_count, mirror_data);
                    if (mirror_data != nullptr) {
                        ggml_cuda_kv_stream_resident_cache_mark_mirrored(
                            runtime->resident_cache, dst);
                    }
                    ++runtime->staged_set_rows;
                    runtime->staged_set_rows_bytes += size_t(row_count)*dst->nb[1];
                } else if (dst->src[0]->type == GGML_TYPE_F32 &&
                        dst->src[1]->type == GGML_TYPE_I64 &&
                        ggml_backend_cuda_kv_stream_get_type_capabilities(dst->type).online_write) {
                    void * mirror_data = nullptr;
                    if (ggml_cuda_kv_stream_resident_cache_get_mirror(
                            runtime->resident_cache, dst, &mirror_data)) {
                        ggml_cuda_op_set_rows(ctx, dst);
                        ggml_tensor mirror = *dst;
                        mirror.data = mirror_data;
                        ggml_cuda_op_set_rows(ctx, &mirror);
                        ggml_cuda_kv_stream_resident_cache_mark_mirrored(
                            runtime->resident_cache, dst);
                        mirrored = true;
                    }
                }
            }
            if (!staged && !mirrored) {
                ggml_cuda_op_set_rows(ctx, dst);
            }
            break;
        }
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT: {
                const bool scale_folded = ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
                if (ggml_get_src_scale(dst, 0) != NULL && !scale_folded) {
                    ggml_cuda_op_mul_mat_scale(ctx, dst);
                }
            } break;
        case GGML_OP_MUL_MAT_ID: {
                const bool scale_folded = ggml_cuda_mul_mat_id(ctx, dst);
                if (ggml_get_src_scale(dst, 0) != NULL && !scale_folded) {
                    ggml_cuda_op_mul_mat_scale(ctx, dst);
                }
            } break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            // TurboQuant: the source only ever checks "does K or V have a
            // kv-stream runtime attached" here, matching its one validated
            // config (head_dim == KV_STREAM_HEAD_DIM) where that's always
            // equivalent to "does this op actually fit the streamed kernel's
            // constraints" (ggml_cuda_kv_stream_fattn_fits, already used this
            // way in supports_op below). A streamed cache on a model with a
            // different head_dim still gets a runtime attached but can't use
            // the streamed kernel - fall back to plain attention instead of
            // asserting inside ggml_cuda_kv_stream_fattn.
            if ((ggml_cuda_kv_stream_runtime_from_tensor(dst->src[1]) != nullptr ||
                    ggml_cuda_kv_stream_runtime_from_tensor(dst->src[2]) != nullptr) &&
                    ggml_cuda_kv_stream_fattn_fits(dst)) {
                ggml_cuda_kv_stream_fattn(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext(ctx, dst);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
#ifndef GGML_USE_MUSA
        case GGML_OP_GATED_DELTA_NET_REPLAY:
            ggml_cuda_op_gated_delta_net_replay(ctx, dst);
            break;
#endif // GGML_USE_MUSA
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            if (!ggml_cuda_op_internal(ctx, dst)) {
                return false;
            }
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_backend_buffer_is_cuda(buf) &&
        static_cast<ggml_backend_cuda_buffer_context *>(buf->context)->device == cuda_ctx->device &&
        "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_backend_buffer_is_cuda(buf) &&
        static_cast<ggml_backend_cuda_buffer_context *>(buf->context)->device == cuda_ctx->device &&
        "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_backend_buffer_is_cuda(buf) &&
        static_cast<ggml_backend_cuda_buffer_context *>(buf->context)->device == cuda_ctx->device &&
        "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_backend_buffer_is_cuda(buf) &&
        static_cast<ggml_backend_cuda_buffer_context *>(buf->context)->device == cuda_ctx->device &&
        "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // the copy runs on the src stream, so it must wait for the work queued on the dst stream that still reads dst
        if (!cuda_ctx_dst->copy_event) {
            ggml_cuda_set_device(cuda_ctx_dst->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));

        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else if (ggml_cuda_info().peer_access[cuda_ctx_src->device][cuda_ctx_dst->device]) {
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, cuda_ctx_dst->device, src->data, cuda_ctx_src->device, ggml_nbytes(dst), cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

bool ggml_backend_cuda_graph_reset(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }

    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, [] {
        return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0;
    });

    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaDeviceSynchronize());
#ifdef USE_CUDA_GRAPH
    cuda_ctx->cuda_graphs.clear();
    cuda_ctx->next_graph_eviction_time = 0;
#endif
    cuda_ctx->stream_context().reset();
    return true;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        auto * node_runtime = ggml_cuda_kv_stream_runtime_from_tensor(node);
        bool mirrorable_set_rows = false;
        if (node_runtime != nullptr) {
            mirrorable_set_rows = node->op == GGML_OP_SET_ROWS &&
                node_runtime->dirty_rows.size() == 1 && node_runtime->dirty_rows[0] >= 0 &&
                node->src[0] != nullptr && node->src[0]->type == GGML_TYPE_F32 &&
                node->src[1] != nullptr && node->src[1]->type == GGML_TYPE_I64 &&
                ggml_backend_cuda_kv_stream_get_type_capabilities(
                    node->type).online_write;
            void * mirror_data = nullptr;
            mirrorable_set_rows = mirrorable_set_rows &&
                ggml_cuda_kv_stream_resident_cache_get_mirror(
                    node_runtime->resident_cache, node, &mirror_data);
            if (!mirrorable_set_rows) {
                use_cuda_graph = false;
            }
        }

        for (int j = 0; use_cuda_graph && j < GGML_MAX_SRC; ++j) {
            auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(node->src[j]);
            if (runtime == nullptr) {
                continue;
            }
            const bool resident_attention = mirrorable_set_rows ||
                (node->op == GGML_OP_FLASH_ATTN_EXT &&
                node->src[0]->ne[1] == 1 && ggml_cuda_kv_stream_fattn_fits(node) &&
                ggml_cuda_kv_stream_resident_cache_all_layers_fit(
                    runtime->resident_cache,
                    uint32_t((node->src[1]->ne[1] + 255)/256)));
            if (!resident_attention) {
                use_cuda_graph = false;
            }
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

// a captured graph hard-codes its shapes, so with one key per split an alternating shape
// (a speculative verify batch) resets warmup forever. O(1) on purpose: walking nodes undoes the
// point of a cuda graph. A shape this fails to separate re-captures as before, so it cannot regress.
static uint64_t ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    // unlike the previous key this dereferences nodes[0], so an empty graph is not safe here
    if (cgraph->n_nodes <= 0) {
        return 0;
    }

    uint64_t key = (uint64_t) (uintptr_t) cgraph->nodes[0];

    auto mix = [&key](uint64_t v) {
        key = (key ^ v) * 0x100000001b3ull;
    };

    mix(cgraph->n_nodes);

    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        mix(cgraph->nodes[0]->ne[d]);
        mix(cgraph->nodes[cgraph->n_nodes - 1]->ne[d]);
    }

    return key;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const uint64_t graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    // A live tensor can only reference a KV streaming runtime by holding a
    // reference to its buffer, which in turn holds a reference to the
    // runtime (see ggml_backend_cuda_kv_stream_buffer_free) - so no live
    // tensor anywhere can reference a runtime once the global live count
    // drops to zero. Skip this O(n_nodes * GGML_MAX_SRC) scan entirely for
    // the common case where no caller has ever enabled streaming, rather
    // than paying it on every graph compute (including every decode step)
    // regardless of whether streaming is in use at all.
    uint64_t kv_stream_generation = 0;
    uint64_t previous_kv_stream_generation = 0;
    if (g_kv_stream_runtime_count.load(std::memory_order_acquire) != 0) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(cgraph->nodes[i])) {
                kv_stream_generation = std::max(kv_stream_generation, runtime->generation);
            }
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(cgraph->nodes[i]->src[j])) {
                    kv_stream_generation = std::max(kv_stream_generation, runtime->generation);
                }
            }
        }
        for (const auto & prop : graph->node_props) {
            previous_kv_stream_generation = std::max(
                previous_kv_stream_generation, prop.kv_stream_generation);
        }
    }

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid &&
        kv_stream_generation == previous_kv_stream_generation) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        if (auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(cgraph->nodes[i])) {
            prop.kv_stream_generation = runtime->generation;
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                if (auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(cgraph->nodes[i]->src[j])) {
                    prop.kv_stream_generation = std::max(
                        prop.kv_stream_generation, runtime->generation);
                }
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

// returns false when the executable could neither be updated nor re-instantiated (e.g. out of device memory);
// instance is then nullptr and nothing was launched
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    static const bool runtime_affected = [] {
        int version = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&version));
        // TODO: upper bound once fixed in the CUDA runtime
        return version >= 11080;
    }();
    if (!runtime_affected || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

static bool ggml_cuda_graph_update_executable(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device) {
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        if (cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            instance.handle = nullptr;
            instance.clusters.clear();
            return false;
        }
        instance.clusters = std::move(clusters);
        return true;
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat != cudaSuccess) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed (%s)\n", __func__, cudaGetErrorString(stat));
        }

        // The pre-existing graph exec cannot be updated (violated constraints, kernels changed across
        // width thresholds, ...) so instead clear error and re-instantiate. Prefill capture-always hits
        // this on any ubatch, so instantiation failures are recoverable too.
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        if (cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            instance.handle = nullptr;
            return false;
        }
    }
    return true;
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

// prefill capture-always: set per device when a prefill capture failed, prefill graphs on that device then run
// directly for good (a capture-illegal op does not go away)
static std::atomic<bool> ggml_cuda_prefill_capture_broken[GGML_CUDA_MAX_DEVICES];

enum ggml_cuda_graph_launch_status {
    GGML_CUDA_GRAPH_LAUNCH_OK,
    GGML_CUDA_GRAPH_LAUNCH_CAPTURE_FAILED, // the capture was invalidated, e.g. by a capture-illegal call
    GGML_CUDA_GRAPH_LAUNCH_EXEC_FAILED,    // instantiate/update/launch failed, e.g. out of device memory
};

// destroy all executables of a graph, used after a failed launch so no chunk can be replayed
static void ggml_cuda_graph_reset_instances(ggml_cuda_graph * graph) {
    for (cudaGraphExec_t instance : graph->instances) {
        if (instance != nullptr) {
            CUDA_CHECK(cudaGraphExecDestroy(instance));
        }
    }
    graph->instances.clear();
}

// end the capture of chunk `idx`, update or create its executable and launch it
// on failure nothing of the chunk has run and the graph has no executables left
static ggml_cuda_graph_launch_status ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    if (cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph) != cudaSuccess || cuda_graph == nullptr) {
        (void)cudaGetLastError();
        if (cuda_graph != nullptr) {
            CUDA_CHECK(cudaGraphDestroy(cuda_graph));
        }
        ggml_cuda_graph_reset_instances(graph);
        return GGML_CUDA_GRAPH_LAUNCH_CAPTURE_FAILED;
    }

    bool ok = true;
    if (idx < graph->instances.size()) {
        ok = ggml_cuda_graph_update_executable(graph->instances[idx], cuda_graph, cuda_ctx->device);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        if (cudaGraphInstantiate(&graph->instances[idx].handle, cuda_graph, nullptr, nullptr, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            graph->instances[idx].handle = nullptr;
            ok = false;
        }
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        else {
            graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
        }
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

    if (ok && cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()) != cudaSuccess) {
        (void)cudaGetLastError();
        ok = false;
    }
    if (!ok) {
        ggml_cuda_graph_reset_instances(graph);
        return GGML_CUDA_GRAPH_LAUNCH_EXEC_FAILED;
    }
    return GGML_CUDA_GRAPH_LAUNCH_OK;
}
#endif // USE_CUDA_GRAPH

// L2 prefetch hint (see mmvq-ptq1_0.cuh): the weights of the next PTQ1_0 mat-vec after node i. Gate/up pairs feeding one GLU
// count as one op, so the partner of a fused gate/up kernel is skipped.
static ggml_cuda_l2_hint_t ggml_cuda_l2_hint_for_node(const ggml_cgraph * cgraph, const int i) {
    ggml_cuda_l2_hint_t hint;
    const ggml_tensor * cur = cgraph->nodes[i];
    if (cur->op != GGML_OP_MUL_MAT || cur->src[0]->type != GGML_TYPE_PTQ1_0) {
        return hint;
    }
    const int last = std::min(i + 64, cgraph->n_nodes - 1);
    for (int j = i + 1; j <= last; j++) {
        const ggml_tensor * nj = cgraph->nodes[j];
        if (nj->op != GGML_OP_MUL_MAT || nj->src[0]->type != GGML_TYPE_PTQ1_0 || nj->src[0]->data == cur->src[0]->data) {
            continue;
        }
        bool partner = false;
        if (nj->src[1] == cur->src[1]) {
            static const bool multi_mm = getenv("GGML_CUDA_PTQ1_MULTI_MM") == nullptr ||
                                         atoi(getenv("GGML_CUDA_PTQ1_MULTI_MM")) != 0;
            if (multi_mm && j <= i + 2) {
                partner = true;
            }
            for (int k = i + 1; k <= std::min(j + 8, cgraph->n_nodes - 1) && !partner; k++) {
                const ggml_tensor * g = cgraph->nodes[k];
                partner = g->op == GGML_OP_GLU && ((g->src[0] == cur && g->src[1] == nj) || (g->src[0] == nj && g->src[1] == cur));
            }
        }
        if (partner) {
            continue;
        }
        hint.ptr   = (const char *) nj->src[0]->data;
        hint.bytes = ggml_nbytes(nj->src[0]);
        break;
    }
    return hint;
}

// GGML_CUDA_OP_TIMING=1 (with CUDA graphs off): an event on the main stream before every node that launches work
// (views and no-ops get none); the time to the next event is charged to that node (a fused group to its first
// node). Events come from a pool and are read back only for the report, every 100 graphs, so the stream does not
// stop after each graph. The key of a node is kept as numbers: the graph's tensors can be gone at report time.
struct ggml_cuda_op_timing {
    struct rec {
        cudaEvent_t  ev;
        const char * desc;   // nullptr: the end of a graph
        ggml_type    type0;
        int64_t      ne00;
        int64_t      ne01;
        int64_t      ne1;
        bool         mul_mat;
    };

    std::vector<cudaEvent_t> pool;
    std::vector<rec>         recs;
    int64_t                  n_graphs = 0;

    cudaEvent_t next_event() {
        const size_t i = recs.size();
        if (i == pool.size()) {
            cudaEvent_t e;
            CUDA_CHECK(cudaEventCreate(&e));
            pool.push_back(e);
        }
        return pool[i];
    }

    void record(const ggml_tensor * t, cudaStream_t stream) {
        rec r = { next_event(), ggml_op_desc(t), t->src[0] ? t->src[0]->type : GGML_TYPE_COUNT,
                  t->src[0] ? t->src[0]->ne[0] : 0, t->src[0] ? t->src[0]->ne[1] : 0, t->ne[1], t->op == GGML_OP_MUL_MAT && t->src[0] };
        CUDA_CHECK(cudaEventRecord(r.ev, stream));
        recs.push_back(r);
    }

    void end_graph(cudaStream_t stream) {
        rec r = { next_event(), nullptr, GGML_TYPE_COUNT, 0, 0, 0, false };
        CUDA_CHECK(cudaEventRecord(r.ev, stream));
        recs.push_back(r);
        if (++n_graphs < 100) {
            return;
        }
        CUDA_CHECK(cudaEventSynchronize(r.ev));
        struct acc { double ms = 0; int64_t n = 0; };
        std::map<std::string, acc> totals;
        double ms_graphs = 0.0;
        for (size_t k = 0; k + 1 < recs.size(); ++k) {
            const rec & a = recs[k];
            if (a.desc == nullptr) {
                continue;
            }
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, a.ev, recs[k + 1].ev));
            char key[160];
            if (a.mul_mat) {
                snprintf(key, sizeof(key), "MUL_MAT %s %lldx%lld cols=%lld", ggml_type_name(a.type0),
                    (long long) a.ne00, (long long) a.ne01, (long long) a.ne1);
            } else {
                snprintf(key, sizeof(key), "%s%s%s cols=%lld", a.desc, a.type0 != GGML_TYPE_COUNT ? " " : "",
                    a.type0 != GGML_TYPE_COUNT ? ggml_type_name(a.type0) : "", (long long) a.ne1);
            }
            auto & s = totals[key];
            s.ms += ms;
            s.n  += 1;
            ms_graphs += ms;
        }
        std::vector<std::pair<std::string, acc>> v(totals.begin(), totals.end());
        std::sort(v.begin(), v.end(), [](auto & x, auto & y) { return x.second.ms > y.second.ms; });
        GGML_LOG_WARN("op timing over %lld graphs: %.3f ms per graph\n", (long long) n_graphs, ms_graphs / n_graphs);
        for (size_t k = 0; k < v.size() && k < 30; ++k) {
            GGML_LOG_WARN("  %8.3f ms/graph %6.1f%%  x%-7.1f %s\n", v[k].second.ms / n_graphs,
                100.0 * v[k].second.ms / ms_graphs, (double) v[k].second.n / n_graphs, v[k].first.c_str());
        }
        recs.clear();
        n_graphs = 0;
    }
};

static ggml_cuda_op_timing & ggml_cuda_op_timing_of(int device) {
    static ggml_cuda_op_timing state[GGML_CUDA_MAX_DEVICES];
    return state[device];
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, bool use_cuda_graph, bool cuda_graph_update_required, uint64_t graph_key, bool prefill_capture) {
    // the q8 rows registry is only valid while this graph is evaluated
    struct fwht_q8_ctx_scope {
        explicit fwht_q8_ctx_scope(const ggml_cuda_fwht_q8_context * c) { g_fwht_q8_ctx = c; }
        ~fwht_q8_ctx_scope() { g_fwht_q8_ctx = nullptr; }
    } fwht_q8_ctx_guard(&cuda_ctx->fwht_q8());
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    struct gb10_shared_q8_entry {
        const ggml_tensor * src1;
        ggml_type type;
        ggml_cuda_pool_alloc<char> * data;
        bool quantized = false;
        int remaining = 0;
    };
    std::vector<gb10_shared_q8_entry> gb10_shared_q8;

    struct gb10_virtual_rms_entry {
        const ggml_tensor * normalized;
        ggml_tensor * residual;
        const ggml_tensor * weight;
        ggml_type type;
        ggml_cuda_pool_alloc<char> * row_scale;
        int remaining;
    };
    std::vector<gb10_virtual_rms_entry> gb10_virtual_rms;
    // Keep every persistent pool allocation in true allocation order. The VMM
    // scratch pool is stack-like, so all releases happen globally in reverse.
    std::vector<std::unique_ptr<ggml_cuda_pool_alloc<char>>> gb10_pool_allocations;

    // only read while the nodes are evaluated or captured: not built when a captured CUDA graph is replayed
    std::map<const ggml_tensor *, std::array<int, GGML_TYPE_COUNT>> gb10_shared_q8_consumer_counts;
    if (!use_cuda_graph || cuda_graph_update_required) {
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * candidate = cgraph->nodes[j];
            if (candidate->op == GGML_OP_MUL_MAT && candidate->src[0] && candidate->src[1]) {
                ++gb10_shared_q8_consumer_counts[candidate->src[1]][candidate->src[0]->type];
            }
        }
    }
    const auto gb10_shared_q8_consumer_count = [&](const ggml_tensor * src1, ggml_type type) {
        const auto it = gb10_shared_q8_consumer_counts.find(src1);
        return it == gb10_shared_q8_consumer_counts.end() ? 0 : it->second[type];
    };

    static const bool virtual_rms_q8_enabled = [] {
        const char * env = getenv("GGML_CUDA_GB10_VIRTUAL_RMS_Q8");
        return !env || std::atoi(env) != 0;
    }();
    static const bool shared_q8_enabled = [] {
        const char * env = getenv("GGML_CUDA_GB10_SHARED_Q8");
        return !env || std::atoi(env) != 0;
    }();
#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    // a prefill capture is one chunk: if it fails, nothing has run and the graph is re-evaluated directly
    const int         chunk_size = prefill_capture ? 0 : ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
    size_t            n_chunks   = 0;
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        for (auto & entry : gb10_shared_q8) {
            entry.quantized = false;
            entry.remaining = gb10_shared_q8_consumer_count(entry.src1, entry.type);
        }
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            cuda_ctx->gdn_gathers().reset();
            cuda_ctx->fwht_q8().reset();
            cuda_ctx->gdn_conv().reset();

            // The graph order is now final. Build one shared deadline queue
            // per KV runtime before issuing any attention work.
            const auto kv_stream_runtimes = ggml_cuda_kv_stream_prepare_graph(
                cgraph, cuda_ctx->stream());

            // GGML_CUDA_OP_TIMING=1: see ggml_cuda_op_timing
            static const bool op_timing = getenv("GGML_CUDA_OP_TIMING") != nullptr;
            const bool timing = op_timing && !use_cuda_graph;

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active && !ggml_cuda_internal_async_open(*cuda_ctx)) {
                    if (ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++) != GGML_CUDA_GRAPH_LAUNCH_OK) {
                        GGML_ABORT("%s: CUDA graph chunk launch failed", __func__);
                    }
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;
                g_ggml_cuda_l2_hint = ggml_cuda_l2_hint_for_node(cgraph, i);

                if (!cuda_ctx->fwht_q8().precomputed.empty() && cuda_ctx->fwht_q8().precomputed.count(node)) {
                    continue; // computed ahead of its position by a look-ahead fusion in ggml_cuda_try_fuse
                }

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                ggml_cuda_internal_async_join(*cuda_ctx, node);

                // GDN decode conv chain: the conv-state gather moves into the fused launch at its CONCAT, which
                // also computes the conv-state CPY, SSM_CONV + SILU and the q/k L2_NORM (marked done)
                if (!cuda_ctx->gdn_conv().done.empty() && cuda_ctx->gdn_conv().done.count(node)) {
                    continue;
                }
                if (node->op == GGML_OP_GET_ROWS && !is_concurrent_event_active &&
                        !ggml_cuda_fusion_disabled() &&
                        ggml_cuda_try_gdn_conv_gather_skip(*cuda_ctx, cgraph, i)) {
                    continue;
                }
                // recurrent-state gather folded into the GDN kernel (no temp, no kernel)
                if (node->op == GGML_OP_GET_ROWS && !is_concurrent_event_active &&
                        ggml_cuda_try_gdn_gather_skip(*cuda_ctx, cgraph, i)) {
                    continue;
                }
                if (node->op == GGML_OP_CONT && !is_concurrent_event_active && !ggml_cuda_fusion_disabled() &&
                        ggml_cuda_try_attn_gate_cont_skip(*cuda_ctx, cgraph, i)) {
                    continue;
                }

                if (timing) {
                    ggml_cuda_op_timing_of(cuda_ctx->device).record(node, cuda_ctx->stream(cuda_ctx->device, 0));
                }

                if (node->op == GGML_OP_CONCAT && !is_concurrent_event_active &&
                        ggml_cuda_try_gdn_conv_fused(*cuda_ctx, cgraph, i)) {
                    continue;
                }

                if (node->op == GGML_OP_GLU && !is_concurrent_event_active) {
                    const int consumed = ggml_cuda_try_glu_fwht_mmq(*cuda_ctx, cgraph, i);
                    if (consumed > 0) {
                        i += consumed - 1;
                        continue;
                    }
                }
                // Hadamard rotation that quantizes its own output; its PTQ1_0 mat-vecs skip quantize
                if ((node->op == GGML_OP_MUL || node->op == GGML_OP_MUL_MAT) && !is_concurrent_event_active) {
                    const int consumed = ggml_cuda_try_fwht_q8(*cuda_ctx, cgraph, i);
                    if (consumed > 0) {
                        i += consumed - 1;
                        continue;
                    }
                }

                // The normalized pre-attention residual is consumed only by a
                // group of low-bit projections. Preserve residual + one scale per
                // row and let their shared Q8 quantizer apply the norm weight.
                const int virtual_rms_cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                if (virtual_rms_q8_enabled && virtual_rms_cc == GGML_CUDA_CC_DGX_SPARK && !is_concurrent_event_active &&
                        node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes) {
                    ggml_tensor * rms = cgraph->nodes[i + 1];
                    ggml_tensor * mul = cgraph->nodes[i + 2];
                    const ggml_op ops[] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
                    const int out_nodes[] = { i, i + 2 };
                    const ggml_tensor * weight = mul->src[0] == rms ? mul->src[1] : mul->src[0];
                    int consumers = 0;
                    ggml_type consumer_type = GGML_TYPE_COUNT;
                    bool consumers_ok = true;
                    for (int j = i + 3; j < cgraph->n_nodes; ++j) {
                        ggml_tensor * consumer = cgraph->nodes[j];
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (consumer->src[s] != mul) {
                                continue;
                            }
                            const bool is_mmq = s == 1 && consumer->op == GGML_OP_MUL_MAT && consumer->src[0] &&
                                (consumer->src[0]->type == GGML_TYPE_Q1_0 ||
                                 consumer->src[0]->type == GGML_TYPE_Q2_0 ||
                                 consumer->src[0]->type == GGML_TYPE_PQ2_0) &&
                                ggml_cuda_should_use_mmq(consumer->src[0]->type, virtual_rms_cc, mul->ne[1], 0);
                            if (!is_mmq || (consumers > 0 && consumer_type != consumer->src[0]->type)) {
                                consumers_ok = false;
                            } else {
                                consumer_type = consumer->src[0]->type;
                                ++consumers;
                            }
                        }
                    }
                    if (consumers_ok && consumers > 1 && rms->op == GGML_OP_RMS_NORM &&
                            mul->op == GGML_OP_MUL && (mul->src[0] == rms || mul->src[1] == rms) &&
                            rms->src[0] == node && node->src[0] && node->src[1] && weight &&
                            node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
                            node->src[1]->type == GGML_TYPE_F32 && rms->type == GGML_TYPE_F32 &&
                            mul->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
                            ggml_are_same_shape(node->src[0], node->src[1]) &&
                            ggml_are_same_shape(node, rms) && ggml_is_contiguous(node->src[0]) &&
                            ggml_is_contiguous(node->src[1]) && ggml_is_contiguous(node) &&
                            ggml_is_contiguous(mul) && ggml_is_contiguous(weight) &&
                            weight->ne[0] == node->ne[0] && ggml_nrows(weight) == 1 && node->ne[1] >= 32 &&
                            ggml_can_fuse_subgraph(cgraph, i, 3, ops, out_nodes, 2) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 2)) {
                        auto row_scale = std::make_unique<ggml_cuda_pool_alloc<char>>(
                            cuda_ctx->pool(), ggml_nrows(node)*sizeof(float));
                        ggml_cuda_pool_alloc<char> * row_scale_ptr = row_scale.get();
                        gb10_pool_allocations.push_back(std::move(row_scale));
                        ggml_cuda_op_add_rms_norm_scale_fused(
                            *cuda_ctx, node, rms, (float *) row_scale_ptr->get());
                        gb10_virtual_rms.push_back({ mul, node, weight, consumer_type, row_scale_ptr, consumers });
                        i += 2;
                        continue;
                    }
                }

                int nodes_to_skip = ggml_cuda_fusion_disabled() ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                // only the first node of a fused group can join
                for (int j = i + 1; j <= i + nodes_to_skip; ++j) {
                    GGML_ASSERT(!ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j]));
                }

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }

                // Several Qwen3.5 attention projections consume the exact same
                // normalized activation. Quantize it once per graph execution and
                // reuse the Q8 tile for the later MMQs on the same CUDA stream.
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                if (shared_q8_enabled && cc == GGML_CUDA_CC_DGX_SPARK && !is_concurrent_event_active &&
                        node->op == GGML_OP_MUL_MAT && node->src[0] && node->src[1] &&
                        node->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(node->src[1]) &&
                        node->src[1]->ne[1] >= 32 &&
                        (node->src[0]->type == GGML_TYPE_Q1_0 ||
                         node->src[0]->type == GGML_TYPE_Q2_0 ||
                         node->src[0]->type == GGML_TYPE_PQ2_0) &&
                        ggml_cuda_should_use_mmq(node->src[0]->type, cc, node->src[1]->ne[1], 0) &&
                        gb10_shared_q8_consumer_count(node->src[1], node->src[0]->type) > 1) {
                    auto virtual_it = std::find_if(gb10_virtual_rms.begin(), gb10_virtual_rms.end(), [&](const auto & entry) {
                        return entry.normalized == node->src[1] && entry.type == node->src[0]->type;
                    });
                    const bool virtual_rms = virtual_it != gb10_virtual_rms.end() && virtual_it->row_scale;
                    auto it = std::find_if(gb10_shared_q8.begin(), gb10_shared_q8.end(), [&](const auto & entry) {
                        return entry.src1 == node->src[1] && entry.type == node->src[0]->type;
                    });
                    if (it == gb10_shared_q8.end()) {
                        auto data = std::make_unique<ggml_cuda_pool_alloc<char>>(cuda_ctx->pool(),
                                ggml_cuda_mul_mat_q_q8_size(node->src[0], node->src[1]));
                        ggml_cuda_pool_alloc<char> * data_ptr = data.get();
                        gb10_pool_allocations.push_back(std::move(data));
                        gb10_shared_q8.push_back({ node->src[1], node->src[0]->type, data_ptr, false,
                                gb10_shared_q8_consumer_count(node->src[1], node->src[0]->type) });
                        it = std::prev(gb10_shared_q8.end());
                    }
                    ggml_cuda_mul_mat_q(*cuda_ctx, node->src[0], virtual_rms ? virtual_it->residual : node->src[1],
                            nullptr, node, nullptr, virtual_rms ? virtual_it->weight : nullptr, nullptr,
                            it->data->get(), !it->quantized,
                            virtual_rms ? (float *) virtual_it->row_scale->get() : nullptr);
                    it->quantized = true;
                    --it->remaining;
                    if (virtual_rms) {
                        --virtual_it->remaining;
                    }
                    if (!is_concurrent_event_active) {
                        try_launch_concurrent_event(node);
                    }
                    continue;
                }

#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                //
                // ggml_backend_buft_is_cuda/_is_cuda_kv_stream only check that a
                // buft belongs to *some* CUDA device's family, not this one - the
                // original assert here compared against
                // ggml_backend_cuda_buffer_type(cuda_ctx->device) directly, which
                // also catches a node scheduled against the wrong GPU in a
                // multi-GPU setup. Restore that identity check for both buffer
                // families (kv-stream buffer types carry a device the same way
                // ordinary CUDA ones do).
                const ggml_backend_dev_t expected_dev =
                    ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), cuda_ctx->device);
                assert(((ggml_backend_buft_is_cuda(node->buffer->buft) ||
                         ggml_backend_buft_is_cuda_kv_stream(node->buffer->buft)) &&
                        node->buffer->buft->device == expected_dev) ||
                       ((integrated || ggml_cuda_host_weights_enabled()) &&
                        ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(((ggml_backend_buft_is_cuda(node->src[j]->buffer->buft) ||
                                 ggml_backend_buft_is_cuda_kv_stream(node->src[j]->buffer->buft)) &&
                                node->src[j]->buffer->buft->device == expected_dev) ||
                               ((integrated || ggml_cuda_host_weights_enabled()) &&
                                ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!ggml_cuda_tail_verify_pending().empty()) {
                    auto it = ggml_cuda_tail_verify_pending().find(node);
                    if (it != ggml_cuda_tail_verify_pending().end()) {
                        ggml_cuda_op_tail_verify_cmp(*cuda_ctx, node, it->second.scratch, it->second.tag);
                        if (it->second.q8_fused) {
                            const ggml_cuda_tail_verify_entry & ve = it->second;
                            quantize_row_q8_1_cuda((const float *) ve.norm_out->data, nullptr, ve.q8_ref, GGML_CUDA_Q8_1_AOS, ve.norm_out->ne[0],
                                                   ve.norm_out->nb[1] / sizeof(float), 0, 0, ve.ne0_pad, ve.nrows, 1, 1, cuda_ctx->stream());
                            ggml_cuda_op_tail_verify_cmp_q8(*cuda_ctx, ve.q8_ref, ve.q8_fused, (size_t) (ve.nrows * ve.ne0_pad) * sizeof(block_q8_1) / QK8_1, ve.tag);
                        }
                        static int nlaunch = 0;
                        ++nlaunch;
                        if ((nlaunch & (nlaunch - 1)) == 0) fprintf(stderr, "TAILVERIFY compare launches captured/issued: %d\n", nlaunch);
                    }
                }

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }

            ggml_cuda_internal_async_join(*cuda_ctx, nullptr);

            for (auto * runtime : kv_stream_runtimes) {
                ggml_cuda_kv_stream_graph_end(runtime->transfer_ring, cuda_ctx->stream());
            }

            if (timing) {
                ggml_cuda_op_timing_of(cuda_ctx->device).end_graph(cuda_ctx->stream(cuda_ctx->device, 0));
            }
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            const ggml_cuda_graph_launch_status status = ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);

            {
                std::lock_guard<std::mutex> lock(ggml_cuda_lock);
                if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                    ggml_cuda_lock_cv.notify_all();
                }
            }

            if (status != GGML_CUDA_GRAPH_LAUNCH_OK) {
                // only a single-chunk prefill capture can fall back: with earlier chunks already launched a
                // re-evaluation would run their nodes twice
                GGML_ASSERT(prefill_capture && n_chunks == 1);
                static int n_warned = 0;
                if (n_warned++ < 8) {
                    GGML_LOG_WARN("%s: prefill CUDA graph %s failed on device %d - executing directly%s\n", __func__,
                        status == GGML_CUDA_GRAPH_LAUNCH_CAPTURE_FAILED ? "capture" : "instantiate/launch", cuda_ctx->device,
                        status == GGML_CUDA_GRAPH_LAUNCH_CAPTURE_FAILED ? " from now on" : "");
                }
                if (status == GGML_CUDA_GRAPH_LAUNCH_CAPTURE_FAILED) {
                    // a capture-illegal op in the graph: stop trying. Instantiate/launch failures (memory
                    // pressure) are retried on the next prefill ubatch.
                    ggml_cuda_prefill_capture_broken[cuda_ctx->device].store(true, std::memory_order_relaxed);
                }
                // nothing of the captured graph ran: evaluate the nodes directly
                use_cuda_graph             = false;
                cuda_graph_update_required = false;
                n_chunks                   = 0;
                continue;
            }

            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(n_chunks);
            graph_evaluated_or_captured = true; // CUDA graph has been captured
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        GGML_UNUSED(prefill_capture);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }

    // The VMM scratch pool is stack-like, so release all persistent allocations
    // explicitly in reverse order across both shared-Q8 and row-scale buffers.
    for (auto it = gb10_pool_allocations.rbegin(); it != gb10_pool_allocations.rend(); ++it) {
        it->reset();
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, uint64_t graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    // New graph eval: invalidate the shared-quantize and TQ pre-rotation caches (see q8_cache and
    // tq_rot_cache in common.cuh).
    cuda_ctx->graph_epoch++;

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    bool prefill_capture            = false;
    uint64_t graph_key = 0;

#ifdef USE_CUDA_GRAPH
    // prefill capture-always, see graph-prefill.h: skips the warmup gate and the property walk
    static const int64_t prefill_graphs_min_tokens = [] {
        const char * env = getenv("GGML_CUDA_PREFILL_GRAPHS");
        return ggml_cuda_prefill_graphs_parse_min_tokens(env != nullptr ? env : getenv("DSV4_PREFILL_GRAPHS"));
    }();
    if (prefill_graphs_min_tokens > 0 && ggml_cuda_graph_is_prefill(cgraph, prefill_graphs_min_tokens)) {
        ggml_cuda_graph_set_enabled(cuda_ctx, GGML_CUDA_GRAPH_KEY_PREFILL);
        ggml_cuda_graph * pgraph = cuda_ctx->cuda_graph(GGML_CUDA_GRAPH_KEY_PREFILL);
        if (pgraph->is_enabled() && !ggml_cuda_prefill_capture_broken[cuda_ctx->device].load(std::memory_order_relaxed) &&
                ggml_cuda_graph_check_compability(cgraph)) {
            graph_key                  = GGML_CUDA_GRAPH_KEY_PREFILL;
            use_cuda_graph             = true;
            cuda_graph_update_required = true;
            prefill_capture            = true;
        }
    }

    ggml_cuda_graph * graph = nullptr;
    if (!prefill_capture) {
        graph_key = ggml_cuda_graph_get_key(cgraph);
        ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
        graph = cuda_ctx->cuda_graph(graph_key);
    }
    if (!prefill_capture && graph->is_enabled()) {
        // graph->uid is only set for a compatible graph (ggml_cuda_graph_update_required), and an unchanged uid means
        // the same nodes: skip the scan of the nodes
        const bool graph_compatible = (cgraph->uid != 0 && cgraph->uid == graph->uid) || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

#if defined(GGML_USE_HIP)
        // RDNA2 (gfx1030) faults (GPF in libamdhip64) capturing in Relaxed mode when
        // driven from a worker thread; ThreadLocal capture avoids it. Other archs keep Relaxed.
        const hipStreamCaptureMode capture_mode =
            GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[cuda_ctx->device].cc)
                ? hipStreamCaptureModeThreadLocal
                : hipStreamCaptureModeRelaxed;
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), capture_mode));
#else
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
#endif
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key, prefill_capture);

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    if (!ggml_cuda_fusion_disabled()) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);
    }

#ifdef USE_CUDA_GRAPH
    const uint64_t graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_info().devices[ctx->device].type;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
        /* .fast_async_host_input = */ true,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    bool uses_streamed_kv = false;

    // A source in pinned host memory is addressable but only at PCIe speed, measured here at
    // 26 GB/s against roughly 1 TB/s from VRAM. That is affordable for a gather, which touches a
    // few rows, and ruinous for anything that streams a whole tensor. Admit only the gather and
    // let the scheduler keep the rest on the CPU, so enabling host weights cannot accidentally
    // drag a matmul across the bus.
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * src = op->src[i];
        if (src != nullptr && src->buffer != nullptr && ggml_backend_buft_is_cuda_host(src->buffer->buft)) {
            if (op->op == GGML_OP_GET_ROWS) {
                continue;
            }
            // SET_ROWS reads its destination-row indices (src[1]) once per row: a few KiB at
            // most, not a streamed tensor. Block KV streaming builds that index in pinned host
            // memory so the copy engine can consume it, so rejecting it here would push every
            // streamed KV write to the CPU. The value and destination sources are not admitted.
            if (op->op == GGML_OP_SET_ROWS && i == 1) {
                continue;
            }
            return false;
        }
    }

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
        if (op->src[i] && op->src[i]->buffer &&
            ggml_backend_buft_is_cuda_kv_stream(op->src[i]->buffer->buft)) {
            if (op->src[i]->buffer->buft->device != dev) {
                return false;
            }
            uses_streamed_kv = true;
        }
    }

    if (uses_streamed_kv && op->op != GGML_OP_SET_ROWS && op->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU &&
                            (op->src[0]->type == GGML_TYPE_BF16 || !ggml_is_contiguous(op->src[0]))) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_BF16) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16) && op->type == GGML_TYPE_F32 &&
                    ggml_cuda_should_use_mmvf(a, b->type, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2],
                        /*mul_mat_id =*/ true);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (ggml_cuda_is_iqk_type(a->type)) {
                    // ik_llama.cpp types: mat-vec + dequantize/cuBLAS, no MMQ, no split (multi-GPU row) buffers
                    return b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                        a->nb[1] == ggml_row_size(a->type, a->ne[0]);
                }
                if (a->type == GGML_TYPE_Q8_CR || a->type == GGML_TYPE_Q5_CR || a->type == GGML_TYPE_Q6_CR) {
#ifdef GGML_USE_MUSA
                    return false;
#endif
                    if (op->op != GGML_OP_MUL_MAT) {
                        return false; // MoE experts are never quantized to CR types
                    }
                    return b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32
                        && ggml_is_contiguous(b) && ggml_is_contiguous(op)
                        && b->ne[0] % QK8_CR == 0;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16)) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_PQ1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_PQ2_0:
                    case GGML_TYPE_PTQ1_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_TQ4_1S:
                    case GGML_TYPE_TQ3_4S:
                    case GGML_TYPE_TQ3_1S:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                if (ggml_cuda_is_iqk_type(op->src[0]->type)) {
                    return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
                }
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_PQ1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_PQ2_0:
                    case GGML_TYPE_PTQ1_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_TQ4_1S:
                    case GGML_TYPE_TQ3_4S:
                    case GGML_TYPE_TQ3_1S:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                // turbo types require head_dim divisible by appropriate group size
                if ((op->type == GGML_TYPE_TURBO3_0 || op->type == GGML_TYPE_TURBO2_0) && op->src[0]->ne[0] % 64 != 0) {
                    return false;
                }
                // turbo4, turbo6 and turbo5 block size is 128, so head_dim must be divisible by 128
                if ((op->type == GGML_TYPE_TURBO4_0 || op->type == GGML_TYPE_TURBO5_0 || op->type == GGML_TYPE_TURBO6_0) && op->src[0]->ne[0] % 128 != 0) {
                    return false;
                }
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL ||
                               ggml_cuda_is_turbo_type(op->type) || op->type == GGML_TYPE_PQ2_0M) &&
                               (op->src[0]->type == GGML_TYPE_F32 || (op->src[0]->type == GGML_TYPE_BF16 && !ggml_cuda_is_turbo_type(op->type)))
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_TURBO6_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_TURBO5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_COUNT_EQUAL:
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16/BF16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_element_size(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_ADD_ID:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
            if (op->src[0]->type != GGML_TYPE_F32) {
                return false;
            }
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_LEAKY_RELU:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[0]);
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        case GGML_OP_GATED_DELTA_NET_REPLAY:
#ifdef GGML_USE_MUSA
            return false;
#else
            return ggml_cuda_gated_delta_net_replay_supported(op);
#endif // GGML_USE_MUSA
        case GGML_OP_GATED_DELTA_NET:
            // rows-indexed state read (src[6]) not implemented on CUDA yet;
            // reject so it falls back instead of silently reading src[5] as a scratch
            if (op->src[6] != NULL) {
                return false;
            }
            //TODO: enable once MUSA compiler is solved https://github.com/ggml-org/llama.cpp/pull/19504#issuecomment-4018634327
#ifdef GGML_USE_MUSA
            return false;
#else
            return ggml_are_same_stride(op->src[0], op->src[1]);
#endif // GGML_USE_MUSA
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type;
        case GGML_OP_DSV4_HC_POST:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type && op->src[2]->type == op->type &&
                (op->src[3] == nullptr || op->src[3]->type == op->type);
        case GGML_OP_FLASH_ATTN_EXT:
            if (uses_streamed_kv) {
                return ggml_cuda_kv_stream_fattn_fits(op);
            }
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CUMSUM:
            // only F32 is implemented, and rows must be contiguous (same as the CPU implementation)
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && op->nb[0] == ggml_type_size(op->type);
        case GGML_OP_FILL:
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_CUSTOM:
            return ggml_cuda_internal_op_supported(dev_ctx->device, op);
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;

    // Pinned host memory is device-addressable under unified addressing, so a discrete GPU can read
    // a weight in place instead of needing it copied in. That is a poor trade for anything streamed:
    // an expert matmul reads its weights at PCIe speed, measured 26 GB/s here against roughly 1 TB/s
    // from VRAM. It is a good trade for a large tensor that is only gathered from. The per-layer
    // n-gram table in qwen4exp is the motivating case: 25.6 GB of which a token reads about 1.25 KB,
    // measured at 2.6 us per token from host memory against 1.9 us from VRAM.
    //
    // Off by default, because otherwise the scheduler is free to place any weight here, including
    // the ones that would be ruinous. Select tensors deliberately with --override-tensor.
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev)
        || (ggml_backend_buft_is_cuda_kv_stream(buft) && buft->device == dev)
        || ((integrated || ggml_cuda_host_weights_enabled()) && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreate(&event));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

int64_t ggml_backend_cuda_fusion_count(ggml_backend_t backend, const char * name) {
    if (!ggml_backend_is_cuda(backend) || name == nullptr) {
        return -1;
    }
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    if (strcmp(name, "elem_chain") == 0) {
        return ctx->fusion_stats.elem_chain;
    }
    if (strcmp(name, "q8_cache_hits") == 0) {
        return ctx->fusion_stats.q8_cache_hits;
    }
    if (strcmp(name, "fused_add") == 0) {
        return ctx->fusion_stats.fused_add;
    }
    if (strcmp(name, "fused_mul") == 0) {
        return ctx->fusion_stats.fused_mul;
    }
    if (strcmp(name, "mul_mat_bias") == 0) {
        return ctx->fusion_stats.mul_mat_bias;
    }
    if (strcmp(name, "mul_mat_glu") == 0) {
        return ctx->fusion_stats.mul_mat_glu;
    }
    // -2: this device does not use the fused kernel, so there is nothing to count
    const int  cc     = ggml_cuda_info().devices[ctx->device].cc;
    const bool turing = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
    if (strcmp(name, "gdn_conv") == 0) {
        return GGML_CUDA_CC_IS_NVIDIA(cc) ? ctx->fusion_stats.gdn_conv : -2;
    }
    if (strcmp(name, "mul_mat_glu_mc") == 0) {
        return cc == GGML_CUDA_CC_AMPERE_GA10X ? ctx->fusion_stats.mul_mat_glu : -2;
    }
    if (strcmp(name, "gdn_raw_gates") == 0) {
        return turing ? ctx->fusion_stats.gdn_raw_gates : -2;
    }
    if (strcmp(name, "gdn_replay_cache") == 0) {
        return ctx->fusion_stats.gdn_replay_cache;
    }
    if (strcmp(name, "norm_swiglu_fwht_q8") == 0) {
        return turing ? ctx->fusion_stats.norm_swiglu_fwht_q8 : -2;
    }
    if (strcmp(name, "sigmoid_mul_fwht_q8") == 0) {
        return turing ? ctx->fusion_stats.sigmoid_mul_fwht_q8 : -2;
    }
    // the _ga10x names count the same fusions, for shapes that only sm_86 is sure to take
    if (strcmp(name, "norm_swiglu_fwht_q8_ga10x") == 0) {
        return cc == GGML_CUDA_CC_AMPERE_GA10X ? ctx->fusion_stats.norm_swiglu_fwht_q8 : -2;
    }
    if (strcmp(name, "sigmoid_mul_fwht_q8_ga10x") == 0) {
        return cc == GGML_CUDA_CC_AMPERE_GA10X ? ctx->fusion_stats.sigmoid_mul_fwht_q8 : -2;
    }
    return -1;
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cuda_kv_stream_runtime_new_for_device_impl(
        ggml_backend_dev_t dev,
        ggml_backend_cuda_phase_arena_t phase_arena,
        size_t pool_bytes,
        size_t maximum_pool_bytes,
        size_t page_bytes,
        size_t conversion_bytes,
        uint32_t resident_layer_count) {
    if (dev == nullptr || dev->iface.get_name != ggml_backend_cuda_device_get_name) {
        return nullptr;
    }
    auto * dev_ctx = static_cast<ggml_backend_cuda_device_context *>(dev->context);
    if (page_bytes == 0 || conversion_bytes > pool_bytes) {
        return nullptr;
    }
    const size_t staging_pool_bytes = pool_bytes - conversion_bytes;
    if (staging_pool_bytes/page_bytes <= resident_layer_count) {
        return nullptr;
    }
    const size_t pool_pages = staging_pool_bytes/page_bytes;
    size_t minimum_slots = std::min<size_t>(
        8, pool_pages - resident_layer_count);
    // Diagnostic override for reproducible resident:ring sweeps. The
    // llama-layer controller treats its presence as a fixed boundary.
    if (const char * fixed_slots = getenv("GGML_CUDA_KV_STREAM_FIXED_RING_SLOTS")) {
        char * end = nullptr;
        const unsigned long requested = strtoul(fixed_slots, &end, 10);
        if (end == fixed_slots || *end != 0 || requested == 0 || requested >= pool_pages) {
            GGML_LOG_ERROR("%s: invalid GGML_CUDA_KV_STREAM_FIXED_RING_SLOTS=%s for %zu pool pages\n",
                    __func__, fixed_slots, pool_pages);
            return nullptr;
        }
        minimum_slots = size_t(requested);
    }
    const size_t resident_pages_per_layer =
        (pool_pages - minimum_slots)/resident_layer_count;
    const size_t stage_slots_wide =
        pool_pages - resident_pages_per_layer*resident_layer_count;
    if (stage_slots_wide == 0 || stage_slots_wide > UINT32_MAX) {
        return nullptr;
    }

    ggml_backend_cuda_kv_stream_params params{};
    params.device               = dev_ctx->device;
    params.stage_bytes          = page_bytes;
    params.stage_slots          = uint32_t(stage_slots_wide);
    params.pool_bytes           = pool_bytes;
    params.resident_layer_count = resident_layer_count;
    params.page_tokens          = 256;
    params.conversion_bytes     = conversion_bytes;
    return phase_arena == nullptr ?
        ggml_backend_cuda_kv_stream_runtime_new(params) :
        ggml_backend_cuda_kv_stream_runtime_new_in_phase_arena(
            phase_arena, maximum_pool_bytes, params);
}

// marker for ggml_backend_dev_supports_op: MUL_MAT_ID with a per-expert pointer table is supported
static bool ggml_backend_cuda_supports_mul_mat_id_expert_table(void) {
    return true;
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_supports_mul_mat_id_expert_table") == 0) {
        return (void *)ggml_backend_cuda_supports_mul_mat_id_expert_table;
    }
    // MUL_MAT_ID: an expert may appear twice in the ids of one token (MMVQ, MMQ with the linear MoE tiles, MMF and the
    // generic path; upstream #32505 / #31047); read by llama's smart expert reduction (-ser), marker, never called
    if (strcmp(name, "ggml_backend_mul_mat_id_dup_ids") == 0) {
        return (void *)ggml_backend_cuda_reg_get_proc_address;
    }
    // MUL_MAT_ID / ADD_ID: an id of -1 selects no expert, its rows are zero (MUL_MAT_ID) or unchanged (ADD_ID), as on the
    // CPU, on every path (mat-vec kernels write the zeros, MMQ/MMF zero the rows no tile covers, the sorted fallback
    // reads a zero row); lets -ser skip dropped experts on CUDA. Marker, never called. (CUDA has no
    // ggml_backend_alias_pinned_host, so expert residency keeps its pointer tables.)
    if (strcmp(name, "ggml_backend_mul_mat_id_skip_ids") == 0) {
        return (void *)ggml_backend_cuda_reg_get_proc_address;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_cuda_phase_arena_new_for_device") == 0) {
        return (void *) +[](ggml_backend_dev_t dev, size_t size) -> void * {
            if (dev == nullptr || dev->iface.get_name != ggml_backend_cuda_device_get_name) {
                return nullptr;
            }
            auto * dev_ctx = static_cast<ggml_backend_cuda_device_context *>(dev->context);
            return ggml_backend_cuda_phase_arena_new(dev_ctx->device, size);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_phase_arena_free") == 0) {
        return (void *) +[](void * arena) {
            ggml_backend_cuda_phase_arena_free(
                static_cast<ggml_backend_cuda_phase_arena_t>(arena));
        };
    }
    if (strcmp(name, "ggml_backend_cuda_phase_arena_size") == 0) {
        return (void *) +[](void * arena) -> size_t {
            return ggml_backend_cuda_phase_arena_size(
                static_cast<ggml_backend_cuda_phase_arena_t>(arena));
        };
    }
    if (strcmp(name, "ggml_backend_cuda_phase_arena_set_compute") == 0) {
        return (void *) +[](void * arena, size_t offset, size_t size) -> bool {
            return ggml_backend_cuda_phase_arena_set_compute(
                static_cast<ggml_backend_cuda_phase_arena_t>(arena), offset, size);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_phase_arena_buffer_type") == 0) {
        return (void *) +[](void * arena) -> ggml_backend_buffer_type_t {
            return ggml_backend_cuda_phase_arena_buffer_type(
                static_cast<ggml_backend_cuda_phase_arena_t>(arena));
        };
    }
    if (strcmp(name, "ggml_backend_cuda_graph_reset") == 0) {
        return (void *) ggml_backend_cuda_graph_reset;
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_type_pair_supported") == 0) {
        return (void *) +[](ggml_type type_k, ggml_type type_v) {
            return ggml_backend_cuda_kv_stream_get_attention_mode(type_k, type_v) !=
                GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_UNSUPPORTED;
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_type_pair_direct") == 0) {
        return (void *) +[](ggml_type type_k, ggml_type type_v) {
            return ggml_backend_cuda_kv_stream_get_attention_mode(type_k, type_v) ==
                GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_DIRECT;
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_page_bytes") == 0) {
        return (void *) +[](ggml_type type_k, ggml_type type_v,
                uint32_t head_dim_k, uint32_t head_dim_v, uint32_t head_count,
                uint32_t page_tokens, size_t * page_bytes) {
            return ggml_cuda_kv_stream_page_bytes(
                type_k, type_v, head_dim_k, head_dim_v, head_count, page_tokens, page_bytes);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_workspace_bytes") == 0) {
        return (void *) +[](ggml_type type_k, ggml_type type_v,
                uint32_t head_dim_k, uint32_t head_dim_v, uint32_t head_count,
                uint32_t page_tokens, size_t * workspace_bytes) {
            return ggml_cuda_kv_stream_workspace_bytes(
                type_k, type_v, head_dim_k, head_dim_v, head_count, page_tokens, workspace_bytes);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_transient_workspace_bytes") == 0) {
        return (void *) +[](uint32_t n_head_q, uint32_t head_dim_v, uint32_t n_ubatch,
                size_t * transient_bytes) {
            return ggml_cuda_kv_stream_transient_workspace_bytes(
                n_head_q, head_dim_v, n_ubatch, transient_bytes);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_runtime_new_for_device") == 0) {
        return (void *) +[](ggml_backend_dev_t dev, size_t pool_bytes, size_t page_bytes,
                size_t conversion_bytes,
                uint32_t resident_layer_count) -> void * {
            return ggml_backend_cuda_kv_stream_runtime_new_for_device_impl(
                dev, nullptr, pool_bytes, pool_bytes, page_bytes,
                conversion_bytes, resident_layer_count);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_runtime_new_for_device_in_phase_arena") == 0) {
        return (void *) +[](ggml_backend_dev_t dev, void * arena,
                size_t pool_bytes, size_t maximum_pool_bytes, size_t page_bytes,
                size_t conversion_bytes, uint32_t resident_layer_count) -> void * {
            return ggml_backend_cuda_kv_stream_runtime_new_for_device_impl(
                dev, static_cast<ggml_backend_cuda_phase_arena_t>(arena),
                pool_bytes, maximum_pool_bytes, page_bytes,
                conversion_bytes, resident_layer_count);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_runtime_free") == 0) {
        return (void *) +[](void * runtime) {
            ggml_backend_cuda_kv_stream_runtime_free(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime));
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_buffer_type") == 0) {
        return (void *) +[](void * runtime) -> ggml_backend_buffer_type_t {
            return ggml_backend_cuda_kv_stream_buffer_type(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime));
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_pool_bytes") == 0) {
        return (void *) +[](void * runtime) -> size_t {
            return ggml_backend_cuda_kv_stream_pool_bytes(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime));
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_resize_pool") == 0) {
        return (void *) +[](void * runtime, size_t pool_bytes,
                uint32_t active_pages, uint32_t ring_slots) -> bool {
            return ggml_backend_cuda_kv_stream_resize_pool(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime),
                pool_bytes, active_pages, ring_slots);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_observe_decode_latency") == 0) {
        return (void *) +[](void * opaque, double elapsed_ms) -> bool {
            auto * runtime = static_cast<ggml_backend_cuda_kv_stream_runtime_t>(opaque);
            return runtime != nullptr &&
                ggml_cuda_kv_stream_transfer_ring_observe_decode_latency(
                    runtime->transfer_ring, elapsed_ms);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_feedback") == 0) {
        return (void *) +[](void * opaque,
                uint64_t * deadline_samples,
                uint64_t * deadline_misses,
                double * copy_engine_busy_ratio,
                uint32_t * ring_peak_occupancy,
                uint32_t * ring_slots,
                uint32_t * resident_pages_per_layer,
                uint32_t * controlled_pool_pages) -> bool {
            auto * runtime = static_cast<ggml_backend_cuda_kv_stream_runtime_t>(opaque);
            if (runtime == nullptr || deadline_samples == nullptr || deadline_misses == nullptr ||
                    copy_engine_busy_ratio == nullptr || ring_peak_occupancy == nullptr ||
                    ring_slots == nullptr || resident_pages_per_layer == nullptr ||
                    controlled_pool_pages == nullptr || runtime->resident_cache == nullptr) {
                return false;
            }
            const auto stats = ggml_cuda_kv_stream_transfer_ring_get_stats(runtime->transfer_ring);
            *deadline_samples = stats.deadline_samples;
            *deadline_misses = stats.deadline_misses;
            *copy_engine_busy_ratio =
                ggml_cuda_kv_stream_copy_engine_busy_ratio(runtime->transfer_ring);
            *ring_peak_occupancy =
                ggml_cuda_kv_stream_last_ring_peak_occupancy(runtime->transfer_ring);
            *ring_slots = runtime->stage_slots;
            *resident_pages_per_layer =
                ggml_cuda_kv_stream_resident_cache_pages_per_layer(runtime->resident_cache);
            const uint64_t controlled = uint64_t(*ring_slots) +
                uint64_t(*resident_pages_per_layer)*runtime->resident_layer_count;
            if (controlled > UINT32_MAX) {
                return false;
            }
            *controlled_pool_pages = uint32_t(controlled);
            return true;
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_host_is_write_combined") == 0) {
        return (void *) +[](const void * pointer, bool * write_combined) -> bool {
            if (pointer == nullptr || write_combined == nullptr) {
                return false;
            }
            unsigned int flags = 0;
            const cudaError_t error = cudaHostGetFlags(&flags, const_cast<void *>(pointer));
            if (error != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            *write_combined = (flags & cudaHostAllocWriteCombined) != 0;
            return true;
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_reconfigure") == 0) {
        return (void *) +[](void * runtime, uint32_t active_pages, uint32_t ring_slots) -> bool {
            return ggml_backend_cuda_kv_stream_reconfigure(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime),
                active_pages, ring_slots);
        };
    }

    if (strcmp(name, "ggml_backend_cuda_kv_stream_repartition") == 0) {
        return (void *) +[](void * runtime, uint32_t ring_slots) -> bool {
            return ggml_backend_cuda_kv_stream_repartition(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime), ring_slots);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_set_decode_layout") == 0) {
        return (void *) +[](void * runtime, uint32_t active_pages_per_layer) -> bool {
            return ggml_backend_cuda_kv_stream_set_decode_layout(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime),
                active_pages_per_layer);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_set_used_rows") == 0) {
        return (void *) +[](void * runtime, uint32_t limit) {
            auto * rt = static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime);
            if (rt && !rt->dirty_rows.empty() && limit && std::all_of(rt->dirty_rows.begin(), rt->dirty_rows.end(),
                    [limit](int64_t row) { return row >= 0 && row < limit; })) {
                rt->used_rows = limit;
            }
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_mark_verify_rows") == 0) {
        return (void *) +[](void * runtime, const int64_t * rows, size_t count) -> bool {
            auto * rt = static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime);
            if (!ggml_backend_cuda_kv_stream_mark_dirty_rows(rt, rows, count)) {
                return false;
            }
            if (count > 1 && count <= 32) {
                rt->verify_tokens = uint32_t(count);
            }
            return true;
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_mark_dirty_rows") == 0) {
        return (void *) +[](void * runtime, const int64_t * rows, size_t count) -> bool {
            return ggml_backend_cuda_kv_stream_mark_dirty_rows(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime), rows, count);
        };
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_cuda_fusion_count") == 0) {
        return (void *)ggml_backend_cuda_fusion_count;
    }
    if (strcmp(name, "ggml_backend_cuda_tier_buffer_type") == 0) {
        return (void *)ggml_backend_cuda_tier_buffer_type;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
