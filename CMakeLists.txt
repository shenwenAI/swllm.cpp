cmake_minimum_required(VERSION 3.16)
project(swllm_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Options
option(LLM_CUDA "Enable CUDA GPU support" OFF)
option(LLM_OPENMP "Enable OpenMP parallelization" ON)
set(GPU_BACKEND "CPU" CACHE STRING "GPU backend: CPU|CUDA|SYCL|Vulkan")

# Map GPU_BACKEND onto the legacy LLM_CUDA option
if(GPU_BACKEND STREQUAL "CUDA")
    set(LLM_CUDA ON)
endif()

# Source files
set(LLM_SOURCES src/main.cpp)

# Compiler flags
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options(-O3 -Wall -Wextra -Wpedantic)
elseif(MSVC)
    add_compile_options(/W3 /O2)
endif()

# OpenMP
if(LLM_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        message(STATUS "OpenMP found: ${OpenMP_CXX_VERSION}")
    else()
        # Was a STATUS line, which nobody reads: without OpenMP the whole CPU
        # inference path silently runs on a single thread (~6% of a 16-thread
        # laptop), which looks like a slow GPU/engine rather than a missing flag.
        message(WARNING
            "OpenMP NOT found - CPU inference will run SINGLE-THREADED and will look "
            "~4-8x slower than expected.\n"
            "  MSVC: use a Visual Studio toolset (VS2019+ adds /openmp automatically)\n"
            "  Clang: needs -fopenmp plus libomp (apt install libomp-dev)\n"
            "  GCC: usually just apt install libgomp1 / make sure CXX is not a "
            "restricted cross-toolchain")
        set(LLM_OPENMP OFF)
    endif()
endif()

# CUDA
if(LLM_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND LLM_SOURCES src/cuda_kernels.cu src/cuda_sy.cu)
    message(STATUS "CUDA enabled: ${CUDAToolkit_VERSION}")

    # Pass host-compiler warning/optimisation flags through nvcc so that the
    # CUDA translation units are compiled with the same settings as the rest of
    # the project regardless of whether the host compiler is GCC/Clang or MSVC.
    if(MSVC)
        # /W3  – warning level 3 (matches the CXX setting above)
        # /O2  – full optimisation
        # /EHsc – standard C++ exception model (required by MSVC CUDA host)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler /W3,/O2,/EHsc")
        # Suppress MSVC warnings that CUDA headers commonly trigger
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler /wd4505,/wd4996")
    else()
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler -O2")
    endif()
endif()

# Main executable
add_executable(swllm ${LLM_SOURCES})
target_include_directories(swllm PRIVATE src)

if(LLM_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(swllm PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(swllm PRIVATE LLM_USE_OPENMP)
endif()

if(LLM_CUDA)
    target_compile_definitions(swllm PRIVATE LLM_USE_CUDA)
    target_link_libraries(swllm PRIVATE CUDA::cudart CUDA::cublas)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # Auto-detect local GPU when CMake supports it; otherwise pick
        # architectures that the installed CUDA toolkit actually supports.
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set_target_properties(swllm PROPERTIES CUDA_ARCHITECTURES "native")
        elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
            set_target_properties(swllm PROPERTIES CUDA_ARCHITECTURES "75;80;86;89;90")
        elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.0")
            set_target_properties(swllm PROPERTIES CUDA_ARCHITECTURES "70;75;80;86;89;90")
        else()
            set_target_properties(swllm PROPERTIES CUDA_ARCHITECTURES "70;75;80")
        endif()
    endif()
endif()

# SYCL / Intel GPU (requires icpx or clang with -fsycl)
if(GPU_BACKEND STREQUAL "SYCL")
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|IntelLLVM")
        message(FATAL_ERROR "GPU_BACKEND=SYCL requires icpx/clang "
                "(configure with -DCMAKE_CXX_COMPILER=icpx)")
    endif()
    target_compile_definitions(swllm PRIVATE LLM_USE_SYCL)
    set_source_files_properties(src/sycl_kernels.cpp PROPERTIES
        COMPILE_OPTIONS "-fsycl")
    target_sources(swllm PRIVATE src/sycl_kernels.cpp)
    target_link_options(swllm PRIVATE -fsycl)
    # Embed the oneAPI compiler lib dir so the binary runs without sourcing
    # setvars.sh (libsycl/libiomp5 live next to icpx in ../lib)
    get_filename_component(_sycl_bindir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(_sycl_libdir "${_sycl_bindir}" DIRECTORY)
    set_target_properties(swllm PROPERTIES
        BUILD_RPATH "${_sycl_libdir}/lib")
    message(STATUS "SYCL backend enabled (compiler: ${CMAKE_CXX_COMPILER})")
endif()

# Vulkan (portable GPU backend: Intel iGPU/ARC, AMD, NVIDIA via ANV/RADV/NVK)
if(GPU_BACKEND STREQUAL "Vulkan")
    find_path(Vulkan_INCLUDE_DIR vulkan/vulkan.h
              HINTS $ENV{VULKAN_SDK}/include /usr/include /usr/local/include)
    find_library(Vulkan_LIBRARY NAMES vulkan vulkan-1
                 HINTS $ENV{VULKAN_SDK}/lib)
    if(NOT Vulkan_LIBRARY)
        # Many distros ship the runtime only as libvulkan.so.1 with no dev
        # symlink; linking against the soname directly is fine for us.
        find_file(Vulkan_LIBRARY NAMES libvulkan.so.1 libvulkan.so.1.3 libvulkan.so
                  HINTS /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib
                        $ENV{VULKAN_SDK}/lib)
    endif()
    if(NOT Vulkan_INCLUDE_DIR OR NOT Vulkan_LIBRARY)
        message(FATAL_ERROR
            "GPU_BACKEND=Vulkan needs the Vulkan headers and loader.\n"
            "  Debian/Ubuntu : apt install libvulkan-dev glslang-tools\n"
            "  Fedora        : dnf install vulkan-headers glslang")
    endif()
    message(STATUS "Vulkan backend: headers ${Vulkan_INCLUDE_DIR}, loader ${Vulkan_LIBRARY}")

    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/VulkanShaders.cmake)
    vk_add_shader_header(VK_SHADERS_HEADER
        gemv.comp gemv_q8_0.comp gemv_q4_k.comp gemv_q5_k.comp gemv_q6_k.comp
        rmsnorm.comp ew.comp rope.comp attn_scores.comp attn_softmax.comp
        attn_av.comp conv_gdn.comp gdn.comp gather.comp topk.comp
        subgroup_probe.comp copy.comp)

    target_compile_definitions(swllm PRIVATE LLM_USE_VULKAN)
    target_sources(swllm PRIVATE src/vulkan_sy.cpp)
    target_include_directories(swllm PRIVATE ${Vulkan_INCLUDE_DIR}
                                 ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(swllm PRIVATE ${Vulkan_LIBRARY})
    add_dependencies(swllm vk_shaders)
endif()

# Math library on Linux
if(UNIX AND NOT APPLE)
    target_link_libraries(swllm PRIVATE m)
endif()

# Winsock library on Windows (for HTTP server)
if(WIN32)
    target_link_libraries(swllm PRIVATE ws2_32)
endif()

# Tests
enable_testing()
add_executable(test_gguf tests/test_gguf.cpp)
target_include_directories(test_gguf PRIVATE src)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_gguf PRIVATE m)
endif()
add_test(NAME test_gguf COMMAND test_gguf)

if(GPU_BACKEND STREQUAL "Vulkan")
    add_executable(test_vulkan tests/test_vulkan.cpp src/vulkan_sy.cpp)
    target_include_directories(test_vulkan PRIVATE src ${Vulkan_INCLUDE_DIR}
                                 ${CMAKE_CURRENT_BINARY_DIR})
    target_compile_definitions(test_vulkan PRIVATE LLM_USE_VULKAN)
    target_link_libraries(test_vulkan PRIVATE ${Vulkan_LIBRARY})
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_vulkan PRIVATE m)
    endif()
    add_dependencies(test_vulkan vk_shaders)
    add_test(NAME test_vulkan COMMAND test_vulkan)

    # GEMV throughput probe.  Built but intentionally NOT added as a test: timings
    # depend on clocks, thermals and load, so it is a manual regression tool.
    add_executable(bench_gemv tests/bench_gemv.cpp src/vulkan_sy.cpp)
    target_include_directories(bench_gemv PRIVATE src ${Vulkan_INCLUDE_DIR}
                               ${CMAKE_CURRENT_BINARY_DIR})
    target_compile_definitions(bench_gemv PRIVATE LLM_USE_VULKAN)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(bench_gemv PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(bench_gemv PRIVATE LLM_USE_OPENMP)
    endif()
    target_link_libraries(bench_gemv PRIVATE ${Vulkan_LIBRARY})
    if(UNIX AND NOT APPLE)
        target_link_libraries(bench_gemv PRIVATE m)
    endif()
    add_dependencies(bench_gemv vk_shaders)
endif()

if(LLM_CUDA)
    add_executable(test_gpu tests/test_gpu.cu src/cuda_kernels.cu)
    target_include_directories(test_gpu PRIVATE src)
    target_compile_definitions(test_gpu PRIVATE LLM_USE_CUDA)
    target_link_libraries(test_gpu PRIVATE CUDA::cudart CUDA::cublas)
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_gpu PRIVATE m)
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set_target_properties(test_gpu PROPERTIES CUDA_ARCHITECTURES "native")
        elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
            set_target_properties(test_gpu PROPERTIES CUDA_ARCHITECTURES "75;80;86;89;90")
        elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.0")
            set_target_properties(test_gpu PROPERTIES CUDA_ARCHITECTURES "70;75;80;86;89;90")
        else()
            set_target_properties(test_gpu PROPERTIES CUDA_ARCHITECTURES "70;75;80")
        endif()
    endif()
    add_test(NAME test_gpu COMMAND test_gpu)

    # Quantized GEMV differential test. Compiles cuda_sy.cu rather than
    # cuda_kernels.cu: that is where sy_gemv and the per-type decode kernels are.
    add_executable(test_gpu_gemv tests/test_gpu_gemv.cu src/cuda_sy.cu)
    target_include_directories(test_gpu_gemv PRIVATE src)
    target_compile_definitions(test_gpu_gemv PRIVATE LLM_USE_CUDA)
    target_link_libraries(test_gpu_gemv PRIVATE CUDA::cudart CUDA::cublas)
    if(NOT MSVC)
        target_link_libraries(test_gpu_gemv PRIVATE m)
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set_target_properties(test_gpu_gemv PROPERTIES CUDA_ARCHITECTURES "native")
        elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.0")
            set_target_properties(test_gpu_gemv PROPERTIES CUDA_ARCHITECTURES "70;75;80;86;89;90")
        else()
            set_target_properties(test_gpu_gemv PROPERTIES CUDA_ARCHITECTURES "70;75;80")
        endif()
    endif()
    add_test(NAME test_gpu_gemv COMMAND test_gpu_gemv)
endif()
