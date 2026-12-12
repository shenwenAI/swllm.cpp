# Vulkan shader build pipeline: src/vulkan/*.comp -> .spv -> generated header.
#
# Requires glslangValidator (Debian/Ubuntu: glslang-tools, Arch: glslang,
# or the Khronos Vulkan SDK).  Everything lands in the build tree, so the
# repository stays free of generated binaries.

set(VK_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan"
    CACHE INTERNAL "Directory holding the .comp sources")
# CMAKE_CURRENT_LIST_DIR inside a function is the *caller's* file, so capture
# this module's directory while it is still being processed.
set(VK_CMAKE_DIR "${CMAKE_CURRENT_LIST_DIR}" CACHE INTERNAL "swllm cmake modules")

find_program(GLSLANG_VALIDATOR NAMES glslangValidator glslang
             DOC "glslangValidator (Vulkan GLSL -> SPIR-V compiler)")
if(NOT GLSLANG_VALIDATOR)
    message(FATAL_ERROR
        "GPU_BACKEND=Vulkan needs glslangValidator.\n"
        "  Debian/Ubuntu : apt install glslang-tools\n"
        "  Fedora        : dnf install glslang\n"
        "  or source the Khronos Vulkan SDK setup script.")
endif()
message(STATUS "glslangValidator: ${GLSLANG_VALIDATOR}")

function(vk_add_shader_header OUT_HEADER)
    set(spv_dir "${CMAKE_CURRENT_BINARY_DIR}/vk_spv")
    file(MAKE_DIRECTORY "${spv_dir}")
    set(spv_files "")
    set(names "")
    foreach(cf ${ARGN})
        get_filename_component(stem "${cf}" NAME_WE)
        set(spv "${CMAKE_CURRENT_BINARY_DIR}/vk_spv/${stem}.spv")
        add_custom_command(
            OUTPUT "${spv}"
            COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.1 -S comp
                    "-I${VK_SHADER_DIR}" "${VK_SHADER_DIR}/${cf}" -o "${spv}"
            DEPENDS "${VK_SHADER_DIR}/${cf}" "${VK_SHADER_DIR}/common.glsl"
            COMMENT "GLSL -> SPIR-V: ${cf}"
            VERBATIM)
        list(APPEND spv_files "${spv}")
        list(APPEND names "${stem}")
    endforeach()

    set(header "${CMAKE_CURRENT_BINARY_DIR}/vk_shaders.h")
    add_custom_command(
        OUTPUT "${header}"
        BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/vk_spv
        COMMAND "${CMAKE_COMMAND}"
                "-DOUT=${header}" "-DNAMES=${names}" "-DSPVS=${spv_files}"
                -P "${VK_CMAKE_DIR}/vk_gen_header.cmake"
        DEPENDS ${spv_files} "${VK_CMAKE_DIR}/vk_gen_header.cmake"
        COMMENT "Embedding SPIR-V into vk_shaders.h"
        VERBATIM)
    add_custom_target(vk_shaders DEPENDS "${header}")
    set(${OUT_HEADER} "${header}" PARENT_SCOPE)
endfunction()
