# fork (CambrianTech): ggml-cpu variants chosen at startup in ONE static binary.
#
# Upstream chooses among CPU variants only by loading them as modules (GGML_BACKEND_DL with
# GGML_CPU_ALL_VARIANTS). Continuum ships one static core, so a published x86 build could only
# pick a single instruction set: SSE2, to run everywhere, at 11-14x slower prompt processing and
# 3.4-3.9x slower generation than AVX2 on the same CPU (i7-8850H, qwen3.5-4b Q4_K_M, 2026-12-22).
#
# Here every variant in GGML_CPU_STATIC_VARIANTS is built from upstream's own variant function
# (the same sources, flags and feature scorer), then partial-linked into one relocatable object
# that exports only its renamed register and score. Everything else stays private to the variant,
# so the same kernel compiled twice never collides. ggml-cpu/static-variants.cpp is the one
# ggml_backend_cpu_reg the rest of ggml calls: it scores each variant on this CPU once and returns
# the best. A variant holds no static initializers (checked by the build below), so an unchosen
# variant never executes an instruction.
#
# Partial linking with an export list is a Mach-O linker feature (ld64 -r makes every unlisted
# symbol static), so this is macOS x86_64 only. Other platforms keep upstream's single variant.

if (GGML_BACKEND_DL OR BUILD_SHARED_LIBS)
    message(FATAL_ERROR "GGML_CPU_STATIC_VARIANTS is for one static binary; GGML_BACKEND_DL selects variants by loading them")
endif()
if (NOT (APPLE AND GGML_SYSTEM_ARCH STREQUAL "x86"))
    message(FATAL_ERROR "GGML_CPU_STATIC_VARIANTS partial-links with ld64 and is built for macOS x86_64 only (got ${GGML_SYSTEM_ARCH} on ${CMAKE_SYSTEM_NAME})")
endif()
if (NOT CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
    message(FATAL_ERROR "GGML_CPU_STATIC_VARIANTS needs exactly CMAKE_OSX_ARCHITECTURES=x86_64 (got '${CMAKE_OSX_ARCHITECTURES}')")
endif()

# The variants this fork knows, by upstream's names and feature lists (GGML_CPU_ALL_VARIANTS).
set(GGML_CPU_STATIC_VARIANT_FEATURES_x64     "")
set(GGML_CPU_STATIC_VARIANT_FEATURES_haswell "SSE42;AVX;F16C;FMA;AVX2;BMI2")

set(GGML_CPU_STATIC_VARIANT_OBJECTS "")
set(GGML_CPU_STATIC_VARIANT_LIST    "")
set(GGML_CPU_STATIC_VARIANT_TARGETS "")

function(ggml_cpu_static_variant tag)
    if (NOT DEFINED GGML_CPU_STATIC_VARIANT_FEATURES_${tag})
        message(FATAL_ERROR "GGML_CPU_STATIC_VARIANTS: unknown variant '${tag}' (known: x64, haswell)")
    endif()

    # Read by ggml_add_backend_library (an OBJECT library) and the x86 branch (the scorer).
    set(GGML_CPU_STATIC_VARIANT_TAG ${tag})
    ggml_add_cpu_backend_variant(${tag} ${GGML_CPU_STATIC_VARIANT_FEATURES_${tag}})

    set(variant ggml-cpu-${tag})
    target_compile_definitions(${variant}       PRIVATE ggml_backend_cpu_reg=ggml_backend_cpu_reg_${tag})
    target_compile_definitions(${variant}-feats PRIVATE ggml_backend_score=ggml_backend_cpu_score_${tag})
    # -fno-common: the f16/f8 lookup tables would otherwise stay common symbols that the linker
    # merges across variants. -fno-lto: bitcode under ld -r does not localize.
    target_compile_options(${variant} PRIVATE -fno-common -fno-lto)

    set(object ${CMAKE_CURRENT_BINARY_DIR}/${variant}.o)
    add_custom_command(
        OUTPUT  ${object}
        COMMAND ${CMAKE_LINKER} -r -arch x86_64
                -exported_symbol _ggml_backend_cpu_reg_${tag}
                -exported_symbol _ggml_backend_cpu_score_${tag}
                -o ${object}
                $<TARGET_OBJECTS:${variant}> $<TARGET_OBJECTS:${variant}-feats>
        COMMAND ${CMAKE_COMMAND} -DOBJECT=${object} -DTAG=${tag}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/ggml-cpu/cmake/static-variant-check.cmake
        DEPENDS $<TARGET_OBJECTS:${variant}> $<TARGET_OBJECTS:${variant}-feats>
        COMMAND_EXPAND_LISTS
        VERBATIM
        COMMENT "Partial-linking ggml-cpu variant ${tag}")

    set(GGML_CPU_STATIC_VARIANT_OBJECTS ${GGML_CPU_STATIC_VARIANT_OBJECTS} ${object} PARENT_SCOPE)
    set(GGML_CPU_STATIC_VARIANT_TARGETS ${GGML_CPU_STATIC_VARIANT_TARGETS} ${variant} ${variant}-feats PARENT_SCOPE)
    string(APPEND GGML_CPU_STATIC_VARIANT_LIST "GGML_CPU_STATIC_VARIANT(${tag})\n")
    set(GGML_CPU_STATIC_VARIANT_LIST "${GGML_CPU_STATIC_VARIANT_LIST}" PARENT_SCOPE)
endfunction()

foreach (tag IN LISTS GGML_CPU_STATIC_VARIANTS)
    ggml_cpu_static_variant(${tag})
endforeach()

set(GGML_CPU_STATIC_VARIANT_INC ${CMAKE_CURRENT_BINARY_DIR}/ggml-cpu-static-variants/ggml-cpu-static-variants.inc)
file(CONFIGURE OUTPUT ${GGML_CPU_STATIC_VARIANT_INC} CONTENT "${GGML_CPU_STATIC_VARIANT_LIST}")

set_source_files_properties(${GGML_CPU_STATIC_VARIANT_OBJECTS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
ggml_add_backend_library(ggml-cpu ggml-cpu/static-variants.cpp ${GGML_CPU_STATIC_VARIANT_OBJECTS})
target_include_directories(ggml-cpu PRIVATE . ../include ${CMAKE_CURRENT_BINARY_DIR}/ggml-cpu-static-variants)
target_compile_features(ggml-cpu PRIVATE cxx_std_17)
# The partial links read the variants' object files, which Make builds only for a declared dependency.
add_dependencies(ggml-cpu ${GGML_CPU_STATIC_VARIANT_TARGETS})

# What each variant linked privately, the library now links for all of them.
if (GGML_ACCELERATE)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    target_link_libraries(ggml-cpu PRIVATE ${ACCELERATE_FRAMEWORK})
endif()

message(STATUS "ggml-cpu: static variants ${GGML_CPU_STATIC_VARIANTS}, chosen at startup")
