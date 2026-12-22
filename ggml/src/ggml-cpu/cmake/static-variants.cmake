# fork (CambrianTech): ggml-cpu variants chosen at startup in ONE static binary.
#
# Upstream chooses among CPU variants only by loading them as modules (GGML_BACKEND_DL with
# GGML_CPU_ALL_VARIANTS). Continuum ships one static core, so a published x86 build could only
# pick a single instruction set: SSE2, to run everywhere, at 11-14x slower prompt processing and
# 3.4-3.9x slower generation than AVX2 on the same CPU (i7-8850H, qwen3.5-4b Q4_K_M, 2026-12-22).
#
# Here every variant in GGML_CPU_STATIC_VARIANTS is built from upstream's own variant function
# (the same sources, flags and feature scorer), then partial-linked into one relocatable object
# that exports only its scorer and its copy of every ggml-cpu.h function, aliased <name>_<tag>.
# Everything else stays private to the variant, so the same kernel compiled twice never collides.
# ggml-cpu/static-variants.cpp defines the ggml-cpu.h API once and forwards every call to the
# variant whose score is highest on this CPU. A variant holds no static initializer (checked
# below), so an unchosen variant never executes an instruction.
#
# Partial linking with aliases and an export list is an ld64 feature (-r makes every unlisted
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

# The forwarded API must be exactly what ggml-cpu.h declares: a function the header gains in an
# upstream sync and the list lacks would otherwise link to nothing.
function(ggml_cpu_static_variant_names file regex out)
    file(STRINGS ${file} lines REGEX "${regex}")
    set(names "")
    foreach (line IN LISTS lines)
        if (line MATCHES "${regex}")
            list(APPEND names ${CMAKE_MATCH_1})
        endif()
    endforeach()
    list(SORT names)
    set(${out} ${names} PARENT_SCOPE)
endfunction()
set(GGML_CPU_STATIC_VARIANT_API ${CMAKE_CURRENT_SOURCE_DIR}/ggml-cpu/static-variants-api.inc)
ggml_cpu_static_variant_names(${GGML_CPU_STATIC_VARIANT_API} "^GGML_CPU_FORWARD\\([^,]+, *([A-Za-z0-9_]+)," forwarded)
ggml_cpu_static_variant_names(${CMAKE_CURRENT_SOURCE_DIR}/../include/ggml-cpu.h "GGML_BACKEND_API[^(]*[ *]([A-Za-z0-9_]+) *\\(" declared)
# Declared by ggml-cpu.h and defined nowhere upstream: a forward of it could never link.
list(REMOVE_ITEM declared ggml_threadpool_get_n_threads)
if (NOT forwarded STREQUAL declared)
    set(missing ${declared})
    list(REMOVE_ITEM missing ${forwarded})
    set(extra ${forwarded})
    list(REMOVE_ITEM extra ${declared})
    message(FATAL_ERROR "static-variants-api.inc must forward exactly ggml-cpu.h's API. Missing: [${missing}] Not declared: [${extra}]")
endif()

set(GGML_CPU_STATIC_VARIANT_OBJECTS "")
set(GGML_CPU_STATIC_VARIANT_TARGETS "")
set(GGML_CPU_STATIC_VARIANT_INCLUDES "")
set(GGML_CPU_STATIC_VARIANT_ROWS "")
set(GGML_CPU_STATIC_VARIANT_GEN ${CMAKE_CURRENT_BINARY_DIR}/ggml-cpu-static-variants)

function(ggml_cpu_static_variant tag)
    if (NOT DEFINED GGML_CPU_STATIC_VARIANT_FEATURES_${tag})
        message(FATAL_ERROR "GGML_CPU_STATIC_VARIANTS: unknown variant '${tag}' (known: x64, haswell)")
    endif()

    # Read by ggml_add_backend_library (an OBJECT library) and the x86 branch (the scorer).
    set(GGML_CPU_STATIC_VARIANT_TAG ${tag})
    ggml_add_cpu_backend_variant(${tag} ${GGML_CPU_STATIC_VARIANT_FEATURES_${tag}})

    set(variant ggml-cpu-${tag})
    # -fno-common: the f16/f8 lookup tables would otherwise stay common symbols that the linker
    # merges across variants. -fno-lto: bitcode under ld -r does not localize.
    target_compile_options(${variant} PRIVATE -fno-common -fno-lto)

    # Export the scorer and every ggml-cpu.h function under <name>_<tag>, and nothing else.
    set(link_flags -alias _ggml_backend_score _ggml_backend_cpu_score_${tag}
                   -exported_symbol _ggml_backend_cpu_score_${tag})
    set(expected _ggml_backend_cpu_score_${tag})
    foreach (name IN LISTS forwarded)
        list(APPEND link_flags -alias _${name} _${name}_${tag} -exported_symbol _${name}_${tag})
        list(APPEND expected _${name}_${tag})
    endforeach()
    list(SORT expected)
    set(expected_file ${GGML_CPU_STATIC_VARIANT_GEN}/${variant}.exports)
    string(REPLACE ";" "\n" expected_lines "${expected}")
    file(CONFIGURE OUTPUT ${expected_file} CONTENT "${expected_lines}\n")

    set(object ${CMAKE_CURRENT_BINARY_DIR}/${variant}.o)
    add_custom_command(
        OUTPUT  ${object}
        COMMAND ${CMAKE_LINKER} -r -arch x86_64 ${link_flags} -o ${object}
                $<TARGET_OBJECTS:${variant}> $<TARGET_OBJECTS:${variant}-feats>
        COMMAND ${CMAKE_COMMAND} -DOBJECT=${object} -DTAG=${tag} -DEXPECTED=${expected_file}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/ggml-cpu/cmake/static-variant-check.cmake
        DEPENDS $<TARGET_OBJECTS:${variant}> $<TARGET_OBJECTS:${variant}-feats> ${expected_file}
        COMMAND_EXPAND_LISTS
        VERBATIM
        COMMENT "Partial-linking ggml-cpu variant ${tag}")

    set(GGML_CPU_STATIC_VARIANT_OBJECTS ${GGML_CPU_STATIC_VARIANT_OBJECTS} ${object} PARENT_SCOPE)
    set(GGML_CPU_STATIC_VARIANT_TARGETS ${GGML_CPU_STATIC_VARIANT_TARGETS} ${variant} ${variant}-feats PARENT_SCOPE)
    set(GGML_CPU_STATIC_VARIANT_INCLUDES
        "${GGML_CPU_STATIC_VARIANT_INCLUDES}#define GGML_CPU_TAG ${tag}\n#include \"static-variant-table.inc\"\n#undef GGML_CPU_TAG\n"
        PARENT_SCOPE)
    set(GGML_CPU_STATIC_VARIANT_ROWS "${GGML_CPU_STATIC_VARIANT_ROWS}&cpu_variant_${tag}, " PARENT_SCOPE)
endfunction()

foreach (tag IN LISTS GGML_CPU_STATIC_VARIANTS)
    ggml_cpu_static_variant(${tag})
endforeach()

file(CONFIGURE OUTPUT ${GGML_CPU_STATIC_VARIANT_GEN}/ggml-cpu-static-variants.inc CONTENT
     "${GGML_CPU_STATIC_VARIANT_INCLUDES}namespace {\nconst cpu_variant * const variants[] = { ${GGML_CPU_STATIC_VARIANT_ROWS}};\n}  // namespace\n")

set_source_files_properties(${GGML_CPU_STATIC_VARIANT_OBJECTS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
ggml_add_backend_library(ggml-cpu ggml-cpu/static-variants.cpp ${GGML_CPU_STATIC_VARIANT_OBJECTS})
target_include_directories(ggml-cpu PRIVATE . ggml-cpu ../include ${GGML_CPU_STATIC_VARIANT_GEN})
target_compile_features(ggml-cpu PRIVATE cxx_std_17)
# The partial links read the variants' object files, which Make builds only for a declared dependency.
add_dependencies(ggml-cpu ${GGML_CPU_STATIC_VARIANT_TARGETS})

# What each variant linked privately, the library now links for all of them.
if (GGML_ACCELERATE)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    target_link_libraries(ggml-cpu PRIVATE ${ACCELERATE_FRAMEWORK})
endif()

message(STATUS "ggml-cpu: static variants ${GGML_CPU_STATIC_VARIANTS}, chosen at startup")
