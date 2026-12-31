# fork (CambrianTech): proves a partial-linked ggml-cpu variant is safe to link beside the others.
# Run by static-variants.cmake after ld -r, as:
#   cmake -DOBJECT=<variant.o> -DTAG=<tag> -DEXPECTED=<exports file> -P <this>
#
# 1. Its global symbols are exactly its scorer and its aliased ggml-cpu.h API (EXPECTED, one per
#    line): anything else would collide with, or be silently shared by, another variant.
# 2. It holds no static initializer: an initializer runs at program load, before the selector,
#    and code built for AVX2 there would fault on a CPU without it.

find_program(GGML_NM nm REQUIRED)
find_program(GGML_OTOOL otool REQUIRED)

# -j: names only, so an indirect symbol (an alias of something the variant does not define) still
# reads as its own name and fails the comparison below.
execute_process(COMMAND ${GGML_NM} -gUj ${OBJECT} OUTPUT_VARIABLE globals COMMAND_ERROR_IS_FATAL ANY)
string(STRIP "${globals}" globals)
string(REPLACE "\n" ";" names "${globals}")
list(SORT names)
file(STRINGS ${EXPECTED} expected)
list(SORT expected)
if (NOT names STREQUAL expected)
    set(unexpected ${names})
    list(REMOVE_ITEM unexpected ${expected})
    set(missing ${expected})
    list(REMOVE_ITEM missing ${names})
    message(FATAL_ERROR "ggml-cpu variant ${TAG}: unexpected globals [${unexpected}], missing [${missing}]")
endif()

execute_process(COMMAND ${GGML_OTOOL} -l ${OBJECT} OUTPUT_VARIABLE load_commands COMMAND_ERROR_IS_FATAL ANY)
if (load_commands MATCHES "sectname __mod_init_func" OR load_commands MATCHES "sectname __init_offsets")
    message(FATAL_ERROR "ggml-cpu variant ${TAG} has a static initializer; it would run before the selector chooses a variant")
endif()
