# fork (CambrianTech): proves a partial-linked ggml-cpu variant is safe to link beside the others.
# Run by static-variants.cmake after ld -r, as: cmake -DOBJECT=<variant.o> -DTAG=<tag> -P <this>.
#
# 1. It defines exactly two global symbols, its register and its score: anything else would
#    collide with, or be silently shared by, another variant.
# 2. It holds no static initializer: an initializer runs at program load, before the selector,
#    and code built for AVX2 there would fault on a CPU without it.

find_program(GGML_NM nm REQUIRED)
find_program(GGML_OTOOL otool REQUIRED)

execute_process(COMMAND ${GGML_NM} -gU ${OBJECT}
                OUTPUT_VARIABLE globals RESULT_VARIABLE rc COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL "[^ \n]+\n" lines "${globals}")
set(names "")
foreach (line IN LISTS lines)
    string(STRIP "${line}" name)
    list(APPEND names ${name})
endforeach()
list(SORT names)
set(expected _ggml_backend_cpu_reg_${TAG} _ggml_backend_cpu_score_${TAG})
list(SORT expected)
if (NOT names STREQUAL expected)
    message(FATAL_ERROR "ggml-cpu variant ${TAG} exports [${names}], expected exactly [${expected}]")
endif()

execute_process(COMMAND ${GGML_OTOOL} -l ${OBJECT}
                OUTPUT_VARIABLE load_commands COMMAND_ERROR_IS_FATAL ANY)
if (load_commands MATCHES "sectname __mod_init_func" OR load_commands MATCHES "sectname __init_offsets")
    message(FATAL_ERROR "ggml-cpu variant ${TAG} has a static initializer; it would run before the selector chooses a variant")
endif()
