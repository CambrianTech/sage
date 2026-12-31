# Model-free (UNIFIED-PAGING MindStorage slice 1): does the node's GPU read pages remapped under a live buffer made over
# host memory? `follows`, `stale` or `unsupported`; a switch between minds is zero bytes only where it follows.
# Model-free (paged tensors, docs/continuum/ENHANCEMENTS.md): rows gathered through a page table whose page lives in
# another buffer, byte-identical, and a swap is one entry
# Model-free and Metal-free: the residency counts under the test's own clock (a request stuck inside the kernel is
# counted with its age whatever returns after it; the keep-alive's count follows its list)
add_executable(test-metal-residency-counts test-metal-residency-counts.cpp
               ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal/ggml-metal-residency-counts.cpp)
target_include_directories(test-metal-residency-counts PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-metal-residency-counts PRIVATE cxx_std_17)
add_test(NAME test-metal-residency-counts COMMAND test-metal-residency-counts)
set_tests_properties(test-metal-residency-counts PROPERTIES LABELS "main")

# A donor's physical runs land at independent lesson offsets, with no writes to gaps.
add_executable(test-persona-runs test-persona-runs.cpp ${PROJECT_SOURCE_DIR}/src/llama-persona-rows.cpp)
target_compile_features(test-persona-runs PRIVATE cxx_std_17)
target_include_directories(test-persona-runs PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-persona-runs PRIVATE ggml)
add_test(NAME test-persona-runs COMMAND test-persona-runs)
set_tests_properties(test-persona-runs PROPERTIES LABELS "main")

add_executable(test-paged-tensor test-paged-tensor.cpp)
target_link_libraries(test-paged-tensor PRIVATE ggml)
add_test(NAME test-paged-tensor COMMAND test-paged-tensor)
set_tests_properties(test-paged-tensor PROPERTIES LABELS "main")

add_executable(test-backend-remap test-backend-remap.cpp)
target_link_libraries(test-backend-remap PRIVATE ggml)
add_test(NAME test-backend-remap COMMAND test-backend-remap)
set_tests_properties(test-backend-remap PROPERTIES LABELS "main")

# Model-free scheduling validator: compile the same traversal used by server-context.
# Model-free: placed checkpoints keep her head through a full store (CONTINUUM-ENGINE 4.7.3, llama.cpp#121).
add_executable(test-server-checkpoint-policy test-server-checkpoint-policy.cpp)
target_compile_features(test-server-checkpoint-policy PRIVATE cxx_std_17)
add_test(NAME test-server-checkpoint-policy COMMAND test-server-checkpoint-policy)
set_tests_properties(test-server-checkpoint-policy PROPERTIES LABELS "main")

add_executable(test-server-media-range test-server-media-range.cpp)
target_compile_features(test-server-media-range PRIVATE cxx_std_17)
add_test(NAME test-server-media-range COMMAND test-server-media-range)
set_tests_properties(test-server-media-range PROPERTIES LABELS "main")

add_executable(test-server-prefill test-server-prefill.cpp)
target_compile_features(test-server-prefill PRIVATE cxx_std_17)
add_test(NAME test-server-prefill COMMAND test-server-prefill)
set_tests_properties(test-server-prefill PROPERTIES LABELS "main")

# Model-free scheduling validator: which slot's adapter set holds the next batch.
add_executable(test-server-adapter-turn test-server-adapter-turn.cpp)
target_compile_features(test-server-adapter-turn PRIVATE cxx_std_17)
add_test(NAME test-server-adapter-turn COMMAND test-server-adapter-turn)
set_tests_properties(test-server-adapter-turn PROPERTIES LABELS "main")

# Model-free validator: whether a saved page's KV belongs to the loaded adapters.
add_executable(test-server-page-adapters test-server-page-adapters.cpp)
target_compile_features(test-server-page-adapters PRIVATE cxx_std_17)
add_test(NAME test-server-page-adapters COMMAND test-server-page-adapters)
set_tests_properties(test-server-page-adapters PROPERTIES LABELS "main")

# Model-free validator: KV page file IO off the task loop (a worker pool, one switch per file at a time).
add_executable(test-server-page-io test-server-page-io.cpp)
target_compile_features(test-server-page-io PRIVATE cxx_std_17)
find_package(Threads REQUIRED)
target_link_libraries(test-server-page-io PRIVATE Threads::Threads)
add_test(NAME test-server-page-io COMMAND test-server-page-io)
set_tests_properties(test-server-page-io PROPERTIES LABELS "main")

# Model-free learning-budget validator: the ledger every learning step debits.
add_executable(test-server-learn-ledger test-server-learn-ledger.cpp)
target_compile_features(test-server-learn-ledger PRIVATE cxx_std_17)
add_test(NAME test-server-learn-ledger COMMAND test-server-learn-ledger)
set_tests_properties(test-server-learn-ledger PROPERTIES LABELS "main")

llama_build_and_test(test-server-view-end.cpp)

# llama_kv_cells' derived indices held natively answer exactly as the node containers they replace (CONTINUUM-ENGINE 4.14)
llama_build_and_test(test-kv-cell-index.cpp)
# a persona's token history appends only a request's new ids, in one validated transaction (CONTINUUM-ENGINE 4.14)
llama_build_and_test(test-persona-tokens.cpp)

# GGML_TENSOR_FLAG_GRAD: a leaf whose gradient the backward computes, never optimized (the walk reads the cached prefix K/V gradient)
llama_build_and_test(test-grad-leaf.cpp)

# ggml-opt with per-step graphs (the llama training path) starts each optimizer period from zero accumulators
llama_build_and_test(test-opt-dynamic-accum.cpp)
llama_build_and_test(test-sched-measure.cpp)
# The CUDA frame test requires a real device. Build explicitly on GPU nodes.
if (GGML_CUDA AND TARGET ggml-cuda)
    find_package(CUDAToolkit REQUIRED)
    add_executable(test-cuda-frame-target EXCLUDE_FROM_ALL test-cuda-frame-target.cpp)
    target_link_libraries(test-cuda-frame-target PRIVATE ggml-cuda ggml-base CUDA::cudart)
endif()
# Its Metal twin needs only the Mac's own device: no model, no camera.
if (GGML_METAL AND TARGET ggml-metal)
    set_source_files_properties(test-metal-frame-target.mm PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-xobjective-c++")
    add_executable(test-metal-frame-target test-metal-frame-target.mm)
    target_compile_features(test-metal-frame-target PRIVATE cxx_std_17)
    target_link_libraries(test-metal-frame-target PRIVATE ggml "-framework Metal" "-framework Foundation")
    add_test(NAME test-metal-frame-target COMMAND test-metal-frame-target)
    set_tests_properties(test-metal-frame-target PROPERTIES LABELS "main")
endif()
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_build_and_test(test-walk-plan.cpp)
    llama_build_and_test(test-walk-recurrent.cpp)
    target_include_directories(test-walk-recurrent PRIVATE ${PROJECT_SOURCE_DIR}/src) # it builds llama_model_qwen4exp from src/models
    # the exact walk trains on the window's whole gradient whatever the chunking: run on a pure-attention AND a
    # hybrid model (-m), on a GPU backend as well as the CPU (a hybrid passed on the CPU while Metal tore its state)
    llama_build(test-walk-exact.cpp)
    # a lesson priced and stepped as it is served, on a Qwen4 of eight layers, four attending: what adds up across
    # layers shows in no generated model of two (the M5, 2026-12-25: every layer's intermediates kept, 82.4 GB asked)
    set(DEEP_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-deep")
    file(MAKE_DIRECTORY "${DEEP_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-deep-model LABEL main ARGS -a qwen4exp -l 8 -o "${DEEP_MODEL_DIR}")
    set_tests_properties(test-generate-deep-model PROPERTIES FIXTURES_SETUP generate-deep-model)
    llama_test(test-walk-exact NAME test-walk-exact-served LABEL main ARGS -m "${DEEP_MODEL_DIR}/qwen4exp-moe.gguf" -ngl 99)
    set_tests_properties(test-walk-exact-served PROPERTIES FIXTURES_REQUIRED generate-deep-model
        ENVIRONMENT "WALK_SERVED_COST=1024,128,128/8192,512,512/8192,512,64")
    llama_build(test-graph-slots.cpp)
    # one decode serves minds wearing different adapters, each on her own rows (src/llama-adapter-seq.h): -m a model
    llama_build(test-seq-adapters.cpp)
    llama_build(test-output-ring.cpp)
    # one mind's decode step on the Core's own context (whole window, her storage mapped): -m a model
    llama_build(test-core-step.cpp)
    # one compute serves a step's minds wherever their streams are (src/llama-kv-cache-step-view.cpp): on the generated
    # hybrid, whose recurrent cells a step gathers (the mind outside the step whose cell it moves)
    llama_build(test-step-view.cpp)
    llama_test(
        test-step-view
        NAME test-step-view-hybrid
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35moe-moe.gguf"
    )
    set_tests_properties(test-step-view-hybrid PROPERTIES FIXTURES_REQUIRED generate-models)
    # and on the generated Qwen4 (attention + indexer + recurrent): the indexer's cache is viewed at its attention's slots
    llama_test(
        test-step-view
        NAME test-step-view-indexer
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen4exp-moe.gguf"
    )
    set_tests_properties(test-step-view-indexer PROPERTIES FIXTURES_REQUIRED generate-models)
    # and where no backend reads page tables (the CPU): no view, so a step splits into runs of neighbouring streams
    llama_test(
        test-step-view
        NAME test-step-view-copying
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen4exp-moe.gguf" -ngl 0 --device none
    )
    set_tests_properties(test-step-view-copying PROPERTIES FIXTURES_REQUIRED generate-models)
    llama_build_and_test(test-server-tokens-range.cpp)
    target_include_directories(test-server-tokens-range PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-tokens-range PRIVATE server-context)
    # the attention backward through a row list equals it over those rows gathered (sage card 84822e51), CPU reference
    llama_build_and_test(test-fa-back-rows.cpp)
    # a persona's state moved raw between the memory and host memory is byte-identical, and a refused move changes
    # nothing (CONTINUUM-ENGINE 4.14): on a plain KV model, on the generated hybrid (qwen35moe: attention + recurrent),
    # and on the hybrid with the rollback groups serving's draft-mtp configuration creates
    llama_build(test-persona-blocks.cpp)
    # minds as sequences of one unified KV pool, read through per-sequence row lists, against a stream each
    # (card f3f7b030): byte-identical logits, nothing moved between minds, the graph reused across their steps
    llama_build(test-persona-pool.cpp)
    llama_test(
        test-persona-pool
        NAME test-persona-pool-hybrid
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35moe-moe.gguf"
    )
    set_tests_properties(test-persona-pool-hybrid PROPERTIES FIXTURES_REQUIRED generate-models)
    # what a pool mind's step costs against her own stream as her context deepens (a timing validator, run by hand
    # with -m a model and -c a depth: no model the build generates is deep enough to tell)
    llama_build(test-persona-pool-depth.cpp)
    llama_build(test-persona-pool-reserve.cpp)
    # two minds of the pool hold a common head once (S5): taken by reference, her tail and steps equal prefilling it
    # herself, and the donor's page-out leaves the head for her
    llama_build(test-persona-pool-shared.cpp)
    llama_test(
        test-persona-pool-shared
        NAME test-persona-pool-shared-hybrid
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35moe-moe.gguf"
    )
    set_tests_properties(test-persona-pool-shared-hybrid PROPERTIES FIXTURES_REQUIRED generate-models)
    llama_test(
        test-persona-blocks
        NAME test-persona-blocks-hybrid
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35moe-moe.gguf"
    )
    set_tests_properties(test-persona-blocks-hybrid PROPERTIES FIXTURES_REQUIRED generate-models)
    # independent embedding windows without persistent KV give the cached path's vectors (by hand on a node's own model
    # and device: -m a Qwen3 embedding model, -ngl 99)
    llama_build(test-embed-independent.cpp)
    llama_test(
        test-embed-independent
        NAME test-embed-independent-qwen3
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen3-dense.gguf"
    )
    set_tests_properties(test-embed-independent-qwen3 PROPERTIES FIXTURES_REQUIRED generate-models)
    # a mind saved in a wide window, restored into a narrow one over the same storage, and back: her planes stay where the
    # wide window put them, so her next tokens equal a control's (llama_persona_file_storage)
    llama_build(test-persona-pitch.cpp)
    llama_test(
        test-persona-pitch
        NAME test-persona-pitch-hybrid
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35moe-moe.gguf"
    )
    set_tests_properties(test-persona-pitch-hybrid PROPERTIES FIXTURES_REQUIRED generate-models)
    llama_test(
        test-persona-pitch
        NAME test-persona-pitch-indexer
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen4exp-moe.gguf"
    )
    set_tests_properties(test-persona-pitch-indexer PROPERTIES FIXTURES_REQUIRED generate-models)
    # Two indexed layers exercise the physical stride between their planes.
    llama_test(test-persona-pitch NAME test-persona-pitch-indexer-deep LABEL main ARGS -m "${DEEP_MODEL_DIR}/qwen4exp-moe.gguf")
    set_tests_properties(test-persona-pitch-indexer-deep PROPERTIES FIXTURES_REQUIRED generate-deep-model)
    # the Core's one stream over a window of three pages (page rows are gcd(window, 65536), so 256): a 300-token mind
    # reaches two of them and never the third, so residency is proven a page at a time
    llama_test(
        test-persona-blocks
        NAME test-persona-blocks-core-pages
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35moe-moe.gguf" --test-core 300 --core-window 768
    )
    set_tests_properties(test-persona-blocks-core-pages PROPERTIES FIXTURES_REQUIRED generate-models)
    llama_test(
        test-persona-blocks
        NAME test-persona-blocks-rollback
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35moe-moe.gguf" --test-rs-seq 4
    )
    set_tests_properties(test-persona-blocks-rollback PROPERTIES FIXTURES_REQUIRED generate-models)
    # a memory with an indexer and a PLE history (qwen4exp): her indexer keys, her cells' tokens and her PLE rows move
    # with her, plain and under GDN replay
    llama_test(
        test-persona-blocks
        NAME test-persona-blocks-indexer
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen4exp-moe.gguf"
    )
    set_tests_properties(test-persona-blocks-indexer PROPERTIES FIXTURES_REQUIRED generate-models)
    llama_test(
        test-persona-blocks
        NAME test-persona-blocks-indexer-rollback
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen4exp-moe.gguf" --test-rs-seq 4
    )
    set_tests_properties(test-persona-blocks-indexer-rollback PROPERTIES FIXTURES_REQUIRED generate-models)
    # embedding rows on the device (src/llama-device-rows.h) decode bit-identically to the same rows from the host, and
    # are freed only once every context that read them let go: on both hybrids the node serves
    llama_build(test-device-rows.cpp)
    foreach(arch qwen35moe qwen4exp)
        llama_test(test-device-rows NAME test-device-rows-${arch} LABEL main ARGS "${MODEL_DIR}/${arch}-moe.gguf")
        set_tests_properties(test-device-rows-${arch} PROPERTIES FIXTURES_REQUIRED generate-models)
    endforeach()
    # an image encoded into device rows is the host path's image, bit for bit; it needs a real projector, so it is run by
    # hand on the node's own (the usage is at the top of the file)
    llama_build(test-mtmd-rows.cpp LINK mtmd)
    # the Core's switch on a memory that pools indexer keys (qwen4exp): her pool layout leaves and returns with her, so a
    # bind regroups nothing, and an edit she left pending is still pending when she returns. 301 cells: her last pool is
    # partial before the cut and after it (301 passes as 300, 302 and 303 did, M5 2026-12-21)
    llama_test(
        test-persona-blocks
        NAME test-persona-blocks-indexer-core
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen4exp-moe.gguf" --test-core 301
    )
    set_tests_properties(test-persona-blocks-indexer-core PROPERTIES FIXTURES_REQUIRED generate-models)

endif()
# the tiled FLASH_ATTN_EXT backward gives plain attention's gradients on every backend (no model needed)
llama_build_and_test(test-flash-attn-back.cpp)
llama_build_and_test(test-moe-gather.cpp)
llama_build_and_test(test-dup-quantized.cpp)
llama_build_and_test(test-state-restore-streams.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
# every learn entry refuses by name on weights in a repacked CPU buffer, never asserts in the backward (IntelMac, 2026-11-29)
llama_build_and_test(test-learn-refuses-repacked.cpp LABEL "model" ARGS -m "${MODEL_DEST}") # needs LEARN_EXPECT_EXTRA_BUFT (server.yml)
set_tests_properties(test-learn-refuses-repacked PROPERTIES FIXTURES_REQUIRED test-download-model)
set_tests_properties(test-state-restore-streams PROPERTIES FIXTURES_REQUIRED test-download-model)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # test-persona-blocks (built above with the internal-API tests) on the downloaded plain KV model
    llama_test(test-persona-blocks LABEL "model" ARGS -m "${MODEL_DEST}")
    set_tests_properties(test-persona-blocks PROPERTIES FIXTURES_REQUIRED test-download-model)
endif()

add_executable(test-moe-residency test-moe-residency.cpp)
target_compile_features(test-moe-residency PRIVATE cxx_std_17)
target_include_directories(test-moe-residency PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/include)
add_test(NAME test-moe-residency COMMAND test-moe-residency)

# Only the fence is a test double. No model or GPU needed.
add_executable(test-frame-permit test-frame-permit.cpp ${PROJECT_SOURCE_DIR}/tools/mtmd/mtmd-frame.cpp)
target_compile_features(test-frame-permit PRIVATE cxx_std_17)
target_include_directories(test-frame-permit PRIVATE
    ${PROJECT_SOURCE_DIR}/tools/mtmd ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(test-frame-permit PRIVATE Threads::Threads)
add_test(NAME test-frame-permit COMMAND test-frame-permit)

# Needs a model that streams audio input, so it is built and not registered: a listener's S16 sound, taken part by part,
# gives the rows of the whole clip.
llama_build(test-audio-stream-rows.cpp LINK mtmd)
