// Continuum fork (CONTINUUM-ENGINE 4.16, "restore is the norm"): a persona's saved blocks on disk and back, so a restart
// demotes her instead of dropping her. The file holds what a move already copies (her K/V rows per layer, her occupied
// cells, her recurrent rows) plus who she is and the memory layout they were taken from. Nothing is re-serialized or
// recomputed: rows are written and read as bytes.
//
// A write goes to `<path>.tmp` and is renamed into place, so a crash mid-write never leaves a torn file that reads as
// hers; the rename replaces an existing file on every platform (POSIX rename, Windows MoveFileEx). A read checks every
// layer length against the geometry her preparation recorded before it allocates, fills temporaries, and commits them to
// her blocks only when every check passed (owner, epoch, both layout
// fingerprints, layer and cell counts, a complete read), so a refused read leaves her as she was.

#include "llama.h"
#include "llama-persona.h"
#include "llama-memory.h"
#include "llama-memory-recurrent.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <new>
#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif
#include "llama-persona-publication.h"
#include <string>
#include <vector>

namespace {

constexpr uint32_t MAGIC   = 0x31425043; // "CPB1"
// 5: each cell of hers carries its token (ext.tok: n-gram input embeddings, the PLE of qwen4exp, recover the tokens before
// a ubatch from it; a cell restored without it hashed the wrong predecessors, max|diff| 0.0104 on the generated qwen4exp),
// and her indexer stream follows her recurrent record (llama_memory_hybrid_idx): its rows-layout, row count, K and V rows and
// cell table, shaped as her attention's; a memory without an indexer writes an empty one. Formats before 5 are read only
// for a memory without an indexer.
// 4: her recurrent record carries her cell's pending replay count and rollback bound (rs_pend, rs_max), and her rows are
// one list, every entry of the recurrent memory's persona_tensors() (r, s, p, spk, spv, spgb per layer), so nothing of
// hers stays in a cell. Formats 1-3 are read once as the migration of the minds they hold (read_recurrent).
// 3: her lived routing after her recurrent rows (llama-routing-rows.h), so a lesson after a restart replays what she lived.
// 2: the stop's generation, and where her attention rows are (in her attached storage, or in this record); read as a
// record with no routing, which it holds none of: the one migration of minds a format-2 stop preserved.
// 1 is read as a record holding her rows with no generation and no routing.
constexpr uint32_t VERSION = 5;
// her routing's ids per position and layer at most: one per expert a row uses, and no model past 256 experts routes
constexpr uint32_t MAX_USED = 256;
constexpr uint8_t ROWS_IN_RECORD  = 0;
constexpr uint8_t ROWS_IN_STORAGE = 1;
// one occupied cell on disk: index (u32), position, 2D extension x and y (i32 each), its token (format 5 on), whether her
// sequence holds it (u8)
constexpr size_t cell_bytes(uint32_t format) {
    return format >= 5 ? 4 + 4 + 4 + 4 + 4 + 1 : 4 + 4 + 4 + 4 + 1;
}

struct writer {
    std::FILE * f;
    bool ok = true;
    int  os_error = 0; // the OS's error at the first short write
    // `n` bytes at `p` in one write, once nothing before failed
    void out(const void * p, size_t n) {
        if (ok && n > 0 && std::fwrite(p, 1, n, f) != n) {
            ok = false;
            os_error = errno;
        }
    }
    template <typename T> void put(const T & v) { out(&v, sizeof(T)); }
    // bytes already laid out, in one write
    void raw(const std::vector<uint8_t> & b) { out(b.data(), b.size()); }
    template <typename R> void bytes(const R & b) {
        put<uint64_t>(b.size());
        out(b.data(), b.size());
    }
    // her rows straight from her own storage (the Core's pointer move): each layer one device-to-host transfer of
    // exactly her rows into one reused buffer, then one write. The same format as rows(), so either reader takes it.
    // The buffer is the device's pinned host memory where it has one (CUDA): the DMA lands where the write reads, with
    // no driver bounce copy through pageable memory. A device without one (CPU, Metal's shared memory) has no faster
    // host memory to offer, so the buffer is ordinary memory.
    void rows_of(const std::vector<ggml_tensor *> & layers, const std::vector<size_t> & row, uint32_t n_rows) {
        put<uint32_t>((uint32_t) layers.size());
        size_t largest = 0;
        ggml_backend_buffer_type_t pinned = nullptr;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (layers[i] != nullptr) {
                largest = std::max(largest, row[i] * n_rows);
                const ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(layers[i]->buffer));
                pinned = pinned ? pinned : (dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr);
            }
        }
        ggml_backend_buffer_ptr held(pinned && largest > 0 ? ggml_backend_buft_alloc_buffer(pinned, largest) : nullptr);
        std::vector<uint8_t> ordinary(held ? 0 : largest);
        uint8_t * staging = held ? static_cast<uint8_t *>(ggml_backend_buffer_get_base(held.get())) : ordinary.data();
        for (size_t i = 0; i < layers.size() && ok; ++i) {
            const size_t n = layers[i] ? row[i] * n_rows : 0;
            put<uint64_t>(n);
            if (n > 0) {
                ggml_backend_tensor_get(layers[i], staging, 0, n);
                out(staging, n);
            }
        }
    }
    template <typename R> void rows(const std::vector<R> & layers) {
        put<uint32_t>((uint32_t) layers.size());
        for (const auto & layer : layers) {
            bytes(layer);
        }
    }
};

struct reader {
    // A child launched during a restore must not extend the read lease
    // beyond fclose and prevent a later checkpoint from replacing the file.
    static std::FILE * open(const char * path) {
#ifdef _WIN32
        return std::fopen(path, "rbN");
#else
        return std::fopen(path, "rb");
#endif
    }
    std::FILE * f;
    bool ok = true;
    // the OS's error behind a short read; 0 when the file simply ended (a truncated file)
    int os_error() const { return std::ferror(f) ? errno : 0; }
    template <typename T> T get() {
        T v{};
        ok = ok && std::fread(&v, sizeof(T), 1, f) == 1;
        return v;
    }
    // whether the file ends exactly here: nothing follows what was read
    bool ended() { return ok && std::fgetc(f) == EOF && !std::ferror(f); }
    // exactly `n` bytes in one read (`n` from this memory's own bounds, never a length the file claims)
    bool raw(std::vector<uint8_t> & out, size_t n) {
        out.resize(n);
        ok = ok && (n == 0 || std::fread(out.data(), 1, n, f) == n);
        return ok;
    }
    // one layer's bytes, refused unless the file says exactly `expect` (from this memory's geometry): no buffer is ever
    // sized from a length the file claims, so a truncated or foreign file allocates nothing (Codex on #155)
    template <typename R> bool bytes(R & out, size_t expect) {
        const uint64_t n = get<uint64_t>();
        if (!ok || n != expect) {
            return false;
        }
        out.resize(n);
        ok = n == 0 || std::fread(out.data(), 1, n, f) == n;
        return ok;
    }
    // Every layer checked and passed over, none read: where each layer's bytes begin, for rows that land in her
    // storage. They are read at the commit, one layer at a time through one buffer (land_rows), so a restore's host
    // memory is her largest layer and never her whole KV (sage card c66e4b1d: a 7.87 GB mind's restore held all of it
    // in host vectors before uploading any). A file cut short inside these rows fails the reads that follow them, so
    // it is still refused before anything of hers changes.
    bool skip_rows(std::vector<std::fpos_t> & at, const std::vector<size_t> & expect) {
        const uint32_t n = get<uint32_t>();
        if (!ok || n != expect.size()) {
            return false;
        }
        at.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            if (get<uint64_t>() != expect[i] || !ok) {
                return false;
            }
            ok = std::fgetpos(f, &at[i]) == 0;
            for (size_t left = expect[i]; ok && left > 0;) {
                const long step = (long) std::min<size_t>(left, 1u << 30); // a long is 32 bits on Windows
                ok = std::fseek(f, step, SEEK_CUR) == 0;
                left -= (size_t) step;
            }
            if (!ok) {
                return false;
            }
        }
        return true;
    }
    // The layers skip_rows passed over, into her storage tensors: one read and one host-to-device transfer a layer,
    // through one buffer (the device's pinned host memory where it has one, as the write side's rows_of).
    bool land_rows(const std::vector<std::fpos_t> & at, const std::vector<size_t> & bytes, const std::vector<ggml_tensor *> & to) {
        size_t largest = 0;
        ggml_backend_buffer_type_t pinned = nullptr;
        for (size_t i = 0; i < at.size() && i < to.size(); ++i) {
            if (to[i] != nullptr && bytes[i] > 0) {
                largest = std::max(largest, bytes[i]);
                const ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(to[i]->buffer));
                pinned = pinned ? pinned : (dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr);
            }
        }
        ggml_backend_buffer_ptr held(pinned && largest > 0 ? ggml_backend_buft_alloc_buffer(pinned, largest) : nullptr);
        std::vector<uint8_t> ordinary(held ? 0 : largest);
        uint8_t * staging = held ? static_cast<uint8_t *>(ggml_backend_buffer_get_base(held.get())) : ordinary.data();
        for (size_t i = 0; i < at.size() && i < to.size() && ok; ++i) {
            if (to[i] == nullptr || bytes[i] == 0) {
                continue;
            }
            ok = std::fsetpos(f, &at[i]) == 0 && std::fread(staging, 1, bytes[i], f) == bytes[i];
            if (ok) {
                ggml_backend_tensor_set(to[i], staging, 0, bytes[i]);
            }
        }
        return ok;
    }
    // every layer, each the length `expect` names; a file with another layer count is not this memory's
    template <typename R> bool rows(std::vector<R> & out, const std::vector<size_t> & expect) {
        const uint32_t n = get<uint32_t>();
        if (!ok || n != expect.size()) {
            return false;
        }
        out.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            if (!bytes(out[i], expect[i])) {
                return false;
            }
        }
        return ok;
    }
};

// Her file call failed at `step` with the OS's `os_error`: kept for llama_persona_last_io_failure, returned as io_error.
int32_t io_failed(const llama_persona_blocks & b, llama_persona_io_step step, int32_t os_error) {
    b.io_failed = { step, os_error };
    return (int32_t) llama_persona_move::io_error;
}

// A finished write: flushed, closed and moved over `path`, or the step that failed (its tmp removed).
int32_t finish_write(const llama_persona_blocks & b, writer & w, const llama_persona_publication & publication, const std::string & tmp, const char * path) {
    llama_persona_io_receipt failed { LLAMA_PERSONA_IO_NONE, 0 };
    if (!w.ok) {
        failed = { LLAMA_PERSONA_IO_WRITE, w.os_error };
    } else if (std::fflush(w.f) != 0) {
        failed = { LLAMA_PERSONA_IO_FLUSH, errno };
    }
    const bool closed = std::fclose(w.f) == 0;
    if (failed.step == LLAMA_PERSONA_IO_NONE && !closed) {
        failed = { LLAMA_PERSONA_IO_CLOSE, errno };
    }
    if (failed.step == LLAMA_PERSONA_IO_NONE) {
        if (const int32_t os = publication.replace(tmp.c_str(), path); os != 0) {
            failed = { LLAMA_PERSONA_IO_REPLACE, os };
        }
    }
    if (failed.step != LLAMA_PERSONA_IO_NONE) {
        std::remove(tmp.c_str());
        return io_failed(b, (llama_persona_io_step) failed.step, failed.os_error);
    }
    return (int32_t) llama_persona_move::done;
}

constexpr size_t PARTS = llama_memory_recurrent::persona_parts;

// her cells of one stream: the count, how many she occupies, then one packed table (index, position, 2D extension,
// whether her sequence holds it), written in one transfer: at 30k cells a write per field cost milliseconds of a stop
void write_cells(writer & w, const llama_kv_cells & cells, llama_seq_id seq, std::optional<llama_persona_view::plane_pitch> pitch = std::nullopt) {
    const uint32_t n_cells = cells.size();
    // Republish the physical capacity even after restoring into a smaller stream.
    w.put<uint32_t>(pitch ? pitch->rows : n_cells);
    uint32_t occupied = 0;
    for (uint32_t i = 0; i < n_cells; ++i) {
        occupied += cells.is_empty(i) ? 0 : 1;
    }
    w.put<uint32_t>(occupied);
    std::vector<uint8_t> table(size_t(occupied) * cell_bytes(VERSION));
    uint8_t * at = table.data();
    for (uint32_t i = 0; i < n_cells; ++i) {
        if (cells.is_empty(i)) {
            continue;
        }
        const auto & ext = cells.ext_get(i);
        const llama_pos pos = cells.pos_get(i);
        const uint8_t hers = seq >= 0 && cells.seq_has(i, seq) ? 1 : 0;
        std::memcpy(at, &i, 4);
        std::memcpy(at + 4, &pos, 4);
        std::memcpy(at + 8, &ext.x, 4);
        std::memcpy(at + 12, &ext.y, 4);
        std::memcpy(at + 16, &ext.tok, 4);
        at[20] = hers;
        at += cell_bytes(VERSION);
    }
    w.raw(table);
}

enum class cells_read { done, mismatch, io };

// her cells of one stream into `out`, a fresh stream-sized object, only once every index fits this stream; the table is
// sized from `occupied` only once it is known to fit
cells_read read_cells(reader & r, uint32_t format, uint32_t stream_cells, llama_seq_id seq, llama_kv_cells & out, std::optional<llama_persona_view::plane_pitch> pitch = std::nullopt, uint32_t * capacity = nullptr) {
    const size_t row = cell_bytes(format);
    const uint32_t n_cells = r.get<uint32_t>();
    const uint32_t occupied = r.get<uint32_t>();
    if (!r.ok) {
        return cells_read::io;
    }
    if (capacity) { *capacity = n_cells; }
    if ((pitch && n_cells != pitch->rows) || occupied > n_cells || occupied > stream_cells) {
        return cells_read::mismatch;
    }
    std::vector<uint8_t> table;
    if (!r.raw(table, size_t(occupied) * row)) {
        return cells_read::io;
    }
    out.resize(stream_cells);
    const uint8_t * at = table.data();
    for (uint32_t k = 0; k < occupied; ++k, at += row) {
        uint32_t i;
        llama_pos pos;
        llama_kv_cell_ext ext;
        std::memcpy(&i, at, 4);
        std::memcpy(&pos, at + 4, 4);
        std::memcpy(&ext.x, at + 8, 4);
        std::memcpy(&ext.y, at + 12, 4);
        if (format >= 5) {
            std::memcpy(&ext.tok, at + 16, 4); // before 5 her cells held no token: read as none (LLAMA_TOKEN_NULL)
        }
        if (i >= stream_cells || i >= n_cells || pos < 0 || !out.is_empty(i)) {
            return cells_read::mismatch;
        }
        out.pos_set(i, pos);
        out.ext_set(i, ext);
        if (at[row - 1] != 0) {
            out.seq_add(i, seq);
        }
    }
    return cells_read::done;
}

// the bytes of each layer's rows: `row` bytes times `n_rows`
std::vector<size_t> times(const std::vector<size_t> & row, uint32_t n_rows) {
    std::vector<size_t> out(row.size());
    for (size_t i = 0; i < row.size(); ++i) {
        out[i] = row[i] * n_rows;
    }
    return out;
}

// her recurrent record after has_state, pos and rs_idx: her cell's pending replay count and rollback bound, then her rows
// (every entry of the memory's persona_tensors(), each `expect` long from this memory's geometry, or 0 without state).
// `format` < 4 is the one migration of a mind written before the pending rows travelled (record 1-3, checkpoint 1): it
// holds r then s per layer and no pending count, so it is read only for a memory with no other part (its fingerprint
// names none), and her next stop writes her in the current format.
bool read_recurrent(reader & r, uint32_t format, bool has_state, const std::vector<size_t> & geometry,
                    std::vector<llama_persona_rows> & rows, uint32_t & rs_pend, uint32_t & rs_max) {
    std::vector<size_t> expect = geometry;
    if (!has_state) {
        std::fill(expect.begin(), expect.end(), 0);
    }
    if (format >= 4) {
        rs_pend = r.get<uint32_t>();
        rs_max  = r.get<uint32_t>();
        return r.ok && r.rows(rows, expect);
    }
    rs_pend = 0;
    rs_max  = 0;
    const size_t n_layers = expect.size() / PARTS;
    std::vector<size_t> r_bytes(n_layers), s_bytes(n_layers);
    for (size_t il = 0; il < n_layers; ++il) {
        for (size_t part = 2; part < PARTS; ++part) {
            if (geometry[il * PARTS + part] != 0) {
                return false;
            }
        }
        r_bytes[il] = expect[il * PARTS + 0];
        s_bytes[il] = expect[il * PARTS + 1];
    }
    std::vector<llama_persona_rows> rs_r, rs_s;
    if (!r.rows(rs_r, r_bytes) || !r.rows(rs_s, s_bytes)) {
        return false;
    }
    rows.clear();
    rows.resize(expect.size());
    for (size_t il = 0; il < n_layers; ++il) {
        rows[il * PARTS + 0].swap(rs_r[il]);
        rows[il * PARTS + 1].swap(rs_s[il]);
    }
    return true;
}

struct closes {
    std::FILE * f;
    ~closes() { if (f) { std::fclose(f); } }
};

} // namespace

int32_t llama_persona_write_file(const llama_persona * persona, const char * path, uint64_t generation) {
    const auto & b = persona->blocks;
    b.pending.settle(); // her rows are read below: her queued copies land first
    if (!b.owned) {
        return (int32_t) llama_persona_move::file_mismatch; // never saved: these blocks hold nothing of hers to write
    }
    if (!b.kv.storage.whole()) {
        return (int32_t) llama_persona_move::lent; // llama-kv-cache-fork.cpp: her rows are not all in her own storage (before any file is opened)
    }
    const std::string tmp = std::string(path) + ".tmp";
    b.io_failed = { LLAMA_PERSONA_IO_NONE, 0 };
    llama_persona_publication publication;
    int32_t open_error = 0;
    std::FILE * f = publication.open(tmp.c_str(), open_error);
    if (f == nullptr) {
        return io_failed(b, LLAMA_PERSONA_IO_OPEN, open_error);
    }
    writer w { f };
    w.put(MAGIC);
    w.put(VERSION);
    w.put<uint64_t>(b.owner);
    w.put<uint64_t>(b.owner_epoch);
    w.put<int32_t>(b.seq);
    w.put<uint64_t>(b.kv.rows_layout); // not the stream size: a restart's window may differ
    w.put<uint64_t>(b.rs_layout);
    w.put<uint64_t>(generation);
    // attention: where her rows are, then her occupied cells (position, 2D extension, whether her sequence holds it).
    // In attached storage they are already in the caller's file: the record names its bytes and carries none of them.
    const size_t attached = b.kv.storage.attached_bytes;
    w.put<uint8_t>(attached > 0 ? ROWS_IN_STORAGE : ROWS_IN_RECORD);
    w.put<uint64_t>(attached);
    w.put<uint32_t>(b.kv.n_rows);
    if (attached > 0) {
        // nothing: her rows are her storage
    } else if (b.kv.storage.held()) {
        w.rows_of(b.kv.storage.k, b.kv.k_row, b.kv.n_rows);
        w.rows_of(b.kv.storage.v, b.kv.v_row, b.kv.n_rows);
    } else {
        w.rows(b.kv.k);
        w.rows(b.kv.v);
    }
    write_cells(w, b.kv.cells, b.seq, b.kv.storage.pitch);
    // recurrent: her cell's record, then her rows in every snapshot group unless they are in her attached storage
    w.put<uint8_t>(b.rs.has_state ? 1 : 0);
    w.put<llama_pos>(b.rs.pos);
    w.put<uint32_t>(b.rs.rs_idx);
    w.put<uint32_t>(b.rs.rs_pend);
    w.put<uint32_t>(b.rs.rs_max);
    if (attached > 0 && b.rs.storage.held()) {
        // nothing: her recurrent rows are her storage too (slice 2c)
    } else if (b.rs.storage.held()) {
        const uint32_t whole = b.rs.has_state ? 1 : 0; // her storage tensor is her rows in every group: whole or none
        w.rows_of(b.rs.storage.own.t, b.geometry.rs_bytes, whole);
    } else {
        w.rows(b.rs.rows);
    }
    // her indexer stream (format 5), empty without one: its rows where her attention's are. In a pool her indexer
    // keys live in her storage beside her attention rows (llama-persona-storage.cpp); the writer assumed they were
    // always here and wrote none, so no Qwen4 mind's record read back (test-persona-pool, survives_a_restart)
    w.put<uint64_t>(b.idx.rows_layout);
    w.put<uint32_t>(b.idx.n_rows);
    if (attached > 0 && b.idx.storage.held()) {
        // nothing: her indexer rows are her storage
    } else if (b.idx.storage.held()) {
        w.rows_of(b.idx.storage.k, b.idx.k_row, b.idx.n_rows);
        w.rows_of(b.idx.storage.v, b.idx.v_row, b.idx.n_rows);
    } else {
        w.rows(b.idx.k);
        w.rows(b.idx.v);
    }
    write_cells(w, b.idx.cells, b.seq, b.idx.storage.pitch);
    // her lived routing: its flags (positions x layers), then ids per flag, each one transfer
    const auto & routing = persona->routing;
    const uint32_t n_used = routing.lived.empty() ? 0 : (uint32_t) (routing.ids.size() / routing.lived.size());
    w.put<uint32_t>(n_used);
    w.put<uint64_t>(routing.lived.size());
    w.raw(routing.lived);
    w.raw(routing.ids);
    return finish_write(b, w, publication, tmp, path);
}

// Expansion is a one-time move between two host mappings. Neither the live
// device stream nor the source mapping is a scratch area.
struct llama_persona_source {
    const llama_persona * destination = nullptr;
    llama_persona_blocks blocks;
    const void * base;
    size_t bytes;
    uint64_t recorded = 0;

    bool disjoint(const llama_persona_blocks & b) const {
        const auto src = reinterpret_cast<uintptr_t>(base);
        if (!src || !bytes || bytes > UINTPTR_MAX - src) { return false; }
        const auto separate = [&](const auto & buffers) {
            for (const auto & buf : buffers) {
                const auto dst = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buf.get()));
                if (!dst || (dst >= src ? dst - src < bytes : src - dst < ggml_backend_buffer_get_size(buf.get()))) {
                    return false;
                }
            }
            return true;
        };
        return separate(b.kv.storage.bufs) && separate(b.idx.storage.bufs) && separate(b.rs.storage.own.bufs);
    }
};

namespace {
struct growth_plan {
    struct run { uint32_t first, count; };
    struct plane { char * dst; const char * src; size_t stride; };
    std::vector<run> runs;
    std::vector<plane> planes;

    bool add(const std::vector<ggml_tensor *> & from, const std::vector<ggml_tensor *> & to, uint32_t rows, bool whole = false) {
        if (from.size() != to.size()) { return false; }
        for (size_t i = 0; i < from.size(); ++i) {
            const auto * a = from[i];
            auto * z = to[i];
            if (!a && !z) { continue; }
            if (!a || !z || a->type != z->type) { return false; }
            const size_t stride = whole ? ggml_nbytes(a) : a->nb[1];
            if (!stride || stride != (whole ? ggml_nbytes(z) : z->nb[1]) ||
                    rows > ggml_nbytes(a) / stride || rows > ggml_nbytes(z) / stride) { return false; }
            planes.push_back({static_cast<char *>(z->data), static_cast<const char *>(a->data), stride});
        }
        return true;
    }

    bool cache(const llama_kv_storage & from, const llama_kv_storage & to, const llama_kv_cells & cells, uint32_t rows) {
        if (cells.used_max_p1() > rows || !add(from.k, to.k, rows) || !add(from.v, to.v, rows)) { return false; }
        if (cells.get_used() == rows) {
            if (rows) { runs.push_back({0, rows}); }
            return true;
        }
        for (uint32_t end = 0; end < rows;) {
            if (cells.is_empty(end)) { ++end; continue; }
            const uint32_t first = end;
            do { ++end; } while (end < rows && !cells.is_empty(end));
            runs.push_back({first, end - first});
        }
        return true;
    }

    void apply() const {
        for (const auto & p : planes) {
            for (const auto & r : runs) {
                const size_t offset = r.first * p.stride;
                std::memcpy(p.dst + offset, p.src + offset, r.count * p.stride);
            }
        }
    }
};
} // namespace

static int32_t read_record(llama_persona * persona, const char * path, uint64_t generation,
                           llama_memory_t memory, size_t * mapping, llama_persona_storage_plan * plan = nullptr, const llama_persona_source * saved = nullptr) {
    auto & b = persona->blocks;
    b.io_failed = { LLAMA_PERSONA_IO_NONE, 0 };
    if (!b.kv.storage.never_lent()) {
        // llama-kv-cache-fork.cpp: a record lands in her storage, and a storage in a borrow has one writer: rows read
        // into a parked lender would change under the streams reading her pages, into a borrower would land in pages
        // it reads of another's, and a revoked one is only freed
        return (int32_t) llama_persona_move::lent;
    }
    std::FILE * f = reader::open(path);
    if (f == nullptr) {
        return io_failed(b, LLAMA_PERSONA_IO_OPEN, errno);
    }
    closes guard { f };
    reader r { f };
    b.file_refused = nullptr;
    // every refusal names its check (llama_persona_last_file_refusal): one status for fourteen causes cost the M5 a
    // night (2026-12-10: 56 records refused, each "file_mismatch")
    const auto refuse = [&b](const char * why) {
        b.file_refused = why;
        return (int32_t) llama_persona_move::file_mismatch;
    };
    const uint32_t magic = r.get<uint32_t>();
    const uint32_t version = r.get<uint32_t>();
    if (!r.ok || magic != MAGIC || version < 1 || version > VERSION) {
        return r.ok ? refuse("not a persona record, or a format this build does not read") : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    const uint64_t owner = r.get<uint64_t>();
    const uint64_t epoch = r.get<uint64_t>();
    const int32_t  seq   = r.get<int32_t>();
    if (!r.ok) {
        return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    // hers only: the persona and epoch her token history names (the identity every move checks)
    if (owner != persona->tokens->persona() || epoch != persona->tokens->epoch()) {
        return refuse("the record is another persona's or another epoch's");
    }
    // this memory's rows only: the row format (layers, types, widths) and the recurrent layout her prepared blocks carry;
    // the stream size may differ, and she fits when her rows and every cell she occupies are inside this stream
    if (r.get<uint64_t>() != b.kv.rows_layout || r.get<uint64_t>() != b.rs_layout || !r.ok) {
        return r.ok ? refuse("the record's row format or recurrent layout is not this memory's") : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    // format 2: this stop's record only, and where her rows are. A record whose rows are in storage binds only to attached
    // storage of exactly the bytes it names (her own file, mapped by the caller); one whose rows are here fills any storage.
    uint8_t rows_in = ROWS_IN_RECORD;
    if (saved && (persona != saved->destination || version < 2 || !b.kv.storage.held() || b.owned || b.kv.storage.pitch ||
                  b.kv.storage.viewer || b.idx.storage.viewer || b.rs.storage.viewer || b.kv.pool_most ||
                  b.idx.pool_most || !saved->disjoint(b))) {
        return refuse("growth requires fresh, disjoint, unbound stream storage");
    }
    if (version >= 2) {
        const uint64_t written_in = r.get<uint64_t>();
        rows_in = r.get<uint8_t>();
        const uint64_t storage_bytes = r.get<uint64_t>();
        if (!r.ok) {
            return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
        }
        if (written_in != generation || rows_in > ROWS_IN_STORAGE) {
            return refuse("the record is another stop's (generation), or says its rows are somewhere unknown");
        }
        if ((mapping || plan) && rows_in == ROWS_IN_STORAGE) {
            // Attached rows have no inline payload between the row count and cell table.
            const uint32_t used = r.get<uint32_t>();
            const uint32_t capacity = r.get<uint32_t>();
            if (!r.ok) {
                return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
            }
            const uint32_t limit = b.kv.pool_most ? b.kv.pool_most : b.kv.cells.size();
            if (used > limit || !storage_bytes || b.kv.storage.held()) {
                return refuse("expected fresh blocks and rows fitting the live stream");
            }
            std::optional<llama_persona_view::plane_pitch> pitch;
            const auto current = memory->persona_extents(pitch);
            auto expected = current;
            const bool grow = !b.kv.pool_most && capacity < limit;
            if (!b.kv.pool_most && (!capacity || used > capacity)) {
                return refuse("the occupied rows do not fit the saved planes");
            }
            if (grow && !plan) {
                return refuse("the saved backing cannot cover the live stream");
            }
            if (!b.kv.pool_most && capacity != limit) {
                using use = llama_persona_view::plane_pitch::use;
                pitch.emplace(capacity, grow ? use::source_only : use::writable);
                expected = memory->persona_extents(pitch);
            }
            if (!current.mapped || !expected.mapped || expected.recorded != storage_bytes) {
                return refuse("the physical plane layout disagrees with the saved extent");
            }
            if (plan) {
                *plan = {expected.mapped, grow ? current.mapped : expected.mapped, capacity, used, grow};
                return (int32_t) llama_persona_move::done;
            }
            b.kv.storage.pitch = pitch;
            *mapping = expected.mapped;
            return (int32_t) llama_persona_move::done;
        }
        if (saved) {
            if (rows_in != ROWS_IN_STORAGE || !storage_bytes) { return refuse("expected an attached record"); }
            if (storage_bytes != saved->recorded) { return refuse("the record no longer matches the source mapping"); }
        } else if (rows_in == ROWS_IN_STORAGE && (storage_bytes == 0 || storage_bytes != b.kv.storage.attached_bytes)) {
            return refuse("the record's rows are in storage of other bytes than the storage attached (none attached, or built for other rows)");
        }
    }
    if (mapping || plan) {
        return refuse("the record does not name attached storage");
    }
    const uint32_t n_rows = r.get<uint32_t>();
    if (r.ok && n_rows > (b.kv.pool_most ? b.kv.pool_most : b.kv.cells.size())) {
        return refuse("the record holds more rows than this stream or pool has cells"); // she holds more than this stream, or this pool: it never fits her
    }
    // out of a pool her cells are exactly her rows (llama_kv_stream_blocks::pool_most); of a stream, the stream's
    const uint32_t stream_cells = b.kv.pool_most ? n_rows : b.kv.cells.size();
    // every length the file may hold, from this memory's geometry (persona_prepare), before anything is read into memory
    const auto & g = b.geometry;
    const std::vector<size_t> k_bytes = times(b.kv.k_row, n_rows), v_bytes = times(b.kv.v_row, n_rows);
    std::vector<llama_persona_rows> k, v, rs_rows;
    const bool rows_here = rows_in == ROWS_IN_RECORD;
    // rows that land in her storage are checked here and read at the commit, a layer at a time (reader::skip_rows)
    const bool to_storage = rows_here && b.kv.storage.held();
    std::vector<std::fpos_t> k_at, v_at;
    if (!r.ok || (to_storage && (!r.skip_rows(k_at, k_bytes) || !r.skip_rows(v_at, v_bytes)))
              || (rows_here && !to_storage && (!r.rows(k, k_bytes) || !r.rows(v, v_bytes)))) {
        return r.ok ? refuse("the record's attention rows are not the lengths this memory's rows have") : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    // her cells, a fresh stream-sized object committed below only when every check passed
    llama_kv_cells restored;
    uint32_t capacity = 0, idx_capacity = 0;
    if (const cells_read got = read_cells(r, version, stream_cells, seq, restored, b.kv.storage.pitch, &capacity); got != cells_read::done) {
        return got == cells_read::mismatch ? refuse("a cell in the record lies outside this stream, or it names more cells than fit") : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    const bool has_state = r.get<uint8_t>() != 0;
    const llama_pos rs_pos = r.get<llama_pos>();
    const uint32_t rs_idx = r.get<uint32_t>();
    // her recurrent rows are whole when she held state and absent when she did not (persona_check_save), and here unless
    // her record says her rows are in storage and she holds recurrent storage
    const bool rs_here = rows_here || !b.rs.storage.held();
    uint32_t rs_pend = 0, rs_max = 0;
    if (version >= 4 && !rs_here) {
        rs_pend = r.get<uint32_t>();
        rs_max  = r.get<uint32_t>();
    }
    if (!r.ok || (rs_here && !read_recurrent(r, version, has_state, g.rs_bytes, rs_rows, rs_pend, rs_max))) {
        return r.ok ? refuse("the record's recurrent rows are not this memory's") : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    // her indexer stream (format 5), checked against this memory's indexer exactly as her attention is; a record before
    // format 5 is read only for a memory without one
    uint32_t idx_cells = b.idx.cells.size();
    llama_kv_cells idx_restored;
    std::vector<llama_persona_rows> idx_k, idx_v;
    uint32_t idx_rows = 0;
    std::vector<size_t> idx_k_bytes, idx_v_bytes;
    std::vector<std::fpos_t> idx_k_at, idx_v_at;
    bool idx_to_storage = false;
    if (version >= 5) {
        const uint64_t idx_layout = r.get<uint64_t>();
        idx_rows = r.get<uint32_t>();
        if (!r.ok) {
            return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
        }
        if (idx_layout != b.idx.rows_layout || idx_rows > (b.idx.pool_most ? b.idx.pool_most : idx_cells)) {
            return refuse("the record's indexer layout is not this memory's, or it holds more indexer rows than fit");
        }
        idx_cells = b.idx.pool_most ? idx_rows : idx_cells;
        // where her attention's are: in her storage already, landing there at the commit, or read here
        idx_k_bytes = times(b.idx.k_row, idx_rows);
        idx_v_bytes = times(b.idx.v_row, idx_rows);
        idx_to_storage = rows_here && b.idx.storage.held();
        const bool idx_here = rows_here && !idx_to_storage;
        if ((idx_to_storage && (!r.skip_rows(idx_k_at, idx_k_bytes) || !r.skip_rows(idx_v_at, idx_v_bytes)))
                || (idx_here && (!r.rows(idx_k, idx_k_bytes) || !r.rows(idx_v, idx_v_bytes)))
                || (!rows_here && !b.idx.storage.held() && (!r.rows(idx_k, idx_k_bytes) || !r.rows(idx_v, idx_v_bytes)))) {
            return r.ok ? refuse("the record's indexer rows are not the lengths this memory's have") : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
        }
        if (const cells_read got = read_cells(r, version, idx_cells, seq, idx_restored, b.idx.storage.pitch, &idx_capacity); got != cells_read::done) {
            return got == cells_read::mismatch ? refuse("an indexer cell in the record lies outside this stream") : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
        }
    } else if (b.idx.rows_layout != 0) {
        return refuse("the record was written before her indexer keys travelled"); // written before her indexer keys travelled: they are not in it
    } else {
        idx_restored.resize(idx_cells);
    }
    // her lived routing (format 3), bounded before anything is allocated: at most a flag per POSITION and layer. It is
    // keyed by position (llama_lived_routing::write), and she lived more positions than the rows she holds once any row
    // of hers was removed, so the bound is the positions this stream or pool gives a mind, never her rows now (bounded
    // by her rows in a pool, 6c50a2f1 was refused at three M5 restarts on 2026-12-11 while six beside her resumed),
    // and ids per flag at most MAX_USED, exactly the flags times what each row used
    llama_routing_rows routing;
    if (version >= 3) {
        const uint32_t n_used = r.get<uint32_t>();
        const uint64_t n_flags = r.get<uint64_t>();
        // every layer is an attention or a recurrent one (a hybrid has both), so their counts bound the layers routed
        const uint64_t most = (uint64_t) (b.kv.pool_most ? b.kv.pool_most : b.kv.cells.size()) * (uint64_t) (b.kv.k_row.size() + g.rs_bytes.size() / PARTS);
        if (!r.ok || n_used > MAX_USED || n_flags > most || (n_flags > 0 && n_used == 0)) {
            return r.ok ? refuse("the record's lived routing is larger than her rows allow") : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
        }
        if (!r.raw(routing.lived, (size_t) n_flags) || !r.raw(routing.ids, (size_t) n_flags * n_used)) {
            return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
        }
    }
    if (saved) {
        const auto & source = saved->blocks;
        growth_plan attention, indexer, recurrent;
        if (!capacity || capacity >= stream_cells || n_rows > capacity ||
                (b.idx.storage.held() && (idx_capacity != capacity || idx_rows > capacity))) {
            return refuse("the saved rows do not fit the narrower physical planes");
        }
        if (!source.kv.storage.pitch || source.kv.storage.pitch->rows != capacity) {
            return refuse("the saved pitch changed after preparation");
        }
        if (!attention.cache(source.kv.storage, b.kv.storage, restored, n_rows) ||
                !indexer.cache(source.idx.storage, b.idx.storage, idx_restored, idx_rows) ||
                (has_state && !recurrent.add(source.rs.storage.own.t, b.rs.storage.own.t, 1, true))) {
            return refuse("the source and destination storage planes disagree");
        }
        if (has_state) { recurrent.runs.push_back({0, 1}); }
        // Fresh destination only. Finish all checks before the first write.
        b.pending.settle();
        attention.apply();
        indexer.apply();
        recurrent.apply();
    }
    // every check passed: commit
    b.idx_layout.drop(); // her rows are replaced from the file: a layout she kept named the old ones (allocates nothing)
    b.pending.settle(); // her rows are replaced below: none of her old ones may still be in flight
    b.kv.n_rows = n_rows;
    b.kv.rows_id = 0;   // written by the CPU: no stream holds these rows
    if (to_storage) {
        // the Core's pointer move: her rows land in her own storage, one read and one transfer per layer. A read the
        // OS fails here (every length and the file's end were checked above) leaves her storage part written: she
        // holds no rows, and the caller hears the read failed.
        if (!r.land_rows(k_at, k_bytes, b.kv.storage.k) || !r.land_rows(v_at, v_bytes, b.kv.storage.v)) {
            b.kv.n_rows = 0;
            b.owned = false;
            return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
        }
    } else if (b.kv.storage.held()) {
        // her record says her rows are in her attached storage already: nothing to land
    } else {
        b.kv.k.swap(k);
        b.kv.v.swap(v);
    }
    b.kv.cells.swap(restored);
    b.idx.n_rows = idx_rows;
    b.idx.rows_id = 0;
    if (idx_to_storage) {
        if (!r.land_rows(idx_k_at, idx_k_bytes, b.idx.storage.k) || !r.land_rows(idx_v_at, idx_v_bytes, b.idx.storage.v)) {
            b.kv.n_rows = 0;
            b.idx.n_rows = 0;
            b.owned = false;
            return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
        }
    } else if (!b.idx.storage.held()) {
        b.idx.k.swap(idx_k);
        b.idx.v.swap(idx_v);
    }
    b.idx.cells.swap(idx_restored);
    b.rs.has_state = has_state;
    b.rs.pos = rs_pos;
    b.rs.rs_idx = rs_idx;
    b.rs.rs_pend = rs_pend;
    b.rs.rs_max = rs_max;
    if (b.rs.storage.held()) {
        // her recurrent rows land in her own storage, one transfer per tensor (none when they are already there)
        const auto & to = b.rs.storage.own.t;
        for (size_t i = 0; i < rs_rows.size() && i < to.size(); ++i) {
            if (!rs_rows[i].empty()) { ggml_backend_tensor_set(to[i], rs_rows[i].data(), 0, rs_rows[i].size()); }
        }
    } else {
        b.rs.rows.swap(rs_rows);
    }
    persona->routing = std::move(routing);
    b.seq = seq;
    b.owned = true;
    b.owner = owner;
    b.owner_epoch = epoch;
    return (int32_t) llama_persona_move::done;
}

int32_t llama_persona_plan_file(const llama_context * ctx, llama_persona * persona, const char * path, uint64_t generation, llama_persona_storage_plan * plan) {
    if (!plan) {
        return (int32_t) llama_persona_move::unsupported;
    }
    *plan = {};
    const llama_memory_t memory = llama_get_memory(ctx);
    if (!memory) {
        return (int32_t) llama_persona_move::unsupported;
    }
    return read_record(persona, path, generation, memory, nullptr, plan);
}

int32_t llama_persona_file_storage(const llama_context * ctx, llama_persona * persona, const char * path, uint64_t generation, size_t * bytes) {
    const llama_memory_t memory = llama_get_memory(ctx);
    if (!memory || !bytes) {
        return (int32_t) llama_persona_move::unsupported;
    }
    *bytes = 0;
    return read_record(persona, path, generation, memory, bytes);
}

int32_t llama_persona_source_init(const llama_context * ctx, llama_persona * destination,
        const void * base, size_t bytes, uint32_t rows, llama_persona_source ** out) {
    if (!out) { return (int32_t) llama_persona_move::unsupported; }
    *out = nullptr;
    const auto memory = llama_get_memory(ctx);
    if (!memory || !destination) { return (int32_t) llama_persona_move::unsupported; }
    const auto & b = destination->blocks;
    if (!rows || rows >= b.kv.cells.size() || b.owned || !b.kv.storage.held() || b.kv.storage.pitch ||
            b.kv.pool_most || b.idx.pool_most || !b.kv.storage.never_lent()) {
        return (int32_t) llama_persona_move::layout_mismatch;
    }
    try {
        auto saved = std::make_unique<llama_persona_source>();
        saved->base = base;
        saved->bytes = bytes;
        saved->destination = destination;
        auto & pitch = saved->blocks.kv.storage.pitch;
        pitch.emplace(rows, llama_persona_view::plane_pitch::use::source_only);
        const auto extent = memory->persona_extents(pitch);
        if (!extent.recorded || extent.mapped != bytes || !saved->disjoint(b)) {
            return (int32_t) llama_persona_move::layout_mismatch;
        }
        saved->recorded = extent.recorded;
        // The existing host wrapper requires void *. Source tensors are never
        // exposed to a writable stream or wrapped by a device.
        const auto rc = memory->persona_attach_storage(saved->blocks, const_cast<void *>(base), bytes);
        if (rc != llama_persona_move::done) { return (int32_t) rc; }
        *out = saved.release();
        return (int32_t) llama_persona_move::done;
    } catch (const std::bad_alloc &) {
        return (int32_t) llama_persona_move::out_of_memory;
    }
}

void llama_persona_source_free(llama_persona_source * source) { delete source; }

int32_t llama_persona_read_expanded(llama_persona * destination, const char * path,
        uint64_t generation, const llama_persona_source * source) {
    if (!source || !destination) { return (int32_t) llama_persona_move::unsupported; }
    try {
        return read_record(destination, path, generation, nullptr, nullptr, nullptr, source);
    } catch (const std::bad_alloc &) {
        return (int32_t) llama_persona_move::out_of_memory;
    }
}

int32_t llama_persona_read_file(llama_persona * persona, const char * path, uint64_t generation) {
    return read_record(persona, path, generation, nullptr, nullptr);
}

// Her checkpoint across a restart (CONTINUUM-ENGINE 4.15 and 4.16): the recurrent rows a checkpoint holds and where she
// was, beside her record of the same stop. Without it a hybrid mind restored with every token she held could not rewind
// to her view's end, so the first turn after a restart re-prefilled her whole prompt (the M5, 2026-11-27: Aiko shared
// 214,911 of 246,764 tokens with what she held and prefilled 1,019 s). Its validity before the stop is a receipt in her
// cells (lineage and an uncut mark); a restart gives her new cells, so the read stamps it with theirs: a checkpoint is
// written only while that receipt holds against the blocks it is written with, and read only into blocks restored
// from the record of the same generation, holding its position.
namespace {

constexpr uint32_t CHECKPOINT_MAGIC   = 0x314B5043; // "CPK1"
// 2: her pending replay count, rollback bound and every recurrent part (read_recurrent); 1 is read once as its migration
// 3: says where her rows are. A kept point whose rows lie in the caller's memory (UNIFIED-PAGING.md, "A kept point is a
//    block") is written as its header alone: has_state and everything a rewind checks, and no rows. Read back it is
//    taken and holds none, so the ordinary rewind refuses it (its rows are not whole) until `rewind_from` is given them.
constexpr uint32_t CHECKPOINT_VERSION = 3;
constexpr uint8_t  ROWS_HERE          = 0; // her rows follow in this file
constexpr uint8_t  ROWS_ELSEWHERE     = 1; // the file ends after her header

// Whether a stateful checkpoint holds no rows of its own: taken by `take_into`, its rows are the caller's.
bool rows_elsewhere(const llama_persona_checkpoint_blocks & c) {
    if (!c.rs.has_state) {
        return false;
    }
    for (const llama_persona_rows & row : c.rs.rows) {
        if (row.bound() || !row.empty()) {
            return false;
        }
    }
    return true;
}

} // namespace

static int32_t checkpoint_write_file(const llama_persona * persona, const llama_persona_checkpoint * checkpoint, const char * path, uint64_t generation) {
    const auto & b = persona->blocks;
    const auto & c = checkpoint->blocks;
    if (!c.taken) {
        return (int32_t) llama_persona_move::no_checkpoint;
    }
    if (!b.owned || c.owner.persona != b.owner || c.owner.epoch != b.owner_epoch) {
        return (int32_t) llama_persona_move::wrong_owner;
    }
    if (c.rs_layout != b.rs_layout) {
        return (int32_t) llama_persona_move::layout_mismatch;
    }
    // still hers as taken: the cells it was taken from, uncut at or below its position since, holding it
    if (b.seq < 0 || b.kv.cells.lineage(b.seq) != c.lineage || !b.kv.cells.holds_checkpoint(b.seq, c.mark)) {
        return (int32_t) llama_persona_move::checkpoint_stale;
    }
    if (b.seq < 0 || c.pos > b.kv.cells.seq_pos_max(b.seq)) {
        return (int32_t) llama_persona_move::checkpoint_ahead;
    }
    const std::string tmp = std::string(path) + ".tmp";
    b.io_failed = { LLAMA_PERSONA_IO_NONE, 0 };
    llama_persona_publication publication;
    int32_t open_error = 0;
    std::FILE * f = publication.open(tmp.c_str(), open_error);
    if (f == nullptr) {
        return io_failed(b, LLAMA_PERSONA_IO_OPEN, open_error);
    }
    writer w { f };
    w.put(CHECKPOINT_MAGIC);
    w.put(CHECKPOINT_VERSION);
    w.put<uint64_t>(b.owner);
    w.put<uint64_t>(b.owner_epoch);
    w.put<uint64_t>(b.rs_layout);
    w.put<uint64_t>(generation);
    w.put<llama_pos>(c.pos);
    w.put<uint8_t>(c.rs.has_state ? 1 : 0);
    w.put<llama_pos>(c.rs.pos);
    w.put<uint32_t>(c.rs.rs_idx);
    const bool elsewhere = rows_elsewhere(c);
    w.put<uint8_t>(elsewhere ? ROWS_ELSEWHERE : ROWS_HERE);
    w.put<uint32_t>(c.rs.rs_pend);
    w.put<uint32_t>(c.rs.rs_max);
    if (!elsewhere) {
        w.rows(c.rs.rows);
    }
    return finish_write(b, w, publication, tmp, path);
}

// Where a read lands her rows when the caller keeps them (llama_persona_checkpoint_read_file_into): `len` bytes at `at`,
// and whether they landed there.
struct kept_room {
    uint8_t * at;
    size_t    len;
    bool      landed = false;
};

// Her inline rows read from the file straight into the caller's memory, in the layout a take writes there (each
// tensor's rows at the kept boundary, zero between): no buffer of the handle's own exists at any point. Every length
// is this memory's geometry, never one the file claims, and the room is exactly their spans or nothing is read. A
// file cut short leaves `room` partly written and is refused: the caller keeps the room only on `done`.
static bool read_kept(reader & r, const std::vector<size_t> & geometry, kept_room & room, uint32_t & rs_pend, uint32_t & rs_max) {
    size_t total = 0;
    for (size_t bytes : geometry) {
        total += llama_persona_kept_span(bytes);
    }
    if (room.at == nullptr || room.len != total || (uintptr_t) room.at % llama_persona_kept_align != 0) {
        return false;
    }
    rs_pend = r.get<uint32_t>();
    rs_max  = r.get<uint32_t>();
    const uint32_t n = r.get<uint32_t>();
    if (!r.ok || n != geometry.size()) {
        return false;
    }
    size_t off = 0;
    for (size_t bytes : geometry) {
        if (r.get<uint64_t>() != bytes || !r.ok) {
            return false;
        }
        r.ok = bytes == 0 || std::fread(room.at + off, 1, bytes, r.f) == bytes;
        if (!r.ok) {
            return false;
        }
        const size_t span = llama_persona_kept_span(bytes);
        memset(room.at + off + bytes, 0, span - bytes);
        off += span;
    }
    return true;
}

static int32_t checkpoint_read_file(llama_persona * persona, const char * path, uint64_t generation, llama_persona_checkpoint * out, kept_room * room) {
    auto & b = persona->blocks;
    auto & c = out->blocks;
    c.taken = false; // a refused read leaves nothing taken, never a stale checkpoint
    if (!b.owned) {
        return (int32_t) llama_persona_move::file_mismatch; // her record was not read back: nothing to bind it to
    }
    b.io_failed = { LLAMA_PERSONA_IO_NONE, 0 };
    std::FILE * f = reader::open(path);
    if (f == nullptr) {
        return io_failed(b, LLAMA_PERSONA_IO_OPEN, errno);
    }
    closes guard { f };
    reader r { f };
    const auto mismatch = (int32_t) llama_persona_move::file_mismatch;
    const uint32_t magic   = r.get<uint32_t>();
    const uint32_t version = r.get<uint32_t>();
    const uint64_t owner   = r.get<uint64_t>();
    const uint64_t epoch   = r.get<uint64_t>();
    const uint64_t layout  = r.get<uint64_t>();
    const uint64_t written = r.get<uint64_t>();
    const llama_pos pos    = r.get<llama_pos>();
    const bool has_state   = r.get<uint8_t>() != 0;
    const llama_pos rs_pos = r.get<llama_pos>();
    const uint32_t rs_idx  = r.get<uint32_t>();
    const uint8_t where    = r.ok && version >= 3 ? r.get<uint8_t>() : ROWS_HERE;
    if (!r.ok) {
        return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    if (where != ROWS_HERE && where != ROWS_ELSEWHERE) {
        return mismatch; // one byte, two meanings: any other value is not a file this wrote
    }
    const bool elsewhere = where == ROWS_ELSEWHERE;
    // hers, of this stop, for this memory, at a position her restored cells hold
    if (magic != CHECKPOINT_MAGIC || version < 1 || version > CHECKPOINT_VERSION || owner != b.owner || epoch != b.owner_epoch ||
        layout != b.rs_layout || written != generation || pos < 0 || b.seq < 0 || pos > b.kv.cells.seq_pos_max(b.seq)) {
        return mismatch;
    }
    // every row length from this memory's geometry (persona_prepare), never one the file claims
    std::vector<llama_persona_rows> rs_rows;
    uint32_t rs_pend = 0, rs_max = 0;
    if (elsewhere) {
        // a header alone: only a stateful point has rows to be elsewhere, and none follow it here
        rs_pend = r.get<uint32_t>();
        rs_max  = r.get<uint32_t>();
        if (!r.ok) {
            return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
        }
        // a header alone is a stateful point's, and it is the whole file: rows after it are an inline checkpoint
        // whose marker was changed, never a header to pair with other bytes
        if (!has_state || !r.ended()) {
            return std::ferror(f) ? io_failed(b, LLAMA_PERSONA_IO_READ, errno) : mismatch;
        }
    // her rows into the caller's room: a stateful point written in the current record format. One of the first format
    // (its one migration) or with no state is read as ever and the room is left unused.
    } else if (room != nullptr && has_state && version >= 2) {
        if (!read_kept(r, b.geometry.rs_bytes, *room, rs_pend, rs_max)) {
            return r.ok ? mismatch : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
        }
        room->landed = true;
    // the record's format each checkpoint version follows: 1 was written beside records 1-3, 2 and 3 beside 4
    } else if (!read_recurrent(r, version >= 2 ? 4 : 3, has_state, b.geometry.rs_bytes, rs_rows, rs_pend, rs_max)) {
        return r.ok ? mismatch : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    // every check passed: bind it to her restored cells, as a take would have. Both allocations come first (a refusal
    // here leaves her cells and the checkpoint as they were); what follows reserves nothing and cannot throw.
    llama_kv_cells::checkpoint_position mark = std::make_shared<const llama_pos>(pos);
    b.kv.cells.prepare_checkpoint();
    b.kv.cells.mark_checkpoint(b.seq, mark);
    c.seq          = b.seq;
    c.pos          = pos;
    c.owner        = llama_persona_identity { owner, epoch };
    c.lineage      = b.kv.cells.lineage(b.seq);
    c.mark         = std::move(mark);
    c.rs_layout    = layout;
    c.rs.has_state = has_state;
    c.rs.pos       = rs_pos;
    c.rs.rs_idx    = rs_idx;
    c.rs.rs_pend   = rs_pend;
    c.rs.rs_max    = rs_max;
    c.rs.rows.swap(rs_rows);
    c.taken = true;
    return (int32_t) llama_persona_move::done;
}

// The exported boundary of both (Codex on #164): every allocation inside them (the path's staging name, row lengths from
// the geometry, the rows read, the receipt) may throw std::bad_alloc under memory pressure, and nothing may cross the C
// ABI into the caller. A refused write leaves no file of hers changed (the staging file is the only one opened, and only
// after its name is allocated); a refused read leaves nothing taken and her cells as they were (its commit allocates first).
int32_t llama_persona_checkpoint_write_file(const llama_persona * persona, const llama_persona_checkpoint * checkpoint, const char * path, uint64_t generation) {
    try {
        return checkpoint_write_file(persona, checkpoint, path, generation);
    } catch (const std::bad_alloc &) {
        return (int32_t) llama_persona_move::out_of_memory;
    }
}

int32_t llama_persona_checkpoint_read_file(llama_persona * persona, const char * path, uint64_t generation, llama_persona_checkpoint * out) {
    try {
        return checkpoint_read_file(persona, path, generation, out, nullptr);
    } catch (const std::bad_alloc &) {
        out->blocks.taken = false;
        return (int32_t) llama_persona_move::out_of_memory;
    }
}

int32_t llama_persona_checkpoint_read_file_into(llama_persona * persona, const char * path, uint64_t generation, llama_persona_checkpoint * out, uint8_t * dst, size_t len, size_t * written) {
    *written = 0;
    try {
        kept_room room { dst, len };
        const int32_t read = checkpoint_read_file(persona, path, generation, out, &room);
        if (read == (int32_t) llama_persona_move::done && room.landed) {
            *written = len;
        }
        return read;
    } catch (const std::bad_alloc &) {
        out->blocks.taken = false;
        return (int32_t) llama_persona_move::out_of_memory;
    }
}

const char * llama_persona_last_file_refusal(const llama_persona * persona) {
    return persona != nullptr && persona->blocks.file_refused != nullptr ? persona->blocks.file_refused : "";
}

llama_persona_io_receipt llama_persona_last_io_failure(const llama_persona * persona) {
    return persona->blocks.io_failed;
}
