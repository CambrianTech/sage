#pragma once

#include <cerrno>
#include <cstdio>
#include <cstdint>

#ifdef _WIN32
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#endif

// The record and checkpoint writers close their buffered stream before publication.
// Keep the same Windows file object open with DELETE access through the rename.
// Otherwise a reader denying delete sharing can strand the finished file between
// fclose and MoveFileEx. An occupied destination still fails without changing it.
class llama_persona_publication {
#ifdef _WIN32
    HANDLE lease = INVALID_HANDLE_VALUE;
#endif

public:
    llama_persona_publication() = default;
    llama_persona_publication(const llama_persona_publication &) = delete;
    llama_persona_publication & operator=(const llama_persona_publication &) = delete;

    ~llama_persona_publication() {
#ifdef _WIN32
        if (lease != INVALID_HANDLE_VALUE) {
            CloseHandle(lease);
        }
#endif
    }

    std::FILE * open(const char * tmp, int32_t & error) {
#ifdef _WIN32
        lease = CreateFileA(tmp, GENERIC_WRITE | DELETE, FILE_SHARE_DELETE | FILE_SHARE_READ,
                            nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (lease == INVALID_HANDLE_VALUE) {
            error = (int32_t) GetLastError();
            return nullptr;
        }
        HANDLE stream;
        if (!DuplicateHandle(GetCurrentProcess(), lease, GetCurrentProcess(), &stream, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
            error = (int32_t) GetLastError();
            return nullptr;
        }
        const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(stream), _O_BINARY | _O_WRONLY);
        if (fd < 0) {
            error = errno;
            CloseHandle(stream);
            return nullptr;
        }
        std::FILE * f = _fdopen(fd, "wb");
        if (!f) {
            error = errno;
            _close(fd);
        }
#else
        std::FILE * f = std::fopen(tmp, "wb");
        if (!f) {
            error = errno;
        }
#endif
        return f;
    }

    int32_t replace(const char * tmp, const char * path) const {
#ifdef _WIN32
        return MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? 0 : (int32_t) GetLastError();
#else
        return std::rename(tmp, path) == 0 ? 0 : errno;
#endif
    }
};
