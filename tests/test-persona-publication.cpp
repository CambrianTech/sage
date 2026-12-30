// Windows record publication race. Run in a writable test directory.
#ifdef _WIN32
#include "../src/llama-persona-publication.h"
#include <string>

#define CHECK(condition) do { if (!(condition)) { std::fprintf(stderr, "failed at line %d\n", __LINE__); return 1; } } while (0)

static HANDLE reader(const char * path) {
    return CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
}

int main() {
    const std::string path = "publish-" + std::to_string(GetCurrentProcessId()) + ".cpb";
    const std::string tmp = path + ".tmp";
    CHECK(CreateDirectoryA((path + ".test").c_str(), nullptr));
    CHECK(SetCurrentDirectoryA((path + ".test").c_str()));
    for (int i = 0; i < 3; ++i) {
        const bool blocked = i == 2;
        HANDLE other = blocked ? reader(path.c_str()) : INVALID_HANDLE_VALUE;
        if (blocked) {
            CHECK(other != INVALID_HANDLE_VALUE);
        }
        {
            llama_persona_publication publication;
            int32_t error = 0;
            std::FILE * f = publication.open(tmp.c_str(), error);
            CHECK(f && !error);
            CHECK(std::fputc(i, f) == i);
            CHECK(std::fflush(f) == 0);
            CHECK(std::fclose(f) == 0);
            CHECK(reader(tmp.c_str()) == INVALID_HANDLE_VALUE && GetLastError() == ERROR_SHARING_VIOLATION);
            const int32_t rc = publication.replace(tmp.c_str(), path.c_str());
            CHECK(blocked ? rc == ERROR_ACCESS_DENIED || rc == ERROR_SHARING_VIOLATION : rc == 0);
            if (blocked) {
                CHECK(std::remove(tmp.c_str()) == 0);
            }
        }
        if (blocked) {
            CHECK(CloseHandle(other));
        }
        std::FILE * verify = std::fopen(path.c_str(), "rb");
        CHECK(verify && std::fgetc(verify) == (blocked ? 1 : i));
        CHECK(std::fclose(verify) == 0);
    }
    CHECK(std::remove(path.c_str()) == 0);
    CHECK(SetCurrentDirectoryA(".."));
    CHECK(RemoveDirectoryA((path + ".test").c_str()));
    return 0;
}
#else
int main() { return 0; }
#endif
