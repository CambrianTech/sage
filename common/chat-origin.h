#pragma once
#include <array>
#include <cstdint>

// Jinja can intersect or union marks. All valid identities have the same
// number of set bits, so combining two different identities cannot create
// a third. Reserve bits 0 and 1 for the original input and media flags.
namespace chat_origin {
constexpr uint32_t radix = 252; // C(10,5)
constexpr uint32_t limit = radix * radix * radix;
struct alphabet {
    std::array<uint16_t,radix> codes{};
    std::array<uint16_t,1024> digits{};
    constexpr alphabet() {
        unsigned n = 0;
        for (unsigned i=0; i<1024; ++i) {
            unsigned ones = 0;
            for (unsigned j=i; j; j &= j-1) ++ones;
            digits[i] = radix;
            if (ones == 5) {
                codes[n] = uint16_t(i);
                digits[i] = uint16_t(n++);
            }
        }
    }
};
inline constexpr alphabet table{};
constexpr uint32_t encode(uint32_t message) {
    if (message >= limit) return 0;
    uint32_t bits = 0;
    for (unsigned shift=2; shift<32; shift+=10) {
        bits |= uint32_t(table.codes[message % radix]) << shift;
        message /= radix;
    }
    return bits;
}
constexpr uint32_t decode(uint32_t mark) {
    uint32_t index = 0;
    for (int shift=22; shift>=2; shift-=10) {
        const auto digit = table.digits[(mark >> shift) & 1023];
        if (digit == radix) return UINT32_MAX;
        index = index * radix + digit;
    }
    return index;
}
}
