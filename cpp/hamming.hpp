#pragma once

/**
 * hamming.hpp — Hardware-accelerated 64-bit Hamming distance primitives.
 *
 * Uses compiler intrinsics (__builtin_popcountll on GCC/Clang, __popcnt64
 * on MSVC x64) with a branchless SWAR fallback for portability.
 */

#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace pixeltwin {

/**
 * Return the number of set bits (Hamming weight) in a 64-bit integer.
 */
inline int popcount64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
    return static_cast<int>(__popcnt64(x));
#else
    // Branchless SWAR popcount fallback
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<int>((x * 0x0101010101010101ULL) >> 56);
#endif
}

/**
 * Compute the Hamming distance between two 64-bit perceptual hashes.
 */
inline int hamming_distance(uint64_t a, uint64_t b) noexcept {
    return popcount64(a ^ b);
}

/**
 * Compute Hamming distances from *query* to *n* hashes in *hashes*, writing
 * int32 results into *out*.  Caller must ensure *out* has capacity >= *n*.
 */
inline void hamming_distances_raw(
    const uint64_t* hashes,
    std::size_t n,
    uint64_t query,
    std::int32_t* out
) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = popcount64(hashes[i] ^ query);
    }
}

}  // namespace pixeltwin
