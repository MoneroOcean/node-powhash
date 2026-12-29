#include "pearl_blake3.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace pearl_blake3 {
namespace {

constexpr std::array<uint32_t, 8> IV = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

constexpr std::array<size_t, 16> MSG_PERMUTATION = {
    2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8
};

uint32_t load32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void store32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
    p[2] = static_cast<uint8_t>(v >> 16);
    p[3] = static_cast<uint8_t>(v >> 24);
}

inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

void g(uint32_t* s, size_t a, size_t b, size_t c, size_t d, uint32_t mx, uint32_t my) {
    s[a] = s[a] + s[b] + mx;
    s[d] = rotr32(s[d] ^ s[a], 16);
    s[c] += s[d];
    s[b] = rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = rotr32(s[d] ^ s[a], 8);
    s[c] += s[d];
    s[b] = rotr32(s[b] ^ s[c], 7);
}

void round(uint32_t* s, const uint32_t* m, const std::array<size_t, 16>& schedule) {
    g(s, 0, 4, 8, 12, m[schedule[0]], m[schedule[1]]);
    g(s, 1, 5, 9, 13, m[schedule[2]], m[schedule[3]]);
    g(s, 2, 6, 10, 14, m[schedule[4]], m[schedule[5]]);
    g(s, 3, 7, 11, 15, m[schedule[6]], m[schedule[7]]);
    g(s, 0, 5, 10, 15, m[schedule[8]], m[schedule[9]]);
    g(s, 1, 6, 11, 12, m[schedule[10]], m[schedule[11]]);
    g(s, 2, 7, 8, 13, m[schedule[12]], m[schedule[13]]);
    g(s, 3, 4, 9, 14, m[schedule[14]], m[schedule[15]]);
}

std::array<uint32_t, 16> compress(const std::array<uint32_t, 8>& cv,
                                  const std::array<uint32_t, 16>& message,
                                  uint64_t counter,
                                  uint32_t block_len,
                                  uint32_t flags) {
    std::array<uint32_t, 16> s = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        IV[0], IV[1], IV[2], IV[3],
        static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32),
        block_len, flags
    };

    std::array<size_t, 16> schedule{};
    for (size_t i = 0; i < schedule.size(); ++i) schedule[i] = i;
    for (size_t r = 0; r < 7; ++r) {
        round(s.data(), message.data(), schedule);
        if (r != 6) {
            std::array<size_t, 16> next{};
            for (size_t i = 0; i < 16; ++i) next[i] = schedule[MSG_PERMUTATION[i]];
            schedule = next;
        }
    }

    for (size_t i = 0; i < 8; ++i) {
        s[i] ^= s[i + 8];
        s[i + 8] ^= cv[i];
    }
    return s;
}

std::array<uint32_t, 8> key_words(const Hash& key) {
    std::array<uint32_t, 8> words{};
    for (size_t i = 0; i < words.size(); ++i) words[i] = load32(key.data() + i * 4);
    return words;
}

Hash state_hash(const std::array<uint32_t, 16>& state) {
    Hash out{};
    for (size_t i = 0; i < 8; ++i) store32(out.data() + i * 4, state[i]);
    return out;
}

Hash cv_hash(const std::array<uint32_t, 8>& cv) {
    Hash out{};
    for (size_t i = 0; i < 8; ++i) store32(out.data() + i * 4, cv[i]);
    return out;
}

std::array<uint32_t, 8> state_cv(const std::array<uint32_t, 16>& state) {
    std::array<uint32_t, 8> out{};
    for (size_t i = 0; i < 8; ++i) out[i] = state[i];
    return out;
}

Hash hash_chunk_mode(const uint8_t* data, size_t length, uint64_t chunk_index,
                     const std::array<uint32_t, 8>& cv_key,
                     uint32_t base_flags, bool root) {
    std::array<uint32_t, 8> cv = cv_key;
    const size_t blocks = std::max<size_t>(1, (length + BLOCK_LEN - 1) / BLOCK_LEN);

    for (size_t block = 0; block < blocks; ++block) {
        const size_t offset = block * BLOCK_LEN;
        const size_t block_len = offset < length ? std::min(BLOCK_LEN, length - offset) : 0;
        std::array<uint8_t, BLOCK_LEN> block_bytes{};
        if (block_len != 0) std::memcpy(block_bytes.data(), data + offset, block_len);
        std::array<uint32_t, 16> message{};
        for (size_t i = 0; i < message.size(); ++i) message[i] = load32(block_bytes.data() + i * 4);

        uint32_t flags = base_flags;
        if (block == 0) flags |= CHUNK_START;
        if (block + 1 == blocks) flags |= CHUNK_END;
        if (root && block + 1 == blocks) flags |= ROOT;
        const auto state = compress(cv, message, chunk_index, static_cast<uint32_t>(block_len), flags);
        cv = state_cv(state);
        if (root && block + 1 == blocks) return state_hash(state);
    }
    return cv_hash(cv);
}

Hash parent_mode(const Hash& left, const Hash& right,
                 const std::array<uint32_t, 8>& cv_key,
                 uint32_t base_flags, bool root) {
    std::array<uint8_t, BLOCK_LEN> message{};
    std::memcpy(message.data(), left.data(), 32);
    std::memcpy(message.data() + 32, right.data(), 32);
    std::array<uint32_t, 16> words{};
    for (size_t i = 0; i < 16; ++i) words[i] = load32(message.data() + i * 4);
    const auto state = compress(cv_key, words, 0, BLOCK_LEN, base_flags | PARENT | (root ? ROOT : 0));
    return state_hash(state);
}

Hash keyed_hash_impl(const uint8_t* data, size_t length, const Hash& key) {
    const auto cv_key = key_words(key);
    if (length <= CHUNK_LEN) return hash_chunk_mode(data, length, 0, cv_key, KEYED_HASH, true);

    const size_t chunks = (length + CHUNK_LEN - 1) / CHUNK_LEN;
    std::vector<Hash> layer;
    layer.reserve(chunks);
    for (size_t i = 0; i < chunks; ++i) {
        const size_t offset = i * CHUNK_LEN;
        const size_t chunk_len = std::min(CHUNK_LEN, length - offset);
        layer.push_back(hash_chunk_mode(data + offset, chunk_len, i, cv_key, KEYED_HASH, false));
    }
    while (layer.size() > 2) {
        std::vector<Hash> next;
        next.reserve((layer.size() + 1) / 2);
        for (size_t i = 0; i < layer.size(); i += 2) {
            if (i + 1 == layer.size()) next.push_back(layer[i]);
            else next.push_back(parent_mode(layer[i], layer[i + 1], cv_key, KEYED_HASH, false));
        }
        layer.swap(next);
    }
    return parent_mode(layer[0], layer[1], cv_key, KEYED_HASH, true);
}

} // namespace

Hash hash(const uint8_t* data, size_t length) {
    // Unkeyed BLAKE3 uses the IV as the initial chaining value and no mode flag.
    const auto cv_key = IV;
    if (length <= CHUNK_LEN) return hash_chunk_mode(data, length, 0, cv_key, 0, true);
    const size_t chunks = (length + CHUNK_LEN - 1) / CHUNK_LEN;
    std::vector<Hash> layer;
    layer.reserve(chunks);
    for (size_t i = 0; i < chunks; ++i) {
        const size_t offset = i * CHUNK_LEN;
        const size_t chunk_len = std::min(CHUNK_LEN, length - offset);
        layer.push_back(hash_chunk_mode(data + offset, chunk_len, i, cv_key, 0, false));
    }
    while (layer.size() > 2) {
        std::vector<Hash> next;
        next.reserve((layer.size() + 1) / 2);
        for (size_t i = 0; i < layer.size(); i += 2) {
            if (i + 1 == layer.size()) next.push_back(layer[i]);
            else next.push_back(parent_mode(layer[i], layer[i + 1], cv_key, 0, false));
        }
        layer.swap(next);
    }
    return parent_mode(layer[0], layer[1], cv_key, 0, true);
}

Hash keyed_hash(const uint8_t* data, size_t length, const Hash& key) {
    return keyed_hash_impl(data, length, key);
}

Hash chunk_cv(const uint8_t* data, size_t length, uint64_t chunk_index, const Hash& key) {
    return hash_chunk_mode(data, length, chunk_index, key_words(key), KEYED_HASH, false);
}

Hash parent_cv(const Hash& left, const Hash& right, const Hash& key, bool root) {
    return parent_mode(left, right, key_words(key), KEYED_HASH, root);
}

#if defined(__AVX2__)
namespace {

inline __m256i rotr32_16(__m256i x) {
    const __m256i mask = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    return _mm256_shuffle_epi8(x, mask);
}

inline __m256i rotr32_8(__m256i x) {
    const __m256i mask = _mm256_setr_epi8(
        1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12,
        1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);
    return _mm256_shuffle_epi8(x, mask);
}

inline __m256i rotr32_12(__m256i x) {
    return _mm256_or_si256(_mm256_srli_epi32(x, 12), _mm256_slli_epi32(x, 20));
}

inline __m256i rotr32_7(__m256i x) {
    return _mm256_or_si256(_mm256_srli_epi32(x, 7), _mm256_slli_epi32(x, 25));
}

inline void g_avx2(__m256i* s, size_t a, size_t b, size_t c, size_t d, __m256i mx, __m256i my) {
    s[a] = _mm256_add_epi32(_mm256_add_epi32(s[a], s[b]), mx);
    s[d] = rotr32_16(_mm256_xor_si256(s[d], s[a]));
    s[c] = _mm256_add_epi32(s[c], s[d]);
    s[b] = rotr32_12(_mm256_xor_si256(s[b], s[c]));
    s[a] = _mm256_add_epi32(_mm256_add_epi32(s[a], s[b]), my);
    s[d] = rotr32_8(_mm256_xor_si256(s[d], s[a]));
    s[c] = _mm256_add_epi32(s[c], s[d]);
    s[b] = rotr32_7(_mm256_xor_si256(s[b], s[c]));
}

constexpr size_t SCHED_AVX2[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
};

void compress_64_x8_avx2(const uint8_t* blocks, const std::array<uint32_t, 8>& cv_key, Hash* out) {
    alignas(32) uint32_t m_buf[16][8];
    for (size_t lane = 0; lane < 8; ++lane) {
        const uint8_t* blk = blocks + lane * BLOCK_LEN;
        for (size_t w = 0; w < 16; ++w) {
            m_buf[w][lane] = load32(blk + w * 4);
        }
    }
    __m256i m[16];
    for (size_t w = 0; w < 16; ++w) m[w] = _mm256_load_si256(reinterpret_cast<const __m256i*>(m_buf[w]));

    __m256i s[16];
    for (size_t i = 0; i < 8; ++i) s[i] = _mm256_set1_epi32(static_cast<int32_t>(cv_key[i]));
    for (size_t i = 0; i < 4; ++i) s[8 + i] = _mm256_set1_epi32(static_cast<int32_t>(IV[i]));
    s[12] = _mm256_setzero_si256();
    s[13] = _mm256_setzero_si256();
    s[14] = _mm256_set1_epi32(static_cast<int32_t>(BLOCK_LEN));
    s[15] = _mm256_set1_epi32(static_cast<int32_t>(KEYED_HASH | CHUNK_START | CHUNK_END | ROOT));

    for (size_t r = 0; r < 7; ++r) {
        const size_t* sc = SCHED_AVX2[r];
        g_avx2(s, 0, 4, 8, 12, m[sc[0]], m[sc[1]]);
        g_avx2(s, 1, 5, 9, 13, m[sc[2]], m[sc[3]]);
        g_avx2(s, 2, 6, 10, 14, m[sc[4]], m[sc[5]]);
        g_avx2(s, 3, 7, 11, 15, m[sc[6]], m[sc[7]]);
        g_avx2(s, 0, 5, 10, 15, m[sc[8]], m[sc[9]]);
        g_avx2(s, 1, 6, 11, 12, m[sc[10]], m[sc[11]]);
        g_avx2(s, 2, 7, 8, 13, m[sc[12]], m[sc[13]]);
        g_avx2(s, 3, 4, 9, 14, m[sc[14]], m[sc[15]]);
    }

    alignas(32) uint32_t o_buf[8][8];
    for (size_t i = 0; i < 8; ++i) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(o_buf[i]), _mm256_xor_si256(s[i], s[i + 8]));
    }
    for (size_t lane = 0; lane < 8; ++lane) {
        for (size_t w = 0; w < 8; ++w) {
            store32(out[lane].data() + w * 4, o_buf[w][lane]);
        }
    }
}

inline void g_avx2_0(__m256i* s, size_t a, size_t b, size_t c, size_t d) {
    s[a] = _mm256_add_epi32(s[a], s[b]);
    s[d] = rotr32_16(_mm256_xor_si256(s[d], s[a]));
    s[c] = _mm256_add_epi32(s[c], s[d]);
    s[b] = rotr32_12(_mm256_xor_si256(s[b], s[c]));
    s[a] = _mm256_add_epi32(s[a], s[b]);
    s[d] = rotr32_8(_mm256_xor_si256(s[d], s[a]));
    s[c] = _mm256_add_epi32(s[c], s[d]);
    s[b] = rotr32_7(_mm256_xor_si256(s[b], s[c]));
}

inline void g_avx2_x(__m256i* s, size_t a, size_t b, size_t c, size_t d, __m256i mx) {
    s[a] = _mm256_add_epi32(_mm256_add_epi32(s[a], s[b]), mx);
    s[d] = rotr32_16(_mm256_xor_si256(s[d], s[a]));
    s[c] = _mm256_add_epi32(s[c], s[d]);
    s[b] = rotr32_12(_mm256_xor_si256(s[b], s[c]));
    s[a] = _mm256_add_epi32(s[a], s[b]);
    s[d] = rotr32_8(_mm256_xor_si256(s[d], s[a]));
    s[c] = _mm256_add_epi32(s[c], s[d]);
    s[b] = rotr32_7(_mm256_xor_si256(s[b], s[c]));
}

inline void g_avx2_y(__m256i* s, size_t a, size_t b, size_t c, size_t d, __m256i my) {
    s[a] = _mm256_add_epi32(s[a], s[b]);
    s[d] = rotr32_16(_mm256_xor_si256(s[d], s[a]));
    s[c] = _mm256_add_epi32(s[c], s[d]);
    s[b] = rotr32_12(_mm256_xor_si256(s[b], s[c]));
    s[a] = _mm256_add_epi32(_mm256_add_epi32(s[a], s[b]), my);
    s[d] = rotr32_8(_mm256_xor_si256(s[d], s[a]));
    s[c] = _mm256_add_epi32(s[c], s[d]);
    s[b] = rotr32_7(_mm256_xor_si256(s[b], s[c]));
}

void compress_noise_x8_avx2(__m256i m0, __m256i m1, const std::array<uint32_t, 8>& cv_key, Hash* out) {
    __m256i s[16];
    for (size_t i = 0; i < 8; ++i) s[i] = _mm256_set1_epi32(static_cast<int32_t>(cv_key[i]));
    for (size_t i = 0; i < 4; ++i) s[8 + i] = _mm256_set1_epi32(static_cast<int32_t>(IV[i]));
    s[12] = _mm256_setzero_si256();
    s[13] = _mm256_setzero_si256();
    s[14] = _mm256_set1_epi32(static_cast<int32_t>(BLOCK_LEN));
    s[15] = _mm256_set1_epi32(static_cast<int32_t>(KEYED_HASH | CHUNK_START | CHUNK_END | ROOT));

    // Only m[0] and m[1] are non-zero; skip all 14 zero message additions per round.
    // Round 0: (0,1)
    g_avx2(s, 0, 4, 8, 12, m0, m1); g_avx2_0(s, 1, 5, 9, 13); g_avx2_0(s, 2, 6, 10, 14); g_avx2_0(s, 3, 7, 11, 15);
    g_avx2_0(s, 0, 5, 10, 15); g_avx2_0(s, 1, 6, 11, 12); g_avx2_0(s, 2, 7, 8, 13); g_avx2_0(s, 3, 4, 9, 14);
    // Round 1: m[0] at pos 5 (col2 y), m[1] at pos 8 (diag0 x)
    g_avx2_0(s, 0, 4, 8, 12); g_avx2_0(s, 1, 5, 9, 13); g_avx2_y(s, 2, 6, 10, 14, m0); g_avx2_0(s, 3, 7, 11, 15);
    g_avx2_x(s, 0, 5, 10, 15, m1); g_avx2_0(s, 1, 6, 11, 12); g_avx2_0(s, 2, 7, 8, 13); g_avx2_0(s, 3, 4, 9, 14);
    // Round 2: m[0] at pos 11 (diag1 y), m[1] at pos 15 (diag3 y)
    g_avx2_0(s, 0, 4, 8, 12); g_avx2_0(s, 1, 5, 9, 13); g_avx2_0(s, 2, 6, 10, 14); g_avx2_0(s, 3, 7, 11, 15);
    g_avx2_0(s, 0, 5, 10, 15); g_avx2_y(s, 1, 6, 11, 12, m0); g_avx2_0(s, 2, 7, 8, 13); g_avx2_y(s, 3, 4, 9, 14, m1);
    // Round 3: m[0] at pos 9 (diag0 y), m[1] at pos 14 (diag3 x)
    g_avx2_0(s, 0, 4, 8, 12); g_avx2_0(s, 1, 5, 9, 13); g_avx2_0(s, 2, 6, 10, 14); g_avx2_0(s, 3, 7, 11, 15);
    g_avx2_y(s, 0, 5, 10, 15, m0); g_avx2_0(s, 1, 6, 11, 12); g_avx2_0(s, 2, 7, 8, 13); g_avx2_x(s, 3, 4, 9, 14, m1);
    // Round 4: m[0] at pos 12 (diag2 x), m[1] at pos 13 (diag2 y)
    g_avx2_0(s, 0, 4, 8, 12); g_avx2_0(s, 1, 5, 9, 13); g_avx2_0(s, 2, 6, 10, 14); g_avx2_0(s, 3, 7, 11, 15);
    g_avx2_0(s, 0, 5, 10, 15); g_avx2_0(s, 1, 6, 11, 12); g_avx2(s, 2, 7, 8, 13, m0, m1); g_avx2_0(s, 3, 4, 9, 14);
    // Round 5: m[1] at pos 7 (col3 y), m[0] at pos 10 (diag1 x)
    g_avx2_0(s, 0, 4, 8, 12); g_avx2_0(s, 1, 5, 9, 13); g_avx2_0(s, 2, 6, 10, 14); g_avx2_y(s, 3, 7, 11, 15, m1);
    g_avx2_0(s, 0, 5, 10, 15); g_avx2_x(s, 1, 6, 11, 12, m0); g_avx2_0(s, 2, 7, 8, 13); g_avx2_0(s, 3, 4, 9, 14);
    // Round 6: m[0] at pos 3 (col1 y), m[1] at pos 4 (col2 x)
    g_avx2_0(s, 0, 4, 8, 12); g_avx2_y(s, 1, 5, 9, 13, m0); g_avx2_x(s, 2, 6, 10, 14, m1); g_avx2_0(s, 3, 7, 11, 15);
    g_avx2_0(s, 0, 5, 10, 15); g_avx2_0(s, 1, 6, 11, 12); g_avx2_0(s, 2, 7, 8, 13); g_avx2_0(s, 3, 4, 9, 14);

    alignas(32) uint32_t o_buf[8][8];
    for (size_t i = 0; i < 8; ++i) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(o_buf[i]), _mm256_xor_si256(s[i], s[i + 8]));
    }
    for (size_t lane = 0; lane < 8; ++lane) {
        for (size_t w = 0; w < 8; ++w) {
            store32(out[lane].data() + w * 4, o_buf[w][lane]);
        }
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
inline void g_avx512_0(__m512i* s, size_t a, size_t b, size_t c, size_t d) {
    s[a] = _mm512_add_epi32(s[a], s[b]);
    s[d] = _mm512_ror_epi32(_mm512_xor_si512(s[d], s[a]), 16);
    s[c] = _mm512_add_epi32(s[c], s[d]);
    s[b] = _mm512_ror_epi32(_mm512_xor_si512(s[b], s[c]), 12);
    s[a] = _mm512_add_epi32(s[a], s[b]);
    s[d] = _mm512_ror_epi32(_mm512_xor_si512(s[d], s[a]), 8);
    s[c] = _mm512_add_epi32(s[c], s[d]);
    s[b] = _mm512_ror_epi32(_mm512_xor_si512(s[b], s[c]), 7);
}

inline void g_avx512_x(__m512i* s, size_t a, size_t b, size_t c, size_t d, __m512i mx) {
    s[a] = _mm512_add_epi32(_mm512_add_epi32(s[a], s[b]), mx);
    s[d] = _mm512_ror_epi32(_mm512_xor_si512(s[d], s[a]), 16);
    s[c] = _mm512_add_epi32(s[c], s[d]);
    s[b] = _mm512_ror_epi32(_mm512_xor_si512(s[b], s[c]), 12);
    s[a] = _mm512_add_epi32(s[a], s[b]);
    s[d] = _mm512_ror_epi32(_mm512_xor_si512(s[d], s[a]), 8);
    s[c] = _mm512_add_epi32(s[c], s[d]);
    s[b] = _mm512_ror_epi32(_mm512_xor_si512(s[b], s[c]), 7);
}

inline void g_avx512_y(__m512i* s, size_t a, size_t b, size_t c, size_t d, __m512i my) {
    s[a] = _mm512_add_epi32(s[a], s[b]);
    s[d] = _mm512_ror_epi32(_mm512_xor_si512(s[d], s[a]), 16);
    s[c] = _mm512_add_epi32(s[c], s[d]);
    s[b] = _mm512_ror_epi32(_mm512_xor_si512(s[b], s[c]), 12);
    s[a] = _mm512_add_epi32(_mm512_add_epi32(s[a], s[b]), my);
    s[d] = _mm512_ror_epi32(_mm512_xor_si512(s[d], s[a]), 8);
    s[c] = _mm512_add_epi32(s[c], s[d]);
    s[b] = _mm512_ror_epi32(_mm512_xor_si512(s[b], s[c]), 7);
}

inline void g_avx512_xy(__m512i* s, size_t a, size_t b, size_t c, size_t d, __m512i mx, __m512i my) {
    s[a] = _mm512_add_epi32(_mm512_add_epi32(s[a], s[b]), mx);
    s[d] = _mm512_ror_epi32(_mm512_xor_si512(s[d], s[a]), 16);
    s[c] = _mm512_add_epi32(s[c], s[d]);
    s[b] = _mm512_ror_epi32(_mm512_xor_si512(s[b], s[c]), 12);
    s[a] = _mm512_add_epi32(_mm512_add_epi32(s[a], s[b]), my);
    s[d] = _mm512_ror_epi32(_mm512_xor_si512(s[d], s[a]), 8);
    s[c] = _mm512_add_epi32(s[c], s[d]);
    s[b] = _mm512_ror_epi32(_mm512_xor_si512(s[b], s[c]), 7);
}

void compress_noise_x16_avx512(__m512i m0, __m512i m1, const std::array<uint32_t, 8>& cv_key, Hash* out) {
    __m512i s[16];
    for (size_t i = 0; i < 8; ++i) s[i] = _mm512_set1_epi32(static_cast<int32_t>(cv_key[i]));
    for (size_t i = 0; i < 4; ++i) s[8 + i] = _mm512_set1_epi32(static_cast<int32_t>(IV[i]));
    s[12] = _mm512_setzero_si512();
    s[13] = _mm512_setzero_si512();
    s[14] = _mm512_set1_epi32(static_cast<int32_t>(BLOCK_LEN));
    s[15] = _mm512_set1_epi32(static_cast<int32_t>(KEYED_HASH | CHUNK_START | CHUNK_END | ROOT));

    // Round 0: m[0] at pos 0, m[1] at pos 1
    g_avx512_xy(s, 0, 4, 8, 12, m0, m1); g_avx512_0(s, 1, 5, 9, 13); g_avx512_0(s, 2, 6, 10, 14); g_avx512_0(s, 3, 7, 11, 15);
    g_avx512_0(s, 0, 5, 10, 15); g_avx512_0(s, 1, 6, 11, 12); g_avx512_0(s, 2, 7, 8, 13); g_avx512_0(s, 3, 4, 9, 14);
    // Round 1: m[0] at pos 5, m[1] at pos 8
    g_avx512_0(s, 0, 4, 8, 12); g_avx512_0(s, 1, 5, 9, 13); g_avx512_y(s, 2, 6, 10, 14, m0); g_avx512_0(s, 3, 7, 11, 15);
    g_avx512_x(s, 0, 5, 10, 15, m1); g_avx512_0(s, 1, 6, 11, 12); g_avx512_0(s, 2, 7, 8, 13); g_avx512_0(s, 3, 4, 9, 14);
    // Round 2: m[0] at pos 11, m[1] at pos 15
    g_avx512_0(s, 0, 4, 8, 12); g_avx512_0(s, 1, 5, 9, 13); g_avx512_0(s, 2, 6, 10, 14); g_avx512_0(s, 3, 7, 11, 15);
    g_avx512_0(s, 0, 5, 10, 15); g_avx512_y(s, 1, 6, 11, 12, m0); g_avx512_0(s, 2, 7, 8, 13); g_avx512_y(s, 3, 4, 9, 14, m1);
    // Round 3: m[0] at pos 9, m[1] at pos 14
    g_avx512_0(s, 0, 4, 8, 12); g_avx512_0(s, 1, 5, 9, 13); g_avx512_0(s, 2, 6, 10, 14); g_avx512_0(s, 3, 7, 11, 15);
    g_avx512_y(s, 0, 5, 10, 15, m0); g_avx512_0(s, 1, 6, 11, 12); g_avx512_0(s, 2, 7, 8, 13); g_avx512_x(s, 3, 4, 9, 14, m1);
    // Round 4: m[0] at pos 12, m[1] at pos 13
    g_avx512_0(s, 0, 4, 8, 12); g_avx512_0(s, 1, 5, 9, 13); g_avx512_0(s, 2, 6, 10, 14); g_avx512_0(s, 3, 7, 11, 15);
    g_avx512_0(s, 0, 5, 10, 15); g_avx512_0(s, 1, 6, 11, 12); g_avx512_xy(s, 2, 7, 8, 13, m0, m1); g_avx512_0(s, 3, 4, 9, 14);
    // Round 5: m[1] at pos 7, m[0] at pos 10
    g_avx512_0(s, 0, 4, 8, 12); g_avx512_0(s, 1, 5, 9, 13); g_avx512_0(s, 2, 6, 10, 14); g_avx512_y(s, 3, 7, 11, 15, m1);
    g_avx512_0(s, 0, 5, 10, 15); g_avx512_x(s, 1, 6, 11, 12, m0); g_avx512_0(s, 2, 7, 8, 13); g_avx512_0(s, 3, 4, 9, 14);
    // Round 6: m[0] at pos 3, m[1] at pos 4
    g_avx512_0(s, 0, 4, 8, 12); g_avx512_y(s, 1, 5, 9, 13, m0); g_avx512_x(s, 2, 6, 10, 14, m1); g_avx512_0(s, 3, 7, 11, 15);
    g_avx512_0(s, 0, 5, 10, 15); g_avx512_0(s, 1, 6, 11, 12); g_avx512_0(s, 2, 7, 8, 13); g_avx512_0(s, 3, 4, 9, 14);

    alignas(64) uint32_t o_buf[8][16];
    for (size_t i = 0; i < 8; ++i) {
        _mm512_store_si512(reinterpret_cast<__m512i*>(o_buf[i]), _mm512_xor_si512(s[i], s[i + 8]));
    }
    for (size_t lane = 0; lane < 16; ++lane) {
        for (size_t w = 0; w < 8; ++w) {
            store32(out[lane].data() + w * 4, o_buf[w][lane]);
        }
    }
}
#endif

} // namespace
#endif

void keyed_hash_64_batch(const uint8_t* blocks, size_t count, const Hash& key, Hash* out) {
    const auto cv_key = key_words(key);
    size_t i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= count; i += 8) {
        compress_64_x8_avx2(blocks + i * BLOCK_LEN, cv_key, out + i);
    }
#endif
    for (; i < count; ++i) {
        out[i] = hash_chunk_mode(blocks + i * BLOCK_LEN, BLOCK_LEN, 0, cv_key, KEYED_HASH, true);
    }
}

void keyed_hash_noise_batch(uint8_t side, uint8_t factor, const uint32_t* lines,
                            size_t count, const Hash& key, Hash* out) {
    const auto cv_key = key_words(key);
    size_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
    const uint32_t prefix512 = static_cast<uint32_t>(side) | (static_cast<uint32_t>(factor) << 8);
    const __m512i v_prefix512 = _mm512_set1_epi32(static_cast<int32_t>(prefix512));
    const __m512i v_iota16 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (; i + 16 <= count; i += 16) {
        __m512i v_lines;
        if (lines) {
            v_lines = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lines + i));
        } else {
            v_lines = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>(i)), v_iota16);
        }
        const __m512i m0 = _mm512_or_si512(v_prefix512, _mm512_slli_epi32(v_lines, 16));
        const __m512i m1 = _mm512_srli_epi32(v_lines, 16);
        compress_noise_x16_avx512(m0, m1, cv_key, out + i);
    }
#endif
#if defined(__AVX2__)
    const uint32_t prefix = static_cast<uint32_t>(side) | (static_cast<uint32_t>(factor) << 8);
    const __m256i v_prefix = _mm256_set1_epi32(static_cast<int32_t>(prefix));
    for (; i + 8 <= count; i += 8) {
        __m256i v_lines;
        if (lines) {
            v_lines = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lines + i));
        } else {
            const int32_t base = static_cast<int32_t>(i);
            v_lines = _mm256_add_epi32(_mm256_set1_epi32(base), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        }
        const __m256i m0 = _mm256_or_si256(v_prefix, _mm256_slli_epi32(v_lines, 16));
        const __m256i m1 = _mm256_srli_epi32(v_lines, 16);
        compress_noise_x8_avx2(m0, m1, cv_key, out + i);
    }
#endif
    uint8_t block[BLOCK_LEN]{};
    block[0] = side;
    block[1] = factor;
    for (; i < count; ++i) {
        const uint32_t line = lines ? lines[i] : static_cast<uint32_t>(i);
        block[2] = static_cast<uint8_t>(line);
        block[3] = static_cast<uint8_t>(line >> 8);
        block[4] = static_cast<uint8_t>(line >> 16);
        block[5] = static_cast<uint8_t>(line >> 24);
        out[i] = hash_chunk_mode(block, BLOCK_LEN, 0, cv_key, KEYED_HASH, true);
    }
}

} // namespace pearl_blake3
