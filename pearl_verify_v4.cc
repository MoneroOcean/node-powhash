#include "pearl_verify_v4.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__FAST_MATH__)
#error "pearl_verify_v4.cc requires IEEE-754 floating-point semantics; build without -ffast-math"
#endif

namespace pearl_verify {
namespace {

using pearl_blake3::Hash;

constexpr size_t HEADER_BYTES = 76;
constexpr size_t FULL_HEADER_BYTES = 108;
constexpr size_t STATE_WINDOW_DEPTH = 4;
constexpr uint32_t V4_RANK = 32;
constexpr uint32_t V4_MIN_K = 1024;
constexpr uint32_t V4_MAX_K = 65536;
constexpr uint32_t V4_MAX_NUM_ROWS = 1u << 24;
constexpr uint16_t V4_MAX_EXPERTS = 1024;
constexpr uint32_t V4_MAX_ROUTING = 1u << 29;
constexpr size_t V4_BLOCK_SIZE = 8;
constexpr size_t V4_JACKPOT_ENTRIES = 16;
constexpr size_t V4_MIN_TILE_ROWS = 4;
constexpr size_t V4_MIN_TILE_COLS = 16;
constexpr size_t V4_MAX_TILE_ELEMS = 2048;
constexpr size_t V4_MIN_SUBTILE_ELEMS = 16;
constexpr size_t V4_MAX_SUBTILE_ELEMS = 256;
constexpr uint64_t V4_MAX_BLAKE3_BLOCKS = (1ull << 22) / pearl_blake3::BLOCK_LEN;
constexpr uint64_t MAX_VECTOR_ITEMS = MAX_PROOF_BYTES;

constexpr int FP32_MIN_NONZERO_EXP = -126;
constexpr int FP8_PRODUCT_ZERO_EXP = -139;
constexpr size_t MMA_GROUP_PRODUCTS = 32;
constexpr uint16_t B200_FP8_WIDTH = 26;
constexpr uint16_t H100_FP8_WIDTH = 14;
constexpr size_t H100_WINDOW_PRODUCTS = 128;

constexpr uint64_t SCORE_BIAS = 508;
constexpr uint64_t FAR_GAP = 16;
constexpr int64_t M_WINDOW_BITS = 19;
constexpr int64_t GRID_EXPONENT_BIAS = 158;
constexpr uint64_t SKIP_THRESHOLD_OFFSET = 64ull * (16ull + 2ull * SCORE_BIAS) - 128ull * static_cast<uint64_t>(GRID_EXPONENT_BIAS);
constexpr uint64_t COVERAGE_SCALE = 1ull << 16;
constexpr uint64_t NOISE_COVERAGE_MIN_INVERSE = 25;

constexpr std::array<uint64_t, 64> LOG_BOUNDS = {
    32768, 33125, 33486, 33851, 34219, 34592, 34969, 35349, 35734, 36123, 36517, 36914, 37316, 37723, 38133, 38549,
    38968, 39393, 39822, 40255, 40694, 41137, 41585, 42038, 42495, 42958, 43426, 43899, 44377, 44860, 45348, 45842,
    46341, 46846, 47356, 47872, 48393, 48920, 49453, 49991, 50536, 51086, 51642, 52205, 52773, 53348, 53929, 54516,
    55109, 55710, 56316, 56929, 57549, 58176, 58810, 59450, 60097, 60752, 61413, 62082, 62758, 63441, 64132, 64831,
};

constexpr std::array<uint32_t, 291> GAUSSIAN_KERNEL = {
    65536, 65180, 64822, 64462, 64101, 63737, 63372, 63005, 62636, 62265, 61892, 61518, 61142, 60764, 60384, 60003,
    59620, 59235, 58849, 58460, 58071, 57679, 57287, 56892, 56496, 56099, 55700, 55299, 54897, 54494, 54089, 53683,
    53276, 52867, 52457, 52046, 51634, 51220, 50806, 50390, 49973, 49555, 49136, 48717, 48296, 47874, 47452, 47028,
    46604, 46179, 45754, 45328, 44901, 44474, 44046, 43618, 43189, 42760, 42330, 41901, 41471, 41040, 40610, 40180,
    39749, 39319, 38888, 38458, 38028, 37598, 37168, 36738, 36309, 35881, 35453, 35025, 34598, 34172, 33746, 33321,
    32897, 32474, 32051, 31630, 31210, 30790, 30372, 29955, 29540, 29126, 28713, 28301, 27892, 27483, 27077, 26672,
    26268, 25867, 25467, 25070, 24674, 24280, 23889, 23500, 23112, 22727, 22345, 21965, 21587, 21212, 20839, 20469,
    20101, 19736, 19374, 19015, 18659, 18305, 17955, 17607, 17263, 16922, 16583, 16248, 15917, 15588, 15263, 14941,
    14623, 14308, 13996, 13688, 13383, 13082, 12785, 12491, 12201, 11915, 11632, 11353, 11078, 10807, 10539, 10275,
    10016, 9759, 9507, 9259, 9014, 8774, 8537, 8305, 8076, 7851, 7630, 7413, 7200, 6990, 6785, 6583, 6386, 6192,
    6002, 5816, 5634, 5456, 5281, 5111, 4944, 4780, 4621, 4465, 4312, 4164, 4019, 3877, 3739, 3605, 3474, 3346,
    3222, 3101, 2983, 2869, 2758, 2650, 2545, 2443, 2344, 2248, 2156, 2066, 1979, 1894, 1813, 1734, 1657, 1584,
    1512, 1444, 1377, 1313, 1252, 1193, 1135, 1080, 1028, 977, 928, 881, 836, 793, 752, 712, 674, 638, 603, 570,
    538, 508, 479, 452, 426, 401, 377, 354, 333, 313, 293, 275, 258, 241, 226, 211, 197, 184, 172, 160, 149, 139,
    129, 120, 111, 103, 96, 89, 82, 76, 70, 65, 59, 55, 50, 46, 43, 39, 36, 33, 30, 27, 25, 23, 21, 19, 17, 15,
    14, 13, 11, 10, 9, 8, 7, 7, 6, 5, 5, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1,
};

// ---- Portable bit/math helpers ----
inline uint32_t f2u(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

inline float u2f(uint32_t bits) {
    float x = 0.0f;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

#if !defined(__FMA__) && !defined(__ARM_FEATURE_FMA)
inline uint64_t d2u(double x) {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

inline double u2d(uint64_t bits) {
    double x = 0.0;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}
#endif

inline bool is_finite_f32(float x) { return (f2u(x) & 0x7f800000u) != 0x7f800000u; }
inline bool is_finite_bf16(uint16_t bits) { return (bits & 0x7f80u) != 0x7f80u; }
#if !defined(__FMA__) && !defined(__ARM_FEATURE_FMA)
inline bool is_finite_f64(double x) { return (d2u(x) & 0x7ff0000000000000ull) != 0x7ff0000000000000ull; }
#endif

inline unsigned clz32(uint32_t x) {
    return x == 0 ? 32u : static_cast<unsigned>(__builtin_clz(x));
}

inline unsigned clz64(uint64_t x) {
    return x == 0 ? 64u : static_cast<unsigned>(__builtin_clzll(x));
}

inline uint32_t rotl32(uint32_t x, unsigned n) { return (x << n) | (x >> (32u - n)); }
inline uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

inline bool same_hash(const Hash& a, const Hash& b) {
    uint8_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    return diff == 0;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    *out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    *out = a * b;
    return true;
}

inline uint64_t div_ceil_u64(uint64_t a, uint64_t b) {
    return a == 0 ? 0 : 1 + (a - 1) / b;
}

inline void append_le(std::vector<uint8_t>& out, uint64_t value, size_t bytes) {
    for (size_t i = 0; i < bytes; ++i) out.push_back(static_cast<uint8_t>(value >> (8 * i)));
}

inline void append_bytes(std::vector<uint8_t>& out, const uint8_t* data, size_t len) {
    out.insert(out.end(), data, data + len);
}

// ---- Portable SHA-256 / SHA-256d for V4 header ancestry ----
void sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const size_t total = ((len + 9 + 63) / 64) * 64;
    std::vector<uint8_t> buf(total, 0);
    if (len != 0) std::memcpy(buf.data(), data, len);
    buf[len] = 0x80;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8u;
    for (int i = 0; i < 8; ++i) buf[total - 1 - i] = static_cast<uint8_t>(bit_len >> (8 * i));

    for (size_t offset = 0; offset < total; offset += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(buf[offset + i * 4]) << 24) |
                   (static_cast<uint32_t>(buf[offset + i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(buf[offset + i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(buf[offset + i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    for (int i = 0; i < 8; ++i) {
        out[i * 4]     = static_cast<uint8_t>(h[i] >> 24);
        out[i * 4 + 1] = static_cast<uint8_t>(h[i] >> 16);
        out[i * 4 + 2] = static_cast<uint8_t>(h[i] >> 8);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i]);
    }
}

Hash sha256d(const uint8_t* data, size_t len) {
    uint8_t first[32];
    sha256(data, len, first);
    Hash second{};
    sha256(first, 32, second.data());
    return second;
}

// ---- Transcript helpers ----
Hash subkey(const char* label, const Hash* parent) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(label);
    const size_t len = std::strlen(label);
    return parent ? pearl_blake3::keyed_hash(bytes, len, *parent)
                  : pearl_blake3::hash(bytes, len);
}

Hash hash_labelled(const uint8_t* data, size_t len, const char* label, const Hash* parent = nullptr) {
    const Hash key = subkey(label, parent);
    return pearl_blake3::keyed_hash(data, len, key);
}

Hash operand_digest(const Hash& values_root, const Hash& scales_root, const Hash& key) {
    uint8_t msg[64];
    std::memcpy(msg, values_root.data(), 32);
    std::memcpy(msg + 32, scales_root.data(), 32);
    return pearl_blake3::keyed_hash(msg, 64, key);
}

// ---- Reader & V4 bincode types ----
class Reader {
public:
    Reader(const uint8_t* data, size_t length) : data_(data), length_(length) {}
    size_t remaining() const { return length_ - pos_; }
    const std::string& error() const { return error_; }

    bool fail(const char* msg) {
        if (error_.empty()) error_ = msg;
        return false;
    }

    bool read_u8(uint8_t* out) {
        if (remaining() < 1) return fail("truncated u8");
        *out = data_[pos_++];
        return true;
    }

    bool read_u16(uint16_t* out) {
        if (remaining() < 2) return fail("truncated u16");
        *out = static_cast<uint16_t>(data_[pos_]) |
               (static_cast<uint16_t>(data_[pos_ + 1]) << 8);
        pos_ += 2;
        return true;
    }

    bool read_u32(uint32_t* out) {
        if (remaining() < 4) return fail("truncated u32");
        *out = static_cast<uint32_t>(data_[pos_]) |
               (static_cast<uint32_t>(data_[pos_ + 1]) << 8) |
               (static_cast<uint32_t>(data_[pos_ + 2]) << 16) |
               (static_cast<uint32_t>(data_[pos_ + 3]) << 24);
        pos_ += 4;
        return true;
    }

    bool read_u64(uint64_t* out) {
        if (remaining() < 8) return fail("truncated u64");
        uint64_t v = 0;
        for (unsigned i = 0; i < 8; ++i) v |= static_cast<uint64_t>(data_[pos_ + i]) << (8 * i);
        pos_ += 8;
        *out = v;
        return true;
    }

    bool read_bytes(uint8_t* out, size_t count) {
        if (count > remaining()) return fail("truncated byte array");
        if (count != 0) std::memcpy(out, data_ + pos_, count);
        pos_ += count;
        return true;
    }

    bool read_hash(Hash* out) { return read_bytes(out->data(), out->size()); }

private:
    const uint8_t* data_;
    size_t length_;
    size_t pos_ = 0;
    std::string error_;
};

enum class Device : uint8_t { H100 = 0, B200 = 1 };

inline int device_lg2_delta(Device d) { return d == Device::H100 ? 0 : -1; }
inline double device_delta(Device d) { return d == Device::H100 ? 1.0 : 0.5; }
inline uint32_t device_fp8_window_bits(Device d) { return d == Device::H100 ? 13u : 25u; }
inline uint64_t device_sigma_enc_offset(Device d) { return static_cast<uint64_t>(14 + device_lg2_delta(d)); }
inline std::pair<float, float> device_downscale_g(Device d) {
    return d == Device::H100 ? std::make_pair(0.105f, 0.105f) : std::make_pair(0.08f, 0.1f);
}

inline size_t hash_id_chunk_len(uint8_t id) {
    switch (id) {
        case 0: return 128;
        case 1: return 256;
        case 2: return 512;
        case 3: return 1024;
        default: return 0;
    }
}

struct OperandParamsV4 {
    uint32_t num_rows = 0;
    uint8_t hash_id = 0;
    uint32_t tile_size = 0;
};

struct JobParamsV4 {
    std::array<uint8_t, FULL_HEADER_BYTES> ancestor_header{};
    uint32_t k = 0;
    uint16_t r = 0;
    uint8_t quant = 0;
    Device device = Device::B200;
    OperandParamsV4 a;
    OperandParamsV4 b;
    bool has_moe = false;
    uint16_t experts = 0;
    uint8_t hash_id_r = 0;
    uint8_t hash_id_o = 0;
};

struct VariableMerkle {
    size_t chunk_len = 0;
    std::vector<uint8_t> leaf_bytes; // leaves_count * chunk_len
    std::vector<uint64_t> leaf_indices;
    uint64_t total_leaves = 0;
    Hash root{};
    std::vector<Hash> siblings;

    size_t leaf_count() const { return leaf_indices.size(); }
    const uint8_t* leaf_at(size_t i) const { return leaf_bytes.data() + i * chunk_len; }
};

struct MatrixProofV4 {
    VariableMerkle proof;
    std::vector<uint32_t> rows;
};

struct MoeWitnessV4 {
    uint16_t w = 0;
    std::vector<uint32_t> offsets;
    Hash offsets_root{};
    VariableMerkle routing;
};

struct PlainProofV4 {
    JobParamsV4 job;
    std::vector<std::array<uint8_t, FULL_HEADER_BYTES>> ancestor_chain;
    MatrixProofV4 values_a;
    MatrixProofV4 values_b;
    MatrixProofV4 scales_a;
    MatrixProofV4 scales_b;
    bool has_moe = false;
    MoeWitnessV4 moe;
};

bool start_vec(Reader* r, uint64_t* count, size_t min_item_bytes, const char* label) {
    if (!r->read_u64(count)) return false;
    if (*count > MAX_VECTOR_ITEMS || (*count != 0 && min_item_bytes > r->remaining() / *count)) {
        return r->fail(label);
    }
    return true;
}

bool read_variable_merkle(Reader* r, size_t expected_chunk_len, VariableMerkle* out) {
    if (expected_chunk_len == 0) return r->fail("invalid hash_id chunk length");
    uint64_t leaf_count = 0;
    // Each leaf encodes u64 length + expected_chunk_len bytes.
    if (!start_vec(r, &leaf_count, 8 + expected_chunk_len, "leaf_data length exceeds bounds")) return false;
    if (leaf_count == 0) return r->fail("Merkle proof has no leaves");
    out->chunk_len = expected_chunk_len;
    out->leaf_bytes.resize(static_cast<size_t>(leaf_count) * expected_chunk_len);
    for (uint64_t i = 0; i < leaf_count; ++i) {
        uint64_t len = 0;
        if (!r->read_u64(&len)) return false;
        if (len != expected_chunk_len) return r->fail("Merkle leaf length does not match hash_id");
        if (!r->read_bytes(out->leaf_bytes.data() + static_cast<size_t>(i) * expected_chunk_len, expected_chunk_len)) {
            return false;
        }
    }
    uint64_t idx_count = 0;
    if (!start_vec(r, &idx_count, 8, "leaf_indices length exceeds bounds")) return false;
    if (idx_count != leaf_count) return r->fail("Merkle leaf_indices/leaf_data length mismatch");
    out->leaf_indices.resize(static_cast<size_t>(idx_count));
    for (uint64_t i = 0; i < idx_count; ++i) {
        if (!r->read_u64(&out->leaf_indices[static_cast<size_t>(i)])) return false;
    }
    if (!r->read_u64(&out->total_leaves)) return false;
    if (!r->read_hash(&out->root)) return false;
    uint64_t sib_count = 0;
    if (!start_vec(r, &sib_count, 32, "siblings length exceeds bounds")) return false;
    out->siblings.resize(static_cast<size_t>(sib_count));
    for (uint64_t i = 0; i < sib_count; ++i) {
        if (!r->read_hash(&out->siblings[static_cast<size_t>(i)])) return false;
    }
    return true;
}

bool read_matrix_v4(Reader* r, size_t expected_chunk_len, MatrixProofV4* out) {
    if (!read_variable_merkle(r, expected_chunk_len, &out->proof)) return false;
    uint64_t row_count = 0;
    if (!start_vec(r, &row_count, 8, "row_indices length exceeds bounds")) return false;
    if (row_count == 0 || row_count > V4_MAX_TILE_ELEMS) return r->fail("row_indices count out of V4 bounds");
    out->rows.resize(static_cast<size_t>(row_count));
    for (uint64_t i = 0; i < row_count; ++i) {
        uint64_t row = 0;
        if (!r->read_u64(&row)) return false;
        if (row > std::numeric_limits<uint32_t>::max()) return r->fail("row index overflows u32");
        out->rows[static_cast<size_t>(i)] = static_cast<uint32_t>(row);
    }
    return true;
}

bool parse_job_wire(const uint8_t* wire, size_t len, JobParamsV4* job, std::string* error) {
    if (len != 136 && len != 138) {
        *error = "invalid V4 job wire length";
        return false;
    }
    Reader r(wire, len);
    if (!r.read_bytes(job->ancestor_header.data(), FULL_HEADER_BYTES)) { *error = r.error(); return false; }
    uint8_t device_byte = 0;
    if (!r.read_u32(&job->k) || !r.read_u16(&job->r) || !r.read_u8(&job->quant) || !r.read_u8(&device_byte) ||
        !r.read_u32(&job->b.num_rows) || !r.read_u8(&job->b.hash_id) || !r.read_u32(&job->b.tile_size) ||
        !r.read_u16(&job->experts) ||
        !r.read_u32(&job->a.num_rows) || !r.read_u8(&job->a.hash_id) || !r.read_u32(&job->a.tile_size)) {
        *error = r.error();
        return false;
    }
    if (job->quant != 0) { *error = "unsupported V4 Quant discriminant"; return false; }
    if (device_byte > 1) { *error = "unsupported V4 Device discriminant"; return false; }
    job->device = device_byte == 0 ? Device::H100 : Device::B200;
    if (hash_id_chunk_len(job->a.hash_id) == 0 || hash_id_chunk_len(job->b.hash_id) == 0) {
        *error = "unsupported V4 operand HashId";
        return false;
    }
    if (job->experts != 0) {
        job->has_moe = true;
        if (!r.read_u8(&job->hash_id_r) || !r.read_u8(&job->hash_id_o)) { *error = r.error(); return false; }
        if (hash_id_chunk_len(job->hash_id_r) == 0 || hash_id_chunk_len(job->hash_id_o) == 0) {
            *error = "unsupported V4 MoE HashId";
            return false;
        }
    } else {
        job->has_moe = false;
    }
    if (r.remaining() != 0) {
        *error = "trailing bytes in V4 job wire";
        return false;
    }
    return true;
}

bool parse_plain_v4(const uint8_t* data, size_t length, PlainProofV4* out, std::string* error) {
    if (data == nullptr || length == 0 || length > MAX_PROOF_BYTES) {
        *error = "V4 proof length is outside the bounded range";
        return false;
    }
    Reader r(data, length);
    uint64_t job_len = 0;
    if (!r.read_u64(&job_len) || (job_len != 136 && job_len != 138) || job_len > r.remaining()) {
        *error = "invalid V4 job wire length";
        return false;
    }
    std::vector<uint8_t> job_wire(static_cast<size_t>(job_len));
    if (!r.read_bytes(job_wire.data(), job_wire.size()) || !parse_job_wire(job_wire.data(), job_wire.size(), &out->job, error)) {
        if (error->empty()) *error = r.error();
        return false;
    }

    uint64_t chain_len = 0;
    if (!r.read_u64(&chain_len)) { *error = r.error(); return false; }
    if (chain_len > (STATE_WINDOW_DEPTH - 1) * FULL_HEADER_BYTES || chain_len % FULL_HEADER_BYTES != 0 ||
        chain_len > r.remaining()) {
        *error = "invalid V4 ancestor chain length";
        return false;
    }
    const size_t chain_count = static_cast<size_t>(chain_len / FULL_HEADER_BYTES);
    out->ancestor_chain.resize(chain_count);
    for (size_t i = 0; i < chain_count; ++i) {
        if (!r.read_bytes(out->ancestor_chain[i].data(), FULL_HEADER_BYTES)) { *error = r.error(); return false; }
    }

    const size_t chunk_a = hash_id_chunk_len(out->job.a.hash_id);
    const size_t chunk_b = hash_id_chunk_len(out->job.b.hash_id);
    if (!read_matrix_v4(&r, chunk_a, &out->values_a) ||
        !read_matrix_v4(&r, chunk_b, &out->values_b) ||
        !read_matrix_v4(&r, chunk_a, &out->scales_a) ||
        !read_matrix_v4(&r, chunk_b, &out->scales_b)) {
        *error = r.error();
        return false;
    }

    uint8_t moe_tag = 0;
    if (!r.read_u8(&moe_tag)) { *error = r.error(); return false; }
    if (moe_tag == 0) {
        out->has_moe = false;
    } else if (moe_tag == 1) {
        if (!out->job.has_moe) { *error = "MoE witness present without MoE params"; return false; }
        out->has_moe = true;
        if (!r.read_u16(&out->moe.w)) { *error = r.error(); return false; }
        uint64_t off_count = 0;
        if (!start_vec(&r, &off_count, 4, "MoE offsets exceed bounds")) { *error = r.error(); return false; }
        if (off_count != out->job.experts) { *error = "MoE offsets length must equal experts"; return false; }
        out->moe.offsets.resize(static_cast<size_t>(off_count));
        for (uint64_t i = 0; i < off_count; ++i) {
            if (!r.read_u32(&out->moe.offsets[static_cast<size_t>(i)])) { *error = r.error(); return false; }
        }
        if (!r.read_hash(&out->moe.offsets_root) ||
            !read_variable_merkle(&r, hash_id_chunk_len(out->job.hash_id_r), &out->moe.routing)) {
            *error = r.error();
            return false;
        }
    } else {
        *error = "invalid V4 moe_witness Option tag";
        return false;
    }
    if (r.remaining() != 0) {
        *error = "trailing bytes after PlainProofV4";
        return false;
    }
    return true;
}

// ---- Variable-chunk Merkle verification & byte extraction ----
struct MerkleNode {
    uint64_t index;
    Hash value;
};

bool compute_merkle_root_v4(const VariableMerkle& proof, const Hash& key, Hash* out, std::string* error) {
    if (proof.total_leaves == 0 || proof.leaf_indices.empty() ||
        proof.leaf_bytes.size() != proof.leaf_indices.size() * proof.chunk_len) {
        *error = "invalid V4 Merkle proof structure";
        return false;
    }
    for (size_t i = 0; i < proof.leaf_indices.size(); ++i) {
        if (proof.leaf_indices[i] >= proof.total_leaves) { *error = "Merkle leaf index out of bounds"; return false; }
        if (i != 0 && proof.leaf_indices[i - 1] >= proof.leaf_indices[i]) {
            *error = "Merkle leaf indices not strictly sorted";
            return false;
        }
    }
    if (proof.total_leaves == 1) {
        if (proof.leaf_indices.size() != 1 || proof.leaf_indices[0] != 0 || !proof.siblings.empty()) {
            *error = "invalid single-leaf V4 Merkle proof";
            return false;
        }
        *out = pearl_blake3::keyed_hash(proof.leaf_at(0), proof.chunk_len, key);
        return true;
    }

    std::vector<MerkleNode> current;
    current.reserve(proof.leaf_count());
    for (size_t i = 0; i < proof.leaf_count(); ++i) {
        current.push_back({proof.leaf_indices[i],
                           pearl_blake3::chunk_cv(proof.leaf_at(i), proof.chunk_len, proof.leaf_indices[i], key)});
    }
    size_t sib_pos = 0;
    uint64_t level_len = proof.total_leaves;
    while (level_len > 2) {
        std::vector<MerkleNode> next;
        next.reserve((current.size() + 1) / 2);
        for (size_t i = 0; i < current.size(); ++i) {
            const uint64_t idx = current[i].index;
            if ((idx & 1u) != 0 && i > 0 && current[i - 1].index == idx - 1) continue;
            if ((idx & 1u) == 0) {
                if (i + 1 < current.size() && current[i + 1].index == idx + 1) {
                    next.push_back({idx / 2, pearl_blake3::parent_cv(current[i].value, current[i + 1].value, key, false)});
                } else if (idx + 1 < level_len) {
                    if (sib_pos >= proof.siblings.size()) { *error = "Merkle proof missing right sibling"; return false; }
                    next.push_back({idx / 2, pearl_blake3::parent_cv(current[i].value, proof.siblings[sib_pos++], key, false)});
                } else {
                    next.push_back({idx / 2, current[i].value});
                }
            } else {
                if (sib_pos >= proof.siblings.size()) { *error = "Merkle proof missing left sibling"; return false; }
                next.push_back({idx / 2, pearl_blake3::parent_cv(proof.siblings[sib_pos++], current[i].value, key, false)});
            }
        }
        current.swap(next);
        level_len = level_len / 2 + level_len % 2;
    }

    Hash left{}, right{};
    bool has_left = false, has_right = false;
    for (const auto& node : current) {
        if (node.index == 0) { left = node.value; has_left = true; }
        else if (node.index == 1) { right = node.value; has_right = true; }
        else { *error = "invalid final Merkle node index"; return false; }
    }
    if (!has_left) {
        if (sib_pos >= proof.siblings.size()) { *error = "Merkle proof missing final left node"; return false; }
        left = proof.siblings[sib_pos++];
    }
    if (!has_right) {
        if (sib_pos >= proof.siblings.size()) { *error = "Merkle proof missing final right node"; return false; }
        right = proof.siblings[sib_pos++];
    }
    if (sib_pos != proof.siblings.size()) {
        *error = "Merkle proof has extra unused siblings";
        return false;
    }
    *out = pearl_blake3::parent_cv(left, right, key, true);
    return true;
}

Hash chunk_tree_root(const uint8_t* data, size_t len, size_t chunk_len, const Hash& key) {
    const size_t total = len == 0 ? 0 : (len + chunk_len - 1) / chunk_len;
    if (total <= 1) {
        std::vector<uint8_t> chunk(chunk_len, 0);
        if (len != 0) std::memcpy(chunk.data(), data, len);
        return pearl_blake3::keyed_hash(chunk.data(), chunk_len, key);
    }
    std::vector<Hash> layer;
    layer.reserve(total);
    std::vector<uint8_t> chunk(chunk_len, 0);
    for (size_t i = 0; i < total; ++i) {
        const size_t off = i * chunk_len;
        const size_t avail = off < len ? std::min(chunk_len, len - off) : 0;
        std::fill(chunk.begin(), chunk.end(), 0);
        if (avail != 0) std::memcpy(chunk.data(), data + off, avail);
        layer.push_back(pearl_blake3::chunk_cv(chunk.data(), chunk_len, i, key));
    }
    while (layer.size() > 2) {
        std::vector<Hash> next;
        next.reserve((layer.size() + 1) / 2);
        for (size_t i = 0; i < layer.size(); i += 2) {
            if (i + 1 == layer.size()) next.push_back(layer[i]);
            else next.push_back(pearl_blake3::parent_cv(layer[i], layer[i + 1], key, false));
        }
        layer.swap(next);
    }
    return pearl_blake3::parent_cv(layer[0], layer[1], key, true);
}

bool extract_merkle_bytes(const VariableMerkle& proof, uint64_t byte_start, size_t byte_len,
                          uint8_t* out, std::string* error) {
    if (byte_len == 0) return true;
    const uint64_t chunk = proof.chunk_len;
    uint64_t byte_end = 0;
    if (!checked_add_u64(byte_start, byte_len, &byte_end)) { *error = "byte span overflow"; return false; }
    const uint64_t first_leaf = byte_start / chunk;
    const uint64_t last_leaf = (byte_end - 1) / chunk;
    if (last_leaf >= proof.total_leaves) { *error = "extracted byte span exceeds tree"; return false; }
    size_t written = 0;
    for (uint64_t leaf = first_leaf; leaf <= last_leaf; ++leaf) {
        auto it = std::lower_bound(proof.leaf_indices.begin(), proof.leaf_indices.end(), leaf);
        if (it == proof.leaf_indices.end() || *it != leaf) {
            *error = "requested leaf missing from Merkle proof";
            return false;
        }
        const size_t pos = static_cast<size_t>(it - proof.leaf_indices.begin());
        const uint64_t leaf_start = leaf * chunk;
        const size_t copy_start = leaf == first_leaf ? static_cast<size_t>(byte_start - leaf_start) : 0;
        const size_t copy_end = leaf == last_leaf ? static_cast<size_t>(byte_end - leaf_start) : static_cast<size_t>(chunk);
        const size_t count = copy_end - copy_start;
        std::memcpy(out + written, proof.leaf_at(pos) + copy_start, count);
        written += count;
    }
    return written == byte_len;
}

std::vector<uint64_t> expected_leaf_indices_for_rows(const std::vector<uint32_t>& rows, uint64_t row_bytes, size_t chunk_len) {
    std::vector<uint64_t> leaves;
    for (uint32_t row : rows) {
        const uint64_t first = (static_cast<uint64_t>(row) * row_bytes) / chunk_len;
        const uint64_t last = ((static_cast<uint64_t>(row) + 1) * row_bytes - 1) / chunk_len;
        for (uint64_t l = first; l <= last; ++l) leaves.push_back(l);
    }
    std::sort(leaves.begin(), leaves.end());
    leaves.erase(std::unique(leaves.begin(), leaves.end()), leaves.end());
    return leaves;
}

bool blake_tree_block_bound(uint64_t raw_bytes, size_t chunk_len,
                            const std::vector<std::pair<uint64_t, uint64_t>>& opened_bytes,
                            uint64_t* blocks_out, std::string* error) {
    const uint64_t total_chunks = div_ceil_u64(raw_bytes, chunk_len);
    if (total_chunks == 0) { *error = "FP8 Blake3 tree has zero chunks"; return false; }
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(opened_bytes.size());
    for (const auto& r : opened_bytes) {
        if (r.first < r.second) {
            ranges.emplace_back(r.first / chunk_len, div_ceil_u64(r.second, chunk_len));
        }
    }
    std::sort(ranges.begin(), ranges.end());
    std::vector<std::pair<uint64_t, uint64_t>> merged;
    for (const auto& r : ranges) {
        if (r.second > total_chunks) { *error = "FP8 Blake3 opening exceeds tree"; return false; }
        if (!merged.empty() && r.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, r.second);
        } else {
            merged.push_back(r);
        }
    }
    const uint64_t chunk_blocks = chunk_len / pearl_blake3::BLOCK_LEN;
    uint64_t pow2 = 1;
    uint64_t depth = 0;
    while (pow2 < total_chunks) { pow2 <<= 1; ++depth; }
    uint64_t total = 0;
    for (const auto& r : merged) {
        const uint64_t term = (r.second - r.first) * (chunk_blocks + 1) + 2 * (depth + 1);
        if (!checked_add_u64(total, term, &total)) { *error = "Blake3 block bound overflow"; return false; }
    }
    *blocks_out = total;
    return true;
}

bool parse_axis_v4(const std::vector<uint32_t>& indices, uint32_t tile_size, uint32_t* base_out, std::string* error) {
    if (indices.empty() || tile_size == 0 || indices.size() != tile_size) {
        *error = "opened indices do not match tile cardinality";
        return false;
    }
    for (size_t i = 1; i < indices.size(); ++i) {
        if (indices[i - 1] >= indices[i]) { *error = "opened indices are not strictly increasing"; return false; }
    }
    const uint32_t base = indices[0];
    if (base % tile_size != 0) { *error = "tile base is not aligned to tile_size"; return false; }
    if (static_cast<uint64_t>(indices.back()) != static_cast<uint64_t>(base) + tile_size - 1) {
        *error = "opened indices are not consecutive";
        return false;
    }
    *base_out = base;
    return true;
}

// ---- Exact BF16 / FP8 / FMA / Norms / Matmul arithmetic ----
inline float bf16_to_f32(uint16_t bits) { return u2f(static_cast<uint32_t>(bits) << 16); }

inline bool f32_to_bf16(float x, uint16_t* out) {
    if (!is_finite_f32(x)) return false;
    const uint32_t bits = f2u(x);
    const uint16_t rounded = static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    if ((rounded & 0x7fffu) >= 0x7f80u) return false;
    *out = rounded;
    return true;
}

inline float fp8_to_f32(uint8_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
    const uint32_t exp = (bits >> 3) & 0x0fu;
    const uint32_t man = bits & 0x07u;
    uint32_t mag = 0;
    if (exp == 0) {
        if (man != 0) {
            const uint32_t shift = 3u - (31u - clz32(man));
            mag = ((121u - shift) << 23) | (((man << shift) & 0x07u) << 20);
        }
    } else {
        mag = ((exp + 120u) << 23) | (man << 20);
    }
    return u2f(sign | mag);
}

inline bool f32_to_fp8(float x, uint8_t* out) {
    if (!is_finite_f32(x)) return false;
    const uint32_t raw = f2u(x);
    const uint8_t sign = (raw >> 31) ? 0x80u : 0x00u;
    const uint32_t bits = raw & 0x7fffffffu;
    const int e = static_cast<int>(bits >> 23) - 127;
    uint32_t mag = 0;
    if (e < -6) {
        const float scaled = u2f(bits) * 512.0f;
        mag = static_cast<uint32_t>(scaled);
        const float frac = scaled - static_cast<float>(mag);
        if (frac > 0.5f || (frac == 0.5f && (mag & 1u))) ++mag;
    } else {
        uint32_t exp = static_cast<uint32_t>(e + 7);
        uint32_t mant = (bits & 0x7fffffu) >> 20;
        const uint32_t rem = bits & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u))) {
            if (++mant == 8u) { mant = 0; ++exp; }
        }
        mag = (exp > 15u || (exp == 15u && mant >= 7u)) ? 0x7eu : ((exp << 3) | mant);
    }
    *out = static_cast<uint8_t>(sign | mag);
    return true;
}

inline float next_up_f32(float x) {
    if (x == 0.0f) return u2f(1u);
    const uint32_t bits = f2u(x);
    return u2f(x > 0.0f ? bits + 1u : bits - 1u);
}

inline float next_down_f32(float x) {
    if (x == 0.0f) return u2f(0x80000001u);
    const uint32_t bits = f2u(x);
    return u2f(x > 0.0f ? bits - 1u : bits + 1u);
}

#if !defined(__FMA__) && !defined(__ARM_FEATURE_FMA)
inline double next_up_f64(double x) {
    if (x == 0.0) return u2d(1ull);
    const uint64_t bits = d2u(x);
    return u2d(x > 0.0 ? bits + 1ull : bits - 1ull);
}

inline double next_down_f64(double x) {
    if (x == 0.0) return u2d(0x8000000000000001ull);
    const uint64_t bits = d2u(x);
    return u2d(x > 0.0 ? bits - 1ull : bits + 1ull);
}
#endif

inline bool bf16_mul(uint16_t a, uint16_t b, uint16_t* out) {
    return f32_to_bf16(bf16_to_f32(a) * bf16_to_f32(b), out);
}

inline bool bf16_div(uint16_t a, uint16_t b, uint16_t* out) {
    return f32_to_bf16(bf16_to_f32(a) / bf16_to_f32(b), out);
}

inline uint16_t bf16_max(uint16_t a, uint16_t b) {
    return bf16_to_f32(a) >= bf16_to_f32(b) ? a : b;
}

inline bool bf16_fma(uint16_t a, uint16_t b, uint16_t c, uint16_t* out) {
    const double a64 = static_cast<double>(bf16_to_f32(a));
    const double b64 = static_cast<double>(bf16_to_f32(b));
    const double c64 = static_cast<double>(bf16_to_f32(c));
    const double p = a64 * b64;
    const double s = p + c64;
    const double t = s - c64;
    const double r = (p - t) + (c64 - (s - t));
    const float s32 = static_cast<float>(s);
    const double err = (s - static_cast<double>(s32)) + r;
    const bool fix = err != 0.0 && ((f2u(s32) & 1u) == 0) && is_finite_f32(s32);
    const float rounded = fix ? (err > 0.0 ? next_up_f32(s32) : next_down_f32(s32)) : s32;
    return f32_to_bf16(rounded, out);
}

#if !(defined(__AVX2__) && defined(__FMA__))
inline bool fp32_fma(float a, float b, float c, float* out) {
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
    const float rounded = std::fmaf(a, b, c);
    if (!is_finite_f32(rounded)) return false;
    *out = rounded;
    return true;
#else
    const double a64 = static_cast<double>(a);
    const double b64 = static_cast<double>(b);
    const double c64 = static_cast<double>(c);
    const double product = a64 * b64;
    const double total = product + c64;
    const double shift = total - c64;
    const double r = (product - shift) + (c64 - (total - shift));
    const uint64_t bits = d2u(total);
    const bool inexact_even = r != 0.0 && ((bits & 1ull) == 0) && is_finite_f64(total);
    const float rounded = inexact_even
        ? static_cast<float>(r > 0.0 ? next_up_f64(total) : next_down_f64(total))
        : static_cast<float>(total);
    if (!is_finite_f32(rounded)) return false;
    *out = rounded;
    return true;
#endif
}
#endif

inline uint64_t floor_sqrt_u64(uint64_t value) {
    if (value < (1ull << 52)) {
        uint64_t r = static_cast<uint64_t>(std::sqrt(static_cast<double>(value)));
        while ((r + 1ull) * (r + 1ull) <= value) ++r;
        while (r * r > value) --r;
        return r;
    }
    uint64_t root = 0;
    uint64_t bit = 1ull << 62;
    while (bit > value) bit >>= 2;
    while (bit != 0) {
        if (value >= root + bit) {
            value -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    return root;
}

bool rne_sqrt_hat(uint64_t s, int64_t e_max, int64_t wl2, uint64_t k, uint16_t* out) {
    auto cmp_shifted = [](uint64_t value, int64_t d, uint64_t c) -> int {
        if (value == 0) return -1;
        if (d >= 0) {
            if (d >= 64 || (d > 0 && (value >> (64 - d)) != 0)) return 1;
            const uint64_t lhs = value << d;
            return lhs < c ? -1 : (lhs > c ? 1 : 0);
        }
        const int64_t g = -d;
        if (g >= 64 || (c >> (64 - g)) != 0) return -1;
        const uint64_t rhs = c << g;
        return value < rhs ? -1 : (value > rhs ? 1 : 0);
    };
    auto bracket = [&](int64_t t, int64_t f, bool& lo_ok, bool& hi_ok) {
        const int64_t bottom = (t == 128 && f >= 2) ? 1 : 0;
        const int64_t b_lo = 4 * t - 2 + bottom;
        const int64_t b_hi = 4 * t + 2;
        const bool odd = (t & 1) != 0;
        const int64_t d = e_max + 4 - wl2 - 2 * f;
        const int hi = cmp_shifted(s, d, static_cast<uint64_t>(b_hi * b_hi) * k);
        hi_ok = hi < 0 || (hi == 0 && !odd);
        if (t == 0) { lo_ok = true; return; }
        const int lo = cmp_shifted(s, d, static_cast<uint64_t>(b_lo * b_lo) * k);
        lo_ok = lo > 0 || (lo == 0 && !odd);
    };
    const double log2y = (std::log2(static_cast<double>(s)) - std::log2(static_cast<double>(k)) +
                          static_cast<double>(e_max - 14 - wl2)) / 2.0;
    int64_t f = static_cast<int64_t>(std::floor(log2y));
    int64_t t = 0;
    if (f < 1) {
        f = 1;
        t = std::clamp<int64_t>(static_cast<int64_t>(std::llround(std::exp2(log2y) * 64.0)), 0, 128);
    } else {
        t = static_cast<int64_t>(std::llround(std::exp2(log2y - static_cast<double>(f)) * 128.0));
        if (t >= 256) { t = 128; ++f; }
        if (t < 128) t = 128;
    }
    for (int step = 0; step < 1024; ++step) {
        if (f > 254) break;
        bool lo_ok = false, hi_ok = false;
        bracket(t, f, lo_ok, hi_ok);
        if (lo_ok && hi_ok) {
            *out = static_cast<uint16_t>(t >= 128 ? (f << 7) + (t - 128) : t);
            return true;
        }
        if (!lo_ok) {
            if (--t == 127 && f >= 2) { t = 255; --f; }
        } else if (++t == 256) {
            t = 128; ++f;
        }
    }
    return false;
}

bool exact_row_norms(const int8_t* ints, const uint16_t* scales, uint32_t k,
                     uint16_t* l2_out, uint16_t* linf_out) {
    uint32_t ceil_log2_k = 0;
    while ((1ull << ceil_log2_k) < k) ++ceil_log2_k;
    if (ceil_log2_k > 27) return false;
    const uint32_t wl2 = 27u - ceil_log2_k;
    const uint32_t n_blocks = k / V4_BLOCK_SIZE;

    auto decode = [](uint16_t code, uint64_t* m, uint32_t* doubled_exp) {
        const uint32_t exp_field = (code & 0x7fffu) >> 7;
        *m = static_cast<uint64_t>(code & 0x7fu) + (exp_field == 0 ? 0ull : 128ull);
        *doubled_exp = 2u * std::max<uint32_t>(exp_field, 1u);
    };

    uint32_t e_max = 0;
    float linf_f = 0.0f;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        if (!is_finite_bf16(scales[b])) return false;
        unsigned amax = 0;
        for (size_t i = 0; i < V4_BLOCK_SIZE; ++i) {
            const int v = static_cast<int>(ints[b * V4_BLOCK_SIZE + i]);
            amax = std::max<unsigned>(amax, static_cast<unsigned>(v < 0 ? -v : v));
        }
        uint64_t m = 0;
        uint32_t doubled = 0;
        decode(scales[b], &m, &doubled);
        if (amax != 0 && m != 0) e_max = std::max(e_max, doubled);
        linf_f = std::max(linf_f, static_cast<float>(amax) * bf16_to_f32(scales[b] & 0x7fffu));
    }
    if (!f32_to_bf16(linf_f, linf_out)) return false;

    uint64_t sum = 0;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        uint64_t m = 0;
        uint32_t doubled = 0;
        decode(scales[b], &m, &doubled);
        uint64_t squares = 0;
        for (size_t i = 0; i < V4_BLOCK_SIZE; ++i) {
            const int v = static_cast<int>(ints[b * V4_BLOCK_SIZE + i]);
            squares += static_cast<uint64_t>(v * v);
        }
        const uint32_t shift = e_max > doubled ? e_max - doubled : 0;
        sum += shift >= 64 ? 0ull : ((m * m * squares) << wl2) >> shift;
    }
    uint16_t l2 = 0;
    if (sum != 0) {
        uint16_t claim = 0;
        if (!rne_sqrt_hat(sum, static_cast<int64_t>(e_max), static_cast<int64_t>(wl2), k, &claim)) return false;
        l2 = static_cast<uint16_t>((claim + 2u) & ~3u);
    }
    if (l2 >= 0x7f80u) return false;
    *l2_out = l2;
    return true;
}

// ---- FP8 GFloat & B200 / H100 matmul simulators ----
struct GFloat {
    bool sign;
    int32_t exponent;
    uint32_t significand;
};

struct Fp8DecodeTables {
    std::array<uint8_t, 256> sig{};
    std::array<int8_t, 256> exp{};
    std::array<int8_t, 256> sgn{};
    std::array<float, 256> abs_f32{};
    std::array<int8_t, 256> prod_log2_minus6{};
};

const Fp8DecodeTables& fp8_decode_tables() {
    static const Fp8DecodeTables t = [] {
        Fp8DecodeTables out{};
        for (int b = 0; b < 256; ++b) {
            const uint8_t u = static_cast<uint8_t>(b);
            const int exp_field = (u >> 3) & 0x0f;
            const uint8_t sig = static_cast<uint8_t>((u & 0x07u) | (exp_field ? 0x08u : 0u));
            out.sig[b] = sig;
            // Nonzero exponent is in [-6..+8]; zero uses -64 so any sum with
            // another entry stays in [-128..-56] without overflowing int8_t.
            out.exp[b] = sig == 0 ? static_cast<int8_t>(-64)
                                  : static_cast<int8_t>((exp_field ? exp_field : 1) - 7);
            out.sgn[b] = (u & 0x80u) ? static_cast<int8_t>(-1) : static_cast<int8_t>(1);
            out.abs_f32[b] = fp8_to_f32(static_cast<uint8_t>(u & 0x7fu));
        }
        out.prod_log2_minus6[0] = -64;
        for (uint32_t p = 1; p < 256; ++p) {
            out.prod_log2_minus6[p] = static_cast<int8_t>(static_cast<int>(31u - clz32(p)) - 6);
        }
        return out;
    }();
    return t;
}

struct DecodedFp8 {
    std::vector<uint8_t> sig;
    std::vector<int8_t> exp;
    std::vector<int8_t> sgn;
};

DecodedFp8 decode_fp8_array(const uint8_t* data, size_t len) {
    const auto& lut = fp8_decode_tables();
    DecodedFp8 d;
    d.sig.resize(len);
    d.exp.resize(len);
    d.sgn.resize(len);
    size_t i = 0;
#if defined(__AVX2__)
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_7f = _mm256_set1_epi8(0x7f);
    const __m256i v_0f = _mm256_set1_epi8(0x0f);
    const __m256i v_07 = _mm256_set1_epi8(0x07);
    const __m256i v_08 = _mm256_set1_epi8(0x08);
    const __m256i v_one = _mm256_set1_epi8(1);
    const __m256i v_seven = _mm256_set1_epi8(7);
    const __m256i v_neg64 = _mm256_set1_epi8(-64);
    for (; i + 32 <= len; i += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        const __m256i sgn = _mm256_or_si256(_mm256_cmpgt_epi8(v_zero, v), v_one);
        const __m256i mag = _mm256_and_si256(v, v_7f);
        const __m256i exp_field = _mm256_and_si256(_mm256_srli_epi16(mag, 3), v_0f);
        const __m256i is_norm = _mm256_cmpgt_epi8(exp_field, v_zero);
        const __m256i sig = _mm256_or_si256(_mm256_and_si256(mag, v_07), _mm256_and_si256(is_norm, v_08));
        const __m256i is_zero = _mm256_cmpeq_epi8(mag, v_zero);
        const __m256i exp_nz = _mm256_sub_epi8(_mm256_max_epi8(exp_field, v_one), v_seven);
        const __m256i exp = _mm256_blendv_epi8(exp_nz, v_neg64, is_zero);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d.sig.data() + i), sig);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d.exp.data() + i), exp);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d.sgn.data() + i), sgn);
    }
#endif
    for (; i < len; ++i) {
        const uint8_t b = data[i];
        d.sig[i] = lut.sig[b];
        d.exp[i] = lut.exp[b];
        d.sgn[i] = lut.sgn[b];
    }
    return d;
}

inline bool gfloat_from_f32(float value, GFloat* out) {
    if (!is_finite_f32(value)) return false;
    const uint32_t bits = f2u(value);
    const bool sign = (bits >> 31) != 0;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu);
    const uint32_t frac = bits & 0x7fffffu;
    if (exp == 0 && frac == 0) {
        *out = {sign, -133, 0};
        return true;
    }
    if (exp != 0) *out = {sign, exp - 127, 0x800000u | frac};
    else *out = {sign, 1 - 127, frac};
    return true;
}

inline bool gfloat_to_f32(const GFloat& g, float* out) {
    if (g.significand == 0) {
        *out = u2f(static_cast<uint32_t>(g.sign) << 31);
        return true;
    }
    int32_t exp = g.exponent + 127;
    if ((g.significand & 0x800000u) == 0) --exp;
    if (exp < 0 || exp >= 255) return false;
    const float v = u2f((static_cast<uint32_t>(g.sign) << 31) |
                        ((static_cast<uint32_t>(exp) & 0xffu) << 23) |
                        (g.significand & 0x7fffffu));
    if (!is_finite_f32(v)) return false;
    *out = v;
    return true;
}

inline GFloat normalize_windowed_acc(int64_t acc, int32_t max_exp, uint16_t sig_width) {
    constexpr uint16_t BASE_SIG = 24;
    const bool is_neg_shift = sig_width < BASE_SIG;
    const uint32_t diff = is_neg_shift ? (BASE_SIG - sig_width) : (sig_width - BASE_SIG);
    const int32_t width_i = static_cast<int32_t>(sig_width);

    const bool sign = acc < 0;
    uint32_t sig = static_cast<uint32_t>(sign ? -acc : acc);
    if (sig == 0) return {sign, FP8_PRODUCT_ZERO_EXP, 0};

    const int32_t width = 32 - static_cast<int32_t>(clz32(sig));
    int32_t exp = max_exp + width - width_i;
    if (width > width_i) sig >>= static_cast<uint32_t>(width - width_i);
    else sig <<= static_cast<uint32_t>(width_i - width);
    if (exp < FP32_MIN_NONZERO_EXP) {
        const int32_t shift = FP32_MIN_NONZERO_EXP - exp;
        sig = shift >= 32 ? 0u : (sig >> static_cast<uint32_t>(shift));
        exp = FP32_MIN_NONZERO_EXP;
    }
    sig = is_neg_shift ? (sig << diff) : (sig >> diff);
    if (sig == 0) return {sign, FP8_PRODUCT_ZERO_EXP, 0};
    return {sign, exp, sig};
}

GFloat windowed_group_sum(const GFloat* values, size_t count, uint16_t sig_width) {
    constexpr uint16_t BASE_SIG = 24;
    const bool is_neg_shift = sig_width < BASE_SIG;
    const uint32_t diff = is_neg_shift ? (BASE_SIG - sig_width) : (sig_width - BASE_SIG);

    bool any = false;
    int32_t max_exp = 0;
    for (size_t i = 0; i < count; ++i) {
        if (values[i].significand != 0 && (!any || values[i].exponent > max_exp)) {
            any = true;
            max_exp = values[i].exponent;
        }
    }
    if (!any) return {false, FP8_PRODUCT_ZERO_EXP, 0};

    int64_t acc = 0;
    for (size_t i = 0; i < count; ++i) {
        if (values[i].significand == 0) continue;
        const int32_t shift = max_exp - values[i].exponent;
        if (shift >= 32) continue;
        const uint32_t shifted = is_neg_shift ? (values[i].significand >> diff) : (values[i].significand << diff);
        const int64_t aligned = static_cast<int64_t>(shifted >> shift);
        acc += values[i].sign ? -aligned : aligned;
    }
    return normalize_windowed_acc(acc, max_exp, sig_width);
}

#if defined(__AVX2__)
// Exact 8-wide AVX2 RNE float32 -> BF16 conversion.  Returns false if any lane
// is non-finite or rounds to infinity.
inline bool f32_to_bf16_x8_avx2(__m256 v, uint16_t out[8]) {
    const __m256i raw = _mm256_castps_si256(v);
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    const __m256i nonfinite = _mm256_cmpeq_epi32(_mm256_and_si256(raw, exp_mask), exp_mask);
    if (_mm256_movemask_epi8(nonfinite) != 0) return false;
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(raw, 16), _mm256_set1_epi32(1));
    const __m256i rounded = _mm256_add_epi32(_mm256_add_epi32(raw, _mm256_set1_epi32(0x7fff)), lsb);
    const __m256i bf_nonfinite = _mm256_cmpeq_epi32(_mm256_and_si256(rounded, exp_mask), exp_mask);
    if (_mm256_movemask_epi8(bf_nonfinite) != 0) return false;
    const __m256i bf32 = _mm256_srli_epi32(rounded, 16);
    const __m128i lo = _mm256_castsi256_si128(bf32);
    const __m128i hi = _mm256_extracti128_si256(bf32, 1);
    const __m128i packed = _mm_packus_epi32(lo, hi);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), packed);
    return true;
}

// Exact 8-wide AVX2 RNE float32 -> FP8 E4M3FN conversion (matches scalar
// `f32_to_fp8` bit-for-bit across all finite floats including subnormals,
// ties-to-even, and clamping to +/-448.0 = 0x7e/0xfe).
inline bool f32_to_fp8_x8_avx2(__m256 v, uint8_t out[8]) {
    const __m256i raw = _mm256_castps_si256(v);
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    const __m256i nonfinite = _mm256_cmpeq_epi32(_mm256_and_si256(raw, exp_mask), exp_mask);
    if (_mm256_movemask_epi8(nonfinite) != 0) return false;

    const __m256i sign = _mm256_and_si256(_mm256_srli_epi32(raw, 24), _mm256_set1_epi32(0x80));
    const __m256i abs_bits = _mm256_and_si256(raw, _mm256_set1_epi32(0x7fffffff));
    const __m256 abs_f = _mm256_castsi256_ps(abs_bits);

    // Subnormal path (|x| < 2^-6, i.e., abs_bits < 0x3c800000): RNE(|x| * 512).
    const __m256 scaled = _mm256_mul_ps(abs_f, _mm256_set1_ps(512.0f));
    const __m256i sub_mag = _mm256_cvtps_epi32(
        _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));

    // Normal path (abs_bits >= 0x3c800000): add RNE bias, shift >> 20, subtract 120<<3, clamp to 0x7e.
    // Clamp abs_bits first so `abs_bits + 0x80000` never overflows int32 for huge floats.
    const __m256i norm_clamped = _mm256_min_epi32(abs_bits, _mm256_set1_epi32(0x43f00000));
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(norm_clamped, 20), _mm256_set1_epi32(1));
    const __m256i adj = _mm256_add_epi32(_mm256_add_epi32(norm_clamped, _mm256_set1_epi32(0x7ffff)), lsb);
    const __m256i norm_raw = _mm256_sub_epi32(_mm256_srli_epi32(adj, 20), _mm256_set1_epi32(120 << 3));
    const __m256i norm_mag = _mm256_min_epi32(norm_raw, _mm256_set1_epi32(0x7e));

    const __m256i is_sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x3c800000), abs_bits);
    const __m256i mag = _mm256_blendv_epi8(norm_mag, sub_mag, is_sub);
    const __m256i code32 = _mm256_or_si256(sign, mag);

    const __m128i lo = _mm256_castsi256_si128(code32);
    const __m128i hi = _mm256_extracti128_si256(code32, 1);
    const __m128i p16 = _mm_packus_epi32(lo, hi);
    const __m128i p8 = _mm_packus_epi16(p16, p16);
    std::memcpy(out, &p8, 8);
    return true;
}
#endif

// Exact 32-product FP8 windowed sum with optional f32 carry, templated on
// `SIG_WIDTH` (26 for B200, 14 for H100).  Bit-identical to
// `windowed_group_sum([carry?, prod_0..prod_31], SIG_WIDTH)`.
template <uint16_t SIG_WIDTH, bool WITH_CARRY>
inline GFloat windowed_dot32_fp8(const uint8_t* a_sig, const int8_t* a_exp, const int8_t* a_sgn,
                                 const uint8_t* b_sig, const int8_t* b_exp, const int8_t* b_sgn,
                                 const GFloat* carry) {
    constexpr uint16_t BASE_SIG = 24;
    constexpr bool IS_NEG_SHIFT = SIG_WIDTH < BASE_SIG;
    constexpr uint32_t DIFF = IS_NEG_SHIFT ? (BASE_SIG - SIG_WIDTH) : (SIG_WIDTH - BASE_SIG);
    // Product significand is `(sig_a * sig_b) << 17`, then shifted by DIFF:
    // B200 (26): << 19; H100 (14): << 7.
    constexpr int PROD_SHIFT = IS_NEG_SHIFT ? (17 - static_cast<int>(DIFF)) : (17 + static_cast<int>(DIFF));
    const bool has_carry = WITH_CARRY && carry && carry->significand != 0;

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
    const __m256i va_exp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_exp));
    const __m256i vb_exp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_exp));
    const __m256i vp_exp = _mm256_add_epi8(va_exp, vb_exp);

    __m128i m16 = _mm_max_epi8(_mm256_castsi256_si128(vp_exp), _mm256_extracti128_si256(vp_exp, 1));
    m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 8));
    m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 4));
    m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 2));
    m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 1));
    const int32_t max_prod_exp = static_cast<int8_t>(_mm_cvtsi128_si32(m16));
    if (max_prod_exp < -12) {
        if (!has_carry) return {false, FP8_PRODUCT_ZERO_EXP, 0};
        const uint32_t c_shifted = IS_NEG_SHIFT ? (carry->significand >> DIFF) : (carry->significand << DIFF);
        const int64_t acc = carry->sign ? -static_cast<int64_t>(c_shifted) : static_cast<int64_t>(c_shifted);
        return normalize_windowed_acc(acc, carry->exponent, SIG_WIDTH);
    }

    const int32_t max_exp = has_carry ? std::max(carry->exponent, max_prod_exp) : max_prod_exp;
    const __m256i v_sh8 = _mm256_sub_epi8(_mm256_set1_epi8(static_cast<int8_t>(max_exp)), vp_exp);
    const __m256i va_sgn = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_sgn));
    const __m256i vb_sgn = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_sgn));
    const uint32_t smask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_sign_epi8(va_sgn, vb_sgn)));
    const __m512i va_sig16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_sig)));
    const __m512i vb_sig16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_sig)));
    const __m512i prod16 = _mm512_mullo_epi16(va_sig16, vb_sig16);
    const __m512i zero512 = _mm512_setzero_si512();

    const __m512i p0 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(prod16)), PROD_SHIFT);
    const __m512i al0 = _mm512_srlv_epi32(p0, _mm512_cvtepu8_epi32(_mm256_castsi256_si128(v_sh8)));
    const __m512i s0 = _mm512_mask_sub_epi32(al0, static_cast<__mmask16>(smask), zero512, al0);

    const __m512i p1 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(prod16, 1)), PROD_SHIFT);
    const __m512i al1 = _mm512_srlv_epi32(p1, _mm512_cvtepu8_epi32(_mm256_extracti128_si256(v_sh8, 1)));
    const __m512i s1 = _mm512_mask_sub_epi32(al1, static_cast<__mmask16>(smask >> 16), zero512, al1);

    const __m512i acc16 = _mm512_add_epi32(s0, s1);
    const __m256i s8 = _mm256_add_epi32(_mm512_castsi512_si256(acc16), _mm512_extracti64x4_epi64(acc16, 1));
    const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
    const __m128i s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    int64_t acc = static_cast<int64_t>(_mm_cvtsi128_si32(s2)) + static_cast<int64_t>(_mm_extract_epi32(s2, 1));
#elif defined(__AVX2__)
    const __m256i va_exp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_exp));
    const __m256i vb_exp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_exp));
    const __m256i vp_exp = _mm256_add_epi8(va_exp, vb_exp);

    // Horizontal max across 32 signed int8 lanes.
    __m128i m16 = _mm_max_epi8(_mm256_castsi256_si128(vp_exp), _mm256_extracti128_si256(vp_exp, 1));
    m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 8));
    m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 4));
    m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 2));
    m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 1));
    const int32_t max_prod_exp = static_cast<int8_t>(_mm_cvtsi128_si32(m16));
    const bool any_prod = max_prod_exp >= -12;

    if (!any_prod) {
        if (!has_carry) return {false, FP8_PRODUCT_ZERO_EXP, 0};
        const uint32_t c_shifted = IS_NEG_SHIFT ? (carry->significand >> DIFF) : (carry->significand << DIFF);
        const int64_t acc = carry->sign ? -static_cast<int64_t>(c_shifted) : static_cast<int64_t>(c_shifted);
        return normalize_windowed_acc(acc, carry->exponent, SIG_WIDTH);
    }

    const int32_t max_exp = has_carry ? std::max(carry->exponent, max_prod_exp) : max_prod_exp;
    // For any finite carry (exponent <= 127) and nonzero FP8 product (exp in [-18, 16]),
    // `max_exp - prod_exp` is in [0, 145], so 8-bit modular subtraction produces the
    // exact unsigned shift in [0, 255]; zero products have `sig_a * sig_b == 0`.
    const __m256i v_sh8 = _mm256_sub_epi8(_mm256_set1_epi8(static_cast<int8_t>(max_exp)), vp_exp);

    const __m256i va_sig = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_sig));
    const __m256i vb_sig = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_sig));
    const __m256i va_sgn = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_sgn));
    const __m256i vb_sgn = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_sgn));
    const __m256i vp_sgn = _mm256_sign_epi8(va_sgn, vb_sgn);

    // 16-wide u16 multiplies (`sig_a * sig_b <= 225`) instead of 4x 32-bit multiplies.
    const __m256i prod16_lo = _mm256_mullo_epi16(
        _mm256_cvtepu8_epi16(_mm256_castsi256_si128(va_sig)),
        _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vb_sig)));
    const __m256i prod16_hi = _mm256_mullo_epi16(
        _mm256_cvtepu8_epi16(_mm256_extracti128_si256(va_sig, 1)),
        _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vb_sig, 1)));

    // Sum 4 chunks into a single int32 vector: max per-lane magnitude is
    // 4 * (225 << 19) = 471,859,200 < 2^29, and even 16 terms stay below INT32_MAX.
    auto accum_8 = [&](const __m128i p16, const __m128i sh8, const __m128i ps8, __m256i& acc32) {
        const __m256i prod = _mm256_slli_epi32(_mm256_cvtepu16_epi32(p16), PROD_SHIFT);
        const __m256i sh = _mm256_cvtepu8_epi32(sh8);
        const __m256i aligned = _mm256_srlv_epi32(prod, sh);
        const __m256i signed_v = _mm256_sign_epi32(aligned, _mm256_cvtepi8_epi32(ps8));
        acc32 = _mm256_add_epi32(acc32, signed_v);
    };

    const __m128i sh_lo = _mm256_castsi256_si128(v_sh8);
    const __m128i sh_hi = _mm256_extracti128_si256(v_sh8, 1);
    const __m128i ps_lo = _mm256_castsi256_si128(vp_sgn);
    const __m128i ps_hi = _mm256_extracti128_si256(vp_sgn, 1);

    __m256i acc32 = _mm256_setzero_si256();
    accum_8(_mm256_castsi256_si128(prod16_lo), sh_lo, ps_lo, acc32);
    accum_8(_mm256_extracti128_si256(prod16_lo, 1), _mm_srli_si128(sh_lo, 8), _mm_srli_si128(ps_lo, 8), acc32);
    accum_8(_mm256_castsi256_si128(prod16_hi), sh_hi, ps_hi, acc32);
    accum_8(_mm256_extracti128_si256(prod16_hi, 1), _mm_srli_si128(sh_hi, 8), _mm_srli_si128(ps_hi, 8), acc32);

    // 16 * (225 << 19) = 1,887,436,800 < INT32_MAX, so only the final 2 lanes need int64.
    const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc32), _mm256_extracti128_si256(acc32, 1));
    const __m128i s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
    int64_t acc = static_cast<int64_t>(_mm_cvtsi128_si32(s2)) + static_cast<int64_t>(_mm_extract_epi32(s2, 1));
#else
    int32_t max_prod_exp = -128;
    int8_t p_exp[32];
    for (size_t u = 0; u < 32; ++u) {
        const int8_t e = static_cast<int8_t>(a_exp[u] + b_exp[u]);
        p_exp[u] = e;
        if (e > max_prod_exp) max_prod_exp = e;
    }
    const bool any_prod = max_prod_exp >= -12;
    if (!any_prod) {
        if (!has_carry) return {false, FP8_PRODUCT_ZERO_EXP, 0};
        const uint32_t c_shifted = IS_NEG_SHIFT ? (carry->significand >> DIFF) : (carry->significand << DIFF);
        const int64_t acc = carry->sign ? -static_cast<int64_t>(c_shifted) : static_cast<int64_t>(c_shifted);
        return normalize_windowed_acc(acc, carry->exponent, SIG_WIDTH);
    }
    const int32_t max_exp = has_carry ? std::max(carry->exponent, max_prod_exp) : max_prod_exp;
    int64_t acc = 0;
    for (size_t u = 0; u < 32; ++u) {
        const int32_t sh = max_exp - static_cast<int32_t>(p_exp[u]);
        if (sh >= 32) continue;
        const uint32_t shifted = (static_cast<uint32_t>(a_sig[u]) * static_cast<uint32_t>(b_sig[u])) << PROD_SHIFT;
        const int64_t aligned = static_cast<int64_t>(shifted >> sh);
        acc += (a_sgn[u] != b_sgn[u]) ? -aligned : aligned;
    }
#endif

    if (has_carry) {
        const int32_t c_sh = max_exp - carry->exponent;
        if (c_sh < 32) {
            const uint32_t c_shifted = IS_NEG_SHIFT ? (carry->significand >> DIFF) : (carry->significand << DIFF);
            const int64_t c_aligned = static_cast<int64_t>(c_shifted >> c_sh);
            acc += carry->sign ? -c_aligned : c_aligned;
        }
    }
    return normalize_windowed_acc(acc, max_exp, SIG_WIDTH);
}

bool finite_f32_binade(float value, bool* nonzero, int32_t* binade) {
    if (!is_finite_f32(value)) return false;
    const uint32_t bits = f2u(value) & 0x7fffffffu;
    if (bits == 0) { *nonzero = false; return true; }
    *nonzero = true;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu);
    if (exp == 0) *binade = static_cast<int32_t>(31u - clz32(bits & 0x7fffffu)) - 149;
    else *binade = exp - 127;
    return true;
}

bool exact_f32_sum_binade(float a, float b, bool* nonzero, int32_t* binade) {
    if (!is_finite_f32(a) || !is_finite_f32(b)) return false;
    auto parts = [](float v, __int128* sig_out, int32_t* exp_out) {
        const uint32_t bits = f2u(v);
        const bool neg = (bits >> 31) != 0;
        const int32_t exp_field = static_cast<int32_t>((bits >> 23) & 0xffu);
        const uint32_t frac = bits & 0x7fffffu;
        uint32_t sig = exp_field == 0 ? frac : (0x800000u | frac);
        int32_t exp = exp_field == 0 ? -149 : (exp_field - 150);
        *sig_out = neg ? -static_cast<__int128>(sig) : static_cast<__int128>(sig);
        *exp_out = exp;
    };
    __int128 a_sig = 0, b_sig = 0;
    int32_t a_exp = 0, b_exp = 0;
    parts(a, &a_sig, &a_exp);
    parts(b, &b_sig, &b_exp);
    if (a_sig == 0) return finite_f32_binade(b, nonzero, binade);
    if (b_sig == 0) return finite_f32_binade(a, nonzero, binade);
    const int32_t exp = std::min(a_exp, b_exp);
    const uint32_t a_shift = static_cast<uint32_t>(a_exp - exp);
    const uint32_t b_shift = static_cast<uint32_t>(b_exp - exp);
    if (a_shift >= 104 || b_shift >= 104) return false;
    const __int128 sum = (a_sig << a_shift) + (b_sig << b_shift);
    if (sum == 0) { *nonzero = false; return true; }
    unsigned __int128 mag = sum < 0 ? static_cast<unsigned __int128>(-sum) : static_cast<unsigned __int128>(sum);
    const uint64_t hi = static_cast<uint64_t>(mag >> 64);
    const int32_t ilog2_mag = hi != 0 ? (127 - static_cast<int32_t>(clz64(hi)))
                                      : (63 - static_cast<int32_t>(clz64(static_cast<uint64_t>(mag))));
    *nonzero = true;
    *binade = exp + ilog2_mag;
    return true;
}

#if defined(__AVX2__)
// Direct int64 accumulator -> finite normal FP32 conversion for carry-free
// 32-product FP8 noise dot products.  Every nonzero 32-product FP8 sum has
// magnitude in [2^-43, 2^23], strictly inside normal FP32 range, so no
// subnormal/overflow path can trigger; bit-identical to
// `gfloat_to_f32(normalize_windowed_acc(acc, max_exp, SIG_WIDTH))` with `-0`
// canonicalized to `+0`.
template <uint16_t SIG_WIDTH>
inline float acc_to_f32_noise(int64_t acc, int32_t max_exp) {
    if (acc == 0) return 0.0f;
    const uint32_t sign_bit = acc < 0 ? 0x80000000u : 0u;
    uint32_t sig = static_cast<uint32_t>(acc < 0 ? -acc : acc);
    const int32_t width = 32 - static_cast<int32_t>(clz32(sig));
    constexpr int32_t WIDTH_I = static_cast<int32_t>(SIG_WIDTH);
    const int32_t exp = max_exp + width - WIDTH_I;
    if constexpr (SIG_WIDTH >= 24) {
        constexpr uint32_t DIFF = SIG_WIDTH - 24;
        if (width > WIDTH_I) sig >>= static_cast<uint32_t>(width - WIDTH_I);
        else sig <<= static_cast<uint32_t>(WIDTH_I - width);
        sig >>= DIFF;
    } else {
        constexpr uint32_t DIFF = 24 - SIG_WIDTH;
        if (width > WIDTH_I) sig >>= static_cast<uint32_t>(width - WIDTH_I);
        else sig <<= static_cast<uint32_t>(WIDTH_I - width);
        sig <<= DIFF;
    }
    return u2f(sign_bit | (static_cast<uint32_t>(exp + 127) << 23) | (sig & 0x7fffffu));
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
template <uint16_t SIG_WIDTH>
inline void noise_matmul_4rows_avx512(
    const uint8_t* es0, const int8_t* ee0, const int8_t* eg0,
    const uint8_t* es1, const int8_t* ee1, const int8_t* eg1,
    const uint8_t* es2, const int8_t* ee2, const int8_t* eg2,
    const uint8_t* es3, const int8_t* ee3, const int8_t* eg3,
    const DecodedFp8& df, size_t k,
    float* r0, float* r1, float* r2, float* r3) {
    constexpr int PROD_SHIFT = SIG_WIDTH < 24 ? (17 - static_cast<int>(24 - SIG_WIDTH))
                                              : (17 + static_cast<int>(SIG_WIDTH - 24));
    // AVX-512 provides 32 ZMM registers, so all 4 E rows stay live in registers
    // across the entire k loop with zero spills while F is decoded once per j.
    const __m512i e0_s16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(es0)));
    const __m512i e1_s16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(es1)));
    const __m512i e2_s16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(es2)));
    const __m512i e3_s16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(es3)));
    const __m256i ve0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ee0));
    const __m256i ve1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ee1));
    const __m256i ve2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ee2));
    const __m256i ve3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ee3));
    const __m256i vg0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(eg0));
    const __m256i vg1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(eg1));
    const __m256i vg2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(eg2));
    const __m256i vg3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(eg3));
    const __m512i zero512 = _mm512_setzero_si512();

    auto dot_one = [&](__m512i e_s16, __m256i ve, __m256i vg,
                       __m512i f_s16, __m256i vf_e, __m256i vf_g) -> float {
        const __m256i vp_e = _mm256_add_epi8(ve, vf_e);
        __m128i m16 = _mm_max_epi8(_mm256_castsi256_si128(vp_e), _mm256_extracti128_si256(vp_e, 1));
        m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 8));
        m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 4));
        m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 2));
        m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 1));
        const int32_t max_exp = static_cast<int8_t>(_mm_cvtsi128_si32(m16));
        if (max_exp < -12) return 0.0f;

        const __m256i v_sh8 = _mm256_sub_epi8(_mm256_set1_epi8(static_cast<int8_t>(max_exp)), vp_e);
        const uint32_t smask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_sign_epi8(vg, vf_g)));
        const __m512i prod16 = _mm512_mullo_epi16(e_s16, f_s16);

        const __m512i p0 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(prod16)), PROD_SHIFT);
        const __m512i al0 = _mm512_srlv_epi32(p0, _mm512_cvtepu8_epi32(_mm256_castsi256_si128(v_sh8)));
        const __m512i s0 = _mm512_mask_sub_epi32(al0, static_cast<__mmask16>(smask), zero512, al0);

        const __m512i p1 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(prod16, 1)), PROD_SHIFT);
        const __m512i al1 = _mm512_srlv_epi32(p1, _mm512_cvtepu8_epi32(_mm256_extracti128_si256(v_sh8, 1)));
        const __m512i s1 = _mm512_mask_sub_epi32(al1, static_cast<__mmask16>(smask >> 16), zero512, al1);

        const __m512i acc16 = _mm512_add_epi32(s0, s1);
        const __m256i s8 = _mm256_add_epi32(_mm512_castsi512_si256(acc16), _mm512_extracti64x4_epi64(acc16, 1));
        const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
        const __m128i s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        const int64_t acc = static_cast<int64_t>(_mm_cvtsi128_si32(s2)) + static_cast<int64_t>(_mm_extract_epi32(s2, 1));
        return acc_to_f32_noise<SIG_WIDTH>(acc, max_exp);
    };

    for (size_t j = 0; j < k; ++j) {
        const size_t fo = j * V4_RANK;
        const __m512i f_s16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(df.sig.data() + fo)));
        const __m256i vf_e = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(df.exp.data() + fo));
        const __m256i vf_g = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(df.sgn.data() + fo));
        r0[j] = dot_one(e0_s16, ve0, vg0, f_s16, vf_e, vf_g);
        r1[j] = dot_one(e1_s16, ve1, vg1, f_s16, vf_e, vf_g);
        r2[j] = dot_one(e2_s16, ve2, vg2, f_s16, vf_e, vf_g);
        r3[j] = dot_one(e3_s16, ve3, vg3, f_s16, vf_e, vf_g);
    }
}
#else
template <uint16_t SIG_WIDTH>
inline void noise_matmul_4rows_avx2(
    const uint8_t* es0, const int8_t* ee0, const int8_t* eg0,
    const uint8_t* es1, const int8_t* ee1, const int8_t* eg1,
    const uint8_t* es2, const int8_t* ee2, const int8_t* eg2,
    const uint8_t* es3, const int8_t* ee3, const int8_t* eg3,
    const DecodedFp8& df, size_t k,
    float* r0, float* r1, float* r2, float* r3) {
    constexpr int PROD_SHIFT = SIG_WIDTH < 24 ? (17 - static_cast<int>(24 - SIG_WIDTH))
                                              : (17 + static_cast<int>(SIG_WIDTH - 24));
    // Pre-unpack only the 4 E rows' 16-bit significands into stack L1 (256 B total)
    // instead of pinning 16 YMM registers across the loop (AVX2 has only 16 YMMs).
    alignas(32) uint16_t e_sig16[4][32];
    const uint8_t* es_ptrs[4] = {es0, es1, es2, es3};
    const int8_t*  ee_ptrs[4] = {ee0, ee1, ee2, ee3};
    const int8_t*  eg_ptrs[4] = {eg0, eg1, eg2, eg3};
    for (int u = 0; u < 4; ++u) {
        const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es_ptrs[u]));
        _mm256_store_si256(reinterpret_cast<__m256i*>(e_sig16[u]),      _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vs)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(e_sig16[u] + 16), _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vs, 1)));
    }

    auto dot_one = [&](int u, __m256i f_lo, __m256i f_hi, __m256i vf_e, __m256i vf_g) -> float {
        const __m256i vp_exp = _mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ee_ptrs[u])), vf_e);
        __m128i m16 = _mm_max_epi8(_mm256_castsi256_si128(vp_exp), _mm256_extracti128_si256(vp_exp, 1));
        m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 8));
        m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 4));
        m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 2));
        m16 = _mm_max_epi8(m16, _mm_srli_si128(m16, 1));
        const int32_t max_exp = static_cast<int8_t>(_mm_cvtsi128_si32(m16));
        if (max_exp < -12) return 0.0f;

        const __m256i v_sh8 = _mm256_sub_epi8(_mm256_set1_epi8(static_cast<int8_t>(max_exp)), vp_exp);
        const __m256i vp_sgn = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(eg_ptrs[u])), vf_g);
        const __m256i p_lo = _mm256_mullo_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(e_sig16[u])), f_lo);
        const __m256i p_hi = _mm256_mullo_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(e_sig16[u] + 16)), f_hi);

        const __m128i sh_lo = _mm256_castsi256_si128(v_sh8);
        const __m128i sh_hi = _mm256_extracti128_si256(v_sh8, 1);
        const __m128i ps_lo = _mm256_castsi256_si128(vp_sgn);
        const __m128i ps_hi = _mm256_extracti128_si256(vp_sgn, 1);
        auto accum = [&](__m128i p16, __m128i sh8, __m128i ps8, __m256i& acc32) {
            const __m256i prod = _mm256_slli_epi32(_mm256_cvtepu16_epi32(p16), PROD_SHIFT);
            const __m256i aligned = _mm256_srlv_epi32(prod, _mm256_cvtepu8_epi32(sh8));
            acc32 = _mm256_add_epi32(acc32, _mm256_sign_epi32(aligned, _mm256_cvtepi8_epi32(ps8)));
        };
        __m256i acc32 = _mm256_setzero_si256();
        accum(_mm256_castsi256_si128(p_lo), sh_lo, ps_lo, acc32);
        accum(_mm256_extracti128_si256(p_lo, 1), _mm_srli_si128(sh_lo, 8), _mm_srli_si128(ps_lo, 8), acc32);
        accum(_mm256_castsi256_si128(p_hi), sh_hi, ps_hi, acc32);
        accum(_mm256_extracti128_si256(p_hi, 1), _mm_srli_si128(sh_hi, 8), _mm_srli_si128(ps_hi, 8), acc32);

        const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc32), _mm256_extracti128_si256(acc32, 1));
        const __m128i s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        const int64_t acc = static_cast<int64_t>(_mm_cvtsi128_si32(s2)) + static_cast<int64_t>(_mm_extract_epi32(s2, 1));
        return acc_to_f32_noise<SIG_WIDTH>(acc, max_exp);
    };

    for (size_t j = 0; j < k; ++j) {
        const size_t fo = j * V4_RANK;
        const __m256i vf_s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(df.sig.data() + fo));
        const __m256i vf_e = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(df.exp.data() + fo));
        const __m256i vf_g = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(df.sgn.data() + fo));
        const __m256i f_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vf_s));
        const __m256i f_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vf_s, 1));
        r0[j] = dot_one(0, f_lo, f_hi, vf_e, vf_g);
        r1[j] = dot_one(1, f_lo, f_hi, vf_e, vf_g);
        r2[j] = dot_one(2, f_lo, f_hi, vf_e, vf_g);
        r3[j] = dot_one(3, f_lo, f_hi, vf_e, vf_g);
    }
}
#endif
#endif

bool noise_matmul_fp8(Device device, const uint8_t* e, const uint8_t* f,
                      size_t num_rows, size_t k, std::vector<float>* out) {
    const DecodedFp8 de = decode_fp8_array(e, num_rows * V4_RANK);
    const DecodedFp8 df = decode_fp8_array(f, k * V4_RANK);
    out->resize(num_rows * k);
    float* dst = out->data();
    // Process 4 rows of E per pass over F so each 32-byte F slice stays hot in L1
    // and is unpacked once across all 4 rows.
    size_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
    if (device == Device::B200) {
        for (; i + 4 <= num_rows; i += 4) {
            noise_matmul_4rows_avx512<B200_FP8_WIDTH>(
                de.sig.data() + (i + 0) * V4_RANK, de.exp.data() + (i + 0) * V4_RANK, de.sgn.data() + (i + 0) * V4_RANK,
                de.sig.data() + (i + 1) * V4_RANK, de.exp.data() + (i + 1) * V4_RANK, de.sgn.data() + (i + 1) * V4_RANK,
                de.sig.data() + (i + 2) * V4_RANK, de.exp.data() + (i + 2) * V4_RANK, de.sgn.data() + (i + 2) * V4_RANK,
                de.sig.data() + (i + 3) * V4_RANK, de.exp.data() + (i + 3) * V4_RANK, de.sgn.data() + (i + 3) * V4_RANK,
                df, k, dst + (i + 0) * k, dst + (i + 1) * k, dst + (i + 2) * k, dst + (i + 3) * k);
        }
    } else {
        for (; i + 4 <= num_rows; i += 4) {
            noise_matmul_4rows_avx512<H100_FP8_WIDTH>(
                de.sig.data() + (i + 0) * V4_RANK, de.exp.data() + (i + 0) * V4_RANK, de.sgn.data() + (i + 0) * V4_RANK,
                de.sig.data() + (i + 1) * V4_RANK, de.exp.data() + (i + 1) * V4_RANK, de.sgn.data() + (i + 1) * V4_RANK,
                de.sig.data() + (i + 2) * V4_RANK, de.exp.data() + (i + 2) * V4_RANK, de.sgn.data() + (i + 2) * V4_RANK,
                de.sig.data() + (i + 3) * V4_RANK, de.exp.data() + (i + 3) * V4_RANK, de.sgn.data() + (i + 3) * V4_RANK,
                df, k, dst + (i + 0) * k, dst + (i + 1) * k, dst + (i + 2) * k, dst + (i + 3) * k);
        }
    }
#elif defined(__AVX2__)
    if (device == Device::B200) {
        for (; i + 4 <= num_rows; i += 4) {
            noise_matmul_4rows_avx2<B200_FP8_WIDTH>(
                de.sig.data() + (i + 0) * V4_RANK, de.exp.data() + (i + 0) * V4_RANK, de.sgn.data() + (i + 0) * V4_RANK,
                de.sig.data() + (i + 1) * V4_RANK, de.exp.data() + (i + 1) * V4_RANK, de.sgn.data() + (i + 1) * V4_RANK,
                de.sig.data() + (i + 2) * V4_RANK, de.exp.data() + (i + 2) * V4_RANK, de.sgn.data() + (i + 2) * V4_RANK,
                de.sig.data() + (i + 3) * V4_RANK, de.exp.data() + (i + 3) * V4_RANK, de.sgn.data() + (i + 3) * V4_RANK,
                df, k, dst + (i + 0) * k, dst + (i + 1) * k, dst + (i + 2) * k, dst + (i + 3) * k);
        }
    } else {
        for (; i + 4 <= num_rows; i += 4) {
            noise_matmul_4rows_avx2<H100_FP8_WIDTH>(
                de.sig.data() + (i + 0) * V4_RANK, de.exp.data() + (i + 0) * V4_RANK, de.sgn.data() + (i + 0) * V4_RANK,
                de.sig.data() + (i + 1) * V4_RANK, de.exp.data() + (i + 1) * V4_RANK, de.sgn.data() + (i + 1) * V4_RANK,
                de.sig.data() + (i + 2) * V4_RANK, de.exp.data() + (i + 2) * V4_RANK, de.sgn.data() + (i + 2) * V4_RANK,
                de.sig.data() + (i + 3) * V4_RANK, de.exp.data() + (i + 3) * V4_RANK, de.sgn.data() + (i + 3) * V4_RANK,
                df, k, dst + (i + 0) * k, dst + (i + 1) * k, dst + (i + 2) * k, dst + (i + 3) * k);
        }
    }
#endif
    if (device == Device::B200) {
        for (; i < num_rows; ++i) {
            const size_t eo = i * V4_RANK;
            const uint8_t* e_sig = de.sig.data() + eo;
            const int8_t* e_exp = de.exp.data() + eo;
            const int8_t* e_sgn = de.sgn.data() + eo;
            float* out_row = dst + i * k;
            for (size_t j = 0; j < k; ++j) {
                const size_t fo = j * V4_RANK;
                float v = 0.0f;
                const GFloat g = windowed_dot32_fp8<B200_FP8_WIDTH, false>(
                    e_sig, e_exp, e_sgn,
                    df.sig.data() + fo, df.exp.data() + fo, df.sgn.data() + fo, nullptr);
                if (!gfloat_to_f32(g, &v)) return false;
                out_row[j] = v == 0.0f ? 0.0f : v;
            }
        }
    } else {
        for (; i < num_rows; ++i) {
            const size_t eo = i * V4_RANK;
            const uint8_t* e_sig = de.sig.data() + eo;
            const int8_t* e_exp = de.exp.data() + eo;
            const int8_t* e_sgn = de.sgn.data() + eo;
            float* out_row = dst + i * k;
            for (size_t j = 0; j < k; ++j) {
                const size_t fo = j * V4_RANK;
                float local = 0.0f;
                const GFloat g = windowed_dot32_fp8<H100_FP8_WIDTH, false>(
                    e_sig, e_exp, e_sgn,
                    df.sig.data() + fo, df.exp.data() + fo, df.sgn.data() + fo, nullptr);
                if (!gfloat_to_f32(g, &local)) return false;
                const float total = 0.0f + local;
                if (!is_finite_f32(total)) return false;
                out_row[j] = total == 0.0f ? 0.0f : total;
            }
        }
    }
    return true;
}

inline bool finish_noise_line_from_xof(const Hash& xof, uint8_t out[V4_RANK]) {
#if defined(__AVX2__)
    const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xof.data()));
    const __m256i vmag_b = _mm256_add_epi8(_mm256_and_si256(vx, _mm256_set1_epi8(0x7f)), _mm256_set1_epi8(1));
    const __m256i mag_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vmag_b));
    const __m256i mag_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vmag_b, 1));
    const __m256i sq_sum8 = _mm256_add_epi32(_mm256_madd_epi16(mag_lo, mag_lo), _mm256_madd_epi16(mag_hi, mag_hi));
    const __m128i sq4 = _mm_add_epi32(_mm256_castsi256_si128(sq_sum8), _mm256_extracti128_si256(sq_sum8, 1));
    const __m128i sq2 = _mm_add_epi32(sq4, _mm_srli_si128(sq4, 8));
    const __m128i sq1 = _mm_add_epi32(sq2, _mm_srli_si128(sq2, 4));
    const uint64_t sumsq = static_cast<uint64_t>(static_cast<uint32_t>(_mm_cvtsi128_si32(sq1)));
#else
    uint64_t sumsq = 0;
    for (size_t i = 0; i < V4_RANK; ++i) {
        const uint64_t mag = static_cast<uint64_t>(xof[i] & 0x7fu) + 1u;
        sumsq += mag * mag;
    }
#endif
    const uint64_t norm_scaled = floor_sqrt_u64(sumsq * 1024ull);
    uint16_t numer = 0, denom = 0, scale = 0;
    if (!f32_to_bf16(8192.0f, &numer) ||
        !f32_to_bf16(static_cast<float>(norm_scaled), &denom) ||
        !bf16_div(numer, denom, &scale)) {
        return false;
    }
    const float scale_f = bf16_to_f32(scale);
#if defined(__AVX2__)
    const __m256 v_scale = _mm256_set1_ps(scale_f);
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    const __m256i sign_bit = _mm256_set1_epi32(static_cast<int32_t>(0x80000000u));
    auto convert_8 = [&](const __m128i raw8, const __m128i mag8, uint8_t dst[8]) -> bool {
        const __m256i r32 = _mm256_cvtepu8_epi32(raw8);
        const __m256i m32 = _mm256_cvtepu8_epi32(mag8);
        const __m256i sgn = _mm256_slli_epi32(_mm256_and_si256(r32, _mm256_set1_epi32(0x80)), 24);
        const __m256 xf = _mm256_or_ps(_mm256_cvtepi32_ps(m32), _mm256_castsi256_ps(sgn));
        const __m256 prod = _mm256_mul_ps(xf, v_scale);
        const __m256i bits = _mm256_castps_si256(prod);
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(bits, exp_mask), exp_mask)) != 0) return false;
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
        const __m256i rounded = _mm256_add_epi32(_mm256_add_epi32(bits, _mm256_set1_epi32(0x7fff)), lsb);
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(rounded, exp_mask), exp_mask)) != 0) return false;
        const __m256 bf_as_f32 = _mm256_castsi256_ps(_mm256_and_si256(rounded, _mm256_set1_epi32(static_cast<int32_t>(0xffff0000u))));
        (void)sign_bit;
        return f32_to_fp8_x8_avx2(bf_as_f32, dst);
    };
    const __m128i x_lo = _mm256_castsi256_si128(vx);
    const __m128i x_hi = _mm256_extracti128_si256(vx, 1);
    const __m128i m_lo = _mm256_castsi256_si128(vmag_b);
    const __m128i m_hi = _mm256_extracti128_si256(vmag_b, 1);
    if (!convert_8(x_lo, m_lo, out) ||
        !convert_8(_mm_srli_si128(x_lo, 8), _mm_srli_si128(m_lo, 8), out + 8) ||
        !convert_8(x_hi, m_hi, out + 16) ||
        !convert_8(_mm_srli_si128(x_hi, 8), _mm_srli_si128(m_hi, 8), out + 24)) {
        return false;
    }
    return true;
#else
    for (size_t i = 0; i < V4_RANK; ++i) {
        // |xi| in [1..128] is exact in BF16 (<= 7 significand bits).
        const int xi = ((xof[i] & 0x80u) ? -1 : 1) * static_cast<int>((xof[i] & 0x7fu) + 1u);
        uint16_t entry = 0;
        if (!f32_to_bf16(static_cast<float>(xi) * scale_f, &entry) ||
            !f32_to_fp8(bf16_to_f32(entry), &out[i])) {
            return false;
        }
    }
    return true;
#endif
}

bool sample_noise_lines(const Hash& line_key, uint8_t side, uint8_t factor,
                        const uint32_t* lines, size_t count, uint8_t* out) {
    constexpr size_t BATCH = 64;
    Hash xofs[BATCH];
    for (size_t base = 0; base < count; base += BATCH) {
        const size_t n = std::min(BATCH, count - base);
        if (lines) {
            pearl_blake3::keyed_hash_noise_batch(side, factor, lines + base, n, line_key, xofs);
        } else {
            uint32_t seq[BATCH];
            for (size_t b = 0; b < n; ++b) seq[b] = static_cast<uint32_t>(base + b);
            pearl_blake3::keyed_hash_noise_batch(side, factor, seq, n, line_key, xofs);
        }
        for (size_t b = 0; b < n; ++b) {
            if (!finish_noise_line_from_xof(xofs[b], out + (base + b) * V4_RANK)) {
                return false;
            }
        }
    }
    return true;
}

struct BuiltSide {
    std::vector<uint16_t> clean;
    std::vector<uint8_t> noised;
    std::vector<uint16_t> alpha;
    std::vector<uint16_t> l2;
};

bool open_and_noisy_quantize_side(Device device, uint32_t k,
                                  const std::vector<uint8_t>& values_bytes,
                                  const std::vector<uint8_t>& scales_bytes,
                                  const std::vector<uint32_t>& row_indices,
                                  uint8_t side_id, const Hash& e_key, const Hash& f_key,
                                  BuiltSide* out, std::string* error) {
    const size_t num_rows = row_indices.size();
    const size_t n_blocks = k / V4_BLOCK_SIZE;
    if (values_bytes.size() != num_rows * k || scales_bytes.size() != num_rows * n_blocks * 2) {
        *error = "prequant strip size mismatch";
        return false;
    }
    std::vector<int8_t> ints(num_rows * k);
    for (size_t i = 0; i < ints.size(); ++i) ints[i] = static_cast<int8_t>(values_bytes[i]);
    std::vector<uint16_t> scales(num_rows * n_blocks);
    for (size_t i = 0; i < scales.size(); ++i) {
        scales[i] = static_cast<uint16_t>(scales_bytes[2 * i]) |
                    (static_cast<uint16_t>(scales_bytes[2 * i + 1]) << 8);
        if (!is_finite_bf16(scales[i])) { *error = "non-finite BF16 scale"; return false; }
    }

    out->clean.resize(num_rows * k);
    for (size_t i = 0; i < num_rows; ++i) {
        const int8_t* int_row = ints.data() + i * k;
        const uint16_t* scale_row = scales.data() + i * n_blocks;
        uint16_t* clean_row = out->clean.data() + i * k;
        for (size_t blk = 0; blk < n_blocks; ++blk) {
            const float sc = bf16_to_f32(scale_row[blk]);
            const size_t base = blk * V4_BLOCK_SIZE;
#if defined(__AVX2__)
            const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(int_row + base));
            const __m256 vf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8)), _mm256_set1_ps(sc));
            if (!f32_to_bf16_x8_avx2(vf, clean_row + base)) {
                *error = "non-finite opened prequant BF16 value";
                return false;
            }
#else
            for (size_t u = 0; u < V4_BLOCK_SIZE; ++u) {
                const float val = static_cast<float>(int_row[base + u]) * sc;
                if (!f32_to_bf16(val, &clean_row[base + u])) {
                    *error = "non-finite opened prequant BF16 value";
                    return false;
                }
            }
#endif
        }
    }

    std::vector<std::pair<uint16_t, uint16_t>> norms(num_rows);
    for (size_t i = 0; i < num_rows; ++i) {
        if (!exact_row_norms(ints.data() + i * k, scales.data() + i * n_blocks, k, &norms[i].first, &norms[i].second)) {
            *error = "exact_row_norms failed";
            return false;
        }
    }

    std::vector<uint8_t> e_noise(num_rows * V4_RANK);
    if (!sample_noise_lines(e_key, side_id, 0, row_indices.data(), num_rows, e_noise.data())) {
        *error = "E noise line generation failed";
        return false;
    }
    std::vector<uint8_t> f_noise(static_cast<size_t>(k) * V4_RANK);
    if (!sample_noise_lines(f_key, side_id, 1, nullptr, k, f_noise.data())) {
        *error = "F noise line generation failed";
        return false;
    }
    std::vector<float> noise;
    if (!noise_matmul_fp8(device, e_noise.data(), f_noise.data(), num_rows, k, &noise)) {
        *error = "FP8 noise matmul failed";
        return false;
    }

    uint16_t floor_bits = 0, max_e4m3 = 0, delta_r = 0, delta_over_std = 0;
    const double delta = device_delta(device);
    const double sqrt_r = std::sqrt(static_cast<double>(V4_RANK));
    if (!f32_to_bf16(0x1p-32f, &floor_bits) ||
        !f32_to_bf16(448.0f, &max_e4m3) ||
        !f32_to_bf16(static_cast<float>(delta * sqrt_r), &delta_r) ||
        !f32_to_bf16(static_cast<float>(delta * sqrt_r / (256.0 * 256.0)), &delta_over_std)) {
        *error = "failed to derive V4 quantization constants";
        return false;
    }

    out->alpha.resize(num_rows);
    out->l2.resize(num_rows);
    std::vector<float> scaled_rms(num_rows);
    std::vector<float> mixed(num_rows * k);

    for (size_t i = 0; i < num_rows; ++i) {
        const uint16_t l2 = bf16_max(norms[i].first, floor_bits);
        const uint16_t linf = bf16_max(norms[i].second, floor_bits);
        uint16_t bound = 0, alpha = 0, alpha_l2 = 0, beta = 0;
        if (!bf16_fma(delta_r, l2, linf, &bound) ||
            !bf16_div(max_e4m3, bound, &alpha) ||
            !bf16_mul(alpha, l2, &alpha_l2) ||
            !bf16_mul(alpha_l2, delta_over_std, &beta)) {
            *error = "row scale derivation overflow";
            return false;
        }
        out->alpha[i] = alpha;
        out->l2[i] = l2;
        const float alpha_f = bf16_to_f32(alpha);
        const float beta_f = bf16_to_f32(beta);
        scaled_rms[i] = alpha_f * bf16_to_f32(l2);
        if (!is_finite_f32(scaled_rms[i]) || scaled_rms[i] < 4.0f) {
            *error = "downscaling requires finite scaled_rms >= 4";
            return false;
        }
        const int8_t* int_row = ints.data() + i * k;
        const uint16_t* scale_row = scales.data() + i * n_blocks;
        const float* noise_row = noise.data() + i * k;
        float* mixed_row = mixed.data() + i * k;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 v_beta = _mm256_set1_ps(beta_f);
        const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
        for (size_t blk = 0; blk < n_blocks; ++blk) {
            const float alpha_sc = alpha_f * bf16_to_f32(scale_row[blk]);
            const size_t base = blk * V4_BLOCK_SIZE;
            const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(int_row + base));
            const __m256 sig = _mm256_mul_ps(_mm256_set1_ps(alpha_sc), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8)));
            const __m256 res = _mm256_fmadd_ps(v_beta, _mm256_loadu_ps(noise_row + base), sig);
            const __m256i nonfin = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(res), exp_mask), exp_mask);
            if (_mm256_movemask_epi8(nonfin) != 0) {
                *error = "mixed value overflow";
                return false;
            }
            _mm256_storeu_ps(mixed_row + base, res);
        }
#else
        for (size_t blk = 0; blk < n_blocks; ++blk) {
            const float alpha_sc = alpha_f * bf16_to_f32(scale_row[blk]);
            const size_t base = blk * V4_BLOCK_SIZE;
            for (size_t u = 0; u < V4_BLOCK_SIZE; ++u) {
                const float signal = alpha_sc * static_cast<float>(int_row[base + u]);
                if (!fp32_fma(beta_f, noise_row[base + u], signal, &mixed_row[base + u])) {
                    *error = "mixed value overflow";
                    return false;
                }
            }
        }
#endif
    }

    // Downscale rewrite.
    const auto gs_pair = device_downscale_g(device);
    out->noised.resize(num_rows * k);
    for (size_t i = 0; i < num_rows; ++i) {
        const int exp_unbiased = static_cast<int>((f2u(scaled_rms[i]) >> 23) & 0xffu) - 127 - 9 + 7;
        if (exp_unbiased < 0 || exp_unbiased > 14) { *error = "downscale safe exponent out of range"; return false; }
        const float g_val = scaled_rms[i] >= 8.0f ? gs_pair.first : gs_pair.second;
        uint8_t gs_magn = 0;
        if (!f32_to_fp8(g_val * scaled_rms[i], &gs_magn)) { *error = "downscale bound overflow"; return false; }
        const uint8_t exp_shifted = static_cast<uint8_t>(exp_unbiased) << 3;
        const float* mixed_row = mixed.data() + i * k;
        uint8_t* noised_row = out->noised.data() + i * k;
#if defined(__AVX2__)
        for (size_t j = 0; j < k; j += 8) {
            uint8_t codes[8];
            if (!f32_to_fp8_x8_avx2(_mm256_loadu_ps(mixed_row + j), codes)) {
                *error = "mixed quantization failed";
                return false;
            }
            const bool coin0 = ((f2u(mixed_row[j]) >> 8) & 0x7fu) < 112u;
            const bool coin1 = ((f2u(mixed_row[j + 4]) >> 8) & 0x7fu) < 112u;
            if (coin0) {
                for (size_t u = 0; u < 4; ++u) {
                    const uint8_t code = codes[u];
                    noised_row[j + u] = (code & 0x7fu) < gs_magn
                        ? static_cast<uint8_t>((code & 0x80u) | exp_shifted | ((code & 0x07u) | 1u))
                        : code;
                }
            } else {
                std::memcpy(noised_row + j, codes, 4);
            }
            if (coin1) {
                for (size_t u = 4; u < 8; ++u) {
                    const uint8_t code = codes[u];
                    noised_row[j + u] = (code & 0x7fu) < gs_magn
                        ? static_cast<uint8_t>((code & 0x80u) | exp_shifted | ((code & 0x07u) | 1u))
                        : code;
                }
            } else {
                std::memcpy(noised_row + j + 4, codes + 4, 4);
            }
        }
#else
        for (size_t j = 0; j < k; ++j) {
            uint8_t code = 0;
            if (!f32_to_fp8(mixed_row[j], &code)) { *error = "mixed quantization failed"; return false; }
            const uint32_t coin_field = (f2u(mixed_row[j - (j % 4)]) >> 8) & 0x7fu;
            if ((code & 0x7fu) < gs_magn && coin_field < 112u) {
                noised_row[j] = static_cast<uint8_t>((code & 0x80u) | exp_shifted | ((code & 0x07u) | 1u));
            } else {
                noised_row[j] = code;
            }
        }
#endif
    }
    return true;
}

// ---- Jackpot policy (v1.6.2+, tau_pred = 16) ----
inline uint64_t sig_width_u64(uint64_t sp) {
    return sp == 0 ? 0 : static_cast<uint64_t>(64 - clz64(sp));
}

// 256-byte guess table over normalized `[32768, 65535]`: consecutive entries of
// `LOG_BOUNDS` are spaced by at least 356 > 128, so each 128-wide bucket spans
// at most one boundary and `idx` needs only a single conditional increment.
inline const std::array<uint8_t, 256>& log2_guess_table() {
    static const std::array<uint8_t, 256> t = [] {
        std::array<uint8_t, 256> out{};
        for (size_t b = 0; b < 256; ++b) {
            const uint64_t val = 32768ull + (b << 7);
            size_t idx = 0;
            while (idx + 1 < 64 && LOG_BOUNDS[idx + 1] <= val) ++idx;
            out[b] = static_cast<uint8_t>(idx);
        }
        return out;
    }();
    return t;
}

inline uint64_t log2_fixed(uint64_t n) {
    if (n == 0) return 0;
    const uint64_t w = sig_width_u64(n) - 1;
    const uint64_t normalized = n << (15 - w);
    const auto& guess = log2_guess_table();
    size_t idx = guess[(normalized - 32768ull) >> 7];
    idx += (idx + 1 < 64 && LOG_BOUNDS[idx + 1] <= normalized) ? 1u : 0u;
    return 64 * w + static_cast<uint64_t>(idx);
}

inline void bf16_e_star_m(uint16_t code, uint64_t* e_star, uint64_t* m) {
    const uint64_t exp = (code >> 7) & 0xffu;
    const uint64_t mant = code & 0x7fu;
    if (exp == 0) { *e_star = 1; *m = mant; }
    else { *e_star = exp; *m = 128 + mant; }
}

struct RowLambdaCtx {
    uint64_t ae = 0;
    uint64_t am = 0;
    uint64_t sigma_norm = 0;
    uint64_t sigma_norm_sq = 0;
    uint64_t sigma_enc = 0;
    uint64_t lambda_noise = 0;

    static RowLambdaCtx make(Device device, uint16_t alpha, uint16_t l2f) {
        RowLambdaCtx c;
        uint64_t le = 0, lm = 0;
        bf16_e_star_m(alpha, &c.ae, &c.am);
        bf16_e_star_m(l2f, &le, &lm);
        const uint64_t sigma_prod = c.am * lm;
        const uint64_t sigma_wide = sigma_prod >= (1ull << 15) ? 1ull : 0ull;
        c.sigma_norm = sigma_prod << (1 - sigma_wide);
        c.sigma_norm_sq = c.sigma_norm * c.sigma_norm;
        c.sigma_enc = c.ae + le + sigma_wide + device_sigma_enc_offset(device);
        c.lambda_noise = 128 * c.sigma_enc - 2624 + log2_fixed(c.sigma_norm_sq >> 17);
        return c;
    }

    inline uint32_t eval(uint16_t x) const {
        const uint32_t exp_raw = (x >> 7) & 0xffu;
        uint64_t xe, x_norm, w;
        if (__builtin_expect(exp_raw != 0, 1)) {
            // Fast path for normal BF16: `am` and `xm` are both in [128, 255],
            // so `prod = am * xm` is in [16384, 65025] and `w` is 15 or 16 (no clz).
            xe = exp_raw;
            const uint64_t prod = am * static_cast<uint64_t>(128u | (x & 0x7fu));
            const uint64_t wide = prod >> 15;
            w = 15u + wide;
            x_norm = prod << (1u - wide);
        } else {
            const uint64_t xm = x & 0x7fu;
            if (xm == 0) return static_cast<uint32_t>(lambda_noise);
            xe = 1;
            const uint64_t prod = am * xm;
            w = sig_width_u64(prod);
            x_norm = prod << (16 - w);
        }
        const uint64_t x_enc = ae + xe - 1 + w;
        const bool x_dom = x_enc >= sigma_enc;
        const uint64_t gap = x_dom ? (x_enc - sigma_enc) : (sigma_enc - x_enc);
        const uint64_t x_norm_sq = x_norm * x_norm;
        const uint64_t big_sq = x_dom ? x_norm_sq : sigma_norm_sq;
        const uint64_t small_sq = x_dom ? sigma_norm_sq : x_norm_sq;
        const uint64_t sum_sq = gap >= FAR_GAP ? big_sq : (big_sq + (small_sq >> (2 * gap)));
        return static_cast<uint32_t>(128 * (x_dom ? x_enc : sigma_enc) - 2624 + log2_fixed(sum_sq >> 17));
    }
};

uint64_t grid_exponent_from_binades(Device device, bool has_z, int32_t z_exp, bool has_m, int32_t m_exp) {
    if (!has_z && !has_m) return 0;
    const int64_t z_q = static_cast<int64_t>(z_exp) - static_cast<int64_t>(device_fp8_window_bits(device));
    const int64_t m_q = static_cast<int64_t>(m_exp) - M_WINDOW_BITS;
    const int64_t q = (has_z && has_m) ? std::max(z_q, m_q) : (has_z ? z_q : m_q);
    const int64_t encoded = q + GRID_EXPONENT_BIAS;
    return encoded > 0 ? static_cast<uint64_t>(encoded) : 0;
}

bool evaluate_jackpot_policy(Device device, const BuiltSide& a, const BuiltSide& b,
                             uint32_t k, uint32_t h, uint32_t w,
                             std::array<uint8_t, 64>* msg_out, std::string* error) {
    const double delta = device_delta(device);
    const double tau_idle = 8.0;

    // Check 1: entry liveness (<= 1/64 dead entries per side).
    auto check_liveness = [&](const BuiltSide& side) -> bool {
        uint64_t dead = 0;
        const size_t rows = side.l2.size();
        for (size_t i = 0; i < rows; ++i) {
            const double dead_bound = tau_idle * delta * static_cast<double>(bf16_to_f32(side.l2[i]));
            for (size_t u = 0; u < k; ++u) {
                const double x = std::fabs(static_cast<double>(bf16_to_f32(side.clean[i * k + u])));
                if (x >= dead_bound) ++dead;
            }
        }
        return dead * 64ull <= static_cast<uint64_t>(side.clean.size());
    };
    if (!check_liveness(a) || !check_liveness(b)) {
        *error = "jackpot policy rejected: entry liveness";
        return false;
    }

    // Check 2: noise floor.
    for (size_t i = 0; i < h; ++i) {
        const double sigma = delta * static_cast<double>(bf16_to_f32(a.alpha[i])) * static_cast<double>(bf16_to_f32(a.l2[i]));
        if (sigma < delta * 4.0) { *error = "jackpot policy rejected: A noise floor"; return false; }
    }
    for (size_t j = 0; j < w; ++j) {
        const double sigma = delta * static_cast<double>(bf16_to_f32(b.alpha[j])) * static_cast<double>(bf16_to_f32(b.l2[j]));
        if (sigma < delta * 8.0) { *error = "jackpot policy rejected: B noise floor"; return false; }
    }

    // Precompute lambda scores for checks 3 & 4 (row constants hoisted).
    std::vector<uint32_t> a_lambda(static_cast<size_t>(h) * k);
    std::vector<uint32_t> a_lambda_noise(h);
    for (size_t i = 0; i < h; ++i) {
        if ((a.alpha[i] & 0x7f80u) == 0 || (a.l2[i] & 0x7f80u) == 0) {
            *error = "non-normal alpha or l2 on side A";
            return false;
        }
        const RowLambdaCtx ctx = RowLambdaCtx::make(device, a.alpha[i], a.l2[i]);
        a_lambda_noise[i] = static_cast<uint32_t>(ctx.lambda_noise);
        const uint16_t* clean_row = a.clean.data() + i * k;
        uint32_t* lam_row = a_lambda.data() + i * k;
        for (size_t u = 0; u < k; ++u) lam_row[u] = ctx.eval(clean_row[u]);
    }
    std::vector<uint32_t> b_lambda(static_cast<size_t>(w) * k);
    std::vector<uint32_t> b_lambda_noise(w);
    for (size_t j = 0; j < w; ++j) {
        if ((b.alpha[j] & 0x7f80u) == 0 || (b.l2[j] & 0x7f80u) == 0) {
            *error = "non-normal alpha or l2 on side B";
            return false;
        }
        const RowLambdaCtx ctx = RowLambdaCtx::make(device, b.alpha[j], b.l2[j]);
        b_lambda_noise[j] = static_cast<uint32_t>(ctx.lambda_noise);
        const uint16_t* clean_row = b.clean.data() + j * k;
        uint32_t* lam_row = b_lambda.data() + j * k;
        for (size_t u = 0; u < k; ++u) lam_row[u] = ctx.eval(clean_row[u]);
    }

    // Check 3: replay A' @ B'^T and count skippable summands.
    const auto& lut = fp8_decode_tables();
    const DecodedFp8 da = decode_fp8_array(a.noised.data(), a.noised.size());
    const DecodedFp8 db = decode_fp8_array(b.noised.data(), b.noised.size());
    std::vector<float> acc(static_cast<size_t>(h) * w, 0.0f);
    uint64_t skippable = 0;
    const uint64_t skip_budget = (static_cast<uint64_t>(k) * h * w) / 20ull;

    if (device == Device::B200) {
        std::vector<float> a_abs(static_cast<size_t>(h) * k);
        std::vector<float> b_abs(static_cast<size_t>(w) * k);
        for (size_t idx = 0; idx < a_abs.size(); ++idx) a_abs[idx] = lut.abs_f32[a.noised[idx]];
        for (size_t idx = 0; idx < b_abs.size(); ++idx) b_abs[idx] = lut.abs_f32[b.noised[idx]];

        for (size_t i = 0; i < h; ++i) {
            const size_t ao = i * k;
            const uint8_t* a_sig_row = da.sig.data() + ao;
            const int8_t* a_exp_row = da.exp.data() + ao;
            const int8_t* a_sgn_row = da.sgn.data() + ao;
            const float* aa_row = a_abs.data() + ao;
            const uint32_t* la_row = a_lambda.data() + ao;
            for (size_t j = 0; j < w; ++j) {
                const size_t bo = j * k;
                const uint8_t* b_sig_row = db.sig.data() + bo;
                const int8_t* b_exp_row = db.exp.data() + bo;
                const int8_t* b_sgn_row = db.sgn.data() + bo;
                const float* ba_row = b_abs.data() + bo;
                const uint32_t* lb_row = b_lambda.data() + bo;
                // Maintain the carry directly as a normalized FP32 GFloat across
                // 32-product groups instead of converting GFloat <-> f32 every block.
                GFloat carry_gf{false, -133, 0};
                bool has_carry_mag = false;
                int32_t max_carry_exp = -200;
#if defined(__AVX2__)
                __m256 v_mag = _mm256_setzero_ps();
#else
                float mag = 0.0f;
#endif
                for (size_t base = 0; base < k; base += MMA_GROUP_PRODUCTS) {
#if defined(__AVX2__)
                    for (size_t u = 0; u < MMA_GROUP_PRODUCTS; u += 8) {
                        const __m256 p = _mm256_mul_ps(
                            _mm256_loadu_ps(aa_row + base + u),
                            _mm256_loadu_ps(ba_row + base + u));
                        v_mag = _mm256_max_ps(v_mag, p);
                    }
#else
                    for (size_t u = 0; u < MMA_GROUP_PRODUCTS; ++u) {
                        const float prod_abs = aa_row[base + u] * ba_row[base + u];
                        if (prod_abs > mag) mag = prod_abs;
                    }
#endif
                    carry_gf = windowed_dot32_fp8<B200_FP8_WIDTH, true>(
                        a_sig_row + base, a_exp_row + base, a_sgn_row + base,
                        b_sig_row + base, b_exp_row + base, b_sgn_row + base,
                        &carry_gf);
                    if (carry_gf.significand != 0) {
                        const int32_t exp_field = carry_gf.exponent + 127 - ((carry_gf.significand & 0x800000u) == 0 ? 1 : 0);
                        if (exp_field < 0 || exp_field >= 255) {
                            *error = "B200 group sum overflow";
                            return false;
                        }
                        const int32_t binade = (carry_gf.significand & 0x800000u) != 0
                            ? carry_gf.exponent
                            : static_cast<int32_t>(31u - clz32(carry_gf.significand & 0x7fffffu)) - 149;
                        if (!has_carry_mag || binade > max_carry_exp) {
                            has_carry_mag = true;
                            max_carry_exp = binade;
                        }
                    }
                }
#if defined(__AVX2__)
                const __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(v_mag), _mm256_extractf128_ps(v_mag, 1));
                const __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
                const __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
                const float prod_mag = _mm_cvtss_f32(m1);
#else
                const float prod_mag = mag;
#endif
                // Singleton re-sum canonicalizes -0 to +0.
                float final_val = 0.0f;
                if (!gfloat_to_f32(windowed_group_sum(&carry_gf, 1, B200_FP8_WIDTH), &final_val)) {
                    *error = "B200 final value overflow";
                    return false;
                }
                acc[i * w + j] = final_val;

                bool has_mag = false;
                int32_t mag_exp = 0;
                if (!finite_f32_binade(prod_mag, &has_mag, &mag_exp)) { *error = "non-finite B200 magnitude"; return false; }
                if (has_carry_mag && (!has_mag || max_carry_exp > mag_exp)) {
                    has_mag = true;
                    mag_exp = max_carry_exp;
                }
                const uint64_t e_grid = grid_exponent_from_binades(Device::B200, has_mag, mag_exp, has_mag, mag_exp);
                if (e_grid != 0) {
                    const uint64_t thresh64 = 128 * e_grid + SKIP_THRESHOLD_OFFSET;
                    if (thresh64 <= 0x7fffffffull) {
                        const uint32_t thresh = static_cast<uint32_t>(thresh64);
                        uint32_t local_skip = 0;
#if defined(__AVX2__)
                        const __m256i v_thresh = _mm256_set1_epi32(static_cast<int32_t>(thresh));
                        __m256i v_cnt = _mm256_setzero_si256();
                        for (size_t u = 0; u < k; u += 8) {
                            const __m256i sum = _mm256_add_epi32(
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(la_row + u)),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lb_row + u)));
                            // Values < 2^20; signed cmpgt returns -1 for sum < thresh, so sub adds +1.
                            v_cnt = _mm256_sub_epi32(v_cnt, _mm256_cmpgt_epi32(v_thresh, sum));
                        }
                        const __m128i c4 = _mm_add_epi32(_mm256_castsi256_si128(v_cnt), _mm256_extracti128_si256(v_cnt, 1));
                        const __m128i c2 = _mm_add_epi32(c4, _mm_srli_si128(c4, 8));
                        const __m128i c1 = _mm_add_epi32(c2, _mm_srli_si128(c2, 4));
                        local_skip = static_cast<uint32_t>(_mm_cvtsi128_si32(c1));
#else
                        for (size_t u = 0; u < k; ++u) {
                            local_skip += (la_row[u] + lb_row[u] < thresh) ? 1u : 0u;
                        }
#endif
                        skippable += local_skip;
                    } else {
                        for (size_t u = 0; u < k; ++u) {
                            if (static_cast<uint64_t>(la_row[u]) + lb_row[u] < thresh64) ++skippable;
                        }
                    }
                }
            }
        }
    } else {
        // H100: 128-product windows, 14-bit window width, reset-and-promote with exact M/Z binades.
        const size_t num_windows = (k + H100_WINDOW_PRODUCTS - 1) / H100_WINDOW_PRODUCTS;
        std::vector<std::pair<bool, int32_t>> z_windows(num_windows);
        for (size_t i = 0; i < h; ++i) {
            const size_t ao = i * k;
            const uint8_t* a_sig_row = da.sig.data() + ao;
            const int8_t* a_exp_row = da.exp.data() + ao;
            const int8_t* a_sgn_row = da.sgn.data() + ao;
            const uint32_t* la_row = a_lambda.data() + ao;
            for (size_t j = 0; j < w; ++j) {
                const size_t bo = j * k;
                const uint8_t* b_sig_row = db.sig.data() + bo;
                const int8_t* b_exp_row = db.exp.data() + bo;
                const int8_t* b_sgn_row = db.sgn.data() + bo;
                const uint32_t* lb_row = b_lambda.data() + bo;
                float total = 0.0f;
                bool has_m = false;
                int32_t m_exp = 0;
                auto update_max = [](bool& has, int32_t& cur, bool cand_has, int32_t cand_exp) {
                    if (cand_has && (!has || cand_exp > cur)) { has = true; cur = cand_exp; }
                };
                for (size_t win = 0; win < num_windows; ++win) {
                    const size_t win_start = win * H100_WINDOW_PRODUCTS;
                    const size_t win_end = std::min<size_t>(win_start + H100_WINDOW_PRODUCTS, k);
                    float local = 0.0f;
                    bool has_z = false;
                    int32_t z_exp = 0;
                    for (size_t atom = win_start; atom < win_end; atom += MMA_GROUP_PRODUCTS) {
                        GFloat local_gf{};
                        if (!gfloat_from_f32(local, &local_gf)) { *error = "non-finite H100 local"; return false; }
                        for (size_t u = 0; u < MMA_GROUP_PRODUCTS; ++u) {
                            const uint32_t prod_sig = static_cast<uint32_t>(a_sig_row[atom + u]) *
                                                      static_cast<uint32_t>(b_sig_row[atom + u]);
                            if (prod_sig != 0) {
                                const int32_t p_exp = static_cast<int32_t>(a_exp_row[atom + u]) +
                                                      static_cast<int32_t>(b_exp_row[atom + u]) +
                                                      static_cast<int32_t>(lut.prod_log2_minus6[prod_sig]);
                                update_max(has_z, z_exp, true, p_exp);
                                update_max(has_m, m_exp, true, p_exp);
                            }
                        }
                        const GFloat g = windowed_dot32_fp8<H100_FP8_WIDTH, true>(
                            a_sig_row + atom, a_exp_row + atom, a_sgn_row + atom,
                            b_sig_row + atom, b_exp_row + atom, b_sgn_row + atom,
                            &local_gf);
                        if (!gfloat_to_f32(g, &local)) {
                            *error = "H100 group sum overflow";
                            return false;
                        }
                        bool has_loc = false;
                        int32_t loc_exp = 0;
                        if (!finite_f32_binade(local, &has_loc, &loc_exp)) { *error = "non-finite H100 local"; return false; }
                        update_max(has_z, z_exp, has_loc, loc_exp);
                        bool has_sum = false;
                        int32_t sum_exp = 0;
                        if (!exact_f32_sum_binade(total, local, &has_sum, &sum_exp)) { *error = "H100 exact sum overflow"; return false; }
                        update_max(has_m, m_exp, has_sum, sum_exp);
                    }
                    z_windows[win] = {has_z, z_exp};
                    total += local;
                    if (!is_finite_f32(total)) { *error = "H100 promotion overflow"; return false; }
                    if (total == 0.0f) total = 0.0f;
                }
                acc[i * w + j] = total;

                for (size_t win = 0; win < num_windows; ++win) {
                    const uint64_t e_grid = grid_exponent_from_binades(
                        Device::H100, z_windows[win].first, z_windows[win].second, has_m, m_exp);
                    if (e_grid == 0) continue;
                    const size_t start = win * H100_WINDOW_PRODUCTS;
                    const size_t end = std::min<size_t>(start + H100_WINDOW_PRODUCTS, k);
                    const uint64_t thresh64 = 128 * e_grid + SKIP_THRESHOLD_OFFSET;
                    for (size_t u = start; u < end; ++u) {
                        if (static_cast<uint64_t>(la_row[u]) + lb_row[u] < thresh64) ++skippable;
                    }
                }
            }
        }
    }
    if (skippable > skip_budget) {
        *error = "jackpot policy rejected: unpredictable summands";
        return false;
    }

    // Check 4: per-row noise coverage.
    const uint64_t cov_threshold = div_ceil_u64(static_cast<uint64_t>(k) * COVERAGE_SCALE * COVERAGE_SCALE, NOISE_COVERAGE_MIN_INVERSE);
    const auto gs_pair = device_downscale_g(device);
    auto check_coverage = [&](const BuiltSide& side, const std::vector<uint32_t>& lambdas,
                              const std::vector<uint32_t>& lambda_noises) -> bool {
        const size_t rows = side.alpha.size();
        for (size_t i = 0; i < rows; ++i) {
            const float scaled_rms = bf16_to_f32(side.alpha[i]) * bf16_to_f32(side.l2[i]);
            if (!(scaled_rms >= 4.0f && scaled_rms < 256.0f)) return false;
            const float g_val = scaled_rms >= 8.0f ? gs_pair.first : gs_pair.second;
            uint8_t strip_code = 0;
            if (!f32_to_fp8(g_val * scaled_rms, &strip_code)) return false;
            const double code_val = static_cast<double>(fp8_to_f32(strip_code));
            const double noise_rms = delta * static_cast<double>(scaled_rms);
            uint64_t coeff = 0;
            uint64_t kernel_cap = 0;
            if (noise_rms >= 4.0) {
                coeff = static_cast<uint64_t>(std::floor(static_cast<double>(COVERAGE_SCALE) * 0.65625 * code_val / noise_rms));
                kernel_cap = COVERAGE_SCALE;
            } else {
                const uint64_t cap = static_cast<uint64_t>(std::floor(
                    static_cast<double>(COVERAGE_SCALE) * (0.0431 + 0.2738 * (code_val - 0.4))));
                coeff = COVERAGE_SCALE / 8ull;
                kernel_cap = 8ull * cap;
            }
            const uint32_t lambda_noise = lambda_noises[i];
            uint64_t kernel_sum = 0;
            const uint32_t* lam_row = lambdas.data() + i * k;
            for (size_t u = 0; u < k; ++u) {
                const uint32_t lam = lam_row[u];
                if (lam < lambda_noise) return false;
                const uint32_t d = lam - lambda_noise;
                const uint64_t k_val = d < GAUSSIAN_KERNEL.size() ? static_cast<uint64_t>(GAUSSIAN_KERNEL[d]) : 0ull;
                kernel_sum += std::min(k_val, kernel_cap);
            }
            if (coeff * kernel_sum < cov_threshold) return false;
        }
        return true;
    };
    if (!check_coverage(a, a_lambda, a_lambda_noise) || !check_coverage(b, b_lambda, b_lambda_noise)) {
        *error = "jackpot policy rejected: noise coverage";
        return false;
    }

    // 16-lane XOR-fold extraction.
    const size_t cells = static_cast<size_t>(h) * w;
    const size_t per_lane = cells / V4_JACKPOT_ENTRIES;
    uint32_t lanes[V4_JACKPOT_ENTRIES]{};
    for (size_t cell = 0; cell < cells; ++cell) {
        const size_t lane = cell / per_lane;
        lanes[lane] = rotl32(lanes[lane] * 0x9e3779b1u + f2u(acc[cell]), 13);
    }
    for (size_t i = 0; i < V4_JACKPOT_ENTRIES; ++i) {
        (*msg_out)[i * 4]     = static_cast<uint8_t>(lanes[i]);
        (*msg_out)[i * 4 + 1] = static_cast<uint8_t>(lanes[i] >> 8);
        (*msg_out)[i * 4 + 2] = static_cast<uint8_t>(lanes[i] >> 16);
        (*msg_out)[i * 4 + 3] = static_cast<uint8_t>(lanes[i] >> 24);
    }
    return true;
}

// ---- Target scaling (non-saturating, matches V3 pool invariant) ----
bool scale_target(const uint8_t* target, uint32_t factor, Hash* output) {
    uint64_t carry = 0;
    for (size_t i = 0; i < 32; ++i) {
        const uint64_t product = static_cast<uint64_t>(target[i]) * factor + carry;
        (*output)[i] = static_cast<uint8_t>(product & 0xffu);
        carry = product >> 8;
    }
    return carry == 0;
}

bool little_endian_le(const Hash& lhs, const Hash& rhs) {
    for (size_t i = 32; i > 0; --i) {
        if (lhs[i - 1] != rhs[i - 1]) return lhs[i - 1] < rhs[i - 1];
    }
    return true;
}

// ---- Shared V4 prepare + full verify ----
struct PreparedV4 {
    PlainProofV4 proof;
    ConfigInfo config;
    Device device = Device::B200;
    uint32_t h = 0;
    uint32_t w = 0;
    Hash key_a{};
    Hash key_b{};
    Hash hash_a{};
    Hash hash_b{};
    uint32_t o_w_prev = 0;
    uint32_t o_w = 0;
    uint32_t o_last = 0;
    std::vector<uint8_t> p_b;
    std::vector<uint8_t> p_a;
    std::vector<uint8_t> solution_data;
};

bool prepare_v4_impl(const uint8_t* header, size_t header_length,
                     const uint8_t* proof_bytes, size_t proof_length,
                     PreparedV4* out, std::string* error) {
    if (header == nullptr || header_length != HEADER_BYTES) {
        *error = "header must be 76 bytes";
        return false;
    }
    PlainProofV4 proof;
    if (!parse_plain_v4(proof_bytes, proof_length, &proof, error)) return false;

    // 1. Authenticate ancestor_header via SHA256d chain from proposed header.
    const uint8_t* child = header;
    for (const auto& anc : proof.ancestor_chain) {
        const Hash h_anc = sha256d(anc.data(), FULL_HEADER_BYTES);
        if (std::memcmp(child + 4, h_anc.data(), 32) != 0) {
            *error = "V4 ancestor chain link mismatch";
            return false;
        }
        child = anc.data();
    }
    {
        const Hash h_anc = sha256d(proof.job.ancestor_header.data(), FULL_HEADER_BYTES);
        if (std::memcmp(child + 4, h_anc.data(), 32) != 0) {
            *error = "V4 ancestor header does not connect to proposed header";
            return false;
        }
    }

    // 2. Validate JobParams & lottery layout envelope.
    const auto& job = proof.job;
    if (job.r != V4_RANK) { *error = "V4 rank must be 32"; return false; }
    if (job.k < V4_MIN_K || job.k > V4_MAX_K || (job.k % 32u) != 0) {
        *error = "V4 k outside [1024, 65536] or not divisible by 32";
        return false;
    }
    if (job.a.num_rows < 1 || job.a.num_rows > V4_MAX_NUM_ROWS ||
        job.b.num_rows < 1 || job.b.num_rows > V4_MAX_NUM_ROWS) {
        *error = "V4 m or n outside [1, 2^24]";
        return false;
    }
    const uint32_t h = job.a.tile_size;
    const uint32_t w = job.b.tile_size;
    uint64_t tile_elems = 0;
    if (h < V4_MIN_TILE_ROWS || w < V4_MIN_TILE_COLS || !checked_mul_u64(h, w, &tile_elems) ||
        tile_elems > V4_MAX_TILE_ELEMS || tile_elems < V4_JACKPOT_ENTRIES * V4_MIN_SUBTILE_ELEMS ||
        (tile_elems % V4_JACKPOT_ENTRIES) != 0) {
        *error = "V4 lottery tile outside protocol envelope";
        return false;
    }
    const uint64_t subtile_elems = tile_elems / V4_JACKPOT_ENTRIES;
    if (subtile_elems < V4_MIN_SUBTILE_ELEMS || subtile_elems > V4_MAX_SUBTILE_ELEMS) {
        *error = "V4 subtile size outside envelope";
        return false;
    }
    if (job.has_moe != proof.has_moe) {
        *error = "V4 moe_witness presence mismatch";
        return false;
    }
    if (job.has_moe && (job.experts < 1 || job.experts > V4_MAX_EXPERTS)) {
        *error = "V4 experts outside [1, 1024]";
        return false;
    }

    // 3. Check shape, values/scales row index agreement, and expected tree leaf counts.
    if (proof.values_a.rows != proof.scales_a.rows || proof.values_b.rows != proof.scales_b.rows) {
        *error = "values and scales must open identical rows";
        return false;
    }
    const uint64_t value_row_bytes = job.k;
    const uint64_t scale_row_bytes = 2ull * (job.k / V4_BLOCK_SIZE);
    const size_t chunk_a = hash_id_chunk_len(job.a.hash_id);
    const size_t chunk_b = hash_id_chunk_len(job.b.hash_id);
    if (proof.values_a.proof.total_leaves != div_ceil_u64(static_cast<uint64_t>(job.a.num_rows) * value_row_bytes, chunk_a) ||
        proof.scales_a.proof.total_leaves != div_ceil_u64(static_cast<uint64_t>(job.a.num_rows) * scale_row_bytes, chunk_a) ||
        proof.values_b.proof.total_leaves != div_ceil_u64(static_cast<uint64_t>(job.b.num_rows) * value_row_bytes, chunk_b) ||
        proof.scales_b.proof.total_leaves != div_ceil_u64(static_cast<uint64_t>(job.b.num_rows) * scale_row_bytes, chunk_b)) {
        *error = "V4 Merkle total_leaves mismatch";
        return false;
    }

    // 4. MoE projection / axis parsing.
    uint32_t t_rows = 0, t_cols = 0;
    uint32_t o_w_prev = 0, o_w = 0, o_last = 0;
    uint32_t b_row_bound = job.b.num_rows;
    uint16_t expert_index = 0;
    if (proof.has_moe) {
        const auto& moe = proof.moe;
        expert_index = moe.w;
        if (moe.w >= job.experts) { *error = "MoE winner expert out of range"; return false; }
        for (size_t i = 1; i < moe.offsets.size(); ++i) {
            if (moe.offsets[i - 1] > moe.offsets[i]) { *error = "MoE offsets not monotonic"; return false; }
        }
        o_w_prev = moe.w == 0 ? 0u : moe.offsets[moe.w - 1];
        o_w = moe.offsets[moe.w];
        o_last = moe.offsets.back();
        if (o_last > V4_MAX_ROUTING || o_w < o_w_prev || (o_w - o_w_prev) > job.a.num_rows) {
            *error = "MoE offset bounds violated";
            return false;
        }
        if ((moe.w == 0 && o_w_prev != 0) || (moe.w == job.experts - 1 && o_w != o_last)) {
            *error = "MoE boundary offset mismatch";
            return false;
        }
        const size_t chunk_r = hash_id_chunk_len(job.hash_id_r);
        if (moe.routing.total_leaves != div_ceil_u64(static_cast<uint64_t>(o_last) * 4ull, chunk_r)) {
            *error = "MoE routing total_leaves mismatch";
            return false;
        }
        // Extract R[w] and check strictly increasing subset of [0, m).
        const uint32_t s_w = o_w - o_w_prev;
        std::vector<uint8_t> rw_bytes(static_cast<size_t>(s_w) * 4);
        if (!extract_merkle_bytes(moe.routing, static_cast<uint64_t>(o_w_prev) * 4ull, rw_bytes.size(), rw_bytes.data(), error)) {
            return false;
        }
        std::vector<uint32_t> r_w(s_w);
        for (uint32_t i = 0; i < s_w; ++i) {
            r_w[i] = static_cast<uint32_t>(rw_bytes[4 * i]) |
                     (static_cast<uint32_t>(rw_bytes[4 * i + 1]) << 8) |
                     (static_cast<uint32_t>(rw_bytes[4 * i + 2]) << 16) |
                     (static_cast<uint32_t>(rw_bytes[4 * i + 3]) << 24);
            if (r_w[i] >= job.a.num_rows || (i != 0 && r_w[i - 1] >= r_w[i])) {
                *error = "MoE R[w] is not strictly increasing in [0, m)";
                return false;
            }
        }
        std::vector<uint32_t> inner_a;
        inner_a.reserve(proof.values_a.rows.size());
        for (uint32_t outer : proof.values_a.rows) {
            auto it = std::lower_bound(r_w.begin(), r_w.end(), outer);
            if (it == r_w.end() || *it != outer) { *error = "MoE outer A row missing from R[w]"; return false; }
            inner_a.push_back(static_cast<uint32_t>(it - r_w.begin()));
        }
        if (!parse_axis_v4(inner_a, h, &t_rows, error)) return false;
        if (static_cast<uint64_t>(t_rows) + h > s_w) { *error = "MoE tA + h exceeds |R[w]|"; return false; }
        for (size_t i = 1; i < proof.values_a.rows.size(); ++i) {
            if (proof.values_a.rows[i - 1] >= proof.values_a.rows[i]) { *error = "MoE I_A not strictly increasing"; return false; }
        }

        if ((job.b.num_rows % job.experts) != 0) { *error = "MoE n not divisible by experts"; return false; }
        b_row_bound = job.b.num_rows / job.experts;
        const uint32_t col_offset = static_cast<uint32_t>(moe.w) * b_row_bound;
        std::vector<uint32_t> inner_b;
        inner_b.reserve(proof.values_b.rows.size());
        for (uint32_t row : proof.values_b.rows) {
            if (row < col_offset || row >= col_offset + b_row_bound) {
                *error = "MoE B row outside expert slice";
                return false;
            }
            inner_b.push_back(row - col_offset);
        }
        if (!parse_axis_v4(inner_b, w, &t_cols, error)) return false;
    } else {
        if (!parse_axis_v4(proof.values_a.rows, h, &t_rows, error) ||
            !parse_axis_v4(proof.values_b.rows, w, &t_cols, error)) {
            return false;
        }
    }
    if (static_cast<uint64_t>(t_rows) + h > job.a.num_rows ||
        static_cast<uint64_t>(t_cols) + w > b_row_bound) {
        *error = "V4 tile exceeds operand dimensions";
        return false;
    }

    // 5. Check Blake3 witness bound before verifying trees.
    {
        uint64_t blocks = 3;
        auto add_matrix_bound = [&](uint64_t total_rows, uint64_t row_bytes, size_t chunk,
                                    const std::vector<uint32_t>& rows) -> bool {
            std::vector<std::pair<uint64_t, uint64_t>> spans;
            spans.reserve(rows.size());
            for (uint32_t row : rows) {
                spans.emplace_back(static_cast<uint64_t>(row) * row_bytes,
                                   (static_cast<uint64_t>(row) + 1) * row_bytes);
            }
            uint64_t b = 0;
            if (!blake_tree_block_bound(total_rows * row_bytes, chunk, spans, &b, error)) return false;
            return checked_add_u64(blocks, b, &blocks);
        };
        if (!add_matrix_bound(job.a.num_rows, value_row_bytes, chunk_a, proof.values_a.rows) ||
            !add_matrix_bound(job.b.num_rows, value_row_bytes, chunk_b, proof.values_b.rows) ||
            !add_matrix_bound(job.a.num_rows, scale_row_bytes, chunk_a, proof.scales_a.rows) ||
            !add_matrix_bound(job.b.num_rows, scale_row_bytes, chunk_b, proof.scales_b.rows)) {
            return false;
        }
        if (proof.has_moe) {
            uint64_t b_r = 0, b_o = 0;
            const std::vector<std::pair<uint64_t, uint64_t>> r_span = {
                {static_cast<uint64_t>(o_w_prev) * 4ull, static_cast<uint64_t>(o_w) * 4ull}
            };
            const uint64_t o_bytes = static_cast<uint64_t>(job.experts) * 4ull;
            const std::vector<std::pair<uint64_t, uint64_t>> o_span = {{0, o_bytes}};
            if (!blake_tree_block_bound(static_cast<uint64_t>(o_last) * 4ull, hash_id_chunk_len(job.hash_id_r), r_span, &b_r, error) ||
                !blake_tree_block_bound(o_bytes, hash_id_chunk_len(job.hash_id_o), o_span, &b_o, error) ||
                !checked_add_u64(blocks, b_r, &blocks) || !checked_add_u64(blocks, b_o, &blocks)) {
                return false;
            }
        }
        if (blocks > V4_MAX_BLAKE3_BLOCKS) {
            *error = "V4 Blake3 witness exceeds 2^22 bytes";
            return false;
        }
    }

    // 6. Derive keys and verify unique-minimal keyed Merkle openings.
    const Hash key_a = hash_labelled(header, HEADER_BYTES, "pearl/v4/FP8/key-A");
    const Hash key_b = hash_labelled(job.ancestor_header.data(), FULL_HEADER_BYTES, "pearl/v4/FP8/key-B");

    auto verify_matrix_tree = [&](const MatrixProofV4& mp, uint64_t row_bytes, const Hash& key, const char* label) -> bool {
        const auto expected_leaves = expected_leaf_indices_for_rows(mp.rows, row_bytes, mp.proof.chunk_len);
        if (mp.proof.leaf_indices != expected_leaves) {
            *error = std::string(label) + ": leaf set is not the unique minimal set";
            return false;
        }
        Hash root{};
        if (!compute_merkle_root_v4(mp.proof, key, &root, error)) return false;
        if (!same_hash(root, mp.proof.root)) {
            *error = std::string(label) + ": Merkle root mismatch";
            return false;
        }
        return true;
    };
    if (!verify_matrix_tree(proof.values_a, value_row_bytes, key_a, "A values") ||
        !verify_matrix_tree(proof.scales_a, scale_row_bytes, key_a, "A scales") ||
        !verify_matrix_tree(proof.values_b, value_row_bytes, key_b, "B values") ||
        !verify_matrix_tree(proof.scales_b, scale_row_bytes, key_b, "B scales")) {
        return false;
    }

    if (proof.has_moe) {
        // Minimal routing leaves cover 64-byte virtual blocks for [o_w_prev*4, o_w*4).
        const size_t chunk_r = hash_id_chunk_len(job.hash_id_r);
        std::vector<uint64_t> expected_r_leaves;
        if (o_w > o_w_prev) {
            const uint64_t first = (static_cast<uint64_t>(o_w_prev) * 4ull) / chunk_r;
            const uint64_t last = (static_cast<uint64_t>(o_w) * 4ull - 1ull) / chunk_r;
            for (uint64_t l = first; l <= last; ++l) expected_r_leaves.push_back(l);
        }
        if (proof.moe.routing.leaf_indices != expected_r_leaves) {
            *error = "MoE routing: leaf set is not the unique minimal set";
            return false;
        }
        Hash root_r{};
        if (!compute_merkle_root_v4(proof.moe.routing, key_a, &root_r, error) ||
            !same_hash(root_r, proof.moe.routing.root)) {
            if (error->empty()) *error = "MoE routing Merkle root mismatch";
            return false;
        }
        // Full offsets commitment HO.
        std::vector<uint8_t> off_bytes;
        off_bytes.reserve(proof.moe.offsets.size() * 4);
        for (uint32_t v : proof.moe.offsets) append_le(off_bytes, v, 4);
        const Hash root_o = chunk_tree_root(off_bytes.data(), off_bytes.size(), hash_id_chunk_len(job.hash_id_o), key_a);
        if (!same_hash(root_o, proof.moe.offsets_root)) {
            *error = "MoE offsets root mismatch";
            return false;
        }
    }

    // 7. Build pB, pA, aggregate operand digests, config, and versioned solution_data (0x02).
    std::vector<uint8_t> p_b;
    p_b.reserve(19);
    append_le(p_b, job.k, 4);
    append_le(p_b, job.r, 2);
    p_b.push_back(job.quant);
    p_b.push_back(static_cast<uint8_t>(job.device));
    append_le(p_b, job.b.num_rows, 4);
    p_b.push_back(job.b.hash_id);
    append_le(p_b, job.b.tile_size, 4);
    append_le(p_b, job.has_moe ? job.experts : 0u, 2);

    std::vector<uint8_t> p_a;
    p_a.reserve(11);
    append_le(p_a, job.a.num_rows, 4);
    p_a.push_back(job.a.hash_id);
    append_le(p_a, job.a.tile_size, 4);
    if (job.has_moe) {
        p_a.push_back(job.hash_id_r);
        p_a.push_back(job.hash_id_o);
    }

    const Hash hash_a = operand_digest(proof.values_a.proof.root, proof.scales_a.proof.root, key_a);
    const Hash hash_b = operand_digest(proof.values_b.proof.root, proof.scales_b.proof.root, key_b);

    uint64_t factor = 0;
    if (!checked_mul_u64(tile_elems, job.k, &factor) || factor == 0 || factor > UINT32_MAX) {
        *error = "V4 adjustment factor overflow";
        return false;
    }

    std::vector<uint8_t> sol;
    sol.reserve(300 + (proof.has_moe ? 80 + proof.values_a.rows.size() * 4 : 0));
    sol.push_back(0x02); // V4 semantic solution identity prefix
    append_bytes(sol, header, HEADER_BYTES);
    append_bytes(sol, job.ancestor_header.data(), FULL_HEADER_BYTES);
    append_bytes(sol, p_b.data(), p_b.size());
    append_bytes(sol, hash_b.data(), 32);
    append_bytes(sol, p_a.data(), p_a.size());
    append_bytes(sol, hash_a.data(), 32);
    append_le(sol, t_rows, 4);
    append_le(sol, t_cols, 4);
    if (proof.has_moe) {
        append_le(sol, proof.moe.w, 2);
        append_le(sol, o_w_prev, 4);
        append_le(sol, o_w, 4);
        append_le(sol, o_last, 4);
        append_bytes(sol, proof.moe.routing.root.data(), 32);
        append_bytes(sol, proof.moe.offsets_root.data(), 32);
        for (uint32_t idx : proof.values_a.rows) append_le(sol, idx, 4);
    }

    ConfigInfo cfg{};
    cfg.m = job.a.num_rows;
    cfg.n = job.b.num_rows;
    cfg.k = job.k;
    cfg.rank = job.r;
    cfg.experts = job.has_moe ? job.experts : 0;
    cfg.top_k = 0;
    cfg.expert_index = expert_index;
    cfg.t_rows = t_rows;
    cfg.t_cols = t_cols;
    cfg.adjustment_factor = static_cast<uint32_t>(factor);
    cfg.moe = proof.has_moe;

    out->proof = std::move(proof);
    out->config = cfg;
    out->device = job.device;
    out->h = h;
    out->w = w;
    out->key_a = key_a;
    out->key_b = key_b;
    out->hash_a = hash_a;
    out->hash_b = hash_b;
    out->o_w_prev = o_w_prev;
    out->o_w = o_w;
    out->o_last = o_last;
    out->p_b = std::move(p_b);
    out->p_a = std::move(p_a);
    out->solution_data = std::move(sol);
    return true;
}

bool extract_matrix_strips(const MatrixProofV4& mp, uint64_t row_bytes,
                           std::vector<uint8_t>* out, std::string* error) {
    out->resize(mp.rows.size() * static_cast<size_t>(row_bytes));
    for (size_t i = 0; i < mp.rows.size(); ++i) {
        const uint64_t start = static_cast<uint64_t>(mp.rows[i]) * row_bytes;
        if (!extract_merkle_bytes(mp.proof, start, static_cast<size_t>(row_bytes),
                                  out->data() + i * static_cast<size_t>(row_bytes), error)) {
            return false;
        }
    }
    return true;
}

bool verify_v4_impl(const uint8_t* header, size_t header_length,
                    const uint8_t* proof_bytes, size_t proof_length,
                    const uint8_t* target, size_t target_length,
                    VerifyV4Result* result) {
    if (result == nullptr) return false;
    *result = VerifyV4Result{};
    result->full = true;
    if (header == nullptr || header_length != HEADER_BYTES || target == nullptr || target_length != 32) {
        result->error = "header must be 76 bytes and target must be 32 bytes";
        return false;
    }
    PreparedV4 prep;
    if (!prepare_v4_impl(header, header_length, proof_bytes, proof_length, &prep, &result->error)) return false;

    // Derive seed_b, seed_a, noise line keys, and jackpot key.
    std::vector<uint8_t> msg;
    msg.reserve(256);
    append_bytes(msg, prep.hash_b.data(), 32);
    append_bytes(msg, prep.key_b.data(), 32);
    append_bytes(msg, prep.p_b.data(), prep.p_b.size());
    const Hash seed_b = hash_labelled(msg.data(), msg.size(), "pearl/v4/FP8/seed-B");

    msg.clear();
    append_bytes(msg, prep.hash_a.data(), 32);
    if (prep.proof.has_moe) {
        append_bytes(msg, prep.proof.moe.routing.root.data(), 32);
        append_bytes(msg, prep.proof.moe.offsets_root.data(), 32);
    }
    append_bytes(msg, seed_b.data(), 32);
    append_bytes(msg, prep.key_a.data(), 32);
    append_bytes(msg, prep.p_a.data(), prep.p_a.size());
    const Hash seed_a = hash_labelled(msg.data(), msg.size(), "pearl/v4/FP8/seed-A");

    const Hash line_key_a = subkey("pearl/v4/FP8/noise-line", &seed_a);
    const Hash line_key_b = subkey("pearl/v4/FP8/noise-line", &seed_b);

    const uint64_t k = prep.config.k;
    const uint64_t scale_row_bytes = 2ull * (k / V4_BLOCK_SIZE);
    std::vector<uint8_t> val_a, sc_a, val_b, sc_b;
    if (!extract_matrix_strips(prep.proof.values_a, k, &val_a, &result->error) ||
        !extract_matrix_strips(prep.proof.scales_a, scale_row_bytes, &sc_a, &result->error) ||
        !extract_matrix_strips(prep.proof.values_b, k, &val_b, &result->error) ||
        !extract_matrix_strips(prep.proof.scales_b, scale_row_bytes, &sc_b, &result->error)) {
        return false;
    }

    BuiltSide side_a, side_b;
    if (!open_and_noisy_quantize_side(prep.device, prep.config.k, val_a, sc_a, prep.proof.values_a.rows,
                                      0, line_key_a, line_key_b, &side_a, &result->error) ||
        !open_and_noisy_quantize_side(prep.device, prep.config.k, val_b, sc_b, prep.proof.values_b.rows,
                                      1, line_key_b, line_key_b, &side_b, &result->error)) {
        return false;
    }

    std::array<uint8_t, 64> jackpot_msg{};
    if (!evaluate_jackpot_policy(prep.device, side_a, side_b, prep.config.k, prep.h, prep.w,
                                 &jackpot_msg, &result->error)) {
        return false;
    }
    result->jackpot = hash_labelled(jackpot_msg.data(), jackpot_msg.size(), "pearl/v4/FP8/jackpot", &seed_a);

    Hash target_bound{};
    const bool target_usable = scale_target(target, prep.config.adjustment_factor, &target_bound);
    result->candidate = target_usable && little_endian_le(result->jackpot, target_bound);
    result->valid = true;
    result->device = static_cast<uint8_t>(prep.device);
    result->h = prep.h;
    result->w = prep.w;
    result->config = prep.config;
    result->solution_data = std::move(prep.solution_data);

    std::vector<uint8_t> canonical;
    canonical.reserve(header_length + proof_length);
    canonical.insert(canonical.end(), header, header + header_length);
    canonical.insert(canonical.end(), proof_bytes, proof_bytes + proof_length);
    result->proof_id = pearl_blake3::hash(canonical);
    result->error.clear();
    return true;
}

bool prepare_v4_result_impl(const uint8_t* header, size_t header_length,
                            const uint8_t* proof_bytes, size_t proof_length,
                            VerifyV4Result* result) {
    if (result == nullptr) return false;
    *result = VerifyV4Result{};
    PreparedV4 prep;
    if (!prepare_v4_impl(header, header_length, proof_bytes, proof_length, &prep, &result->error)) return false;
    result->valid = true;
    result->device = static_cast<uint8_t>(prep.device);
    result->h = prep.h;
    result->w = prep.w;
    result->config = prep.config;
    result->solution_data = std::move(prep.solution_data);
    result->error.clear();
    return true;
}

} // namespace

bool verify_v4(const uint8_t* header, size_t header_length,
               const uint8_t* proof, size_t proof_length,
               const uint8_t* target, size_t target_length,
               VerifyV4Result* result) {
    if (result == nullptr) return false;
    try {
        return verify_v4_impl(header, header_length, proof, proof_length, target, target_length, result);
    } catch (const std::exception& exception) {
        *result = VerifyV4Result{};
        result->error = std::string("verification failed closed: ") + exception.what();
        return false;
    } catch (...) {
        *result = VerifyV4Result{};
        result->error = "verification failed closed: unexpected exception";
        return false;
    }
}

bool prepare_v4(const uint8_t* header, size_t header_length,
                const uint8_t* proof, size_t proof_length,
                VerifyV4Result* result) {
    if (result == nullptr) return false;
    try {
        return prepare_v4_result_impl(header, header_length, proof, proof_length, result);
    } catch (const std::exception& exception) {
        *result = VerifyV4Result{};
        result->error = std::string("verification failed closed: ") + exception.what();
        return false;
    } catch (...) {
        *result = VerifyV4Result{};
        result->error = "verification failed closed: unexpected exception";
        return false;
    }
}

} // namespace pearl_verify
