#ifndef NODE_POWHASH_PEARL_VERIFY_V4_H
#define NODE_POWHASH_PEARL_VERIFY_V4_H

// Pearl V4 (FP8 / PIP-3) verification semantics ported from upstream v1.6.2+
// (zk-pow/src/v4/api: plain_proof, public_params, openings, prequant, noise,
// quantization, utils, jackpot_policy, verify; tau_pred = 16).

#include "pearl_verify.h"

#include <cstddef>
#include <cstdint>

namespace pearl_verify {

struct VerifyV4Result {
    bool valid = false;
    bool full = false;
    bool candidate = false;
    uint8_t device = 0; // 0 = H100, 1 = B200
    uint32_t h = 0;
    uint32_t w = 0;
    pearl_blake3::Hash jackpot{};
    pearl_blake3::Hash proof_id{};
    std::vector<uint8_t> solution_data;
    ConfigInfo config;
    std::string error;
};

// Verifies a serialized V4 FP8 plain proof (PlainProofV4, fixint bincode)
// against a serialized 76-byte incomplete header and a little-endian 256-bit
// base share target.  The target is scaled by the V4 work factor (h * w * k).
// Overflow of target scaling is treated as an unusable target (valid stays
// true, candidate is false).  Invalid input returns false and never throws.
bool verify_v4(const uint8_t* header, size_t header_length,
               const uint8_t* proof, size_t proof_length,
               const uint8_t* target, size_t target_length,
               VerifyV4Result* result);

// Verifies the bounded public/commitment portion of a V4 proof (ancestry,
// bincode framing, shape, MoE projection, unique-minimal keyed Merkle openings,
// Blake3 witness bound) and returns versioned canonical solution data (prefix
// 0x02).  Omits noise generation, FP8 quantization/matmul, and jackpot policy.
bool prepare_v4(const uint8_t* header, size_t header_length,
                const uint8_t* proof, size_t proof_length,
                VerifyV4Result* result);

} // namespace pearl_verify

#endif
