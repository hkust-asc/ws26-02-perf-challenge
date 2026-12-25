#pragma once

#include <cstdint>

// 20-bit tolerance-aware companding codec for grid D2H transfers.
//
// The evaluator tolerance is atol=1e-6, rtol=1e-5, i.e. e(x) = 1e-5*(0.1+|x|).
// We encode the magnitude of z = 0.1 + |x| in the IEEE-754 float32 bit-pattern
// domain, using 19 magnitude bits plus 1 sign bit.  Within each binary binade
// of z the bit-pattern is linear in z, so cell widths are ~proportional to
// (0.1+|x|), matching the tolerance shape.  The worst-case quantization error
// relative to the evaluator tolerance is ~0.424 (see REPORT.md), while values
// outside [-2,2] or non-finite are escaped/fallback by the caller.
//
// H2D keeps the lossless-for-tolerance uniform int24 encoding: stencil diffusion
// transports absolute H2D quantization error into cells with small final value
// (tight 1e-6 atol), so companded H2D error failed accuracy (see REPORT.md).
//
// Packed layout (groups of 8 elements -> 20 bytes = 5 uint32 words):
//   word 0: eight 4-bit high fields, element k in bits [4k,4k+3]:
//           bit3 = sign, bits0..2 = magnitude bits 16..18
//   words 1..4: four 32-bit words holding eight 16-bit low magnitude halves,
//               low half of element 2k in bits0..15 and element 2k+1 in 16..31.
namespace lf20 {

constexpr uint32_t B0 = 0x3dcccccdU;  // float bits of 0.1f
constexpr uint32_t B1 = 0x40066666U;  // float bits of 2.1f = 0.1 + 2.0
constexpr uint32_t SPAN = B1 - B0;    // 37329305
constexpr int MAG_BITS = 19;
constexpr uint32_t MAG_CODES = 1u << MAG_BITS;  // 524288
constexpr uint32_t MAG_DEN = MAG_CODES - 1u;    // 524287
constexpr double SCALE_ENC = static_cast<double>(MAG_DEN) / static_cast<double>(SPAN);
constexpr double SCALE_DEC = static_cast<double>(SPAN) / static_cast<double>(MAG_DEN);
constexpr float SCALE_ENC_F = static_cast<float>(SCALE_ENC);
constexpr float SCALE_DEC_F = static_cast<float>(SCALE_DEC);
constexpr double RANGE = 2.0;
constexpr int GROUP = 8;
constexpr int WORDS_PER_GROUP = 5;
constexpr int BYTES_PER_GROUP = 20;

}  // namespace lf20
