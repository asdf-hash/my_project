#pragma once

// Minimal MD5 (RFC 1321), for Minecraft's noise seeding (mc_seed.cpp hashes short names). Not for security.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace md5 {

inline constexpr std::size_t kBlockBytes = 64;
inline constexpr std::size_t kLengthBytes = 8; // the message length, in bits, ends the last block

/** Little-endian 32-bit word at `bytes`. */
inline std::uint32_t loadWord(const std::uint8_t *bytes) {
  return bytes[0] | bytes[1] << 8 | bytes[2] << 16 | static_cast<std::uint32_t>(bytes[3]) << 24;
}

/** MD5 digest of `data`, 16 bytes. */
inline std::array<std::uint8_t, 16> digest(std::string_view data) {
  static constexpr std::uint32_t kShift[64] = {7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
                                               5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20,
                                               4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
                                               6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};
  static constexpr std::uint32_t kSine[64] = {
      0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
      0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
      0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
      0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
      0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
      0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
      0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
      0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391};

  std::uint32_t h[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
  // Message + 0x80 + zero padding + 64-bit little-endian bit length, in 64-byte blocks.
  const std::size_t paddedSize = ((data.size() + kLengthBytes) / kBlockBytes + 1) * kBlockBytes;
  std::uint8_t block[kBlockBytes];
  for (std::size_t offset = 0; offset < paddedSize; offset += kBlockBytes) {
    for (std::size_t i = 0; i < kBlockBytes; ++i) {
      const std::size_t at = offset + i;
      block[i] = at < data.size() ? static_cast<std::uint8_t>(data[at]) : (at == data.size() ? 0x80u : 0u);
    }
    if (offset + kBlockBytes == paddedSize) {
      const std::uint64_t bits = static_cast<std::uint64_t>(data.size()) * 8u;
      for (std::size_t i = 0; i < kLengthBytes; ++i) {
        block[kBlockBytes - kLengthBytes + i] = static_cast<std::uint8_t>(bits >> (8 * i));
      }
    }
    std::uint32_t m[16];
    for (int i = 0; i < 16; ++i) {
      m[i] = loadWord(&block[i * 4]);
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    for (std::uint32_t i = 0; i < 64; ++i) {
      std::uint32_t f, g;
      if (i < 16) {
        f = (b & c) | (~b & d);
        g = i;
      } else if (i < 32) {
        f = (d & b) | (~d & c);
        g = (5 * i + 1) % 16;
      } else if (i < 48) {
        f = b ^ c ^ d;
        g = (3 * i + 5) % 16;
      } else {
        f = c ^ (b | ~d);
        g = (7 * i) % 16;
      }
      const std::uint32_t sum = a + f + kSine[i] + m[g];
      a = d;
      d = c;
      c = b;
      b = b + std::rotl(sum, static_cast<int>(kShift[i]));
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
  }
  std::array<std::uint8_t, 16> out{};
  for (int i = 0; i < 16; ++i) {
    out[i] = static_cast<std::uint8_t>(h[i / 4] >> (8 * (i % 4)));
  }
  return out;
}

} // namespace md5
