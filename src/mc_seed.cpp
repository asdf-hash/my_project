#include "mc_seed.hpp"

#include <charconv>
#include <cmath>
#include <string>

#include "md5.hpp"

namespace {
namespace layout {
using uint = std::uint32_t;
#include "shaders/mc_noise_layout.hlsl"
} // namespace layout

static_assert(layout::MC_OCTAVE_RECORDS == mcseed::kOctaveRecords);

// Noise names by MC_NOISE_* id (mc_noise_layout.hlsl), as hashed by RandomState ("minecraft:<name>").
constexpr std::string_view kNoiseNames[] = {"continentalness", "erosion", "ridge", "offset", "jagged"};
static_assert(std::size(kNoiseNames) == std::size(layout::MC_NOISE_FIRST_OCTAVE));

std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

std::uint64_t mix13(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

/** Minecraft's Xoroshiro128++ RandomSource. */
struct Xoro {
  std::uint64_t lo, hi;

  Xoro(std::uint64_t lo_, std::uint64_t hi_) : lo(lo_), hi(hi_) {
    if (lo == 0 && hi == 0) {
      lo = 0x9E3779B97F4A7C15ull;
      hi = 0x6A09E667F3BCC909ull;
    }
  }

  static Xoro fromSeed(std::int64_t seed) {
    const std::uint64_t l = static_cast<std::uint64_t>(seed) ^ 0x6A09E667F3BCC909ull;
    const std::uint64_t h = l + 0x9E3779B97F4A7C15ull;
    return {mix13(l), mix13(h)};
  }

  std::uint64_t nextLong() {
    const std::uint64_t l = lo;
    std::uint64_t m = hi;
    const std::uint64_t n = rotl(l + m, 17) + l;
    m ^= l;
    lo = rotl(l, 49) ^ m ^ (m << 21);
    hi = rotl(m, 28);
    return n;
  }

  std::uint32_t nextInt(std::uint32_t bound) {
    std::uint64_t l = nextLong() & 0xFFFFFFFFull;
    std::uint64_t m = l * bound;
    std::uint64_t n = m & 0xFFFFFFFFull;
    if (n < bound) {
      const std::uint64_t t = ((~static_cast<std::uint64_t>(bound) + 1) & 0xFFFFFFFFull) % bound;
      while (n < t) {
        l = nextLong() & 0xFFFFFFFFull;
        m = l * bound;
        n = m & 0xFFFFFFFFull;
      }
    }
    return static_cast<std::uint32_t>(m >> 32);
  }

  double nextDouble() { return static_cast<double>(nextLong() >> 11) * 1.1102230246251565e-16; }

  struct Positional fork();
};

/** PositionalRandomFactory: forks named sources by MD5. */
struct Positional {
  std::uint64_t lo, hi;

  Xoro fromHashOf(std::string_view name) const {
    const auto d = md5::digest(name);
    std::uint64_t a = 0, b = 0;
    for (int i = 0; i < 8; ++i) {
      a = a << 8 | d[i];
      b = b << 8 | d[8 + i];
    }
    return {a ^ lo, b ^ hi};
  }
};

Positional Xoro::fork() {
  const std::uint64_t l = nextLong();
  const std::uint64_t h = nextLong();
  return {l, h};
}

/** ImprovedNoise constructor: offsets, then the 256-entry permutation shuffle. */
void improvedNoiseTable(Xoro rng, std::size_t table, mcseed::Tables &out) {
  for (int k = 0; k < 3; ++k) {
    out.offsets[table * 3 + k] = static_cast<float>(rng.nextDouble() * 256.0);
  }
  std::uint8_t p[256];
  for (int i = 0; i < 256; ++i) {
    p[i] = static_cast<std::uint8_t>(i);
  }
  for (std::uint32_t i = 0; i < 256; ++i) {
    const std::uint32_t j = rng.nextInt(256 - i);
    std::swap(p[i], p[i + j]);
  }
  for (std::size_t k = 0; k < 64; ++k) {
    out.perm[table * 64 + k] = p[4 * k] | p[4 * k + 1] << 8 | p[4 * k + 2] << 16 |
                               static_cast<std::uint32_t>(p[4 * k + 3]) << 24;
  }
}
} // namespace

namespace mcseed {

Tables makeTables(std::int64_t seed) {
  Tables tables;
  const Positional root = Xoro::fromSeed(seed).fork(); // RandomState: seed -> forkPositional()
  for (std::size_t noise = 0; noise < std::size(kNoiseNames); ++noise) {
    Xoro rng = root.fromHashOf("minecraft:" + std::string(kNoiseNames[noise]));
    const Positional first = rng.fork(); // NormalNoise: first Perlin, then second Perlin
    const Positional second = rng.fork();
    const std::uint32_t begin = layout::MC_NOISE_FIRST_OCTAVE[noise];
    for (std::uint32_t o = begin; o < begin + layout::MC_NOISE_OCTAVE_COUNT[noise]; ++o) {
      // MC_OCTAVE_FREQ is exactly 2^octaveIndex.
      const std::string name = "octave_" + std::to_string(std::ilogb(layout::MC_OCTAVE_FREQ[o]));
      improvedNoiseTable(first.fromHashOf(name), 2 * o, tables);
      improvedNoiseTable(second.fromHashOf(name), 2 * o + 1, tables);
    }
  }
  return tables;
}

std::int64_t seedFromText(std::string_view text) {
  std::int64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error == std::errc{} && end == text.data() + text.size()) {
    return value;
  }
  std::int32_t hash = 0; // Java String.hashCode, wrapping
  for (const char c : text) {
    hash = static_cast<std::int32_t>(static_cast<std::uint32_t>(hash) * 31u + static_cast<unsigned char>(c));
  }
  return hash;
}

} // namespace mcseed
