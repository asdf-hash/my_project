#include "mc_seed.hpp"

#include <bit>
#include <charconv>
#include <cmath>
#include <string>
#include <utility>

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

constexpr std::uint64_t kLow32 = 0xFFFFFFFFull;
constexpr std::uint64_t kGoldenRatio64 = 0x9E3779B97F4A7C15ull;
constexpr std::uint64_t kSilverRatio64 = 0x6A09E667F3BCC909ull;
constexpr double kTwoToMinus53 = 1.1102230246251565e-16; // nextDouble: 53 random mantissa bits to [0, 1)

/** Stafford's mix13, the splitmix64 finalizer. */
std::uint64_t mix13(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

/** Minecraft's Xoroshiro128++ RandomSource. */
struct Xoroshiro {
  std::uint64_t lo, hi;

  Xoroshiro(std::uint64_t lo_, std::uint64_t hi_) : lo(lo_), hi(hi_) {
    if (lo == 0 && hi == 0) {
      lo = kGoldenRatio64;
      hi = kSilverRatio64;
    }
  }

  static Xoroshiro fromSeed(std::int64_t seed) {
    const std::uint64_t l = static_cast<std::uint64_t>(seed) ^ kSilverRatio64;
    const std::uint64_t h = l + kGoldenRatio64;
    return {mix13(l), mix13(h)};
  }

  std::uint64_t nextLong() {
    const std::uint64_t l = lo;
    std::uint64_t m = hi;
    const std::uint64_t n = std::rotl(l + m, 17) + l;
    m ^= l;
    lo = std::rotl(l, 49) ^ m ^ (m << 21);
    hi = std::rotl(m, 28);
    return n;
  }

  /** Uniform in [0, bound): Lemire's multiply-shift with rejection, as Minecraft's nextInt. */
  std::uint32_t nextInt(std::uint32_t bound) {
    std::uint64_t l = nextLong() & kLow32;
    std::uint64_t m = l * bound;
    std::uint64_t n = m & kLow32;
    if (n < bound) {
      const std::uint64_t t = ((~static_cast<std::uint64_t>(bound) + 1) & kLow32) % bound;
      while (n < t) {
        l = nextLong() & kLow32;
        m = l * bound;
        n = m & kLow32;
      }
    }
    return static_cast<std::uint32_t>(m >> 32);
  }

  double nextDouble() { return static_cast<double>(nextLong() >> 11) * kTwoToMinus53; }

  struct PositionalFactory fork();
};

/** PositionalRandomFactory: forks named sources by MD5. */
struct PositionalFactory {
  std::uint64_t lo, hi;

  Xoroshiro fromHashOf(std::string_view name) const {
    const auto d = md5::digest(name);
    std::uint64_t a = 0, b = 0;
    for (int i = 0; i < 8; ++i) {
      a = a << 8 | d[i];
      b = b << 8 | d[8 + i];
    }
    return {a ^ lo, b ^ hi};
  }
};

PositionalFactory Xoroshiro::fork() {
  const std::uint64_t l = nextLong();
  const std::uint64_t h = nextLong();
  return {l, h};
}

constexpr std::uint32_t kPermSize = 256;
constexpr std::size_t kPermWordsPerTable = mcseed::kPermWords / mcseed::kTables;
constexpr std::size_t kOffsetsPerTable = mcseed::kOffsets / mcseed::kTables;

/** ImprovedNoise constructor: offsets, then the 256-entry permutation shuffle. */
void improvedNoiseTable(Xoroshiro rng, std::size_t table, mcseed::Tables &out) {
  for (std::size_t k = 0; k < kOffsetsPerTable; ++k) {
    out.offsets[table * kOffsetsPerTable + k] = static_cast<float>(rng.nextDouble() * kPermSize);
  }
  std::uint8_t p[kPermSize];
  for (std::uint32_t i = 0; i < kPermSize; ++i) {
    p[i] = static_cast<std::uint8_t>(i);
  }
  for (std::uint32_t i = 0; i < kPermSize; ++i) {
    const std::uint32_t j = rng.nextInt(kPermSize - i);
    std::swap(p[i], p[i + j]);
  }
  for (std::size_t k = 0; k < kPermWordsPerTable; ++k) { // MC_PERM_WORD: 4 bytes per word, little-endian
    out.perm[table * kPermWordsPerTable + k] =
        p[4 * k] | p[4 * k + 1] << 8 | p[4 * k + 2] << 16 | static_cast<std::uint32_t>(p[4 * k + 3]) << 24;
  }
}
} // namespace

namespace mcseed {

Tables makeTables(std::int64_t seed) {
  Tables tables;
  const PositionalFactory root = Xoroshiro::fromSeed(seed).fork(); // RandomState: seed -> forkPositional()
  for (std::size_t noise = 0; noise < std::size(kNoiseNames); ++noise) {
    Xoroshiro rng = root.fromHashOf("minecraft:" + std::string(kNoiseNames[noise]));
    const PositionalFactory first = rng.fork(); // NormalNoise: first Perlin, then second Perlin
    const PositionalFactory second = rng.fork();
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
