#pragma once

// Per-seed tables of the Minecraft world type (shaders/mc_terrain.hlsl): Minecraft's own noise seeding, ported from
// tools/gen_mc_terrain.py (Xoroshiro128++ RandomState, MD5-hashed octave forks, ImprovedNoise permutation shuffle).

#include <array>
#include <cstdint>
#include <string_view>

namespace mcseed {

inline constexpr std::size_t kOctaveRecords = 35;               // MC_OCTAVE_RECORDS in mc_noise_layout.hlsl
inline constexpr std::size_t kTables = 2 * kOctaveRecords;      // two ImprovedNoise samplers per octave record
inline constexpr std::size_t kPermWords = kTables * 64;         // 256 permutation bytes per table, 4 per word
inline constexpr std::size_t kOffsets = kTables * 3;            // xo, yo, zo per table

/** Everything of mc_terrain.hlsl that depends on the world seed. */
struct Tables {
  std::array<std::uint32_t, kPermWords> perm{}; // MC_PERM_WORD
  std::array<float, kOffsets> offsets{};         // MC_OFFSET
};

/** Build the tables of a Minecraft world seed, bit-identical to gen_mc_terrain.py --seed. */
Tables makeTables(std::int64_t seed);

/**
 * Seed from the text typed for a new world, as Minecraft does: a decimal 64-bit number as is, anything else by
 * Java's String.hashCode.
 */
std::int64_t seedFromText(std::string_view text);

} // namespace mcseed
