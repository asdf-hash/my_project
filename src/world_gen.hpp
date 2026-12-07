#pragma once

// World types: which terrain generator a world uses, its seed, and its material layers. Chosen once per world
// (save::WorldInfo, level.dat) before any terrain is generated; the CPU terrain (terrain_cpu.hpp) and the GPU
// (chunk_compute.spv / chunk_compute_mc.spv) follow the active one.

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

#include "mc_seed.hpp"

namespace worldgen {

enum class WorldType : std::uint8_t {
  Default = 0,   // terrain_noise.hlsl: continents and 900-block mountain ranges
  Minecraft = 1, // mc_terrain.hlsl: Minecraft Java's overworld height field, seeded
};
inline constexpr std::array<WorldType, 2> kWorldTypes{WorldType::Default, WorldType::Minecraft};

/** Display / env name: "default", "minecraft". */
std::string_view typeName(WorldType type);
/** WorldType of a typeName (case-sensitive), if any. */
std::optional<WorldType> typeFromName(std::string_view name);

/**
 * Material layering of a world type. Must match TRANSITION_HEIGHTS / TRANSITION_DITHER in chunk_compute.slang (per
 * variant) and TREE_MAX_GROUND_ACTIVE in chunk_compute_mc.slang; slang.slang gets them through the scene UBO.
 */
struct Layers {
  std::array<std::int32_t, 3> heights; // tops of sand, grass, stone (snow above)
  std::array<float, 3> dither;         // per-column boundary shift, blocks, times the [-1, 1] dither
  std::int32_t treeMaxGround;          // highest tree ground: below the lowest dithered grass / stone boundary
};
const Layers &layersOf(WorldType type);

/**
 * Select the generator for this run's world. Call before any terrain is sampled.
 *
 * @param seeded Salt every hashCell with the seed (vegetation::gWorldSalt), so the Default terrain, trees and
 *     dither follow it. False for worlds from before seeded generation: salt 0 keeps their terrain unchanged.
 */
void setActive(WorldType type, std::int64_t seed, bool seeded = false);
/** hashCell salt of a seed: splitmix64 folded to 32 bits. */
std::uint32_t saltOf(std::int64_t seed);
WorldType activeType();
std::int64_t activeSeed();
const Layers &activeLayers();
/** Tables of the active seed (Minecraft type only). */
const mcseed::Tables &activeMcTables();
/** Incremented by every setActive (invalidates caches keyed on the generator). */
std::uint32_t activeGeneration();

} // namespace worldgen
