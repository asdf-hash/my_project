#pragma once

// A generated world for tests: the Default world type on a fixed seed, with made-up block ids that follow the
// registry's rules (bit 9 set = non-opaque).

#include "cpu_world.hpp"
#include "world_gen.hpp"

#include <memory>

namespace testworld {

inline constexpr std::int64_t kSeed = 12345;
inline constexpr std::uint16_t kNonOpaqueBit = 0x200;

inline cpuworld::TerrainBlockIds blockIds() {
  cpuworld::TerrainBlockIds ids;
  ids.top = {1, 2, 3, 4};
  ids.filler = {5, 6, 7, 8};
  ids.deep = {9, 10, 11, 12};
  ids.ocean = kNonOpaqueBit | 20;
  ids.log = 13;
  ids.leaves = kNonOpaqueBit | 14;
  return ids;
}

/** Column (cx, cz) of the test world. */
inline std::shared_ptr<cpuworld::Column> column(std::int32_t cx, std::int32_t cz) {
  worldgen::setActive(worldgen::WorldType::Default, kSeed, true);
  return cpuworld::generateColumn(cx, cz, blockIds());
}

} // namespace testworld
