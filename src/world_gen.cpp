#include "world_gen.hpp"

#include <memory>

#include "vegetation.hpp"
#include "world.hpp"

namespace worldgen {
namespace {

// Default: world.hpp kTransitionHeights / kTransitionDither, trees up to vegetation::TREE_MAX_GROUND.
constexpr Layers kDefaultLayers{world::kTransitionHeights, world::kTransitionDither, vegetation::TREE_MAX_GROUND};
// Minecraft (engine y = vanilla y - 63): beaches and seabed sand to vanilla y 65, grass to ~130 (meadows, forests),
// stone to ~168 (stony peaks, windswept slopes), snow above (frozen / jagged peaks).
constexpr Layers kMinecraftLayers{{2, 67, 105}, {0.0f, 6.0f, 6.0f}, 60};
static_assert(kMinecraftLayers.treeMaxGround < kMinecraftLayers.heights[1] - 6);
static_assert(vegetation::TREE_MIN_GROUND > kMinecraftLayers.heights[0]);

WorldType gType = WorldType::Default;
std::int64_t gSeed = 0;
std::unique_ptr<mcseed::Tables> gTables;
std::uint32_t gGeneration = 0;

} // namespace

std::string_view typeName(WorldType type) { return type == WorldType::Minecraft ? "minecraft" : "default"; }

std::optional<WorldType> typeFromName(std::string_view name) {
  for (const WorldType type : kWorldTypes) {
    if (typeName(type) == name) {
      return type;
    }
  }
  return std::nullopt;
}

const Layers &layersOf(WorldType type) { return type == WorldType::Minecraft ? kMinecraftLayers : kDefaultLayers; }

std::uint32_t saltOf(std::int64_t seed) {
  std::uint64_t z = static_cast<std::uint64_t>(seed) + 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
  z ^= z >> 31u;
  return static_cast<std::uint32_t>(z ^ (z >> 32u));
}

void setActive(WorldType type, std::int64_t seed, bool seeded) {
  gType = type;
  gSeed = seed;
  vegetation::gWorldSalt = seeded ? saltOf(seed) : 0u;
  gTables = type == WorldType::Minecraft ? std::make_unique<mcseed::Tables>(mcseed::makeTables(seed)) : nullptr;
  ++gGeneration;
}

WorldType activeType() { return gType; }
std::int64_t activeSeed() { return gSeed; }
const Layers &activeLayers() { return layersOf(gType); }

const mcseed::Tables &activeMcTables() {
  static const mcseed::Tables kEmpty{};
  return gTables ? *gTables : kEmpty;
}

std::uint32_t activeGeneration() { return gGeneration; }

} // namespace worldgen

// vegetation_shared.hlsl treeGroundOk: the active world type's tree band.
int vegetation::treeMaxGround() { return worldgen::activeLayers().treeMaxGround; }
