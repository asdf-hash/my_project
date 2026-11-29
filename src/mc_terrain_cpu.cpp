#include "mc_terrain_cpu.hpp"

#include "world_gen.hpp"

// The shared source (shaders/mc_terrain.hlsl), compiled as C++ against the active seed's tables. Built with
// -ffp-contract=off so it rounds like the shader.
namespace {
const mcseed::Tables *gMcTables = nullptr;
} // namespace
#define MC_PERM_WORD(i) (gMcTables->perm[(i)])
#define MC_OFFSET(i) (gMcTables->offsets[(i)])
#include "shaders/mc_terrain.hlsl"
#undef MC_PERM_WORD
#undef MC_OFFSET

namespace mcterrain {
namespace {

// Corner columns (mcColumnAt) are shared by the 16 block columns of a cell and by neighbouring cells, and cost ~100
// noise octaves each: cache them per thread, direct-mapped, tagged with the generator they came from.
struct CornerEntry {
  std::int32_t cellX;
  std::int32_t cellZ;
  std::uint32_t generation; // 0: empty
  McColumn column;
};
constexpr std::size_t kCornerCacheSize = 4096;
thread_local CornerEntry gCorners[kCornerCacheSize];

const McColumn &cachedColumn(std::int32_t cellX, std::int32_t cellZ, std::uint32_t generation) {
  const std::uint32_t hash =
      (static_cast<std::uint32_t>(cellX) * 0x9e3779b1u) ^ (static_cast<std::uint32_t>(cellZ) * 0x85ebca77u);
  CornerEntry &entry = gCorners[(hash ^ (hash >> 15)) % kCornerCacheSize];
  if (entry.generation != generation || entry.cellX != cellX || entry.cellZ != cellZ) {
    entry = {cellX, cellZ, generation, mcColumnAt(cellX, cellZ)};
  }
  return entry.column;
}

/** mcTerrainHeight with cached corners: same operations, so the same result. */
float heightAt(std::int32_t worldX, std::int32_t worldZ, std::uint32_t generation) {
  int cellX;
  int cellZ;
  McCell cell = mcCellWeights(static_cast<float>(worldX), static_cast<float>(worldZ), cellX, cellZ);
  for (uint i = 0u; i < 4u; ++i) {
    if (cell.w[i] > 0.0f) {
      cell.col[i] = cachedColumn(cellX + static_cast<int>(i & 1u), cellZ + static_cast<int>(i >> 1u), generation);
    }
  }
  return ceil(mcSurfaceYOfCell(cell) - MC_SEA_LEVEL);
}

std::uint32_t bindTables() {
  gMcTables = &worldgen::activeMcTables();
  // Generation 0 marks empty cache entries.
  return worldgen::activeGeneration() + 1u;
}

} // namespace

void sampleHeights8(const std::int32_t *worldX, const std::int32_t *worldZ, float *out) {
  const std::uint32_t generation = bindTables();
  for (int l = 0; l < 8; ++l) {
    out[l] = heightAt(worldX[l], worldZ[l], generation);
  }
}

void sampleHeightsGrad8(const std::int32_t *worldX, const std::int32_t *worldZ, float *outHeight, float *outGradX,
                        float *outGradZ) {
  const std::uint32_t generation = bindTables();
  for (int l = 0; l < 8; ++l) {
    const std::int32_t x = worldX[l];
    const std::int32_t z = worldZ[l];
    // mcTerrainHeightGrad's central differences.
    outGradX[l] = (heightAt(x + 1, z, generation) - heightAt(x - 1, z, generation)) * 0.5f;
    outGradZ[l] = (heightAt(x, z + 1, generation) - heightAt(x, z - 1, generation)) * 0.5f;
    outHeight[l] = heightAt(x, z, generation);
  }
}

float sampleHeightUncached(std::int32_t worldX, std::int32_t worldZ) {
  bindTables();
  return mcTerrainHeight(worldX, worldZ);
}

} // namespace mcterrain
