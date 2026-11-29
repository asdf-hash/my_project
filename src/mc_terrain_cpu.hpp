#pragma once

// CPU side of the Minecraft world type (shaders/mc_terrain.hlsl, the same source the GPU compiles), using the active
// seed (world_gen.hpp). terrain_cpu.hpp's entry points forward here for Minecraft worlds.

#include <cstdint>

namespace mcterrain {

/** Integer surface heights (exclusive top of the solid column) at 8 world columns. */
void sampleHeights8(const std::int32_t *worldX, const std::int32_t *worldZ, float *out);

/** sampleHeights8 plus the central-difference slope (mcTerrainHeightGrad). */
void sampleHeightsGrad8(const std::int32_t *worldX, const std::int32_t *worldZ, float *outHeight, float *outGradX,
                        float *outGradZ);

/** mcTerrainHeight without the corner cache (tests: the shader's exact code path). */
float sampleHeightUncached(std::int32_t worldX, std::int32_t worldZ);

} // namespace mcterrain
