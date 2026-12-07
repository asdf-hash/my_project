#pragma once

#include "shaders/gpu_constants.hlsl"

#include <array>
#include <cstdint>
#include <string_view>

inline constexpr int CHUNK_SIZE = static_cast<int>(gpu::CHUNK_SIZE);

namespace world {
struct ChunkLod {
  int32_t x;   // chunk column x, in chunks
  int32_t z;   // chunk column z, in chunks
  int32_t lod; // level of detail; a tile spans `scale` = 1 << lod chunks per axis
  int32_t scale;

  bool operator==(const ChunkLod &) const = default;
};
inline constexpr int32_t kRenderDistance = 6;
// Square radius (in chunks) around the player whose columns are generated and meshed on the CPU (cpu_world.hpp);
// the GPU clipmap skips them.
inline constexpr int32_t kCpuChunkRadius = 8;
// Camera more than this many chunks above the CPU square's top: the CPU chunks are hidden and the clipmap picks every
// tile's LOD from distance alone instead of forcing LOD 0 around the square.
inline constexpr int32_t kCpuHideHeightChunks = 4;
// World layout and material layering, shared with the shaders (shaders/gpu_constants.hlsl).
inline constexpr float kCpuSeamBias = gpu::CPU_SEAM_BIAS;
inline constexpr uint32_t kNeighborCpuFlag = gpu::NEIGHBOR_CPU_FLAG;
inline constexpr int32_t kSeaLevel = gpu::SEA_LEVEL;
inline constexpr int32_t kMinTerrainHeight = gpu::MIN_TERRAIN_HEIGHT;
inline constexpr int32_t kMaxTerrainHeight = gpu::MAX_TERRAIN_HEIGHT;
inline constexpr int32_t kMaxColumnChunks = static_cast<int32_t>(gpu::MAX_COLUMN_CHUNKS);
// MAX_COLUMN_CHUNKS is a literal for the shaders' array sizes: it must cover LOD 0 over the whole height envelope.
static_assert(kMaxColumnChunks ==
              (kMaxTerrainHeight - 1) / CHUNK_SIZE - (kMinTerrainHeight - CHUNK_SIZE + 1) / CHUNK_SIZE + 1);
// The Default world type's layers (worldgen::Layers).
inline constexpr std::array<int32_t, 3> kTransitionHeights = std::to_array(gpu::DEFAULT_TRANSITION_HEIGHTS);
inline constexpr std::array<float, 3> kTransitionDither = std::to_array(gpu::DEFAULT_TRANSITION_DITHER);
inline constexpr float kDitherWavelength = gpu::DITHER_WAVELENGTH;
inline constexpr int32_t kFillerDepth = gpu::FILLER_DEPTH;
inline constexpr uint32_t kSeedDither = gpu::SEED_DITHER;
inline constexpr uint32_t kSeedDitherWhite = gpu::SEED_DITHER_WHITE;
// Surface block per height layer, bottom to top (one more entry than TRANSITION_HEIGHTS).
inline constexpr std::array<std::string_view, 4> kTerrainLayerBlocks{"sand", "grass", "stone", "snow"};
// The kFillerDepth blocks under a column's top block, per layer.
inline constexpr std::array<std::string_view, kTerrainLayerBlocks.size()> kTerrainLayerFillerBlocks{"sand", "dirt",
                                                                                                    "stone", "snow"};
// Everything deeper than the filler, per layer.
inline constexpr std::array<std::string_view, kTerrainLayerBlocks.size()> kTerrainLayerDeepBlocks{"stone", "stone",
                                                                                                  "stone", "stone"};
// Tree blocks (placement: shaders/vegetation_shared.hlsl).
inline constexpr std::string_view kTreeLogBlock = "log";
inline constexpr std::string_view kTreeLeavesBlock = "leaves";
} // namespace world
