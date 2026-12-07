#pragma once

// RAM data of the CPU-owned columns (cpu_world.hpp): a padded heightmap plus voxels for the chunks crossing the
// surface. Chunks outside that range store nothing and follow the heightmap.

#include "block_registry.hpp"
#include "shaders/gpu_shared.hlsl"
#include "vegetation.hpp"
#include "world.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace cpuworld {

inline constexpr int32_t kPad = CHUNK_SIZE + 2; // 34: one border column on each side
inline constexpr uint16_t kAir = 0xffffu;       // block id of air in VoxelChunk::ids (bit 9 set)
// Stands for "some opaque terrain block" where a cell has no voxel storage (below a column's stored chunks).
inline constexpr uint16_t kBuriedTerrain = 0;
inline constexpr int32_t kVoxelsPerChunk = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;
using BlockXYZ = std::array<int32_t, 3>; // world block coordinates
// Steps to the six face neighbors of a cell: +x, -x, +y, -y, +z, -z.
inline constexpr std::array<BlockXYZ, 6> kFaceSteps{
    {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};

/** Floor division; `divisor` must be positive. */
inline int32_t floorDiv(int32_t value, int32_t divisor) {
  return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}

// Block ids for the height layers (world::kTerrainLayer*Blocks resolved through the block registry).
struct TerrainBlockIds {
  std::array<uint16_t, 4> top{};
  std::array<uint16_t, 4> filler{};
  std::array<uint16_t, 4> deep{};
  // Non-opaque; fills empty cells below world::kSeaLevel. kAir disables the ocean.
  uint16_t ocean = 0xffffu;
  // Log is opaque, leaves are not. kAir in either disables trees.
  uint16_t log = 0xffffu;
  uint16_t leaves = 0xffffu;
};

// What a cell holds, as far as the voxel masks are concerned. The one rule every writer of VoxelChunk follows.
enum class CellKind : uint8_t { Air, Opaque, Ocean, NonOpaque };

/** Kind of block `id` in a column whose ocean block is `oceanId` (kAir: no ocean). */
inline CellKind classifyCell(uint16_t id, uint16_t oceanId) {
  if (blocks::isOpaque(id)) {
    return CellKind::Opaque;
  }
  if (id == kAir) {
    return CellKind::Air;
  }
  return id == oceanId ? CellKind::Ocean : CellKind::NonOpaque;
}

struct VoxelChunk {
  // Column-major: index (z * 32 + x) * 32 + y, so a column's cells are contiguous.
  std::array<uint16_t, kVoxelsPerChunk> ids;
  // Bit y set = opaque (a block whose id has bit 9 clear; air has it set), index z * 32 + x.
  std::array<uint32_t, CHUNK_SIZE * CHUNK_SIZE> solid;
  // Bit y set = ocean, index z * 32 + x. Ocean is non-opaque, so these cells are never in `solid`.
  std::array<uint32_t, CHUNK_SIZE * CHUNK_SIZE> ocean;
  // Cells holding a non-opaque block other than air and ocean; the per-cell non-opaque mesher skips chunks at 0.
  uint16_t nonOpaqueCount = 0;

  /** Index into `ids` of chunk-local cell (x, y, z). */
  static constexpr int32_t index(int32_t x, int32_t y, int32_t z) { return (z * CHUNK_SIZE + x) * CHUNK_SIZE + y; }

  /**
   * Put block `id` into chunk-local cell (lx, ly, lz), keeping the masks and the non-opaque count in step.
   *
   * @return whether the cell's opacity changed.
   */
  bool setCell(int32_t lx, int32_t ly, int32_t lz, uint16_t id, uint16_t oceanId) {
    uint16_t &cell = ids[index(lx, ly, lz)];
    const CellKind before = classifyCell(cell, oceanId);
    const CellKind after = classifyCell(id, oceanId);
    cell = id;
    nonOpaqueCount = static_cast<uint16_t>(nonOpaqueCount - (before == CellKind::NonOpaque ? 1 : 0) +
                                           (after == CellKind::NonOpaque ? 1 : 0));
    const uint32_t bit = 1u << ly;
    const int32_t columnIndex = lz * CHUNK_SIZE + lx;
    solid[columnIndex] = after == CellKind::Opaque ? solid[columnIndex] | bit : solid[columnIndex] & ~bit;
    ocean[columnIndex] = after == CellKind::Ocean ? ocean[columnIndex] | bit : ocean[columnIndex] & ~bit;
    return (before == CellKind::Opaque) != (after == CellKind::Opaque);
  }

  /** Recompute the masks and the non-opaque count from `ids`, after they were overwritten wholesale. */
  void rebuildMasks(uint16_t oceanId) {
    nonOpaqueCount = 0;
    for (int32_t columnIndex = 0; columnIndex < CHUNK_SIZE * CHUNK_SIZE; ++columnIndex) {
      uint32_t solidBits = 0u;
      uint32_t oceanBits = 0u;
      for (int32_t ly = 0; ly < CHUNK_SIZE; ++ly) {
        switch (classifyCell(ids[columnIndex * CHUNK_SIZE + ly], oceanId)) {
        case CellKind::Opaque:
          solidBits |= 1u << ly;
          break;
        case CellKind::Ocean:
          oceanBits |= 1u << ly;
          break;
        case CellKind::NonOpaque:
          ++nonOpaqueCount;
          break;
        case CellKind::Air:
          break;
        }
      }
      solid[columnIndex] = solidBits;
      ocean[columnIndex] = oceanBits;
    }
  }
};

// One chunk column the CPU owns. The terrain it was generated from is plain read-only data; its voxels are private and
// change only through writeCell / storeChunk / loadSavedChunk, which keep masks, sky tops and `edited` consistent.
// Copies share voxel chunks (cpu_world.cpp cloneColumn); a chunk is copied before its first write, so a published
// column never changes under the workers reading it.
class Column {
public:
  int32_t cx = 0; // chunk column x, in chunks
  int32_t cz = 0; // chunk column z, in chunks
  // Raw surface heights over the padded 34x34 area, index padIndex(lx, lz) for column-local lx, lz in -1..32.
  std::array<float, kPad * kPad> rawHeights{};
  // Interior column tops in blocks (first air block), as generateHeights computes them at LOD 0.
  std::array<int32_t, CHUNK_SIZE * CHUNK_SIZE> heights{};
  std::array<float, CHUNK_SIZE * CHUNK_SIZE> dither{}; // layer-boundary dither per interior column, index lz * 32 + lx
  // Tree candidates by slot (vegetation_shared.hlsl treeCandidate); trunkHeight 0 where there is none. Every tree
  // lies inside this column; canopies may overlap.
  std::array<vegetation::TreeInstance, vegetation::TREE_SLOTS> trees{};
  // Block id of ocean cells (TerrainBlockIds::ocean); unstored cells between the column top and sea level are ocean.
  uint16_t oceanId = kAir;

  /** Index into `rawHeights` of column-local (lx, lz), each in -1..32. */
  static constexpr int32_t padIndex(int32_t lx, int32_t lz) { return (lz + 1) * kPad + (lx + 1); }

  /** Height of a border cell (lx or lz of -1 or 32), biased down by kCpuSeamBias so a seam wall can only lengthen. */
  int32_t borderHeight(int32_t lx, int32_t lz) const {
    return std::max(static_cast<int32_t>(std::floor(rawHeights[padIndex(lx, lz)] - world::kCpuSeamBias)),
                    world::kMinTerrainHeight);
  }
  /** Interior column top (first air block). */
  int32_t height(int32_t lx, int32_t lz) const { return heights[lz * CHUNK_SIZE + lx]; }

  // Voxel chunks cover chunkY in [firstChunkY(), chunkEnd()); null slots there are unstored and follow the heightmap
  // like chunks outside the range (e.g. fully ocean chunks between seabed and surface).
  int32_t firstChunkY() const { return firstChunkY_; }
  int32_t chunkEnd() const { return firstChunkY_ + static_cast<int32_t>(chunks_.size()); }
  /** Stored voxels of chunk `chunkY`, or null if unstored. */
  const VoxelChunk *chunk(int32_t chunkY) const {
    const int32_t i = chunkY - firstChunkY_;
    return i >= 0 && i < static_cast<int32_t>(chunks_.size()) ? chunks_[i].get() : nullptr;
  }
  /** Whether chunk `chunkY` is the same stored object in both columns (copies share chunks until written). */
  bool sharesChunk(const Column &other, int32_t chunkY) const {
    return chunk(chunkY) != nullptr && chunk(chunkY) == other.chunk(chunkY);
  }
  /** Blocks were broken, placed or flooded here, so the voxels no longer follow the heightmap. */
  bool edited() const { return edited_; }

  /**
   * Lowest world y of interior column (lx, lz) with no opaque cell at or above it: cells from here up see open sky
   * (skylight seeds).
   */
  int32_t skyTop(int32_t lx, int32_t lz) const { return skyTop_[lz * CHUNK_SIZE + lx]; }
  // World y range [shadowLow(), shadowHigh()) covering every non-opaque cell below its column's skyTop (cells
  // skylight reaches only sideways). Empty for plain heightmap terrain, so computeSkyLight can skip most chunks;
  // after edits it only grows (a conservative superset).
  int32_t shadowLow() const { return shadowLow_; }
  int32_t shadowHigh() const { return shadowHigh_; }

  /** Ocean bits of column (lx, lz) within chunk `chunkY` (bit y = chunk-local cell y). */
  uint32_t ocean32(int32_t lx, int32_t lz, int32_t chunkY) const {
    if (const VoxelChunk *voxels = chunk(chunkY)) {
      return voxels->ocean[lz * CHUNK_SIZE + lx];
    }
    return oceanId == kAir ? 0u : oceanMask(height(lx, lz), chunkY);
  }

  /** Opaque bits of column (lx, lz) within chunk `chunkY` (bit y = chunk-local cell y). */
  uint32_t solid32(int32_t lx, int32_t lz, int32_t chunkY) const {
    if (const VoxelChunk *voxels = chunk(chunkY)) {
      return voxels->solid[lz * CHUNK_SIZE + lx];
    }
    return heightMask(height(lx, lz), chunkY);
  }

  /** Whether column-local cell (lx, y, lz) is opaque; y is in world blocks. */
  bool isSolid(int32_t lx, int32_t y, int32_t lz) const {
    const int32_t chunkY = floorDiv(y, CHUNK_SIZE);
    if (const VoxelChunk *voxels = chunk(chunkY)) {
      return (voxels->solid[lz * CHUNK_SIZE + lx] >> (y - chunkY * CHUNK_SIZE)) & 1u;
    }
    return y < height(lx, lz);
  }

  /**
   * Block at column-local cell (lx, y, lz). Unstored cells follow the heightmap: kBuriedTerrain below the top, then
   * ocean below sea level, then kAir.
   */
  uint16_t blockId(int32_t lx, int32_t y, int32_t lz) const {
    const int32_t chunkY = floorDiv(y, CHUNK_SIZE);
    if (const VoxelChunk *voxels = chunk(chunkY)) {
      return voxels->ids[VoxelChunk::index(lx, y - chunkY * CHUNK_SIZE, lz)];
    }
    return y < height(lx, lz) ? kBuriedTerrain : emptyCell(y);
  }
  /** What a non-terrain cell at height y holds: ocean below sea level, else air. */
  uint16_t emptyCell(int32_t y) const { return y < world::kSeaLevel ? oceanId : kAir; }

  /** Bits of chunk `chunkY` below a column top at `height` (all 32 set when the top is above the chunk). */
  static uint32_t heightMask(int32_t height, int32_t chunkY) {
    const int32_t n = std::clamp(height - chunkY * CHUNK_SIZE, 0, CHUNK_SIZE);
    return n >= CHUNK_SIZE ? 0xffffffffu : (1u << n) - 1u; // a shift by 32 would be undefined
  }
  /** Bits of chunk `chunkY` between a column top at `height` and sea level (the implicit ocean). */
  static uint32_t oceanMask(int32_t height, int32_t chunkY) {
    return heightMask(world::kSeaLevel, chunkY) & ~heightMask(height, chunkY);
  }

  // Building a freshly generated column (cpu_world.cpp generateColumn): its stored range, then the sky tops.
  /** Start the stored range at chunk `chunkY`; chunks are appended upward from it. */
  void beginChunks(int32_t chunkY) {
    firstChunkY_ = chunkY;
    chunks_.clear();
  }
  /** Append the next chunk of the stored range (null: unstored). */
  void appendChunk(std::shared_ptr<VoxelChunk> voxels) { chunks_.push_back(std::move(voxels)); }
  /** Compute every sky top and the shadow range from the voxels. */
  void rescanSkyTops();

  // Edits (main thread, on a column copy before it is published; cpu_world.cpp).
  /** Give chunk `chunkY` voxel storage filled from the heightmap, if it has none. */
  void storeChunk(int32_t chunkY, const TerrainBlockIds &ids);
  /**
   * Put block `id` into column-local cell (lx, y, lz): stores the chunk if needed, copies it if shared, updates the
   * masks and sky top, and marks the column edited.
   *
   * @return whether the cell's opacity changed (skylight around it may differ).
   */
  bool writeCell(int32_t lx, int32_t y, int32_t lz, uint16_t id, const TerrainBlockIds &ids);
  /** Replace chunk `chunkY`'s voxels with saved block ids and mark the column edited. Call rescanSkyTops after. */
  void loadSavedChunk(int32_t chunkY, const std::array<uint16_t, kVoxelsPerChunk> &blockIds,
                      const TerrainBlockIds &ids);

private:
  /** Chunk `chunkY`, stored and owned by this column alone (copied if it is still shared with another column). */
  VoxelChunk &writableChunk(int32_t chunkY, const TerrainBlockIds &ids);
  /** Recompute skyTop of column (lx, lz) and grow the shadow range by its non-opaque cells under it. */
  void rescanSkyTop(int32_t lx, int32_t lz);

  int32_t firstChunkY_ = 0;
  std::vector<std::shared_ptr<VoxelChunk>> chunks_;
  bool edited_ = false;
  std::array<int32_t, CHUNK_SIZE * CHUNK_SIZE> skyTop_{};
  int32_t shadowLow_ = std::numeric_limits<int32_t>::max();
  int32_t shadowHigh_ = std::numeric_limits<int32_t>::min();
};

// One cluster of a chunk's quads per 8x8 column tile (shaders/gpu_shared.hlsl).
using QuadCluster = gpu::QuadCluster;
inline constexpr uint32_t kClustersPerChunk = gpu::CLUSTERS_PER_CHUNK;

// One corner of a smooth-terrain quad (renderer smooth mode; slang.slang smoothVertMain). Four per opaque face, in
// the order the shared {0,1,2, 0,2,3} quad index pattern draws front facing.
struct SmoothVertex {
  // Chunk-local position in 1/kSmoothFixedOne blocks, biased by one block (kSmoothFixedOne) so offsets below the
  // chunk origin stay positive.
  uint16_t x, y, z;
  // Block id (bits 0-9) | face direction (10-12, 0..5 = +x, -x, +y, -y, +z, -z).
  uint16_t material;
  // Unit normal as signed bytes x (bits 0-7), y (8-15), z (16-23) | skylight 0..15 (26-29).
  uint32_t normalLight;
};
static_assert(sizeof(SmoothVertex) == 12);
inline constexpr int32_t kSmoothFixedOne = 256;

struct ChunkMesh {
  int32_t cy = 0; // chunk y, in chunks
  // Packed quads (QuadBuffer layout) in cluster order; every quad shares chunkOffset (ChunkOffsets layout).
  std::vector<uint64_t> quads;
  // Smooth mode's Surface Nets quads (4 vertices each): the opaque surface, then from smoothOpaqueVertices on the
  // foliage surface (non-opaque blocks but the ocean, drawn in the cutout pass). Ocean faces are only in `quads`.
  std::vector<SmoothVertex> smoothVertices;
  uint32_t smoothOpaqueVertices = 0;
  uint64_t chunkOffset = 0;
  std::array<QuadCluster, kClustersPerChunk> clusters{};
  // Translucent (ocean) faces for the blended pass: same tile layout, quads stored after the opaque ones.
  std::array<QuadCluster, kClustersPerChunk> translucentClusters{};
};

// The column being meshed and its 8 neighbors; null where a neighbor isn't loaded (the center's border heights are
// used instead).
struct Neighborhood {
  const Column *columns[3][3]{}; // [dz + 1][dx + 1]
  /** The column being meshed. */
  const Column &center() const { return *columns[1][1]; }
};

} // namespace cpuworld
