#include "cpu_world.hpp"

#include "cpu_light.hpp"
#include "simd.hpp"
#include "terrain_cpu.hpp"
#include "world_gen.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace cpuworld {
namespace {

using simd::I8;
using simd::M8;

constexpr int32_t N = CHUNK_SIZE; // short alias: chunk edge, in blocks

/**
 * Write the column's trees into chunk `chunkY`, only into cells the terrain leaves empty; where trees overlap, log
 * wins over leaves. Same rule as treeCellBlock in chunk_compute.slang.
 *
 * @param chunkY Chunk y, in chunks.
 * @param voxels The chunk's voxels, already filled from the heightmap.
 */
void stampTrees(const Column &column, int32_t chunkY, const TerrainBlockIds &ids, VoxelChunk &voxels) {
  if (ids.log == kAir || ids.leaves == kAir) {
    return;
  }
  const int32_t bottom = chunkY * N;
  const int32_t originX = column.cx * N;
  const int32_t originZ = column.cz * N;
  for (const vegetation::TreeInstance &tree : column.trees) {
    if (tree.trunkHeight == 0) {
      continue;
    }
    const int32_t yBegin = std::max(tree.ground, bottom);
    const int32_t yEnd = std::min(tree.ground + vegetation::TREE_MAX_ABOVE, bottom + N);
    for (int32_t y = yBegin; y < yEnd; ++y) {
      for (int32_t dz = -vegetation::TREE_RADIUS; dz <= vegetation::TREE_RADIUS; ++dz) {
        for (int32_t dx = -vegetation::TREE_RADIUS; dx <= vegetation::TREE_RADIUS; ++dx) {
          const int32_t wx = tree.trunkX + dx; // world block x
          const int32_t wz = tree.trunkZ + dz;
          const uint32_t block = vegetation::treeBlockAt(tree, wx, y, wz);
          const int32_t lx = wx - originX; // column-local x
          const int32_t lz = wz - originZ;
          if (block == vegetation::TREE_NONE || y < column.height(lx, lz)) {
            continue;
          }
          const int32_t ly = y - bottom; // chunk-local y
          if (block == vegetation::TREE_LEAVES && voxels.ids[VoxelChunk::index(lx, ly, lz)] == ids.log) {
            continue;
          }
          voxels.setCell(lx, ly, lz, block == vegetation::TREE_LOG ? ids.log : ids.leaves, column.oceanId);
        }
      }
    }
  }
}

/**
 * Fill one voxel chunk from the heightmap, then stamp trees. CPU twin of faceBlockType / selectBlockType at LOD 0:
 * cells within one block of a dithered layer boundary take their material from the column top, not their own height.
 *
 * @param chunkY Chunk y, in chunks.
 * @param voxels Overwritten completely.
 */
void fillChunk(const Column &column, int32_t chunkY, const TerrainBlockIds &ids, VoxelChunk &voxels) {
  const int32_t bottom = chunkY * N;
  // Solid masks, 8 columns at a time: (1 << clamp(h - bottom, 0, 32)) - 1, where a shift of 32 gives 0 - 1 = ~0.
  for (int32_t i = 0; i < N * N; i += 8) {
    const I8 h = I8::load(&column.heights[i]); // column tops
    const I8 filled = simd::max(simd::min(h - I8(bottom), I8(N)), I8(0));
    (simd::sllv(I8(1), filled) - I8(1)).store(reinterpret_cast<int32_t *>(&voxels.solid[i]));
  }
  const uint32_t sea = column.oceanId == kAir ? 0u : Column::heightMask(world::kSeaLevel, chunkY);
  for (int32_t i = 0; i < N * N; ++i) {
    voxels.ocean[i] = sea & ~voxels.solid[i];
  }

  /** Per lane, table[layer] for layer in 0..3. */
  auto layerSelect = [](I8 layer, const std::array<uint16_t, 4> &table) {
    return simd::select(
        layer == I8(0), I8(table[0]),
        simd::select(layer == I8(1), I8(table[1]), simd::select(layer == I8(2), I8(table[2]), I8(table[3]))));
  };

  const worldgen::Layers &layers = worldgen::activeLayers();
  for (int32_t z = 0; z < N; ++z) {
    for (int32_t x = 0; x < N; ++x) {
      const int32_t height = column.height(x, z);
      uint16_t *cells = &voxels.ids[VoxelChunk::index(x, 0, z)];
      if (height <= bottom) {
        for (int32_t y = 0; y < N; ++y) {
          cells[y] = column.emptyCell(bottom + y);
        }
        continue;
      }
      const float dither = column.dither[z * N + x];
      std::array<int32_t, world::kTransitionHeights.size()> transition{};
      for (size_t t = 0; t < transition.size(); ++t) {
        transition[t] = layers.heights[t] + static_cast<int32_t>(std::round(dither * layers.dither[t]));
      }
      const I8 h(height);
      for (int32_t y0 = 0; y0 < N; y0 += 8) {
        const I8 y = I8(bottom + y0) + I8::iota(); // world y of 8 consecutive cells
        // Cells next to a boundary use the column top for their material (the near test covers t - 1 and t).
        M8 near = y == I8(transition[0] - 1);
        for (const int32_t t : transition) {
          near = near | (y == I8(t - 1)) | (y == I8(t));
        }
        const I8 materialY = simd::select(near, h, y);
        I8 layer(0);
        for (const int32_t t : transition) {
          layer = layer - simd::maskBits(materialY > I8(t - 1)); // += materialY >= t
        }
        const I8 depth = h - I8(1) - y; // 0 at the top block, negative above the terrain
        I8 id = simd::select(depth == I8(0), layerSelect(layer, ids.top),
                             simd::select(I8(world::kFillerDepth) > depth - I8(1), layerSelect(layer, ids.filler),
                                          layerSelect(layer, ids.deep)));
        id = simd::select(depth > I8(-1), id, simd::select(I8(world::kSeaLevel) > y, I8(column.oceanId), I8(kAir)));
        alignas(32) int32_t lanes[8];
        id.store(lanes);
        for (int i = 0; i < 8; ++i) {
          cells[y0 + i] = static_cast<uint16_t>(lanes[i]);
        }
      }
    }
  }
  stampTrees(column, chunkY, ids, voxels);
}

/** Copy of a column that shares its voxel chunks; Column::writableChunk unshares one before writing it. */
std::shared_ptr<Column> cloneColumn(const Column &source) { return std::make_shared<Column>(source); }

/**
 * Replace a generated column's voxels with saved ones (unsaved slots in between keep following the heightmap), then
 * rebuild the sky tops.
 */
void applySaved(Column &column, const save::SavedColumn &saved, const TerrainBlockIds &ids) {
  for (size_t i = 0; i < saved.chunks.size(); ++i) {
    if (saved.chunks[i] != nullptr) {
      column.loadSavedChunk(saved.firstChunkY + static_cast<int32_t>(i), *saved.chunks[i], ids);
    }
  }
  column.rescanSkyTops();
}

} // namespace

void Column::rescanSkyTops() {
  for (int32_t lz = 0; lz < N; ++lz) {
    for (int32_t lx = 0; lx < N; ++lx) {
      rescanSkyTop(lx, lz);
    }
  }
}

void Column::rescanSkyTop(int32_t lx, int32_t lz) {
  int32_t top = std::min(height(lx, lz), firstChunkY_ * N);
  for (int32_t chunkY = chunkEnd() - 1; chunkY >= firstChunkY_; --chunkY) {
    if (const uint32_t bits = solid32(lx, lz, chunkY); bits != 0u) {
      top = chunkY * N + N - std::countl_zero(bits);
      break;
    }
  }
  skyTop_[lz * N + lx] = top;
  // Below the stored range everything is opaque (heights never drop below firstChunkY's base).
  for (int32_t chunkY = firstChunkY_; chunkY * N < top; ++chunkY) {
    const int32_t base = chunkY * N;
    uint32_t open = ~solid32(lx, lz, chunkY);
    if (top - base < N) {
      open &= (1u << (top - base)) - 1u;
    }
    if (open != 0u) {
      shadowLow_ = std::min(shadowLow_, base + std::countr_zero(open));
      shadowHigh_ = std::max(shadowHigh_, base + N - std::countl_zero(open));
    }
  }
}

void Column::storeChunk(int32_t chunkY, const TerrainBlockIds &ids) {
  // Slots added between chunkY and the stored range stay null (unstored).
  if (chunks_.empty()) {
    firstChunkY_ = chunkY;
    chunks_.emplace_back();
  }
  while (chunkY < firstChunkY_) {
    chunks_.insert(chunks_.begin(), nullptr);
    --firstChunkY_;
  }
  while (chunkY >= chunkEnd()) {
    chunks_.emplace_back();
  }
  std::shared_ptr<VoxelChunk> &slot = chunks_[static_cast<size_t>(chunkY - firstChunkY_)];
  if (slot == nullptr) {
    slot = std::make_shared_for_overwrite<VoxelChunk>(); // fillChunk writes every cell: skip the zero-fill
    fillChunk(*this, chunkY, ids, *slot);
  }
}

VoxelChunk &Column::writableChunk(int32_t chunkY, const TerrainBlockIds &ids) {
  storeChunk(chunkY, ids);
  std::shared_ptr<VoxelChunk> &slot = chunks_[static_cast<size_t>(chunkY - firstChunkY_)];
  // Chunk references are only added on the main thread (cloneColumn), so a count of 1 can't be stale. A worker
  // dropping an old column can only lower the count, which at worst causes an extra copy.
  if (slot.use_count() > 1) {
    slot = std::make_shared<VoxelChunk>(*slot);
  }
  return *slot;
}

bool Column::writeCell(int32_t lx, int32_t y, int32_t lz, uint16_t id, const TerrainBlockIds &ids) {
  const int32_t chunkY = floorDiv(y, N);
  const bool opacityChanged = writableChunk(chunkY, ids).setCell(lx, y - chunkY * N, lz, id, oceanId);
  if (opacityChanged) {
    rescanSkyTop(lx, lz);
  }
  edited_ = true;
  return opacityChanged;
}

void Column::loadSavedChunk(int32_t chunkY, const std::array<uint16_t, kVoxelsPerChunk> &blockIds,
                            const TerrainBlockIds &ids) {
  VoxelChunk &voxels = writableChunk(chunkY, ids);
  voxels.ids = blockIds;
  voxels.rebuildMasks(oceanId);
  edited_ = true;
}

std::shared_ptr<Column> generateSavedColumn(int32_t cx, int32_t cz, const TerrainBlockIds &ids,
                                            const save::SavedColumn &saved) {
  std::shared_ptr<Column> column = generateColumn(cx, cz, ids);
  applySaved(*column, saved, ids);
  return column;
}

void columnChunkIds(const Column &column, int32_t chunkY, const TerrainBlockIds &ids,
                    std::array<uint16_t, kVoxelsPerChunk> &out) {
  if (const VoxelChunk *voxels = column.chunk(chunkY)) {
    out = voxels->ids;
    return;
  }
  auto filled = std::make_unique_for_overwrite<VoxelChunk>();
  fillChunk(column, chunkY, ids, *filled);
  out = filled->ids;
}

std::shared_ptr<Column> generateColumn(int32_t cx, int32_t cz, const TerrainBlockIds &ids) {
  auto column = std::make_shared<Column>();
  column->cx = cx;
  column->cz = cz;
  column->oceanId = ids.ocean;
  const int32_t originX = cx * N;
  const int32_t originZ = cz * N;

  // Padded heights, 8 cells per call; the last batch is partly unused (lanes clamped to the last cell).
  constexpr int32_t padCells = kPad * kPad;
  alignas(32) int32_t xs[8], zs[8];
  alignas(32) float out[8];
  for (int32_t i = 0; i < padCells; i += 8) {
    for (int32_t l = 0; l < 8; ++l) { // l: SIMD lane
      const int32_t cell = std::min(i + l, padCells - 1);
      xs[l] = originX + cell % kPad - 1;
      zs[l] = originZ + cell / kPad - 1;
    }
    terrain::sampleHeights8(xs, zs, out);
    for (int32_t l = 0; l < 8 && i + l < padCells; ++l) {
      column->rawHeights[static_cast<size_t>(i + l)] = out[l];
    }
  }
  int32_t interiorMax = world::kMinTerrainHeight;
  int32_t interiorMin = world::kMaxTerrainHeight;
  int32_t paddedMin = world::kMaxTerrainHeight;
  for (int32_t lz = -1; lz <= N; ++lz) {
    for (int32_t lx = -1; lx <= N; ++lx) {
      const bool interior = lx >= 0 && lx < N && lz >= 0 && lz < N;
      if (interior) {
        const int32_t h = std::max(static_cast<int32_t>(std::floor(column->rawHeights[Column::padIndex(lx, lz)])),
                                   world::kMinTerrainHeight);
        column->heights[static_cast<size_t>(lz * N + lx)] = h;
        interiorMax = std::max(interiorMax, h);
        interiorMin = std::min(interiorMin, h);
        paddedMin = std::min(paddedMin, h);
      } else {
        paddedMin = std::min(paddedMin, column->borderHeight(lx, lz));
      }
    }
  }

  // Dither per column (chunk_compute.slang samples at cell origin + scale / 2, i.e. the column itself at LOD 0).
  for (int32_t i = 0; i < N * N; i += 8) {
    for (int32_t l = 0; l < 8; ++l) {
      xs[l] = originX + (i + l) % N;
      zs[l] = originZ + (i + l) / N;
    }
    terrain::sampleDither8(xs, zs, &column->dither[static_cast<size_t>(i)]);
  }

  // Trees: TREE_SLOTS candidates (interior trunks), steepness from the noise gradient at each trunk (8 per call).
  int32_t treeTop = world::kMinTerrainHeight;
  if (ids.log != kAir && ids.leaves != kAir) {
    static_assert(vegetation::TREE_SLOTS % 8 == 0);
    for (int32_t i = 0; i < vegetation::TREE_SLOTS; i += 8) {
      int32_t tx[8], tz[8]; // trunk world x / z per lane
      float heights[8], gradX[8], gradZ[8];
      for (int32_t l = 0; l < 8; ++l) {
        column->trees[static_cast<size_t>(i + l)] =
            vegetation::treeCandidate(vegetation::int2(cx, cz), static_cast<uint32_t>(i + l));
        tx[l] = column->trees[static_cast<size_t>(i + l)].trunkX;
        tz[l] = column->trees[static_cast<size_t>(i + l)].trunkZ;
      }
      terrain::sampleHeightsGrad8(tx, tz, heights, gradX, gradZ);
      for (int32_t l = 0; l < 8; ++l) {
        vegetation::TreeInstance &tree = column->trees[static_cast<size_t>(i + l)];
        if (tree.trunkHeight == 0) {
          continue;
        }
        const int32_t lx = tree.trunkX - originX;
        const int32_t lz = tree.trunkZ - originZ;
        tree.ground = column->height(lx, lz);
        if (vegetation::treeGroundOk(tree.ground, vegetation::treeSteepness(gradX[l], gradZ[l]), tree.shape)) {
          treeTop = std::max(treeTop, tree.ground + vegetation::TREE_MAX_ABOVE);
        } else {
          tree.trunkHeight = 0;
        }
      }
    }
  }

  // Faces lie on cells in [paddedMin - 1, interiorMax) (a solid cell needs a non-solid neighbor), plus the ocean
  // surface just below sea level. Fully ocean chunks between the two hold no faces and stay null.
  column->beginChunks(floorDiv(paddedMin - 1, N));
  const int32_t terrainLastChunkY = floorDiv(interiorMax - 1, N);
  const bool hasSurface = ids.ocean != kAir && interiorMin < world::kSeaLevel;
  const int32_t seaChunkY = floorDiv(world::kSeaLevel - 1, N);
  // Tree chunks above the terrain are stored too, since null slots must follow the heightmap.
  const int32_t treeLastChunkY = floorDiv(treeTop - 1, N);
  const int32_t lastChunkY =
      std::max(hasSurface ? std::max(terrainLastChunkY, seaChunkY) : terrainLastChunkY, treeLastChunkY);
  for (int32_t chunkY = column->firstChunkY(); chunkY <= lastChunkY; ++chunkY) {
    if (chunkY > terrainLastChunkY && chunkY != seaChunkY && chunkY > treeLastChunkY) {
      column->appendChunk(nullptr);
      continue;
    }
    auto voxels = std::make_shared_for_overwrite<VoxelChunk>(); // fillChunk writes every cell: skip the zero-fill
    fillChunk(*column, chunkY, ids, *voxels);
    column->appendChunk(std::move(voxels));
  }
  column->rescanSkyTops();
  return column;
}

CpuWorld::CpuWorld(const TerrainBlockIds &ids, unsigned workerCount)
    : ids_(ids), oceanFlow_(ids.ocean), jobs_([this](ChunkXZ xz) { return sourceColumn(xz); }, workerCount) {}

SourcedColumn CpuWorld::sourceColumn(ChunkXZ xz) const {
  std::shared_ptr<Column> column = generateColumn(xz[0], xz[1], ids_);
  std::vector<BlockXYZ> flow;
  if (store_ != nullptr) {
    if (std::optional<save::SavedColumn> saved = store_->loadColumn(xz[0], xz[1])) {
      applySaved(*column, *saved, ids_);
      flow = std::move(saved->flow);
    }
  }
  return {std::move(column), std::move(flow)};
}

bool CpuWorld::retained(int32_t cx, int32_t cz) const {
  for (const auto &center : {desiredCenter_, readyCenter_}) {
    if (center && inSquare(*center, cx, cz)) {
      return true;
    }
  }
  for (const ChunkXZ &center : pinnedCenters_) {
    if (inSquare(center, cx, cz)) {
      return true;
    }
  }
  return false;
}

void CpuWorld::update(ChunkXZ desiredCenter, const std::vector<ChunkXZ> &pinnedCenters) {
  pinnedCenters_ = pinnedCenters;
  const bool moved = desiredCenter_ != desiredCenter;
  desiredCenter_ = desiredCenter;
  deliverRemeshes();
  installBuiltColumns();
  unloadUnretained();
  if (moved) {
    requeueMissing(desiredCenter);
  }
  advanceReadyCenter(desiredCenter);
}

void CpuWorld::installBuiltColumns() {
  std::vector<ChunkXZ> arrived;
  for (BuiltColumn &built : jobs_.takeBuilt()) {
    const int32_t cx = built.column->cx;
    const int32_t cz = built.column->cz;
    if (!retained(cx, cz)) {
      jobs_.forget(columnKey(cx, cz));
      continue;
    }
    columns_[columnKey(cx, cz)] = built.column;
    events_.push_back({cx, cz, ColumnMeshEvent::Kind::Loaded, std::move(built.meshes)});
    arrived.push_back({cx, cz});
    oceanFlow_.restore(built.flow);
  }
  if (!arrived.empty()) {
    refreshArrived(arrived);
  }
}

void CpuWorld::refreshArrived(const std::vector<ChunkXZ> &arrived) {
  EditBatch batch;
  for (const auto &[cx, cz] : arrived) {
    refreshEditedNeighbors(cx, cz, batch);
    // A restored (edited) column: loaded neighbors meshed their facing faces against its generated terrain.
    if (columns_.at(columnKey(cx, cz))->edited()) {
      for (const auto &[dx, dz] : {std::pair{1, 0}, std::pair{-1, 0}, std::pair{0, 1}, std::pair{0, -1}}) {
        touchStoredChunks(cx + dx, cz + dz, batch);
      }
    }
  }
  publish(batch);
}

void CpuWorld::unloadUnretained() {
  for (auto it = columns_.begin(); it != columns_.end();) {
    const Column &column = *it->second;
    if (retained(column.cx, column.cz)) {
      ++it;
      continue;
    }
    events_.push_back({column.cx, column.cz, ColumnMeshEvent::Kind::Removed, {}});
    forgetRemeshes(column.cx, column.cz);
    std::vector<BlockXYZ> flow = oceanFlow_.takeCellsIn(column.cx, column.cz); // dropped unless saved below
    if (unloadHook_ && column.edited()) {
      unloadHook_(it->second);
    }
    if (store_ != nullptr && column.edited()) {
      store_->storeColumn(it->second, std::move(flow));
    }
    jobs_.forget(it->first);
    it = columns_.erase(it);
  }
}

void CpuWorld::requeueMissing(ChunkXZ desiredCenter) {
  std::vector<ChunkXZ> missing;
  for (int32_t dz = -world::kCpuChunkRadius; dz <= world::kCpuChunkRadius; ++dz) {
    for (int32_t dx = -world::kCpuChunkRadius; dx <= world::kCpuChunkRadius; ++dx) {
      const int32_t cx = desiredCenter[0] + dx;
      const int32_t cz = desiredCenter[1] + dz;
      if (!columns_.contains(columnKey(cx, cz))) {
        missing.push_back({cx, cz});
      }
    }
  }
  const auto distanceSquared = [&](const ChunkXZ &column) {
    const int32_t dx = column[0] - desiredCenter[0];
    const int32_t dz = column[1] - desiredCenter[1];
    return dx * dx + dz * dz;
  };
  std::sort(missing.begin(), missing.end(),
            [&](const ChunkXZ &a, const ChunkXZ &b) { return distanceSquared(a) < distanceSquared(b); });
  jobs_.requeue(missing, [this](ChunkXZ column) { return retained(column[0], column[1]); });
}

void CpuWorld::advanceReadyCenter(ChunkXZ desiredCenter) {
  // A square is ready once all its columns are loaded. A moving player's desired square is rarely complete, so also
  // accept the complete square nearest to it on the line from the current ready center, letting the CPU square
  // follow a fast player.
  if (readyCenter_ == desiredCenter) {
    return;
  }
  if (!readyCenter_) {
    if (squareLoaded(desiredCenter)) {
      readyCenter_ = desiredCenter;
    }
    return;
  }
  const ChunkXZ from = *readyCenter_;
  const int32_t steps = std::max(std::abs(desiredCenter[0] - from[0]), std::abs(desiredCenter[1] - from[1]));
  for (int32_t step = steps; step > 0; --step) { // desired first, back toward the ready center
    const float t = static_cast<float>(step) / static_cast<float>(steps);
    const ChunkXZ candidate{
        from[0] + static_cast<int32_t>(std::lround(t * static_cast<float>(desiredCenter[0] - from[0]))),
        from[1] + static_cast<int32_t>(std::lround(t * static_cast<float>(desiredCenter[1] - from[1])))};
    if (squareLoaded(candidate)) {
      readyCenter_ = candidate;
      return;
    }
  }
}

std::vector<ColumnMeshEvent> CpuWorld::takeMeshEvents() {
  std::vector<ColumnMeshEvent> events;
  events.swap(events_);
  return events;
}

bool CpuWorld::isSolid(int32_t x, int32_t y, int32_t z) const {
  const int32_t cx = floorDiv(x, N);
  const int32_t cz = floorDiv(z, N);
  const auto it = columns_.find(columnKey(cx, cz));
  if (it == columns_.end()) {
    return false;
  }
  return it->second->isSolid(x - cx * N, y, z - cz * N);
}

uint16_t CpuWorld::blockId(int32_t x, int32_t y, int32_t z) const {
  const int32_t cx = floorDiv(x, N);
  const int32_t cz = floorDiv(z, N);
  const auto it = columns_.find(columnKey(cx, cz));
  if (it == columns_.end()) {
    return kAir;
  }
  return it->second->blockId(x - cx * N, y, z - cz * N);
}

bool CpuWorld::isCollidable(int32_t x, int32_t y, int32_t z) const {
  const int32_t cx = floorDiv(x, N);
  const int32_t cz = floorDiv(z, N);
  const auto it = columns_.find(columnKey(cx, cz));
  if (it == columns_.end()) {
    return false;
  }
  const Column &column = *it->second;
  const int32_t lx = x - cx * N;
  const int32_t lz = z - cz * N;
  // Opaque cells are in the solid masks; otherwise anything but air and ocean.
  return column.isSolid(lx, y, lz) || !isReplaceable(column.blockId(lx, y, lz));
}

bool CpuWorld::isInfiniteSource(int32_t x, int32_t y, int32_t z) const {
  return ids_.ocean != kAir && blockId(x, y, z) == ids_.ocean;
}

std::optional<BlockHit> CpuWorld::raycast(const std::array<float, 3> &origin, const std::array<float, 3> &direction,
                                          float maxDistance) const {
  const double length =
      std::sqrt(static_cast<double>(direction[0]) * direction[0] + static_cast<double>(direction[1]) * direction[1] +
                static_cast<double>(direction[2]) * direction[2]);
  if (length == 0.0) {
    return std::nullopt;
  }
  BlockXYZ cell{};
  std::array<int32_t, 3> step{};
  std::array<double, 3> tMax{};   // ray distance at which the next boundary on each axis is crossed
  std::array<double, 3> tDelta{}; // ray distance between boundaries on each axis
  for (int axis = 0; axis < 3; ++axis) {
    const double start = origin[axis];
    const double dir = direction[axis] / length; // normalized direction component
    cell[axis] = static_cast<int32_t>(std::floor(start));
    if (dir > 0.0) {
      step[axis] = 1;
      tDelta[axis] = 1.0 / dir;
      tMax[axis] = (cell[axis] + 1.0 - start) / dir;
    } else if (dir < 0.0) {
      step[axis] = -1;
      tDelta[axis] = -1.0 / dir;
      tMax[axis] = (start - cell[axis]) / -dir;
    } else {
      tDelta[axis] = tMax[axis] = std::numeric_limits<double>::infinity();
    }
  }
  BlockXYZ normal{};
  double t = 0.0;
  while (t <= maxDistance) {
    if (isCollidable(cell[0], cell[1], cell[2])) {
      return BlockHit{cell, normal};
    }
    const int axis = tMax[0] < tMax[1] ? (tMax[0] < tMax[2] ? 0 : 2) : (tMax[1] < tMax[2] ? 1 : 2); // nearest boundary
    t = tMax[axis];
    cell[axis] += step[axis];
    tMax[axis] += tDelta[axis];
    normal = {};
    normal[axis] = -step[axis];
  }
  return std::nullopt;
}

bool CpuWorld::breakBlock(int32_t x, int32_t y, int32_t z) {
  const int32_t cx = floorDiv(x, N);
  const int32_t cz = floorDiv(z, N);
  if (!columnLoaded(cx, cz) || !isCollidable(x, y, z)) {
    return false;
  }
  editCell(x, y, z, kAir);
  return true;
}

bool CpuWorld::placeBlock(int32_t x, int32_t y, int32_t z, uint16_t id) {
  if (id == kAir || y < world::kMinTerrainHeight || y >= world::kMaxTerrainHeight) {
    return false;
  }
  if (!columnLoaded(floorDiv(x, N), floorDiv(z, N)) || !isReplaceable(blockId(x, y, z))) {
    return false;
  }
  editCell(x, y, z, id);
  return true;
}

size_t CpuWorld::fillBox(const BlockXYZ &min, const BlockXYZ &max, uint16_t id) {
  EditBatch batch;
  size_t changed = 0;
  for (int32_t z = min[2]; z <= max[2]; ++z) {
    for (int32_t x = min[0]; x <= max[0]; ++x) {
      const int32_t cx = floorDiv(x, N);
      const int32_t cz = floorDiv(z, N);
      if (!columnLoaded(cx, cz)) {
        continue;
      }
      Column &column = editableColumn(cx, cz, batch);
      const int32_t lx = x - cx * N;
      const int32_t lz = z - cz * N;
      const int32_t oldSkyTop = column.skyTop(lx, lz);
      int32_t low = std::numeric_limits<int32_t>::max();
      int32_t high = std::numeric_limits<int32_t>::min();
      for (int32_t y = std::max(min[1], world::kMinTerrainHeight); y <= std::min(max[1], world::kMaxTerrainHeight - 1);
           ++y) {
        if (column.blockId(lx, y, lz) == id) {
          continue;
        }
        column.writeCell(lx, y, lz, id, ids_);
        touchCell(x, y, z, batch);
        low = std::min(low, y);
        high = std::max(high, y);
        ++changed;
        oceanFlow_.cellChanged({x, y, z}, id);
      }
      if (low <= high) {
        const int32_t newSkyTop = column.skyTop(lx, lz);
        touchLight(x, z, std::min({low, oldSkyTop, newSkyTop}), std::max({high, oldSkyTop, newSkyTop}), batch);
      }
    }
  }
  publish(batch);
  return changed;
}

void CpuWorld::editCell(int32_t x, int32_t y, int32_t z, uint16_t id) {
  const int32_t cx = floorDiv(x, N);
  const int32_t cz = floorDiv(z, N);
  EditBatch batch;
  Column &column = editableColumn(cx, cz, batch);
  const int32_t lx = x - cx * N; // lx, lz: column-local block coords
  const int32_t lz = z - cz * N;
  const int32_t oldSkyTop = column.skyTop(lx, lz);
  const bool opacityChanged = column.writeCell(lx, y, lz, id, ids_);
  touchCell(x, y, z, batch);
  if (opacityChanged) {
    const int32_t newSkyTop = column.skyTop(lx, lz);
    touchLight(x, z, std::min({y, oldSkyTop, newSkyTop}), std::max({y, oldSkyTop, newSkyTop}), batch);
  }
  publish(batch);
  oceanFlow_.cellChanged({x, y, z}, id);
}

void CpuWorld::tickFluids(double now) {
  const std::vector<BlockXYZ> flooded = oceanFlow_.step(now, *this);
  if (flooded.empty()) {
    return;
  }
  EditBatch batch;
  for (const BlockXYZ &cell : flooded) {
    const int32_t cx = floorDiv(cell[0], N);
    const int32_t cz = floorDiv(cell[2], N);
    editableColumn(cx, cz, batch).writeCell(cell[0] - cx * N, cell[1], cell[2] - cz * N, ids_.ocean, ids_);
    touchCell(cell[0], cell[1], cell[2], batch);
  }
  publish(batch);
  oceanFlow_.spreadFrom(flooded, *this);
}

const Column *CpuWorld::loadedColumn(int32_t cx, int32_t cz, const EditBatch &batch) const {
  const uint64_t key = columnKey(cx, cz);
  if (const auto it = batch.copies.find(key); it != batch.copies.end()) {
    return it->second.get();
  }
  const auto it = columns_.find(key);
  return it != columns_.end() ? it->second.get() : nullptr;
}

Column &CpuWorld::editableColumn(int32_t cx, int32_t cz, EditBatch &batch) {
  const uint64_t key = columnKey(cx, cz);
  auto [it, inserted] = batch.copies.try_emplace(key);
  if (inserted) {
    it->second = cloneColumn(*columns_.at(key));
  }
  return *it->second;
}

void CpuWorld::touchCell(int32_t x, int32_t y, int32_t z, EditBatch &batch) {
  // Chunks above a column's range are all air and hold no faces, so only an unstored neighbor chunk below the top of
  // the range needs storage.
  for (const BlockXYZ &side : kFaceSteps) {
    const int32_t nx = x + side[0];
    const int32_t ny = y + side[1];
    const int32_t nz = z + side[2];
    const int32_t cx = floorDiv(nx, N);
    const int32_t cz = floorDiv(nz, N);
    const Column *column = loadedColumn(cx, cz, batch);
    const int32_t chunkY = floorDiv(ny, N);
    if (column != nullptr && column->chunk(chunkY) == nullptr && chunkY < column->chunkEnd()) {
      editableColumn(cx, cz, batch).storeChunk(chunkY, ids_);
    }
  }
  // Dirty every chunk holding a cell of the 3x3x3 neighborhood (AO reaches diagonals): per axis the cell's own chunk,
  // plus the neighbor on a chunk edge, so 1 chunk for most cells and at most 8.
  /**
   * Chunks along one axis touched by coordinate v +- 1.
   *
   * @param out Receives the first and last chunk index.
   * @return 1 or 2 (number of distinct chunks).
   */
  const auto chunkRange = [](int32_t v, int32_t (&out)[2]) {
    out[0] = floorDiv(v - 1, N);
    out[1] = floorDiv(v + 1, N);
    return out[0] == out[1] ? 1 : 2; // N >= 3: v-1 and v+1 never both leave v's chunk
  };
  int32_t xs[2], ys[2], zs[2]; // chunk indices per axis
  const int32_t xCount = chunkRange(x, xs), yCount = chunkRange(y, ys), zCount = chunkRange(z, zs);
  for (int32_t iz = 0; iz < zCount; ++iz) {
    for (int32_t ix = 0; ix < xCount; ++ix) {
      if (loadedColumn(xs[ix], zs[iz], batch) == nullptr) {
        continue;
      }
      for (int32_t iy = 0; iy < yCount; ++iy) {
        batch.dirtyChunks.push_back({xs[ix], zs[iz], ys[iy]});
      }
    }
  }
}

void CpuWorld::touchLight(int32_t x, int32_t z, int32_t low, int32_t high, EditBatch &batch) {
  // Levels change up to kMaxLight away; a face averages cells up to 2 further (front cell + corner neighbors).
  const int32_t reach = static_cast<int32_t>(kMaxLight) + 2;
  for (int32_t cz = floorDiv(z - reach, N); cz <= floorDiv(z + reach, N); ++cz) {
    for (int32_t cx = floorDiv(x - reach, N); cx <= floorDiv(x + reach, N); ++cx) {
      if (loadedColumn(cx, cz, batch) == nullptr) {
        continue;
      }
      for (int32_t cy = floorDiv(low - reach, N); cy <= floorDiv(high + reach, N); ++cy) {
        batch.dirtyChunks.push_back({cx, cz, cy});
      }
    }
  }
}

void CpuWorld::refreshEditedNeighbors(int32_t cx, int32_t cz, EditBatch &batch) {
  const int32_t firstChunkY = loadedColumn(cx, cz, batch)->firstChunkY();
  for (int32_t dz = -1; dz <= 1; ++dz) {
    for (int32_t dx = -1; dx <= 1; ++dx) {
      const Column *neighbor = loadedColumn(cx + dx, cz + dz, batch);
      if ((dx == 0 && dz == 0) || neighbor == nullptr || !neighbor->edited()) {
        continue;
      }
      touchStoredChunks(cx + dx, cz + dz, batch);
      if ((dx != 0 && dz != 0) || neighbor->firstChunkY() >= firstChunkY) {
        continue; // only side neighbors share faces; nothing stored below this column's range
      }
      // Air in the neighbor's border cells below this column's stored chunks needs storage (and faces) here.
      // This column's edge facing the neighbor: 0 if the neighbor is on the + side, else 31.
      const int32_t edge = dx + dz > 0 ? 0 : N - 1;
      for (int32_t i = 0; i < N; ++i) {
        const int32_t lx = dx != 0 ? edge : i;
        const int32_t lz = dx != 0 ? i : edge;
        for (int32_t cy = neighbor->firstChunkY(); cy < firstChunkY; ++cy) {
          uint32_t air = ~neighbor->solid32(lx, lz, cy);
          while (air != 0u) {
            const int32_t ly = std::countr_zero(air);
            air &= air - 1u;
            touchCell((cx + dx) * N + lx, cy * N + ly, (cz + dz) * N + lz, batch);
          }
        }
      }
    }
  }
}

void CpuWorld::touchStoredChunks(int32_t cx, int32_t cz, EditBatch &batch) const {
  const Column *column = loadedColumn(cx, cz, batch);
  if (column == nullptr) {
    return;
  }
  for (int32_t cy = column->firstChunkY(); cy < column->chunkEnd(); ++cy) {
    batch.dirtyChunks.push_back({cx, cz, cy});
  }
}

void CpuWorld::publish(EditBatch &batch) {
  for (auto &[key, column] : batch.copies) {
    columns_[key] = column;
    jobs_.republish(key, column);
  }

  auto &dirty = batch.dirtyChunks;
  std::sort(dirty.begin(), dirty.end());
  dirty.erase(std::unique(dirty.begin(), dirty.end()), dirty.end());
  scheduleRemesh(std::move(dirty));
}

void CpuWorld::scheduleRemesh(std::vector<ChunkXYZ> dirty) {
  std::erase_if(dirty, [&](const ChunkXYZ &chunk) {
    const auto it = columns_.find(columnKey(chunk[0], chunk[1]));
    return it == columns_.end() || it->second->chunk(chunk[2]) == nullptr; // chunks without storage never had faces
  });
  if (dirty.empty()) {
    return;
  }
  auto batch = std::make_shared<RemeshBatch>();
  batch->generation = ++nextRemeshGeneration_;
  for (const ChunkXYZ &chunk : dirty) {
    for (int32_t dz = -1; dz <= 1; ++dz) {
      for (int32_t dx = -1; dx <= 1; ++dx) {
        const uint64_t neighborKey = columnKey(chunk[0] + dx, chunk[1] + dz);
        if (const auto it = columns_.find(neighborKey); it != columns_.end()) {
          batch->columns.try_emplace(neighborKey, it->second);
        }
      }
    }
    newestRemesh_[chunk] = batch->generation;
  }
  batch->meshes.resize(dirty.size());
  batch->remaining = dirty.size();
  batch->chunks = std::move(dirty);
  jobs_.submitRemesh(batch);
}

void CpuWorld::deliverRemeshes() {
  for (const auto &batch : jobs_.takeFinishedRemeshes()) {
    ColumnMeshEvent *event = nullptr;
    for (size_t i = 0; i < batch->chunks.size(); ++i) {
      const auto newest = newestRemesh_.find(batch->chunks[i]);
      const bool current = newest != newestRemesh_.end() && newest->second == batch->generation;
      if (!current) {
        continue; // a newer remesh of this chunk is on its way, or its column unloaded
      }
      newestRemesh_.erase(newest);
      const auto &[cx, cz, cy] = batch->chunks[i];
      if (event == nullptr || event->cx != cx || event->cz != cz) {
        event = &events_.emplace_back(ColumnMeshEvent{cx, cz, ColumnMeshEvent::Kind::Remeshed, {}});
      }
      event->chunks.push_back(std::move(batch->meshes[i]));
    }
  }
}

void CpuWorld::forgetRemeshes(int32_t cx, int32_t cz) {
  const auto first = newestRemesh_.lower_bound({cx, cz, std::numeric_limits<int32_t>::min()});
  const auto last = newestRemesh_.upper_bound({cx, cz, std::numeric_limits<int32_t>::max()});
  newestRemesh_.erase(first, last);
}

std::optional<uint32_t> CpuWorld::skyLightAt(int32_t x, int32_t y, int32_t z) const {
  const int32_t cx = floorDiv(x, N);
  const int32_t cz = floorDiv(z, N);
  const Neighborhood nb = neighborhoodIn(columns_, cx, cz);
  if (nb.columns[1][1] == nullptr) {
    return std::nullopt;
  }
  return cpuworld::skyLightAt(nb, x - cx * N, y, z - cz * N);
}

void CpuWorld::saveLoaded() {
  if (store_ == nullptr) {
    return;
  }
  for (const auto &[columnKey, column] : columns_) {
    if (column->edited()) {
      store_->storeColumn(column, oceanFlow_.cellsIn(column->cx, column->cz));
    }
  }
}

bool CpuWorld::columnLoaded(int32_t cx, int32_t cz) const { return columns_.contains(columnKey(cx, cz)); }

bool CpuWorld::squareLoaded(ChunkXZ center) const {
  for (int32_t dz = -world::kCpuChunkRadius; dz <= world::kCpuChunkRadius; ++dz) {
    for (int32_t dx = -world::kCpuChunkRadius; dx <= world::kCpuChunkRadius; ++dx) {
      if (!columns_.contains(columnKey(center[0] + dx, center[1] + dz))) {
        return false;
      }
    }
  }
  return true;
}

int32_t CpuWorld::squareTopY(ChunkXZ center) const {
  int32_t top = world::kSeaLevel;
  for (int32_t dz = -world::kCpuChunkRadius; dz <= world::kCpuChunkRadius; ++dz) {
    for (int32_t dx = -world::kCpuChunkRadius; dx <= world::kCpuChunkRadius; ++dx) {
      const auto it = columns_.find(columnKey(center[0] + dx, center[1] + dz));
      if (it == columns_.end()) {
        continue;
      }
      const Column &column = *it->second;
      for (int32_t chunkY = column.chunkEnd() - 1; chunkY >= column.firstChunkY(); --chunkY) {
        if (column.chunk(chunkY) != nullptr) {
          top = std::max(top, (chunkY + 1) * CHUNK_SIZE);
          break;
        }
      }
    }
  }
  return top;
}

} // namespace cpuworld
