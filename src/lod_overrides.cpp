#include "lod_overrides.hpp"

#include "cpu_world.hpp"
#include "terrain_cpu.hpp"
#include "world_gen.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

namespace lod {

namespace {

constexpr int N = CHUNK_SIZE;
// Unedited level-5 backgrounds kept before the cache starts over (each is 8 KiB).
constexpr std::size_t kNoiseCacheLimit = 16384;
// Smallest page index the pool builds (entries; a power of two).
constexpr std::size_t kMinIndexEntries = 1024;

std::int32_t ceilDiv(std::int32_t value, std::int32_t divisor) { return -cpuworld::floorDiv(-value, divisor); }

/** Cells of a terrain column at `scale` blocks per cell under a raw surface height (generateHeights at that LOD). */
std::int32_t surfaceCells(float surface, std::int32_t scale) {
  return std::max(static_cast<std::int32_t>(std::floor(surface / static_cast<float>(scale))),
                  cpuworld::floorDiv(world::kMinTerrainHeight, scale));
}

} // namespace

std::uint16_t mode8(const std::array<std::uint16_t, 8> &ids, bool preferBlocks) {
  std::uint16_t best = cpuworld::kAir;
  int bestCount = 0;
  for (int i = 0; i < 8; ++i) {
    if (preferBlocks && ids[static_cast<std::size_t>(i)] == cpuworld::kAir) {
      continue;
    }
    int count = 0;
    for (int j = 0; j < 8; ++j) {
      count += ids[static_cast<std::size_t>(j)] == ids[static_cast<std::size_t>(i)] ? 1 : 0;
    }
    const std::uint16_t id = ids[static_cast<std::size_t>(i)];
    const bool better =
        count > bestCount || (count == bestCount && (best == cpuworld::kAir || (id != cpuworld::kAir && id < best)));
    if (better) {
      best = id;
      bestCount = count;
    }
  }
  return best;
}

std::uint16_t terrainCell(int lod, float surface, float dither, std::int32_t cellY,
                          const cpuworld::TerrainBlockIds &ids) {
  const std::int32_t scale = 1 << lod;
  const std::int32_t cells = surfaceCells(surface, scale);
  if (cellY >= cells) {
    return cellY < cpuworld::floorDiv(world::kSeaLevel, scale) ? ids.ocean : cpuworld::kAir;
  }
  const worldgen::Layers &layers = worldgen::activeLayers();
  std::array<std::int32_t, world::kTransitionHeights.size()> transition{};
  for (std::size_t t = 0; t < transition.size(); ++t) {
    transition[t] = layers.heights[t] + static_cast<std::int32_t>(std::round(dither * layers.dither[t]));
  }
  // chunk_compute.slang faceBlockType: cells near a layer boundary take their material from the column top.
  const std::int32_t blockWorldY = cellY * scale + scale - 1;
  bool near = false;
  for (const std::int32_t t : transition) {
    near = near || (blockWorldY >= t - scale && blockWorldY < t + scale);
  }
  const std::int32_t materialY =
      near ? (scale == 1 ? cells : static_cast<std::int32_t>(std::floor(surface))) : blockWorldY;
  std::size_t layer = 0;
  for (const std::int32_t t : transition) {
    layer += materialY >= t ? 1 : 0;
  }
  const std::int32_t below = cells - 1 - cellY;
  const std::int32_t depth = below == 0 ? 0 : (below - 1) * scale + 1;
  if (depth == 0) {
    return ids.top[layer];
  }
  return depth <= world::kFillerDepth ? ids.filler[layer] : ids.deep[layer];
}

Background Background::fromColumn(const cpuworld::Column &column) {
  Background background;
  background.cx = column.cx;
  background.cz = column.cz;
  for (int lz = 0; lz < N; ++lz) {
    for (int lx = 0; lx < N; ++lx) {
      const auto i = static_cast<std::size_t>(lz * N + lx);
      background.surface[i] = column.rawHeights[static_cast<std::size_t>(cpuworld::Column::padIndex(lx, lz))];
      background.dither[i] = column.dither[i];
    }
  }
  return background;
}

Background Background::fromNoise(std::int32_t cx, std::int32_t cz) {
  Background background;
  background.cx = cx;
  background.cz = cz;
  for (int i = 0; i < N * N; i += 8) {
    std::int32_t x[8];
    std::int32_t z[8];
    for (int k = 0; k < 8; ++k) {
      x[k] = cx * N + (i + k) % N;
      z[k] = cz * N + (i + k) / N;
    }
    terrain::sampleHeights8(x, z, &background.surface[static_cast<std::size_t>(i)]);
    terrain::sampleDither8(x, z, &background.dither[static_cast<std::size_t>(i)]);
  }
  return background;
}

std::uint16_t Pyramid::cell(int lod, int x, std::int32_t cellY, int z, const cpuworld::TerrainBlockIds &ids) const {
  const Volume &volume = levels[static_cast<std::size_t>(lod)];
  if (volume.contains(cellY)) {
    return volume.at(x, cellY, z);
  }
  return background.cell(lod, x << lod, z << lod, cellY, ids);
}

namespace {

// Per level, whether each cell is clean: everything under it is the generated terrain (no edits, no trees). Clean
// cells take the GPU's own cell (Background::cell, its floor-of-the-corner-height rule), so untouched ground in an
// edited column meets the surrounding GPU terrain exactly at every LOD; only cells over edits or trees use the 2x2x2
// merge.
using CleanFlags = std::array<std::vector<std::uint8_t>, kColumnLevels>;

/** Level 0: the column's voxels over its stored range (unstored chunks filled as generation would). */
void buildBaseLevel(const cpuworld::Column &column, const cpuworld::TerrainBlockIds &ids, Pyramid &pyramid,
                    std::vector<std::uint8_t> &clean) {
  Volume &base = pyramid.levels[0];
  base.lod = 0;
  base.width = N;
  base.cellLow = column.firstChunkY() * N;
  base.cellCount = (column.chunkEnd() - column.firstChunkY()) * N;
  base.ids.resize(static_cast<std::size_t>(base.cellCount) * N * N);
  clean.resize(base.ids.size());
  std::array<std::uint16_t, cpuworld::kVoxelsPerChunk> chunkIds;
  for (std::int32_t c = 0; c < column.chunkEnd() - column.firstChunkY(); ++c) {
    cpuworld::columnChunkIds(column, column.firstChunkY() + c, ids, chunkIds);
    for (int z = 0; z < N; ++z) {
      for (int x = 0; x < N; ++x) {
        for (int y = 0; y < N; ++y) {
          const std::int32_t cellY = c * N + y;
          const auto i = static_cast<std::size_t>((cellY * N + z) * N + x);
          const std::uint16_t id = chunkIds[static_cast<std::size_t>(cpuworld::VoxelChunk::index(x, y, z))];
          base.ids[i] = id;
          clean[i] = id == pyramid.background.cell(0, x, z, base.cellLow + cellY, ids) ? 1u : 0u;
        }
      }
    }
  }
}

/** Level k from level k - 1: clean 2x2x2 groups take the background cell, the others their mode8. */
void downsampleLevel(int k, const cpuworld::TerrainBlockIds &ids, Pyramid &pyramid, CleanFlags &clean) {
  const Volume &previous = pyramid.levels[static_cast<std::size_t>(k - 1)];
  const std::vector<std::uint8_t> &previousClean = clean[static_cast<std::size_t>(k - 1)];
  Volume &volume = pyramid.levels[static_cast<std::size_t>(k)];
  std::vector<std::uint8_t> &volumeClean = clean[static_cast<std::size_t>(k)];
  volume.lod = k;
  volume.width = N >> k;
  volume.cellLow = cpuworld::floorDiv(previous.cellLow, 2);
  volume.cellCount = previous.cellCount == 0 ? 0 : ceilDiv(previous.cellLow + previous.cellCount, 2) - volume.cellLow;
  volume.ids.resize(static_cast<std::size_t>(volume.cellCount) * static_cast<std::size_t>(volume.width * volume.width));
  volumeClean.resize(volume.ids.size());
  for (std::int32_t y = 0; y < volume.cellCount; ++y) {
    const std::int32_t cellY = volume.cellLow + y;
    for (int z = 0; z < volume.width; ++z) {
      for (int x = 0; x < volume.width; ++x) {
        std::array<std::uint16_t, 8> children{};
        std::size_t n = 0;
        bool allClean = true;
        for (int dy = 0; dy < 2; ++dy) {
          for (int dz = 0; dz < 2; ++dz) {
            for (int dx = 0; dx < 2; ++dx) {
              const std::int32_t childY = 2 * cellY + dy;
              children[n++] = pyramid.cell(k - 1, 2 * x + dx, childY, 2 * z + dz, ids);
              // Children outside the stored range are background, hence clean.
              if (previous.contains(childY)) {
                const auto ci = static_cast<std::size_t>(
                    ((childY - previous.cellLow) * previous.width + 2 * z + dz) * previous.width + 2 * x + dx);
                allClean = allClean && previousClean[ci] != 0u;
              }
            }
          }
        }
        const auto i = static_cast<std::size_t>((y * volume.width + z) * volume.width + x);
        volumeClean[i] = allClean ? 1u : 0u;
        volume.ids[i] = allClean ? pyramid.background.cell(k, x << k, z << k, cellY, ids) : mode8(children, true);
      }
    }
  }
}

} // namespace

Pyramid buildPyramid(const cpuworld::Column &column, const cpuworld::TerrainBlockIds &ids) {
  Pyramid pyramid;
  pyramid.cx = column.cx;
  pyramid.cz = column.cz;
  pyramid.background = Background::fromColumn(column);
  CleanFlags clean;
  buildBaseLevel(column, ids, pyramid, clean[0]);
  for (int k = 1; k < kColumnLevels; ++k) {
    downsampleLevel(k, ids, pyramid, clean);
  }
  return pyramid;
}

std::uint64_t pageKey(int lod, std::int32_t cellX, std::int32_t cellZ, std::int32_t chunkY) {
  // lod 3 bits | chunkY 13 bits | cellX 24 bits | cellZ 24 bits (two's complement, masked).
  return (static_cast<std::uint64_t>(lod & 7) << 61u) | ((static_cast<std::uint64_t>(chunkY) & 0x1fffu) << 48u) |
         ((static_cast<std::uint64_t>(cellX) & 0xffffffu) << 24u) | (static_cast<std::uint64_t>(cellZ) & 0xffffffu);
}

std::uint64_t Page::key() const { return pageKey(lod, cellX, cellZ, chunkY); }

std::vector<std::uint32_t> Page::words() const {
  if (!heights.empty()) {
    return std::vector<std::uint32_t>(heights.begin(), heights.end());
  }
  std::vector<std::uint32_t> out((ids.size() + 1) / 2, 0u);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    out[i / 2] |= static_cast<std::uint32_t>(ids[i]) << ((i & 1u) * 16u);
  }
  return out;
}

void EditedLod::set(std::shared_ptr<const Pyramid> pyramid) {
  Entry &entry = pyramids[cpuworld::columnKey(pyramid->cx, pyramid->cz)];
  entry.pyramid = std::move(pyramid);
  entry.version = nextVersion++;
}

void EditedLod::erase(std::int32_t cx, std::int32_t cz) { pyramids.erase(cpuworld::columnKey(cx, cz)); }

const Pyramid *EditedLod::find(std::int32_t cx, std::int32_t cz) const {
  const auto it = pyramids.find(cpuworld::columnKey(cx, cz));
  return it != pyramids.end() ? it->second.pyramid.get() : nullptr;
}

std::uint64_t EditedLod::epoch(std::int32_t cx0, std::int32_t cz0, std::int32_t cx1, std::int32_t cz1) const {
  std::uint64_t result = 0;
  const auto mix = [&](std::uint64_t key, std::uint64_t version) {
    std::uint64_t h = key * 0x9e3779b97f4a7c15ull ^ version * 0xc2b2ae3d27d4eb4full;
    h ^= h >> 31u;
    result += h | 1u; // never 0 once anything is in range
  };
  // Walk whichever is smaller: the pyramids, or the chunk columns of the range.
  const auto area = static_cast<std::uint64_t>(cx1 - cx0) * static_cast<std::uint64_t>(cz1 - cz0);
  if (pyramids.size() < area) {
    for (const auto &[key, entry] : pyramids) {
      const Pyramid &p = *entry.pyramid;
      if (p.cx >= cx0 && p.cx < cx1 && p.cz >= cz0 && p.cz < cz1) {
        mix(key, entry.version);
      }
    }
  } else {
    for (std::int32_t cz = cz0; cz < cz1; ++cz) {
      for (std::int32_t cx = cx0; cx < cx1; ++cx) {
        if (const auto it = pyramids.find(cpuworld::columnKey(cx, cz)); it != pyramids.end()) {
          mix(it->first, it->second.version);
        }
      }
    }
  }
  return result;
}

std::uint16_t EditedLod::level5Cell(std::int32_t cx, std::int32_t cz, std::int32_t cellY) const {
  if (const Pyramid *pyramid = find(cx, cz)) {
    return pyramid->cell(kLastColumnLevel, 0, cellY, 0, ids);
  }
  const std::uint64_t key = cpuworld::columnKey(cx, cz);
  auto it = noiseCache.find(key);
  if (it == noiseCache.end()) {
    if (noiseCache.size() > kNoiseCacheLimit) {
      noiseCache.clear();
    }
    it = noiseCache.emplace(key, std::make_shared<Background>(Background::fromNoise(cx, cz))).first;
  }
  return it->second->cell(kLastColumnLevel, 0, 0, cellY, ids);
}

std::uint16_t EditedLod::coarseCell(int lod, std::int32_t cx, std::int32_t cz, std::int32_t cellY) const {
  if (lod <= kLastColumnLevel) {
    return level5Cell(cx, cz, cellY);
  }
  const std::int32_t span = 1 << (lod - 1 - kLastColumnLevel); // chunk columns per child cell
  std::array<std::uint16_t, 8> children{};
  std::size_t n = 0;
  for (int dy = 0; dy < 2; ++dy) {
    for (int dz = 0; dz < 2; ++dz) {
      for (int dx = 0; dx < 2; ++dx) {
        children[n++] = coarseCell(lod - 1, cx + dx * span, cz + dz * span, 2 * cellY + dy);
      }
    }
  }
  return mode8(children, true);
}

std::vector<const Pyramid *> EditedLod::pyramidsInTile(int lod, std::int32_t tileX, std::int32_t tileZ) const {
  const std::int32_t tileColumns = 1 << lod; // chunk columns per tile side
  std::vector<const Pyramid *> inside;
  for (const auto &[key, entry] : pyramids) {
    const Pyramid &p = *entry.pyramid;
    if (p.cx >= tileX && p.cx < tileX + tileColumns && p.cz >= tileZ && p.cz < tileZ + tileColumns) {
      inside.push_back(&p);
    }
  }
  return inside;
}

std::vector<Page> EditedLod::tilePages(int lod, std::int32_t tileX, std::int32_t tileZ) const {
  const std::vector<const Pyramid *> inside = pyramidsInTile(lod, tileX, tileZ);
  return lod < kColumnLevels ? columnLevelPages(lod, inside) : coarseLevelPages(lod, inside);
}

std::vector<Page> EditedLod::columnLevelPages(int lod, const std::vector<const Pyramid *> &inside) const {
  std::vector<Page> pages;
  for (const Pyramid *p : inside) {
    const Volume &volume = p->levels[static_cast<std::size_t>(lod)];
    if (volume.cellCount == 0) {
      continue;
    }
    const std::int32_t firstChunk = cpuworld::floorDiv(volume.cellLow, kPageHeight);
    const std::int32_t lastChunk = cpuworld::floorDiv(volume.cellLow + volume.cellCount - 1, kPageHeight);
    for (std::int32_t chunkY = firstChunk; chunkY <= lastChunk; ++chunkY) {
      Page &page = pages.emplace_back();
      page.lod = lod;
      page.width = volume.width;
      page.cellX = p->cx * volume.width;
      page.cellZ = p->cz * volume.width;
      page.chunkY = chunkY;
      page.ids.resize(static_cast<std::size_t>(kPageHeight * page.width * page.width));
      for (int y = 0; y < kPageHeight; ++y) {
        for (int z = 0; z < page.width; ++z) {
          for (int x = 0; x < page.width; ++x) {
            page.ids[static_cast<std::size_t>((y * page.width + z) * page.width + x)] =
                p->cell(lod, x, chunkY * kPageHeight + y, z, ids);
          }
        }
      }
    }
  }
  return pages;
}

std::vector<Page> EditedLod::coarseLevelPages(int lod, const std::vector<const Pyramid *> &inside) const {
  const std::int32_t span = 1 << (lod - kLastColumnLevel); // chunk columns per cell side
  struct CellRange {
    std::int32_t cellX, cellZ, low, high; // high exclusive, in this LOD's cells
  };
  std::vector<CellRange> cells;
  for (const Pyramid *p : inside) {
    const Volume &volume = p->levels[kLastColumnLevel];
    if (volume.cellCount == 0) {
      continue;
    }
    const std::int32_t cellX = cpuworld::floorDiv(p->cx, span);
    const std::int32_t cellZ = cpuworld::floorDiv(p->cz, span);
    const std::int32_t low = cpuworld::floorDiv(volume.cellLow, span);
    const std::int32_t high = ceilDiv(volume.cellLow + volume.cellCount, span);
    auto it = std::ranges::find_if(cells, [&](const CellRange &c) { return c.cellX == cellX && c.cellZ == cellZ; });
    if (it == cells.end()) {
      cells.push_back({cellX, cellZ, low, high});
    } else {
      it->low = std::min(it->low, low);
      it->high = std::max(it->high, high);
    }
  }
  std::vector<Page> pages;
  for (const CellRange &cell : cells) {
    for (std::int32_t chunkY = cpuworld::floorDiv(cell.low, kPageHeight);
         chunkY <= cpuworld::floorDiv(cell.high - 1, kPageHeight); ++chunkY) {
      Page &page = pages.emplace_back();
      page.lod = lod;
      page.width = 1;
      page.cellX = cell.cellX;
      page.cellZ = cell.cellZ;
      page.chunkY = chunkY;
      page.ids.resize(kPageHeight);
      for (int y = 0; y < kPageHeight; ++y) {
        page.ids[static_cast<std::size_t>(y)] =
            coarseCell(lod, cell.cellX * span, cell.cellZ * span, chunkY * kPageHeight + y);
      }
    }
  }
  return pages;
}

std::vector<Page> EditedLod::tileHeightPages(int lod, std::int32_t tileX, std::int32_t tileZ) const {
  const std::int32_t scale = 1 << lod;
  // Top of a stack of cells (exclusive): the highest opaque cell + 1 inside [low, high), else the background top.
  const auto top = [&](auto &&cellAt, std::int32_t low, std::int32_t high, std::int32_t backgroundTop) {
    for (std::int32_t y = high - 1; y >= low; --y) {
      if (blocks::isOpaque(cellAt(y))) {
        return y + 1;
      }
    }
    return std::min(backgroundTop, low);
  };
  std::vector<Page> pages;
  for (const Pyramid *p : pyramidsInTile(lod, tileX, tileZ)) {
    if (lod < kColumnLevels) {
      const Volume &volume = p->levels[static_cast<std::size_t>(lod)];
      Page &page = pages.emplace_back();
      page.lod = lod;
      page.width = volume.width;
      page.cellX = p->cx * volume.width;
      page.cellZ = p->cz * volume.width;
      page.chunkY = kHeightPageChunk;
      page.heights.resize(static_cast<std::size_t>(page.width * page.width));
      for (int z = 0; z < page.width; ++z) {
        for (int x = 0; x < page.width; ++x) {
          const std::int32_t backgroundTop =
              surfaceCells(p->background.surface[static_cast<std::size_t>((z << lod) * N + (x << lod))], scale);
          page.heights[static_cast<std::size_t>(z * page.width + x)] =
              volume.cellCount == 0 ? backgroundTop
                                    : top([&](std::int32_t y) { return volume.at(x, y, z); }, volume.cellLow,
                                          volume.cellLow + volume.cellCount, backgroundTop);
        }
      }
    } else {
      const std::int32_t span = 1 << (lod - kLastColumnLevel);
      const std::int32_t cellX = cpuworld::floorDiv(p->cx, span);
      const std::int32_t cellZ = cpuworld::floorDiv(p->cz, span);
      if (std::ranges::any_of(pages, [&](const Page &other) { return other.cellX == cellX && other.cellZ == cellZ; })) {
        continue;
      }
      const Volume &volume = p->levels[kLastColumnLevel];
      const std::int32_t low = cpuworld::floorDiv(volume.cellLow, span);
      const std::int32_t high = ceilDiv(volume.cellLow + volume.cellCount, span);
      const std::int32_t backgroundTop = surfaceCells(terrain::sampleHeight(cellX * scale, cellZ * scale), scale);
      Page &page = pages.emplace_back();
      page.lod = lod;
      page.width = 1;
      page.cellX = cellX;
      page.cellZ = cellZ;
      page.chunkY = kHeightPageChunk;
      page.heights = {top([&](std::int32_t y) { return coarseCell(lod, cellX * span, cellZ * span, y); }, low, high,
                          backgroundTop)};
    }
  }
  return pages;
}

std::uint32_t indexHash(std::uint64_t key) {
  const auto keyLo = static_cast<std::uint32_t>(key);
  const auto keyHi = static_cast<std::uint32_t>(key >> 32u);
  std::uint32_t h = keyLo * 0x9e3779b1u ^ keyHi * 0x85ebca77u;
  h ^= h >> 15u;
  return h;
}

PagePool::PagePool(std::uint32_t wordCapacity, std::uint32_t maxIndexEntries)
    : wordRanges(wordCapacity), maxIndex(maxIndexEntries) {}

bool PagePool::assign(std::uint32_t owner, const std::vector<Page> &pages, std::uint64_t frame) {
  release(owner, frame);
  if (pages.empty()) {
    return true;
  }
  indexDirty = true; // also when the pool fills up below: the pages placed so far stay
  std::vector<Allocation> &allocations = owners[owner];
  for (const Page &page : pages) {
    if (!indexHasRoom()) {
      return false;
    }
    std::vector<std::uint32_t> words = page.words();
    const auto wordCount = static_cast<std::uint32_t>(words.size());
    const std::optional<std::uint32_t> offset = wordRanges.allocate(wordCount);
    if (!offset) {
      return false;
    }
    allocations.push_back({page.key(), *offset, wordCount, static_cast<std::uint32_t>(page.width)});
    uploads.emplace_back(*offset, std::move(words));
    ++pageCount;
  }
  return true;
}

void PagePool::release(std::uint32_t owner, std::uint64_t frame) {
  const auto it = owners.find(owner);
  if (it == owners.end()) {
    return;
  }
  pageCount -= it->second.size();
  deferred.emplace_back(frame, std::move(it->second));
  owners.erase(it);
  indexDirty = true;
}

void PagePool::collect(std::uint64_t completedFrame) {
  std::erase_if(deferred, [&](auto &entry) {
    if (entry.first > completedFrame) {
      return false;
    }
    for (const Allocation &allocation : entry.second) {
      wordRanges.release(allocation.offset, allocation.words);
    }
    return true;
  });
}

std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> PagePool::takeUploads() {
  return std::exchange(uploads, {});
}

const std::vector<IndexEntry> &PagePool::index() {
  if (!indexDirty) {
    return indexEntries;
  }
  indexDirty = false;
  ++version;
  std::size_t size = kMinIndexEntries;
  while (size < pageCount * 2 && size < maxIndex) {
    size *= 2;
  }
  indexEntries.assign(size, IndexEntry{});
  const std::size_t mask = size - 1;
  for (const auto &[owner, allocations] : owners) {
    for (const Allocation &allocation : allocations) {
      std::size_t slot = indexHash(allocation.key) & mask;
      while (indexEntries[slot].width != 0) {
        slot = (slot + 1) & mask;
      }
      indexEntries[slot] = {static_cast<std::uint32_t>(allocation.key),
                            static_cast<std::uint32_t>(allocation.key >> 32u), allocation.offset, allocation.width};
    }
  }
  return indexEntries;
}

PyramidBuilder::PyramidBuilder(const cpuworld::TerrainBlockIds &ids, LoadSaved loadSaved)
    : ids(ids), loadSaved(std::move(loadSaved)) {
  worker = std::jthread([this](std::stop_token stop) { workerMain(stop); });
}

PyramidBuilder::~PyramidBuilder() {
  worker.request_stop();
  wake.notify_all();
}

void PyramidBuilder::submit(std::shared_ptr<const cpuworld::Column> column) {
  {
    std::lock_guard lock(mutex);
    jobs.push_back(Job{.column = std::move(column)});
  }
  wake.notify_one();
}

void PyramidBuilder::submitSaved(std::int32_t cx, std::int32_t cz) {
  {
    std::lock_guard lock(mutex);
    jobs.push_back(Job{.column = nullptr, .cx = cx, .cz = cz});
  }
  wake.notify_one();
}

std::vector<std::shared_ptr<const Pyramid>> PyramidBuilder::take() {
  std::lock_guard lock(mutex);
  return std::exchange(results, {});
}

void PyramidBuilder::workerMain(std::stop_token stop) {
  for (;;) {
    Job job;
    {
      std::unique_lock lock(mutex);
      if (!wake.wait(lock, stop, [&] { return !jobs.empty(); })) {
        return;
      }
      job = std::move(jobs.front());
      jobs.pop_front();
    }
    std::shared_ptr<const cpuworld::Column> column = job.column != nullptr ? job.column : loadSaved(job.cx, job.cz);
    if (column == nullptr) {
      continue;
    }
    auto pyramid = std::make_shared<const Pyramid>(buildPyramid(*column, ids));
    std::lock_guard lock(mutex);
    results.push_back(std::move(pyramid));
  }
}

} // namespace lod
