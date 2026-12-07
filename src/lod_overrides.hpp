#pragma once

// Downsampled voxels of edited chunk columns for the GPU's LOD terrain. Each edited chunk column gets a mip
// pyramid: level k holds the column at 2^k blocks per cell (32 >> k cells across, LOD 0..5), each cell merging its
// 2x2x2 children: at every level any block beats air (thin builds survive every LOD), then the most common block wins
// (ties prefer the lower id). Cells outside the stored range follow the terrain the GPU generates there
// (Background). LOD 6 and 7 cells span several chunk columns and are reduced from the level-5 cells under them,
// unedited ones from noise. The GPU replaces its own cells with these pages and meshes them as voxels. Vulkan-free.

#include "chunk_slots.hpp"
#include "cpu_chunk.hpp"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace lod {

inline constexpr int kLevels = 8;       // LOD 0..7, as lod.hpp MAX_LOD
inline constexpr int kColumnLevels = 6; // LOD 0..5: a chunk column is at least one cell wide
// LOD 5: one cell per chunk column; coarser cells span several.
inline constexpr int kLastColumnLevel = kColumnLevels - 1;
inline constexpr int kPageHeight = CHUNK_SIZE;           // cells per LOD chunk
inline constexpr std::int32_t kHeightPageChunk = 0x1000; // chunkY of a footprint's height page (chunk_compute.slang)

/**
 * Most common of 8 block ids; ties prefer non-air, then the lower id.
 *
 * @param preferBlocks Ignore air unless all 8 are air (the most common non-air block wins).
 */
std::uint16_t mode8(const std::array<std::uint16_t, 8> &ids, bool preferBlocks = false);

/**
 * Terrain the GPU draws at a cell, from a surface height and dither (chunk_compute.slang columnCellHeight /
 * faceBlockType / selectBlockType): solid below floor(surface / scale) cells, ocean below sea level, else air.
 */
std::uint16_t terrainCell(int lod, float surface, float dither, std::int32_t cellY,
                          const cpuworld::TerrainBlockIds &ids);

// The GPU's terrain over one chunk column: surface height and dither per block column (corner samples per LOD).
struct Background {
  std::int32_t cx = 0;
  std::int32_t cz = 0;
  std::array<float, CHUNK_SIZE * CHUNK_SIZE> surface{};
  std::array<float, CHUNK_SIZE * CHUNK_SIZE> dither{};

  /** From a generated column (its raw heights and dither). */
  static Background fromColumn(const cpuworld::Column &column);
  /** From noise, for chunk columns that aren't loaded. */
  static Background fromNoise(std::int32_t cx, std::int32_t cz);
  /**
   * Terrain cell at `lod` whose corner is block column (lx, lz) of this chunk column.
   *
   * @param cellY Cell y in this LOD's world cells.
   */
  std::uint16_t cell(int lod, int lx, int lz, std::int32_t cellY, const cpuworld::TerrainBlockIds &ids) const {
    return terrainCell(lod, surface[static_cast<std::size_t>(lz * CHUNK_SIZE + lx)],
                       dither[static_cast<std::size_t>(lz * CHUNK_SIZE + lx)], cellY, ids);
  }
};

// One chunk column at one level: width x width cells over a vertical range.
struct Volume {
  int lod = 0;
  int width = CHUNK_SIZE;   // 32 >> lod
  std::int32_t cellLow = 0; // first cell y, in this LOD's world cells
  std::int32_t cellCount = 0;
  std::vector<std::uint16_t> ids; // (y * width + z) * width + x, y relative to cellLow

  bool contains(std::int32_t cellY) const { return cellY >= cellLow && cellY < cellLow + cellCount; }
  std::uint16_t at(int x, std::int32_t cellY, int z) const {
    return ids[static_cast<std::size_t>(((cellY - cellLow) * width + z) * width + x)];
  }
};

struct Pyramid {
  std::int32_t cx = 0;
  std::int32_t cz = 0;
  Background background;
  std::array<Volume, kColumnLevels> levels;

  /** Cell of this chunk column at `lod` (0..5): the volume inside its range, else the background terrain. */
  std::uint16_t cell(int lod, int x, std::int32_t cellY, int z, const cpuworld::TerrainBlockIds &ids) const;
};

/**
 * Downsample an edited column: level 0 is its voxels over the stored range (unstored chunks inside it filled as
 * generation would), level k the 2x2x2 modes of level k - 1.
 */
Pyramid buildPyramid(const cpuworld::Column &column, const cpuworld::TerrainBlockIds &ids);

// What the GPU reads for one LOD chunk: a width x width x 32 block of cells replacing its own.
struct Page {
  int lod = 0;
  std::int32_t cellX = 0; // footprint origin, in this LOD's world cells
  std::int32_t cellZ = 0;
  std::int32_t chunkY = 0; // LOD chunk (32 cells) index
  int width = 0;
  std::vector<std::uint16_t> ids;    // (y * width + z) * width + x
  std::vector<std::int32_t> heights; // height page (chunkY == kHeightPageChunk): column tops, z * width + x

  std::uint64_t key() const;
  /** Words as the GPU reads them: two ids per word (low half first), or one height per word. */
  std::vector<std::uint32_t> words() const;
};

/** Pack (lod, cellX, cellZ, chunkY) into a page key (shared with the GPU hash). */
std::uint64_t pageKey(int lod, std::int32_t cellX, std::int32_t cellZ, std::int32_t chunkY);

// Every edited chunk column's pyramid; produces pages for LOD tiles.
class EditedLod {
public:
  explicit EditedLod(const cpuworld::TerrainBlockIds &ids) : ids(ids) {}

  /** Add or replace a column's pyramid. */
  void set(std::shared_ptr<const Pyramid> pyramid);
  void erase(std::int32_t cx, std::int32_t cz);
  const Pyramid *find(std::int32_t cx, std::int32_t cz) const;
  bool empty() const { return pyramids.empty(); }
  std::size_t size() const { return pyramids.size(); }
  /** Version of the set of pyramids touching chunk columns [cx0, cx1) x [cz0, cz1) (0: none). */
  std::uint64_t epoch(std::int32_t cx0, std::int32_t cz0, std::int32_t cx1, std::int32_t cz1) const;

  /**
   * Pages for a LOD tile: every LOD chunk of every edited chunk column inside it (LOD 0..5: one page per edited
   * chunk column; LOD 6..7: one 1x1 page per cell covering an edited chunk column).
   *
   * @param tileX, tileZ Tile origin, in chunks (aligned to 2^lod).
   */
  std::vector<Page> tilePages(int lod, std::int32_t tileX, std::int32_t tileZ) const;
  /** Height pages (column tops in cells, for generateHeights) of the same footprints as tilePages. */
  std::vector<Page> tileHeightPages(int lod, std::int32_t tileX, std::int32_t tileZ) const;

private:
  struct Entry {
    std::shared_ptr<const Pyramid> pyramid;
    std::uint64_t version = 0;
  };
  /** Pyramids of the chunk columns inside the LOD tile at (tileX, tileZ). */
  std::vector<const Pyramid *> pyramidsInTile(int lod, std::int32_t tileX, std::int32_t tileZ) const;
  /** tilePages for LOD 0..5: each pyramid's own level, one page per LOD chunk of its stored range. */
  std::vector<Page> columnLevelPages(int lod, const std::vector<const Pyramid *> &inside) const;
  /** tilePages for LOD 6..7: one 1x1 page column per cell holding an edited chunk column. */
  std::vector<Page> coarseLevelPages(int lod, const std::vector<const Pyramid *> &inside) const;
  /** Level-5 cell of any chunk column (its pyramid if edited, else noise). */
  std::uint16_t level5Cell(std::int32_t cx, std::int32_t cz, std::int32_t cellY) const;
  /** Cell at `lod` >= 5 covering chunk columns from (cx, cz), reduced recursively from level 5. */
  std::uint16_t coarseCell(int lod, std::int32_t cx, std::int32_t cz, std::int32_t cellY) const;

  cpuworld::TerrainBlockIds ids;
  std::unordered_map<std::uint64_t, Entry> pyramids;
  std::uint64_t nextVersion = 1;
  mutable std::unordered_map<std::uint64_t, std::shared_ptr<const Background>> noiseCache; // unedited level-5 sources
};

// GPU side of the pages, Vulkan-free: page words in one pool (first-fit RangeAllocator, frees deferred until the
// GPU is done with a frame), and the open-addressed index chunk_compute.slang findOverride probes.
struct IndexEntry {
  std::uint32_t keyLo = 0;
  std::uint32_t keyHi = 0;
  std::uint32_t offset = 0;
  std::uint32_t width = 0; // 0 = empty slot
};
static_assert(sizeof(IndexEntry) == 16);

/** Hash slot of a page key, as chunk_compute.slang findOverride. */
std::uint32_t indexHash(std::uint64_t key);

class PagePool {
public:
  PagePool(std::uint32_t wordCapacity, std::uint32_t maxIndexEntries);

  /**
   * Give column slot `owner` these pages (replacing any it had); their words go to pendingUploads().
   *
   * @return false if the pool ran out of space (pages past that point are dropped).
   */
  bool assign(std::uint32_t owner, const std::vector<Page> &pages, std::uint64_t frame);
  /** Free the pages of `owner` once frame `frame` has finished on the GPU. */
  void release(std::uint32_t owner, std::uint64_t frame);
  /** Return deferred frees from frames up to `completedFrame`. */
  void collect(std::uint64_t completedFrame);
  /** Words to copy into the page buffer at their offsets (cleared by the call). */
  std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> takeUploads();
  /** The index for the current pages (capacity a power of two); `version` changes whenever it does. */
  const std::vector<IndexEntry> &index();
  std::uint64_t indexVersion() const { return version; }
  std::uint32_t indexMask() const { return pageCount == 0 ? 0u : static_cast<std::uint32_t>(indexEntries.size() - 1); }
  std::size_t pages() const { return pageCount; }

private:
  struct Allocation {
    std::uint64_t key;
    std::uint32_t offset;
    std::uint32_t words;
    std::uint32_t width;
  };
  /** Whether one more page keeps the index at most half full (short probe chains). */
  bool indexHasRoom() const { return pageCount + 1 <= maxIndex / 2; }

  RangeAllocator wordRanges;
  std::uint32_t maxIndex;
  std::unordered_map<std::uint32_t, std::vector<Allocation>> owners;
  std::vector<std::pair<std::uint64_t, std::vector<Allocation>>> deferred; // frame -> allocations to free
  std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> uploads;
  std::vector<IndexEntry> indexEntries;
  std::size_t pageCount = 0;
  bool indexDirty = true;
  std::uint64_t version = 0;
};

// Builds pyramids off the main thread: from unloaded edited columns, or saved ones (generated and restored first).
class PyramidBuilder {
public:
  using LoadSaved = std::function<std::shared_ptr<const cpuworld::Column>(std::int32_t cx, std::int32_t cz)>;

  PyramidBuilder(const cpuworld::TerrainBlockIds &ids, LoadSaved loadSaved);
  ~PyramidBuilder();

  void submit(std::shared_ptr<const cpuworld::Column> column);
  void submitSaved(std::int32_t cx, std::int32_t cz);
  /** Finished pyramids since the last call. */
  std::vector<std::shared_ptr<const Pyramid>> take();

private:
  struct Job {
    std::shared_ptr<const cpuworld::Column> column; // or null: load (cx, cz) from the save
    std::int32_t cx = 0;
    std::int32_t cz = 0;
  };
  void workerMain(std::stop_token stop);

  cpuworld::TerrainBlockIds ids;
  LoadSaved loadSaved;
  std::mutex mutex;
  std::condition_variable_any wake;
  std::deque<Job> jobs;
  std::vector<std::shared_ptr<const Pyramid>> results;
  std::jthread worker; // last
};

} // namespace lod
