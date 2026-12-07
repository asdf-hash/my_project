#pragma once

// Named world saves: saves/<world>/world.dat (player, inventory) and region files region/r.<rx>.<rz>.bin holding the
// chunk columns that changed (edited voxels, pending ocean flow) and the dropped items in them. Only columns with
// edits or items get records. Thread-safe: the main thread stores columns and items, CPU world workers load columns,
// and a writer thread encodes and writes regions (tmp file + rename).

#include "cpu_chunk.hpp"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace save {

inline constexpr std::uint32_t kFormatVersion = 1;
inline constexpr std::int32_t kRegionColumns = 32; // region edge, in chunk columns

// Little binary writer / reader for the save formats (native byte order; saves aren't meant to travel).
struct Writer {
  std::vector<std::uint8_t> bytes;
  template <typename T> void put(const T &value) {
    const auto *raw = reinterpret_cast<const std::uint8_t *>(&value);
    bytes.insert(bytes.end(), raw, raw + sizeof(T));
  }
  /** Overwrite bytes already put at `offset` (a count written as a placeholder before its items). */
  template <typename T> void putAt(std::size_t offset, const T &value) {
    std::memcpy(bytes.data() + offset, &value, sizeof(T));
  }
  void putBytes(const std::vector<std::uint8_t> &data) {
    put(static_cast<std::uint32_t>(data.size()));
    bytes.insert(bytes.end(), data.begin(), data.end());
  }
};

struct Reader {
  const std::uint8_t *data = nullptr;
  std::size_t size = 0;
  std::size_t offset = 0;
  bool ok = true; // false after reading past the end (values read then are zero)

  template <typename T> T get() {
    T value{};
    if (offset + sizeof(T) > size) {
      ok = false;
      offset = size;
      return value;
    }
    std::memcpy(&value, data + offset, sizeof(T));
    offset += sizeof(T);
    return value;
  }
  std::vector<std::uint8_t> getBytes() {
    const auto length = get<std::uint32_t>();
    if (!ok || offset + length > size) {
      ok = false;
      offset = size;
      return {};
    }
    std::vector<std::uint8_t> result(data + offset, data + offset + length);
    offset += length;
    return result;
  }
};

using ChunkIds = std::array<std::uint16_t, cpuworld::kVoxelsPerChunk>;

// A saved column's voxels, ready to replace a freshly generated column's chunks.
struct SavedColumn {
  std::int32_t firstChunkY = 0;
  std::vector<std::unique_ptr<ChunkIds>> chunks; // null = unstored
  std::vector<cpuworld::BlockXYZ> flow; // ocean flow candidates pending in the column
};

/** Encode a column's stored voxels (ids, run-length) and its pending flow cells. */
std::vector<std::uint8_t> encodeColumn(const cpuworld::Column &column, const std::vector<cpuworld::BlockXYZ> &flow);
/** Decode encodeColumn's bytes; nullopt if they are malformed. */
std::optional<SavedColumn> decodeColumn(const std::vector<std::uint8_t> &bytes);

/** saves/<name>, relative to the working directory (the executable's directory). */
std::filesystem::path worldDirectory(std::string_view name);

// saves/<world>/level.dat: how the world's terrain is generated. Fixed when the world is created: saved columns are
// regenerated and then overlaid, so another generator would leave them as islands.
struct WorldInfo {
  std::uint8_t type = 0; // worldgen::WorldType
  std::int64_t seed = 0;
  // 1: the seed salts every hashCell (worldgen::setActive). 0 for worlds made before seeded generation (level.dat
  // version 1, or none), whose terrain ignored the seed and must stay as their edits were made on it.
  std::uint8_t seeded = 0;
};
/** level.dat of a world directory; nullopt if missing or malformed (worlds from before level.dat: Default, 0). */
std::optional<WorldInfo> readWorldInfo(const std::filesystem::path &directory);
/** Write level.dat (creating the directory). */
bool writeWorldInfo(const std::filesystem::path &directory, const WorldInfo &info);
/** Names of the worlds under saves/, sorted. */
std::vector<std::string> listWorlds();

class WorldStore {
public:
  explicit WorldStore(std::filesystem::path directory);
  /** Writes everything still pending, then stops the writer. */
  ~WorldStore();
  WorldStore(const WorldStore &) = delete;
  WorldStore &operator=(const WorldStore &) = delete;

  const std::filesystem::path &directory() const { return dir; }

  /**
   * Record an edited column's current voxels (an immutable snapshot; encoded later on the writer thread).
   *
   * @param flow Its pending ocean flow cells.
   */
  void storeColumn(std::shared_ptr<const cpuworld::Column> column, std::vector<cpuworld::BlockXYZ> flow);
  /** The saved voxels of column (cx, cz), if any. Any thread. */
  std::optional<SavedColumn> loadColumn(std::int32_t cx, std::int32_t cz);
  /** Replace the dropped items saved in column (cx, cz) (empty: none). */
  void storeItems(std::int32_t cx, std::int32_t cz, std::vector<std::uint8_t> bytes);
  /** Take the items saved in column (cx, cz) out of the store (they are live again). */
  std::vector<std::uint8_t> takeItems(std::int32_t cx, std::int32_t cz);
  /** Whether column (cx, cz) has saved items (its region is read on first use). */
  bool hasItems(std::int32_t cx, std::int32_t cz);

  /** Every saved column with voxel edits (reads all region files). */
  std::vector<std::array<std::int32_t, 2>> savedColumns();

  void storeWorldData(std::vector<std::uint8_t> bytes);
  std::optional<std::vector<std::uint8_t>> loadWorldData() const;

  /** Ask the writer thread to write every changed region and world.dat. */
  void flush();
  /** flush() and wait until it is on disk. */
  void flushAndWait();

private:
  struct Entry {
    std::shared_ptr<const cpuworld::Column> snapshot; // newest edit, not encoded yet
    std::vector<cpuworld::BlockXYZ> flow;
    std::vector<std::uint8_t> column; // encoded (or empty: no voxel edits)
    std::vector<std::uint8_t> items;  // encoded dropped items (or empty)
  };
  struct Region {
    std::unordered_map<std::uint64_t, Entry> entries; // by column key
    bool dirty = false;
  };

  /** A dirty region's entries, copied out of the store for the writer thread. */
  struct PendingRegion {
    std::uint64_t key;
    std::vector<std::pair<std::uint64_t, Entry>> entries;
  };

  /** Packs an (x, z) pair (column or region coordinates) into one map key. */
  static std::uint64_t columnKey(std::int32_t cx, std::int32_t cz) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(cx)) << 32u) | static_cast<std::uint32_t>(cz);
  }
  /** The (x, z) pair columnKey packed. */
  static std::array<std::int32_t, 2> keyCoordinates(std::uint64_t key) {
    return {static_cast<std::int32_t>(key >> 32u), static_cast<std::int32_t>(static_cast<std::uint32_t>(key))};
  }
  static std::uint64_t regionKey(std::int32_t cx, std::int32_t cz) {
    return columnKey(cpuworld::floorDiv(cx, kRegionColumns), cpuworld::floorDiv(cz, kRegionColumns));
  }
  std::filesystem::path regionPath(std::uint64_t key) const;
  /** The region holding column (cx, cz), read from disk on first use. Caller holds `mutex`. */
  Region &region(std::int32_t cx, std::int32_t cz);
  /** Read region file `key` into `target`. Caller holds `mutex`. */
  void readRegion(std::uint64_t key, Region &target) const;
  void writerMain(std::stop_token stop);
  /** Encode and write dirty regions and world.dat. */
  void writeAll();
  /** Copy the dirty regions' entries out and clear their dirty flags. Caller holds `mutex`. */
  std::vector<PendingRegion> takeDirtyRegions();
  /** Encode `region`'s snapshots and write its file. */
  void writeRegion(PendingRegion &region) const;
  /** Swap written snapshots for their encoding (frees the voxels) unless a newer edit replaced them meanwhile. */
  void adoptEncodings(PendingRegion &region);
  void writeWorldData(const std::vector<std::uint8_t> &data) const;

  std::filesystem::path dir;
  mutable std::mutex mutex;
  std::condition_variable_any wake;
  std::condition_variable written;
  std::unordered_map<std::uint64_t, Region> regions; // by regionKey
  std::optional<std::vector<std::uint8_t>> worldData;
  bool worldDataDirty = false;
  std::uint64_t flushRequested = 0;
  std::uint64_t flushDone = 0;
  std::jthread writer; // last: stopped before the state above goes away
};

} // namespace save
