#include "world_save.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <ranges>
#include <utility>

namespace save {

namespace {

constexpr std::uint32_t kRegionMagic = 0x47525856u; // "VXRG"
constexpr std::uint32_t kWorldMagic = 0x44575856u;  // "VXWD"
constexpr std::uint32_t kLevelMagic = 0x564c5856u;  // "VXLV"
constexpr std::uint32_t kLevelVersionWithSeeded = 2; // version 1 has no `seeded` byte
constexpr std::uint32_t kLevelVersion = kLevelVersionWithSeeded;
constexpr std::string_view kLevelFile = "level.dat";
constexpr std::string_view kWorldFile = "world.dat";

// Sanity limits that reject garbage counts before they turn into huge allocations.
constexpr std::uint32_t kMaxSavedChunks = 4096;
constexpr std::uint32_t kMaxSavedFlowCells = 1u << 20u;
constexpr std::int32_t kMaxRunLength = 0xffff; // a run's count is stored as uint16

std::optional<std::vector<std::uint8_t>> readFile(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return std::nullopt;
  }
  return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

/** Write via a temporary file and rename, so a crash never leaves a half-written file. */
bool writeFileAtomic(const std::filesystem::path &path, const std::vector<std::uint8_t> &bytes) {
  std::error_code error;
  std::filesystem::create_directories(path.parent_path(), error);
  const std::filesystem::path temporary = path.string() + ".tmp";
  {
    std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
    if (!file) {
      return false;
    }
    file.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!file) {
      return false;
    }
  }
  std::filesystem::rename(temporary, path, error);
  return !error;
}

/** Append `ids` as runs of equal ids: a run count, then (count, id) pairs. */
void putRuns(Writer &out, const ChunkIds &ids) {
  const std::size_t countAt = out.bytes.size();
  out.put(std::uint32_t{0});
  std::uint32_t runs = 0;
  for (std::int32_t i = 0; i < cpuworld::kVoxelsPerChunk;) {
    const std::uint16_t id = ids[static_cast<std::size_t>(i)];
    std::int32_t end = i + 1;
    while (end < cpuworld::kVoxelsPerChunk && end - i < kMaxRunLength && ids[static_cast<std::size_t>(end)] == id) {
      ++end;
    }
    out.put(static_cast<std::uint16_t>(end - i));
    out.put(id);
    ++runs;
    i = end;
  }
  out.putAt(countAt, runs);
}

/** Read putRuns' output into `ids`; false if the runs don't fill the chunk exactly. */
bool getRuns(Reader &in, ChunkIds &ids) {
  const auto runs = in.get<std::uint32_t>();
  std::size_t filled = 0;
  for (std::uint32_t r = 0; r < runs && in.ok; ++r) {
    const auto count = in.get<std::uint16_t>();
    const auto id = in.get<std::uint16_t>();
    if (filled + count > ids.size()) {
      return false;
    }
    std::fill_n(ids.begin() + static_cast<std::ptrdiff_t>(filled), count, id);
    filled += count;
  }
  return filled == ids.size();
}

/** A not yet encoded column snapshot as a SavedColumn (what decodeColumn would return after encoding it). */
SavedColumn copySnapshot(const cpuworld::Column &snapshot, std::vector<cpuworld::BlockXYZ> flow) {
  SavedColumn column;
  column.firstChunkY = snapshot.firstChunkY();
  column.flow = std::move(flow);
  for (std::int32_t chunkY = snapshot.firstChunkY(); chunkY < snapshot.chunkEnd(); ++chunkY) {
    const cpuworld::VoxelChunk *chunk = snapshot.chunk(chunkY);
    auto &out = column.chunks.emplace_back();
    if (chunk != nullptr) {
      out = std::make_unique<ChunkIds>(chunk->ids);
    }
  }
  return column;
}

} // namespace

std::vector<std::uint8_t> encodeColumn(const cpuworld::Column &column, const std::vector<cpuworld::BlockXYZ> &flow) {
  Writer out;
  out.put(column.firstChunkY());
  out.put(static_cast<std::uint32_t>(column.chunkEnd() - column.firstChunkY()));
  out.put(static_cast<std::uint32_t>(flow.size()));
  for (const cpuworld::BlockXYZ &cell : flow) {
    out.put(cell);
  }
  for (std::int32_t chunkY = column.firstChunkY(); chunkY < column.chunkEnd(); ++chunkY) {
    const cpuworld::VoxelChunk *chunk = column.chunk(chunkY);
    out.put(static_cast<std::uint8_t>(chunk != nullptr ? 1 : 0));
    if (chunk != nullptr) {
      putRuns(out, chunk->ids); // terrain chunks are mostly a few long runs
    }
  }
  return std::move(out.bytes);
}

std::optional<SavedColumn> decodeColumn(const std::vector<std::uint8_t> &bytes) {
  Reader in{.data = bytes.data(), .size = bytes.size()};
  SavedColumn column;
  column.firstChunkY = in.get<std::int32_t>();
  const auto chunkCount = in.get<std::uint32_t>();
  const auto flowCount = in.get<std::uint32_t>();
  if (!in.ok || chunkCount > kMaxSavedChunks || flowCount > kMaxSavedFlowCells) {
    return std::nullopt;
  }
  column.flow.resize(flowCount);
  for (auto &cell : column.flow) {
    cell = in.get<cpuworld::BlockXYZ>();
  }
  column.chunks.resize(chunkCount);
  for (auto &chunk : column.chunks) {
    if (in.get<std::uint8_t>() == 0) {
      continue;
    }
    chunk = std::make_unique<ChunkIds>();
    if (!getRuns(in, *chunk)) {
      return std::nullopt;
    }
  }
  if (!in.ok) {
    return std::nullopt;
  }
  return column;
}

std::filesystem::path worldDirectory(std::string_view name) { return std::filesystem::path("saves") / name; }

std::optional<WorldInfo> readWorldInfo(const std::filesystem::path &directory) {
  const auto bytes = readFile(directory / kLevelFile);
  if (!bytes) {
    return std::nullopt;
  }
  Reader in{.data = bytes->data(), .size = bytes->size()};
  if (in.get<std::uint32_t>() != kLevelMagic) {
    return std::nullopt;
  }
  const auto version = in.get<std::uint32_t>();
  if (version < 1 || version > kLevelVersion) {
    return std::nullopt;
  }
  WorldInfo info;
  info.type = in.get<std::uint8_t>();
  info.seed = in.get<std::int64_t>();
  info.seeded = version >= kLevelVersionWithSeeded ? in.get<std::uint8_t>() : 0u;
  return in.ok ? std::optional<WorldInfo>(info) : std::nullopt;
}

bool writeWorldInfo(const std::filesystem::path &directory, const WorldInfo &info) {
  Writer out;
  out.put(kLevelMagic);
  out.put(kLevelVersion);
  out.put(info.type);
  out.put(info.seed);
  out.put(info.seeded);
  return writeFileAtomic(directory / kLevelFile, out.bytes);
}

std::vector<std::string> listWorlds() {
  std::vector<std::string> names;
  std::error_code error;
  for (const auto &entry : std::filesystem::directory_iterator("saves", error)) {
    if (entry.is_directory(error)) {
      names.push_back(entry.path().filename().string());
    }
  }
  std::sort(names.begin(), names.end());
  return names;
}

WorldStore::WorldStore(std::filesystem::path directory) : dir(std::move(directory)) {
  if (auto bytes = readFile(dir / kWorldFile)) {
    Reader in{.data = bytes->data(), .size = bytes->size()};
    if (in.get<std::uint32_t>() == kWorldMagic && in.get<std::uint32_t>() == kFormatVersion) {
      worldData = in.getBytes();
      if (!in.ok) {
        worldData.reset();
      }
    }
    if (!worldData) {
      std::cerr << "ignoring unreadable " << (dir / kWorldFile).string() << '\n';
    }
  }
  writer = std::jthread([this](std::stop_token stop) { writerMain(stop); });
}

WorldStore::~WorldStore() {
  flushAndWait();
  writer.request_stop();
  wake.notify_all();
}

std::filesystem::path WorldStore::regionPath(std::uint64_t key) const {
  const auto [rx, rz] = keyCoordinates(key);
  return dir / "region" / ("r." + std::to_string(rx) + "." + std::to_string(rz) + ".bin");
}

WorldStore::Region &WorldStore::region(std::int32_t cx, std::int32_t cz) {
  const std::uint64_t key = regionKey(cx, cz);
  auto [it, inserted] = regions.try_emplace(key);
  if (inserted) {
    readRegion(key, it->second);
  }
  return it->second;
}

void WorldStore::readRegion(std::uint64_t key, Region &target) const {
  const auto bytes = readFile(regionPath(key));
  if (!bytes) {
    return;
  }
  Reader in{.data = bytes->data(), .size = bytes->size()};
  if (in.get<std::uint32_t>() != kRegionMagic || in.get<std::uint32_t>() != kFormatVersion) {
    std::cerr << "ignoring unreadable " << regionPath(key).string() << '\n';
    return;
  }
  const auto count = in.get<std::uint32_t>();
  for (std::uint32_t i = 0; i < count && in.ok; ++i) {
    const auto x = in.get<std::int32_t>();
    const auto z = in.get<std::int32_t>();
    Entry entry;
    entry.column = in.getBytes();
    entry.items = in.getBytes();
    if (in.ok) {
      target.entries[columnKey(x, z)] = std::move(entry);
    }
  }
  if (!in.ok) {
    std::cerr << "truncated " << regionPath(key).string() << '\n';
  }
}

void WorldStore::storeColumn(std::shared_ptr<const cpuworld::Column> column, std::vector<cpuworld::BlockXYZ> flow) {
  std::lock_guard lock(mutex);
  Region &target = region(column->cx, column->cz);
  Entry &entry = target.entries[columnKey(column->cx, column->cz)];
  entry.snapshot = std::move(column);
  entry.flow = std::move(flow);
  target.dirty = true;
}

std::optional<SavedColumn> WorldStore::loadColumn(std::int32_t cx, std::int32_t cz) {
  std::shared_ptr<const cpuworld::Column> snapshot;
  std::vector<cpuworld::BlockXYZ> flow;
  std::vector<std::uint8_t> encoded;
  {
    std::lock_guard lock(mutex);
    Region &source = region(cx, cz);
    const auto it = source.entries.find(columnKey(cx, cz));
    if (it == source.entries.end()) {
      return std::nullopt;
    }
    snapshot = it->second.snapshot;
    flow = it->second.flow;
    encoded = it->second.column;
  }
  if (snapshot != nullptr) {
    return copySnapshot(*snapshot, std::move(flow)); // not written yet
  }
  if (encoded.empty()) {
    return std::nullopt; // items only
  }
  return decodeColumn(encoded);
}

void WorldStore::storeItems(std::int32_t cx, std::int32_t cz, std::vector<std::uint8_t> bytes) {
  std::lock_guard lock(mutex);
  Region &target = region(cx, cz);
  const std::uint64_t key = columnKey(cx, cz);
  auto it = target.entries.find(key);
  if (it == target.entries.end()) {
    if (bytes.empty()) {
      return;
    }
    it = target.entries.try_emplace(key).first;
  }
  it->second.items = std::move(bytes);
  target.dirty = true;
}

std::vector<std::uint8_t> WorldStore::takeItems(std::int32_t cx, std::int32_t cz) {
  std::lock_guard lock(mutex);
  Region &source = region(cx, cz);
  const auto it = source.entries.find(columnKey(cx, cz));
  if (it == source.entries.end() || it->second.items.empty()) {
    return {};
  }
  source.dirty = true;
  return std::exchange(it->second.items, {});
}

bool WorldStore::hasItems(std::int32_t cx, std::int32_t cz) {
  std::lock_guard lock(mutex);
  Region &source = region(cx, cz);
  const auto it = source.entries.find(columnKey(cx, cz));
  return it != source.entries.end() && !it->second.items.empty();
}

std::vector<std::array<std::int32_t, 2>> WorldStore::savedColumns() {
  std::lock_guard lock(mutex);
  std::error_code error;
  for (const auto &entry : std::filesystem::directory_iterator(dir / "region", error)) {
    int rx = 0;
    int rz = 0;
    if (std::sscanf(entry.path().filename().string().c_str(), "r.%d.%d.bin", &rx, &rz) == 2) {
      region(rx * kRegionColumns, rz * kRegionColumns); // loads it
    }
  }
  std::vector<std::array<std::int32_t, 2>> columns;
  for (const Region &loaded : regions | std::views::values) {
    for (const auto &[key, entry] : loaded.entries) {
      if (entry.snapshot != nullptr || !entry.column.empty()) {
        columns.push_back(keyCoordinates(key));
      }
    }
  }
  return columns;
}

void WorldStore::storeWorldData(std::vector<std::uint8_t> bytes) {
  std::lock_guard lock(mutex);
  worldData = std::move(bytes);
  worldDataDirty = true;
}

std::optional<std::vector<std::uint8_t>> WorldStore::loadWorldData() const {
  std::lock_guard lock(mutex);
  return worldData;
}

void WorldStore::flush() {
  {
    std::lock_guard lock(mutex);
    ++flushRequested;
  }
  wake.notify_all();
}

void WorldStore::flushAndWait() {
  std::unique_lock lock(mutex);
  const std::uint64_t ticket = ++flushRequested;
  wake.notify_all();
  written.wait(lock, [&] { return flushDone >= ticket || !writer.joinable(); });
}

void WorldStore::writerMain(std::stop_token stop) {
  for (;;) {
    std::uint64_t ticket;
    {
      std::unique_lock lock(mutex);
      if (!wake.wait(lock, stop, [&] { return flushRequested != flushDone; })) {
        return;
      }
      ticket = flushRequested;
    }
    writeAll();
    {
      std::lock_guard lock(mutex);
      flushDone = ticket;
    }
    written.notify_all();
  }
}

void WorldStore::writeAll() {
  // Take the dirty regions' entries (snapshots stay shared, so the main thread keeps going), encode, write.
  std::vector<PendingRegion> pending;
  std::optional<std::vector<std::uint8_t>> world;
  {
    std::lock_guard lock(mutex);
    pending = takeDirtyRegions();
    if (worldDataDirty) {
      worldDataDirty = false;
      world = worldData;
    }
  }
  for (PendingRegion &region : pending) {
    writeRegion(region);
    adoptEncodings(region);
  }
  if (world) {
    writeWorldData(*world);
  }
}

std::vector<WorldStore::PendingRegion> WorldStore::takeDirtyRegions() {
  std::vector<PendingRegion> pending;
  for (auto &[key, dirtyRegion] : regions) {
    if (!dirtyRegion.dirty) {
      continue;
    }
    dirtyRegion.dirty = false;
    PendingRegion &out = pending.emplace_back(PendingRegion{key, {}});
    for (const auto &[entryKey, entry] : dirtyRegion.entries) {
      out.entries.emplace_back(entryKey, entry);
    }
  }
  return pending;
}

void WorldStore::writeRegion(PendingRegion &region) const {
  Writer out;
  out.put(kRegionMagic);
  out.put(kFormatVersion);
  const std::size_t countAt = out.bytes.size();
  out.put(std::uint32_t{0});
  std::uint32_t count = 0;
  for (auto &[entryKey, entry] : region.entries) {
    if (entry.snapshot != nullptr) {
      entry.column = encodeColumn(*entry.snapshot, entry.flow);
    }
    if (entry.column.empty() && entry.items.empty()) {
      continue;
    }
    const auto [cx, cz] = keyCoordinates(entryKey);
    out.put(cx);
    out.put(cz);
    out.putBytes(entry.column);
    out.putBytes(entry.items);
    ++count;
  }
  out.putAt(countAt, count);
  if (!writeFileAtomic(regionPath(region.key), out.bytes)) {
    std::cerr << "failed to write " << regionPath(region.key).string() << '\n';
  }
}

void WorldStore::adoptEncodings(PendingRegion &region) {
  std::lock_guard lock(mutex);
  const auto stored = regions.find(region.key);
  if (stored == regions.end()) {
    return;
  }
  for (auto &[entryKey, encoded] : region.entries) {
    const auto it = stored->second.entries.find(entryKey);
    if (it != stored->second.entries.end() && encoded.snapshot != nullptr && it->second.snapshot == encoded.snapshot) {
      it->second.snapshot.reset();
      it->second.column = std::move(encoded.column);
    }
  }
}

void WorldStore::writeWorldData(const std::vector<std::uint8_t> &data) const {
  Writer out;
  out.put(kWorldMagic);
  out.put(kFormatVersion);
  out.putBytes(data);
  if (!writeFileAtomic(dir / kWorldFile, out.bytes)) {
    std::cerr << "failed to write " << (dir / kWorldFile).string() << '\n';
  }
}

} // namespace save
