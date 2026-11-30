#include "world_save.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <utility>

namespace save {

namespace {

constexpr std::uint32_t kRegionMagic = 0x47525856u; // "VXRG"
constexpr std::uint32_t kWorldMagic = 0x44575856u;  // "VXWD"
constexpr std::uint32_t kLevelMagic = 0x564c5856u;  // "VXLV"
constexpr std::uint32_t kLevelVersion = 2; // 2: + seeded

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

} // namespace

std::vector<std::uint8_t> encodeColumn(const cpuworld::Column &column, const std::vector<cpuworld::BlockXYZ> &flow) {
  Writer out;
  out.put(column.firstChunkY);
  out.put(static_cast<std::uint32_t>(column.chunks.size()));
  out.put(static_cast<std::uint32_t>(flow.size()));
  for (const cpuworld::BlockXYZ &cell : flow) {
    out.put(cell);
  }
  for (const auto &chunk : column.chunks) {
    out.put(static_cast<std::uint8_t>(chunk != nullptr ? 1 : 0));
    if (chunk == nullptr) {
      continue;
    }
    // Runs of equal ids: (count, id) pairs; terrain chunks are mostly a few long runs per column.
    const std::size_t countAt = out.bytes.size();
    out.put(std::uint32_t{0});
    std::uint32_t runs = 0;
    for (std::int32_t i = 0; i < cpuworld::kVoxelsPerChunk;) {
      const std::uint16_t id = chunk->ids[static_cast<std::size_t>(i)];
      std::int32_t end = i + 1;
      while (end < cpuworld::kVoxelsPerChunk && end - i < 0xffff && chunk->ids[static_cast<std::size_t>(end)] == id) {
        ++end;
      }
      out.put(static_cast<std::uint16_t>(end - i));
      out.put(id);
      ++runs;
      i = end;
    }
    std::memcpy(out.bytes.data() + countAt, &runs, sizeof(runs));
  }
  return std::move(out.bytes);
}

std::optional<SavedColumn> decodeColumn(const std::vector<std::uint8_t> &bytes) {
  Reader in{.data = bytes.data(), .size = bytes.size()};
  SavedColumn column;
  column.firstChunkY = in.get<std::int32_t>();
  const auto chunkCount = in.get<std::uint32_t>();
  const auto flowCount = in.get<std::uint32_t>();
  if (!in.ok || chunkCount > 4096 || flowCount > 1u << 20u) {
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
    chunk = std::make_unique<std::array<std::uint16_t, cpuworld::kVoxelsPerChunk>>();
    const auto runs = in.get<std::uint32_t>();
    std::size_t filled = 0;
    for (std::uint32_t r = 0; r < runs && in.ok; ++r) {
      const auto count = in.get<std::uint16_t>();
      const auto id = in.get<std::uint16_t>();
      if (filled + count > chunk->size()) {
        return std::nullopt;
      }
      std::fill_n(chunk->begin() + static_cast<std::ptrdiff_t>(filled), count, id);
      filled += count;
    }
    if (filled != chunk->size()) {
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
  const auto bytes = readFile(directory / "level.dat");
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
  info.seeded = version >= 2 ? in.get<std::uint8_t>() : 0u;
  return in.ok ? std::optional<WorldInfo>(info) : std::nullopt;
}

bool writeWorldInfo(const std::filesystem::path &directory, const WorldInfo &info) {
  Writer out;
  out.put(kLevelMagic);
  out.put(kLevelVersion);
  out.put(info.type);
  out.put(info.seed);
  out.put(info.seeded);
  return writeFileAtomic(directory / "level.dat", out.bytes);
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
  if (auto bytes = readFile(dir / "world.dat")) {
    Reader in{.data = bytes->data(), .size = bytes->size()};
    if (in.get<std::uint32_t>() == kWorldMagic && in.get<std::uint32_t>() == kFormatVersion) {
      worldData = in.getBytes();
      if (!in.ok) {
        worldData.reset();
      }
    }
    if (!worldData) {
      std::cerr << "ignoring unreadable " << (dir / "world.dat").string() << '\n';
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
  const auto rx = static_cast<std::int32_t>(key >> 32u);
  const auto rz = static_cast<std::int32_t>(static_cast<std::uint32_t>(key));
  return dir / "region" / ("r." + std::to_string(rx) + "." + std::to_string(rz) + ".bin");
}

WorldStore::Region &WorldStore::region(std::int32_t cx, std::int32_t cz) {
  const std::uint64_t key = regionKey(cx, cz);
  auto [it, inserted] = regions.try_emplace(key);
  if (!inserted) {
    return it->second;
  }
  const auto bytes = readFile(regionPath(key));
  if (!bytes) {
    return it->second;
  }
  Reader in{.data = bytes->data(), .size = bytes->size()};
  if (in.get<std::uint32_t>() != kRegionMagic || in.get<std::uint32_t>() != kFormatVersion) {
    std::cerr << "ignoring unreadable " << regionPath(key).string() << '\n';
    return it->second;
  }
  const auto count = in.get<std::uint32_t>();
  for (std::uint32_t i = 0; i < count && in.ok; ++i) {
    const auto x = in.get<std::int32_t>();
    const auto z = in.get<std::int32_t>();
    Entry entry;
    entry.column = in.getBytes();
    entry.items = in.getBytes();
    if (in.ok) {
      it->second.entries[columnKey(x, z)] = std::move(entry);
    }
  }
  if (!in.ok) {
    std::cerr << "truncated " << regionPath(key).string() << '\n';
  }
  return it->second;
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
    // Not written yet: copy straight from the snapshot.
    SavedColumn column;
    column.firstChunkY = snapshot->firstChunkY;
    column.flow = std::move(flow);
    for (const auto &chunk : snapshot->chunks) {
      auto &out = column.chunks.emplace_back();
      if (chunk != nullptr) {
        out = std::make_unique<std::array<std::uint16_t, cpuworld::kVoxelsPerChunk>>(chunk->ids);
      }
    }
    return column;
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
  for (const auto &[regionKey, region] : regions) {
    for (const auto &[key, entry] : region.entries) {
      if (entry.snapshot != nullptr || !entry.column.empty()) {
        columns.push_back({static_cast<std::int32_t>(key >> 32u), static_cast<std::int32_t>(static_cast<std::uint32_t>(key))});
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
  struct Pending {
    std::uint64_t key;
    std::vector<std::pair<std::uint64_t, Entry>> entries;
  };
  std::vector<Pending> pending;
  std::optional<std::vector<std::uint8_t>> world;
  {
    std::lock_guard lock(mutex);
    for (auto &[key, region] : regions) {
      if (!region.dirty) {
        continue;
      }
      region.dirty = false;
      Pending &out = pending.emplace_back(Pending{key, {}});
      for (const auto &[entryKey, entry] : region.entries) {
        out.entries.emplace_back(entryKey, entry);
      }
    }
    if (worldDataDirty) {
      worldDataDirty = false;
      world = worldData;
    }
  }
  for (Pending &region : pending) {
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
      out.put(static_cast<std::int32_t>(entryKey >> 32u));
      out.put(static_cast<std::int32_t>(static_cast<std::uint32_t>(entryKey)));
      out.putBytes(entry.column);
      out.putBytes(entry.items);
      ++count;
    }
    std::memcpy(out.bytes.data() + countAt, &count, sizeof(count));
    if (!writeFileAtomic(regionPath(region.key), out.bytes)) {
      std::cerr << "failed to write " << regionPath(region.key).string() << '\n';
    }
    // Swap written snapshots for their encoding (frees the voxels) unless a newer edit replaced them meanwhile.
    std::lock_guard lock(mutex);
    auto regionIt = regions.find(region.key);
    if (regionIt == regions.end()) {
      continue;
    }
    for (auto &[entryKey, entry] : region.entries) {
      const auto it = regionIt->second.entries.find(entryKey);
      if (it != regionIt->second.entries.end() && entry.snapshot != nullptr && it->second.snapshot == entry.snapshot) {
        it->second.snapshot.reset();
        it->second.column = std::move(entry.column);
      }
    }
  }
  if (world) {
    Writer out;
    out.put(kWorldMagic);
    out.put(kFormatVersion);
    out.putBytes(*world);
    if (!writeFileAtomic(dir / "world.dat", out.bytes)) {
      std::cerr << "failed to write " << (dir / "world.dat").string() << '\n';
    }
  }
}

} // namespace save
