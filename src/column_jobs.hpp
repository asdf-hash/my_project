#pragma once

// The CPU world's worker threads: they generate and mesh the columns streaming asks for, and remesh the chunks edits
// dirtied. Everything shared with the workers lives here behind one mutex; CpuWorld (main thread) only uses the public
// interface, so no other part of the world needs to think about threads.

#include "cpu_chunk.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace cpuworld {

using ChunkXZ = std::array<int32_t, 2>;  // chunk column (x, z), in chunks
using ChunkXYZ = std::array<int32_t, 3>; // cx, cz, cy, in chunks; ordered by column, then height
using ColumnMap = std::unordered_map<uint64_t, std::shared_ptr<const Column>>; // by columnKey()

/** Map key of chunk column (cx, cz): cx in the high 32 bits, cz in the low. */
inline uint64_t columnKey(int32_t cx, int32_t cz) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(cx)) << 32u) | static_cast<uint32_t>(cz);
}
/** Chunk column of a columnKey(). */
inline ChunkXZ columnOfKey(uint64_t key) {
  return {static_cast<int32_t>(key >> 32u), static_cast<int32_t>(static_cast<uint32_t>(key))};
}
/** Column (cx, cz) and its 8 neighbors as found in `columns` (null where missing). */
Neighborhood neighborhoodIn(const ColumnMap &columns, int32_t cx, int32_t cz);

// A column as it starts life: generated, with a saved version applied, plus the ocean flow cells saved with it.
struct SourcedColumn {
  std::shared_ptr<const Column> column;
  std::vector<BlockXYZ> flow;
};

// A finished column job: the column, its meshes, and its restored flow cells.
struct BuiltColumn {
  std::shared_ptr<const Column> column;
  std::vector<ChunkMesh> meshes;
  std::vector<BlockXYZ> flow;
};

// Chunks one edit batch dirtied, meshed against the columns as published, and handed back together so the seams
// between them never show a half-updated state.
struct RemeshBatch {
  uint64_t generation = 0;
  ColumnMap columns;                 // dirty columns and their neighbors
  std::vector<ChunkXYZ> chunks;      // sorted, unique, all stored
  std::vector<ChunkMesh> meshes;     // meshes[i] belongs to chunks[i]
  std::atomic<size_t> remaining = 0; // chunks not meshed yet
};

class ColumnJobQueue {
public:
  using ColumnSource = std::function<SourcedColumn(ChunkXZ)>;

  /**
   * @param source Makes a column on a worker thread (generation plus saved edits); must be thread-safe.
   * @param workerCount Worker threads; 0 picks the hardware concurrency minus two.
   */
  ColumnJobQueue(ColumnSource source, unsigned workerCount);
  ~ColumnJobQueue();
  ColumnJobQueue(const ColumnJobQueue &) = delete;
  ColumnJobQueue &operator=(const ColumnJobQueue &) = delete;

  /**
   * Replace the queue with `missing` (nearest first). Jobs already running finish; their results are kept only if
   * `retained` still wants their column.
   */
  void requeue(const std::vector<ChunkXZ> &missing, const std::function<bool(ChunkXZ)> &retained);
  /** Columns finished since the last call. */
  std::vector<BuiltColumn> takeBuilt();
  /** An edit replaced column `key`: later jobs mesh their neighbors against the new version. */
  void republish(uint64_t key, std::shared_ptr<const Column> column);
  /** Column `key` left the world (unloaded, or built but no longer wanted). */
  void forget(uint64_t key);

  /** Mesh every chunk of `batch` on the workers, ahead of column jobs. */
  void submitRemesh(const std::shared_ptr<RemeshBatch> &batch);
  /** Remesh batches whose chunks are all meshed. */
  std::vector<std::shared_ptr<RemeshBatch>> takeFinishedRemeshes();

private:
  struct RemeshTask {
    std::shared_ptr<RemeshBatch> batch;
    size_t chunk = 0; // index into batch->chunks
  };

  /** Run jobs until stop is requested: remesh tasks first, then columns. */
  void workerMain(std::stop_token stop);
  /** Make column `job`, mesh it against its loaded neighbors, and hand it back if still wanted. */
  void buildColumn(ChunkXZ job);
  /** Column `key` is built and waiting in built_ for takeBuilt(). Call with mutex_ held. */
  bool awaitingTake(uint64_t key) const;
  /** Mesh one chunk of a batch; whoever meshes the last one hands the batch back. */
  void runRemeshTask(const RemeshTask &task);

  ColumnSource source_;
  std::mutex mutex_;
  std::condition_variable_any wake_;
  std::deque<RemeshTask> remeshQueue_; // served before queue_: edits should show at once
  std::vector<std::shared_ptr<RemeshBatch>> finishedRemeshes_;
  std::deque<ChunkXZ> queue_;                 // nearest first
  std::unordered_map<uint64_t, bool> wanted_; // queued or running columns; false once cancelled
  ColumnMap published_;                       // built columns, for neighbor lookups while meshing
  std::vector<BuiltColumn> built_;
  std::vector<std::jthread> workers_; // last: joined before the state above goes away
};

} // namespace cpuworld
