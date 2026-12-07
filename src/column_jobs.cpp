#include "column_jobs.hpp"

#include "cpu_mesher.hpp"

#include <optional>
#include <utility>

namespace cpuworld {

Neighborhood neighborhoodIn(const ColumnMap &columns, int32_t cx, int32_t cz) {
  Neighborhood neighborhood;
  for (int32_t dz = -1; dz <= 1; ++dz) {
    for (int32_t dx = -1; dx <= 1; ++dx) {
      const auto it = columns.find(columnKey(cx + dx, cz + dz));
      neighborhood.columns[dz + 1][dx + 1] = it != columns.end() ? it->second.get() : nullptr;
    }
  }
  return neighborhood;
}

ColumnJobQueue::ColumnJobQueue(ColumnSource source, unsigned workerCount) : source_(std::move(source)) {
  if (workerCount == 0) {
    const unsigned hardware = std::thread::hardware_concurrency();
    workerCount = hardware > 3 ? hardware - 2 : 1;
  }
  for (unsigned i = 0; i < workerCount; ++i) {
    workers_.emplace_back([this](std::stop_token stop) { workerMain(stop); });
  }
}

ColumnJobQueue::~ColumnJobQueue() {
  for (auto &worker : workers_) {
    worker.request_stop();
  }
  wake_.notify_all();
  workers_.clear(); // joins
}

void ColumnJobQueue::requeue(const std::vector<ChunkXZ> &missing, const std::function<bool(ChunkXZ)> &retained) {
  std::lock_guard lock(mutex_);
  // Drop the old queue (requeued from `missing`). What is left in wanted_ is running; a worker erases its own entry
  // when it finishes, keeping the result only if still wanted.
  for (const ChunkXZ &queued : queue_) {
    wanted_.erase(columnKey(queued[0], queued[1]));
  }
  queue_.clear();
  for (auto &[runningKey, wanted] : wanted_) {
    wanted = retained(columnOfKey(runningKey));
  }
  for (const ChunkXZ &column : missing) {
    const uint64_t key = columnKey(column[0], column[1]);
    // Finished since the caller's takeBuilt(): the next takeBuilt() hands it over. Building it again would replace
    // the installed column (and its published copy) with a fresh one, losing edits made in between.
    if (awaitingTake(key)) {
      continue;
    }
    auto [it, inserted] = wanted_.try_emplace(key, true);
    if (inserted) {
      queue_.push_back(column);
    } else {
      it->second = true; // still running; its result is wanted again
    }
  }
  wake_.notify_all();
}

bool ColumnJobQueue::awaitingTake(uint64_t key) const {
  return std::ranges::any_of(built_, [key](const BuiltColumn &built) {
    return columnKey(built.column->cx, built.column->cz) == key;
  });
}

std::vector<BuiltColumn> ColumnJobQueue::takeBuilt() {
  std::lock_guard lock(mutex_);
  return std::exchange(built_, {});
}

void ColumnJobQueue::republish(uint64_t key, std::shared_ptr<const Column> column) {
  std::lock_guard lock(mutex_);
  if (const auto it = published_.find(key); it != published_.end()) {
    it->second = std::move(column);
  }
}

void ColumnJobQueue::forget(uint64_t key) {
  std::lock_guard lock(mutex_);
  published_.erase(key);
}

void ColumnJobQueue::submitRemesh(const std::shared_ptr<RemeshBatch> &batch) {
  {
    std::lock_guard lock(mutex_);
    for (size_t i = 0; i < batch->chunks.size(); ++i) {
      remeshQueue_.push_back({batch, i});
    }
  }
  wake_.notify_all();
}

std::vector<std::shared_ptr<RemeshBatch>> ColumnJobQueue::takeFinishedRemeshes() {
  std::lock_guard lock(mutex_);
  return std::exchange(finishedRemeshes_, {});
}

void ColumnJobQueue::workerMain(std::stop_token stop) {
  for (;;) {
    std::optional<RemeshTask> remesh;
    ChunkXZ column;
    {
      std::unique_lock lock(mutex_);
      if (!wake_.wait(lock, stop, [this] { return !remeshQueue_.empty() || !queue_.empty(); })) {
        return; // stop requested
      }
      if (!remeshQueue_.empty()) {
        remesh = std::move(remeshQueue_.front());
        remeshQueue_.pop_front();
      } else {
        column = queue_.front();
        queue_.pop_front();
      }
    }
    if (remesh) {
      runRemeshTask(*remesh);
    } else {
      buildColumn(column);
    }
  }
}

void ColumnJobQueue::buildColumn(ChunkXZ job) {
  SourcedColumn sourced = source_(job);
  const std::shared_ptr<const Column> &column = sourced.column;
  const uint64_t key = columnKey(job[0], job[1]);
  Neighborhood nb;
  std::array<std::shared_ptr<const Column>, 9> keepAlive; // pins the neighbors nb points to after unlocking
  {
    std::lock_guard lock(mutex_);
    published_[key] = column;
    for (int32_t dz = -1; dz <= 1; ++dz) {
      for (int32_t dx = -1; dx <= 1; ++dx) {
        const auto it = published_.find(columnKey(job[0] + dx, job[1] + dz));
        if (it != published_.end()) {
          keepAlive[static_cast<size_t>((dz + 1) * 3 + dx + 1)] = it->second;
          nb.columns[dz + 1][dx + 1] = it->second.get();
        }
      }
    }
  }
  nb.columns[1][1] = column.get();

  // Missing neighbors fall back to this column's biased border heights; unedited terrain meshes the same either
  // way, so a column never needs remeshing when its neighbors arrive.
  std::vector<ChunkMesh> meshes;
  meshes.reserve(static_cast<size_t>(column->chunkEnd() - column->firstChunkY()));
  for (int32_t chunkY = column->firstChunkY(); chunkY < column->chunkEnd(); ++chunkY) {
    if (column->chunk(chunkY) != nullptr) { // unstored chunks have no faces
      meshChunk(nb, chunkY, meshes.emplace_back());
    }
  }

  std::lock_guard lock(mutex_);
  const auto wanted = wanted_.find(key);
  const bool keep = wanted != wanted_.end() && wanted->second;
  if (wanted != wanted_.end()) {
    wanted_.erase(wanted);
  }
  if (keep) {
    built_.push_back({column, std::move(meshes), std::move(sourced.flow)});
  } else {
    published_.erase(key);
  }
}

void ColumnJobQueue::runRemeshTask(const RemeshTask &task) {
  RemeshBatch &batch = *task.batch;
  const auto &[cx, cz, cy] = batch.chunks[task.chunk];
  meshChunk(neighborhoodIn(batch.columns, cx, cz), cy, batch.meshes[task.chunk]);
  // acq_rel: the last worker sees every other worker's mesh before handing the batch over.
  if (batch.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    std::lock_guard lock(mutex_);
    finishedRemeshes_.push_back(task.batch);
  }
}

} // namespace cpuworld
