#pragma once

// Ocean flowing into dug cells below sea level, one block per step: it keeps the cells the ocean may reach next and
// decides which of them flood. CpuWorld writes the flooded cells (one edit batch per step).

#include "cpu_chunk.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

namespace cpuworld {

// What OceanFlow reads of the world (CpuWorld): block ids and loaded columns.
template <typename World>
concept FlowWorld = requires(const World &world, int32_t x, int32_t y, int32_t z) {
  { world.blockId(x, y, z) } -> std::convertible_to<uint16_t>;
  { world.columnLoaded(x, z) } -> std::convertible_to<bool>;
};

class OceanFlow {
public:
  static constexpr double kStepSeconds = 0.25;
  static constexpr size_t kCellsPerStep = 4096;

  /** @param oceanId Block id of ocean; kAir disables flow. */
  explicit OceanFlow(uint16_t oceanId) : oceanId_(oceanId) {}

  /** Cell (x, y, z) now holds `id`: dug air below sea level may fill from neighboring ocean. */
  void cellChanged(const BlockXYZ &cell, uint16_t id) {
    if (id == kAir && cell[1] < world::kSeaLevel && oceanId_ != kAir) {
      candidates_.push_back(cell);
    }
  }
  /** Flow cells saved with a column that loaded again. */
  void restore(const std::vector<BlockXYZ> &cells) {
    candidates_.insert(candidates_.end(), cells.begin(), cells.end());
  }

  /**
   * Cells the ocean floods this step, decided against the world as it is now; empty between steps. A cell with air
   * right under it floods that cell instead and waits for a later step, so water reaching a drop falls first.
   *
   * @param now Current time, in seconds.
   */
  template <FlowWorld World> std::vector<BlockXYZ> step(double now, const World &world) {
    if (candidates_.empty()) {
      nextStepTime_ = now + kStepSeconds; // the first step after an edit waits a full period
      return {};
    }
    if (now < nextStepTime_) {
      return {};
    }
    nextStepTime_ = now + kStepSeconds;
    std::vector<BlockXYZ> flooded;
    std::vector<BlockXYZ> waiting; // cells that flooded below themselves this step
    for (const BlockXYZ &candidate : takeDue()) {
      if (!floodable(candidate, world)) {
        continue;
      }
      BlockXYZ target = candidate;
      if (target[1] - 1 >= world::kMinTerrainHeight && world.blockId(target[0], target[1] - 1, target[2]) == kAir) {
        --target[1];
        waiting.push_back(candidate);
      }
      flooded.push_back(target);
    }
    std::sort(flooded.begin(), flooded.end());
    flooded.erase(std::unique(flooded.begin(), flooded.end()), flooded.end());
    restore(waiting);
    return flooded;
  }

  /** After `flooded` was written: their air neighbors below sea level are next. */
  template <FlowWorld World> void spreadFrom(const std::vector<BlockXYZ> &flooded, const World &world) {
    for (const BlockXYZ &cell : flooded) {
      for (const BlockXYZ &faceStep : kFaceSteps) {
        const BlockXYZ neighbor{cell[0] + faceStep[0], cell[1] + faceStep[1], cell[2] + faceStep[2]};
        if (neighbor[1] < world::kSeaLevel && world.blockId(neighbor[0], neighbor[1], neighbor[2]) == kAir) {
          candidates_.push_back(neighbor);
        }
      }
    }
  }

  /** The pending cells inside chunk column (cx, cz), which stay pending. */
  std::vector<BlockXYZ> cellsIn(int32_t cx, int32_t cz) const {
    std::vector<BlockXYZ> inside;
    std::copy_if(candidates_.begin(), candidates_.end(), std::back_inserter(inside),
                 [&](const BlockXYZ &cell) { return inColumn(cell, cx, cz); });
    return inside;
  }
  /** The pending cells inside chunk column (cx, cz), removed (the column unloaded). */
  std::vector<BlockXYZ> takeCellsIn(int32_t cx, int32_t cz) {
    std::vector<BlockXYZ> inside = cellsIn(cx, cz);
    std::erase_if(candidates_, [&](const BlockXYZ &cell) { return inColumn(cell, cx, cz); });
    return inside;
  }

private:
  static bool inColumn(const BlockXYZ &cell, int32_t cx, int32_t cz) {
    return floorDiv(cell[0], CHUNK_SIZE) == cx && floorDiv(cell[2], CHUNK_SIZE) == cz;
  }

  /** Up to kCellsPerStep distinct candidates, lowest first; the rest wait for later steps. */
  std::vector<BlockXYZ> takeDue() {
    std::sort(candidates_.begin(), candidates_.end());
    candidates_.erase(std::unique(candidates_.begin(), candidates_.end()), candidates_.end());
    if (candidates_.size() <= kCellsPerStep) {
      return std::exchange(candidates_, {});
    }
    std::vector<BlockXYZ> due(candidates_.begin(), candidates_.begin() + kCellsPerStep);
    candidates_.erase(candidates_.begin(), candidates_.begin() + kCellsPerStep);
    return due;
  }

  /** A loaded air cell below sea level with ocean on one of its six faces. */
  template <FlowWorld World> bool floodable(const BlockXYZ &cell, const World &world) const {
    const bool loadedAirBelowSea = cell[1] < world::kSeaLevel &&
                                   world.columnLoaded(floorDiv(cell[0], CHUNK_SIZE), floorDiv(cell[2], CHUNK_SIZE)) &&
                                   world.blockId(cell[0], cell[1], cell[2]) == kAir;
    return loadedAirBelowSea && std::ranges::any_of(kFaceSteps, [&](const BlockXYZ &faceStep) {
             return world.blockId(cell[0] + faceStep[0], cell[1] + faceStep[1], cell[2] + faceStep[2]) == oceanId_;
           });
  }

  uint16_t oceanId_;
  std::vector<BlockXYZ> candidates_; // air cells below sea level the ocean may flow into on the next step
  double nextStepTime_ = 0.0;
};

} // namespace cpuworld
