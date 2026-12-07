#include "column_jobs.hpp"
#include "test_world.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <future>
#include <thread>

namespace {

using namespace std::chrono_literals;

constexpr cpuworld::ChunkXZ kFinished{0, 0};
constexpr cpuworld::ChunkXZ kBlocked{1, 0};

// A column requeued while its finished result waits for takeBuilt() must not be built a second time: the second copy
// would replace the installed column, losing edits made in between.
TEST(ColumnJobQueue, RequeueSkipsAColumnAwaitingTake) {
  worldgen::setActive(worldgen::WorldType::Default, testworld::kSeed, true);
  std::atomic<int> finishedBuilds = 0;
  std::promise<void> blockedStarted;
  std::promise<void> release;
  std::shared_future<void> released = release.get_future().share();

  // One worker runs jobs in order, so kFinished is fully built (in built_) by the time kBlocked's source runs.
  cpuworld::ColumnJobQueue jobs(
      [&](cpuworld::ChunkXZ xz) {
        if (xz == kBlocked) {
          blockedStarted.set_value();
          released.wait();
        } else {
          ++finishedBuilds;
        }
        return cpuworld::SourcedColumn{cpuworld::generateColumn(xz[0], xz[1], testworld::blockIds()), {}};
      },
      1);
  const auto retainAll = [](cpuworld::ChunkXZ) { return true; };
  jobs.requeue({kFinished, kBlocked}, retainAll);
  blockedStarted.get_future().wait();

  jobs.requeue({kFinished, kBlocked}, retainAll); // the race: kFinished is in built_, not yet installed
  release.set_value();

  size_t taken = 0;
  for (auto deadline = std::chrono::steady_clock::now() + 5s; taken < 2 && std::chrono::steady_clock::now() < deadline;) {
    taken += jobs.takeBuilt().size();
    std::this_thread::sleep_for(1ms);
  }
  std::this_thread::sleep_for(100ms); // room for a duplicate job to run, were one queued
  EXPECT_EQ(finishedBuilds.load(), 1);
}

} // namespace
