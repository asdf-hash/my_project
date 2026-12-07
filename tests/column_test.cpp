#include "test_world.hpp"

#include <gtest/gtest.h>

#include <random>

namespace {

constexpr std::int32_t N = CHUNK_SIZE;

/** A stored chunk of `column` that holds terrain (the surface chunk under column (0, 0)). */
std::int32_t surfaceChunk(const cpuworld::Column &column) { return cpuworld::floorDiv(column.height(0, 0) - 1, N); }

TEST(ColumnCopy, SharesChunksUntilWritten) {
  const auto original = testworld::column(0, 0);
  const cpuworld::Column copy = *original;
  EXPECT_TRUE(copy.sharesChunk(*original, surfaceChunk(*original)));
}

TEST(ColumnCopy, WriteLeavesTheOriginalUnchanged) {
  const auto original = testworld::column(0, 0);
  const std::int32_t y = original->height(5, 7) - 1;
  const std::uint16_t before = original->blockId(5, y, 7);
  cpuworld::Column copy = *original;
  copy.writeCell(5, y, 7, cpuworld::kAir, testworld::blockIds());
  EXPECT_EQ(original->blockId(5, y, 7), before);
}

TEST(ColumnCopy, WriteUnsharesOnlyTheWrittenChunk) {
  const auto original = testworld::column(0, 0);
  const std::int32_t written = surfaceChunk(*original);
  cpuworld::Column copy = *original;
  copy.writeCell(0, written * N, 0, cpuworld::kAir, testworld::blockIds());
  EXPECT_FALSE(copy.sharesChunk(*original, written));
}

TEST(ColumnWrite, MarksTheColumnEdited) {
  auto column = testworld::column(0, 0);
  column->writeCell(1, column->height(1, 1), 1, 3, testworld::blockIds());
  EXPECT_TRUE(column->edited());
}

TEST(ColumnWrite, DiggingTheTopBlockLowersTheSkyTop) {
  auto column = testworld::column(0, 0);
  const std::int32_t top = column->skyTop(9, 4);
  column->writeCell(9, top - 1, 4, cpuworld::kAir, testworld::blockIds());
  EXPECT_LT(column->skyTop(9, 4), top);
}

TEST(ColumnWrite, ReportsOpacityChanges) {
  auto column = testworld::column(0, 0);
  const std::int32_t y = column->height(2, 2) - 1;
  EXPECT_TRUE(column->writeCell(2, y, 2, cpuworld::kAir, testworld::blockIds()));
}

TEST(ColumnWrite, ReportsNoOpacityChangeBetweenNonOpaqueBlocks) {
  auto column = testworld::column(0, 0);
  const cpuworld::TerrainBlockIds ids = testworld::blockIds();
  const std::int32_t y = column->height(2, 2) + 3;
  EXPECT_FALSE(column->writeCell(2, y, 2, ids.leaves, ids));
}

// Incremental bookkeeping (VoxelChunk::setCell) must end where a full rebuild from the ids would.
TEST(ColumnWrite, MasksMatchAFullRebuildAfterRandomEdits) {
  const cpuworld::TerrainBlockIds ids = testworld::blockIds();
  auto column = testworld::column(0, 0);
  const std::int32_t chunkY = surfaceChunk(*column);
  const std::array<std::uint16_t, 6> palette{cpuworld::kAir, ids.ocean, ids.leaves, ids.log, ids.top[0], ids.deep[2]};
  std::mt19937 random(7);
  for (int edit = 0; edit < 5000; ++edit) {
    column->writeCell(static_cast<std::int32_t>(random() % N), chunkY * N + static_cast<std::int32_t>(random() % N),
                      static_cast<std::int32_t>(random() % N), palette[random() % palette.size()], ids);
  }
  cpuworld::VoxelChunk rebuilt = *column->chunk(chunkY);
  rebuilt.rebuildMasks(column->oceanId);
  const cpuworld::VoxelChunk &incremental = *column->chunk(chunkY);
  EXPECT_TRUE(rebuilt.solid == incremental.solid && rebuilt.ocean == incremental.ocean &&
              rebuilt.nonOpaqueCount == incremental.nonOpaqueCount);
}

} // namespace
