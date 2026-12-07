#include "test_world.hpp"

#include "world_save.hpp"

#include <gtest/gtest.h>

#include <optional>
#include <vector>

namespace {

const std::vector<cpuworld::BlockXYZ> kFlow{{3, -4, 17}, {-40, 2, 9}};

std::optional<save::SavedColumn> roundTrip(const cpuworld::Column &column) {
  return save::decodeColumn(save::encodeColumn(column, kFlow));
}

TEST(WorldSave, RoundTripKeepsFirstChunk) {
  const auto column = testworld::column(3, -2);
  const std::optional<save::SavedColumn> saved = roundTrip(*column);
  ASSERT_TRUE(saved.has_value());
  EXPECT_EQ(saved->firstChunkY, column->firstChunkY());
}

TEST(WorldSave, RoundTripKeepsEveryVoxel) {
  const auto column = testworld::column(3, -2);
  const std::optional<save::SavedColumn> saved = roundTrip(*column);
  ASSERT_TRUE(saved.has_value());
  ASSERT_EQ(static_cast<std::int32_t>(saved->chunks.size()), column->chunkEnd() - column->firstChunkY());
  for (std::size_t i = 0; i < saved->chunks.size(); ++i) {
    const cpuworld::VoxelChunk *chunk = column->chunk(column->firstChunkY() + static_cast<std::int32_t>(i));
    ASSERT_EQ(saved->chunks[i] != nullptr, chunk != nullptr) << "chunk " << i;
    if (chunk != nullptr) {
      EXPECT_EQ(*saved->chunks[i], chunk->ids) << "chunk " << i;
    }
  }
}

TEST(WorldSave, RoundTripKeepsFlowCells) {
  const std::optional<save::SavedColumn> saved = roundTrip(*testworld::column(0, 0));
  ASSERT_TRUE(saved.has_value());
  EXPECT_EQ(saved->flow, kFlow);
}

TEST(WorldSave, TruncatedBytesAreRejected) {
  std::vector<std::uint8_t> bytes = save::encodeColumn(*testworld::column(0, 0), kFlow);
  bytes.resize(bytes.size() / 2);
  EXPECT_FALSE(save::decodeColumn(bytes).has_value());
}

} // namespace
