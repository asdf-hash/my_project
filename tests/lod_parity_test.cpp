// The edited-terrain LOD (lod_overrides.cpp terrainCell, mirroring the GPU's block choice) must agree with the CPU
// chunks' own terrain fill at LOD 0, or an edited column would change look when it moves from near to far.

#include "test_world.hpp"

#include "lod_overrides.hpp"

#include <gtest/gtest.h>

#include <algorithm>

namespace {

class LodParity : public ::testing::TestWithParam<cpuworld::ChunkXZ> {};

TEST_P(LodParity, TerrainCellMatchesGeneratedVoxels) {
  const cpuworld::TerrainBlockIds ids = testworld::blockIds();
  const auto column = testworld::column(GetParam()[0], GetParam()[1]);
  const lod::Background background = lod::Background::fromColumn(*column);
  const auto [lowest, highest] = std::minmax_element(column->heights.begin(), column->heights.end());
  constexpr std::int32_t N = CHUNK_SIZE;
  std::array<std::uint16_t, cpuworld::kVoxelsPerChunk> voxels{};
  for (std::int32_t chunkY = cpuworld::floorDiv(*lowest, N) - 1; chunkY <= cpuworld::floorDiv(*highest, N) + 1;
       ++chunkY) {
    cpuworld::columnChunkIds(*column, chunkY, ids, voxels);
    for (std::int32_t lz = 0; lz < N; ++lz) {
      for (std::int32_t lx = 0; lx < N; ++lx) {
        for (std::int32_t ly = 0; ly < N; ++ly) {
          const std::uint16_t voxel = voxels[cpuworld::VoxelChunk::index(lx, ly, lz)];
          const bool tree = voxel == ids.log || voxel == ids.leaves; // trees aren't part of the LOD terrain
          if (!tree) {
            ASSERT_EQ(voxel, background.cell(0, lx, lz, chunkY * N + ly, ids))
                << "block (" << lx << ", " << chunkY * N + ly << ", " << lz << ")";
          }
        }
      }
    }
  }
}

// Plains, coast and mountain columns of the test seed.
INSTANTIATE_TEST_SUITE_P(Columns, LodParity,
                         ::testing::Values(cpuworld::ChunkXZ{0, 0}, cpuworld::ChunkXZ{-37, 12},
                                           cpuworld::ChunkXZ{150, -90}, cpuworld::ChunkXZ{-600, 410}));

} // namespace
