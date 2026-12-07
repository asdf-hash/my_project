// The SIMD terrain port (terrain_cpu.cpp) must match the shader it ports (shaders/terrain_noise.hlsl) bit for bit:
// CPU-meshed chunks sit right next to GPU-meshed ones, and any difference shows as a seam. This compiles the shader
// as C++ and compares the two.

#include "hlsl_cpp.hpp"

// Included here so the shader's own includes of them, inside namespace shader below, are skipped.
#include "shaders/gpu_constants.hlsl" // IWYU pragma: keep
#include "shaders/terrain_constants.hlsl" // IWYU pragma: keep

#include "terrain_cpu.hpp"
#include "world_gen.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

namespace shader {
using namespace gpu;
using namespace hlsl;
using namespace terrain_noise;
using namespace vegetation;
#define yz yz()
#include "shaders/terrain_noise.hlsl"
#undef yz
} // namespace shader

namespace {

constexpr int kLodScale = 1; // the CPU port is always LOD 0
constexpr int kLanes = 8;

struct Column {
  std::int32_t x;
  std::int32_t z;
};

/** Columns spread over plains, coasts, ocean floor and mountain ranges, including negative coordinates. */
std::vector<Column> sampleColumns() {
  std::vector<Column> columns;
  for (std::int32_t z = -40000; z <= 40000; z += 2777) {
    for (std::int32_t x = -40000; x <= 40000; x += 3119) {
      columns.push_back({x, z});
    }
  }
  return columns;
}

/** Coordinates of the kLanes columns starting at `first`, split into x and z arrays for the SIMD port. */
struct LaneCoordinates {
  std::array<std::int32_t, kLanes> xs{};
  std::array<std::int32_t, kLanes> zs{};
};

LaneCoordinates lanesFrom(const std::vector<Column> &columns, std::size_t first) {
  LaneCoordinates lanes;
  for (int lane = 0; lane < kLanes; ++lane) {
    lanes.xs[lane] = columns[first + lane].x;
    lanes.zs[lane] = columns[first + lane].z;
  }
  return lanes;
}

class TerrainParity : public ::testing::TestWithParam<std::int64_t> {
protected:
  void SetUp() override { worldgen::setActive(worldgen::WorldType::Default, GetParam(), true); }
};

TEST_P(TerrainParity, SimdHeightsMatchShader) {
  const std::vector<Column> columns = sampleColumns();
  for (std::size_t first = 0; first + kLanes <= columns.size(); first += kLanes) {
    const auto [xs, zs] = lanesFrom(columns, first);
    std::array<float, kLanes> heights{};
    terrain::sampleHeights8(xs.data(), zs.data(), heights.data());
    for (int lane = 0; lane < kLanes; ++lane) {
      EXPECT_EQ(heights[lane], shader::sampleTerrainHeight(xs[lane], zs[lane], kLodScale))
          << "at (" << xs[lane] << ", " << zs[lane] << ")";
    }
  }
}

TEST_P(TerrainParity, SimdSlopesMatchShader) {
  const std::vector<Column> columns = sampleColumns();
  for (std::size_t first = 0; first + kLanes <= columns.size(); first += kLanes) {
    const auto [xs, zs] = lanesFrom(columns, first);
    std::array<float, kLanes> heights{};
    std::array<float, kLanes> slopesX{};
    std::array<float, kLanes> slopesZ{};
    terrain::sampleHeightsGrad8(xs.data(), zs.data(), heights.data(), slopesX.data(), slopesZ.data());
    for (int lane = 0; lane < kLanes; ++lane) {
      shader::float2 slope;
      shader::sampleTerrainHeightGrad(xs[lane], zs[lane], kLodScale, slope);
      EXPECT_EQ(slopesX[lane], slope.x) << "at (" << xs[lane] << ", " << zs[lane] << ")";
      EXPECT_EQ(slopesZ[lane], slope.y) << "at (" << xs[lane] << ", " << zs[lane] << ")";
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Seeds, TerrainParity, ::testing::Values(0, 12345, -1158155726266283476));

} // namespace
