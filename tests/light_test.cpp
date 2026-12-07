// cpu_light.cpp computes skylight with bit-sliced mask dilation. This checks it against the rule it implements, run
// as a plain breadth-first flood fill: open-sky cells are 15, and light loses 1 per step through non-opaque cells.

#include "test_world.hpp"

#include "cpu_light.hpp"

#include <gtest/gtest.h>

#include <array>
#include <deque>
#include <map>
#include <memory>

namespace {

constexpr std::int32_t N = CHUNK_SIZE;
constexpr std::int32_t kSpan = 3 * N; // the 3x3 neighborhood, in blocks
constexpr std::int32_t kShaftX = 16;  // local x of the shaft in the center column
constexpr std::int32_t kTunnelZ = 16; // local z of the shaft and of the tunnel along x
constexpr std::int32_t kShaftDepth = 24;

// Columns (-1..1, -1..1) with a shaft dug down from the center column's surface and a tunnel off its bottom, so
// light reaches the tunnel only sideways.
class DugNeighborhood : public ::testing::Test {
protected:
  std::array<std::shared_ptr<cpuworld::Column>, 9> columns;
  cpuworld::Neighborhood nb;
  std::int32_t tunnelY = 0;

  void SetUp() override {
    for (std::int32_t dz = -1; dz <= 1; ++dz) {
      for (std::int32_t dx = -1; dx <= 1; ++dx) {
        auto &column = columns[static_cast<std::size_t>((dz + 1) * 3 + dx + 1)];
        column = testworld::column(dx, dz);
        nb.columns[dz + 1][dx + 1] = column.get();
      }
    }
    cpuworld::Column &center = *columns[4];
    const cpuworld::TerrainBlockIds ids = testworld::blockIds();
    const std::int32_t surface = center.height(kShaftX, kTunnelZ);
    tunnelY = surface - kShaftDepth;
    for (std::int32_t y = tunnelY; y < surface; ++y) {
      center.writeCell(kShaftX, y, kTunnelZ, cpuworld::kAir, ids);
    }
    for (std::int32_t x = 0; x < N; ++x) {
      center.writeCell(x, tunnelY, kTunnelZ, cpuworld::kAir, ids);
    }
  }

  /** Opaque test over the whole neighborhood; x, z in [0, kSpan), the center column at [N, 2N). */
  bool solid(std::int32_t x, std::int32_t y, std::int32_t z) const {
    return nb.columns[z / N][x / N]->isSolid(x % N, y, z % N);
  }
  std::int32_t skyTop(std::int32_t x, std::int32_t z) const { return nb.columns[z / N][x / N]->skyTop(x % N, z % N); }

  /** Skylight of every non-opaque cell within kMaxLight of y in [low, high), by flood fill. */
  std::map<cpuworld::BlockXYZ, std::uint32_t> floodFill(std::int32_t low, std::int32_t high) const {
    const std::int32_t reach = static_cast<std::int32_t>(cpuworld::kMaxLight);
    std::map<cpuworld::BlockXYZ, std::uint32_t> level;
    std::deque<cpuworld::BlockXYZ> open;
    for (std::int32_t z = 0; z < kSpan; ++z) {
      for (std::int32_t x = 0; x < kSpan; ++x) {
        for (std::int32_t y = low - reach; y < high + reach; ++y) {
          if (y >= skyTop(x, z)) {
            level[{x, y, z}] = cpuworld::kMaxLight;
            open.push_back({x, y, z});
          }
        }
      }
    }
    static constexpr std::array<std::array<std::int32_t, 3>, 6> kSteps{
        {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};
    while (!open.empty()) {
      const cpuworld::BlockXYZ cell = open.front();
      open.pop_front();
      const std::uint32_t spread = level.at(cell) - 1;
      for (const auto &step : kSteps) {
        const cpuworld::BlockXYZ next{cell[0] + step[0], cell[1] + step[1], cell[2] + step[2]};
        const bool inside = next[0] >= 0 && next[0] < kSpan && next[2] >= 0 && next[2] < kSpan &&
                            next[1] >= low - reach && next[1] < high + reach;
        if (spread == 0 || !inside || solid(next[0], next[1], next[2])) {
          continue;
        }
        if (auto [it, added] = level.try_emplace(next, spread); added || it->second < spread) {
          it->second = spread;
          open.push_back(next);
        }
      }
    }
    return level;
  }
};

// Guards the fixture: the comparison below only means something if the tunnel holds partial light.
TEST_F(DugNeighborhood, TunnelIsPartlyLit) {
  const std::uint32_t level = cpuworld::skyLightAt(nb, kShaftX - 6, tunnelY, kTunnelZ); // 6 blocks from the shaft
  EXPECT_TRUE(level > 0u && level < cpuworld::kMaxLight) << "level " << level;
}

TEST_F(DugNeighborhood, SkyLightMatchesFloodFill) {
  const cpuworld::Column &center = *columns[4];
  const std::int32_t high = center.height(kShaftX, kTunnelZ);
  const std::map<cpuworld::BlockXYZ, std::uint32_t> expected = floodFill(tunnelY, high);
  for (std::int32_t lx = 0; lx < N; ++lx) {
    for (std::int32_t y = tunnelY; y < high; ++y) {
      if (center.isSolid(lx, y, kTunnelZ)) {
        continue;
      }
      const auto it = expected.find({N + lx, y, N + kTunnelZ});
      const std::uint32_t flooded = it != expected.end() ? it->second : 0u;
      ASSERT_EQ(cpuworld::skyLightAt(nb, lx, y, kTunnelZ), flooded)
          << "cell (" << lx << ", " << y << ", " << kTunnelZ << ")";
    }
  }
}

} // namespace
