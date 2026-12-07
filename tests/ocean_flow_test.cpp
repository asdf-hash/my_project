#include "ocean_flow.hpp"

#include <gtest/gtest.h>

#include <map>
#include <vector>

namespace {

constexpr std::uint16_t kStone = 1;
constexpr std::uint16_t kOcean = 0x200 | 20;
constexpr double kAfterOneStep = cpuworld::OceanFlow::kStepSeconds * 1.5;

// Every cell is stone unless set; every column is loaded.
struct FakeWorld {
  std::map<cpuworld::BlockXYZ, std::uint16_t> cells;

  std::uint16_t blockId(std::int32_t x, std::int32_t y, std::int32_t z) const {
    const auto it = cells.find({x, y, z});
    return it != cells.end() ? it->second : kStone;
  }
  bool columnLoaded(std::int32_t, std::int32_t) const { return true; }
};
static_assert(cpuworld::FlowWorld<FakeWorld>);

/** A dug cell at (0, -5, 0) with ocean on its +x side; `below` is what lies under it. */
FakeWorld dugBesideOcean(std::uint16_t below) {
  return FakeWorld{.cells = {{{0, -5, 0}, cpuworld::kAir}, {{1, -5, 0}, kOcean}, {{0, -6, 0}, below}}};
}

/** Flow as the game drives it: idle ticks (one at time 0), then `cell` dug. */
cpuworld::OceanFlow flowAfterDigging(const cpuworld::BlockXYZ &cell, const FakeWorld &world) {
  cpuworld::OceanFlow flow(kOcean);
  flow.step(0.0, world);
  flow.cellChanged(cell, cpuworld::kAir);
  return flow;
}

TEST(OceanFlow, WaitsAStepAfterDigging) {
  const FakeWorld world = dugBesideOcean(kStone);
  cpuworld::OceanFlow flow = flowAfterDigging({0, -5, 0}, world);
  EXPECT_TRUE(flow.step(cpuworld::OceanFlow::kStepSeconds * 0.5, world).empty());
}

TEST(OceanFlow, FloodsAirNextToOcean) {
  const FakeWorld world = dugBesideOcean(kStone);
  cpuworld::OceanFlow flow = flowAfterDigging({0, -5, 0}, world);
  EXPECT_EQ(flow.step(kAfterOneStep, world), (std::vector<cpuworld::BlockXYZ>{{0, -5, 0}}));
}

TEST(OceanFlow, FallsIntoAirBelowFirst) {
  const FakeWorld world = dugBesideOcean(cpuworld::kAir);
  cpuworld::OceanFlow flow = flowAfterDigging({0, -5, 0}, world);
  EXPECT_EQ(flow.step(kAfterOneStep, world), (std::vector<cpuworld::BlockXYZ>{{0, -6, 0}}));
}

TEST(OceanFlow, IgnoresCellsAtOrAboveSeaLevel) {
  const FakeWorld world{.cells = {{{0, world::kSeaLevel, 0}, cpuworld::kAir}, {{1, world::kSeaLevel, 0}, kOcean}}};
  cpuworld::OceanFlow flow = flowAfterDigging({0, world::kSeaLevel, 0}, world);
  EXPECT_TRUE(flow.step(kAfterOneStep, world).empty());
}

TEST(OceanFlow, SpreadsToDugNeighbors) {
  FakeWorld world = dugBesideOcean(kStone);
  world.cells[{-1, -5, 0}] = cpuworld::kAir;
  cpuworld::OceanFlow flow = flowAfterDigging({0, -5, 0}, world);
  const std::vector<cpuworld::BlockXYZ> flooded = flow.step(kAfterOneStep, world);
  world.cells[{0, -5, 0}] = kOcean;
  flow.spreadFrom(flooded, world);
  EXPECT_EQ(flow.cellsIn(-1, 0), (std::vector<cpuworld::BlockXYZ>{{-1, -5, 0}}));
}

TEST(OceanFlow, TakeCellsInRemovesThem) {
  cpuworld::OceanFlow flow(kOcean);
  flow.cellChanged({3, -5, 3}, cpuworld::kAir);
  flow.takeCellsIn(0, 0);
  EXPECT_TRUE(flow.cellsIn(0, 0).empty());
}

} // namespace
