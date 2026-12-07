#include "collision.hpp"

#include <gtest/gtest.h>

#include <set>
#include <tuple>

namespace {

using Cell = std::tuple<std::int32_t, std::int32_t, std::int32_t>;

// A world of explicitly listed solid and water cells; everything is loaded.
struct FakeWorld {
  std::set<Cell> solid;
  std::set<Cell> wet;

  bool collidable(std::int32_t x, std::int32_t y, std::int32_t z) const { return solid.contains({x, y, z}); }
  bool water(std::int32_t x, std::int32_t y, std::int32_t z) const { return wet.contains({x, y, z}); }
  bool loaded(std::int32_t, std::int32_t) const { return true; }
};
static_assert(collision::CellQuery<FakeWorld>);

constexpr int kAxisX = 0;
constexpr int kAxisY = 1;

/** A 0.5-wide box with its bottom-left-front corner at `corner`. */
collision::Box halfBlockAt(glm::dvec3 corner) { return {corner, corner + 0.5}; }

TEST(Collides, OverlappingASolidCell) {
  const FakeWorld world{.solid = {{1, 0, 0}}, .wet = {}};
  EXPECT_TRUE(collision::collides(halfBlockAt({0.75, 0.25, 0.25}), world));
}

TEST(Collides, TouchingAFaceDoesNotCount) {
  const FakeWorld world{.solid = {{1, 0, 0}}, .wet = {}};
  EXPECT_FALSE(collision::collides(halfBlockAt({0.5, 0.25, 0.25}), world));
}

TEST(InWater, OverlappingAWaterCell) {
  const FakeWorld world{.solid = {}, .wet = {{0, 0, 0}}};
  EXPECT_TRUE(collision::inWater(halfBlockAt({0.25, 0.25, 0.25}), world));
}

TEST(ClipAxis, StopsAtAWall) {
  const FakeWorld world{.solid = {{2, 0, 0}}, .wet = {}};
  collision::Box box = halfBlockAt({0.25, 0.25, 0.25});
  EXPECT_DOUBLE_EQ(collision::clipAxis(box, kAxisX, 3.0, world), 1.25);
}

TEST(ClipAxis, ShiftsTheBoxByTheAllowedMove) {
  const FakeWorld world{.solid = {{2, 0, 0}}, .wet = {}};
  collision::Box box = halfBlockAt({0.25, 0.25, 0.25});
  collision::clipAxis(box, kAxisX, 3.0, world);
  EXPECT_DOUBLE_EQ(box.max.x, 2.0);
}

TEST(ClipAxis, LandsOnTheFloor) {
  const FakeWorld world{.solid = {{0, -1, 0}}, .wet = {}};
  collision::Box box = halfBlockAt({0.25, 0.5, 0.25});
  EXPECT_DOUBLE_EQ(collision::clipAxis(box, kAxisY, -2.0, world), -0.5);
}

TEST(ClipAxis, IgnoresCellsAlreadyOverlapped) {
  const FakeWorld world{.solid = {{0, 0, 0}}, .wet = {}};
  collision::Box box = halfBlockAt({0.25, 0.25, 0.25});
  EXPECT_DOUBLE_EQ(collision::clipAxis(box, kAxisX, 1.0, world), 1.0);
}

TEST(OverlapsCell, InsideTheBox) { EXPECT_TRUE(collision::overlapsCell(halfBlockAt({0.25, 0.25, 0.25}), 0, 0, 0)); }

TEST(OverlapsCell, TouchingAFaceDoesNotCount) {
  EXPECT_FALSE(collision::overlapsCell(halfBlockAt({1.0, 0.25, 0.25}), 0, 0, 0));
}

} // namespace
