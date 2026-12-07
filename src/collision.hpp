#pragma once

// Axis-aligned boxes against the voxel world (Minecraft's Entity.move collision), for the player and item entities.
// The world is any CellQuery type: cpuworld::WorldCells in the game, a fake in tests/collision_test.cpp. Templates,
// not virtual calls: item physics asks hundreds of cells per body per tick, and the calls must inline.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>

#include <glm/glm.hpp>

namespace collision {

// Cell queries the physics needs. Implementations must be safe for concurrent const calls (item ticks run on
// several threads while the world is not being edited).
template <typename World>
concept CellQuery = requires(const World &world, std::int32_t x, std::int32_t y, std::int32_t z) {
  // Any block that stops movement (everything but air and fluids).
  { world.collidable(x, y, z) } -> std::convertible_to<bool>;
  // A water cell.
  { world.water(x, y, z) } -> std::convertible_to<bool>;
  // Whether the column holding cell (x, z) is loaded; entities in unloaded columns don't move.
  { world.loaded(x, z) } -> std::convertible_to<bool>;
};

struct Box {
  glm::dvec3 min;
  glm::dvec3 max;
};

inline constexpr double kEpsilon = 1.0e-7;

namespace detail {

/** Calls fn(x, y, z) for each cell the box overlaps until it returns true; returns whether any did. */
template <typename Fn> bool anyCell(const Box &box, Fn &&fn) {
  const auto x0 = static_cast<std::int32_t>(std::floor(box.min.x + kEpsilon));
  const auto x1 = static_cast<std::int32_t>(std::floor(box.max.x - kEpsilon));
  const auto y0 = static_cast<std::int32_t>(std::floor(box.min.y + kEpsilon));
  const auto y1 = static_cast<std::int32_t>(std::floor(box.max.y - kEpsilon));
  const auto z0 = static_cast<std::int32_t>(std::floor(box.min.z + kEpsilon));
  const auto z1 = static_cast<std::int32_t>(std::floor(box.max.z - kEpsilon));
  for (std::int32_t y = y0; y <= y1; ++y) {
    for (std::int32_t z = z0; z <= z1; ++z) {
      for (std::int32_t x = x0; x <= x1; ++x) {
        if (fn(x, y, z)) {
          return true;
        }
      }
    }
  }
  return false;
}

} // namespace detail

/** Whether the box overlaps cell (x, y, z); touching a face doesn't count. */
inline bool overlapsCell(const Box &box, std::int32_t x, std::int32_t y, std::int32_t z) {
  const glm::dvec3 cellMin(x, y, z);
  return glm::all(glm::lessThan(box.min, cellMin + 1.0 - kEpsilon)) &&
         glm::all(glm::greaterThan(box.max, cellMin + kEpsilon));
}

/** Whether any cell the box overlaps (touching a face doesn't count) is collidable. */
template <CellQuery World> bool collides(const Box &box, const World &world) {
  return detail::anyCell(box, [&](std::int32_t x, std::int32_t y, std::int32_t z) { return world.collidable(x, y, z); });
}

/** Whether any cell the box overlaps is water. */
template <CellQuery World> bool inWater(const Box &box, const World &world) {
  return detail::anyCell(box, [&](std::int32_t x, std::int32_t y, std::int32_t z) { return world.water(x, y, z); });
}

/**
 * Clip a move along one axis against every collidable cell the swept box touches (AxisAlignedBB.calculate*Offset)
 * and shift the box by the result.
 *
 * @param axis 0 = x, 1 = y, 2 = z.
 * @param delta Requested displacement along `axis`, in blocks.
 * @return the allowed displacement.
 */
template <CellQuery World> double clipAxis(Box &box, int axis, double delta, const World &world) {
  if (delta == 0.0) {
    return 0.0;
  }
  Box swept = box;
  if (delta > 0.0) {
    swept.max[axis] += delta;
  } else {
    swept.min[axis] += delta;
  }
  detail::anyCell(swept, [&](std::int32_t x, std::int32_t y, std::int32_t z) {
    if (!world.collidable(x, y, z)) {
      return false;
    }
    const glm::dvec3 cellMin(x, y, z);
    const glm::dvec3 cellMax = cellMin + 1.0;
    if (delta > 0.0 && cellMin[axis] >= box.max[axis] - kEpsilon) {
      delta = std::min(delta, cellMin[axis] - box.max[axis]);
    } else if (delta < 0.0 && cellMax[axis] <= box.min[axis] + kEpsilon) {
      delta = std::max(delta, cellMax[axis] - box.min[axis]);
    }
    return false;
  });
  box.min[axis] += delta;
  box.max[axis] += delta;
  return delta;
}

} // namespace collision
