#pragma once

#include "shaders/gpu_constants.hlsl"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>

inline constexpr std::uint32_t MAX_LOD = gpu::MAX_LOD_LEVELS;

/**
 * Multiplier on each LOD's start distance relative to the pure doubling (2^lod). LOD 0 and 1 bands are widened (finer
 * detail further out, where it shows), LOD 2 and 3 bands narrowed (far enough that the coarser cells barely show);
 * LOD 4 onward start where they always did. Must be non-decreasing in start distance (2^lod * scale).
 *
 * Bands, in units of the unscaled LOD 0 distance: LOD 0 [0, 3), LOD 1 [3, 7), LOD 2 [7, 12), LOD 3 [12, 16),
 * LOD 4 [16, 32).
 */
inline constexpr std::array<double, MAX_LOD> kLodDistanceScale = {1.0, 1.5, 1.75, 1.5, 1.0, 1.0, 1.0, 1.0};

// Tiles calculateClipmapCapacity adds on top of its per-LOD bound.
inline constexpr std::uint32_t kClipmapCapacitySlack = 100;

struct TargetResolution {
  std::uint32_t width;
  std::uint32_t height;
};

/**
 * Squared camera distance at which each LOD begins, chosen so one voxel of that LOD covers `screenPercentage` of the
 * screen height.
 *
 * @param screenPercentage Target voxel size as a fraction of the screen height, in (0, 1).
 * @param verticalFovRadians Vertical field of view, in radians.
 * @param resolution Render target size, in pixels.
 * @return squared start distance per LOD, in blocks squared.
 * @throws std::invalid_argument if any parameter is out of range.
 */
inline std::array<float, MAX_LOD> initializeLodDistanceSquared(float screenPercentage, float verticalFovRadians,
                                                               TargetResolution resolution) {
  if (!std::isfinite(screenPercentage) || screenPercentage <= 0.0f || screenPercentage >= 1.0f ||
      !std::isfinite(verticalFovRadians) || verticalFovRadians <= 0.0f ||
      verticalFovRadians >= std::numbers::pi_v<float> || resolution.width == 0 || resolution.height == 0) {
    throw std::invalid_argument("invalid LOD projection parameters");
  }

  const float focalLengthPixels = static_cast<float>(resolution.height) / (2.0f * std::tan(verticalFovRadians * 0.5f));
  const float thresholdPixels = screenPercentage * static_cast<float>(resolution.height);
  std::array<float, MAX_LOD> distances{};
  for (std::uint32_t lod = 0; lod < MAX_LOD; ++lod) {
    const float voxelScale = static_cast<float>(1u << lod) * static_cast<float>(kLodDistanceScale[lod]);
    const float distance = voxelScale * focalLengthPixels / thresholdPixels;
    distances[lod] = distance * distance;
  }
  return distances;
}

/**
 * Pick the LOD for a squared distance.
 *
 * @param lodDistanceSquared Thresholds from initializeLodDistanceSquared.
 * @return coarsest LOD whose start distance is at most `distanceSquared`.
 */
inline std::uint32_t selectLodSquared(float distanceSquared,
                                      const std::array<float, MAX_LOD> &lodDistanceSquared) noexcept {
  std::uint32_t lod = 0;
  for (std::uint32_t candidate = 1; candidate < MAX_LOD; ++candidate) {
    if (distanceSquared < lodDistanceSquared[candidate]) {
      break;
    }
    lod = candidate;
  }
  return lod;
}

/**
 * Upper bound on the tiles a clipmap can hold: per LOD, the cells across the ring out to that LOD's transition
 * radius (plus one partial and two margin cells per axis), plus kClipmapCapacitySlack.
 *
 * @param screenPercentage Target voxel size as a fraction of the screen height.
 * @param minTanHalfFov tan(fov / 2) of the narrowest supported FOV (largest capacity).
 * @param chunkSize Chunk edge, in blocks.
 * @param renderDistance Outer clipmap radius, in coarsest-LOD tiles.
 * @return tile capacity.
 */
inline constexpr std::uint32_t calculateClipmapCapacity(float screenPercentage, double minTanHalfFov,
                                                        std::uint32_t chunkSize, std::uint32_t renderDistance) {
  constexpr double distanceEpsilon = 1.0e-6;
  const double maxRadius = static_cast<double>(chunkSize) * renderDistance * (1u << (MAX_LOD - 1u));
  const double distanceDenominator = 2.0 * minTanHalfFov * static_cast<double>(screenPercentage);

  std::uint64_t capacity = 0;
  for (std::uint32_t lod = 0; lod < MAX_LOD; ++lod) {
    const std::uint32_t scale = 1u << lod;
    const double transitionRadius = lod + 1u < MAX_LOD
                                        ? std::min(maxRadius, static_cast<double>(1u << (lod + 1u)) *
                                                                  kLodDistanceScale[lod + 1u] / distanceDenominator)
                                        : maxRadius;
    const double cellsAcross = (2.0 * (transitionRadius + distanceEpsilon)) / (static_cast<double>(chunkSize) * scale);
    const auto wholeCells = static_cast<std::uint64_t>(cellsAcross);
    const std::uint64_t cellsPerAxis = wholeCells + (static_cast<double>(wholeCells) < cellsAcross ? 1u : 0u) + 2u;
    capacity += cellsPerAxis * cellsPerAxis;
  }
  return static_cast<std::uint32_t>(capacity) + kClipmapCapacitySlack;
}
