#include "cpu_light.hpp"

#include <algorithm>

namespace cpuworld {
namespace {

constexpr int32_t N = CHUNK_SIZE;
constexpr int32_t kHalo = static_cast<int32_t>(kMaxLight);
// Region width per axis: the chunk plus a full halo on both sides (62 cells, fits a 64-bit column).
constexpr int32_t W = N + 2 * kHalo;
constexpr uint64_t kRegionBits = (uint64_t{1} << W) - 1u;
// Window bit b of a region column is chunk-local y = b - kHalo.
// The padded core (chunk-local -1..32) starts at window bit kCoreLow.
constexpr int32_t kCoreLow = kHalo - 1;
constexpr uint64_t kPadBits = (uint64_t{1} << kPad) - 1u;

/** The column of the neighborhood holding chunk-local column (px, pz), and the coords within it. */
struct ColumnCell {
  const Column *column; // null where not loaded
  int32_t lx;
  int32_t lz;
};

/** @param px, pz Chunk-local column coords; may reach into neighbor columns (-N..2N-1). */
ColumnCell columnCellAt(const Neighborhood &nb, int32_t px, int32_t pz) {
  const int32_t dx = floorDiv(px, N); // dx, dz: which neighbor column, -1..1
  const int32_t dz = floorDiv(pz, N);
  return {nb.columns[dz + 1][dx + 1], px - dx * N, pz - dz * N};
}

/** Height standing in for an unloaded column: the center's nearest border height, as a plain heightmap. */
int32_t unloadedHeight(const Neighborhood &nb, int32_t px, int32_t pz) {
  return nb.center().borderHeight(std::clamp(px, -1, N), std::clamp(pz, -1, N));
}

// Opaque bits of one column in three stacked chunks: chunkY - 1, chunkY and chunkY + 1.
struct ChunkStack {
  uint32_t below;
  uint32_t self;
  uint32_t above;
};

/** ChunkStack of a plain heightmap column (an unloaded neighbor). */
ChunkStack opaqueStack(int32_t height, int32_t chunkY) {
  return {Column::heightMask(height, chunkY - 1), Column::heightMask(height, chunkY),
          Column::heightMask(height, chunkY + 1)};
}

/** Window bits at or above `bit`, clamped to the region. */
uint64_t bitsFrom(int32_t bit) {
  if (bit <= 0) {
    return kRegionBits;
  }
  return bit >= W ? 0u : kRegionBits & (~uint64_t{0} << bit);
}

/** Opaque window bits of one region column: the top kHalo cells below, the chunk, the bottom kHalo cells above. */
uint64_t windowBits(ChunkStack stack) {
  constexpr uint32_t aboveMask = (1u << (W - kHalo - N)) - 1u;
  return (static_cast<uint64_t>(stack.below) >> (N - kHalo)) | (static_cast<uint64_t>(stack.self) << kHalo) |
         (static_cast<uint64_t>(stack.above & aboveMask) << (kHalo + N));
}

/** Padded core bits of one column (PaddedOpaque layout): bit y + 1 = chunk-local y, -1..32. */
uint64_t paddedBits(ChunkStack stack) {
  return static_cast<uint64_t>(stack.below >> 31u) | (static_cast<uint64_t>(stack.self) << 1u) |
         (static_cast<uint64_t>(stack.above & 1u) << 33u);
}

constexpr size_t regionIndex(int32_t px, int32_t pz) { return static_cast<size_t>((pz + kHalo) * W + (px + kHalo)); }

// Window bits per region column, index regionIndex(px, pz) for chunk-local px, pz in -kHalo .. N + kHalo - 1.
using RegionBits = std::array<uint64_t, W * W>;

struct Region {
  RegionBits transparent;
  RegionBits seed;
};

// Bit-sliced level counters over the padded core: bit k of a cell's count is plane k (ChunkLight::planes layout, but
// still in window bits).
using LevelCounter = std::array<std::array<uint64_t, kPad * kPad>, kLightBits>;

/**
 * Fill one region column's transparent and seed (open sky) bits.
 *
 * @param px, pz Chunk-local column coords, -kHalo .. N + kHalo - 1 (may reach into neighbor columns).
 */
void loadColumn(const Neighborhood &nb, int32_t chunkY, int32_t px, int32_t pz, Region &region) {
  const ColumnCell cell = columnCellAt(nb, px, pz);
  uint64_t opaque;
  int32_t skyTop; // world y
  if (cell.column != nullptr) {
    const Column &column = *cell.column;
    opaque = windowBits({column.solid32(cell.lx, cell.lz, chunkY - 1), column.solid32(cell.lx, cell.lz, chunkY),
                         column.solid32(cell.lx, cell.lz, chunkY + 1)});
    skyTop = cell.column->skyTop(cell.lx, cell.lz);
  } else {
    const int32_t height = unloadedHeight(nb, px, pz);
    opaque = windowBits(opaqueStack(height, chunkY));
    skyTop = height;
  }
  const size_t i = regionIndex(px, pz);
  region.transparent[i] = ~opaque & kRegionBits;
  region.seed[i] = region.transparent[i] & bitsFrom(skyTop - chunkY * N + kHalo);
}

/**
 * skyTop (world y) of chunk-local column (px, pz), reaching into neighbor columns; the center's nearest border height
 * where the neighbor isn't loaded.
 */
int32_t skyTopAt(const Neighborhood &nb, int32_t px, int32_t pz) {
  const ColumnCell cell = columnCellAt(nb, px, pz);
  if (cell.column != nullptr) {
    return cell.column->skyTop(cell.lx, cell.lz);
  }
  return unloadedHeight(nb, px, pz);
}

/**
 * Whether any column of the neighborhood has shadowed cells (Column::shadowLow / shadowHigh) within reach of the
 * chunk's padded core. Unloaded neighbors are heightmaps: never shadowed.
 */
bool shadowNearby(const Neighborhood &nb, int32_t chunkY) {
  bool near = false;
  for (const auto &row : nb.columns) {
    for (const Column *column : row) {
      near = near ||
             (column != nullptr && column->shadowLow() < chunkY * N + N + 1 && column->shadowHigh() > chunkY * N - 1);
    }
  }
  return near;
}

/** Whether any non-opaque cell of the chunk's padded core lies below its column's skyTop. */
bool coreShadowed(const Neighborhood &nb, int32_t chunkY, const PaddedOpaque &opaque) {
  const Column &center = nb.center();
  for (int32_t pz = -1; pz <= N; ++pz) {
    for (int32_t px = -1; px <= N; ++px) {
      const bool interior = px >= 0 && px < N && pz >= 0 && pz < N;
      const int32_t skyTop = interior ? center.skyTop(px, pz) : skyTopAt(nb, px, pz);
      const int32_t skyBit = skyTop - chunkY * N + 1; // padded bit of the first sky cell
      if (skyBit <= 0) {
        continue;
      }
      const uint64_t belowSky = skyBit >= kPad ? kPadBits : (uint64_t{1} << skyBit) - 1u;
      if ((~opaque[static_cast<size_t>((pz + 1) * kPad + (px + 1))] & belowSky) != 0u) {
        return true;
      }
    }
  }
  return false;
}

/** Add 1 to the counter of every padded core cell set in `reached`: a ripple-carry add across the bit planes. */
void countReached(const RegionBits &reached, LevelCounter &counter) {
  for (int32_t pz = -1; pz <= N; ++pz) {
    for (int32_t px = -1; px <= N; ++px) {
      uint64_t carry = reached[regionIndex(px, pz)];
      const size_t c = static_cast<size_t>((pz + 1) * kPad + (px + 1));
      for (uint32_t k = 0; k < kLightBits && carry != 0u; ++k) {
        const uint64_t overflow = counter[k][c] & carry;
        counter[k][c] ^= carry;
        carry = overflow;
      }
    }
  }
}

/**
 * Grow `reached` by one step to the 6 neighbors, through transparent cells, over the columns within `margin` of the
 * padded core (the rest is no longer needed).
 *
 * @param next Scratch of the same size.
 */
void dilate(RegionBits &reached, RegionBits &next, const RegionBits &transparent, int32_t margin) {
  const int32_t low = -1 - margin;
  const int32_t high = N + margin;
  for (int32_t pz = low; pz <= high; ++pz) {
    for (int32_t px = low; px <= high; ++px) {
      const size_t i = regionIndex(px, pz);
      const uint64_t self = reached[i];
      const uint64_t grown =
          self | (self << 1u) | (self >> 1u) | reached[i - 1] | reached[i + 1] | reached[i - W] | reached[i + W];
      next[i] = grown & transparent[i];
    }
  }
  for (int32_t pz = low; pz <= high; ++pz) {
    const size_t row = regionIndex(low, pz);
    std::copy_n(next.begin() + static_cast<std::ptrdiff_t>(row), high - low + 1,
                reached.begin() + static_cast<std::ptrdiff_t>(row));
  }
}

} // namespace

void computeSkyLight(const Neighborhood &nb, int32_t chunkY, const PaddedOpaque &opaque, ChunkLight &out) {
  // Early out: if no non-opaque padded core cell lies below its column's skyTop, every face reads level 15. First per
  // column from the shadow ranges, then exactly per cell.
  out.allLit = !shadowNearby(nb, chunkY) || !coreShadowed(nb, chunkY, opaque);
  if (out.allLit) {
    return;
  }

  thread_local Region region;
  for (int32_t pz = -kHalo; pz < N + kHalo; ++pz) {
    for (int32_t px = -kHalo; px < N + kHalo; ++px) {
      loadColumn(nb, chunkY, px, pz, region);
    }
  }

  // reached[d] = cells within d steps of a seed through transparent cells. A cell's level is the number of
  // d in 0..14 it is reached at (15 - distance), accumulated in bit-sliced counters over the padded core.
  // Step d only needs cells within 14 - d of the padded core, so the dilated area shrinks every step.
  thread_local RegionBits reached;
  thread_local RegionBits next;
  thread_local LevelCounter counter;
  reached = region.seed;
  for (auto &plane : counter) {
    plane.fill(0u);
  }
  for (uint32_t step = 0; step < kMaxLight; ++step) {
    countReached(reached, counter);
    if (step + 1 == kMaxLight) {
      break;
    }
    // Cells needed after this step: within (14 - step - 1) of the padded core.
    dilate(reached, next, region.transparent, static_cast<int32_t>(kMaxLight) - 2 - static_cast<int32_t>(step));
  }

  // Window bit kCoreLow (chunk-local y = -1) becomes bit 0, i.e. bit y + 1.
  for (uint32_t k = 0; k < kLightBits; ++k) {
    for (size_t c = 0; c < static_cast<size_t>(kPad * kPad); ++c) {
      out.planes[k][c] = (counter[k][c] >> kCoreLow) & kPadBits;
    }
  }
}

uint32_t skyLightAt(const Neighborhood &nb, int32_t lx, int32_t y, int32_t lz) {
  const int32_t chunkY = floorDiv(y, N);
  thread_local PaddedOpaque opaque;
  for (int32_t pz = -1; pz <= N; ++pz) {
    for (int32_t px = -1; px <= N; ++px) {
      const ColumnCell cell = columnCellAt(nb, px, pz);
      ChunkStack stack;
      if (cell.column != nullptr) {
        const Column &column = *cell.column;
        stack = {column.solid32(cell.lx, cell.lz, chunkY - 1), column.solid32(cell.lx, cell.lz, chunkY),
                 column.solid32(cell.lx, cell.lz, chunkY + 1)};
      } else {
        stack = opaqueStack(unloadedHeight(nb, px, pz), chunkY);
      }
      opaque[static_cast<size_t>((pz + 1) * kPad + (px + 1))] = paddedBits(stack); // as the mesher's buildMasks
    }
  }
  thread_local ChunkLight light;
  computeSkyLight(nb, chunkY, opaque, light);
  return light.level(lx, y - chunkY * N, lz);
}

} // namespace cpuworld
