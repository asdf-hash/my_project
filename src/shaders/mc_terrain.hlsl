// =============================================================================
// mc_terrain.hlsl - Minecraft Java 26.3 overworld terrain, evaluated as a heightmap (the "Minecraft" world type).
//
// This is Minecraft's real noise router, not an approximation:
//   * ImprovedNoise / NormalNoise with Minecraft's own seeding (Xoroshiro128++ + MD5 octave hashing, mc_seed.cpp),
//     so a seed gives the real game's continent / mountain / river layout.
//   * continentalness / erosion / ridges ("weirdness") sampled on the 4-block grid with the `offset` domain warp,
//     folded into peaks-and-valleys exactly as vanilla does.
//   * the vanilla offset / factor / jaggedness cubic splines (mc_splines.hlsl, generated from the game's own JSON),
//     depth gradient, jagged-peak noise, and the final_density top/bottom slides.
//   * surface = where the final density crosses zero, using the same 4x8x4 cell trilinear interpolation the game
//     uses when it fills a chunk.
//
// NOT included (a heightmap cannot represent them): the 3D "base_3d_noise" cheese term (lumpiness / overhangs),
// caves, aquifers, structures. Floats instead of vanilla's doubles: far from the origin the jagged peaks drift.
//
// World scaling: vanilla 1:1, shifted down by 63 so sea level = y 0. Output range: -127 (vanilla y -64) .. +193
// (vanilla y 256). mcTerrainHeight() returns an INTEGER-valued height (exclusive top of the solid column).
//
// Shared verbatim by the GPU (chunk_compute_mc.slang) and the CPU (mc_terrain_cpu.cpp), like vegetation_shared.hlsl.
// The includer defines the per-seed table accessors:
//   MC_PERM_WORD(i)  permutation word i (4 bytes, little endian; 64 words per table, 2 tables per octave record)
//   MC_OFFSET(i)     sampler offset i (xo, yo, zo per table)
// Data files (regenerate with `python3 tools/gen_mc_terrain.py`): mc_noise_layout.hlsl, mc_splines.hlsl.
// =============================================================================
#pragma once

#ifdef __cplusplus
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace mcterrain {
using uint = std::uint32_t;
using std::abs;
using std::ceil;
using std::clamp;
using std::floor;
using std::max;
#define MC_UNROLL
#define MC_LOOP
#define MC_OUT(type) type &
#define MC_NOINLINE
#else
#define MC_OUT(type) out type
// Kept as calls / loops on the GPU: the driver inlines every call site anyway, and unrolled octaves and corners (each
// with the whole spline tree) made meshColumns take minutes to compile.
#define MC_NOINLINE [noinline]
#define MC_LOOP [loop]
#endif

#include "mc_noise_layout.hlsl"
#include "mc_splines.hlsl"

#ifndef MC_UNROLL
#define MC_UNROLL [unroll]
#endif

// ---------------------------------------------------------------------------------------------
// ImprovedNoise (Ken Perlin's improved noise, Minecraft's gradient set)
// ---------------------------------------------------------------------------------------------
static const float MC_GRAD_X[16] = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f,
                                     0.0f, 0.0f,  0.0f, 0.0f,  1.0f, 0.0f,  -1.0f, 0.0f };
static const float MC_GRAD_Y[16] = { 1.0f, 1.0f,  -1.0f, -1.0f, 0.0f, 0.0f,  0.0f, 0.0f,
                                     1.0f, -1.0f, 1.0f,  -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const float MC_GRAD_Z[16] = { 0.0f, 0.0f, 0.0f,  0.0f,  1.0f, 1.0f, -1.0f, -1.0f,
                                     1.0f, 1.0f, -1.0f, -1.0f, 0.0f, 1.0f, 0.0f,  -1.0f };

// p[i & 255] of permutation table `table` (bytes packed 4 per uint)
uint mcPerm(uint table, uint i) {
  i &= 255u;
  return (MC_PERM_WORD(table * 64u + (i >> 2u)) >> ((i & 3u) << 3u)) & 255u;
}

float mcGradDot(uint h, float x, float y, float z) {
  h &= 15u;
  return MC_GRAD_X[h] * x + MC_GRAD_Y[h] * y + MC_GRAD_Z[h] * z;
}

float mcFade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
float mcLerp(float t, float a, float b) { return a + t * (b - a); }

// `table` selects the permutation table AND the xo/yo/zo offsets (same index).
float mcImprovedNoise(uint table, float px, float py, float pz) {
  const float dx = px + MC_OFFSET(table * 3u + 0u);
  const float dy = py + MC_OFFSET(table * 3u + 1u);
  const float dz = pz + MC_OFFSET(table * 3u + 2u);
  const float flx = floor(dx);
  const float fly = floor(dy);
  const float flz = floor(dz);
  const float rx = dx - flx;
  const float ry = dy - fly;
  const float rz = dz - flz;
  const uint xi = uint(int(flx));
  const uint yi = uint(int(fly));
  const uint zi = uint(int(flz));

  const uint a = mcPerm(table, xi);
  const uint b = mcPerm(table, xi + 1u);
  const uint aa = mcPerm(table, a + yi);
  const uint ab = mcPerm(table, a + yi + 1u);
  const uint ba = mcPerm(table, b + yi);
  const uint bb = mcPerm(table, b + yi + 1u);

  const float g000 = mcGradDot(mcPerm(table, aa + zi), rx, ry, rz);
  const float g100 = mcGradDot(mcPerm(table, ba + zi), rx - 1.0f, ry, rz);
  const float g010 = mcGradDot(mcPerm(table, ab + zi), rx, ry - 1.0f, rz);
  const float g110 = mcGradDot(mcPerm(table, bb + zi), rx - 1.0f, ry - 1.0f, rz);
  const float g001 = mcGradDot(mcPerm(table, aa + zi + 1u), rx, ry, rz - 1.0f);
  const float g101 = mcGradDot(mcPerm(table, ba + zi + 1u), rx - 1.0f, ry, rz - 1.0f);
  const float g011 = mcGradDot(mcPerm(table, ab + zi + 1u), rx, ry - 1.0f, rz - 1.0f);
  const float g111 = mcGradDot(mcPerm(table, bb + zi + 1u), rx - 1.0f, ry - 1.0f, rz - 1.0f);

  const float sx = mcFade(rx);
  const float sy = mcFade(ry);
  const float sz = mcFade(rz);
  const float x00 = mcLerp(sx, g000, g100);
  const float x10 = mcLerp(sx, g010, g110);
  const float x01 = mcLerp(sx, g001, g101);
  const float x11 = mcLerp(sx, g011, g111);
  return mcLerp(sz, mcLerp(sy, x00, x10), mcLerp(sy, x01, x11));
}

// ---------------------------------------------------------------------------------------------
// NormalNoise: two octave stacks, the second sampled at x1.0181268882175227. The per-octave weight
// already contains Minecraft's amplitude normalisation (26.3 `normalize: true`, == pre-26.3 values).
// ---------------------------------------------------------------------------------------------
MC_NOINLINE float mcNormalNoise(uint noiseId, float px, float py, float pz) {
  const uint first = MC_NOISE_FIRST_OCTAVE[noiseId];
  const uint count = MC_NOISE_OCTAVE_COUNT[noiseId];
  const float qx = px * MC_INPUT_FACTOR;
  const float qy = py * MC_INPUT_FACTOR;
  const float qz = pz * MC_INPUT_FACTOR;
  float sum = 0.0f;
  MC_LOOP for (uint i = 0u; i < count; ++i) {
    const uint o = first + i;
    const float f = MC_OCTAVE_FREQ[o];
    const float s = mcImprovedNoise(2u * o, px * f, py * f, pz * f) +
                    mcImprovedNoise(2u * o + 1u, qx * f, qy * f, qz * f);
    sum += MC_OCTAVE_WEIGHT[o] * s;
  }
  return sum;
}

// ---------------------------------------------------------------------------------------------
// One noise-cell corner column: everything the density needs that does not depend on Y.
// Vanilla evaluates these at x,z multiples of 4 (the cell corners / "quart" grid).
// ---------------------------------------------------------------------------------------------
struct McColumn {
  float offset; // overworld/offset (= -0.50375 + spline)
  float factor; // overworld/factor
  float jag;    // jaggedness * half_negative(jagged noise)
};

MC_NOINLINE McColumn mcColumnAt(int cellX, int cellZ) {
  // quart coordinates: block / 4 == block * xz_scale(0.25), exactly
  const float qx = float(cellX);
  const float qz = float(cellZ);

  // shift_x = shift_a(offset) = 4 * noise(x, 0, z);   shift_z = shift_b(offset) = 4 * noise(z, x, 0)
  const float shiftX = mcNormalNoise(MC_NOISE_OFFSET, qx, 0.0f, qz) * 4.0f;
  const float shiftZ = mcNormalNoise(MC_NOISE_OFFSET, qz, qx, 0.0f) * 4.0f;
  const float wx = qx + shiftX;
  const float wz = qz + shiftZ;

  McSplineIn si;
  si.continents = mcNormalNoise(MC_NOISE_CONTINENTALNESS, wx, 0.0f, wz);
  si.erosion = mcNormalNoise(MC_NOISE_EROSION, wx, 0.0f, wz);
  si.ridges = mcNormalNoise(MC_NOISE_RIDGE, wx, 0.0f, wz);
  si.ridgesFolded = (abs(abs(si.ridges) - 0.6666667f) - 0.33333334f) * -3.0f; // peaks & valleys

  McColumn c;
  c.offset = MC_OFFSET_BASE + mcSplineOffset(si);
  c.factor = mcSplineFactor(si);
  c.jag = 0.0f;
  const float jaggedness = mcSplineJaggedness(si);
  if (jaggedness != 0.0f) { // only high peaks pay for the 32 extra octaves
    const float j = mcNormalNoise(MC_NOISE_JAGGED, float(cellX * 4) * MC_JAGGED_XZ_SCALE, 0.0f,
                                  float(cellZ * 4) * MC_JAGGED_XZ_SCALE);
    c.jag = jaggedness * (j > 0.0f ? j : j * 0.5f); // half_negative
  }
  return c;
}

float mcSaturate(float v) { return clamp(v, 0.0f, 1.0f); }

// final_density of a corner column at height y, minus the parts a heightmap cannot use:
//   slide( 4 * quarter_negative((depth(y) + jag) * factor) )     [+ base_3d_noise, omitted]
float mcColumnDensity(McColumn c, float y) {
  const float g =
      MC_DEPTH_V0 + mcSaturate((y - MC_DEPTH_Y0) / (MC_DEPTH_Y1 - MC_DEPTH_Y0)) * (MC_DEPTH_V1 - MC_DEPTH_V0);
  float d = ((g + c.offset) + c.jag) * c.factor;
  d = (d > 0.0f ? d : d * 0.25f) * 4.0f;

  const float aTop = mcSaturate(1.0f - (y - MC_SLIDE_TOP_Y0) / (MC_SLIDE_TOP_Y1 - MC_SLIDE_TOP_Y0));
  d = MC_SLIDE_TOP_DENSITY + aTop * (d - MC_SLIDE_TOP_DENSITY);
  const float aBottom = mcSaturate((y - MC_SLIDE_BOTTOM_Y0) / (MC_SLIDE_BOTTOM_Y1 - MC_SLIDE_BOTTOM_Y0));
  return MC_SLIDE_BOTTOM_DENSITY + aBottom * (d - MC_SLIDE_BOTTOM_DENSITY);
}

// The four corner columns around a block column, with their bilinear weights.
struct McCell {
  McColumn col[4]; // (x0,z0) (x1,z0) (x0,z1) (x1,z1)
  float w[4];
};

float mcCellDensity(McCell cell, float y) {
  float d = 0.0f;
  MC_UNROLL for (uint i = 0u; i < 4u; ++i) {
    if (cell.w[i] > 0.0f) {
      d += cell.w[i] * mcColumnDensity(cell.col[i], y);
    }
  }
  return d;
}

// ---------------------------------------------------------------------------------------------
// Surface of a block column: its noise cell's corner columns, then a bisection of the interpolated density.
// Positions on the 4-block grid cost one corner instead of four.
// ---------------------------------------------------------------------------------------------
/**
 * The noise cell of a block column and its four bilinear weights. The corner columns are left to the caller
 * (mcSurfaceY evaluates them; the CPU caches them across columns): corner i is (cellX + (i & 1), cellZ + (i >> 1)),
 * needed only where w[i] > 0 (others must be zero).
 *
 * @param vx, vz Minecraft-space block coordinates.
 */
McCell mcCellWeights(float vx, float vz, MC_OUT(int) cellX, MC_OUT(int) cellZ) {
  const float qx = vx * 0.25f;
  const float qz = vz * 0.25f;
  const float flx = floor(qx);
  const float flz = floor(qz);
  cellX = int(flx);
  cellZ = int(flz);
  const float fx = qx - flx; // position inside the cell, as vanilla's interpolator sees it
  const float fz = qz - flz;

  McCell cell;
  cell.w[0] = (1.0f - fx) * (1.0f - fz);
  cell.w[1] = fx * (1.0f - fz);
  cell.w[2] = (1.0f - fx) * fz;
  cell.w[3] = fx * fz;
  MC_UNROLL for (uint i = 0u; i < 4u; ++i) {
    cell.col[i].offset = 0.0f;
    cell.col[i].factor = 0.0f;
    cell.col[i].jag = 0.0f;
  }
  return cell;
}

/** Continuous Minecraft-space surface Y of a cell from mcCellWeights with its corner columns filled in. */
MC_NOINLINE float mcSurfaceYOfCell(McCell cell) {
  // Density is sampled on vanilla's 8-block vertical lattice (y = -64 + 8k) and linearly interpolated
  // between levels. It is positive at the world bottom (0.1171875) and negative from y = 256 up
  // (-0.078125) and non-increasing in between, so the surface is found by bisection over levels.
  const uint topLevel = uint((MC_SLIDE_TOP_Y1 - MC_MIN_Y) * 0.125f);
  uint lo = 0u;
  uint hi = topLevel;
  while (hi - lo > 1u) {
    const uint mid = (lo + hi) >> 1u;
    if (mcCellDensity(cell, MC_MIN_Y + 8.0f * float(mid)) > 0.0f) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const float yLo = MC_MIN_Y + 8.0f * float(lo);
  const float dLo = mcCellDensity(cell, yLo);
  const float dHi = mcCellDensity(cell, yLo + 8.0f);
  return yLo + 8.0f * dLo / max(dLo - dHi, 1e-9f);
}

/**
 * Continuous Minecraft-space surface Y of a block column (blocks with y < result are solid).
 *
 * @param vx, vz Minecraft-space block coordinates.
 */
float mcSurfaceY(float vx, float vz) {
  int cellX;
  int cellZ;
  McCell cell = mcCellWeights(vx, vz, cellX, cellZ);
  MC_LOOP for (uint i = 0u; i < 4u; ++i) {
    if (cell.w[i] > 0.0f) {
      cell.col[i] = mcColumnAt(cellX + int(i & 1u), cellZ + int(i >> 1u));
    }
  }
  return mcSurfaceYOfCell(cell);
}

// ---------------------------------------------------------------------------------------------
// ENGINE ENTRY POINTS
// ---------------------------------------------------------------------------------------------
/** Exclusive top of the solid column at a world column, in engine coordinates (sea level = 0); integer-valued. */
MC_NOINLINE float mcTerrainHeight(int worldX, int worldZ) {
  return ceil(mcSurfaceY(float(worldX), float(worldZ)) - MC_SEA_LEVEL);
}

/**
 * mcTerrainHeight plus its slope by central differences (blocks per block), for the tree slope test.
 *
 * @param gradX Receives d height / dx (likewise gradZ).
 */
float mcTerrainHeightGrad(int worldX, int worldZ, MC_OUT(float) gradX, MC_OUT(float) gradZ) {
  // One looped call site, not five: see MC_LOOP.
  float h[5]; // centre, -x, +x, -z, +z
  MC_LOOP for (int i = 0; i < 5; ++i) {
    const int dx = i == 1 ? -1 : (i == 2 ? 1 : 0);
    const int dz = i == 3 ? -1 : (i == 4 ? 1 : 0);
    h[i] = mcTerrainHeight(worldX + dx, worldZ + dz);
  }
  gradX = (h[2] - h[1]) * 0.5f;
  gradZ = (h[4] - h[3]) * 0.5f;
  return h[0];
}

#ifdef __cplusplus
} // namespace mcterrain
#endif
#undef MC_OUT
#undef MC_NOINLINE
#undef MC_LOOP
#undef MC_UNROLL
