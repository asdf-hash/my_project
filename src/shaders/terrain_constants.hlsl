// Tuning constants of the terrain height field, defined once for its two implementations: terrain_noise.hlsl
// (Slang) and its bit-exact SIMD port terrain_cpu.cpp, which includes this file as "shaders/terrain_constants.hlsl",
// where everything is in namespace terrain_noise. Values and types are part of the parity contract: changing a float
// to a double or a uint to an int changes how both sides round.
#pragma once

#ifdef __cplusplus
#include <cstdint>
namespace terrain_noise {
using uint = std::uint32_t;
#define TERRAIN_CONST inline constexpr
#else
#define TERRAIN_CONST static const
#endif

// ---- Mountain ranges ----
TERRAIN_CONST float MOUNTAIN_HEIGHT = 900.0f;
TERRAIN_CONST float RANGE_WAVELENGTH = 9000.0f; // spacing of range spines
TERRAIN_CONST float RANGE_HALF_WIDTH = 0.2f; // in units of r: main belt around the spine
TERRAIN_CONST float FOOTHILL_HALF_WIDTH = 0.42f; // in units of r: lower foothills
TERRAIN_CONST float FOOTHILL_SHARE = 0.18f; // fraction of mountain height that is foothills
TERRAIN_CONST float REGION_WAVELENGTH = 16000.0f; // regions with and without ranges
TERRAIN_CONST float PEAK_WAVELENGTH = 1800.0f; // peaks and passes along a range

// ---- Land ----
// Raw elevation (0..~253) compressed into plains that level off near PLAINS_HEIGHT.
TERRAIN_CONST float PLAINS_HEIGHT = 70.0f;
TERRAIN_CONST float PLAINS_SCALE = 180.0f;

// Raw elevation shift: land covers about two thirds of the world, and the extra term lifts the coast BEACH_LIFT
// blocks (land rises PLAINS_HEIGHT / PLAINS_SCALE per unit of elevation there) so beaches sit above sea level.
TERRAIN_CONST float BEACH_LIFT = 2.0f;
TERRAIN_CONST float ELEVATION_BIAS = 35.0f + BEACH_LIFT * PLAINS_SCALE / PLAINS_HEIGHT;

// Rolling hills on land (4 Perlin octaves, like Minecraft plains scaled 2x), faded out at the shore.
TERRAIN_CONST float HILL_WAVELENGTH = 380.0f;
TERRAIN_CONST float HILL_HEIGHT = 32.0f;
TERRAIN_CONST float HILL_SHORE_FADE = 48.0f; // base height over which hills fade in above sea level

// Where the continent layer says land, the surface is smoothly floored at LAND_FLOOR, faded in over COAST_BAND units
// of continent elevation inland of the coast.
TERRAIN_CONST float LAND_FLOOR = 1.0f;
TERRAIN_CONST float LAND_FLOOR_SMOOTHING = 4.0f; // blocks over which the floor blends into the surface above it
TERRAIN_CONST float COAST_BAND = 24.0f;

// ---- Ocean floor ----
// Steps in raw elevation below sea level (ELEVATION_MAX is the noise's largest magnitude).
TERRAIN_CONST float ELEVATION_MAX = 253.0f;
TERRAIN_CONST float SHELF_EXTENT = 70.0f; // continental shelf: 0 .. -SHELF_DEPTH, leveling out at its edge
TERRAIN_CONST float SHELF_DEPTH = 30.0f;
TERRAIN_CONST float SLOPE_EXTENT = 40.0f; // continental slope: steep drop of SLOPE_DEPTH
TERRAIN_CONST float SLOPE_DEPTH = 200.0f;
TERRAIN_CONST float ABYSS_DEPTH = 40.0f; // abyssal plain: deepens by this much over the rest of the range

// ---- Continental elevation ----
// ELEVATION_LAYERS layers of binaryNoise; the first (longest) is the continent layer.
TERRAIN_CONST float ELEVATION_WAVELENGTH = 4096.0f;
TERRAIN_CONST float ELEVATION_AMPLITUDE = 153.6f;
TERRAIN_CONST uint ELEVATION_LAYERS = 5u;

// ---- Erosion ----
TERRAIN_CONST float EROSION_AMPLITUDE = 128.0f;
TERRAIN_CONST float EROSION_MAX_WAVELENGTH = 512.0f;
TERRAIN_CONST float EROSION_MIN_WAVELENGTH = 4.0f;

// ---- Noise ----
// Hash seeds of the noise layers.
TERRAIN_CONST uint SEED_ELEVATION = 0x1b873593u;
TERRAIN_CONST uint SEED_RANGES = 0xcc9e2d51u;
TERRAIN_CONST uint SEED_RANGE_REGIONS = 0x85ebca6bu;
TERRAIN_CONST uint SEED_PEAKS = 0xc2b2ae35u;
TERRAIN_CONST uint SEED_HILLS = 0xd3a2646cu;
TERRAIN_CONST uint SEED_EROSION = 0x27d4eb2fu;
TERRAIN_CONST uint SEED_EROSION_STEP = 0x165667b1u;
TERRAIN_CONST uint SEED_LAYER_STEP = 0x9e3779b9u;

TERRAIN_CONST float PERLIN_SCALE = 1.4142f; // ~sqrt(2): stretches perlinNoise to ~[-1, 1]
TERRAIN_CONST float PERLIN_DIAGONAL = 0.7071f; // components of perlinNoise's four diagonal gradients
// A hash's top 24 bits (h >> 8) as a float are exact; dividing by 2^24 maps them to [0, 1).
TERRAIN_CONST float HASH_24_RANGE = 16777216.0f;
TERRAIN_CONST float TAU = 6.28318530718f;

// ---- Deterministic polynomial transcendentals ----
// Hardware sin/cos/exp differ across GPU vendors and from the CPU. Cody-Waite split of pi/2 for sinCosPoly.
TERRAIN_CONST float PIO2_1 = 1.5703125f;
TERRAIN_CONST float PIO2_2 = 4.837512969970703125e-4f;
TERRAIN_CONST float PIO2_3 = 7.54978995489188216e-8f;
TERRAIN_CONST float TWO_OVER_PI = 0.636619772367581343f;

#undef TERRAIN_CONST
#ifdef __cplusplus
} // namespace terrain_noise
#endif
