// Constants the shaders and the C++ side must agree on, defined once. Slang compiles this file in the shaders; C++
// includes it as "shaders/gpu_constants.hlsl", where everything is in namespace gpu (world.hpp, vulkan_engine.hpp,
// cpu_mesher.cpp). Scalars and scalar arrays only, so CPU code with no GPU types can include it; the structs shared
// with shaders are in gpu_shared.hlsl.
#pragma once

#ifdef __cplusplus
#include <cstdint>
namespace gpu {
using uint = std::uint32_t;
#define GPU_CONST inline constexpr
#else
#define GPU_CONST static const
#endif

// ---- World layout ----
GPU_CONST uint CHUNK_SIZE = 32u;
// Empty cells below this height are ocean.
GPU_CONST int SEA_LEVEL = 0;
// Conservative world-space envelope of the height function (terrain_noise.hlsl, mc_terrain.hlsl).
GPU_CONST int MIN_TERRAIN_HEIGHT = -400;
GPU_CONST int MAX_TERRAIN_HEIGHT = 1100;
// Row stride of a column slot's padded height grid (HeightBuffer, SmoothHeights): CHUNK_SIZE columns plus a border
// column on each side.
GPU_CONST uint HEIGHT_GRID_STRIDE = CHUNK_SIZE + 2u;
// Most vertical chunks one clipmap column can need: LOD 0 over the whole envelope (world.hpp checks the arithmetic).
GPU_CONST uint MAX_COLUMN_CHUNKS = 48u;
// Seam border heights are floored from (height - this) on both sides, so a few ulp of CPU/GPU noise disagreement can
// only lengthen a seam wall, never open a gap.
GPU_CONST float CPU_SEAM_BIAS = 0.02f;
// ClipmapResult::neighborLods: set in an edge's byte when CPU-owned columns lie across it.
GPU_CONST uint NEIGHBOR_CPU_FLAG = 0x8u;
// Bit 9 of a block id marks a non-opaque block (drawn in the alpha cutout pass); air has it set too.
GPU_CONST uint NON_OPAQUE_BIT = 0x200u;

// ---- Material layers, per world type (worldgen::Layers) ----
// Layer tops and their per-column boundary shift in blocks (transitionDither); the beach line is not dithered.
// Default: sand to 2 (beaches), grass to 320, stone to 600, snow above.
GPU_CONST int DEFAULT_TRANSITION_HEIGHTS[3] = {2, 320, 600};
GPU_CONST float DEFAULT_TRANSITION_DITHER[3] = {0.0f, 40.0f, 40.0f};
// Minecraft (vanilla y - 63): sand to 2, grass to 67 (vanilla ~130), stone to 105 (~168), snow above.
GPU_CONST int MC_TRANSITION_HEIGHTS[3] = {2, 67, 105};
GPU_CONST float MC_TRANSITION_DITHER[3] = {0.0f, 6.0f, 6.0f};
GPU_CONST float DITHER_WAVELENGTH = 160.0f;
// Blocks of filler (dirt under grass) between a column's top block and its deep block (stone).
GPU_CONST int FILLER_DEPTH = 3;
GPU_CONST uint SEED_DITHER = 0x4cf5ad43u;
GPU_CONST uint SEED_DITHER_WHITE = 0x2545f491u;

// ---- Packed quads (QuadBuffer: two words per quad, plus a ChunkOffsets entry) ----
// Word x: chunk-local cell x / y / z (5 bits each), face direction (0..5 = +x, -x, +y, -y, +z, -z), four 2-bit corner
// AO values, greedy length - 1.
GPU_CONST uint QUAD_CELL_MASK = 0x1fu;
GPU_CONST uint QUAD_X_SHIFT = 0u;
GPU_CONST uint QUAD_Y_SHIFT = 5u;
GPU_CONST uint QUAD_Z_SHIFT = 10u;
GPU_CONST uint QUAD_NORMAL_SHIFT = 15u;
GPU_CONST uint QUAD_NORMAL_MASK = 0x7u;
GPU_CONST uint QUAD_AO_SHIFT = 18u;
GPU_CONST uint QUAD_AO_MASK = 0xffu;
GPU_CONST uint QUAD_LENGTH_SHIFT = 26u;
GPU_CONST uint QUAD_LENGTH_MASK = 0x1fu;
// Word y (metadata): block id, four 4-bit corner skylight levels, greedy width - 1, and the GPU mesher's LOD.
GPU_CONST uint QUAD_BLOCK_MASK = 0x3ffu;
GPU_CONST uint QUAD_LIGHT_SHIFT = 10u;
GPU_CONST uint QUAD_LIGHT_MASK = 0xffffu;
GPU_CONST uint QUAD_WIDTH_SHIFT = 26u;
GPU_CONST uint QUAD_WIDTH_MASK = 0x7u;
GPU_CONST uint QUAD_LOD_SHIFT = 29u;
// ChunkOffsets entry (64 bits): signed chunk origin block x (24 bits), block z (24), chunk y (13), then LOD (3).
GPU_CONST uint CHUNK_OFFSET_XZ_MASK = 0xffffffu;
GPU_CONST uint CHUNK_OFFSET_Z_SHIFT = 24u;
GPU_CONST uint CHUNK_OFFSET_Y_SHIFT = 48u;
GPU_CONST uint CHUNK_OFFSET_Y_MASK = 0x1fffu;
GPU_CONST uint CHUNK_OFFSET_LOD_SHIFT = 61u;
GPU_CONST uint MAX_QUAD_COUNT = 1u << 24u;

// ---- Clusters and draws ----
// Clipmap levels of detail (lod.hpp MAX_LOD).
GPU_CONST uint MAX_LOD_LEVELS = 8u;
// One QuadCluster per meshColumns group (8x8 columns of one chunk), 16 per chunk.
GPU_CONST uint CLUSTERS_PER_CHUNK = 16u;
// Task -> mesh hand-off: one task group covers CLUSTERS_PER_TASK clusters; a meshlet is up to QUADS_PER_MESHLET quads.
GPU_CONST uint CLUSTERS_PER_TASK = 32u;
GPU_CONST uint QUADS_PER_MESHLET = 32u;
// Smooth LOD grid (smoothLodVertMain): per side, 33 tile corners plus the skirt ring.
GPU_CONST uint LOD_GRID_SIDE = CHUNK_SIZE + 3u;
// Largest workgroup count per dispatch dimension Vulkan guarantees.
GPU_CONST uint GROUP_LIMIT = 65535u;
// GeometryPushConstants::pass.
GPU_CONST uint GEOMETRY_PASS_OPAQUE = 0u;      // opaque blocks only: no discard, so early depth testing holds
GPU_CONST uint GEOMETRY_PASS_TRANSLUCENT = 1u; // blended water: no back-face culling
GPU_CONST uint GEOMETRY_PASS_CUTOUT = 2u;      // non-opaque blocks (leaves, glass): alpha-tested with discard
// GeometryPushConstants::debugTint.
GPU_CONST uint DEBUG_TINT_OFF = 0u;
GPU_CONST uint DEBUG_TINT_LOD = 1u; // GPU-meshed: red (LOD 0) to yellow (LOD 7)
GPU_CONST uint DEBUG_TINT_CPU = 2u; // CPU-meshed: green
// GpuBlockFace::flags.
GPU_CONST uint BLOCK_FACE_RANDOM_ROTATION = 1u << 0u;
GPU_CONST uint BLOCK_FACE_HAS_LOD_TEXTURE = 1u << 1u;
GPU_CONST uint BLOCK_FACE_FLUID = 1u << 2u; // a liquid (drawn in the translucent pass)

// ---- WorkPool buffer layout (uints) ----
// Free-stack top, work slot high water, ChunkWork entries this remesh, overflow flag, then the indirect arguments
// finalizeWork writes (each 3 uints, 16-byte aligned) with the relocation counters (collectRelocations) in the gaps.
GPU_CONST uint WORK_POOL_FREE_TOP = 0u;
GPU_CONST uint WORK_POOL_HIGH_WATER = 1u;
GPU_CONST uint WORK_POOL_NEW_WORK = 2u;
GPU_CONST uint WORK_POOL_OVERFLOW = 3u;
GPU_CONST uint WORK_POOL_MESH_ARGS = 4u;    // meshColumns: (16 tiles, items folded into y / z)
GPU_CONST uint WORK_POOL_HOLES = 7u;        // free slots below the live count
GPU_CONST uint WORK_POOL_COMPACT_ARGS = 8u; // compactQuads: (16 clusters, work slots folded into y / z)
GPU_CONST uint WORK_POOL_MOVERS = 11u;      // live slots at or above the live count
GPU_CONST uint WORK_POOL_TASK_ARGS = 12u;   // drawMeshTasksIndirectEXT over the GPU clipmap's clusters
GPU_CONST uint WORK_POOL_UINTS = 16u;

// ---- chunk_compute.slang dispatch shapes ----
// generateHeights groups per column: 16 interior tiles + 3 border lines.
GPU_CONST uint HEIGHT_GROUPS = 19u;
// copyCompactedQuads: fixed group count, each 256 threads striding over the quads.
GPU_CONST uint COPY_COMPACTED_GROUPS = 1024u;

// ---- Hi-Z pyramid (hzb.slang) ----
GPU_CONST uint MAX_HZB_MIPS = 16u;
GPU_CONST uint HZB_LOW_MIPS = 5u; // mips written by hzbBuildLow

// ---- TAA (taa.slang; TaaParams::historyValid bits) ----
GPU_CONST uint TAA_FLAG_HISTORY_VALID = 1u << 0u;
GPU_CONST uint TAA_FLAG_ENABLED = 1u << 1u;

// ---- Debug text overlay (overlay.slang) ----
GPU_CONST uint OVERLAY_LINES = 4u;
GPU_CONST uint OVERLAY_COLUMNS = 28u;
GPU_CONST uint OVERLAY_TEXT_WORDS = OVERLAY_LINES * OVERLAY_COLUMNS / 4u; // one byte per glyph

// ---- GUI (gui.slang; gui::Quad::kind) ----
GPU_CONST uint GUI_KIND_SPRITE = 0u;
GPU_CONST uint GUI_KIND_FILL = 1u;
GPU_CONST uint GUI_KIND_BLOCK_ICON = 2u;

// ---- Lighting ----
// Vanilla 26.x lightmap, block light 0, sky level 0..15 at noon (sampled from its F3 + 4 debug view; brightness 50%).
GPU_CONST float SKY_LIGHTMAP[16] = {24.0f / 255.0f,  34.0f / 255.0f,  44.0f / 255.0f,  56.0f / 255.0f,
                                    67.0f / 255.0f,  80.0f / 255.0f,  94.0f / 255.0f,  108.0f / 255.0f,
                                    123.0f / 255.0f, 139.0f / 255.0f, 155.0f / 255.0f, 172.0f / 255.0f,
                                    190.0f / 255.0f, 210.0f / 255.0f, 231.0f / 255.0f, 1.0f};
// Distance through water at which its fog is opaque.
GPU_CONST float WATER_FOG_DISTANCE = 48.0f;

#undef GPU_CONST
#ifdef __cplusplus
} // namespace gpu
#endif
