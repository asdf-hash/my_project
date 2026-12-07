// Structs and vector constants the shaders and the C++ side share, defined once. Slang compiles this file in the
// shaders; C++ includes it as "shaders/gpu_shared.hlsl", where the HLSL vector types map to glm and everything is in
// namespace gpu. vulkan_engine.hpp static_asserts the C++ offsets the shaders' layouts imply.
#pragma once

#include "gpu_constants.hlsl"

#ifdef __cplusplus
#include <glm/glm.hpp>
namespace gpu {
using float2 = glm::vec2;
using float3 = glm::vec<3, float, glm::packed_highp>; // std430 layout: 12 bytes, unlike the aligned default vec3
using float4 = glm::vec4;
using float4x4 = glm::mat4;
using uint2 = glm::uvec2;
using uint4 = glm::uvec4;
using int3 = glm::vec<3, int, glm::packed_highp>;
using int4 = glm::ivec4;
#define GPU_CONST inline constexpr
// glm types are not constexpr with GLM's SIMD enabled (GLM_FORCE_INTRINSICS, xmake.lua).
#define GPU_CONST_VECTOR inline const
// std140 aligns float4 members to 16 bytes (glm's aligned vec4 already is; kept for explicitness).
#define GPU_ALIGN16 alignas(16)
// Vertex input location and semantic of an instance attribute (HLSL only).
#define GPU_ATTRIBUTE(slot, name)
#define GPU_LOCATION(slot)
#else
#define GPU_CONST static const
#define GPU_CONST_VECTOR static const
#define GPU_ALIGN16
#define GPU_ATTRIBUTE(slot, name) : name
#define GPU_LOCATION(slot) [[vk::location(slot)]]
#endif

// Water fog color: the ocean tint in blocks.txt and the underwater clear color.
GPU_CONST_VECTOR float3 WATER_FOG_COLOR = float3(0.06f, 0.18f, 0.34f);
// Sky color: the clear color above water and the fog color in the air.
GPU_CONST_VECTOR float3 SKY_COLOR = float3(0.55f, 0.72f, 0.9f);

// The scene uniform buffer (binding 1 of the scene descriptor set): slang.slang, task.slang, outline.slang and
// item_entity.slang.
//
// Camera-relative rendering: everything drawn is positioned relative to renderOrigin, an integer block next to the
// camera, so vertex positions stay small floats however far the player travels (a float of ~40000 only resolves
// ~0.004 blocks, enough to crack the seams between quads). Integer world coordinates are offset by renderOrigin as
// integers, then converted. mvp, previousMvp and cameraPosition are in that relative space; the cull* members stay in
// world space (culling is conservative and tolerates the rounding).
struct GPU_ALIGN16 SceneUniforms {
  float4x4 mvp;
  float4x4 previousMvp;
  float2 renderSize;
  uint contourMode; // 1: elevation view (H): height color ramp, 4-block bands, lines every 16 blocks
  float farTintStart; // camera distance where far_tint starts fading in (the LOD 2 distance); full at 4x it
  float lodAoLighteningPerLevel;
  float nearPlane; // projection planes (reverse-Z: depth 1 at near, 0 at far), for view depth from the depth buffer
  float farPlane;
  GPU_ALIGN16 float4 cameraPosition; // xyz: eye relative to renderOrigin; w: time in seconds (wraps every 3600 s)
  float4 viewRayScale; // xy: view-space ray per NDC unit (1 / proj[0][0], 1 / proj[1][1]); z: 1 when underwater;
                       // w: border fog end (camera distance where the air fog is opaque, inside the clipmap edge)
  float4 hzbParams;    // xy: Hi-Z mip 0 size, z: mip count, w: 1 when the Hi-Z holds last frame's depth
  float4x4 cullMvp;           // task-shader frustum test: mvp, or the frozen one while LOD freeze (G) is on
  float4 cullCameraPosition;  // run / quad facing tests: camera, or the frozen eye
  float4x4 cullPreviousMvp;   // Hi-Z test: the matrices the Hi-Z was built with (frozen with it under G)
  float4 layerHeights;        // xyz: the world type's layer tops (worldgen::Layers::heights), for smooth mode
  float4 layerDither;         // xyz: their per-column dither, blocks (worldgen::Layers::dither)
  int4 renderOrigin;          // xyz: world block that drawn positions are relative to (y is 0: heights stay world)
};

// Push constants of chunk_compute.slang's dispatches.
struct ChunkComputeParams {
  uint horizontalChunkCount; // entries in ColumnList (new columns this remesh)
  uint retireCount;          // entries in RetireList (column slots that left)
  uint workPoolCapacity;     // work slots in FreeWorkSlots / Clusters (initWorkPool)
  uint oceanBlock;           // block ID of the ocean surface quads
  // Block ID per height layer, from world::kTerrainLayerBlocks (one more entry than the transition heights), and the
  // block used below a column's top block (world::kTerrainLayerFillerBlocks).
  uint4 layerBlocks;
  uint4 layerFillerBlocks;
  uint4 layerDeepBlocks;  // world::kTerrainLayerDeepBlocks, deeper than FILLER_DEPTH below the top
  // Dispatches with more items than the Z group limit (65535) run in batches; the item is groupID.z + zBase.
  uint zBase;
  uint logBlock;    // world::kTreeLogBlock
  uint leavesBlock; // world::kTreeLeavesBlock
  uint overrideMask; // OverrideIndex capacity - 1 (a power of two); 0: no edited voxels anywhere
  uint worldSalt;    // vegetation::gWorldSalt: XORed into every hashCell seed
};

// One record per meshColumns group (8x8 columns of one chunk), CLUSTERS_PER_CHUNK per chunk. The group's quads are
// six contiguous runs by direction: +Y, -X, +X, -Z, +Z, -Y.
struct QuadCluster {
  uint base;     // first quad (CPU meshes: relative to ChunkMesh::quads until the renderer rebases it)
  uint counts01; // +Y | -X << 16
  uint counts23; // +X | -Z << 16
  uint counts45; // +Z | -Y << 16
  float4 boundsMin;
  float4 boundsMax; // w: CLUSTER_HAS_CUTOUT when it may hold non-opaque quads (else 0)
};
GPU_CONST uint RUNS_PER_CLUSTER = 6u;
GPU_CONST float CLUSTER_HAS_CUTOUT = 1.0f;

// Per (block, face) data from blocks.txt, indexed blockId * 6 + normalIndex.
struct BlockFace {
  uint texture;
  uint lodTexture;
  uint flags;     // BLOCK_FACE_* bits
  uint animation; // frames of texture (bits 0-7) and lodTexture (8-15), ms per frame (16-31); frame k is at slot + k
  float4 lodTint;
  float4 tint;    // every LOD (blocks.txt `tint`)
  float4 farTint; // faded in with distance (blocks.txt `far_tint`), see farTintStart
};

// Push constant of the scene pipelines (geometry_shared.hlsl drawParams): which cluster set the task shader walks
// (GPU-meshed clipmap or CPU-meshed near chunks), and the debug view's tint.
struct GeometryPushConstants {
  uint clusterCount;
  uint debugTint;   // DEBUG_TINT_*
  uint pass;        // GEOMETRY_PASS_*
  uint clusterBase; // mesh path: first cluster of this draw (CPU frustum culling draws runs of visible chunk slots)
  int3 smoothOrigin; // smooth path: world block origin of the drawn chunk
  uint padding;
  // Smooth LOD terrain (smoothLodFragMain): block ID per height layer, as ChunkComputeParams.
  uint4 layerBlocks;
  uint4 layerFillerBlocks;
  uint4 layerDeepBlocks;
};

// Push constants of taa.slang.
struct TaaParams {
  float2 inverseRenderSize;
  uint historyValid; // TAA_FLAG_*: bit 0: history usable; bit 1: TAA enabled (TAA_ENABLED)
  float depthRejectionThreshold;
};

// Push constants of hzb.slang.
struct HzbParams {
  uint2 mip0Size;
  uint2 depthSize;
  uint mipCount;
  // Reverse-Z depth of HZB_IGNORE_NEAR_DISTANCE: nearer samples store the far plane (0), so geometry right in front
  // of the camera, which disoccludes fast, never culls anything.
  float ignoreNearerDepth;
};

// Push constants of overlay.slang (gui.slang reads its first member through the same layout).
struct OverlayParams {
  float2 screenSize;
  float scale;                   // screen pixels per font pixel
  uint columns;                  // longest line; shorter lines are left-padded with spaces by the renderer
  uint text[OVERLAY_TEXT_WORDS]; // OVERLAY_LINES x OVERLAY_COLUMNS glyph indices, one byte each
};

// Push constants of outline.slang.
struct OutlineParams {
  float4 boxMin; // xyz: world-space box corner; w: line width in pixels (cracks: bindless texture slot)
  float4 boxMax; // xyz: opposite corner
};

// One dropped-item cube (item_entity.slang; instance-rate vertex attributes).
struct ItemInstance {
  GPU_LOCATION(0) float4 center GPU_ATTRIBUTE(0, CENTER);             // xyz: cube center (world), w: edge length
  GPU_LOCATION(1) float4 previousCenter GPU_ATTRIBUTE(1, PREVIOUS);   // xyz: last frame's center
  GPU_LOCATION(2) float4 rotation GPU_ATTRIBUTE(2, ROTATION);         // quaternion (x, y, z, w)
  GPU_LOCATION(3) float4 previousRotation GPU_ATTRIBUTE(3, PREVROT);  // last frame's
  GPU_LOCATION(4) uint4 faces GPU_ATTRIBUTE(4, FACES);                // top, side, bottom texture slots; tint RGBA8
  GPU_LOCATION(5) float4 extra GPU_ATTRIBUTE(5, EXTRA);               // x: skylight 0..15
};

#undef GPU_CONST
#undef GPU_ALIGN16
#undef GPU_ATTRIBUTE
#undef GPU_LOCATION
#ifdef __cplusplus
} // namespace gpu
#endif
