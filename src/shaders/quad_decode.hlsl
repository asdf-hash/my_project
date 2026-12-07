// Unpacking of one packed quad (QuadBuffer + ChunkOffsets entries written by meshColumns in chunk_compute.slang).
// Shared by the mesh shader and the vertex shader so both paths agree exactly.
#pragma once

#include "gpu_constants.hlsl"

// DecodedQuad::lighting: corner AO (2 bits each) in 0-7, corner skylight (4 bits each, same order) in 8-23.
static const uint LIGHTING_SKY_SHIFT = 8u;
// DecodedQuad::material: block id 0-9, face direction 10-12, greedy length - 1 15-19 (a full-chunk run of 32 needs
// all five bits), LOD 20-22, greedy width 23-26.
static const uint MATERIAL_NORMAL_SHIFT = 10u;
static const uint MATERIAL_LENGTH_SHIFT = 15u;
static const uint MATERIAL_LOD_SHIFT = 20u;
static const uint MATERIAL_WIDTH_SHIFT = 23u;
static const uint MATERIAL_WIDTH_MASK = 0xfu;

// Widths of the signed ChunkOffsets fields (CHUNK_OFFSET_XZ_MASK, CHUNK_OFFSET_Y_MASK).
static const uint CHUNK_OFFSET_XZ_BITS = 24u;
static const uint CHUNK_OFFSET_Y_BITS = 13u;

struct DecodedQuad {
  float3 faceOrigin;
  float3 greedyAxis;
  float3 faceV;
  float2 quadSize;
  float voxelScale;
  uint normalIndex;
  uint lighting;
  uint material;
  // Cell the quad was written at, in cells of this LOD (blocks at LOD 0); with the face's uv cell it names the block
  // a fragment belongs to, independent of how faces were merged (fragMain's texture rotation).
  int3 baseCell;
  bool frontFacing;
};

/** Sign-extend the low `bits` bits of `field` (the bits above must be zero). */
int32_t signExtend(uint field, uint bits) {
  const int32_t unusedBits = 32 - int32_t(bits);
  return (int32_t(field) << unusedBits) >> unusedBits;
}

/**
 * Unpack one quad into face geometry relative to `renderOrigin` (camera-relative rendering), lighting and material
 * bits.
 *
 * @param packed QuadBuffer entry: x = position/normal/AO/length, y = block/light/width metadata.
 * @param chunkOffsetPacked ChunkOffsets entry: signed 24/24/13-bit chunk origin x/z/y with a 3-bit LOD on top, packed
 *        by cpuworld::packChunkOffset (CPU chunks) and writeQuad in chunk_compute.slang (GPU chunks).
 * @param cameraPosition Eye relative to renderOrigin, for the front-facing test.
 * @param renderOrigin World block the geometry is placed relative to (SceneUniforms::renderOrigin).
 * @return the decoded quad.
 */
DecodedQuad decodePackedQuad(uint2 packed, uint64_t chunkOffsetPacked, float3 cameraPosition, int3 renderOrigin) {
  const int32_t chunkOffsetX = signExtend(uint(chunkOffsetPacked) & CHUNK_OFFSET_XZ_MASK, CHUNK_OFFSET_XZ_BITS);
  const int32_t chunkOffsetZ =
      signExtend(uint(chunkOffsetPacked >> CHUNK_OFFSET_Z_SHIFT) & CHUNK_OFFSET_XZ_MASK, CHUNK_OFFSET_XZ_BITS);
  const int32_t chunkY =
      signExtend(uint(chunkOffsetPacked >> CHUNK_OFFSET_Y_SHIFT) & CHUNK_OFFSET_Y_MASK, CHUNK_OFFSET_Y_BITS);
  const uint lod = uint(chunkOffsetPacked >> CHUNK_OFFSET_LOD_SHIFT);
  const float voxelScale = float(1u << lod);
  // The chunk origin relative to renderOrigin, in integers: exact, and small before it becomes a float.
  const int3 chunkOrigin = int3(chunkOffsetX, chunkY * int(CHUNK_SIZE) * int(1u << lod), chunkOffsetZ) - renderOrigin;
  const uint3 subchunkPos = (packed.x >> uint3(QUAD_X_SHIFT, QUAD_Y_SHIFT, QUAD_Z_SHIFT)) & QUAD_CELL_MASK;
  const uint normalIndex = (packed.x >> QUAD_NORMAL_SHIFT) & QUAD_NORMAL_MASK;
  const uint aoBits = (packed.x >> QUAD_AO_SHIFT) & QUAD_AO_MASK; // ambient occlusion, 2 bits per corner
  const uint metadata = packed.y;
  const uint blockType = metadata & QUAD_BLOCK_MASK;
  // Merged width - 1, across the greedy length (see writeQuad in chunk_compute.slang).
  const uint greedyWidth = ((metadata >> QUAD_WIDTH_SHIFT) & QUAD_WIDTH_MASK) + 1u;
  const uint encodedLength = (packed.x >> QUAD_LENGTH_SHIFT) & QUAD_LENGTH_MASK;
  const uint greedyLength = encodedLength + 1u;
  const uint faceAxis = normalIndex >> 1u;
  const uint faceSign = normalIndex & 1u;
  const bool xFacing = faceAxis == 0u;

  const float3 blockPos = float3(subchunkPos) * voxelScale + float3(chunkOrigin);
  const float positiveFace = float(1u - faceSign);
  const float3 faceOrigin =
      blockPos + float3(faceAxis == 0u ? positiveFace * voxelScale : 0.0f,
                        faceAxis == 1u ? positiveFace * voxelScale : 0.0f,
                        faceAxis == 2u ? positiveFace * voxelScale : (normalIndex == 2u ? voxelScale : 0.0f));
  const float3 faceV = float3(0.0f, faceAxis != 1u ? 1.0f : 0.0f, faceAxis == 1u ? float(int(faceSign) * 2 - 1) : 0.0f);

  // The face plane sits at faceOrigin[faceAxis]; normals with faceSign 0 point toward +axis.
  const float cameraToPlane = cameraPosition[faceAxis] - faceOrigin[faceAxis];

  DecodedQuad quad;
  quad.faceOrigin = faceOrigin;
  quad.greedyAxis = xFacing ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
  quad.faceV = faceV;
  // Top faces: length along the greedy axis, width along faceV. Side faces: width along the greedy (horizontal)
  // axis, length up the face.
  quad.quadSize = faceAxis == 1u ? float2(float(greedyLength), float(greedyWidth))
                                 : float2(float(greedyWidth), float(greedyLength));
  quad.voxelScale = voxelScale;
  quad.normalIndex = normalIndex;
  quad.lighting = aoBits | (((metadata >> QUAD_LIGHT_SHIFT) & QUAD_LIGHT_MASK) << LIGHTING_SKY_SHIFT);
  // Chunk origins are multiples of 32 cells, so the shifts are exact (and floor for negative coordinates).
  quad.baseCell =
      int3(subchunkPos) + int3(chunkOffsetX >> int(lod), chunkY * int(CHUNK_SIZE), chunkOffsetZ >> int(lod));
  quad.material = blockType | (normalIndex << MATERIAL_NORMAL_SHIFT) | (encodedLength << MATERIAL_LENGTH_SHIFT) |
                  (lod << MATERIAL_LOD_SHIFT) | (greedyWidth << MATERIAL_WIDTH_SHIFT);
  quad.frontFacing = (faceSign == 0u ? cameraToPlane : -cameraToPlane) > 0.0f;
  return quad;
}

/**
 * Corner position in (greedy, faceV) quad space, in cells.
 *
 * @param corner 0 = (0,0), 1 = (1,0), 2 = (1,1), 3 = (0,1).
 * @return the corner scaled by the quad's size.
 */
float2 quadCornerCoord(DecodedQuad quad, uint corner) {
  return float2((corner == 1u || corner == 2u) ? 1.0f : 0.0f, corner >= 2u ? 1.0f : 0.0f) * quad.quadSize;
}

/** World-space position of a quad corner (same corner order as quadCornerCoord). */
float3 quadCornerWorld(DecodedQuad quad, uint corner) {
  const float2 scaled = quadCornerCoord(quad, corner) * quad.voxelScale;
  return quad.faceOrigin + quad.greedyAxis * scaled.x + quad.faceV * scaled.y;
}

/** Whether a face direction needs the opposite winding for the shared corner order (faces 0 and 5). */
bool flippedWinding(uint normalIndex) {
  return normalIndex == 0u || normalIndex == 5u;
}
