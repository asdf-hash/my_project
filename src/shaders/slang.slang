// Terrain geometry and shading: mesh path (meshMain, culled by taskMain in task.slang), smooth terrain
// (smoothVertMain / smoothFragMain), and the opaque / cutout / water fragment shaders. BlockFace: gpu_shared.hlsl.
#include "geometry_shared.hlsl"
#include "quad_decode.hlsl"
#include "shading_shared.hlsl"

[[vk::binding(0, 0)]]
StructuredBuffer<uint2> QuadBuffer;
[[vk::binding(3, 0)]]
StructuredBuffer<uint64_t> ChunkOffsets;
[[vk::binding(5, 0)]]
StructuredBuffer<BlockFace> BlockFaces;

struct MeshVertex {
  float4 pos : SV_Position;
  float4 previousClip : TEXCOORD3;
  float2 uv : TEXCOORD0;
  nointerpolation uint lighting : TEXCOORD1;
  nointerpolation uint material : TEXCOORD2;
  // Clip w; affine in world space, so interpolation is exact. fragMain turns it into the camera distance for fog.
  float viewDepth : TEXCOORD4;
  nointerpolation int3 baseCell : TEXCOORD5; // DecodedQuad::baseCell
  float worldY : TEXCOORD6;                  // elevation view (H)
};

[[vk::binding(2, 0)]]
SamplerState sampler;
[[vk::binding(11, 0)]]
Texture2D textures[];

// Display-space brightness by occlusion level, fully lit last (Minecraft's: 0.2 per occluding sample, 4 samples).
static const float AO_BRIGHTNESS[4] = { 0.4f, 0.6f, 0.8f, 1.0f };
// Face shade by direction, as vanilla: top, bottom, east / west (x), north / south (z).
static const float FACE_SHADE_TOP = 1.0f;
static const float FACE_SHADE_BOTTOM = 0.5f;
static const float FACE_SHADE_X = 0.6f;
static const float FACE_SHADE_Z = 0.8f;
// Block textures are sampled half a mip sharper than the hardware would pick (gradients scaled by 2^-bias).
static const float TEXTURE_MIP_SHARPENING_BIAS = 0.5f;
// Texels with less alpha are discarded by the cutout passes.
static const float CUTOUT_ALPHA_THRESHOLD = 0.5f;
// DecodedQuad::material LOD field width (quad_decode.hlsl MATERIAL_LOD_SHIFT).
static const uint MATERIAL_LOD_MASK = 0x7u;

/**
 * Rotates a texture coordinate in the unit square.
 *
 * @param rotation Quarter turns, 0-3.
 */
float2 rotateUv(float2 uv, uint rotation) {
  if (rotation == 1u) {
    return float2(uv.y, 1.0 - uv.x);
  }
  if (rotation == 2u) {
    return 1.0 - uv;
  }
  if (rotation == 3u) {
    return float2(1.0 - uv.y, uv.x);
  }
  return uv;
}

/** Rotates a uv derivative to match rotateUv(uv, rotation). */
float2 rotateUvGradient(float2 gradient, uint rotation) {
  if (rotation == 1u) {
    return float2(gradient.y, -gradient.x);
  }
  if (rotation == 2u) {
    return -gradient;
  }
  if (rotation == 3u) {
    return float2(-gradient.y, gradient.x);
  }
  return gradient;
}

/**
 * Random quarter-turn texture rotation of one block face, hashed from integer coordinates so remeshing never changes
 * it.
 *
 * @param cell Integer coordinates of the textured cell.
 * @param faceKey Face direction (and anything else that should decorrelate the rotation).
 * @return quarter turns, 0-3.
 */
uint cellRotation(int3 cell, uint faceKey) {
  uint h = uint(cell.x) * 0x8da6b343u ^ uint(cell.y) * 0xd8163841u ^ uint(cell.z) * 0xcb1ab31fu ^ faceKey * 0x165667b1u;
  h ^= h >> 15u;
  h *= 0x2c1b3c6du;
  h ^= h >> 12u;
  h *= 0x297a2d39u;
  h ^= h >> 15u;
  return h & 3u;
}

/** Whether a face samples its LOD texture: chunks above LOD 0 whose block face has one. */
bool usesLodTexture(BlockFace face, uint chunkLod) {
  return chunkLod > 0u && (face.flags & BLOCK_FACE_HAS_LOD_TEXTURE) != 0u;
}

/** Bindless texture slot of a face's current animation frame (frame k of a texture lives at its slot + k). */
uint animatedTextureIndex(BlockFace face, bool useLodTexture) {
  const uint frameCount = max((face.animation >> (useLodTexture ? 8u : 0u)) & 0xffu, 1u);
  const float frameSeconds = float(face.animation >> 16u) * 0.001f;
  const uint frame = uint(ubo.cameraPosition.w / frameSeconds) % frameCount;
  return (useLodTexture ? face.lodTexture : face.texture) + frame;
}

/**
 * Samples a block texture at an in-cell uv (0..1, v up), rotated by `rotation` quarter turns, with the mip sharpening
 * bias.
 *
 * @param uvDx, uvDy Screen derivatives of the unrotated uv.
 */
float4 sampleBlockTexture(uint textureIndex, float2 uv, float2 uvDx, float2 uvDy, uint rotation) {
  if (rotation != 0u) {
    uv = rotateUv(uv, rotation);
    uvDx = rotateUvGradient(uvDx, rotation);
    uvDy = rotateUvGradient(uvDy, rotation);
  }
  uv.y = 1.0f - uv.y;
  uvDx.y = -uvDx.y;
  uvDy.y = -uvDy.y;
  const float gradientScale = exp2(-TEXTURE_MIP_SHARPENING_BIAS);
  return textures[NonUniformResourceIndex(textureIndex)].SampleGrad(sampler, uv, uvDx * gradientScale,
                                                                    uvDy * gradientScale);
}

/** Applies the block face's tint (and its LOD tint when the LOD texture is in use). */
void applyFaceTint(inout float3 rgb, BlockFace face, bool useLodTexture) {
  rgb *= face.tint.rgb;
  if (useLodTexture) {
    rgb *= face.lodTint.rgb;
  }
}

/** Decodes QuadBuffer[quadIndex] relative to the culling camera. */
DecodedQuad decodeQuad(uint quadIndex) {
  const float3 cullCamera = ubo.cullCameraPosition.xyz - float3(ubo.renderOrigin.xyz);
  return decodePackedQuad(QuadBuffer[quadIndex], ChunkOffsets[quadIndex], cullCamera, ubo.renderOrigin.xyz);
}

/**
 * Builds the output vertex for one quad corner.
 *
 * @param corner Corner index, 0-3.
 * @param clipPos This frame's clip position (already dilated by quadClipCorners).
 */
MeshVertex makeVertex(DecodedQuad quad, uint corner, float3 worldPos, float4 clipPos) {
  MeshVertex v;
  v.pos = clipPos;
  v.previousClip = mul(ubo.previousMvp, float4(worldPos, 1.0));
  v.uv = quadCornerCoord(quad, corner);
  v.lighting = quad.lighting;
  v.material = quad.material;
  v.viewDepth = clipPos.w;
  v.baseCell = quad.baseCell;
  v.worldY = worldPos.y;
  return v;
}

// Greedy merging leaves T-junctions whose sub-pixel snapping lets single sky samples through. Growing the quad in
// world space fails at grazing angles, so each projected edge moves outward by QUAD_DILATION_PIXELS in screen space;
// neighbours then overlap by a sliver (invisible when coplanar) at any angle or distance.
static const float QUAD_DILATION_PIXELS = 1.0f / 32.0f;
static const float QUAD_DILATION_MAX_MITER = 4.0f; // caps the corner push at very sharp projected corners

/**
 * World and clip positions of a quad's four corners, with the clip positions dilated in screen space (see
 * QUAD_DILATION_PIXELS). Quads crossing the camera plane are left undilated.
 */
void quadClipCorners(DecodedQuad quad, out float3 world[4], out float4 clip[4]) {
  [unroll]
  for (uint i = 0u; i < 4u; ++i) {
    world[i] = quadCornerWorld(quad, i);
    clip[i] = mul(ubo.mvp, float4(world[i], 1.0));
  }
  if (min(min(clip[0].w, clip[1].w), min(clip[2].w, clip[3].w)) <= 0.0f) {
    return; // crosses the camera plane: large on screen, and the screen-space outline is not defined
  }
  // Corners in pixels (the y flip doesn't matter: orientation comes from the signed area below).
  float2 p[4];
  [unroll]
  for (uint i = 0u; i < 4u; ++i) {
    p[i] = clip[i].xy / clip[i].w * (0.5f * ubo.renderSize);
  }
  float area = 0.0f;
  [unroll]
  for (uint i = 0u; i < 4u; ++i) {
    const float2 a = p[i];
    const float2 b = p[(i + 1u) & 3u];
    area += a.x * b.y - a.y * b.x;
  }
  const float orientation = area >= 0.0f ? 1.0f : -1.0f;
  // Outward unit normal of edge i (corner i -> i + 1); zero for an edge with no screen length.
  float2 normals[4];
  [unroll]
  for (uint i = 0u; i < 4u; ++i) {
    const float2 edge = p[(i + 1u) & 3u] - p[i];
    const float edgeLength = length(edge);
    normals[i] = edgeLength > 1e-6f ? float2(edge.y, -edge.x) * (orientation / edgeLength) : float2(0.0f, 0.0f);
  }
  [unroll]
  for (uint i = 0u; i < 4u; ++i) {
    // Miter of the two edges meeting at corner i: moves both edges out by the dilation.
    const float2 n0 = normals[(i + 3u) & 3u];
    const float2 n1 = normals[i];
    const float2 sum = n0 + n1;
    const float scale = 1.0f / max(1.0f + dot(n0, n1), 1.0f / QUAD_DILATION_MAX_MITER);
    const float2 offsetPixels = sum * (QUAD_DILATION_PIXELS * scale);
    clip[i].xy += offsetPixels / (0.5f * ubo.renderSize) * clip[i].w;
  }
}

// ---- Mesh path -------------------------------------------------------------------------------------------------
// taskMain (task.slang) culls tiles and launches meshlets; see geometry_shared.hlsl for the payload.

groupshared uint visibleQuadCount;

/**
 * Emits one meshlet: up to QUADS_PER_MESHLET consecutive quads of one surviving run (one face direction), with
 * per-quad backface rejection before anything is emitted. Frustum and occlusion culling are taskMain's.
 *
 * @param groupID x = meshlet index within the task group's payload.
 * @param groupThreadID x = quad within the meshlet.
 */
[shader("mesh")]
[outputtopology("triangle")]
[numthreads(QUADS_PER_MESHLET, 1, 1)]
void meshMain(out vertices MeshVertex verts[128], out indices uint3 triangles[64], in payload TaskPayload payload,
              uint3 groupID: SV_GroupID, uint3 groupThreadID: SV_GroupThreadID) {
  // Last run whose firstMeshlet <= this meshlet.
  const uint meshlet = groupID.x;
  const uint runCount = min(payload.runCount, CLUSTERS_PER_TASK * RUNS_PER_CLUSTER);
  if (runCount == 0u) {
    SetMeshOutputCounts(0u, 0u);
    return;
  }
  uint low = 0u;
  uint high = runCount - 1u;
  while (low < high) {
    const uint mid = low + (high - low + 1u) / 2u;
    if (payload.firstMeshlet[mid] <= meshlet) {
      low = mid;
    } else {
      high = mid - 1u;
    }
  }
  const uint meshletInRun = meshlet - payload.firstMeshlet[low];
  const uint firstQuad = payload.firstQuad[low] + meshletInRun * QUADS_PER_MESHLET;
  const uint quadCount = min(QUADS_PER_MESHLET, payload.quadCount[low] - meshletInRun * QUADS_PER_MESHLET);

  const uint lane = groupThreadID.x;
  const bool active = lane < quadCount;
  // Inactive lanes decode the meshlet's first quad so every lane takes part in the compaction below.
  const DecodedQuad quad = decodeQuad(firstQuad + (active ? lane : 0u));
  const bool visible = active && (quad.frontFacing || drawParams.pass == GEOMETRY_PASS_TRANSLUCENT) &&
                       quadInPass(quad.material);

  // Compact survivors to the front. Wave intrinsics when one subgroup spans the group (NVIDIA wave32, AMD wave64);
  // shared memory for narrower subgroups (e.g. Intel SIMD8/16).
  uint survivorCount;
  uint slot;
  if (WaveGetLaneCount() >= QUADS_PER_MESHLET) {
    survivorCount = WaveActiveCountBits(visible);
    slot = WavePrefixCountBits(visible);
  } else {
    if (lane == 0u) {
      visibleQuadCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    slot = 0u;
    if (visible) {
      InterlockedAdd(visibleQuadCount, 1u, slot);
    }
    GroupMemoryBarrierWithGroupSync();
    survivorCount = visibleQuadCount;
  }
  SetMeshOutputCounts(survivorCount * 4u, survivorCount * 2u);
  if (!visible) {
    return;
  }

  const uint vertexBase = slot * 4u;
  float3 world[4];
  float4 clip[4];
  quadClipCorners(quad, world, clip);
  [unroll]
  for (uint i = 0u; i < 4u; ++i) {
    verts[vertexBase + i] = makeVertex(quad, i, world[i], clip[i]);
  }

  const uint primitiveBase = slot * 2u;
  if (flippedWinding(quad.normalIndex)) {
    triangles[primitiveBase] = uint3(vertexBase + 0u, vertexBase + 2u, vertexBase + 1u);
    triangles[primitiveBase + 1u] = uint3(vertexBase + 0u, vertexBase + 3u, vertexBase + 2u);
  } else {
    triangles[primitiveBase] = uint3(vertexBase + 0u, vertexBase + 1u, vertexBase + 2u);
    triangles[primitiveBase + 1u] = uint3(vertexBase + 0u, vertexBase + 2u, vertexBase + 3u);
  }
}

// Same layout as MeshVertex.
struct FragmentInput {
  float4 pos : SV_Position;
  float4 previousClip : TEXCOORD3;
  float2 uv : TEXCOORD0;
  nointerpolation uint lighting : TEXCOORD1;
  nointerpolation uint material : TEXCOORD2;
  float viewDepth : TEXCOORD4; // see MeshVertex
  nointerpolation int3 baseCell : TEXCOORD5;
  float worldY : TEXCOORD6;
};

struct SceneFragmentOutput {
  float4 color : SV_Target0;
  float4 motion : SV_Target1;
};

// This frame's opaque depth (farthest MSAA sample per pixel, reverse-Z), resolved by the opaque pass. Only fragWater
// reads it; the opaque pass writes it.
[[vk::binding(8, 0)]]
Texture2D<float> SceneDepth;

/** Perceived brightness (Rec. 601 luma) of a color. */
float luma(float3 rgb) {
  return dot(rgb, float3(0.299f, 0.587f, 0.114f));
}

/** View depth (clip w) from a reverse-Z depth (1 = near, 0 = far): w = n f / (n (1 - d) + f d). */
float viewDepthFromDepth(float depth) {
  return ubo.nearPlane * ubo.farPlane / (ubo.nearPlane * (1.0f - depth) + ubo.farPlane * depth);
}

/**
 * Debug views over a texture color: the source tint (X) and the elevation view (H, a height color ramp with
 * alternating 4-block bands and a dark line every 16 blocks).
 *
 * @param heightY World height the elevation view reads.
 */
void applyDebugViews(inout float3 rgb, BlockFace face, uint chunkLod, float heightY) {
  // Debug view (X): keep the texture's detail but shift it toward the chunk source's color.
  if (drawParams.debugTint != DEBUG_TINT_OFF) {
    const float3 tint = drawParams.debugTint == DEBUG_TINT_CPU
                            ? float3(0.1f, 1.0f, 0.1f)
                            : float3(1.0f, float(chunkLod) / float(MAX_LOD_LEVELS - 1u), 0.05f);
    rgb = tint * (0.35f + 0.9f * luma(rgb));
  }
  if (ubo.contourMode != 0u && (face.flags & BLOCK_FACE_FLUID) == 0u) {
    const float y = heightY;
    const float t = saturate((y + 64.0f) / 704.0f); // ramp over heights -64 .. 640
    const float3 ramp[6] = { float3(0.1f, 0.2f, 0.7f), float3(0.15f, 0.65f, 0.2f), float3(0.85f, 0.85f, 0.15f),
                             float3(0.9f, 0.45f, 0.1f), float3(0.65f, 0.15f, 0.1f), float3(0.97f, 0.97f, 0.97f) };
    const float scaled = t * 5.0f;
    const uint index = min(uint(scaled), 4u);
    float3 elevation = lerp(ramp[index], ramp[index + 1u], scaled - float(index));
    elevation *= (uint(floor(y / 4.0f)) & 1u) != 0u ? 0.82f : 1.0f;
    // Lines: within ~1.5 pixels (or 0.12 blocks on top faces' edges) of a multiple of 16.
    const float lineCoord = y / 16.0f;
    const float lineWidth = max(fwidth(lineCoord) * 1.5f, 0.12f / 16.0f);
    const float distanceToLine = abs(frac(lineCoord + 0.5f) - 0.5f);
    if (distanceToLine < lineWidth) {
      elevation *= 0.25f;
    }
    rgb = elevation * (0.75f + 0.5f * luma(rgb));
  }
}

/**
 * Light a shaded texel and finish it: far tint, air / water fog, the water pass's fog behind liquid faces, and motion.
 *
 * @param color Texture color (linear) with tint and debug views applied; alpha is kept.
 * @param lightFactor Skylight brightness x AO x face shade, applied in display (sRGB) space as vanilla does.
 * @param pos SV_Position of the fragment.
 * @param previousClip Last frame's clip position (TAA motion).
 * @param viewDepth Clip w.
 * @param waterPass Add water fog behind liquid faces.
 */
[ForceInline]
SceneFragmentOutput composeFragment(float4 color, BlockFace face, float lightFactor, float4 pos, float4 previousClip,
                                    float viewDepth, bool waterPass) {
  const bool underwater = ubo.viewRayScale.z > 0.5f;
  const float cameraDistance = fragmentCameraDistance(pos.xy / ubo.renderSize, viewDepth, ubo.viewRayScale.xy);
  const float fogAmount = sceneFogAmount(cameraDistance, underwater, ubo.viewRayScale.w);
  // WATER_FOG_COLOR is also the underwater clear color.
  const float3 skyColor = underwater ? WATER_FOG_COLOR : SKY_COLOR;
  SceneFragmentOutput output;
  // Light, AO and face shade multiply the on-screen (sRGB-encoded) color, as in vanilla; color here is linear (sRGB
  // texture, sRGB target), so encode, multiply, decode.
  float3 litColor = srgbToLinear(linearToSrgb(color.rgb) * lightFactor);
  // far_tint fades in by camera distance over [ubo.farTintStart, 4 x it), around LOD 3 where canopies become
  // leaf-topped ground (vegetation_shared.hlsl). By distance rather than LOD, so no seam.
  litColor *= lerp(float3(1.0f, 1.0f, 1.0f), face.farTint.rgb,
                   saturate((cameraDistance - ubo.farTintStart) / (3.0f * ubo.farTintStart)));
  // From above water: fog the view ray between this liquid face and the terrain behind it. Only drawn water surfaces
  // add it, so dry pits below sea level stay clear.
  if (waterPass && !underwater && (face.flags & BLOCK_FACE_FLUID) != 0u) {
    const float sceneW = viewDepthFromDepth(SceneDepth.Load(int3(int2(pos.xy), 0)));
    // View-depth difference to distance along the view ray: distances scale with w along a ray.
    const float submerged = max(sceneW - viewDepth, 0.0f) * cameraDistance / max(viewDepth, 1e-3f);
    const float waterFog = saturate(submerged / WATER_FOG_DISTANCE);
    // Composite: the texture (alpha) over fogged terrain (fog fraction of the fog color), as straight alpha.
    const float3 premultiplied = color.a * litColor + (1.0f - color.a) * waterFog * WATER_FOG_COLOR;
    color.a = 1.0f - (1.0f - color.a) * (1.0f - waterFog);
    litColor = premultiplied / max(color.a, 1e-4f);
  }
  output.color = float4(lerp(litColor, skyColor, fogAmount), color.a);
  output.motion = motionVector(pos, previousClip, ubo.renderSize);
  return output;
}

/**
 * Shared body of fragMain, fragCutout and fragWater. The flags are constants at each entry point, so fragMain compiles
 * without water fog or discard.
 *
 * @param waterPass Add water fog behind liquid faces.
 * @param cutout Alpha-test (discard below 0.5).
 * @return lit, fogged color and motion (uv delta to last frame, last frame's depth, this depth).
 */
[ForceInline]
SceneFragmentOutput shadeFragment(FragmentInput input, bool waterPass, bool cutout) {
  // lighting and material as packed by decodePackedQuad (quad_decode.hlsl).
  const uint aoBits = input.lighting & QUAD_AO_MASK;
  const uint blockType = input.material & QUAD_BLOCK_MASK;
  const uint normalIndex = (input.material >> MATERIAL_NORMAL_SHIFT) & QUAD_NORMAL_MASK;
  const uint faceAxis = normalIndex >> 1u;
  const uint faceSign = normalIndex & 1u;
  const uint greedyLength = ((input.material >> MATERIAL_LENGTH_SHIFT) & QUAD_LENGTH_MASK) + 1u;
  const uint chunkLod = (input.material >> MATERIAL_LOD_SHIFT) & MATERIAL_LOD_MASK;
  const uint greedyWidth = (input.material >> MATERIAL_WIDTH_SHIFT) & MATERIAL_WIDTH_MASK;
  const BlockFace face = BlockFaces[blockType * 6u + normalIndex];
  const bool useLodTexture = usesLodTexture(face, chunkLod);
  const uint textureIndex = animatedTextureIndex(face, useLodTexture);
  // Merged quads cover several cells (uv spans 0..length). Each cell's rotation hashes its block and face direction,
  // so remeshing never changes it.
  const float2 cell = floor(input.uv);
  uint rotation = 0u;
  if ((face.flags & BLOCK_FACE_RANDOM_ROTATION) != 0u) {
    // uv.x runs along the greedy axis (z for x faces, else x); uv.y along faceV (up for sides, -z for +y, +z for -y).
    const int3 greedyAxis = faceAxis == 0u ? int3(0, 0, 1) : int3(1, 0, 0);
    const int3 faceV = faceAxis != 1u ? int3(0, 1, 0) : int3(0, 0, faceSign == 0u ? -1 : 1);
    const int3 block = input.baseCell + greedyAxis * int(cell.x) + faceV * int(cell.y);
    rotation = cellRotation(block, normalIndex | (chunkLod << 3u));
  }
  float4 color = sampleBlockTexture(textureIndex, input.uv - cell, ddx(input.uv), ddy(input.uv), rotation);

  // Alpha cutout for non-opaque blocks (glass, leaves). Only the cutout pass draws those: a discard anywhere in the
  // opaque pass's shader would turn off early depth testing for all terrain.
  if (cutout && color.a < CUTOUT_ALPHA_THRESHOLD) {
    discard;
  }
  applyFaceTint(color.rgb, face, useLodTexture);
  {
    const float faceNormalY = faceAxis == 1u ? (faceSign == 0u ? 1.0f : -1.0f) : 0.0f;
    // Height sampled half a block inside the face, so a top face counts as its block's level.
    applyDebugViews(color.rgb, face, chunkLod, input.worldY - 0.5f * faceNormalY);
  }

  // AO corners span the whole merged quad (see quadSize in decodePackedQuad).
  const float2 quadSize = faceAxis == 1u ? float2(float(greedyLength), float(greedyWidth))
                                         : float2(float(greedyWidth), float(greedyLength));
  const float u = saturate(input.uv.x / quadSize.x);
  const float v = saturate(input.uv.y / quadSize.y);
  const float ao00 = AO_BRIGHTNESS[3u - (aoBits & 0x3u)];
  const float ao10 = AO_BRIGHTNESS[3u - ((aoBits >> 2u) & 0x3u)];
  const float ao11 = AO_BRIGHTNESS[3u - ((aoBits >> 4u) & 0x3u)];
  const float ao01 = AO_BRIGHTNESS[3u - ((aoBits >> 6u) & 0x3u)];
  const float ambientOcclusion = lerp(lerp(ao00, ao10, u), lerp(ao01, ao11, u), v);
  const float lodAoLightening = min(float(chunkLod) * ubo.lodAoLighteningPerLevel, 0.5f);
  const float aoFactor = lerp(ambientOcclusion, 1.0f, lodAoLightening);
  const uint cornerLight = (input.lighting >> LIGHTING_SKY_SHIFT) & QUAD_LIGHT_MASK;
  const float skyLevel = lerp(lerp(float(cornerLight & 0xfu), float((cornerLight >> 4u) & 0xfu), u),
                              lerp(float((cornerLight >> 12u) & 0xfu), float((cornerLight >> 8u) & 0xfu), u), v);
  const float skyBrightness = vanillaLightmap(skyLevel);
  const float verticalShade = faceSign == 0u ? FACE_SHADE_TOP : FACE_SHADE_BOTTOM;
  const float shading = faceAxis == 0u ? FACE_SHADE_X : (faceAxis == 1u ? verticalShade : FACE_SHADE_Z);
  return composeFragment(color, face, skyBrightness * aoFactor * shading, input.pos, input.previousClip,
                         input.viewDepth, waterPass);
}

/** Opaque pass: no discard, so early depth testing rejects hidden fragments before shading. */
[shader("fragment")]
[earlydepthstencil]
SceneFragmentOutput fragMain(FragmentInput input) { return shadeFragment(input, false, false); }

/** Cutout pass (glass, leaves): alpha-tested. */
[shader("fragment")]
SceneFragmentOutput fragCutout(FragmentInput input) { return shadeFragment(input, false, true); }

/** Translucent (water) pass: adds water fog behind liquid faces. */
[shader("fragment")]
SceneFragmentOutput fragWater(FragmentInput input) { return shadeFragment(input, true, false); }

// ---- Smooth terrain ---------------------------------------------------------------------------------------------
// The CPU-meshed chunks' opaque faces as Surface Nets quads (cpuworld::SmoothVertex, emitSmooth in cpu_mesher.cpp),
// drawn from a vertex buffer in smooth mode (V). Textures are projected triplanar since faces are no longer
// axis-aligned.

struct SmoothVertexInput {
  // x, y, z: chunk-local position in 1/256 blocks, biased by +256; w: block id | face direction << 10.
  [[vk::location(0)]] uint4 positionMaterial : POSITION;
  // Normal as signed bytes x, y, z (bits 0-23) | skylight 0..15 (26-29).
  [[vk::location(1)]] uint normalLight : NORMAL;
};

struct SmoothVertex {
  float4 pos : SV_Position;
  float4 previousClip : TEXCOORD3;
  float3 world : TEXCOORD0;
  float3 normal : TEXCOORD1;
  float skyLevel : TEXCOORD5;  // 0..15
  float viewDepth : TEXCOORD4; // clip w
  // Near terrain: block id | face direction << 10. LOD terrain: unused (the block comes from height and slope).
  nointerpolation uint material : TEXCOORD6;
  float dither : TEXCOORD7;            // LOD terrain: layer dither, -1..1
  nointerpolation uint lod : TEXCOORD8; // LOD terrain: tile LOD (0 for near terrain)
};

static const int SMOOTH_FIXED_ONE = 256; // cpuworld::kSmoothFixedOne
static const int SMOOTH_FIXED_SHIFT = 8;  // log2(SMOOTH_FIXED_ONE)

/** Signed byte in bits [shift, shift + 8) of `word`, as -1..1. */
float unpackSnorm8(uint word, uint shift) {
  return max(float(int(word << (24u - shift)) >> 24) / 127.0f, -1.0f);
}

[shader("vertex")]
SmoothVertex smoothVertMain(SmoothVertexInput input) {
  // Integer position relative to the render origin in fixed point first, so chunks sharing a corner produce the
  // identical float.
  const int3 chunkOrigin = drawParams.smoothOrigin - ubo.renderOrigin.xyz;
  const int3 fixed = chunkOrigin * SMOOTH_FIXED_ONE + int3(input.positionMaterial.xyz) - SMOOTH_FIXED_ONE;
  const float3 world =
      float3(fixed >> SMOOTH_FIXED_SHIFT) + float3(fixed & (SMOOTH_FIXED_ONE - 1)) / float(SMOOTH_FIXED_ONE);
  SmoothVertex output;
  output.pos = mul(ubo.mvp, float4(world, 1.0f));
  output.previousClip = mul(ubo.previousMvp, float4(world, 1.0f));
  output.world = world;
  output.normal = float3(unpackSnorm8(input.normalLight, 0u), unpackSnorm8(input.normalLight, 8u),
                         unpackSnorm8(input.normalLight, 16u));
  output.skyLevel = float((input.normalLight >> 26u) & 0xfu);
  output.viewDepth = output.pos.w;
  output.material = input.positionMaterial.w;
  output.dither = 0.0f;
  output.lod = 0u;
  return output;
}

/**
 * One triplanar projection of a block face texture, with the mesh path's per-block random rotation.
 *
 * @param uv Projected world coordinates (blocks); the integer part picks the texture cell.
 * @param uvDx, uvDy Screen derivatives of uv.
 * @param depthCell Integer coordinate along the projection axis, so stacked blocks rotate independently.
 * @param normalIndex Face direction whose texture is used, 0..5.
 * @param chunkLod LOD of the drawn tile (0 for near terrain), for the LOD texture.
 */
float4 sampleProjection(BlockFace face, float2 uv, float2 uvDx, float2 uvDy, int2 cellOrigin, int depthCell,
                        uint normalIndex, uint chunkLod) {
  const bool useLodTexture = usesLodTexture(face, chunkLod);
  const uint textureIndex = animatedTextureIndex(face, useLodTexture);
  const float2 cell = floor(uv);
  uint rotation = 0u;
  if ((face.flags & BLOCK_FACE_RANDOM_ROTATION) != 0u) {
    const int2 worldCell = int2(cell) + cellOrigin;
    rotation = cellRotation(int3(worldCell, depthCell), normalIndex);
  }
  float4 texel = sampleBlockTexture(textureIndex, uv - cell, uvDx, uvDy, rotation);
  applyFaceTint(texel.rgb, face, useLodTexture);
  return texel;
}

/**
 * Shade a smooth surface: triplanar textures of block `blockType` (its top texture on gentle slopes, so they read as
 * ground), interpolated skylight, face shade blended by the normal.
 *
 * @param cutout Alpha-test (discard below 0.5): the foliage surface.
 */
[ForceInline]
SceneFragmentOutput shadeSmooth(SmoothVertex input, uint blockType, bool cutout) {
  const float3 n = normalize(input.normal);
  // Sharp blend: mostly one projection, mixing only near 45 degrees.
  float3 weights = pow(abs(n), 4.0f);
  weights /= weights.x + weights.y + weights.z;
  const bool groundLike = n.y > 0.5f;
  const uint xFace = groundLike ? 2u : (n.x >= 0.0f ? 0u : 1u);
  const uint yFace = n.y >= 0.0f ? 2u : 3u;
  const uint zFace = groundLike ? 2u : (n.z >= 0.0f ? 4u : 5u);
  // Projections (u, v) matching the mesh path's faces: v up on sides, -z on top, +z on the bottom.
  const float2 uvX = float2(input.world.z, input.world.y);
  const float2 uvY = float2(input.world.x, n.y >= 0.0f ? -input.world.z : input.world.z);
  const float2 uvZ = float2(input.world.x, input.world.y);
  // Derivatives in uniform control flow, before the weighted branches below.
  const float2 uvXDx = ddx(uvX), uvXDy = ddy(uvX);
  const float2 uvYDx = ddx(uvY), uvYDy = ddy(uvY);
  const float2 uvZDx = ddx(uvZ), uvZDy = ddy(uvZ);
  // Cell along each projection axis, taken half a block inside the surface, in world blocks. input.world is relative
  // to the render origin; the projections' cells are offset back to world cells the same way.
  const int3 origin = ubo.renderOrigin.xyz;
  const int3 inside = int3(floor(input.world - 0.5f * n)) + origin;
  const int2 cellOriginX = int2(origin.z, origin.y);
  const int2 cellOriginY = int2(origin.x, n.y >= 0.0f ? -origin.z : origin.z);
  const int2 cellOriginZ = int2(origin.x, origin.y);
  float4 color = float4(0.0f, 0.0f, 0.0f, 0.0f);
  BlockFace dominant = BlockFaces[blockType * 6u + yFace];
  float dominantWeight = -1.0f;
  [unroll]
  for (uint axis = 0u; axis < 3u; ++axis) {
    const float weight = weights[axis];
    const uint faceIndex = axis == 0u ? xFace : (axis == 1u ? yFace : zFace);
    const BlockFace face = BlockFaces[blockType * 6u + faceIndex];
    if (weight > dominantWeight) {
      dominant = face;
      dominantWeight = weight;
    }
    if (weight > 0.001f) {
      const float4 texel =
          axis == 0u
              ? sampleProjection(face, uvX, uvXDx, uvXDy, cellOriginX, inside.x, faceIndex, input.lod)
              : (axis == 1u ? sampleProjection(face, uvY, uvYDx, uvYDy, cellOriginY, inside.y, faceIndex, input.lod)
                            : sampleProjection(face, uvZ, uvZDx, uvZDy, cellOriginZ, inside.z, faceIndex, input.lod));
      color += texel * weight;
    }
  }
  if (cutout && color.a < CUTOUT_ALPHA_THRESHOLD) {
    discard;
  }
  color.a = 1.0f;
  applyDebugViews(color.rgb, dominant, input.lod, input.world.y - 0.5f * n.y);

  const float skyBrightness = vanillaLightmap(input.skyLevel);
  // The block faces' shade, blended by the normal.
  const float3 n2 = n * n;
  const float verticalShade = n.y >= 0.0f ? FACE_SHADE_TOP : FACE_SHADE_BOTTOM;
  const float shading = n2.x * FACE_SHADE_X + n2.z * FACE_SHADE_Z + n2.y * verticalShade;
  return composeFragment(color, dominant, skyBrightness * shading, input.pos, input.previousClip, input.viewDepth,
                         false);
}

/** Opaque smooth near terrain. */
[shader("fragment")]
[earlydepthstencil]
SceneFragmentOutput smoothFragMain(SmoothVertex input) {
  return shadeSmooth(input, input.material & QUAD_BLOCK_MASK, false);
}

/** Smooth foliage (leaves, glass): alpha-tested. */
[shader("fragment")]
SceneFragmentOutput smoothFragCutout(SmoothVertex input) {
  return shadeSmooth(input, input.material & QUAD_BLOCK_MASK, true);
}

// ---- Smooth LOD terrain -----------------------------------------------------------------------------------------
// The GPU clipmap's columns as heightfields: per tile a grid over its 33 x 33 column corners (SmoothHeights, from
// generateHeights) plus a skirt ring hanging below the edges, which hides cracks against coarser or finer
// neighbors. Heights follow the CPU's smooth convention: a column's float surface h sits at h - 0.5, half a block
// into the column (the CPU places it at the cell center).

[[vk::binding(4, 0)]]
StructuredBuffer<float2> SmoothHeights;

/** SmoothHeights entry of padded grid point (l, m) (0..33 each: corner l - 1) of column slot `slot`. */
float2 smoothHeightAt(uint slot, uint l, uint m) {
  return SmoothHeights[slot * HEIGHT_GRID_STRIDE * HEIGHT_GRID_STRIDE + m * HEIGHT_GRID_STRIDE + l];
}

/**
 * One grid vertex of one tile.
 *
 * @param tile Instance: column slot, tile origin x / z (blocks), scale (blocks per column).
 */
[shader("vertex")]
SmoothVertex smoothLodVertMain(uint vertexID: SV_VertexID, [[vk::location(0)]] int4 tile: TILE) {
  const uint slot = uint(tile.x);
  const int scale = tile.w;
  const uint i = vertexID % LOD_GRID_SIDE;
  const uint j = vertexID / LOD_GRID_SIDE;
  const bool skirt = i == 0u || j == 0u || i == LOD_GRID_SIDE - 1u || j == LOD_GRID_SIDE - 1u;
  // Corner 0..32 along each axis; its padded grid point is corner + 1.
  const uint cx = clamp(i, 1u, LOD_GRID_SIDE - 2u) - 1u;
  const uint cz = clamp(j, 1u, LOD_GRID_SIDE - 2u) - 1u;
  const float2 sample = smoothHeightAt(slot, cx + 1u, cz + 1u);
  // Normal from central differences (one-sided at the far edge, which has no padded point beyond).
  const uint left = cx, right = min(cx + 2u, HEIGHT_GRID_STRIDE - 1u);
  const uint back = cz, front = min(cz + 2u, HEIGHT_GRID_STRIDE - 1u);
  const float dx = (smoothHeightAt(slot, right, cz + 1u).x - smoothHeightAt(slot, left, cz + 1u).x) /
                   (float(right - left) * float(scale));
  const float dz = (smoothHeightAt(slot, cx + 1u, front).x - smoothHeightAt(slot, cx + 1u, back).x) /
                   (float(front - back) * float(scale));
  // Skirts drop far enough to cover the worst crack against a neighbor LOD on steep ground.
  const float skirtDepth = skirt ? 4.0f + 4.0f * float(scale) : 0.0f;
  const int2 tileOrigin = int2(tile.y, tile.z) - ubo.renderOrigin.xz; // relative, in integers
  const float3 world = float3(float(tileOrigin.x + int(cx) * scale) + 0.5f, sample.x - 0.5f - skirtDepth,
                              float(tileOrigin.y + int(cz) * scale) + 0.5f);
  SmoothVertex output;
  output.pos = mul(ubo.mvp, float4(world, 1.0f));
  output.previousClip = mul(ubo.previousMvp, float4(world, 1.0f));
  output.world = world;
  output.normal = normalize(float3(-dx, 1.0f, -dz));
  output.skyLevel = 15.0f;
  output.viewDepth = output.pos.w;
  output.material = 0u;
  output.dither = sample.y;
  output.lod = firstbitlow(uint(scale));
  return output;
}

/** LOD terrain: the layer's top block, its filler on steep ground and its deep block on cliffs (by the normal). */
[shader("fragment")]
[earlydepthstencil]
SceneFragmentOutput smoothLodFragMain(SmoothVertex input) {
  uint layer = 0u;
  [unroll]
  for (uint t = 0u; t < 3u; ++t) {
    // The world type's layer tops and dither (chunk_compute.slang TRANSITION_HEIGHTS / TRANSITION_DITHER).
    layer += uint(input.world.y + 0.5f >= ubo.layerHeights[t] + round(input.dither * ubo.layerDither[t]));
  }
  const float up = normalize(input.normal).y;
  const uint steepBlock = up > 0.6f ? drawParams.layerFillerBlocks[layer] : drawParams.layerDeepBlocks[layer];
  const uint blockType = up > 0.8f ? drawParams.layerBlocks[layer] : steepBlock;
  return shadeSmooth(input, blockType, false);
}
