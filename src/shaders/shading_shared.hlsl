// Shading helpers shared by the scene shaders (slang.slang, item_entity.slang, outline.slang) and gui.slang: sRGB
// conversion, vanilla's lightmap, air / water fog and TAA motion vectors. Pure functions: callers pass the
// SceneUniforms fields they read.
#pragma once

#include "gpu_constants.hlsl"

// Air fog: a weak linear haze reaching AIR_FOG_HAZE at the border fog's end, plus a smoothstep border fog over its
// last AIR_FOG_BORDER_WIDTH (a fraction of the end distance) that hides the clipmap's edge.
static const float AIR_FOG_HAZE = 0.3f;
static const float AIR_FOG_BORDER_WIDTH = 0.15f;
// Block textures are 16x16 texels.
static const uint BLOCK_TEXTURE_SIZE = 16u;

/** sRGB transfer function, linear to encoded (per channel). */
float3 linearToSrgb(float3 c) {
  return select(c <= 0.0031308f, c * 12.92f, 1.055f * pow(max(c, 0.0f), 1.0f / 2.4f) - 0.055f);
}

/** sRGB transfer function, encoded to linear (per channel). */
float3 srgbToLinear(float3 c) {
  return select(c <= 0.04045f, c / 12.92f, pow(max((c + 0.055f) / 1.055f, 0.0f), 2.4f));
}

/**
 * Vanilla's on-screen brightness for a skylight level, blended linearly between levels like its filtered lightmap.
 *
 * @param level Skylight level, 0..15 (fractional between corners).
 */
float vanillaLightmap(float level) {
  const float clamped = clamp(level, 0.0f, 15.0f);
  const uint low = min(uint(clamped), 14u);
  // Tuned against vanilla screenshots: the brightest levels read ~5% hot, so fade to 95% from level 12 to 15.
  const float topTrim = lerp(1.0f, 0.95f, saturate((clamped - 12.0f) / 3.0f));
  return lerp(SKY_LIGHTMAP[low], SKY_LIGHTMAP[low + 1u], clamped - float(low)) * topTrim;
}

/** Texel of a block texture (BLOCK_TEXTURE_SIZE square) at uv 0..1, for nearest-texel Loads. */
int2 blockTexel(float2 uv) {
  const int lastTexel = int(BLOCK_TEXTURE_SIZE) - 1;
  return clamp(int2(floor(uv * float(BLOCK_TEXTURE_SIZE))), int2(0, 0), int2(lastTexel, lastTexel));
}

/**
 * Distance from the camera to a fragment.
 *
 * @param screenUv Fragment position over the render size, 0..1.
 * @param viewDepth Clip w of the fragment.
 * @param viewRayScale SceneUniforms::viewRayScale.xy (view-space ray per NDC unit).
 */
float fragmentCameraDistance(float2 screenUv, float viewDepth, float2 viewRayScale) {
  const float2 ndc = screenUv * 2.0f - 1.0f;
  return viewDepth * length(float3(ndc * viewRayScale, 1.0f));
}

/**
 * How much of a fragment the fog covers. Underwater: short linear water fog (WATER_FOG_DISTANCE). In air: the haze and
 * border fog (AIR_FOG_HAZE, AIR_FOG_BORDER_WIDTH).
 *
 * @param borderFogEnd Camera distance where the air fog is opaque (SceneUniforms::viewRayScale.w).
 * @return 0 (clear) .. 1 (only fog).
 */
float sceneFogAmount(float cameraDistance, bool underwater, float borderFogEnd) {
  const float haze = AIR_FOG_HAZE * saturate(cameraDistance / borderFogEnd);
  const float border = smoothstep(borderFogEnd * (1.0f - AIR_FOG_BORDER_WIDTH), borderFogEnd, cameraDistance);
  return underwater ? saturate(cameraDistance / WATER_FOG_DISTANCE) : 1.0f - (1.0f - haze) * (1.0f - border);
}

/**
 * The scene's motion target for TAA: uv delta to last frame, last frame's depth, this depth.
 *
 * @param pos SV_Position of the fragment.
 * @param previousClip Its clip position last frame.
 * @param renderSize SceneUniforms::renderSize.
 */
float4 motionVector(float4 pos, float4 previousClip, float2 renderSize) {
  const float2 currentUv = pos.xy / renderSize;
  const float2 previousNdc = previousClip.xy / previousClip.w;
  // The viewport flips y: NDC +1 is the top row.
  const float2 previousUv = float2(previousNdc.x * 0.5f + 0.5f, 0.5f - previousNdc.y * 0.5f);
  return float4(previousUv - currentUv, previousClip.z / previousClip.w, pos.z);
}
