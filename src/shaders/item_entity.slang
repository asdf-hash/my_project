// Dropped item entities in the opaque scene pass: one textured cube per instance (36 vertices) in its rigid body's
// orientation, lit by the skylight at the body and the terrain's face shading (by world normal), fogged like
// terrain, with motion vectors for TAA.

#include "scene_ubo.hlsl"
#include "shading_shared.hlsl"

// Bindless block textures (renderer.cpp createTextureImages).
[[vk::binding(11, 0)]]
Texture2D textures[];

struct ItemVertex {
  float4 pos : SV_Position;
  float4 previousClip : TEXCOORD0;
  float2 uv : TEXCOORD1;
  nointerpolation uint texture : TEXCOORD2;
  nointerpolation float light : TEXCOORD3; // skylight brightness x face shade
  nointerpolation float3 tint : TEXCOORD4;
  float viewDepth : TEXCOORD5;
};

// Faces: +x, -x, +y, -y, +z, -z; per face the 4 corners (unit cube, -0.5..0.5) counter-clockwise from outside, with
// the texture's bottom-left first.
static const float3 FACE_NORMALS[6] = {float3(1, 0, 0), float3(-1, 0, 0), float3(0, 1, 0),
                                       float3(0, -1, 0), float3(0, 0, 1), float3(0, 0, -1)};
static const float3 FACE_U[6] = {float3(0, 0, -1), float3(0, 0, 1), float3(1, 0, 0),
                                 float3(1, 0, 0), float3(1, 0, 0), float3(-1, 0, 0)};
static const float3 FACE_V[6] = {float3(0, 1, 0), float3(0, 1, 0), float3(0, 0, -1),
                                 float3(0, 0, 1), float3(0, 1, 0), float3(0, 1, 0)};

/** Rotate p by unit quaternion q (x, y, z, w). */
float3 rotate(float4 q, float3 p) {
  const float3 t = 2.0f * cross(q.xyz, p);
  return p + q.w * t + cross(q.xyz, t);
}

[shader("vertex")]
ItemVertex itemVertexMain(ItemInstance instance, uint vertexID: SV_VertexID) {
  const uint face = vertexID / 6u;
  const uint local = vertexID % 6u;
  const uint corner = local < 3u ? local : local - 2u; // 0 1 2, 1 2 3
  const float2 unit = float2(float(corner & 1u), float(corner >> 1u));
  const float3 normal = FACE_NORMALS[face];
  const float3 cubePoint = 0.5f * normal + (unit.x - 0.5f) * FACE_U[face] + (unit.y - 0.5f) * FACE_V[face];
  const float size = instance.center.w;
  const float3 world = instance.center.xyz + rotate(instance.rotation, cubePoint) * size;
  const float3 previousWorld = instance.previousCenter.xyz + rotate(instance.previousRotation, cubePoint) * size;

  ItemVertex output;
  output.pos = mul(ubo.mvp, float4(world, 1.0f));
  output.previousClip = mul(ubo.previousMvp, float4(previousWorld, 1.0f));
  output.uv = float2(unit.x, 1.0f - unit.y);
  output.texture = face == 2u ? instance.faces.x : (face == 3u ? instance.faces.z : instance.faces.y);
  // Terrain face shade on the world normal (top 1.0, bottom 0.5, x 0.6, z 0.8), blended while tumbling.
  const float3 n = rotate(instance.rotation, normal);
  const float shade = n.x * n.x * 0.6f + n.z * n.z * 0.8f + n.y * n.y * (n.y > 0.0f ? 1.0f : 0.5f);
  output.light = vanillaLightmap(instance.extra.x) * shade;
  const uint tint = instance.faces.w;
  output.tint = float3(float(tint & 0xffu), float((tint >> 8u) & 0xffu), float((tint >> 16u) & 0xffu)) / 255.0f;
  output.viewDepth = output.pos.w;
  return output;
}

struct ItemFragmentOutput {
  float4 color : SV_Target0;
  float4 motion : SV_Target1;
};

[shader("fragment")]
ItemFragmentOutput itemFragmentMain(ItemVertex input) {
  float4 color = textures[NonUniformResourceIndex(input.texture)].Load(int3(blockTexel(input.uv), 0));
  if (color.a < 0.5f) {
    discard; // cutout (leaves)
  }
  color.rgb *= input.tint;
  const float3 lit = srgbToLinear(linearToSrgb(color.rgb) * input.light);

  // Fog like slang.slang composeFragment (no water-surface term: items are drawn in the opaque pass).
  const bool underwater = ubo.viewRayScale.z > 0.5f;
  const float cameraDistance =
      fragmentCameraDistance(input.pos.xy / ubo.renderSize, input.viewDepth, ubo.viewRayScale.xy);
  const float fogAmount = sceneFogAmount(cameraDistance, underwater, ubo.viewRayScale.w);
  const float3 skyColor = underwater ? WATER_FOG_COLOR : SKY_COLOR;

  ItemFragmentOutput output;
  output.color = float4(lerp(lit, skyColor, fogAmount), 1.0f);
  output.motion = motionVector(input.pos, input.previousClip, ubo.renderSize);
  return output;
}
