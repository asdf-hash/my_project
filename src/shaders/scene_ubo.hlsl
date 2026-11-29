// The scene uniform buffer (binding 1 of the scene descriptor set): slang.slang, task.slang and outline.slang.
// Matches UniformBufferObject in renderer.cpp.
#pragma once

struct UniformBuffer {
  float4x4 mvp;
  float4x4 previousMvp;
  float2 renderSize;
  uint contourMode; // 1: elevation view (H): height color ramp, 4-block bands, lines every 16 blocks
  float farTintStart; // camera distance where far_tint starts fading in (the LOD 2 distance); full at 4x it
  float lodAoLighteningPerLevel;
  float nearPlane; // projection planes (reverse-Z: depth 1 at near, 0 at far), for view depth from the depth buffer
  float farPlane;
  float4 cameraPosition; // w: time in seconds (wraps every 3600 s), for texture animation
  float4 viewRayScale; // xy: view-space ray per NDC unit (1 / proj[0][0], 1 / proj[1][1]); z: 1 when underwater;
                       // w: border fog end (camera distance where the air fog is opaque, inside the clipmap edge)
  float4 hzbParams;    // xy: Hi-Z mip 0 size, z: mip count, w: 1 when the Hi-Z holds last frame's depth
  float4x4 cullMvp;           // task-shader frustum test: mvp, or the frozen one while LOD freeze (G) is on
  float4 cullCameraPosition;  // run / quad facing tests: camera, or the frozen eye
  float4x4 cullPreviousMvp;   // Hi-Z test: the matrices the Hi-Z was built with (frozen with it under G)
  float4 layerHeights;        // xyz: the world type's layer tops (worldgen::Layers::heights), for smooth mode
  float4 layerDither;         // xyz: their per-column dither, blocks (worldgen::Layers::dither)
};

[[vk::binding(1, 0)]]
ConstantBuffer<UniformBuffer> ubo;
