// The scene uniform buffer (binding 1 of the scene descriptor set): slang.slang, task.slang, outline.slang and
// item_entity.slang.
#pragma once

#include "gpu_shared.hlsl"

[[vk::binding(1, 0)]]
ConstantBuffer<SceneUniforms> ubo;
