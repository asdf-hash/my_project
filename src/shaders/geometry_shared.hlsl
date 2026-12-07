// Declarations shared by slang.slang (mesh/vertex/fragment) and task.slang (task shader).
#pragma once

#include "scene_ubo.hlsl"

[[vk::push_constant]]
ConstantBuffer<GeometryPushConstants> drawParams;

// QuadCluster: gpu_shared.hlsl.
[[vk::binding(6, 0)]]
StructuredBuffer<QuadCluster> Clusters;

/**
 * Whether a quad belongs to the current draw's pass. Opaque and cutout passes walk the same clusters and split
 * their quads by the block's non-opaque bit; the translucent pass keeps everything.
 *
 * @param material Packed DecodedQuad::material (block ID in the low bits).
 * @return true if the quad is drawn in drawParams.pass.
 */
bool quadInPass(uint material) {
  return drawParams.pass == GEOMETRY_PASS_TRANSLUCENT ||
         ((material & NON_OPAQUE_BIT) != 0u) == (drawParams.pass == GEOMETRY_PASS_CUTOUT);
}

// Task -> mesh hand-off (CLUSTERS_PER_TASK: gpu_constants.hlsl, RUNS_PER_CLUSTER: gpu_shared.hlsl).
struct TaskPayload {
  uint runCount;
  // Surviving runs in lane order; firstMeshlet is strictly increasing, so meshMain can binary search it.
  uint firstQuad[CLUSTERS_PER_TASK * RUNS_PER_CLUSTER];
  uint quadCount[CLUSTERS_PER_TASK * RUNS_PER_CLUSTER];
  uint firstMeshlet[CLUSTERS_PER_TASK * RUNS_PER_CLUSTER];
};
