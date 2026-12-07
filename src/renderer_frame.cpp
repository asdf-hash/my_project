// VulkanEngine: per-frame command recording, uniforms and submission.
#include "vulkan_engine.hpp"

#include "game.hpp"

namespace {

// Mesh-shader task groups: each covers 32 clusters, and a dispatch dimension holds at most 65535 groups.
constexpr uint32_t kClustersPerTaskGroup = 32u;
constexpr uint32_t kMaxTaskGroupsPerDimension = 65535u;
// Vertical slack of a smooth LOD tile's cull box beyond the terrain height envelope, in blocks.
constexpr float kSmoothLodBoundsSlack = 64.0f;
// Length of the Halton (2, 3) TAA jitter sequence.
constexpr uint32_t kTaaJitterSamples = 8u;
// Slack between the border fog's end and the clipmap's lagging edge, in chunks.
constexpr float kBorderFogSlackChunks = 4.0f;
// The render origin moves in whole chunks: drawn positions stay within a chunk or so of the camera's, and most frames
// keep the same origin.
constexpr int32_t kRenderOriginStep = CHUNK_SIZE;

/**
 * The render origin for an eye: x and z snapped down to kRenderOriginStep. y stays 0: heights are small enough for
 * floats, and the shaders' world heights (contours, layers) then need no offset.
 */
glm::ivec3 renderOriginFor(const glm::dvec3 &eye) {
  const auto snap = [](double coordinate) {
    return static_cast<int32_t>(std::floor(coordinate / kRenderOriginStep)) * kRenderOriginStep;
  };
  return {snap(eye.x), 0, snap(eye.z)};
}
// Render target writes and the stage they happen in, shared by most of the frame's layout transitions.
constexpr auto kColorOutputStage = vk::PipelineStageFlagBits2::eColorAttachmentOutput;
constexpr auto kColorWrite = vk::AccessFlagBits2::eColorAttachmentWrite;

/** Workgroups of `groupSize` threads needed for `count` threads. */
constexpr uint32_t groupCount(uint32_t count, uint32_t groupSize) { return (count + groupSize - 1u) / groupSize; }

/**
 * Frustum planes (left, right, bottom, top, near) from the rows of a clip matrix (Gribb-Hartmann), inside when
 * dot(n, p) + d >= 0. Vulkan reverse-Z: the near plane is z <= w; the far plane is left out. glm is column-major: row
 * i is m[0][i], m[1][i], m[2][i], m[3][i].
 */
std::array<glm::vec4, 5> frustumPlanes(const glm::mat4 &m) {
  const auto row = [&](int index) { return glm::vec4(m[0][index], m[1][index], m[2][index], m[3][index]); };
  return {row(3) + row(0), row(3) - row(0), row(3) + row(1), row(3) - row(1), row(3) - row(2)};
}

/** Viewport over the whole `extent` with a negative height, which flips Y for Vulkan. */
vk::Viewport flippedViewport(const vk::Extent2D &extent) {
  return {0.0f, static_cast<float>(extent.height), static_cast<float>(extent.width),
          -static_cast<float>(extent.height), 0.0f, 1.0f};
}

vk::Rect2D fullScissor(const vk::Extent2D &extent) { return {vk::Offset2D(0, 0), extent}; }

} // namespace

void VulkanEngine::recordHzb(vk::raii::CommandBuffer &commandBuffer) {
  const vk::ImageSubresourceRange allMips{vk::ImageAspectFlagBits::eColor, 0, hzbMipCount, 0, 1};
  // No barrier on the resolved depth: it was made visible to compute after the opaque pass and only read since (one
  // here would wait for the water pass). Only this frame's taskMain reads of the pyramid must finish first.
  const std::array<vk::ImageMemoryBarrier2, 1> before{
      {{.srcStageMask =
            hzbImageInitialized ? vk::PipelineStageFlagBits2::eTaskShaderEXT : vk::PipelineStageFlagBits2::eTopOfPipe,
        .srcAccessMask = hzbImageInitialized ? vk::AccessFlagBits2::eShaderRead : vk::AccessFlagBits2::eNone,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderWrite,
        .oldLayout = hzbImageInitialized ? vk::ImageLayout::eGeneral : vk::ImageLayout::eUndefined,
        .newLayout = vk::ImageLayout::eGeneral,
        .image = *hzbImage,
        .subresourceRange = allMips}}};
  commandBuffer.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = static_cast<uint32_t>(before.size()),
                                                    .pImageMemoryBarriers = before.data()});
  hzbImageInitialized = true;

  const auto mipBarrier = [&](vk::PipelineStageFlags2 dstStage, vk::AccessFlags2 dstAccess) {
    const vk::ImageMemoryBarrier2 barrier{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                          .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
                                          .dstStageMask = dstStage,
                                          .dstAccessMask = dstAccess,
                                          .oldLayout = vk::ImageLayout::eGeneral,
                                          .newLayout = vk::ImageLayout::eGeneral,
                                          .image = *hzbImage,
                                          .subresourceRange = allMips};
    commandBuffer.pipelineBarrier2(
        vk::DependencyInfo{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier});
  };

  const gpu::HzbParams params{.mip0Size = {hzbSize.width, hzbSize.height},
                             .depthSize = {swapChainExtent.width, swapChainExtent.height},
                             .mipCount = hzbMipCount,
                             .ignoreNearerDepth = reverseZDepth(HZB_IGNORE_NEAR_DISTANCE)};
  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *hzbPipelineLayout, 0, *hzbSet, nullptr);
  commandBuffer.pushConstants(*hzbPipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(params), &params);
  // One thread per mip 0 texel; each 16x16 group reduces its block to one texel of mip 4.
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *hzbBuildLowPipeline);
  constexpr uint32_t hzbLowGroupSize = 16u;
  commandBuffer.dispatch(groupCount(hzbSize.width, hzbLowGroupSize), groupCount(hzbSize.height, hzbLowGroupSize), 1);
  if (hzbMipCount > gpu::HZB_LOW_MIPS) {
    mipBarrier(vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *hzbBuildHighPipeline);
    commandBuffer.dispatch(1, 1, 1);
  }
  mipBarrier(vk::PipelineStageFlagBits2::eTaskShaderEXT, vk::AccessFlagBits2::eShaderRead);
  hzbValid = true;
}

uint32_t VulkanEngine::buildSmoothLodInstances() {
  const std::array<glm::vec4, 5> planes = frustumPlanes(cullMvpCpu);
  std::array<int32_t, 4> *instances = smoothLodInstancesMapped[frameIndex];
  uint32_t count = 0;
  chunkSlots.forEachColumn([&](uint32_t slot, const world::ChunkLod &tile) {
    const float size = static_cast<float>(CHUNK_SIZE * tile.scale) + 1.0f;
    const glm::vec3 low{static_cast<float>(tile.x * CHUNK_SIZE),
                        static_cast<float>(world::kMinTerrainHeight) - kSmoothLodBoundsSlack,
                        static_cast<float>(tile.z * CHUNK_SIZE)};
    const glm::vec3 high{low.x + size, static_cast<float>(world::kMaxTerrainHeight) + kSmoothLodBoundsSlack,
                         low.z + size};
    for (const glm::vec4 &plane : planes) {
      // The box corner farthest along the plane normal; outside if even it is behind the plane.
      const glm::vec3 far{plane.x >= 0.0f ? high.x : low.x, plane.y >= 0.0f ? high.y : low.y,
                          plane.z >= 0.0f ? high.z : low.z};
      if (glm::dot(glm::vec3(plane), far) + plane.w < 0.0f) {
        return;
      }
    }
    instances[count++] = {static_cast<int32_t>(slot), tile.x * CHUNK_SIZE, tile.z * CHUNK_SIZE, tile.scale};
  });
  return count;
}

void VulkanEngine::buildCpuVisibleSlotRuns() {
  cpuVisibleSlotRuns.clear();
  const uint32_t slotCount = cpuChunkSlots.highWater();
  if (slotCount == 0u) {
    return;
  }
  cpuSlotVisible.assign(slotCount, 0u);
  const std::array<glm::vec4, 5> planes = frustumPlanes(cullMvpCpu);
  constexpr float half = static_cast<float>(CHUNK_SIZE) * 0.5f;
  std::array<float, 5> radius{}; // projected half-extent of the cube on each plane normal
  for (size_t plane = 0; plane < planes.size(); ++plane) {
    // + 1: smooth terrain corners reach up to half a block outside their chunk.
    radius[plane] = (std::abs(planes[plane].x) + std::abs(planes[plane].y) + std::abs(planes[plane].z)) * (half + 1.0f);
  }
  for (const auto &[columnKey, column] : cpuColumns) {
    if (!column.visible) {
      continue; // its clusters are cleared on the GPU anyway
    }
    const float centerX = static_cast<float>(column.cx * CHUNK_SIZE) + half;
    const float centerZ = static_cast<float>(column.cz * CHUNK_SIZE) + half;
    for (const CpuChunkAllocation &chunk : column.chunks) {
      const float centerY = static_cast<float>(chunk.cy * CHUNK_SIZE) + half;
      bool inside = true;
      for (size_t plane = 0; plane < planes.size() && inside; ++plane) {
        inside = planes[plane].x * centerX + planes[plane].y * centerY + planes[plane].z * centerZ +
                     planes[plane].w >=
                 -radius[plane];
      }
      cpuSlotVisible[chunk.slot] = inside ? 1u : 0u;
    }
  }
  constexpr uint32_t maxMergedGap = kClustersPerTaskGroup / gpu::CLUSTERS_PER_CHUNK; // slots per task group
  for (uint32_t slot = 0; slot < slotCount;) {
    if (cpuSlotVisible[slot] == 0u) {
      ++slot;
      continue;
    }
    if (!cpuVisibleSlotRuns.empty()) {
      auto &[first, count] = cpuVisibleSlotRuns.back();
      if (slot - (first + count) <= maxMergedGap) {
        count = slot + 1u - first;
        ++slot;
        continue;
      }
    }
    cpuVisibleSlotRuns.emplace_back(slot, 1u);
    ++slot;
  }
}

void VulkanEngine::recordCommandBuffer(uint32_t imageIndex) {
  auto &commandBuffer = commandBuffers[frameIndex];
  commandBuffer.begin({});
  if (gpuTimingEnabled) {
    commandBuffer.resetQueryPool(*timestampQueryPool, frameIndex * GPU_TIMESTAMP_COUNT, GPU_TIMESTAMP_COUNT);
    timestampsPending[frameIndex] = true;
  }
  writeGpuTimestamp(commandBuffer, TIMESTAMP_FRAME_START);
  recordCpuUploads(commandBuffer);
  writeGpuTimestamp(commandBuffer, TIMESTAMP_UPLOADS);
  recordChunkCompute(commandBuffer);
  writeGpuTimestamp(commandBuffer, TIMESTAMP_COMPUTE);

  recordRenderTargetTransitions(imageIndex);
  recordScenePass(commandBuffer);
  writeGpuTimestamp(commandBuffer, TIMESTAMP_CUTOUT);
  recordWaterPass(commandBuffer);
  writeGpuTimestamp(commandBuffer, TIMESTAMP_WATER);
  if (hzbOcclusionEnabled && !frozenLodView) {
    recordHzb(commandBuffer);
  }
  writeGpuTimestamp(commandBuffer, TIMESTAMP_HZB);
  recordTaaPass(commandBuffer, imageIndex);
  writeGpuTimestamp(commandBuffer, TIMESTAMP_TAA);
  // The history TAA just wrote is next frame's input.
  transitionImageLayout(*taaHistoryImages[taaHistoryWriteIndex], vk::ImageLayout::eColorAttachmentOptimal,
                        vk::ImageLayout::eShaderReadOnlyOptimal, kColorWrite, vk::AccessFlagBits2::eShaderRead,
                        kColorOutputStage, vk::PipelineStageFlagBits2::eFragmentShader,
                        vk::ImageAspectFlagBits::eColor);
  recordOverlay(commandBuffer, imageIndex);
  writeGpuTimestamp(commandBuffer, TIMESTAMP_OVERLAY);
  if (screenshotCaptureThisFrame) {
    recordScreenshotCopy(commandBuffer, imageIndex);
  }
  recordPresentTransition(imageIndex);
  taaHistoryInitialized = true;
  taaHistoryValid = true;
  taaHistoryWriteIndex = 1u - taaHistoryWriteIndex;
  commandBuffer.end();
}

void VulkanEngine::recordRenderTargetTransitions(uint32_t imageIndex) {
  // Render targets are shared by every frame: each source stage below is the previous frame's last use of that
  // image, so this frame's writes wait for it.
  const auto fragmentShaderStage = vk::PipelineStageFlagBits2::eFragmentShader;
  // MSAA color and motion: last written (and resolved) by the previous water pass.
  transitionImageLayout(*multisampleColorImage, vk::ImageLayout::eUndefined, vk::ImageLayout::eColorAttachmentOptimal,
                        kColorWrite, kColorWrite, kColorOutputStage, kColorOutputStage,
                        vk::ImageAspectFlagBits::eColor);
  transitionImageLayout(*multisampleMotionImage, vk::ImageLayout::eUndefined, vk::ImageLayout::eColorAttachmentOptimal,
                        kColorWrite, kColorWrite, kColorOutputStage, kColorOutputStage,
                        vk::ImageAspectFlagBits::eColor);
  // Scene color and motion resolves: last read by the previous TAA pass.
  transitionImageLayout(*sceneColorImage, vk::ImageLayout::eUndefined, vk::ImageLayout::eColorAttachmentOptimal, {},
                        kColorWrite, fragmentShaderStage, kColorOutputStage, vk::ImageAspectFlagBits::eColor);
  transitionImageLayout(*motionImage, vk::ImageLayout::eUndefined, vk::ImageLayout::eColorAttachmentOptimal, {},
                        kColorWrite, fragmentShaderStage, kColorOutputStage, vk::ImageAspectFlagBits::eColor);
  transitionImageLayout(
      *depthImage, vk::ImageLayout::eUndefined, vk::ImageLayout::eDepthAttachmentOptimal,
      vk::AccessFlagBits2::eDepthStencilAttachmentWrite, vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
      vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
      vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
      vk::ImageAspectFlagBits::eDepth);
  // Depth resolves run in the color attachment output stage with color attachment access. Last read by the
  // previous frame's water pass and Hi-Z build.
  transitionImageLayout(*resolvedDepthImage, vk::ImageLayout::eUndefined, vk::ImageLayout::eDepthAttachmentOptimal, {},
                        kColorWrite,
                        vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eFragmentShader,
                        kColorOutputStage, vk::ImageAspectFlagBits::eDepth);
  // Source stage = the acquire semaphore's wait stage, so the transition chains after the acquire (TOP_OF_PIPE could
  // run before the presentation engine is done reading the image).
  transitionImageLayout(swapChainImages[imageIndex], vk::ImageLayout::eUndefined,
                        vk::ImageLayout::eColorAttachmentOptimal, {}, kColorWrite, kColorOutputStage,
                        kColorOutputStage, vk::ImageAspectFlagBits::eColor);
  if (!taaHistoryInitialized) {
    for (auto &historyImage : taaHistoryImages) {
      transitionImageLayout(*historyImage, vk::ImageLayout::eUndefined, vk::ImageLayout::eShaderReadOnlyOptimal, {},
                            vk::AccessFlagBits2::eShaderRead, vk::PipelineStageFlagBits2::eTopOfPipe,
                            vk::PipelineStageFlagBits2::eFragmentShader, vk::ImageAspectFlagBits::eColor);
    }
  }
  transitionImageLayout(*taaHistoryImages[taaHistoryWriteIndex], vk::ImageLayout::eShaderReadOnlyOptimal,
                        vk::ImageLayout::eColorAttachmentOptimal, vk::AccessFlagBits2::eShaderRead, kColorWrite,
                        vk::PipelineStageFlagBits2::eFragmentShader, kColorOutputStage,
                        vk::ImageAspectFlagBits::eColor);
}

void VulkanEngine::recordScenePass(vk::raii::CommandBuffer &commandBuffer) {
  // Sky, or the underwater fog color while the camera is in the ocean (WATER_FOG_COLOR in slang.slang).
  const glm::vec3 background = cameraUnderwater ? gpu::WATER_FOG_COLOR : gpu::SKY_COLOR;
  const vk::ClearValue clearColor = vk::ClearColorValue(background.r, background.g, background.b, 1.0f);
  // Reverse-Z: 1 at the near plane, 0 at the far plane (see the projection in writeSceneUniforms).
  const vk::ClearValue clearDepth = vk::ClearDepthStencilValue(0.0f, 0);

  // Two passes over the same MSAA targets: the opaque pass resolves depth (farthest sample) into resolvedDepthImage;
  // the water pass loads the targets, reads that depth (water fog), and resolves color and motion for TAA.
  const std::array<vk::RenderingAttachmentInfo, 2> sceneAttachments{
      {{.imageView = multisampleColorImageView,
        .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
        .loadOp = vk::AttachmentLoadOp::eClear,
        .storeOp = vk::AttachmentStoreOp::eStore,
        .clearValue = clearColor},
       {.imageView = multisampleMotionImageView,
        .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
        .loadOp = vk::AttachmentLoadOp::eClear,
        .storeOp = vk::AttachmentStoreOp::eStore,
        .clearValue = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f)}}};

  const vk::RenderingAttachmentInfo depthAttachmentInfo = {
      .imageView = depthImageView,
      .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
      .resolveMode = vk::ResolveModeFlagBits::eMin, // farthest sample (reverse-Z)
      .resolveImageView = *resolvedDepthImageView,
      .resolveImageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = clearDepth};

  const vk::RenderingInfo renderingInfo = {.renderArea = {.offset = {0, 0}, .extent = swapChainExtent},
                                           .layerCount = 1,
                                           .colorAttachmentCount = static_cast<uint32_t>(sceneAttachments.size()),
                                           .pColorAttachments = sceneAttachments.data(),
                                           .pDepthAttachment = &depthAttachmentInfo};

  commandBuffer.beginRendering(renderingInfo);
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics,
                             wireframeEnabled ? *wireframePipeline : *graphicsPipeline);
  commandBuffer.setCullMode(frozenLodView ? vk::CullModeFlagBits::eNone : vk::CullModeFlagBits::eBack);
  commandBuffer.setViewport(0, flippedViewport(swapChainExtent));
  commandBuffer.setScissor(0, fullScissor(swapChainExtent));
  buildCpuVisibleSlotRuns();
  const uint32_t smoothLodInstances = smoothTerrain ? buildSmoothLodInstances() : 0u;
  // Opaque blocks first (no discard: early depth testing), then the alpha-tested non-opaque ones against that depth.
  drawTerrain(commandBuffer, gpu::GEOMETRY_PASS_OPAQUE, smoothLodInstances);
  writeGpuTimestamp(commandBuffer, TIMESTAMP_OPAQUE);
  if (!wireframeEnabled) {
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *cutoutPipeline);
  }
  drawTerrain(commandBuffer, gpu::GEOMETRY_PASS_CUTOUT, smoothLodInstances);
  recordItemEntities(commandBuffer);
  commandBuffer.endRendering();
}

void VulkanEngine::drawTerrain(vk::raii::CommandBuffer &commandBuffer, uint32_t geometryPass,
                               uint32_t smoothLodInstances) {
  // CPU-meshed near chunks: same pipelines, their own buffers.
  if (terrainView != TerrainView::LodOnly && cpuChunkSlots.highWater() != 0u) {
    commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipelineLayout, 0,
                                     *cpuDescriptorSets[frameIndex], nullptr);
    if (smoothTerrain) {
      drawCpuSmooth(commandBuffer, geometryPass);
    } else {
      drawCpuClusters(commandBuffer, geometryPass);
    }
  }
  // GPU-meshed clipmap (LOD terrain, with the hole the CPU square fills).
  if (terrainView != TerrainView::RealOnly) {
    commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipelineLayout, 0,
                                     *descriptorSets[frameIndex], nullptr);
    if (smoothTerrain) {
      if (geometryPass == gpu::GEOMETRY_PASS_OPAQUE) {
        drawLodSmooth(commandBuffer, smoothLodInstances);
      }
    } else {
      drawLodClusters(commandBuffer, geometryPass);
    }
  }
}

void VulkanEngine::pushGeometry(vk::raii::CommandBuffer &commandBuffer, uint32_t geometryPass, uint32_t clusterCount,
                                uint32_t debugTint, uint32_t clusterBase, gpu::int3 smoothOrigin) {
  const bool debugView = terrainView == TerrainView::Debug;
  const gpu::GeometryPushConstants push{clusterCount,
                                        debugView ? debugTint : gpu::DEBUG_TINT_OFF,
                                        geometryPass,
                                        clusterBase,
                                        smoothOrigin,
                                        0u,
                                        terrainLayerBlocks,
                                        terrainLayerFillerBlocks,
                                        terrainLayerDeepBlocks};
  commandBuffer.pushConstants(*pipelineLayout, GEOMETRY_PUSH_STAGES, 0, sizeof(push), &push);
}

void VulkanEngine::bindMeshPipeline(vk::raii::CommandBuffer &commandBuffer, uint32_t geometryPass) {
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics,
                             wireframeEnabled                           ? *wireframePipeline
                             : geometryPass == gpu::GEOMETRY_PASS_CUTOUT ? *cutoutPipeline
                                                                        : *graphicsPipeline);
}

void VulkanEngine::drawClusters(vk::raii::CommandBuffer &commandBuffer, uint32_t geometryPass, uint32_t clusterCount,
                                uint32_t debugTint, uint32_t clusterBase) {
  if (clusterCount == 0u) {
    return;
  }
  pushGeometry(commandBuffer, geometryPass, clusterCount, debugTint, clusterBase);
  // Task groups spread over x and y to stay under the group limit per dimension.
  const uint32_t taskGroups = groupCount(clusterCount, kClustersPerTaskGroup);
  commandBuffer.drawMeshTasksEXT(std::min(taskGroups, kMaxTaskGroupsPerDimension),
                                 groupCount(taskGroups, kMaxTaskGroupsPerDimension), 1);
}

void VulkanEngine::drawCpuClusters(vk::raii::CommandBuffer &commandBuffer, uint32_t geometryPass) {
  for (const auto &[first, count] : cpuVisibleSlotRuns) {
    drawClusters(commandBuffer, geometryPass, count * gpu::CLUSTERS_PER_CHUNK, gpu::DEBUG_TINT_CPU,
                 first * gpu::CLUSTERS_PER_CHUNK);
  }
}

void VulkanEngine::drawLodClusters(vk::raii::CommandBuffer &commandBuffer, uint32_t geometryPass) {
  // finalizeWork wrote the group count from the work slot high water. Clusters past it (the folded grid overshoots)
  // are zero, so the bound is just the buffer.
  pushGeometry(commandBuffer, geometryPass, workPoolCapacity * gpu::CLUSTERS_PER_CHUNK, gpu::DEBUG_TINT_LOD);
  commandBuffer.drawMeshTasksIndirectEXT(*workPoolBuffer, WORK_POOL_TASK_ARGS_OFFSET, 1,
                                         sizeof(vk::DrawMeshTasksIndirectCommandEXT));
}

void VulkanEngine::drawCpuSmooth(vk::raii::CommandBuffer &commandBuffer, uint32_t geometryPass) {
  const bool cutoutPass = geometryPass == gpu::GEOMETRY_PASS_CUTOUT;
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, wireframeEnabled ? *smoothWireframePipeline
                                                               : cutoutPass     ? *smoothCutoutPipeline
                                                                                : *smoothPipeline);
  commandBuffer.bindIndexBuffer(*quadIndexBuffer, 0, vk::IndexType::eUint16);
  commandBuffer.bindVertexBuffers(0, {*cpuSmoothVertexBuffer}, {vk::DeviceSize{0}});
  for (const auto &[columnKey, column] : cpuColumns) {
    if (!column.visible) {
      continue;
    }
    for (const CpuChunkAllocation &chunk : column.chunks) {
      const uint32_t first = cutoutPass ? chunk.smoothOpaqueCount : 0u;
      const uint32_t end = cutoutPass ? chunk.smoothCount : chunk.smoothOpaqueCount;
      if (first == end || chunk.slot >= cpuSlotVisible.size() || cpuSlotVisible[chunk.slot] == 0u) {
        continue;
      }
      pushGeometry(commandBuffer, geometryPass, 0u, gpu::DEBUG_TINT_CPU, 0u,
                   {column.cx * CHUNK_SIZE, chunk.cy * CHUNK_SIZE, column.cz * CHUNK_SIZE});
      const uint32_t quadCount = (end - first) / 4u;
      for (uint32_t quad = 0; quad < quadCount; quad += VERTEX_QUADS_PER_INSTANCE) {
        const uint32_t count = std::min(quadCount - quad, VERTEX_QUADS_PER_INSTANCE);
        commandBuffer.drawIndexed(count * 6u, 1, 0, static_cast<int32_t>(chunk.smoothOffset + first + quad * 4u), 0);
      }
    }
  }
  bindMeshPipeline(commandBuffer, geometryPass);
}

void VulkanEngine::drawLodSmooth(vk::raii::CommandBuffer &commandBuffer, uint32_t instanceCount) {
  if (instanceCount == 0u) {
    return;
  }
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics,
                             wireframeEnabled ? *smoothLodWireframePipeline : *smoothLodPipeline);
  commandBuffer.bindIndexBuffer(*lodGridIndexBuffer, 0, vk::IndexType::eUint16);
  commandBuffer.bindVertexBuffers(0, {*smoothLodInstanceBuffers[frameIndex]}, {vk::DeviceSize{0}});
  pushGeometry(commandBuffer, gpu::GEOMETRY_PASS_OPAQUE, 0u, gpu::DEBUG_TINT_LOD);
  commandBuffer.drawIndexed(LOD_GRID_INDEX_COUNT, instanceCount, 0, 0, 0);
  bindMeshPipeline(commandBuffer, gpu::GEOMETRY_PASS_OPAQUE);
}

void VulkanEngine::recordWaterPass(vk::raii::CommandBuffer &commandBuffer) {
  // Opaque -> water pass: the depth resolve becomes a shader input (water fog, Hi-Z), and the MSAA targets' stores
  // complete before the water pass loads them.
  const vk::ImageMemoryBarrier2 opaqueDepthReady{.srcStageMask = kColorOutputStage,
                                                 .srcAccessMask = kColorWrite,
                                                 .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader |
                                                                 vk::PipelineStageFlagBits2::eComputeShader,
                                                 .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
                                                 .oldLayout = vk::ImageLayout::eDepthAttachmentOptimal,
                                                 .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
                                                 .image = *resolvedDepthImage,
                                                 .subresourceRange = {vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1}};
  const vk::MemoryBarrier2 attachmentsStored{
      .srcStageMask = kColorOutputStage | vk::PipelineStageFlagBits2::eLateFragmentTests,
      .srcAccessMask = kColorWrite | vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
      .dstStageMask = kColorOutputStage | vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                      vk::PipelineStageFlagBits2::eLateFragmentTests,
      .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentRead | kColorWrite |
                       vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                       vk::AccessFlagBits2::eDepthStencilAttachmentWrite};
  commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1,
                                                    .pMemoryBarriers = &attachmentsStored,
                                                    .imageMemoryBarrierCount = 1,
                                                    .pImageMemoryBarriers = &opaqueDepthReady});

  const std::array<vk::RenderingAttachmentInfo, 2> waterAttachments{
      {{.imageView = multisampleColorImageView,
        .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
        .resolveMode = vk::ResolveModeFlagBits::eAverage,
        .resolveImageView = sceneColorImageView,
        .resolveImageLayout = vk::ImageLayout::eColorAttachmentOptimal,
        .loadOp = vk::AttachmentLoadOp::eLoad,
        .storeOp = vk::AttachmentStoreOp::eDontCare},
       {.imageView = multisampleMotionImageView,
        .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
        .resolveMode = vk::ResolveModeFlagBits::eAverage,
        .resolveImageView = motionImageView,
        .resolveImageLayout = vk::ImageLayout::eColorAttachmentOptimal,
        .loadOp = vk::AttachmentLoadOp::eLoad,
        .storeOp = vk::AttachmentStoreOp::eDontCare}}};
  // Depth-tested, never written: nothing after this pass reads the MSAA depth.
  const vk::RenderingAttachmentInfo waterDepthAttachment{.imageView = depthImageView,
                                                         .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
                                                         .loadOp = vk::AttachmentLoadOp::eLoad,
                                                         .storeOp = vk::AttachmentStoreOp::eDontCare};
  commandBuffer.beginRendering(
      vk::RenderingInfo{.renderArea = {.offset = {0, 0}, .extent = swapChainExtent},
                        .layerCount = 1,
                        .colorAttachmentCount = static_cast<uint32_t>(waterAttachments.size()),
                        .pColorAttachments = waterAttachments.data(),
                        .pDepthAttachment = &waterDepthAttachment});
  commandBuffer.setViewport(0, flippedViewport(swapChainExtent));
  commandBuffer.setScissor(0, fullScissor(swapChainExtent));

  // Translucent pass (ocean): blended over and depth-tested against every opaque draw. Wireframe draws no water.
  if (!wireframeEnabled) {
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *waterPipeline);
    commandBuffer.setCullMode(vk::CullModeFlagBits::eNone);
    if (terrainView != TerrainView::RealOnly) {
      commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipelineLayout, 0,
                                       *gpuTranslucentDescriptorSets[frameIndex], nullptr);
      drawLodClusters(commandBuffer, gpu::GEOMETRY_PASS_TRANSLUCENT);
    }
    if (terrainView != TerrainView::LodOnly && cpuChunkSlots.highWater() != 0u) {
      commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipelineLayout, 0,
                                       *cpuTranslucentDescriptorSets[frameIndex], nullptr);
      drawCpuClusters(commandBuffer, gpu::GEOMETRY_PASS_TRANSLUCENT);
    }
  }
  recordOutline(commandBuffer);
  commandBuffer.endRendering();
}

void VulkanEngine::recordTaaPass(vk::raii::CommandBuffer &commandBuffer, uint32_t imageIndex) {
  const auto fragmentStage = vk::PipelineStageFlagBits2::eFragmentShader;
  transitionImageLayout(*sceneColorImage, vk::ImageLayout::eColorAttachmentOptimal,
                        vk::ImageLayout::eShaderReadOnlyOptimal, kColorWrite, vk::AccessFlagBits2::eShaderRead,
                        kColorOutputStage, fragmentStage, vk::ImageAspectFlagBits::eColor);
  transitionImageLayout(*motionImage, vk::ImageLayout::eColorAttachmentOptimal, vk::ImageLayout::eShaderReadOnlyOptimal,
                        kColorWrite, vk::AccessFlagBits2::eShaderRead, kColorOutputStage, fragmentStage,
                        vk::ImageAspectFlagBits::eColor);

  const vk::RenderingAttachmentInfo taaOutputAttachment{.imageView = swapChainImageViews[imageIndex],
                                                        .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                                        .loadOp = vk::AttachmentLoadOp::eDontCare,
                                                        .storeOp = vk::AttachmentStoreOp::eStore};
  const vk::RenderingAttachmentInfo historyOutputAttachment{.imageView = taaHistoryImageViews[taaHistoryWriteIndex],
                                                            .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                                            .loadOp = vk::AttachmentLoadOp::eDontCare,
                                                            .storeOp = vk::AttachmentStoreOp::eStore};
  const std::array<vk::RenderingAttachmentInfo, 2> taaAttachments{taaOutputAttachment, historyOutputAttachment};
  const vk::RenderingInfo taaRenderingInfo{.renderArea = {.offset = {0, 0}, .extent = swapChainExtent},
                                           .layerCount = 1,
                                           .colorAttachmentCount = static_cast<uint32_t>(taaAttachments.size()),
                                           .pColorAttachments = taaAttachments.data()};
  commandBuffer.beginRendering(taaRenderingInfo);
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *taaPipeline);
  commandBuffer.setViewport(0, flippedViewport(swapChainExtent));
  commandBuffer.setScissor(0, fullScissor(swapChainExtent));
  const uint32_t historyReadIndex = 1u - taaHistoryWriteIndex;
  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *taaPipelineLayout, 0,
                                   *taaDescriptorSets[historyReadIndex], nullptr);
  const gpu::TaaParams taaParams{
      {1.0f / static_cast<float>(swapChainExtent.width), 1.0f / static_cast<float>(swapChainExtent.height)},
      (TAA_ENABLED ? gpu::TAA_FLAG_ENABLED : 0u) | (TAA_ENABLED && taaHistoryValid ? gpu::TAA_FLAG_HISTORY_VALID : 0u),
      TAA_DEPTH_REJECTION_THRESHOLD};
  commandBuffer.pushConstants(*taaPipelineLayout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(taaParams), &taaParams);
  commandBuffer.draw(3, 1, 0, 0);
  commandBuffer.endRendering();
}

void VulkanEngine::recordPresentTransition(uint32_t imageIndex) {
  // The screenshot copy leaves the image transfer-source; otherwise the overlay last wrote it as a color attachment.
  if (screenshotCaptureThisFrame) {
    transitionImageLayout(swapChainImages[imageIndex], vk::ImageLayout::eTransferSrcOptimal,
                          vk::ImageLayout::ePresentSrcKHR, {}, {}, vk::PipelineStageFlagBits2::eTransfer,
                          vk::PipelineStageFlagBits2::eBottomOfPipe, vk::ImageAspectFlagBits::eColor);
  } else {
    transitionImageLayout(swapChainImages[imageIndex], vk::ImageLayout::eColorAttachmentOptimal,
                          vk::ImageLayout::ePresentSrcKHR, kColorWrite, {}, kColorOutputStage,
                          vk::PipelineStageFlagBits2::eBottomOfPipe, vk::ImageAspectFlagBits::eColor);
  }
}

void VulkanEngine::recordChunkCompute(vk::raii::CommandBuffer &commandBuffer) {
  const bool remesh = chunkBuffersDirty;
  // A full rebuild starts from an empty buffer, so it leaves nothing to compact.
  const bool compact = compactQuadsPending && !(remesh && remeshPlan.fullRebuild);
  compactQuadsPending = false;
  if (!remesh && !compact) {
    return;
  }

  vk::MemoryBarrier2 beforeWrite{
      .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eTaskShaderEXT |
                      vk::PipelineStageFlagBits2::eMeshShaderEXT | vk::PipelineStageFlagBits2::eVertexShader |
                      vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eDrawIndirect,
      .srcAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
                       vk::AccessFlagBits2::eIndirectCommandRead,
      .dstStageMask = vk::PipelineStageFlagBits2::eTransfer | vk::PipelineStageFlagBits2::eComputeShader,
      .dstAccessMask = vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eShaderWrite};
  commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &beforeWrite});
  const auto computeAfterCompute = [&] {
    vk::MemoryBarrier2 barrier{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                               .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
                               .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                               .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite};
    commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
  };

  if (remesh && remeshPlan.fullRebuild) {
    // Every slot is new: start from an empty quad buffer and clusters with no quads.
    commandBuffer.fillBuffer(*quadCountBuffer, 0, 2u * sizeof(uint32_t), 0);
    commandBuffer.fillBuffer(*quadClusterBuffer, 0, vk::WholeSize, 0);
    commandBuffer.fillBuffer(*waterClusterBuffer, 0, vk::WholeSize, 0);
    vk::MemoryBarrier2 clearDone{.srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                 .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                                 .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                 .dstAccessMask =
                                     vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite};
    commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &clearDone});
  }

  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *chunkComputePipelineLayout, 0,
                                   *chunkComputeDescriptorSets[frameIndex], nullptr);
  // Without a remesh this frame, remeshPlan is the last one (already done): run none of its passes.
  const gpu::ChunkComputeParams computeParams{
      .horizontalChunkCount = remesh ? static_cast<uint32_t>(remeshPlan.newColumns.size()) : 0u,
      .retireCount = remesh ? static_cast<uint32_t>(remeshPlan.retiredColumns.size()) : 0u,
      .workPoolCapacity = workPoolCapacity,
      .oceanBlock = oceanBlockId,
      .layerBlocks = terrainLayerBlocks,
      .layerFillerBlocks = terrainLayerFillerBlocks,
      .layerDeepBlocks = terrainLayerDeepBlocks,
      .zBase = 0u,
      .logBlock = treeLogBlock,
      .leavesBlock = treeLeavesBlock,
      .overrideMask = overrideIndexMask[frameIndex],
      .worldSalt = vegetation::gWorldSalt};
  commandBuffer.pushConstants(*chunkComputePipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(computeParams),
                              &computeParams);
  // One item per Z group, split into batches under the device's Z group limit, each pushing its first item as zBase.
  // Ends with zBase back at 0.
  if (maxComputeGroupsZ == 0u) { // queried once: getProperties() copies the whole ~800-byte properties struct
    maxComputeGroupsZ = std::min(physicalDevice.getProperties().limits.maxComputeWorkGroupCount[2], 65535u);
  }
  const uint32_t maxGroupsZ = maxComputeGroupsZ;
  const auto pushZBase = [&](const uint32_t &zBase) {
    commandBuffer.pushConstants(*chunkComputePipelineLayout, vk::ShaderStageFlagBits::eCompute,
                                offsetof(gpu::ChunkComputeParams, zBase), sizeof(zBase), &zBase);
  };
  const auto dispatchBatchedZ = [&](uint32_t groupsX, uint32_t groupsY, uint32_t items) {
    for (uint32_t base = 0; base < items; base += maxGroupsZ) {
      if (base != 0u) {
        pushZBase(base);
      }
      commandBuffer.dispatch(groupsX, groupsY, std::min(items - base, maxGroupsZ));
    }
    if (items > maxGroupsZ) {
      pushZBase(0u);
    }
  };
  // finalizeWork's arguments, read by the next indirect dispatch.
  const auto indirectAfterCompute = [&] {
    vk::MemoryBarrier2 barrier{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                               .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
                               .dstStageMask = vk::PipelineStageFlagBits2::eDrawIndirect |
                                               vk::PipelineStageFlagBits2::eComputeShader,
                               .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead |
                                                vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite};
    commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
  };

  if (remesh && remeshPlan.fullRebuild) {
    // Every work slot back on the free stack (no column holds one after the clears above).
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *initWorkPoolPipeline);
    commandBuffer.dispatch(groupCount(workPoolCapacity, 256u), 1, 1);
    indirectAfterCompute(); // also resets the high water that compactQuads / finalizeWork read
  }
  // Retire before allocating: new columns may reuse the freed work slots. Retired clusters drop to zero quads, so
  // compactQuads (which walks every slot below the high water) skips them.
  if (computeParams.retireCount != 0u) {
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *retireWorkPipeline);
    dispatchBatchedZ(gpu::CLUSTERS_PER_CHUNK, static_cast<uint32_t>(world::kMaxColumnChunks),
                     computeParams.retireCount);
    computeAfterCompute();
  }
  if (compact) {
    // QuadCount[0] restarts at 0 and compactQuads bumps it to the packed size; QuadCount[1] (live) is unchanged.
    vk::MemoryBarrier2 countWritable{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                     .dstAccessMask = vk::AccessFlagBits2::eTransferWrite};
    commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &countWritable});
    commandBuffer.fillBuffer(*quadCountBuffer, 0, sizeof(uint32_t), 0);
    vk::MemoryBarrier2 countCleared{.srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                    .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                    .dstAccessMask =
                                        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite};
    commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &countCleared});
    // Pack the live work slots below the live count first, so the high water drops back to it.
    const uint32_t poolGroups = groupCount(workPoolCapacity, 256u);
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *collectRelocationsPipeline);
    commandBuffer.dispatch(poolGroups, 1, 1);
    computeAfterCompute();
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *relocateSlotsPipeline);
    commandBuffer.dispatch(poolGroups, 1, 1);
    computeAfterCompute();
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *rebuildFreeStackPipeline);
    commandBuffer.dispatch(poolGroups, 1, 1);
    computeAfterCompute();
    // Indirect args from the last finalizeWork (old high water); slots past the new one are empty now.
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *compactQuadsPipeline);
    commandBuffer.dispatchIndirect(*workPoolBuffer, WORK_POOL_COMPACT_ARGS_OFFSET);
    computeAfterCompute();
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *copyCompactedQuadsPipeline);
    commandBuffer.dispatch(COPY_COMPACTED_GROUPS, 1, 1);
    computeAfterCompute();
  }
  if (computeParams.horizontalChunkCount != 0u) {
    // Noise once per column: heights plus their range per group...
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *generateHeightsPipeline);
    dispatchBatchedZ(HEIGHT_GROUPS_PER_COLUMN, 1, computeParams.horizontalChunkCount);
    computeAfterCompute();
    // ...then only the vertical chunks those heights reach get work slots and meshColumns items.
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *allocateWorkPipeline);
    commandBuffer.dispatch(groupCount(computeParams.horizontalChunkCount, 64u), 1, 1);
    computeAfterCompute();
  }
  // Also after a compaction alone: the high water may have dropped, and the relocation counters need resetting.
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *finalizeWorkPipeline);
  commandBuffer.dispatch(1, 1, 1);
  indirectAfterCompute();
  if (remesh) {
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *meshColumnsPipeline);
    // One 8x8-column tile (one QuadCluster) per group; 2 or 4 tiles per group measured the same or slower.
    commandBuffer.dispatchIndirect(*workPoolBuffer, WORK_POOL_MESH_ARGS_OFFSET);
  }

  vk::MemoryBarrier2 quadCountReady{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                    .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                    .dstAccessMask = vk::AccessFlagBits2::eShaderRead};
  commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &quadCountReady});
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *resetNewWorkPipeline);
  commandBuffer.dispatch(1, 1, 1);

  vk::MemoryBarrier2 meshReadyBarrier{
      .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
      .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
      .dstStageMask = vk::PipelineStageFlagBits2::eTaskShaderEXT | vk::PipelineStageFlagBits2::eMeshShaderEXT |
                      vk::PipelineStageFlagBits2::eVertexShader | vk::PipelineStageFlagBits2::eDrawIndirect,
      .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eIndirectCommandRead};
  commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &meshReadyBarrier});

  // Quad counts back to the CPU (read once this frame's fence signals) to decide on compaction.
  vk::MemoryBarrier2 countReadable{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                   .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
                                   .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                   .dstAccessMask = vk::AccessFlagBits2::eTransferRead};
  commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &countReadable});
  commandBuffer.copyBuffer(*quadCountBuffer, *quadCountReadbackBuffers[frameIndex],
                           vk::BufferCopy{0, READBACK_APPENDED_QUADS * sizeof(uint32_t), 2u * sizeof(uint32_t)});
  commandBuffer.copyBuffer(*workPoolBuffer, *quadCountReadbackBuffers[frameIndex],
                           vk::BufferCopy{0, READBACK_WORK_POOL * sizeof(uint32_t),
                                          READBACK_WORK_POOL_UINTS * sizeof(uint32_t)});
  if (compact || (remesh && remeshPlan.fullRebuild)) {
    ++quadCountEpoch; // counts read back from earlier frames predate this
  }
  quadCountReadbackPending[frameIndex] = true;
  quadCountReadbackEpoch[frameIndex] = quadCountEpoch;
  chunkBuffersDirty = false;
}

void VulkanEngine::transitionImageLayout(vk::Image image, vk::ImageLayout oldLayout, vk::ImageLayout newLayout,
                                         vk::AccessFlags2 srcAccessMask, vk::AccessFlags2 dstAccessMask,
                                         vk::PipelineStageFlags2 srcStageMask, vk::PipelineStageFlags2 dstStageMask,
                                         vk::ImageAspectFlags aspectMask) {
  vk::ImageMemoryBarrier2 barrier = {
      .srcStageMask = srcStageMask,
      .srcAccessMask = srcAccessMask,
      .dstStageMask = dstStageMask,
      .dstAccessMask = dstAccessMask,
      .oldLayout = oldLayout,
      .newLayout = newLayout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange = {
          .aspectMask = aspectMask, .baseMipLevel = 0, .levelCount = 1, .baseArrayLayer = 0, .layerCount = 1}};
  vk::DependencyInfo dependency = {
      .dependencyFlags = {}, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier};
  commandBuffers[frameIndex].pipelineBarrier2(dependency);
}

void VulkanEngine::updateOverridePages(uint32_t currentImage) {
  if (remeshPlan.fullRebuild) {
    for (uint32_t slot = 0; slot < chunkSlots.columnSlotCount(); ++slot) {
      overridePool.release(slot, frameNumber);
    }
  }
  for (const uint32_t slot : remeshPlan.retiredColumns) {
    overridePool.release(slot, frameNumber);
  }
  if (!editedLod->empty()) {
    for (const uint32_t slot : remeshPlan.newColumns) {
      const world::ChunkLod &tile = chunkSlots.slotCoords()[slot];
      std::vector<lod::Page> pages = editedLod->tilePages(tile.lod, tile.x, tile.z);
      if (pages.empty()) {
        continue;
      }
      std::vector<lod::Page> heights = editedLod->tileHeightPages(tile.lod, tile.x, tile.z);
      pages.insert(pages.end(), std::make_move_iterator(heights.begin()), std::make_move_iterator(heights.end()));
      if (!overridePool.assign(slot, pages, frameNumber) && !overridePoolFullWarned) {
        overridePoolFullWarned = true;
        std::cerr << "edited-voxel page pool full: some distant edits are not drawn\n";
      }
    }
  }
  for (auto &[offset, words] : overridePool.takeUploads()) {
    std::memcpy(overridePageMapped + offset, words.data(), words.size() * sizeof(uint32_t));
  }
  const std::vector<lod::IndexEntry> &index = overridePool.index();
  if (overrideIndexVersion[currentImage] != overridePool.indexVersion()) {
    overrideIndexVersion[currentImage] = overridePool.indexVersion();
    std::memcpy(overrideIndexMapped[currentImage], index.data(),
                std::min<size_t>(index.size(), OVERRIDE_INDEX_ENTRIES) * sizeof(lod::IndexEntry));
  }
  overrideIndexMask[currentImage] = overridePool.indexMask();
}

float VulkanEngine::advanceFrameClock() {
  const auto now = std::chrono::steady_clock::now();
  lastFrameDeltaSeconds = std::chrono::duration<float>(now - lastFrameTime).count();
  lastFrameTime = now;
  return lastFrameDeltaSeconds;
}

VulkanEngine::FrameView VulkanEngine::frameView() {
  const Camera &camera = game->camera();
  FrameView frame;
  const glm::dvec3 eye = game->player().eyePosition();
  frame.eye = glm::vec3(eye);
  frame.view = camera.view(frame.eye);
  frame.renderOrigin = renderOriginFor(eye);
  frame.eyeRelative = glm::vec3(eye - glm::dvec3(frame.renderOrigin));
  frame.relativeView = camera.view(frame.eyeRelative);
  frame.front = camera.front();
  const bool zoomed = glfwGetKey(window, GLFW_KEY_C) == GLFW_PRESS;
  // LODs and the clipmap use the unwidened FOV, so the sprint FOV animation doesn't rebuild the clipmap every frame.
  frame.fov = zoomed ? 2.0f * std::atan(std::tan(BASE_FOV_RADIANS * 0.5f) * 0.5f) : BASE_FOV_RADIANS;
  frame.projectionFov = frame.fov * game->player().fovMultiplier();
  const float fov = frame.fov;
  if (fov != cachedLodFov || swapChainExtent.width != cachedLodExtent.width ||
      swapChainExtent.height != cachedLodExtent.height) {
    lodDistanceSquared =
        initializeLodDistanceSquared(TARGET_SCREEN_PERCENTAGE, fov, {swapChainExtent.width, swapChainExtent.height});
    baseLodDistanceSquared = initializeLodDistanceSquared(TARGET_SCREEN_PERCENTAGE, BASE_FOV_RADIANS,
                                                          {swapChainExtent.width, swapChainExtent.height});
    cachedLodFov = fov;
    cachedLodExtent = swapChainExtent;
  }
  const glm::vec3 worldUp{0.0f, 1.0f, 0.0f};
  frame.right = glm::normalize(glm::cross(frame.front, worldUp));
  frame.up = glm::normalize(glm::cross(frame.right, frame.front));
  frame.aspectRatio = static_cast<float>(swapChainExtent.width) / static_cast<float>(swapChainExtent.height);
  return frame;
}

void VulkanEngine::updateTerrainStreaming(const FrameView &frame, uint32_t currentImage) {
  const glm::vec3 &eye = frame.eye;
  // Hysteresis of half a chunk so hovering at the threshold doesn't flip the hand-over every frame.
  std::optional<cpuworld::ChunkXZ> clipmapCpuCenter = cpuAdvertisedCenter;
  if (clipmapCpuCenter) {
    const glm::vec3 &lodEye = frozenLodView ? frozenLodEye : eye;
    const float heightAbove = lodEye.y - static_cast<float>(cpuWorld->squareTopY(*clipmapCpuCenter));
    constexpr float hideAbove = static_cast<float>(world::kCpuHideHeightChunks * CHUNK_SIZE);
    cpuHiddenByHeight = heightAbove > (cpuHiddenByHeight ? hideAbove - CHUNK_SIZE * 0.5f : hideAbove);
    if (cpuHiddenByHeight) {
      clipmapCpuCenter.reset();
    }
  }
  const ClipmapView clipmapView{{eye.x, eye.y, eye.z},
                                {frame.front.x, frame.front.y, frame.front.z},
                                {frame.right.x, frame.right.y, frame.right.z},
                                {frame.up.x, frame.up.y, frame.up.z},
                                lodDistanceSquared,
                                baseLodDistanceSquared,
                                frame.fov,
                                frame.aspectRatio,
                                false, // the task shader culls the clipmap's clusters
                                clipmapCpuCenter};
  if (lodFreezeRequested && !frozenLodView) {
    frozenLodView = clipmapView;
    frozenLodEye = eye;
    frozenCullMvpValid = false;
  } else if (!lodFreezeRequested) {
    frozenLodView.reset();
  }
  updateVisibleClipmap(frozenLodView ? *frozenLodView : clipmapView);
  updateCpuWorld(frozenLodView ? frozenLodEye : eye, currentImage);
  for (const auto &pyramid : pyramidBuilder->take()) {
    editedLod->set(pyramid);
    chunkBuffersDirty = true; // tiles reading it get a new epoch and regenerate
  }
  overridePool.collect(frameNumber > MAX_FRAMES_IN_FLIGHT ? frameNumber - MAX_FRAMES_IN_FLIGHT - 1u : 0u);
  if (chunkBuffersDirty) {
    // Tiles reading edited voxels (their own or across a border) carry an epoch, so edits regenerate exactly them.
    std::vector<uint64_t> epochs;
    if (!editedLod->empty()) {
      epochs.reserve(visibleChunkSet.size());
      for (const world::ChunkLod &tile : visibleChunkSet) {
        epochs.push_back(editedLod->epoch(tile.x - 1, tile.z - 1, tile.x + tile.scale + 1, tile.z + tile.scale + 1));
      }
    }
    remeshPlan = chunkSlots.update(visibleChunkSet, visibleChunkNeighborLods, forceFullRebuild,
                                   editedLod->empty() ? nullptr : &epochs);
    forceFullRebuild = false;
    updateOverridePages(currentImage);
    // Slot-indexed column data is rewritten whole: this frame's copy is the one the remesh reads.
    std::memcpy(chunkCoordinateBuffersMapped[currentImage], chunkSlots.slotCoords().data(),
                chunkSlots.columnSlotCount() * sizeof(world::ChunkLod));
    std::memcpy(chunkNeighborLodBuffersMapped[currentImage], chunkSlots.slotNeighborLods().data(),
                chunkSlots.columnSlotCount() * sizeof(uint32_t));
    std::memcpy(columnListBuffersMapped[currentImage], remeshPlan.newColumns.data(),
                remeshPlan.newColumns.size() * sizeof(uint32_t));
    std::memcpy(retireListBuffersMapped[currentImage], remeshPlan.retiredColumns.data(),
                remeshPlan.retiredColumns.size() * sizeof(uint32_t));
  }
}

void VulkanEngine::writeSceneUniforms(const FrameView &frame, uint32_t currentImage) {
  const glm::vec3 &eye = frame.eye;
  gpu::SceneUniforms ubo{};
  constexpr float nearPlane = NEAR_PLANE;
  constexpr float farPlane = FAR_PLANE;
  // Reverse-Z (near and far swapped: depth 1 at near, 0 at far) keeps float depth precision out to the far plane;
  // standard Z z-fought past a few thousand blocks. Explicitly ZO: glm's default -1..1 (GLM_FORCE_DEPTH_ZERO_TO_ONE
  // is not set) with swapped planes would put everything past the near plane at negative depth.
  glm::mat4 proj = glm::perspectiveRH_ZO(frame.projectionFov, frame.aspectRatio, farPlane, nearPlane);
  const uint32_t jitterSample = (taaJitterIndex++ % kTaaJitterSamples) + 1u; // Halton index 0 is the origin
  const float jitterX = TAA_ENABLED ? (halton(jitterSample, 2u) - 0.5f) * TAA_JITTER_PIXELS : 0.0f;
  const float jitterY = TAA_ENABLED ? (halton(jitterSample, 3u) - 0.5f) * TAA_JITTER_PIXELS : 0.0f;
  proj[2][0] -= 2.0f * jitterX / static_cast<float>(swapChainExtent.width);
  proj[2][1] += 2.0f * jitterY / static_cast<float>(swapChainExtent.height);
  const glm::mat4 worldMvp = proj * frame.view;
  ubo.mvp = proj * frame.relativeView;
  ubo.renderOrigin = glm::ivec4(frame.renderOrigin, 0);
  renderOrigin = frame.renderOrigin;
  if (previousMvpValid) {
    // A point relative to this frame's origin sits at p + (origin - previousOrigin) relative to the last one's. The
    // shift is a whole number of blocks, so it is exact in float.
    const glm::vec3 originShift(frame.renderOrigin - previousRenderOrigin);
    ubo.previousMvp = previousMvp * glm::translate(glm::mat4(1.0f), originShift);
  } else {
    ubo.previousMvp = ubo.mvp;
  }
  const glm::mat4 previousWorld = previousMvpValid ? previousWorldMvp : worldMvp;
  ubo.renderSize = {static_cast<float>(swapChainExtent.width), static_cast<float>(swapChainExtent.height)};
  ubo.lodAoLighteningPerLevel = LOD_AO_LIGHTENING_PER_LEVEL;
  ubo.contourMode = contourEnabled ? 1u : 0u;
  // far_tint fades in over [LOD 2, LOD 4) distance, so LOD 3 trees sit mid-fade and no LOD seam shows a step.
  ubo.farTintStart = std::sqrt(lodDistanceSquared[2]);
  const worldgen::Layers &layers = worldgen::activeLayers();
  ubo.layerHeights = glm::vec4(static_cast<float>(layers.heights[0]), static_cast<float>(layers.heights[1]),
                               static_cast<float>(layers.heights[2]), 0.0f);
  ubo.layerDither = glm::vec4(layers.dither[0], layers.dither[1], layers.dither[2], 0.0f);
  ubo.nearPlane = nearPlane;
  ubo.farPlane = farPlane;
  // w: seconds for texture animation and fake waves, wrapped so a float keeps millisecond precision.
  ubo.cameraPosition = glm::vec4(frame.eyeRelative, static_cast<float>(std::fmod(glfwGetTime(), 3600.0)));
  // z: 1 while the camera is inside an ocean cell (underwater fog in fragMain).
  cameraUnderwater =
      cpuWorld->blockId(static_cast<int32_t>(std::floor(eye.x)), static_cast<int32_t>(std::floor(eye.y)),
                        static_cast<int32_t>(std::floor(eye.z))) == oceanBlockId;
  // Border fog end: the clipmap radius less its allowed lag (stale cover) and some slack, so its edge stays fogged.
  const float borderFogEnd =
      kClipmapRadius - kClipmapStaleCover.maxPositionDelta - static_cast<float>(CHUNK_SIZE) * kBorderFogSlackChunks;
  ubo.viewRayScale = {1.0f / proj[0][0], 1.0f / proj[1][1], cameraUnderwater ? 1.0f : 0.0f, borderFogEnd};
  if (!hzbOcclusionEnabled) {
    hzbValid = false;
  }
  ubo.hzbParams = {static_cast<float>(hzbSize.width), static_cast<float>(hzbSize.height),
                   static_cast<float>(hzbMipCount), hzbValid ? 1.0f : 0.0f};
  // Culling stays in world space, like the cluster bounds it tests (conservative: it tolerates the rounding).
  if (frozenLodView) {
    if (!frozenCullMvpValid) {
      frozenCullMvp = worldMvp;
      frozenHzbMvp = previousWorld;
      frozenCullMvpValid = true;
    }
    ubo.cullMvp = frozenCullMvp;
    ubo.cullCameraPosition = glm::vec4(frozenLodEye, 0.0f);
    ubo.cullPreviousMvp = frozenHzbMvp; // recordHzb is skipped while frozen: the Hi-Z keeps the frozen view's depth
  } else {
    ubo.cullMvp = worldMvp;
    ubo.cullCameraPosition = glm::vec4(eye, 0.0f);
    ubo.cullPreviousMvp = previousWorld;
  }
  cullMvpCpu = ubo.cullMvp;

  std::memcpy(uniformBuffersMapped[currentImage], &ubo, sizeof(ubo));
  previousMvp = ubo.mvp;
  previousWorldMvp = worldMvp;
  previousRenderOrigin = frame.renderOrigin;
  previousMvpValid = true;
}

void VulkanEngine::applyQuadCountReadback() {
  if (!quadCountReadbackPending[frameIndex]) {
    return;
  }
  quadCountReadbackPending[frameIndex] = false;
  const uint32_t *readback = quadCountReadbackMapped[frameIndex];
  const uint32_t *workPool = readback + READBACK_WORK_POOL;
  const uint32_t appended = readback[READBACK_APPENDED_QUADS];
  const uint32_t live = readback[READBACK_LIVE_QUADS];
  const uint32_t freeSlots = workPool[gpu::WORK_POOL_FREE_TOP];
  const uint32_t slotHighWater = workPool[gpu::WORK_POOL_HIGH_WATER];
  const uint32_t workPoolOverflow = workPool[gpu::WORK_POOL_OVERFLOW];
  const uint32_t liveSlots = workPoolCapacity > freeSlots ? workPoolCapacity - freeSlots : 0u;
  // Retired slots leave holes the draw and compaction still walk; pack once they pass 1/4 of the live slots.
  const bool slotsSparse = slotHighWater > liveSlots + liveSlots / 4u + 1024u;
  const uint32_t deadQuads = appended > live ? appended - live : 0u;
  const bool garbageHeavy = deadQuads > live && deadQuads > REBUILD_MIN_DEAD_QUADS;
  const bool nearlyFull = appended > gpu::MAX_QUAD_COUNT / 4u * 3u && live < gpu::MAX_QUAD_COUNT / 2u;
  if (quadCountReadbackEpoch[frameIndex] != quadCountEpoch) {
    // Recorded before the last compaction or rebuild: these counts no longer describe QuadBuffer.
  } else if (workPoolOverflow != 0u) {
    // allocateWork ran dry and dropped chunks. Failed pops still took their count off the stack top, so
    // capacity - top (top gone negative) is everything asked for.
    const int64_t stackTop = static_cast<int32_t>(freeSlots);
    growWorkPool(static_cast<uint64_t>(std::max<int64_t>(int64_t{workPoolCapacity} - stackTop, 0)));
  } else if (appended > gpu::MAX_QUAD_COUNT) {
    // Quads past the end were dropped (holes). Warn once: a set that doesn't fit rebuilds every frame.
    if (!quadOverflowWarned) {
      std::cerr << "QuadBuffer overflow: " << appended << " quads > capacity " << gpu::MAX_QUAD_COUNT
                << "; some chunks are missing\n";
      quadOverflowWarned = true;
    }
    forceFullRebuild = true;
    chunkBuffersDirty = true;
  } else if (garbageHeavy || nearlyFull || slotsSparse) {
    compactQuadsPending = true;
  }
}

void VulkanEngine::drawFrame() {
  if (!worldStarted) {
    drawMenuFrame();
    return;
  }
  ++frameNumber;
  // The simulation needs no GPU state: run it before waiting on the fence and the swapchain, so it overlaps them.
  game->tick(advanceFrameClock()); // before updateTerrainStreaming, which uploads the chunks edits remeshed
  markCpuStage(CPU_GAME);
  // inFlightFences, presentCompleteSemaphores and commandBuffers are indexed by frameIndex; renderFinishedSemaphores
  // by imageIndex.
  const auto fenceResult = device.waitForFences(*inFlightFences[frameIndex], vk::True, UINT64_MAX);
  if (fenceResult != vk::Result::eSuccess) {
    throw std::runtime_error("failed to wait for fence!");
  }
  markCpuStage(CPU_FENCE);
  collectGpuTimestamps();
  applyQuadCountReadback();

  const auto [acquireResult, imageIndex] =
      swapChain.acquireNextImage(UINT64_MAX, *presentCompleteSemaphores[frameIndex], nullptr);
  markCpuStage(CPU_ACQUIRE);
  if (acquireResult == vk::Result::eErrorOutOfDateKHR) {
    recreateSwapChain();
    return;
  }
  if (acquireResult != vk::Result::eSuccess && acquireResult != vk::Result::eSuboptimalKHR) {
    assert(acquireResult == vk::Result::eTimeout || acquireResult == vk::Result::eNotReady);
    throw std::runtime_error("failed to acquire swap chain image!");
  }
  const FrameView frame = frameView();
  updateTerrainStreaming(frame, frameIndex);
  writeSceneUniforms(frame, frameIndex);
  markCpuStage(CPU_UPDATE);

  // Reset only once work is sure to be submitted.
  device.resetFences(*inFlightFences[frameIndex]);

  commandBuffers[frameIndex].reset();
  screenshotCaptureThisFrame = !screenshotPath.empty() && glfwGetTime() >= screenshotSeconds;
  recordCommandBuffer(imageIndex);
  markCpuStage(CPU_RECORD);

  vk::PipelineStageFlags waitDestinationStageMask(vk::PipelineStageFlagBits::eColorAttachmentOutput);
  const vk::SubmitInfo submitInfo{.waitSemaphoreCount = 1,
                                  .pWaitSemaphores = &*presentCompleteSemaphores[frameIndex],
                                  .pWaitDstStageMask = &waitDestinationStageMask,
                                  .commandBufferCount = 1,
                                  .pCommandBuffers = &*commandBuffers[frameIndex],
                                  .signalSemaphoreCount = 1,
                                  .pSignalSemaphores = &*renderFinishedSemaphores[imageIndex]};
  queue.submit(submitInfo, *inFlightFences[frameIndex]);
  markCpuStage(CPU_SUBMIT);
  if (screenshotCaptureThisFrame) {
    writeScreenshot();
  }

  const vk::PresentInfoKHR presentInfoKHR{.waitSemaphoreCount = 1,
                                          .pWaitSemaphores = &*renderFinishedSemaphores[imageIndex],
                                          .swapchainCount = 1,
                                          .pSwapchains = &*swapChain,
                                          .pImageIndices = &imageIndex};
  const vk::Result presentResult = queue.presentKHR(presentInfoKHR);
  markCpuStage(CPU_PRESENT);
  // VULKAN_HPP_HANDLE_ERROR_OUT_OF_DATE_AS_SUCCESS: out-of-date is returned, not thrown.
  if (presentResult == vk::Result::eSuboptimalKHR || presentResult == vk::Result::eErrorOutOfDateKHR ||
      framebufferResized) {
    framebufferResized = false;
    recreateSwapChain();
  } else {
    // Any error code already threw.
    assert(presentResult == vk::Result::eSuccess);
  }
  frameIndex = (frameIndex + 1) % MAX_FRAMES_IN_FLIGHT;
}

void VulkanEngine::drawMenuFrame() {
  if (device.waitForFences(*inFlightFences[frameIndex], vk::True, UINT64_MAX) != vk::Result::eSuccess) {
    throw std::runtime_error("failed to wait for fence!");
  }
  auto [acquireResult, imageIndex] =
      swapChain.acquireNextImage(UINT64_MAX, *presentCompleteSemaphores[frameIndex], nullptr);
  if (acquireResult == vk::Result::eErrorOutOfDateKHR) {
    recreateSwapChain();
    return;
  }
  device.resetFences(*inFlightFences[frameIndex]);
  auto &commandBuffer = commandBuffers[frameIndex];
  commandBuffer.reset();
  commandBuffer.begin({});
  transitionImageLayout(swapChainImages[imageIndex], vk::ImageLayout::eUndefined,
                        vk::ImageLayout::eColorAttachmentOptimal, {}, vk::AccessFlagBits2::eColorAttachmentWrite,
                        vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                        vk::PipelineStageFlagBits2::eColorAttachmentOutput, vk::ImageAspectFlagBits::eColor);
  const vk::RenderingAttachmentInfo attachment{.imageView = swapChainImageViews[imageIndex],
                                               .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                               .loadOp = vk::AttachmentLoadOp::eClear,
                                               .storeOp = vk::AttachmentStoreOp::eStore,
                                               .clearValue = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 1.0f)};
  commandBuffer.beginRendering(vk::RenderingInfo{.renderArea = {.offset = {0, 0}, .extent = swapChainExtent},
                                                 .layerCount = 1,
                                                 .colorAttachmentCount = 1,
                                                 .pColorAttachments = &attachment});
  commandBuffer.setViewport(0, vk::Viewport(0.0f, 0.0f, static_cast<float>(swapChainExtent.width),
                                            static_cast<float>(swapChainExtent.height), 0.0f, 1.0f));
  commandBuffer.setScissor(0, fullScissor(swapChainExtent));
  recordGui(commandBuffer);
  commandBuffer.endRendering();
  // ENGINE_SCREENSHOT (with ENGINE_MENU=1): as drawFrame.
  screenshotCaptureThisFrame = !screenshotPath.empty() && glfwGetTime() >= screenshotSeconds;
  if (screenshotCaptureThisFrame) {
    recordScreenshotCopy(commandBuffer, imageIndex);
  }
  transitionImageLayout(
      swapChainImages[imageIndex],
      screenshotCaptureThisFrame ? vk::ImageLayout::eTransferSrcOptimal : vk::ImageLayout::eColorAttachmentOptimal,
      vk::ImageLayout::ePresentSrcKHR,
      screenshotCaptureThisFrame ? vk::AccessFlags2{} : vk::AccessFlags2{vk::AccessFlagBits2::eColorAttachmentWrite},
      {},
      screenshotCaptureThisFrame ? vk::PipelineStageFlags2{vk::PipelineStageFlagBits2::eTransfer}
                                 : vk::PipelineStageFlags2{vk::PipelineStageFlagBits2::eColorAttachmentOutput},
      vk::PipelineStageFlagBits2::eBottomOfPipe, vk::ImageAspectFlagBits::eColor);
  commandBuffer.end();

  vk::PipelineStageFlags waitStage(vk::PipelineStageFlagBits::eColorAttachmentOutput);
  queue.submit(vk::SubmitInfo{.waitSemaphoreCount = 1,
                              .pWaitSemaphores = &*presentCompleteSemaphores[frameIndex],
                              .pWaitDstStageMask = &waitStage,
                              .commandBufferCount = 1,
                              .pCommandBuffers = &*commandBuffer,
                              .signalSemaphoreCount = 1,
                              .pSignalSemaphores = &*renderFinishedSemaphores[imageIndex]},
               *inFlightFences[frameIndex]);
  if (screenshotCaptureThisFrame) {
    writeScreenshot();
  }
  const vk::Result presentResult =
      queue.presentKHR(vk::PresentInfoKHR{.waitSemaphoreCount = 1,
                                          .pWaitSemaphores = &*renderFinishedSemaphores[imageIndex],
                                          .swapchainCount = 1,
                                          .pSwapchains = &*swapChain,
                                          .pImageIndices = &imageIndex});
  if (presentResult == vk::Result::eSuboptimalKHR || presentResult == vk::Result::eErrorOutOfDateKHR ||
      framebufferResized) {
    framebufferResized = false;
    recreateSwapChain();
  }
  frameIndex = (frameIndex + 1) % MAX_FRAMES_IN_FLIGHT;
}
