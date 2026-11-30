// VulkanEngine: CPU world streaming and uploads, clipmap visibility.
#include "vulkan_engine.hpp"

void VulkanEngine::createCpuWorld(const std::string &worldName) {
  cpuworld::TerrainBlockIds blockIds;
  for (size_t layer = 0; layer < blockIds.top.size(); ++layer) {
    blockIds.top[layer] = static_cast<uint16_t>(terrainLayerBlocks[layer]);
    blockIds.filler[layer] = static_cast<uint16_t>(terrainLayerFillerBlocks[layer]);
    blockIds.deep[layer] = static_cast<uint16_t>(terrainLayerDeepBlocks[layer]);
  }
  blockIds.ocean = static_cast<uint16_t>(blockRegistry.idOf("ocean"));
  blockIds.log = static_cast<uint16_t>(treeLogBlock);
  blockIds.leaves = static_cast<uint16_t>(treeLeavesBlock);
  oceanBlockId = blockIds.ocean;
  cpuWorld = std::make_unique<cpuworld::CpuWorld>(blockIds);
  worldStore = std::make_shared<save::WorldStore>(save::worldDirectory(worldName));
  cpuWorld->setStore(worldStore);
  editedLod = std::make_unique<lod::EditedLod>(blockIds);
  pyramidBuilder = std::make_unique<lod::PyramidBuilder>(
      blockIds, [store = worldStore, blockIds](int32_t cx, int32_t cz) -> std::shared_ptr<const cpuworld::Column> {
        const std::optional<save::SavedColumn> saved = store->loadColumn(cx, cz);
        return saved ? cpuworld::generateSavedColumn(cx, cz, blockIds, *saved) : nullptr;
      });
  cpuWorld->setUnloadHook([this](std::shared_ptr<const cpuworld::Column> column) { pyramidBuilder->submit(std::move(column)); });
  // Every saved edit shows in the distant terrain from the start.
  for (const auto &[cx, cz] : worldStore->savedColumns()) {
    pyramidBuilder->submitSaved(cx, cz);
  }
  std::clog << "World: " << worldStore->directory().string() << '\n';
  if (std::getenv("ENGINE_SPAWN") == nullptr && restoreWorldData()) {
    return;
  }
  // ENGINE_SPAWN="x,z[,above]" spawns over world block (x, z), `above` blocks over the ground (testing).
  int32_t spawnX = 0;
  int32_t spawnZ = 0;
  int32_t spawnAbove = 0;
  if (const char *env = std::getenv("ENGINE_SPAWN"); env != nullptr) {
    std::sscanf(env, "%d,%d,%d", &spawnX, &spawnZ, &spawnAbove);
  }
  const int32_t spawnHeight =
      std::max(static_cast<int32_t>(std::floor(terrain::sampleHeight(spawnX, spawnZ))), world::kMinTerrainHeight) +
      spawnAbove;
  player.spawn({spawnX + 0.5, static_cast<double>(spawnHeight), spawnZ + 0.5});
  if (spawnAbove > 0) {
    player.setSpectator(); // stay up there (no gravity)
  }
}

uint64_t VulkanEngine::cpuColumnKey(int32_t cx, int32_t cz) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(cx)) << 32u) | static_cast<uint32_t>(cz);
}

void VulkanEngine::stageCpuClusters(const CpuChunkAllocation &chunk, uint32_t frame) {
  const vk::DeviceSize slotOffset = QUAD_CLUSTER_SIZE * QUAD_CLUSTERS_PER_CHUNK * chunk.slot;
  std::memcpy(cpuStagingMapped[frame] + cpuStagingUsed, chunk.clusters.data(), sizeof(chunk.clusters));
  cpuClusterCopies.push_back({cpuStagingUsed, slotOffset, sizeof(chunk.clusters)});
  cpuStagingUsed += sizeof(chunk.clusters);
  std::memcpy(cpuStagingMapped[frame] + cpuStagingUsed, chunk.translucentClusters.data(),
              sizeof(chunk.translucentClusters));
  cpuTranslucentClusterCopies.push_back({cpuStagingUsed, slotOffset, sizeof(chunk.translucentClusters)});
  cpuStagingUsed += sizeof(chunk.translucentClusters);
}

void VulkanEngine::updateCpuWorld(const glm::vec3 &eye, uint32_t frame) {
  const cpuworld::ChunkXZ desiredCenter{cpuworld::floorDiv(static_cast<int32_t>(std::floor(eye.x)), CHUNK_SIZE),
                                  cpuworld::floorDiv(static_cast<int32_t>(std::floor(eye.z)), CHUNK_SIZE)};
  const std::optional<cpuworld::ChunkXZ> appliedCenter =
      lastAppliedClipmapView ? lastAppliedClipmapView->cpuRegionCenter : std::nullopt;
  const auto shouldShow = [&](int32_t cx, int32_t cz) {
    return appliedCenter && cpuworld::CpuWorld::inSquare(*appliedCenter, cx, cz);
  };
  std::vector<cpuworld::ChunkXZ> &pinned = pinnedCpuCenters;
  pinned.clear();
  for (const auto &center : {appliedCenter, cpuAdvertisedCenter}) {
    if (center) {
      pinned.push_back(*center);
    }
  }
  for (const auto &[sequence, center] : inFlightCpuCenters) {
    pinned.push_back(center);
  }
  cpuWorld->update(desiredCenter, pinned);
  for (auto &event : cpuWorld->takeMeshEvents()) {
    // Dropped items live with their column: saved and removed when it unloads, back when it loads.
    if (worldStore != nullptr && !event.partial) {
      if (event.removed) {
        worldStore->storeItems(event.cx, event.cz, items.saveColumn(event.cx, event.cz, CHUNK_SIZE, true));
      } else {
        items.loadSaved(worldStore->takeItems(event.cx, event.cz));
      }
    }
    cpuPendingEvents.push_back(std::move(event));
  }

  cpuQuadCopies.clear();
  cpuOffsetCopies.clear();
  cpuSmoothCopies.clear();
  cpuClusterCopies.clear();
  cpuTranslucentClusterCopies.clear();
  cpuClearedSlots.clear();
  cpuStagingUsed = 0;
  std::byte *staging = cpuStagingMapped[frame];

  // Visibility first, unconditionally: it must change in the same frame as the applied clipmap. Only clusters are
  // written (768 bytes per chunk), so it always fits in staging.
  for (auto &[columnKey, column] : cpuColumns) {
    const bool show = shouldShow(column.cx, column.cz);
    if (show == column.visible) {
      continue;
    }
    column.visible = show;
    for (const CpuChunkAllocation &chunk : column.chunks) {
      if (show) {
        stageCpuClusters(chunk, frame);
      } else {
        cpuClearedSlots.push_back(chunk.slot);
      }
    }
  }

  while (!cpuPendingEvents.empty()) {
    cpuworld::ColumnMeshEvent &event = cpuPendingEvents.front();
    vk::DeviceSize bytes = 0;
    for (const cpuworld::ChunkMesh &mesh : event.chunks) {
      bytes += 2u * sizeof(uint64_t) * mesh.quads.size() + sizeof(cpuworld::SmoothVertex) * mesh.smoothVertices.size() +
               sizeof(mesh.clusters) + sizeof(mesh.translucentClusters);
    }
    if (cpuStagingUsed != 0u && cpuStagingUsed + bytes > CPU_STAGING_BYTES) {
      break; // next frame
    }
    if (cpuStagingUsed + bytes > CPU_STAGING_BYTES) {
      throw std::runtime_error("CPU chunk column exceeds the staging buffer");
    }

    const uint64_t columnKey = cpuColumnKey(event.cx, event.cz);
    const auto releaseChunk = [&](const CpuChunkAllocation &chunk) {
      cpuClearedSlots.push_back(chunk.slot);
      cpuQuadRanges.release(chunk.quadOffset, chunk.quadCount);
      cpuSmoothRanges.release(chunk.smoothOffset, chunk.smoothCount);
      cpuChunkSlots.release(chunk.slot);
      cpuQuadCountDirty = true;
    };
    // Allocate a quad range and slot for a chunk mesh and stage its quads, offsets and (if shown) clusters.
    const auto uploadChunk = [&](CpuColumnGpu &column, cpuworld::ChunkMesh &mesh) {
      const uint32_t quadCount = static_cast<uint32_t>(mesh.quads.size());
      if (quadCount == 0u) {
        return;
      }
      const uint32_t smoothCount = static_cast<uint32_t>(mesh.smoothVertices.size());
      const std::optional<uint32_t> quadOffset = cpuQuadRanges.allocate(quadCount);
      const std::optional<uint32_t> smoothOffset = cpuSmoothRanges.allocate(smoothCount);
      if (!quadOffset || !smoothOffset || cpuChunkSlots.highWater() >= CPU_MAX_CHUNK_SLOTS) {
        if (quadOffset) {
          cpuQuadRanges.release(*quadOffset, quadCount);
        }
        if (smoothOffset) {
          cpuSmoothRanges.release(*smoothOffset, smoothCount);
        }
        if (!cpuCapacityWarned) {
          std::clog << "CPU chunk buffers are full; some near chunks are not drawn\n";
          cpuCapacityWarned = true;
        }
        return;
      }
      CpuChunkAllocation chunk{mesh.cy,       cpuChunkSlots.allocate(), *quadOffset,  quadCount,
                               mesh.clusters, mesh.translucentClusters, *smoothOffset, smoothCount,
                               mesh.smoothOpaqueVertices};
      for (cpuworld::QuadCluster &cluster : chunk.clusters) {
        cluster.base += *quadOffset;
      }
      for (cpuworld::QuadCluster &cluster : chunk.translucentClusters) {
        cluster.base += *quadOffset;
      }

      const vk::DeviceSize quadBytes = sizeof(uint64_t) * quadCount;
      std::memcpy(staging + cpuStagingUsed, mesh.quads.data(), quadBytes);
      cpuQuadCopies.push_back({cpuStagingUsed, sizeof(uint64_t) * *quadOffset, quadBytes});
      cpuStagingUsed += quadBytes;
      std::fill_n(reinterpret_cast<uint64_t *>(staging + cpuStagingUsed), quadCount, mesh.chunkOffset);
      cpuOffsetCopies.push_back({cpuStagingUsed, sizeof(uint64_t) * *quadOffset, quadBytes});
      cpuStagingUsed += quadBytes;
      if (smoothCount != 0u) {
        const vk::DeviceSize smoothBytes = sizeof(cpuworld::SmoothVertex) * smoothCount;
        std::memcpy(staging + cpuStagingUsed, mesh.smoothVertices.data(), smoothBytes);
        cpuSmoothCopies.push_back(
            {cpuStagingUsed, sizeof(cpuworld::SmoothVertex) * static_cast<vk::DeviceSize>(*smoothOffset), smoothBytes});
        cpuStagingUsed += smoothBytes;
      }
      // Hidden chunks leave their slot zeroed (freed slots are cleared, new ones start at zero).
      if (column.visible) {
        stageCpuClusters(chunk, frame);
      }
      column.chunks.push_back(chunk);
      cpuQuadCountDirty = true;
    };

    const auto existing = cpuColumns.find(columnKey);
    if (event.partial) {
      // Block edit: swap only the remeshed chunks. A column already unloaded again has nothing to update.
      if (existing != cpuColumns.end()) {
        CpuColumnGpu &column = existing->second;
        for (cpuworld::ChunkMesh &mesh : event.chunks) {
          std::erase_if(column.chunks, [&](const CpuChunkAllocation &chunk) {
            if (chunk.cy != mesh.cy) {
              return false;
            }
            releaseChunk(chunk);
            return true;
          });
          uploadChunk(column, mesh);
        }
      }
    } else {
      if (existing != cpuColumns.end()) {
        for (const CpuChunkAllocation &chunk : existing->second.chunks) {
          releaseChunk(chunk);
        }
        cpuColumns.erase(existing);
      }
      if (!event.removed) {
        CpuColumnGpu column{event.cx, event.cz, shouldShow(event.cx, event.cz), {}};
        for (cpuworld::ChunkMesh &mesh : event.chunks) {
          uploadChunk(column, mesh);
        }
        cpuColumns.emplace(columnKey, std::move(column));
      }
    }
    cpuPendingEvents.pop_front();
  }

  // Offer the ready square only when everything handed over so far is on its way to the GPU.
  if (cpuPendingEvents.empty()) {
    cpuAdvertisedCenter = cpuWorld->readyCenter();
  }
}

void VulkanEngine::recordCpuUploads(vk::raii::CommandBuffer &commandBuffer) {
  if (cpuQuadCopies.empty() && cpuClusterCopies.empty() && cpuClearedSlots.empty() && !cpuQuadCountDirty) {
    return;
  }
  const vk::MemoryBarrier2 afterDraws{.srcStageMask = vk::PipelineStageFlagBits2::eTaskShaderEXT |
                                                      vk::PipelineStageFlagBits2::eMeshShaderEXT |
                                                      vk::PipelineStageFlagBits2::eVertexShader |
                                                      vk::PipelineStageFlagBits2::eVertexAttributeInput,
                                      .srcAccessMask = vk::AccessFlagBits2::eShaderRead |
                                                       vk::AccessFlagBits2::eVertexAttributeRead,
                                      .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                      .dstAccessMask = vk::AccessFlagBits2::eTransferWrite};
  commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &afterDraws});

  for (const uint32_t slot : cpuClearedSlots) {
    for (const vk::Buffer buffer : {*cpuClusterBuffer, *cpuTranslucentClusterBuffer}) {
      commandBuffer.fillBuffer(buffer, QUAD_CLUSTER_SIZE * QUAD_CLUSTERS_PER_CHUNK * slot,
                               QUAD_CLUSTER_SIZE * QUAD_CLUSTERS_PER_CHUNK, 0u);
    }
  }
  if (!cpuClearedSlots.empty()) {
    // A cleared slot may be reused by this frame's copies.
    const vk::MemoryBarrier2 fillsDone{.srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                       .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                                       .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                       .dstAccessMask = vk::AccessFlagBits2::eTransferWrite};
    commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &fillsDone});
  }
  const vk::Buffer staging = *cpuStagingBuffers[frameIndex];
  if (!cpuQuadCopies.empty()) {
    commandBuffer.copyBuffer(staging, *cpuQuadBuffer, cpuQuadCopies);
    commandBuffer.copyBuffer(staging, *cpuChunkOffsetBuffer, cpuOffsetCopies);
  }
  if (!cpuSmoothCopies.empty()) {
    commandBuffer.copyBuffer(staging, *cpuSmoothVertexBuffer, cpuSmoothCopies);
  }
  if (!cpuClusterCopies.empty()) {
    commandBuffer.copyBuffer(staging, *cpuClusterBuffer, cpuClusterCopies);
    commandBuffer.copyBuffer(staging, *cpuTranslucentClusterBuffer, cpuTranslucentClusterCopies);
  }
  if (cpuQuadCountDirty) {
    const std::array<uint32_t, 2> quadCount{cpuQuadRanges.highWater(), 0u};
    commandBuffer.updateBuffer<uint32_t>(*cpuQuadCountBuffer, 0, quadCount);
    cpuQuadCountDirty = false;
  }

  const vk::MemoryBarrier2 uploadsDone{.srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                       .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                                       .dstStageMask = vk::PipelineStageFlagBits2::eTaskShaderEXT |
                                                       vk::PipelineStageFlagBits2::eMeshShaderEXT |
                                                       vk::PipelineStageFlagBits2::eVertexShader |
                                                       vk::PipelineStageFlagBits2::eVertexAttributeInput,
                                       .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
                                                        vk::AccessFlagBits2::eVertexAttributeRead};
  commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &uploadsDone});
  cpuQuadCopies.clear();
  cpuOffsetCopies.clear();
  cpuSmoothCopies.clear();
  cpuClusterCopies.clear();
  cpuTranslucentClusterCopies.clear();
  cpuClearedSlots.clear();
}

void VulkanEngine::updateVisibleClipmap(const ClipmapView &view) {
  if (!lastSubmittedClipmapView || !clipmapViewCanCover(*lastSubmittedClipmapView, view)) {
    latestSubmittedClipmapSequence = clipmapCuller.submit(view);
    if (view.cpuRegionCenter) {
      inFlightCpuCenters.emplace_back(latestSubmittedClipmapSequence, *view.cpuRegionCenter);
      constexpr size_t maxPinned = 8; // the culler only runs the newest pending job, so older ones mostly vanish
      while (inFlightCpuCenters.size() > maxPinned) {
        inFlightCpuCenters.pop_front();
      }
    }
    lastSubmittedClipmapView = view;
  }
  // A result built around a CPU square that isn't fully loaded and uploaded any more would leave a hole. Once
  // applied, its square is pinned in cpuWorld (updateCpuWorld runs after this).
  const auto cpuCenterUsable = [&](const std::optional<cpuworld::ChunkXZ> &center) {
    return !center || center == cpuAdvertisedCenter ||
           (lastAppliedClipmapView && center == lastAppliedClipmapView->cpuRegionCenter) ||
           (cpuPendingEvents.empty() && cpuWorld->squareLoaded(*center));
  };
  if (auto completion = clipmapCuller.takeCompletion();
      completion && completion->sequence > lastAppliedClipmapSequence &&
      clipmapViewCanCover(completion->view, view, kClipmapStaleCover) &&
      cpuCenterUsable(completion->view.cpuRegionCenter)) {
    lastAppliedClipmapSequence = completion->sequence;
    while (!inFlightCpuCenters.empty() && inFlightCpuCenters.front().first <= completion->sequence) {
      inFlightCpuCenters.pop_front();
    }
    lastAppliedClipmapView = completion->view;
    if (completion->result.chunks != visibleChunkSet || completion->result.neighborLods != visibleChunkNeighborLods) {
      visibleChunkSet = std::move(completion->result.chunks);
      visibleChunkNeighborLods = std::move(completion->result.neighborLods);
      chunkBuffersDirty = true;
    }
  }
  // Synchronous fallback only beyond the stale tolerance (first frame, FOV/LOD change, teleport, fast turn). Normal
  // movement keeps the previous set until the async result lands: rebuilding here stalled frames for several ms.
  if (!lastAppliedClipmapView || !clipmapViewCanCover(*lastAppliedClipmapView, view, kClipmapStaleCover)) {
    ClipmapResult result = buildVisibleClipmap(view);
    lastAppliedClipmapSequence = latestSubmittedClipmapSequence;
    inFlightCpuCenters.clear();
    lastAppliedClipmapView = view;
    if (result.chunks != visibleChunkSet || result.neighborLods != visibleChunkNeighborLods) {
      visibleChunkSet = std::move(result.chunks);
      visibleChunkNeighborLods = std::move(result.neighborLods);
      chunkBuffersDirty = true;
    }
  }
}

bool VulkanEngine::clipmapViewCanCover(const ClipmapView &builtView, const ClipmapView &currentView,
                                const ClipmapCoverTolerance &tolerance) {
  const float maxPositionDelta = tolerance.maxPositionDelta;
  const float minForwardDot = tolerance.minForwardDot;
  const float dx = builtView.position[0] - currentView.position[0];
  const float dy = builtView.position[1] - currentView.position[1];
  const float dz = builtView.position[2] - currentView.position[2];
  const float positionDeltaSquared = dx * dx + dy * dy + dz * dz;
  const float forwardDot = builtView.forward[0] * currentView.forward[0] +
                           builtView.forward[1] * currentView.forward[1] +
                           builtView.forward[2] * currentView.forward[2];
  // Without frustum culling and unzoomed, the result doesn't depend on the view direction.
  const bool directionDependent =
      builtView.frustumCull || builtView.lodDistanceSquared != builtView.outsideLodDistanceSquared;
  const bool directionCovered = !directionDependent || forwardDot >= minForwardDot;
  return positionDeltaSquared <= maxPositionDelta * maxPositionDelta && directionCovered &&
         builtView.frustumCull == currentView.frustumCull &&
         builtView.lodDistanceSquared == currentView.lodDistanceSquared &&
         builtView.outsideLodDistanceSquared == currentView.outsideLodDistanceSquared &&
         builtView.verticalFovRadians == currentView.verticalFovRadians &&
         builtView.aspectRatio == currentView.aspectRatio &&
         (!tolerance.sameCpuRegion || builtView.cpuRegionCenter == currentView.cpuRegionCenter);
}
