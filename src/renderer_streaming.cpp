// VulkanEngine: starting a world, CPU world streaming and uploads, clipmap visibility.
#include "vulkan_engine.hpp"

#include "game.hpp"

namespace {

// Every stage that reads CPU chunk geometry (clusters, quads, smooth vertices) and how; uploads wait for and release to
// these.
constexpr vk::PipelineStageFlags2 kCpuGeometryReadStages =
    vk::PipelineStageFlagBits2::eTaskShaderEXT | vk::PipelineStageFlagBits2::eMeshShaderEXT |
    vk::PipelineStageFlagBits2::eVertexShader | vk::PipelineStageFlagBits2::eVertexAttributeInput;
constexpr vk::AccessFlags2 kCpuGeometryReadAccess =
    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eVertexAttributeRead;

// Bytes of one chunk slot in a cluster buffer.
constexpr vk::DeviceSize kChunkClusterBytes = sizeof(gpu::QuadCluster) * gpu::CLUSTERS_PER_CHUNK;

/** Staging bytes an event's meshes take: quads and their chunk offsets (8 bytes each), smooth vertices, clusters. */
vk::DeviceSize stagingBytes(const cpuworld::ColumnMeshEvent &event) {
  vk::DeviceSize bytes = 0;
  for (const cpuworld::ChunkMesh &mesh : event.chunks) {
    bytes += 2u * sizeof(uint64_t) * mesh.quads.size() + sizeof(cpuworld::SmoothVertex) * mesh.smoothVertices.size() +
             sizeof(mesh.clusters) + sizeof(mesh.translucentClusters);
  }
  return bytes;
}

} // namespace

void VulkanEngine::startWorld(const worldselect::Choice &choice) {
  const std::filesystem::path directory = save::worldDirectory(choice.name);
  std::optional<save::WorldInfo> info = save::readWorldInfo(directory);
  if (!info) {
    // A world from before level.dat is Default; a new one takes the requested type and seed.
    std::error_code error;
    const bool exists = std::filesystem::exists(directory, error);
    info = exists || !choice.create ? save::WorldInfo{} : *choice.create;
    save::writeWorldInfo(directory, *info);
  }
  const auto type = static_cast<worldgen::WorldType>(info->type) == worldgen::WorldType::Minecraft
                        ? worldgen::WorldType::Minecraft
                        : worldgen::WorldType::Default;
  worldgen::setActive(type, info->seed, info->seeded != 0);
  std::clog << "World type: " << worldgen::typeName(type) << ", seed " << info->seed
            << (info->seeded != 0 ? "" : " (legacy: terrain ignores the seed)") << '\n';
  if (type == worldgen::WorldType::Minecraft) {
    const mcseed::Tables &tables = worldgen::activeMcTables();
    std::memcpy(mcTablesMapped, tables.perm.data(), sizeof(tables.perm));
    std::memcpy(static_cast<uint8_t *>(mcTablesMapped) + sizeof(tables.perm), tables.offsets.data(),
                sizeof(tables.offsets));
  }
  createChunkComputePipelines(type);
  createCpuWorld(choice.name);
  applyTestEnvironment();
  applyDebugEnvironment();
  savePipelineCache(); // every pipeline exists now; saved again on exit
  worldMenu.reset();
  worldStarted = true;
  glfwSetWindowTitle(window, ("Vulkan - " + choice.name).c_str());
}

void VulkanEngine::createCpuWorld(const std::string &worldName) {
  cpuworld::TerrainBlockIds blockIds;
  for (size_t layer = 0; layer < blockIds.top.size(); ++layer) {
    const auto glmLayer = static_cast<glm::length_t>(layer); // the layer blocks are glm vectors
    blockIds.top[layer] = static_cast<uint16_t>(terrainLayerBlocks[glmLayer]);
    blockIds.filler[layer] = static_cast<uint16_t>(terrainLayerFillerBlocks[glmLayer]);
    blockIds.deep[layer] = static_cast<uint16_t>(terrainLayerDeepBlocks[glmLayer]);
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
  cpuWorld->setUnloadHook(
      [this](std::shared_ptr<const cpuworld::Column> column) { pyramidBuilder->submit(std::move(column)); });
  // Every saved edit shows in the distant terrain from the start.
  for (const auto &[cx, cz] : worldStore->savedColumns()) {
    pyramidBuilder->submitSaved(cx, cz);
  }
  std::clog << "World: " << worldStore->directory().string() << '\n';
  game = std::make_unique<Game>(Game::Services{
      .window = window,
      .world = cpuWorld.get(),
      .store = worldStore,
      .blocks = &blockRegistry,
      .gui = &guiContext,
      .creativeCatalog = creativeCatalog,
      .cursorToGui = [this](double x, double y) { return cursorToGui(x, y); }});
  // ENGINE_SPAWN="x,z[,above]" spawns over world block (x, z), `above` blocks over the ground (testing).
  const char *spawnOverride = std::getenv("ENGINE_SPAWN");
  if (spawnOverride == nullptr && game->restore()) {
    return;
  }
  int32_t spawnX = 0;
  int32_t spawnZ = 0;
  int32_t spawnAbove = 0;
  if (spawnOverride != nullptr) {
    std::sscanf(spawnOverride, "%d,%d,%d", &spawnX, &spawnZ, &spawnAbove);
  }
  game->spawnAt(spawnX, spawnZ, spawnAbove);
}

uint64_t VulkanEngine::cpuColumnKey(int32_t cx, int32_t cz) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(cx)) << 32u) | static_cast<uint32_t>(cz);
}

void VulkanEngine::stageCpuClusters(const CpuChunkAllocation &chunk, uint32_t frame) {
  const vk::DeviceSize slotOffset = kChunkClusterBytes * chunk.slot;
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
    if (event.kind == cpuworld::ColumnMeshEvent::Kind::Removed) {
      game->columnUnloaded(event.cx, event.cz);
    } else if (event.kind == cpuworld::ColumnMeshEvent::Kind::Loaded) {
      game->columnLoaded(event.cx, event.cz);
    }
    cpuPendingEvents.push_back(std::move(event));
  }

  clearCpuUploadLists();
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
    const vk::DeviceSize bytes = stagingBytes(event);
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
    if (event.kind == cpuworld::ColumnMeshEvent::Kind::Remeshed) {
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
      if (event.kind == cpuworld::ColumnMeshEvent::Kind::Loaded) {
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

void VulkanEngine::clearCpuUploadLists() {
  cpuQuadCopies.clear();
  cpuOffsetCopies.clear();
  cpuSmoothCopies.clear();
  cpuClusterCopies.clear();
  cpuTranslucentClusterCopies.clear();
  cpuClearedSlots.clear();
}

void VulkanEngine::recordCpuUploads(vk::raii::CommandBuffer &commandBuffer) {
  if (cpuQuadCopies.empty() && cpuClusterCopies.empty() && cpuClearedSlots.empty() && !cpuQuadCountDirty) {
    return;
  }
  const vk::MemoryBarrier2 afterDraws{.srcStageMask = kCpuGeometryReadStages,
                                      .srcAccessMask = kCpuGeometryReadAccess,
                                      .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                      .dstAccessMask = vk::AccessFlagBits2::eTransferWrite};
  commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &afterDraws});

  for (const uint32_t slot : cpuClearedSlots) {
    for (const vk::Buffer buffer : {*cpuClusterBuffer, *cpuTranslucentClusterBuffer}) {
      commandBuffer.fillBuffer(buffer, kChunkClusterBytes * slot, kChunkClusterBytes, 0u);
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
                                       .dstStageMask = kCpuGeometryReadStages,
                                       .dstAccessMask = kCpuGeometryReadAccess};
  commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &uploadsDone});
  clearCpuUploadLists();
}

void VulkanEngine::updateVisibleClipmap(const ClipmapView &view) {
  if (!lastSubmittedClipmapView || !clipmapViewCanCover(*lastSubmittedClipmapView, view)) {
    latestSubmittedClipmapSequence = clipmapCuller.submit(view);
    if (view.cpuRegionCenter) {
      inFlightCpuCenters.emplace_back(latestSubmittedClipmapSequence, *view.cpuRegionCenter);
      // The culler only runs the newest pending job, so older ones mostly vanish.
      constexpr size_t kMaxPinnedCenters = 8;
      while (inFlightCpuCenters.size() > kMaxPinnedCenters) {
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
  const bool directionCovered = !directionDependent || forwardDot >= tolerance.minForwardDot;
  const bool positionCovered = positionDeltaSquared <= tolerance.maxPositionDelta * tolerance.maxPositionDelta;
  return positionCovered && directionCovered &&
         builtView.frustumCull == currentView.frustumCull &&
         builtView.lodDistanceSquared == currentView.lodDistanceSquared &&
         builtView.outsideLodDistanceSquared == currentView.outsideLodDistanceSquared &&
         builtView.verticalFovRadians == currentView.verticalFovRadians &&
         builtView.aspectRatio == currentView.aspectRatio &&
         (!tolerance.sameCpuRegion || builtView.cpuRegionCenter == currentView.cpuRegionCenter);
}
