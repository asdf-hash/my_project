// VulkanEngine: item entity, outline, overlay, GUI and screenshot passes.
#include "vulkan_engine.hpp"

#include "game.hpp"

namespace {

// Vertex counts of the procedural draws (their vertex shaders expand SV_VertexID): two triangles per quad, a cube
// for item entities and the crack overlay, a screen-space strip per box edge for the outline, three crosshair bars.
constexpr uint32_t kQuadVertexCount = 6u;
constexpr uint32_t kCubeVertexCount = 6u * kQuadVertexCount;
constexpr uint32_t kOutlineVertexCount = 12u * kQuadVertexCount;
constexpr uint32_t kCrosshairVertexCount = 3u * kQuadVertexCount;

/** Item models drawn for a stack: more for bigger stacks, like vanilla. */
int stackModelCount(std::uint16_t stackCount) {
  return stackCount > 48 ? 5 : stackCount > 32 ? 4 : stackCount > 16 ? 3 : stackCount > 1 ? 2 : 1;
}

} // namespace

void VulkanEngine::recordItemEntities(vk::raii::CommandBuffer &commandBuffer) {
  const ItemEntityWorld &items = game->items();
  const std::vector<Game::ItemFlightAnimation> &itemFlights = game->itemFlights();
  const Player &player = game->player();
  if (items.size() == 0 && itemFlights.empty()) {
    return;
  }
  const double partial = game->itemTickFraction();
  // Last frame's pose for motion vectors: the same interpolation one frame earlier (clamped to the last tick).
  const double previousPartial =
      std::max(partial - static_cast<double>(lastFrameDeltaSeconds) / Game::TICK_SECONDS, 0.0);
  const glm::dvec3 camera = player.feetPosition();
  constexpr double kItemRenderDistance = 64.0; // blocks
  gpu::ItemInstance *out = itemInstanceMapped[frameIndex];
  uint32_t count = 0;
  // One body: vanilla shows more models for bigger stacks; here smaller cubes inside the body, offset in body space
  // so they tumble with it.
  const auto pushBody = [&](const ItemStack &stack, const glm::dvec3 &center, const glm::dvec3 &previousCenter,
                            const glm::dquat &rotation, const glm::dquat &previousRotation) {
    if (stack.block >= guiContext.icons.size() || !guiContext.icons[stack.block].valid) {
      return;
    }
    const gui::BlockIcon &icon = guiContext.icons[stack.block];
    const std::optional<uint32_t> light = cpuWorld->skyLightAt(static_cast<int32_t>(std::floor(center.x)),
                                                               static_cast<int32_t>(std::floor(center.y)),
                                                               static_cast<int32_t>(std::floor(center.z)));
    const int copies = stackModelCount(stack.count);
    static const std::array<glm::dvec3, 5> kCopyOffsets{
        glm::dvec3(0.0), glm::dvec3(0.04, 0.03, -0.03), glm::dvec3(-0.035, -0.03, 0.04),
        glm::dvec3(0.03, -0.04, 0.035), glm::dvec3(-0.04, 0.04, -0.035)};
    const double copyScale = copies > 1 ? 0.8 : 1.0;
    const glm::vec4 quat(static_cast<float>(rotation.x), static_cast<float>(rotation.y), static_cast<float>(rotation.z),
                         static_cast<float>(rotation.w));
    const glm::vec4 previousQuat(static_cast<float>(previousRotation.x), static_cast<float>(previousRotation.y),
                                 static_cast<float>(previousRotation.z), static_cast<float>(previousRotation.w));
    // Relative to the render origin while still in double (camera-relative rendering).
    const glm::dvec3 origin(renderOrigin);
    for (int copy = 0; copy < copies && count < ITEM_MAX_INSTANCES; ++copy) {
      const glm::dvec3 offset = kCopyOffsets[static_cast<size_t>(copy)] * (copies > 1 ? 1.0 : 0.0);
      out[count++] = gpu::ItemInstance{
          .center = glm::vec4(glm::vec3(center + rotation * offset - origin),
                              static_cast<float>(ItemEntityWorld::kSize * copyScale)),
          .previousCenter = glm::vec4(glm::vec3(previousCenter + previousRotation * offset - origin), 0.0f),
          .rotation = quat,
          .previousRotation = previousQuat,
          .faces = glm::uvec4(icon.top, icon.side, icon.bottom, icon.tint),
          .extra = glm::vec4(static_cast<float>(light.value_or(15u)), 0.0f, 0.0f, 0.0f)};
    }
  };
  for (size_t i = 0; i < items.size() && count < ITEM_MAX_INSTANCES; ++i) {
    const glm::dvec3 center = glm::mix(items.previousPosition[i], items.position[i], partial);
    const glm::dvec3 offsetToCamera = center - camera;
    if (glm::dot(offsetToCamera, offsetToCamera) > kItemRenderDistance * kItemRenderDistance) {
      continue;
    }
    pushBody(items.stack[i], center, glm::mix(items.previousPosition[i], items.position[i], previousPartial),
             glm::slerp(items.previousOrientation[i], items.orientation[i], partial),
             glm::slerp(items.previousOrientation[i], items.orientation[i], previousPartial));
  }
  // Flights: ease in (t^2, like ItemPickupParticle) from where the item was to the player's middle (followed while
  // it moves) or to the stack it merged into.
  constexpr double kStandingEyeHeight = 1.62;
  constexpr double kCollectHeight = 0.5; // above the feet
  const glm::dvec3 playerMiddle = player.eyePosition() - glm::dvec3(0.0, kStandingEyeHeight - kCollectHeight, 0.0);
  for (const Game::ItemFlightAnimation &animation : itemFlights) {
    const ItemEntityWorld::Flight &flight = animation.flight;
    const glm::dvec3 to = flight.toCollector ? playerMiddle : flight.to;
    const auto at = [&](double seconds) {
      const double t = std::clamp(seconds / Game::ITEM_FLIGHT_SECONDS, 0.0, 1.0);
      return glm::mix(flight.from, to, t * t);
    };
    pushBody(flight.stack, at(animation.seconds), at(animation.seconds - lastFrameDeltaSeconds), flight.orientation,
             flight.orientation);
  }
  if (count == 0) {
    return;
  }
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *itemEntityPipeline);
  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *outlinePipelineLayout, 0,
                                   *descriptorSets[frameIndex], nullptr);
  commandBuffer.bindVertexBuffers(0, *itemInstanceBuffers[frameIndex], vk::DeviceSize{0});
  commandBuffer.draw(kCubeVertexCount, count, 0, 0);
}

void VulkanEngine::recordOutline(vk::raii::CommandBuffer &commandBuffer) {
  const std::optional<cpuworld::BlockXYZ> &outlineTarget = game->outlineTarget();
  if (!outlineTarget) {
    return;
  }
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *outlinePipeline);
  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *outlinePipelineLayout, 0,
                                   *descriptorSets[frameIndex], nullptr);
  // A hair larger than the block, so its edges sit just outside the faces they outline.
  constexpr float grow = 0.002f; // blocks
  // Relative to the render origin in integers, then converted: exact (camera-relative rendering).
  const glm::vec3 block(glm::ivec3((*outlineTarget)[0], (*outlineTarget)[1], (*outlineTarget)[2]) - renderOrigin);
  const float lineWidth = std::max(1.0f, std::round(static_cast<float>(swapChainExtent.height) / 400.0f));
  const gpu::OutlineParams params{.boxMin = glm::vec4(block - grow, lineWidth),
                                  .boxMax = glm::vec4(block + 1.0f + grow, 0.0f)};
  constexpr vk::ShaderStageFlags stages = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment;
  commandBuffer.pushConstants(*outlinePipelineLayout, stages, 0, sizeof(params), &params);
  commandBuffer.draw(kOutlineVertexCount, 1, 0, 0);

  // Survival cracks on the block being broken (Minecraft shows stage floor(progress * 10) from the first tick).
  if (game->destroyTarget() == outlineTarget) {
    const auto stage = std::min(static_cast<uint32_t>(game->destroyProgress() * 10.0f), DESTROY_STAGES - 1);
    const gpu::OutlineParams crackParams{.boxMin = glm::vec4(block, static_cast<float>(destroyStageSlot + stage)),
                                         .boxMax = glm::vec4(block + 1.0f, 0.0f)};
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *crackPipeline);
    commandBuffer.pushConstants(*outlinePipelineLayout, stages, 0, sizeof(crackParams), &crackParams);
    commandBuffer.draw(kCubeVertexCount, 1, 0, 0);
  }
}

uint8_t VulkanEngine::overlayGlyphIndex(char c) {
  static constexpr std::string_view glyphs = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ:.+-/()";
  if (c >= 'a' && c <= 'z') {
    c = static_cast<char>(c - 'a' + 'A');
  }
  const size_t index = glyphs.find(c);
  return index == std::string_view::npos ? 0u : static_cast<uint8_t>(index);
}

void VulkanEngine::recordOverlay(vk::raii::CommandBuffer &commandBuffer, uint32_t imageIndex) {
  const Player &player = game->player();
  // Formatted into fixed buffers: no heap allocation per frame (the XYZ line outgrew std::string's SSO).
  const char *mode = player.waitingForTerrain()                 ? "LOADING"
                     : player.mode() == Player::Mode::Spectator ? ""
                     : player.mode() == Player::Mode::Flying    ? " FLYING"
                     : player.swimming()                        ? " SWIMMING"
                                                                : " WALKING";
  static constexpr std::array<const char *, Player::kGameModeCount> GAME_MODE_LABELS{"CREATIVE", "SURVIVAL",
                                                                                     "ADVENTURE", "SPECTATOR"};
  const char *gameModeLabel = GAME_MODE_LABELS[static_cast<size_t>(player.gameMode())];
  const glm::dvec3 &feet = player.feetPosition();
  std::array<std::array<char, gpu::OVERLAY_COLUMNS + 1>, gpu::OVERLAY_LINES> buffers{};
  std::array<std::string_view, gpu::OVERLAY_LINES> lines{};
  // printf into line `row`, truncated to gpu::OVERLAY_COLUMNS.
  const auto print = [&](uint32_t row, const char *format, auto... args) {
    const int written = std::snprintf(buffers[row].data(), buffers[row].size(), format, args...);
    const size_t length = std::min<size_t>(static_cast<size_t>(std::max(written, 0)), gpu::OVERLAY_COLUMNS);
    lines[row] = {buffers[row].data(), length};
  };
  // SKY: skylight at the feet cell, like F3's client light.
  const std::optional<uint32_t> feetSkyLight =
      cpuWorld ? cpuWorld->skyLightAt(static_cast<int32_t>(std::floor(feet.x)), static_cast<int32_t>(std::floor(feet.y)),
                                      static_cast<int32_t>(std::floor(feet.z)))
               : std::nullopt;
  if (feetSkyLight) {
    print(0, "FPS %d SKY %u", static_cast<int>(std::lround(displayedFps)), *feetSkyLight);
  } else {
    print(0, "FPS %d", static_cast<int>(std::lround(displayedFps)));
  }
  print(1, "%s %s%s", smoothTerrain ? "SMOOTH" : "MESH", gameModeLabel, mode);
  print(2, "VIEW %s", terrainViewName(terrainView));
  print(3, "XYZ %lld %lld %lld", static_cast<long long>(std::floor(feet.x)), static_cast<long long>(std::floor(feet.y)),
        static_cast<long long>(std::floor(feet.z)));
  gpu::OverlayParams params{
      .screenSize = {static_cast<float>(swapChainExtent.width), static_cast<float>(swapChainExtent.height)},
      .scale = std::max(1.0f, std::round(static_cast<float>(swapChainExtent.height) / 540.0f)),
      .columns = 0,
      .text = {}};
  // print already truncated every line to gpu::OVERLAY_COLUMNS.
  for (const std::string_view line : lines) {
    params.columns = std::max(params.columns, static_cast<uint32_t>(line.size()));
  }
  std::array<uint8_t, gpu::OVERLAY_LINES * gpu::OVERLAY_COLUMNS> glyphs{};
  for (uint32_t row = 0; row < gpu::OVERLAY_LINES; ++row) {
    const std::string_view line = lines[row];
    const auto length = static_cast<uint32_t>(line.size());
    const uint32_t padding = params.columns - length; // right-align
    for (uint32_t i = 0; i < length; ++i) {
      glyphs[row * gpu::OVERLAY_COLUMNS + padding + i] = overlayGlyphIndex(line[i]);
    }
  }
  static_assert(sizeof(params.text) == sizeof(glyphs));
  std::memcpy(params.text, glyphs.data(), glyphs.size());

  // The TAA pass just wrote this image as a color attachment; order the overlay's blend after it.
  const vk::MemoryBarrier2 taaDone{.srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                   .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                                   .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                   .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentRead |
                                                    vk::AccessFlagBits2::eColorAttachmentWrite};
  commandBuffer.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &taaDone});

  const vk::RenderingAttachmentInfo overlayAttachment{.imageView = swapChainImageViews[imageIndex],
                                                      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                                      .loadOp = vk::AttachmentLoadOp::eLoad,
                                                      .storeOp = vk::AttachmentStoreOp::eStore};
  commandBuffer.beginRendering(vk::RenderingInfo{.renderArea = {.offset = {0, 0}, .extent = swapChainExtent},
                                                 .layerCount = 1,
                                                 .colorAttachmentCount = 1,
                                                 .pColorAttachments = &overlayAttachment});
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *overlayPipeline);
  commandBuffer.setViewport(0, vk::Viewport(0.0f, 0.0f, static_cast<float>(swapChainExtent.width),
                                            static_cast<float>(swapChainExtent.height), 0.0f, 1.0f));
  commandBuffer.setScissor(0, vk::Rect2D(vk::Offset2D(0, 0), swapChainExtent));
  commandBuffer.pushConstants(*overlayPipelineLayout,
                              vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0, sizeof(params),
                              &params);
  commandBuffer.draw(kQuadVertexCount, 1, 0, 0);
  // Spectators get no crosshair, like the rest of the HUD (recordGui).
  if (player.gameMode() != Player::GameMode::Spectator) {
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *crosshairPipeline);
    commandBuffer.draw(kCrosshairVertexCount, 1, 0, 0);
  }
  recordGui(commandBuffer);
  commandBuffer.endRendering();
}

void VulkanEngine::recordScreenshotCopy(vk::raii::CommandBuffer &commandBuffer, uint32_t imageIndex) {
  const vk::DeviceSize bytes = static_cast<vk::DeviceSize>(swapChainExtent.width) * swapChainExtent.height * 4u;
  auto [buffer, memory] = createBuffer(bytes, vk::BufferUsageFlagBits::eTransferDst,
                                       vk::MemoryPropertyFlagBits::eHostVisible |
                                           vk::MemoryPropertyFlagBits::eHostCoherent);
  screenshotBuffer = std::move(buffer);
  screenshotMemory = std::move(memory);
  transitionImageLayout(swapChainImages[imageIndex], vk::ImageLayout::eColorAttachmentOptimal,
                        vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eColorAttachmentWrite,
                        vk::AccessFlagBits2::eTransferRead, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                        vk::PipelineStageFlagBits2::eTransfer, vk::ImageAspectFlagBits::eColor);
  const vk::BufferImageCopy region{.bufferOffset = 0,
                                   .bufferRowLength = 0,
                                   .bufferImageHeight = 0,
                                   .imageSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                                        .mipLevel = 0,
                                                        .baseArrayLayer = 0,
                                                        .layerCount = 1},
                                   .imageOffset = {0, 0, 0},
                                   .imageExtent = {swapChainExtent.width, swapChainExtent.height, 1}};
  commandBuffer.copyImageToBuffer(swapChainImages[imageIndex], vk::ImageLayout::eTransferSrcOptimal,
                                  *screenshotBuffer, region);
}

void VulkanEngine::writeScreenshot() {
  queue.waitIdle();
  const uint32_t width = swapChainExtent.width;
  const uint32_t height = swapChainExtent.height;
  const size_t bytes = static_cast<size_t>(width) * height * 4u;
  auto *pixels = static_cast<uint8_t *>(screenshotMemory.mapMemory(0, bytes));
  std::vector<uint8_t> rgba(pixels, pixels + bytes);
  screenshotMemory.unmapMemory();
  const vk::Format format = swapChainSurfaceFormat.format;
  if (format == vk::Format::eB8G8R8A8Srgb || format == vk::Format::eB8G8R8A8Unorm) {
    for (size_t i = 0; i < bytes; i += 4) {
      std::swap(rgba[i], rgba[i + 2]);
    }
  }
  for (size_t i = 3; i < bytes; i += 4) {
    rgba[i] = 255;
  }
  if (stbi_write_png(screenshotPath.c_str(), static_cast<int>(width), static_cast<int>(height), 4, rgba.data(),
                     static_cast<int>(width * 4u)) == 0) {
    std::cerr << "failed to write screenshot " << screenshotPath << '\n';
  } else {
    std::clog << "Screenshot: " << screenshotPath << '\n';
  }
  screenshotPath.clear();
  glfwSetWindowShouldClose(window, GLFW_TRUE);
}

void VulkanEngine::recordGui(vk::raii::CommandBuffer &commandBuffer) {
  guiBatch.begin(static_cast<int>(swapChainExtent.width), static_cast<int>(swapChainExtent.height),
                 gui::guiScale(static_cast<int>(swapChainExtent.height)));
  if (worldMenu) {
    worldMenu->draw(guiBatch, guiContext);
  } else {
    const Player &player = game->player();
    const inv::Inventory &inventory = game->inventory();
    // Minecraft's HUD per game mode: spectator shows none of it, creative only the hotbar, survival and adventure
    // add health, hunger and XP.
    if (player.gameMode() != Player::GameMode::Spectator) {
      gui::HudState hud;
      std::copy_n(inventory.items.begin(), inv::kHotbarSlots, hud.hotbar.begin());
      hud.offhand = inventory.offhand();
      hud.selected = inventory.selected;
      hud.survivalLike = player.survivalLike();
      hud.health = static_cast<int>(std::ceil(std::max(player.health(), 0.0f)));
      hud.hurtFlash = player.hurtFlashing();
      gui::drawHud(guiBatch, guiContext, hud);
    }
    if (game->gameModeSwitcherOpen()) {
      const auto iconBlock = [&](std::string_view name) {
        const auto it =
            std::ranges::find_if(blockRegistry.blocks, [&](const blocks::Block &b) { return b.name == name; });
        return static_cast<uint16_t>(it != blockRegistry.blocks.end() ? it->id : 0u);
      };
      // Switcher order (Player::GameMode): creative, survival, adventure, spectator.
      gui::drawGameModeSwitcher(guiBatch, guiContext, static_cast<int>(game->gameModeSelection()),
                                Game::gameModeName(game->gameModeSelection()),
                                {iconBlock("grass"), iconBlock("log"), iconBlock("stone"), iconBlock("leaves")});
    }
    if (std::optional<gui::InventoryScreen> &screen = game->screen()) {
      screen->layout(guiBatch.width(), guiBatch.height());
      screen->draw(guiBatch, guiContext);
    }
  }
  const auto &quads = guiBatch.quads();
  const auto quadCount = static_cast<uint32_t>(std::min<size_t>(quads.size(), GUI_MAX_QUADS));
  if (quadCount == 0) {
    return;
  }
  std::memcpy(guiQuadMapped[frameIndex], quads.data(), sizeof(gui::Quad) * quadCount);
  const glm::vec2 screenSize{static_cast<float>(swapChainExtent.width), static_cast<float>(swapChainExtent.height)};
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, *guiPipeline);
  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *overlayPipelineLayout, 0,
                                   *descriptorSets[frameIndex], nullptr);
  commandBuffer.pushConstants(*overlayPipelineLayout,
                              vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0,
                              sizeof(screenSize), &screenSize);
  commandBuffer.bindVertexBuffers(0, *guiQuadBuffers[frameIndex], vk::DeviceSize{0});
  commandBuffer.draw(kQuadVertexCount, quadCount, 0, 0);
}
