// VulkanEngine: images, buffers, textures and samplers.
#include "vulkan_engine.hpp"

namespace {

constexpr vk::MemoryPropertyFlags HOST_VISIBLE_COHERENT =
    vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;

// Block texture files are 16 px wide and 16 * N tall: N animation frames, top first. The frame count is packed into
// 8 bits of gpu::BlockFace::animation.
constexpr int BLOCK_TEXTURE_SIDE = 16;
constexpr int MAX_ANIMATION_FRAMES = 255;
constexpr size_t RGBA_BYTES = 4;
constexpr size_t BLOCK_TEXTURE_FRAME_BYTES = size_t{BLOCK_TEXTURE_SIDE} * BLOCK_TEXTURE_SIDE * RGBA_BYTES;

/** RGBA8 pixels of an image file, freed with stbi_image_free. */
struct RgbaImage {
  std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels{nullptr, &stbi_image_free};
  int width = 0;
  int height = 0;
};

/** Load an image file as RGBA8; throws if it can't be read. */
RgbaImage loadRgbaImage(const std::string &path) {
  RgbaImage image;
  int channels = 0;
  image.pixels.reset(stbi_load(path.c_str(), &image.width, &image.height, &channels, STBI_rgb_alpha));
  if (!image.pixels) {
    throw std::runtime_error("failed to load texture image: " + path);
  }
  return image;
}

} // namespace

template <typename Mapped>
void VulkanEngine::appendMappedBuffer(vk::DeviceSize size, vk::BufferUsageFlags usage,
                                      std::vector<vk::raii::Buffer> &buffers,
                                      std::vector<vk::raii::DeviceMemory> &memories, std::vector<Mapped *> &mapped) {
  auto [buffer, memory] = createBuffer(size, usage, HOST_VISIBLE_COHERENT);
  buffers.push_back(std::move(buffer));
  memories.push_back(std::move(memory));
  mapped.push_back(static_cast<Mapped *>(memories.back().mapMemory(0, size)));
}

void VulkanEngine::createHzbResources() {
  // Mip 0 is half the next power of two of the swapchain size, so every mip halves exactly.
  const auto mip0Side = [](uint32_t swapChainSide) {
    return std::min(std::max(std::bit_ceil(swapChainSide) / 2u, 1u), HZB_MAX_MIP0_SIDE);
  };
  hzbSize = vk::Extent2D{mip0Side(swapChainExtent.width), mip0Side(swapChainExtent.height)};
  hzbMipCount = static_cast<uint32_t>(std::bit_width(std::max(hzbSize.width, hzbSize.height)));
  auto [image, memory] = createImage(hzbSize.width, hzbSize.height, vk::Format::eR32Sfloat, vk::ImageTiling::eOptimal,
                                     vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
                                     vk::MemoryPropertyFlagBits::eDeviceLocal, hzbMipCount);
  hzbImage = std::move(image);
  hzbImageMemory = std::move(memory);
  hzbView = createImageView(*hzbImage, vk::Format::eR32Sfloat, vk::ImageAspectFlagBits::eColor, hzbMipCount);
  hzbMipViews.clear();
  for (uint32_t mip = 0; mip < hzbMipCount; ++mip) {
    hzbMipViews.emplace_back(
        device, vk::ImageViewCreateInfo{.image = *hzbImage,
                                        .viewType = vk::ImageViewType::e2D,
                                        .format = vk::Format::eR32Sfloat,
                                        .subresourceRange = {vk::ImageAspectFlagBits::eColor, mip, 1, 0, 1}});
  }
  hzbImageInitialized = false;
  hzbValid = false;

  // One set: the resolved depth (a single image shared by every frame) and every mip.
  const std::array<vk::DescriptorPoolSize, 2> poolSizes{
      {{.type = vk::DescriptorType::eSampledImage, .descriptorCount = 1},
       {.type = vk::DescriptorType::eStorageImage, .descriptorCount = gpu::MAX_HZB_MIPS}}};
  hzbDescriptorPool = vk::raii::DescriptorPool(
      device, vk::DescriptorPoolCreateInfo{.flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                                           .maxSets = 1,
                                           .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
                                           .pPoolSizes = poolSizes.data()});
  hzbSet = std::move(device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo{
      .descriptorPool = *hzbDescriptorPool, .descriptorSetCount = 1, .pSetLayouts = &*hzbSetLayout})[0]);

  std::array<vk::DescriptorImageInfo, gpu::MAX_HZB_MIPS> mipInfos{};
  for (uint32_t mip = 0; mip < gpu::MAX_HZB_MIPS; ++mip) {
    mipInfos[mip] = {.imageView = *hzbMipViews[std::min(mip, hzbMipCount - 1u)],
                     .imageLayout = vk::ImageLayout::eGeneral};
  }
  const vk::DescriptorImageInfo depthInfo{.imageView = *resolvedDepthImageView,
                                          .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
  const std::array<vk::WriteDescriptorSet, 2> writes{{{.dstSet = *hzbSet,
                                                       .dstBinding = 0,
                                                       .descriptorCount = 1,
                                                       .descriptorType = vk::DescriptorType::eSampledImage,
                                                       .pImageInfo = &depthInfo},
                                                      {.dstSet = *hzbSet,
                                                       .dstBinding = 1,
                                                       .descriptorCount = gpu::MAX_HZB_MIPS,
                                                       .descriptorType = vk::DescriptorType::eStorageImage,
                                                       .pImageInfo = mipInfos.data()}}};
  device.updateDescriptorSets(writes, {});

  // Binding 7 of every scene set: the whole pyramid, for taskMain.
  const vk::DescriptorImageInfo taskInfo{.imageView = *hzbView, .imageLayout = vk::ImageLayout::eGeneral};
  std::vector<vk::WriteDescriptorSet> taskWrites;
  for (const auto *sets : sceneDescriptorSetsByKind()) {
    for (const auto &set : *sets) {
      taskWrites.push_back({.dstSet = *set,
                            .dstBinding = 7,
                            .descriptorCount = 1,
                            .descriptorType = vk::DescriptorType::eSampledImage,
                            .pImageInfo = &taskInfo});
    }
  }
  device.updateDescriptorSets(taskWrites, {});
}

void VulkanEngine::createDepthResources() {
  const vk::Format depthFormat = findDepthFormat();
  // One set of targets shared by every frame: frames run on one queue, and each frame's first barriers order its
  // writes after the previous frame's reads. Per-image copies would only cost VRAM.
  const auto makeTarget = [&](vk::Format format, vk::ImageUsageFlags usage, vk::ImageAspectFlags aspect,
                              vk::SampleCountFlagBits samples, vk::raii::Image &image, vk::raii::DeviceMemory &memory,
                              vk::raii::ImageView &view) {
    std::tie(image, memory) = createImage(swapChainExtent.width, swapChainExtent.height, format,
                                          vk::ImageTiling::eOptimal, usage, vk::MemoryPropertyFlagBits::eDeviceLocal,
                                          1, samples);
    view = createImageView(*image, format, aspect);
  };
  const auto color = vk::ImageAspectFlagBits::eColor;
  const auto single = vk::SampleCountFlagBits::e1; // no MSAA
  makeTarget(swapChainSurfaceFormat.format,
             vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled, // never copied from
             color, single, sceneColorImage, sceneColorImageMemory, sceneColorImageView);
  makeTarget(swapChainSurfaceFormat.format, vk::ImageUsageFlagBits::eColorAttachment, color, RENDER_SAMPLE_COUNT,
             multisampleColorImage, multisampleColorImageMemory, multisampleColorImageView);
  makeTarget(MOTION_FORMAT, vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled, color,
             single, motionImage, motionImageMemory, motionImageView);
  makeTarget(MOTION_FORMAT, vk::ImageUsageFlagBits::eColorAttachment, color, RENDER_SAMPLE_COUNT,
             multisampleMotionImage, multisampleMotionImageMemory, multisampleMotionImageView);
  // Never sampled (Hi-Z and the water fog read the resolve below), so the driver can keep it compressed.
  makeTarget(depthFormat, vk::ImageUsageFlagBits::eDepthStencilAttachment, vk::ImageAspectFlagBits::eDepth,
             RENDER_SAMPLE_COUNT, depthImage, depthImageMemory, depthImageView);
  makeTarget(depthFormat, vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
             vk::ImageAspectFlagBits::eDepth, single, resolvedDepthImage, resolvedDepthImageMemory,
             resolvedDepthImageView);
  for (size_t i = 0; i < taaHistoryImages.size(); ++i) {
    makeTarget(TAA_HISTORY_FORMAT, vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
               color, single, taaHistoryImages[i], taaHistoryImageMemories[i], taaHistoryImageViews[i]);
  }
}

vk::Format VulkanEngine::findSupportedFormat(const std::vector<vk::Format> &candidates, vk::ImageTiling tiling,
                                             vk::FormatFeatureFlags features) {
  const auto hasFeatures = [&](vk::FormatFeatureFlags available) { return (available & features) == features; };
  for (const auto format : candidates) {
    const vk::FormatProperties formatProperties = physicalDevice.getFormatProperties(format);
    if ((tiling == vk::ImageTiling::eLinear && hasFeatures(formatProperties.linearTilingFeatures)) ||
        (tiling == vk::ImageTiling::eOptimal && hasFeatures(formatProperties.optimalTilingFeatures))) {
      return format;
    }
  }

  throw std::runtime_error("failed to find supported format!");
}

vk::Format VulkanEngine::findDepthFormat() {
  return findSupportedFormat(
      {vk::Format::eD32Sfloat, vk::Format::eD32SfloatS8Uint, vk::Format::eD24UnormS8Uint}, vk::ImageTiling::eOptimal,
      vk::FormatFeatureFlagBits::eDepthStencilAttachment | vk::FormatFeatureFlagBits::eSampledImage);
}

void VulkanEngine::createTextureImage(const stbi_uc *pixels, int texWidth, int texHeight, vk::raii::Image &image,
                                      vk::raii::DeviceMemory &imageMemory, uint32_t mipLevels) {
  textureMipLevels.push_back(mipLevels);
  const auto formatFeatures = physicalDevice.getFormatProperties(TEXTURE_FORMAT).optimalTilingFeatures;
  constexpr auto requiredBlitFeatures = vk::FormatFeatureFlagBits::eBlitSrc | vk::FormatFeatureFlagBits::eBlitDst |
                                        vk::FormatFeatureFlagBits::eSampledImageFilterLinear;
  if ((formatFeatures & requiredBlitFeatures) != requiredBlitFeatures) {
    throw std::runtime_error("texture format does not support linear mipmap blits");
  }
  const vk::DeviceSize imageSize = static_cast<vk::DeviceSize>(texWidth) * static_cast<vk::DeviceSize>(texHeight) *
                                   RGBA_BYTES;

  auto [stagingBuffer, stagingBufferMemory] =
      createBuffer(imageSize, vk::BufferUsageFlagBits::eTransferSrc, HOST_VISIBLE_COHERENT);
  std::memcpy(stagingBufferMemory.mapMemory(0, imageSize), pixels, static_cast<size_t>(imageSize));
  stagingBufferMemory.unmapMemory();

  std::tie(image, imageMemory) = createImage(
      static_cast<uint32_t>(texWidth), static_cast<uint32_t>(texHeight), TEXTURE_FORMAT, vk::ImageTiling::eOptimal,
      vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
      vk::MemoryPropertyFlagBits::eDeviceLocal, mipLevels);

  vk::raii::CommandBuffer commandBuffer = beginSingleTimeCommands();
  transitionImageLayout(commandBuffer, image, vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal, 0,
                        mipLevels);
  copyBufferToImage(commandBuffer, stagingBuffer, image, static_cast<uint32_t>(texWidth),
                    static_cast<uint32_t>(texHeight));

  // Each mip is a linear blit of the one above; a mip turns shader-read-only once the next one is made from it.
  int32_t mipWidth = texWidth;
  int32_t mipHeight = texHeight;
  for (uint32_t mipLevel = 1; mipLevel < mipLevels; ++mipLevel) {
    transitionImageLayout(commandBuffer, image, vk::ImageLayout::eTransferDstOptimal,
                          vk::ImageLayout::eTransferSrcOptimal, mipLevel - 1u, 1);

    const int32_t nextMipWidth = std::max(mipWidth / 2, 1);
    const int32_t nextMipHeight = std::max(mipHeight / 2, 1);
    vk::ImageBlit blit{
        .srcSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                           .mipLevel = mipLevel - 1u,
                           .baseArrayLayer = 0,
                           .layerCount = 1},
        .srcOffsets = std::array<vk::Offset3D, 2>{vk::Offset3D{0, 0, 0}, vk::Offset3D{mipWidth, mipHeight, 1}},
        .dstSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                           .mipLevel = mipLevel,
                           .baseArrayLayer = 0,
                           .layerCount = 1},
        .dstOffsets =
            std::array<vk::Offset3D, 2>{vk::Offset3D{0, 0, 0}, vk::Offset3D{nextMipWidth, nextMipHeight, 1}}};
    commandBuffer.blitImage(image, vk::ImageLayout::eTransferSrcOptimal, image, vk::ImageLayout::eTransferDstOptimal,
                            blit, vk::Filter::eLinear);

    transitionImageLayout(commandBuffer, image, vk::ImageLayout::eTransferSrcOptimal,
                          vk::ImageLayout::eShaderReadOnlyOptimal, mipLevel - 1u, 1);
    mipWidth = nextMipWidth;
    mipHeight = nextMipHeight;
  }
  transitionImageLayout(commandBuffer, image, vk::ImageLayout::eTransferDstOptimal,
                        vk::ImageLayout::eShaderReadOnlyOptimal, mipLevels - 1u, 1);
  endSingleTimeCommands(std::move(commandBuffer));
}

uint32_t VulkanEngine::addTexture(const stbi_uc *pixels, int width, int height, uint32_t mipLevels) {
  if (textureImages.size() >= textureDescriptorCapacity) {
    throw std::runtime_error("texture descriptor capacity is too small for the loaded textures");
  }
  const auto slot = static_cast<uint32_t>(textureImages.size());
  textureImages.emplace_back(nullptr);
  textureImageMemories.emplace_back(nullptr);
  createTextureImage(pixels, width, height, textureImages.back(), textureImageMemories.back(), mipLevels);
  return slot;
}

void VulkanEngine::createTextureImages() {
  blockRegistry = blocks::loadRegistry("blocks.txt", "textures/");
  resolveTerrainBlockIds();
  // Bindless slots, in this order: block texture frames, GUI sprites, the font, the destroy stages.
  loadBlockTextures();
  loadGuiTextures();
  loadDestroyStageTextures();
  initGuiContext();
  buildCreativeCatalog();
}

void VulkanEngine::resolveTerrainBlockIds() {
  for (size_t layer = 0; layer < world::kTerrainLayerBlocks.size(); ++layer) {
    const auto lane = static_cast<glm::length_t>(layer); // gpu::uint4 lane of this layer
    terrainLayerBlocks[lane] = blockRegistry.idOf(world::kTerrainLayerBlocks[layer]);
    terrainLayerFillerBlocks[lane] = blockRegistry.idOf(world::kTerrainLayerFillerBlocks[layer]);
    terrainLayerDeepBlocks[lane] = blockRegistry.idOf(world::kTerrainLayerDeepBlocks[layer]);
  }
  treeLogBlock = blockRegistry.idOf(world::kTreeLogBlock);
  treeLeavesBlock = blockRegistry.idOf(world::kTreeLeavesBlock);
}

void VulkanEngine::loadBlockTextures() {
  const auto &texturePaths = blockRegistry.texturePaths;
  if (texturePaths.size() > textureDescriptorCapacity) {
    throw std::runtime_error("texture descriptor capacity is too small for the loaded textures");
  }

  // Each animation frame is its own bindless texture, at consecutive slots.
  textureSlots.clear();
  textureFrames.clear();
  for (const std::string &path : texturePaths) {
    const RgbaImage image = loadRgbaImage(path);
    const int frames = image.height / BLOCK_TEXTURE_SIDE;
    if (image.width != BLOCK_TEXTURE_SIDE || image.height % BLOCK_TEXTURE_SIDE != 0 || frames < 1 ||
        frames > MAX_ANIMATION_FRAMES) {
      throw std::runtime_error("block texture must be 16 px wide and 16 * N (N = 1..255 frames) tall: " + path);
    }
    textureSlots.push_back(static_cast<uint32_t>(textureImages.size()));
    textureFrames.push_back(static_cast<uint32_t>(frames));
    for (int frame = 0; frame < frames; ++frame) {
      addTexture(image.pixels.get() + static_cast<size_t>(frame) * BLOCK_TEXTURE_FRAME_BYTES, BLOCK_TEXTURE_SIDE,
                 BLOCK_TEXTURE_SIDE);
    }
  }
}

void VulkanEngine::loadGuiTextures() {
  // A single mip: the GUI shader reads texels with Load.
  constexpr uint32_t guiMipLevels = 1;
  guiSprites.byName.clear();
  for (const std::string_view name : gui::spriteNames()) {
    const std::string path = "textures/gui/" + std::string(name) + ".png";
    const RgbaImage image = loadRgbaImage(path);
    gui::Sprite sprite;
    sprite.width = image.width;
    sprite.height = image.height;
    sprite.texture = addTexture(image.pixels.get(), image.width, image.height, guiMipLevels);
    if (std::ifstream meta(path + ".mcmeta"); meta) {
      const std::string text((std::istreambuf_iterator<char>(meta)), std::istreambuf_iterator<char>());
      gui::parseScaling(text, sprite);
    }
    guiSprites.byName.emplace(std::string(name), sprite);
  }

  const RgbaImage font = loadRgbaImage("textures/font/ascii.png");
  const uint32_t fontSlot = addTexture(font.pixels.get(), font.width, font.height, guiMipLevels);
  guiFont = gui::Font::fromPixels(font.pixels.get(), font.width, font.height, fontSlot);
}

void VulkanEngine::loadDestroyStageTextures() {
  destroyStageSlot = static_cast<uint32_t>(textureImages.size());
  for (uint32_t stage = 0; stage < DESTROY_STAGES; ++stage) {
    const RgbaImage image = loadRgbaImage("textures/overlay/destroy_stage_" + std::to_string(stage) + ".png");
    addTexture(image.pixels.get(), image.width, image.height);
  }
}

void VulkanEngine::initGuiContext() {
  guiContext.sprites = &guiSprites;
  guiContext.font = &guiFont;
  guiContext.icons.assign(blockRegistry.maxId() + 1u, gui::BlockIcon{});
  for (const blocks::Block &block : blockRegistry.blocks) {
    const auto channel = [&](size_t i) {
      return static_cast<uint32_t>(std::lround(std::clamp(block.tint[i], 0.0f, 1.0f) * 255.0f));
    };
    guiContext.icons[block.id] = gui::BlockIcon{
        .top = textureSlots[block.faces[2].texture],    // +y
        .side = textureSlots[block.faces[4].texture],   // +z
        .bottom = textureSlots[block.faces[3].texture], // -y
        .tint = channel(0) | (channel(1) << 8u) | (channel(2) << 16u) | 0xff000000u,
        .valid = true};
  }
}

void VulkanEngine::buildCreativeCatalog() {
  creativeCatalog.clear();
  for (const blocks::Block &block : blockRegistry.blocks) {
    if (block.creative) {
      creativeCatalog.push_back(gui::CreativeItem{
          .block = static_cast<uint16_t>(block.id), .name = block.displayName, .category = block.category});
    }
  }
}

void VulkanEngine::createBlockFaceBuffer() {
  // Indexed by block ID, which has a gap between the opaque (0..) and non-opaque (512..) ranges; gaps stay zero.
  std::vector<gpu::BlockFace> faces((blockRegistry.maxId() + 1u) * blocks::kFaceCount, gpu::BlockFace{});
  for (const blocks::Block &block : blockRegistry.blocks) {
    const auto frameMs = static_cast<uint32_t>(std::lround(std::clamp(block.frameTime, 0.001f, 60.0f) * 1000.0f));
    for (size_t faceIndex = 0; faceIndex < blocks::kFaceCount; ++faceIndex) {
      const blocks::Face &face = block.faces[faceIndex];
      const uint32_t lodTexture = face.hasLodTexture ? face.lodTexture : face.texture;
      faces[block.id * blocks::kFaceCount + faceIndex] = {
          .texture = textureSlots[face.texture],
          .lodTexture = textureSlots[lodTexture],
          .flags = (face.randomRotation ? gpu::BLOCK_FACE_RANDOM_ROTATION : 0u) |
                   (face.hasLodTexture ? gpu::BLOCK_FACE_HAS_LOD_TEXTURE : 0u) |
                   (block.fluid != blocks::Fluid::None ? gpu::BLOCK_FACE_FLUID : 0u),
          .animation = textureFrames[face.texture] | (textureFrames[lodTexture] << 8u) | (frameMs << 16u),
          .lodTint = {block.lodTint[0], block.lodTint[1], block.lodTint[2], 1.0f},
          .tint = {block.tint[0], block.tint[1], block.tint[2], 1.0f},
          .farTint = {block.farTint[0], block.farTint[1], block.farTint[2], 1.0f}};
    }
  }

  std::tie(blockFaceBuffer, blockFaceBufferMemory) = createDeviceLocalBuffer(
      faces.data(), faces.size() * sizeof(gpu::BlockFace), vk::BufferUsageFlagBits::eStorageBuffer);
}

void VulkanEngine::createTextureImageViews() {
  textureImageViews.reserve(textureImages.size());
  for (size_t i = 0; i < textureImages.size(); ++i) {
    textureImageViews.emplace_back(
        createImageView(*textureImages[i], TEXTURE_FORMAT, vk::ImageAspectFlagBits::eColor, textureMipLevels[i]));
  }
}

void VulkanEngine::createTextureSampler() {
  const vk::PhysicalDeviceProperties properties = physicalDevice.getProperties();
  const vk::SamplerCreateInfo samplerInfo{.magFilter = vk::Filter::eNearest,
                                          .minFilter = vk::Filter::eNearest,
                                          .mipmapMode = vk::SamplerMipmapMode::eLinear,
                                          .addressModeU = vk::SamplerAddressMode::eRepeat,
                                          .addressModeV = vk::SamplerAddressMode::eRepeat,
                                          .addressModeW = vk::SamplerAddressMode::eRepeat,
                                          .mipLodBias = 0.0f,
                                          .anisotropyEnable = vk::True,
                                          .maxAnisotropy = properties.limits.maxSamplerAnisotropy,
                                          .compareEnable = vk::False,
                                          .compareOp = vk::CompareOp::eAlways,
                                          .minLod = 0.0f,
                                          .maxLod = static_cast<float>(TEXTURE_MIP_LEVELS - 1u)};
  textureSampler = vk::raii::Sampler(device, samplerInfo);
}

void VulkanEngine::createTaaSampler() {
  const vk::SamplerCreateInfo samplerInfo{.magFilter = vk::Filter::eLinear,
                                          .minFilter = vk::Filter::eLinear,
                                          .mipmapMode = vk::SamplerMipmapMode::eNearest,
                                          .addressModeU = vk::SamplerAddressMode::eClampToEdge,
                                          .addressModeV = vk::SamplerAddressMode::eClampToEdge,
                                          .addressModeW = vk::SamplerAddressMode::eClampToEdge,
                                          .maxAnisotropy = 1.0f,
                                          .compareOp = vk::CompareOp::eAlways,
                                          .minLod = 0.0f,
                                          .maxLod = 0.0f};
  taaSampler = vk::raii::Sampler(device, samplerInfo);
}

vk::raii::ImageView VulkanEngine::createImageView(vk::Image const &image, vk::Format format,
                                                  vk::ImageAspectFlags aspectFlags, uint32_t mipLevels) {
  const vk::ImageViewCreateInfo viewInfo{.image = image,
                                         .viewType = vk::ImageViewType::e2D,
                                         .format = format,
                                         .subresourceRange = {.aspectMask = aspectFlags,
                                                              .baseMipLevel = 0,
                                                              .levelCount = mipLevels,
                                                              .baseArrayLayer = 0,
                                                              .layerCount = 1}};
  return vk::raii::ImageView(device, viewInfo);
}

std::pair<vk::raii::Image, vk::raii::DeviceMemory>
VulkanEngine::createImage(uint32_t width, uint32_t height, vk::Format format, vk::ImageTiling tiling,
                          vk::ImageUsageFlags usage, vk::MemoryPropertyFlags properties, uint32_t mipLevels,
                          vk::SampleCountFlagBits samples) {
  const vk::ImageCreateInfo imageInfo{.imageType = vk::ImageType::e2D,
                                      .format = format,
                                      .extent = {width, height, 1},
                                      .mipLevels = mipLevels,
                                      .arrayLayers = 1,
                                      .samples = samples,
                                      .tiling = tiling,
                                      .usage = usage,
                                      .sharingMode = vk::SharingMode::eExclusive};
  vk::raii::Image image(device, imageInfo);

  const vk::MemoryRequirements memoryRequirements = image.getMemoryRequirements();
  const vk::MemoryAllocateInfo allocInfo{
      .allocationSize = memoryRequirements.size,
      .memoryTypeIndex = findMemoryType(memoryRequirements.memoryTypeBits, properties)};
  vk::raii::DeviceMemory imageMemory(device, allocInfo);
  image.bindMemory(imageMemory, 0);

  return {std::move(image), std::move(imageMemory)};
}

void VulkanEngine::transitionImageLayout(vk::raii::CommandBuffer &commandBuffer, const vk::raii::Image &image,
                                         vk::ImageLayout oldLayout, vk::ImageLayout newLayout, uint32_t baseMipLevel,
                                         uint32_t levelCount) {
  vk::ImageMemoryBarrier barrier{.oldLayout = oldLayout,
                                 .newLayout = newLayout,
                                 .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                                 .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                                 .image = image,
                                 .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                                      .baseMipLevel = baseMipLevel,
                                                      .levelCount = levelCount,
                                                      .layerCount = 1}};

  vk::PipelineStageFlags sourceStage;
  vk::PipelineStageFlags destinationStage;

  if (oldLayout == vk::ImageLayout::eUndefined && newLayout == vk::ImageLayout::eTransferDstOptimal) {
    barrier.srcAccessMask = {};
    barrier.dstAccessMask = vk::AccessFlagBits::eTransferWrite;

    sourceStage = vk::PipelineStageFlagBits::eTopOfPipe;
    destinationStage = vk::PipelineStageFlagBits::eTransfer;
  } else if (oldLayout == vk::ImageLayout::eTransferDstOptimal && newLayout == vk::ImageLayout::eTransferSrcOptimal) {
    barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
    barrier.dstAccessMask = vk::AccessFlagBits::eTransferRead;

    sourceStage = vk::PipelineStageFlagBits::eTransfer;
    destinationStage = vk::PipelineStageFlagBits::eTransfer;
  } else if ((oldLayout == vk::ImageLayout::eTransferDstOptimal ||
              oldLayout == vk::ImageLayout::eTransferSrcOptimal) &&
             newLayout == vk::ImageLayout::eShaderReadOnlyOptimal) {
    barrier.srcAccessMask = oldLayout == vk::ImageLayout::eTransferDstOptimal ? vk::AccessFlagBits::eTransferWrite
                                                                              : vk::AccessFlagBits::eTransferRead;
    barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;

    sourceStage = vk::PipelineStageFlagBits::eTransfer;
    destinationStage = vk::PipelineStageFlagBits::eFragmentShader;
  } else {
    throw std::invalid_argument("unsupported layout transition!");
  }
  commandBuffer.pipelineBarrier(sourceStage, destinationStage, {}, {}, {}, barrier);
}

void VulkanEngine::copyBufferToImage(vk::raii::CommandBuffer &commandBuffer, const vk::raii::Buffer &buffer,
                                     vk::raii::Image &image, uint32_t width, uint32_t height) {
  const vk::BufferImageCopy region{.bufferOffset = 0,
                                   .bufferRowLength = 0,
                                   .bufferImageHeight = 0,
                                   .imageSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                                        .mipLevel = 0,
                                                        .baseArrayLayer = 0,
                                                        .layerCount = 1},
                                   .imageOffset = {0, 0, 0},
                                   .imageExtent = {width, height, 1}};
  commandBuffer.copyBufferToImage(buffer, image, vk::ImageLayout::eTransferDstOptimal, region);
}

std::pair<vk::raii::Buffer, vk::raii::DeviceMemory>
VulkanEngine::createBuffer(vk::DeviceSize size, vk::BufferUsageFlags usage, vk::MemoryPropertyFlags properties) {
  const vk::BufferCreateInfo bufferInfo{.size = size, .usage = usage, .sharingMode = vk::SharingMode::eExclusive};
  vk::raii::Buffer buffer(device, bufferInfo);
  const vk::MemoryRequirements memoryRequirements = buffer.getMemoryRequirements();
  const vk::MemoryAllocateInfo allocInfo{
      .allocationSize = memoryRequirements.size,
      .memoryTypeIndex = findMemoryType(memoryRequirements.memoryTypeBits, properties)};
  vk::raii::DeviceMemory bufferMemory(device, allocInfo);
  buffer.bindMemory(*bufferMemory, 0);
  return {std::move(buffer), std::move(bufferMemory)};
}

std::pair<vk::raii::Buffer, vk::raii::DeviceMemory>
VulkanEngine::createDeviceLocalBuffer(const void *data, vk::DeviceSize size, vk::BufferUsageFlags usage) {
  auto [stagingBuffer, stagingMemory] =
      createBuffer(size, vk::BufferUsageFlagBits::eTransferSrc, HOST_VISIBLE_COHERENT);
  std::memcpy(stagingMemory.mapMemory(0, size), data, static_cast<size_t>(size));
  stagingMemory.unmapMemory();

  auto [buffer, memory] =
      createBuffer(size, usage | vk::BufferUsageFlagBits::eTransferDst, vk::MemoryPropertyFlagBits::eDeviceLocal);
  copyBuffer(stagingBuffer, buffer, size);
  return {std::move(buffer), std::move(memory)};
}

void VulkanEngine::createUniformBuffers() {
  for (size_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
    appendMappedBuffer(sizeof(gpu::SceneUniforms), vk::BufferUsageFlagBits::eUniformBuffer, uniformBuffers,
                       uniformBuffersMemory, uniformBuffersMapped);
  }
}

void VulkanEngine::createInstanceBuffers() {
  for (size_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
    appendMappedBuffer(sizeof(gui::Quad) * GUI_MAX_QUADS, vk::BufferUsageFlagBits::eVertexBuffer, guiQuadBuffers,
                       guiQuadMemories, guiQuadMapped);
    appendMappedBuffer(sizeof(gpu::ItemInstance) * ITEM_MAX_INSTANCES, vk::BufferUsageFlagBits::eVertexBuffer,
                       itemInstanceBuffers, itemInstanceMemories, itemInstanceMapped);
  }
}

void VulkanEngine::createChunkBuffers() {
  createMcTablesBuffer();

  const vk::BufferUsageFlags storage = vk::BufferUsageFlagBits::eStorageBuffer;
  const vk::MemoryPropertyFlags deviceLocal = vk::MemoryPropertyFlagBits::eDeviceLocal;
  std::tie(quadBuffer, quadBufferMemory) = createBuffer(QUAD_BUFFER_BYTES, storage, deviceLocal);
  std::tie(chunkOffsetBuffer, chunkOffsetBufferMemory) = createBuffer(QUAD_BUFFER_BYTES, storage, deviceLocal);
  // compactQuads output: packed QuadBuffer, then packed ChunkOffsets.
  std::tie(quadCompactBuffer, quadCompactBufferMemory) = createBuffer(2u * QUAD_BUFFER_BYTES, storage, deviceLocal);
  std::tie(quadCountBuffer, quadCountBufferMemory) = createBuffer(
      2u * sizeof(uint32_t),
      storage | vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc, deviceLocal);

  std::tie(chunkHeightBuffer, chunkHeightBufferMemory) = createBuffer(CHUNK_HEIGHT_BUFFER_BYTES, storage, deviceLocal);
  std::tie(smoothHeightBuffer, smoothHeightBufferMemory) = createBuffer(
      2u * sizeof(float) * MAX_HORIZONTAL_CHUNK_COUNT * gpu::HEIGHT_GRID_STRIDE * gpu::HEIGHT_GRID_STRIDE, storage,
      deviceLocal);

  createLodGridIndexBuffer();
  createQuadIndexBuffer();
  createWorkPoolBuffers();

  // Set up by initWorkPool: the first remesh is a full rebuild, recorded before the first draw that reads it.
  std::tie(workPoolBuffer, workPoolBufferMemory) =
      createBuffer(sizeof(int32_t) * WORK_POOL_INTS,
                   storage | vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eTransferSrc,
                   deviceLocal);
  std::tie(columnWorkSlotBuffer, columnWorkSlotBufferMemory) =
      createBuffer(sizeof(uint32_t) * MAX_HORIZONTAL_CHUNK_COUNT * world::kMaxColumnChunks, storage, deviceLocal);
  std::tie(columnHeightRangeBuffer, columnHeightRangeBufferMemory) = createBuffer(
      2u * sizeof(int32_t) * MAX_HORIZONTAL_CHUNK_COUNT * HEIGHT_GROUPS_PER_COLUMN, storage, deviceLocal);

  createOverrideBuffers();
  createPerFrameChunkBuffers();
}

void VulkanEngine::createMcTablesBuffer() {
  // The Minecraft world type's seed tables (filled by startWorld); a Default world leaves it unread.
  const vk::DeviceSize tablesBytes = sizeof(mcseed::Tables::perm) + sizeof(mcseed::Tables::offsets);
  std::tie(mcTablesBuffer, mcTablesMemory) =
      createBuffer(tablesBytes, vk::BufferUsageFlagBits::eStorageBuffer, HOST_VISIBLE_COHERENT);
  mcTablesMapped = mcTablesMemory.mapMemory(0, tablesBytes);
  std::memset(mcTablesMapped, 0, tablesBytes);
}

void VulkanEngine::createLodGridIndexBuffer() {
  // Front facing like the mesh path's +Y faces (rows are z, columns x).
  std::vector<uint16_t> indices;
  indices.reserve(LOD_GRID_INDEX_COUNT);
  const auto at = [](uint32_t i, uint32_t j) { return static_cast<uint16_t>(j * LOD_GRID_SIDE + i); };
  for (uint32_t j = 0; j + 1u < LOD_GRID_SIDE; ++j) {
    for (uint32_t i = 0; i + 1u < LOD_GRID_SIDE; ++i) {
      indices.insert(indices.end(), {at(i, j + 1u), at(i + 1u, j + 1u), at(i + 1u, j)});
      indices.insert(indices.end(), {at(i, j + 1u), at(i + 1u, j), at(i, j)});
    }
  }
  std::tie(lodGridIndexBuffer, lodGridIndexBufferMemory) = createDeviceLocalBuffer(
      indices.data(), sizeof(uint16_t) * indices.size(), vk::BufferUsageFlagBits::eIndexBuffer);
}

void VulkanEngine::createQuadIndexBuffer() {
  // {0,1,2, 0,2,3} + 4q for VERTEX_QUADS_PER_INSTANCE quads.
  std::vector<uint16_t> indices;
  indices.reserve(6u * VERTEX_QUADS_PER_INSTANCE);
  for (uint32_t quad = 0; quad < VERTEX_QUADS_PER_INSTANCE; ++quad) {
    const auto corner = [quad](uint32_t index) { return static_cast<uint16_t>(quad * 4u + index); };
    indices.insert(indices.end(), {corner(0), corner(1), corner(2), corner(0), corner(2), corner(3)});
  }
  std::tie(quadIndexBuffer, quadIndexBufferMemory) = createDeviceLocalBuffer(
      indices.data(), sizeof(uint16_t) * indices.size(), vk::BufferUsageFlagBits::eIndexBuffer);
}

void VulkanEngine::createOverrideBuffers() {
  const vk::DeviceSize pageBytes = sizeof(uint32_t) * OVERRIDE_POOL_WORDS;
  std::tie(overridePageBuffer, overridePageMemory) =
      createBuffer(pageBytes, vk::BufferUsageFlagBits::eStorageBuffer, HOST_VISIBLE_COHERENT);
  overridePageMapped = static_cast<uint32_t *>(overridePageMemory.mapMemory(0, pageBytes));

  const vk::DeviceSize indexBytes = sizeof(lod::IndexEntry) * OVERRIDE_INDEX_ENTRIES;
  for (size_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
    appendMappedBuffer(indexBytes, vk::BufferUsageFlagBits::eStorageBuffer, overrideIndexBuffers,
                       overrideIndexMemories, overrideIndexMapped);
    std::memset(overrideIndexMapped.back(), 0, static_cast<size_t>(indexBytes));
  }
}

void VulkanEngine::createPerFrameChunkBuffers() {
  const vk::BufferUsageFlags storage = vk::BufferUsageFlagBits::eStorageBuffer;
  const vk::DeviceSize perColumnBytes = sizeof(uint32_t) * MAX_HORIZONTAL_CHUNK_COUNT;
  for (size_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
    appendMappedBuffer(sizeof(std::array<int32_t, 4>) * MAX_HORIZONTAL_CHUNK_COUNT,
                       vk::BufferUsageFlagBits::eVertexBuffer, smoothLodInstanceBuffers,
                       smoothLodInstanceBufferMemories, smoothLodInstancesMapped);

    appendMappedBuffer(CHUNK_COORDINATE_BUFFER_BYTES, storage, chunkCoordinateBuffers, chunkCoordinateBufferMemories,
                       chunkCoordinateBuffersMapped);
    std::memset(chunkCoordinateBuffersMapped.back(), 0, static_cast<size_t>(CHUNK_COORDINATE_BUFFER_BYTES));

    appendMappedBuffer(perColumnBytes, storage, chunkNeighborLodBuffers, chunkNeighborLodBufferMemories,
                       chunkNeighborLodBuffersMapped);
    std::memset(chunkNeighborLodBuffersMapped.back(), 0, static_cast<size_t>(perColumnBytes));

    appendMappedBuffer(perColumnBytes, storage, columnListBuffers, columnListBufferMemories, columnListBuffersMapped);
    appendMappedBuffer(perColumnBytes, storage, retireListBuffers, retireListBufferMemories, retireListBuffersMapped);
    appendMappedBuffer(READBACK_UINTS * sizeof(uint32_t), vk::BufferUsageFlagBits::eTransferDst,
                       quadCountReadbackBuffers, quadCountReadbackMemories, quadCountReadbackMapped);
  }
}

void VulkanEngine::createWorkPoolBuffers() {
  const vk::BufferUsageFlags storage = vk::BufferUsageFlagBits::eStorageBuffer;
  const vk::MemoryPropertyFlags deviceLocal = vk::MemoryPropertyFlagBits::eDeviceLocal;
  const vk::DeviceSize clusterBytes = QUAD_CLUSTER_SIZE * gpu::CLUSTERS_PER_CHUNK * workPoolCapacity;
  std::tie(quadClusterBuffer, quadClusterBufferMemory) =
      createBuffer(clusterBytes, storage | vk::BufferUsageFlagBits::eTransferDst, deviceLocal);
  std::tie(waterClusterBuffer, waterClusterBufferMemory) =
      createBuffer(clusterBytes, storage | vk::BufferUsageFlagBits::eTransferDst, deviceLocal);
  std::tie(chunkWorkBuffer, chunkWorkBufferMemory) =
      createBuffer(sizeof(std::array<int32_t, 4>) * workPoolCapacity, storage, deviceLocal);
  std::tie(freeWorkSlotBuffer, freeWorkSlotBufferMemory) =
      createBuffer(sizeof(uint32_t) * workPoolCapacity, storage, deviceLocal);
  std::tie(slotOwnerBuffer, slotOwnerBufferMemory) =
      createBuffer(sizeof(uint32_t) * workPoolCapacity, storage, deviceLocal);
  std::tie(relocationScratchBuffer, relocationScratchBufferMemory) =
      createBuffer(2u * sizeof(uint32_t) * workPoolCapacity, storage, deviceLocal);
}

void VulkanEngine::growWorkPool(uint64_t demand) {
  const uint32_t oldCapacity = workPoolCapacity;
  const uint64_t wanted = std::max<uint64_t>(2ull * workPoolCapacity, demand + demand / 4u);
  workPoolCapacity = static_cast<uint32_t>(std::min<uint64_t>(std::bit_ceil(wanted), WORK_POOL_MAX_CAPACITY));
  std::cerr << "GPU work slot pool: " << oldCapacity << " slots ran out, growing to " << workPoolCapacity << "\n";
  device.waitIdle();
  createWorkPoolBuffers();

  // Every descriptor of the recreated buffers: the compute bindings, and binding 6 (the clusters, read by the task
  // shader) of the GPU clipmap's opaque and translucent scene sets.
  for (size_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
    struct BufferBinding {
      vk::DescriptorSet set;
      uint32_t binding;
      vk::Buffer buffer;
    };
    const vk::DescriptorSet computeSet = chunkComputeDescriptorSets[frame];
    const std::array<BufferBinding, 8> bindings{{{computeSet, 5u, *chunkWorkBuffer},
                                                 {computeSet, 6u, *quadClusterBuffer},
                                                 {computeSet, 13u, *freeWorkSlotBuffer},
                                                 {computeSet, 16u, *slotOwnerBuffer},
                                                 {computeSet, 17u, *relocationScratchBuffer},
                                                 {computeSet, 18u, *waterClusterBuffer},
                                                 {descriptorSets[frame], 6u, *quadClusterBuffer},
                                                 {gpuTranslucentDescriptorSets[frame], 6u, *waterClusterBuffer}}};
    std::array<vk::DescriptorBufferInfo, bindings.size()> infos{};
    std::array<vk::WriteDescriptorSet, bindings.size()> writes{};
    for (size_t i = 0; i < bindings.size(); ++i) {
      infos[i] = {.buffer = bindings[i].buffer, .offset = 0, .range = vk::WholeSize};
      writes[i] = {.dstSet = bindings[i].set,
                   .dstBinding = bindings[i].binding,
                   .descriptorCount = 1,
                   .descriptorType = vk::DescriptorType::eStorageBuffer,
                   .pBufferInfo = &infos[i]};
    }
    device.updateDescriptorSets(writes, {});
  }
  forceFullRebuild = true;
  chunkBuffersDirty = true;
}

void VulkanEngine::createCpuChunkBuffers() {
  const vk::BufferUsageFlags deviceUsage =
      vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst;
  const vk::MemoryPropertyFlags deviceLocal = vk::MemoryPropertyFlagBits::eDeviceLocal;
  const vk::DeviceSize quadBytes = sizeof(uint64_t) * CPU_MAX_QUADS;
  const vk::DeviceSize clusterBytes = QUAD_CLUSTER_SIZE * gpu::CLUSTERS_PER_CHUNK * CPU_MAX_CHUNK_SLOTS;
  std::tie(cpuQuadBuffer, cpuQuadBufferMemory) = createBuffer(quadBytes, deviceUsage, deviceLocal);
  std::tie(cpuChunkOffsetBuffer, cpuChunkOffsetBufferMemory) = createBuffer(quadBytes, deviceUsage, deviceLocal);
  std::tie(cpuSmoothVertexBuffer, cpuSmoothVertexBufferMemory) =
      createBuffer(sizeof(cpuworld::SmoothVertex) * CPU_MAX_SMOOTH_VERTICES,
                   vk::BufferUsageFlagBits::eVertexBuffer | vk::BufferUsageFlagBits::eTransferDst, deviceLocal);
  std::tie(cpuClusterBuffer, cpuClusterBufferMemory) = createBuffer(clusterBytes, deviceUsage, deviceLocal);
  std::tie(cpuTranslucentClusterBuffer, cpuTranslucentClusterBufferMemory) =
      createBuffer(clusterBytes, deviceUsage, deviceLocal);
  std::tie(cpuQuadCountBuffer, cpuQuadCountBufferMemory) =
      createBuffer(2u * sizeof(uint32_t), deviceUsage, deviceLocal);
  for (size_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
    appendMappedBuffer(CPU_STAGING_BYTES, vk::BufferUsageFlagBits::eTransferSrc, cpuStagingBuffers,
                       cpuStagingMemories, cpuStagingMapped);
  }

  auto commandBuffer = beginSingleTimeCommands();
  commandBuffer.fillBuffer(*cpuClusterBuffer, 0, vk::WholeSize, 0u);
  commandBuffer.fillBuffer(*cpuTranslucentClusterBuffer, 0, vk::WholeSize, 0u);
  commandBuffer.fillBuffer(*cpuQuadCountBuffer, 0, vk::WholeSize, 0u);
  endSingleTimeCommands(std::move(commandBuffer));
}
