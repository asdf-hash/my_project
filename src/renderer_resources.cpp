// VulkanEngine: images, buffers, textures and samplers.
#include "vulkan_engine.hpp"

void VulkanEngine::createHzbResources() {
  auto halfNextPowerOfTwo = [](uint32_t v) {
    uint32_t power = 1;
    while (power < v) {
      power <<= 1u;
    }
    return std::max(power / 2u, 1u);
  };
  hzbSize = vk::Extent2D{std::min(halfNextPowerOfTwo(swapChainExtent.width), HZB_MAX_MIP0_SIDE),
                         std::min(halfNextPowerOfTwo(swapChainExtent.height), HZB_MAX_MIP0_SIDE)};
  hzbMipCount = 1;
  while ((std::max(hzbSize.width, hzbSize.height) >> hzbMipCount) != 0u) {
    ++hzbMipCount;
  }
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
       {.type = vk::DescriptorType::eStorageImage, .descriptorCount = MAX_HZB_MIPS}}};
  hzbDescriptorPool = vk::raii::DescriptorPool(
      device, vk::DescriptorPoolCreateInfo{.flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                                           .maxSets = 1,
                                           .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
                                           .pPoolSizes = poolSizes.data()});
  hzbSet = std::move(device.allocateDescriptorSets(vk::DescriptorSetAllocateInfo{
      .descriptorPool = *hzbDescriptorPool, .descriptorSetCount = 1, .pSetLayouts = &*hzbSetLayout})[0]);

  std::array<vk::DescriptorImageInfo, MAX_HZB_MIPS> mipInfos{};
  for (uint32_t mip = 0; mip < MAX_HZB_MIPS; ++mip) {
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
                                                       .descriptorCount = MAX_HZB_MIPS,
                                                       .descriptorType = vk::DescriptorType::eStorageImage,
                                                       .pImageInfo = mipInfos.data()}}};
  device.updateDescriptorSets(writes, {});

  const vk::DescriptorImageInfo taskInfo{.imageView = *hzbView, .imageLayout = vk::ImageLayout::eGeneral};
  std::vector<vk::DescriptorSet> sceneSets;
  for (const auto &set : descriptorSets) {
    sceneSets.push_back(*set);
  }
  for (const auto &set : cpuDescriptorSets) {
    sceneSets.push_back(*set);
  }
  for (const auto &set : cpuTranslucentDescriptorSets) {
    sceneSets.push_back(*set);
  }
  for (const auto &set : gpuTranslucentDescriptorSets) {
    sceneSets.push_back(*set);
  }
  for (const vk::DescriptorSet set : sceneSets) {
    device.updateDescriptorSets(vk::WriteDescriptorSet{.dstSet = set,
                                                       .dstBinding = 7,
                                                       .descriptorCount = 1,
                                                       .descriptorType = vk::DescriptorType::eSampledImage,
                                                       .pImageInfo = &taskInfo},
                                {});
  }
}

void VulkanEngine::createDepthResources() {
  vk::Format depthFormat = findDepthFormat();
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
    auto [historyImage, historyImageMemory] =
        createImage(swapChainExtent.width, swapChainExtent.height, TAA_HISTORY_FORMAT, vk::ImageTiling::eOptimal,
                    vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
                    vk::MemoryPropertyFlagBits::eDeviceLocal);
    taaHistoryImages[i] = std::move(historyImage);
    taaHistoryImageMemories[i] = std::move(historyImageMemory);
    taaHistoryImageViews[i] =
        createImageView(taaHistoryImages[i], TAA_HISTORY_FORMAT, vk::ImageAspectFlagBits::eColor);
  }
}

vk::Format VulkanEngine::findSupportedFormat(const std::vector<vk::Format> &candidates, vk::ImageTiling tiling,
                               vk::FormatFeatureFlags features) {
  for (const auto format : candidates) {
    vk::FormatProperties formatProperties = physicalDevice.getFormatProperties(format);
    if (((tiling == vk::ImageTiling::eLinear) && ((formatProperties.linearTilingFeatures & features) == features)) ||
        ((tiling == vk::ImageTiling::eOptimal) &&
         ((formatProperties.optimalTilingFeatures & features) == features))) {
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
  vk::DeviceSize imageSize = texWidth * texHeight * 4;

  auto [stagingBuffer, stagingBufferMemory] =
      createBuffer(imageSize, vk::BufferUsageFlagBits::eTransferSrc,
                   vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

  void *data = stagingBufferMemory.mapMemory(0, imageSize);
  memcpy(data, pixels, imageSize);
  stagingBufferMemory.unmapMemory();

  std::tie(image, imageMemory) = createImage(
      texWidth, texHeight, TEXTURE_FORMAT, vk::ImageTiling::eOptimal,
      vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
      vk::MemoryPropertyFlagBits::eDeviceLocal, mipLevels);

  vk::raii::CommandBuffer commandBuffer = beginSingleTimeCommands();
  transitionImageLayout(commandBuffer, image, vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal, 0,
                        mipLevels);
  copyBufferToImage(commandBuffer, stagingBuffer, image, static_cast<uint32_t>(texWidth),
                    static_cast<uint32_t>(texHeight));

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

void VulkanEngine::createTextureImages() {
  blockRegistry = blocks::loadRegistry("blocks.txt", "textures/");
  for (size_t layer = 0; layer < world::kTerrainLayerBlocks.size(); ++layer) {
    terrainLayerBlocks[layer] = blockRegistry.idOf(world::kTerrainLayerBlocks[layer]);
    terrainLayerFillerBlocks[layer] = blockRegistry.idOf(world::kTerrainLayerFillerBlocks[layer]);
    terrainLayerDeepBlocks[layer] = blockRegistry.idOf(world::kTerrainLayerDeepBlocks[layer]);
  }
  treeLogBlock = blockRegistry.idOf(world::kTreeLogBlock);
  treeLeavesBlock = blockRegistry.idOf(world::kTreeLeavesBlock);

  const auto &texturePaths = blockRegistry.texturePaths;
  if (texturePaths.size() > textureDescriptorCapacity) {
    throw std::runtime_error("texture descriptor capacity is too small for the loaded textures");
  }

  // A texture file is 16 px wide and 16 * N tall: N animation frames, top first, each its own bindless texture at
  // consecutive slots.
  textureSlots.clear();
  textureFrames.clear();
  for (const std::string &path : texturePaths) {
    int texWidth, texHeight, texChannels;
    stbi_uc *pixels = stbi_load(path.c_str(), &texWidth, &texHeight, &texChannels, STBI_rgb_alpha);
    if (!pixels) {
      throw std::runtime_error("failed to load texture image: " + path);
    }
    const int frames = texHeight / 16;
    if (texWidth != 16 || texHeight % 16 != 0 || frames < 1 || frames > 255) {
      stbi_image_free(pixels);
      throw std::runtime_error("block texture must be 16 px wide and 16 * N (N = 1..255 frames) tall: " + path);
    }
    textureSlots.push_back(static_cast<uint32_t>(textureImages.size()));
    textureFrames.push_back(static_cast<uint32_t>(frames));
    for (int frame = 0; frame < frames; ++frame) {
      if (textureImages.size() >= textureDescriptorCapacity) {
        stbi_image_free(pixels);
        throw std::runtime_error("texture descriptor capacity is too small for the loaded texture frames");
      }
      textureImages.emplace_back(nullptr);
      textureImageMemories.emplace_back(nullptr);
      createTextureImage(pixels + static_cast<size_t>(frame) * 16u * 16u * 4u, 16, 16, textureImages.back(),
                         textureImageMemories.back());
    }
    stbi_image_free(pixels);
  }

  // GUI sprites and the font (gui.hpp), right after the block textures; each is its own bindless texture.
  const auto loadGuiTexture = [&](const std::string &path, int &width, int &height) {
    int channels;
    stbi_uc *pixels = stbi_load(path.c_str(), &width, &height, &channels, STBI_rgb_alpha);
    if (!pixels) {
      throw std::runtime_error("failed to load texture image: " + path);
    }
    if (textureImages.size() >= textureDescriptorCapacity) {
      stbi_image_free(pixels);
      throw std::runtime_error("texture descriptor capacity is too small for the GUI sprites");
    }
    const auto slot = static_cast<uint32_t>(textureImages.size());
    textureImages.emplace_back(nullptr);
    textureImageMemories.emplace_back(nullptr);
    createTextureImage(pixels, width, height, textureImages.back(), textureImageMemories.back(), 1); // texel Loads
    return std::pair{slot, pixels};
  };
  guiSprites.byName.clear();
  for (const std::string_view name : gui::spriteNames()) {
    const std::string path = "textures/gui/" + std::string(name) + ".png";
    gui::Sprite sprite;
    auto [slot, pixels] = loadGuiTexture(path, sprite.width, sprite.height);
    stbi_image_free(pixels);
    sprite.texture = slot;
    if (std::ifstream meta(path + ".mcmeta"); meta) {
      const std::string text((std::istreambuf_iterator<char>(meta)), std::istreambuf_iterator<char>());
      gui::parseScaling(text, sprite);
    }
    guiSprites.byName.emplace(std::string(name), sprite);
  }
  {
    int width, height;
    auto [slot, pixels] = loadGuiTexture("textures/font/ascii.png", width, height);
    guiFont = gui::Font::fromPixels(pixels, width, height, slot);
    stbi_image_free(pixels);
  }
  guiContext.sprites = &guiSprites;
  guiContext.font = &guiFont;
  guiContext.icons.assign(blockRegistry.maxId() + 1u, gui::BlockIcon{});
  for (const blocks::Block &block : blockRegistry.blocks) {
    const auto channel = [&](size_t i) {
      return static_cast<uint32_t>(std::lround(std::clamp(block.tint[i], 0.0f, 1.0f) * 255.0f));
    };
    guiContext.icons[block.id] = gui::BlockIcon{
        .top = textureSlots[block.faces[2].texture],  // +y
        .side = textureSlots[block.faces[4].texture], // +z
        .bottom = textureSlots[block.faces[3].texture], // -y
        .tint = channel(0) | (channel(1) << 8u) | (channel(2) << 16u) | 0xff000000u,
        .valid = true};
  }
  creativeCatalog.clear();
  for (const blocks::Block &block : blockRegistry.blocks) {
    if (block.creative) {
      creativeCatalog.push_back(
          gui::CreativeItem{.block = static_cast<uint16_t>(block.id), .name = block.displayName, .category = block.category});
    }
  }

  // Block-breaking crack stages (outline.slang crackFragmentMain), after the atlas.
  destroyStageSlot = static_cast<uint32_t>(textureImages.size());
  for (uint32_t stage = 0; stage < DESTROY_STAGES; ++stage) {
    const std::string path = "textures/overlay/destroy_stage_" + std::to_string(stage) + ".png";
    int width, height, channels;
    stbi_uc *pixels = stbi_load(path.c_str(), &width, &height, &channels, STBI_rgb_alpha);
    if (!pixels) {
      throw std::runtime_error("failed to load texture image: " + path);
    }
    if (textureImages.size() >= textureDescriptorCapacity) {
      stbi_image_free(pixels);
      throw std::runtime_error("texture descriptor capacity is too small for the destroy stages");
    }
    textureImages.emplace_back(nullptr);
    textureImageMemories.emplace_back(nullptr);
    createTextureImage(pixels, width, height, textureImages.back(), textureImageMemories.back());
    stbi_image_free(pixels);
  }
}

void VulkanEngine::createBlockFaceBuffer() {
  // Indexed by block ID, which has a gap between the opaque (0..) and non-opaque (512..) ranges; gaps stay zero.
  std::vector<GpuBlockFace> faces((blockRegistry.maxId() + 1u) * blocks::kFaceCount, GpuBlockFace{});
  for (const blocks::Block &block : blockRegistry.blocks) {
    for (size_t faceIndex = 0; faceIndex < blocks::kFaceCount; ++faceIndex) {
      const blocks::Face &face = block.faces[faceIndex];
      const uint32_t lodTexture = face.hasLodTexture ? face.lodTexture : face.texture;
      const uint32_t frameMs =
          static_cast<uint32_t>(std::lround(std::clamp(block.frameTime, 0.001f, 60.0f) * 1000.0f));
      faces[block.id * blocks::kFaceCount + faceIndex] = {
          .texture = textureSlots[face.texture],
          .lodTexture = textureSlots[lodTexture],
          .flags = (face.randomRotation ? BLOCK_FACE_RANDOM_ROTATION : 0u) |
                   (face.hasLodTexture ? BLOCK_FACE_HAS_LOD_TEXTURE : 0u) |
                   (block.fluid != blocks::Fluid::None ? BLOCK_FACE_FLUID : 0u),
          .animation = textureFrames[face.texture] | (textureFrames[lodTexture] << 8u) | (frameMs << 16u),
          .lodTint = {block.lodTint[0], block.lodTint[1], block.lodTint[2], 1.0f},
          .tint = {block.tint[0], block.tint[1], block.tint[2], 1.0f},
          .farTint = {block.farTint[0], block.farTint[1], block.farTint[2], 1.0f}};
    }
  }

  const vk::DeviceSize size = faces.size() * sizeof(GpuBlockFace);
  auto [stagingBuffer, stagingBufferMemory] =
      createBuffer(size, vk::BufferUsageFlagBits::eTransferSrc,
                   vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
  void *data = stagingBufferMemory.mapMemory(0, size);
  std::memcpy(data, faces.data(), static_cast<size_t>(size));
  stagingBufferMemory.unmapMemory();

  std::tie(blockFaceBuffer, blockFaceBufferMemory) =
      createBuffer(size, vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
                   vk::MemoryPropertyFlagBits::eDeviceLocal);
  copyBuffer(stagingBuffer, blockFaceBuffer, size);
}

void VulkanEngine::createTextureImageViews() {
  textureImageViews.reserve(textureImages.size());
  for (size_t i = 0; i < textureImages.size(); ++i) {
    textureImageViews.emplace_back(
        createImageView(*textureImages[i], TEXTURE_FORMAT, vk::ImageAspectFlagBits::eColor, textureMipLevels[i]));
  }
}

void VulkanEngine::createTextureSampler() {
  vk::PhysicalDeviceProperties properties = physicalDevice.getProperties();
  vk::SamplerCreateInfo samplerInfo{.magFilter = vk::Filter::eNearest,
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

vk::raii::ImageView VulkanEngine::createImageView(vk::Image const &image, vk::Format format, vk::ImageAspectFlags aspectFlags,
                                    uint32_t mipLevels) {
  vk::ImageViewCreateInfo viewInfo{.image = image,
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
VulkanEngine::createImage(uint32_t width, uint32_t height, vk::Format format, vk::ImageTiling tiling, vk::ImageUsageFlags usage,
            vk::MemoryPropertyFlags properties, uint32_t mipLevels,
            vk::SampleCountFlagBits samples) {
  vk::ImageCreateInfo imageInfo{.imageType = vk::ImageType::e2D,
                                .format = format,
                                .extent = {width, height, 1},
                                .mipLevels = mipLevels,
                                .arrayLayers = 1,
                                .samples = samples,
                                .tiling = tiling,
                                .usage = usage,
                                .sharingMode = vk::SharingMode::eExclusive};

  vk::raii::Image image = vk::raii::Image(device, imageInfo);

  vk::MemoryRequirements memoryRequirements = image.getMemoryRequirements();
  vk::MemoryAllocateInfo allocInfo{.allocationSize = memoryRequirements.size,
                                   .memoryTypeIndex = findMemoryType(memoryRequirements.memoryTypeBits, properties)};
  vk::raii::DeviceMemory imageMemory = vk::raii::DeviceMemory(device, allocInfo);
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

void VulkanEngine::copyBufferToImage(vk::raii::CommandBuffer &commandBuffer, const vk::raii::Buffer &buffer, vk::raii::Image &image,
                       uint32_t width, uint32_t height) {
  vk::BufferImageCopy region{.bufferOffset = 0,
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

std::pair<vk::raii::Buffer, vk::raii::DeviceMemory> VulkanEngine::createBuffer(vk::DeviceSize size, vk::BufferUsageFlags usage,
                                                                 vk::MemoryPropertyFlags properties) {
  vk::BufferCreateInfo bufferInfo{.size = size, .usage = usage, .sharingMode = vk::SharingMode::eExclusive};
  vk::raii::Buffer buffer = vk::raii::Buffer(device, bufferInfo);
  vk::MemoryRequirements memoryRequirements = buffer.getMemoryRequirements();
  vk::MemoryAllocateInfo allocInfo{.allocationSize = memoryRequirements.size,
                                   .memoryTypeIndex = findMemoryType(memoryRequirements.memoryTypeBits, properties)};
  vk::raii::DeviceMemory bufferMemory = vk::raii::DeviceMemory(device, allocInfo);
  buffer.bindMemory(*bufferMemory, 0);
  return {std::move(buffer), std::move(bufferMemory)};
}

void VulkanEngine::createUniformBuffers() {
  for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
    vk::DeviceSize bufferSize = sizeof(UniformBufferObject);
    auto [buffer, bufferMemory] =
        createBuffer(bufferSize, vk::BufferUsageFlagBits::eUniformBuffer,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    uniformBuffers.emplace_back(std::move(buffer));
    uniformBuffersMemory.emplace_back(std::move(bufferMemory));
    uniformBuffersMapped.emplace_back(uniformBuffersMemory.back().mapMemory(0, bufferSize));
  }
  for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
    const vk::DeviceSize guiBytes = sizeof(gui::Quad) * GUI_MAX_QUADS;
    auto [buffer, bufferMemory] =
        createBuffer(guiBytes, vk::BufferUsageFlagBits::eVertexBuffer,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    guiQuadBuffers.emplace_back(std::move(buffer));
    guiQuadMemories.emplace_back(std::move(bufferMemory));
    guiQuadMapped.push_back(static_cast<gui::Quad *>(guiQuadMemories.back().mapMemory(0, guiBytes)));
    const vk::DeviceSize itemBytes = sizeof(ItemInstance) * ITEM_MAX_INSTANCES;
    auto [itemBuffer, itemMemory] =
        createBuffer(itemBytes, vk::BufferUsageFlagBits::eVertexBuffer,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    itemInstanceBuffers.emplace_back(std::move(itemBuffer));
    itemInstanceMemories.emplace_back(std::move(itemMemory));
    itemInstanceMapped.push_back(static_cast<ItemInstance *>(itemInstanceMemories.back().mapMemory(0, itemBytes)));
  }
}

void VulkanEngine::createChunkBuffers() {
  {
    // The Minecraft world type's seed tables (filled by startWorld); a Default world leaves it unread.
    const vk::DeviceSize tablesBytes = sizeof(mcseed::Tables::perm) + sizeof(mcseed::Tables::offsets);
    auto [buffer, memory] =
        createBuffer(tablesBytes, vk::BufferUsageFlagBits::eStorageBuffer,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    mcTablesBuffer = std::move(buffer);
    mcTablesMemory = std::move(memory);
    mcTablesMapped = mcTablesMemory.mapMemory(0, tablesBytes);
    std::memset(mcTablesMapped, 0, tablesBytes);
  }
  const vk::DeviceSize bufferSize = sizeof(uint64_t) * MAX_QUAD_COUNT;
  auto [quadBufferValue, quadBufferMemoryValue] =
      createBuffer(bufferSize, vk::BufferUsageFlagBits::eStorageBuffer, vk::MemoryPropertyFlagBits::eDeviceLocal);
  quadBuffer = std::move(quadBufferValue);
  quadBufferMemory = std::move(quadBufferMemoryValue);

  auto [offsetBufferValue, offsetBufferMemoryValue] =
      createBuffer(bufferSize, vk::BufferUsageFlagBits::eStorageBuffer, vk::MemoryPropertyFlagBits::eDeviceLocal);
  chunkOffsetBuffer = std::move(offsetBufferValue);
  chunkOffsetBufferMemory = std::move(offsetBufferMemoryValue);

  // compactQuads output: packed QuadBuffer, then packed ChunkOffsets.
  auto [compactBufferValue, compactBufferMemoryValue] = createBuffer(
      2u * bufferSize, vk::BufferUsageFlagBits::eStorageBuffer, vk::MemoryPropertyFlagBits::eDeviceLocal);
  quadCompactBuffer = std::move(compactBufferValue);
  quadCompactBufferMemory = std::move(compactBufferMemoryValue);

  constexpr uint32_t HEIGHT_STRIDE = CHUNK_SIZE + 2u; // one block of border on each side
  const vk::DeviceSize heightBufferSize =
      sizeof(int32_t) * MAX_HORIZONTAL_CHUNK_COUNT * HEIGHT_STRIDE * HEIGHT_STRIDE;
  auto [heightBufferValue, heightBufferMemoryValue] = createBuffer(
      heightBufferSize, vk::BufferUsageFlagBits::eStorageBuffer, vk::MemoryPropertyFlagBits::eDeviceLocal);
  chunkHeightBuffer = std::move(heightBufferValue);
  chunkHeightBufferMemory = std::move(heightBufferMemoryValue);
  std::tie(smoothHeightBuffer, smoothHeightBufferMemory) =
      createBuffer(2u * sizeof(float) * MAX_HORIZONTAL_CHUNK_COUNT * HEIGHT_STRIDE * HEIGHT_STRIDE,
                   vk::BufferUsageFlagBits::eStorageBuffer, vk::MemoryPropertyFlagBits::eDeviceLocal);
  for (size_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
    const vk::DeviceSize instanceBytes = sizeof(std::array<int32_t, 4>) * MAX_HORIZONTAL_CHUNK_COUNT;
    auto [instanceBuffer, instanceMemory] =
        createBuffer(instanceBytes, vk::BufferUsageFlagBits::eVertexBuffer,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    smoothLodInstanceBuffers.emplace_back(std::move(instanceBuffer));
    smoothLodInstanceBufferMemories.emplace_back(std::move(instanceMemory));
    smoothLodInstancesMapped.push_back(
        static_cast<std::array<int32_t, 4> *>(smoothLodInstanceBufferMemories.back().mapMemory(0, instanceBytes)));
  }

  auto [quadCountBufferValue, quadCountBufferMemoryValue] =
      createBuffer(2u * sizeof(uint32_t),
                   vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst |
                       vk::BufferUsageFlagBits::eTransferSrc,
                   vk::MemoryPropertyFlagBits::eDeviceLocal);
  quadCountBuffer = std::move(quadCountBufferValue);
  quadCountBufferMemory = std::move(quadCountBufferMemoryValue);

  // Smooth LOD grid triangles, front facing like the mesh path's +Y faces (rows are z, columns x).
  {
    std::vector<uint16_t> indices;
    indices.reserve(LOD_GRID_INDEX_COUNT);
    const auto at = [](uint32_t i, uint32_t j) { return static_cast<uint16_t>(j * LOD_GRID_SIDE + i); };
    for (uint32_t j = 0; j + 1u < LOD_GRID_SIDE; ++j) {
      for (uint32_t i = 0; i + 1u < LOD_GRID_SIDE; ++i) {
        indices.insert(indices.end(), {at(i, j + 1u), at(i + 1u, j + 1u), at(i + 1u, j)});
        indices.insert(indices.end(), {at(i, j + 1u), at(i + 1u, j), at(i, j)});
      }
    }
    const vk::DeviceSize bytes = sizeof(uint16_t) * indices.size();
    auto [stagingBuffer, stagingBufferMemory] =
        createBuffer(bytes, vk::BufferUsageFlagBits::eTransferSrc,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    std::memcpy(stagingBufferMemory.mapMemory(0, bytes), indices.data(), bytes);
    stagingBufferMemory.unmapMemory();
    std::tie(lodGridIndexBuffer, lodGridIndexBufferMemory) =
        createBuffer(bytes, vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eTransferDst,
                     vk::MemoryPropertyFlagBits::eDeviceLocal);
    copyBuffer(stagingBuffer, lodGridIndexBuffer, bytes);
  }

  // Static {0,1,2, 0,2,3} + 4q pattern for VERTEX_QUADS_PER_INSTANCE quads (smooth near terrain), staged into
  // device-local memory.
  {
    const vk::DeviceSize indexBufferSize = sizeof(uint16_t) * 6u * VERTEX_QUADS_PER_INSTANCE;
    auto [stagingBuffer, stagingBufferMemory] =
        createBuffer(indexBufferSize, vk::BufferUsageFlagBits::eTransferSrc,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    auto *indices = static_cast<uint16_t *>(stagingBufferMemory.mapMemory(0, indexBufferSize));
    for (uint32_t quad = 0; quad < VERTEX_QUADS_PER_INSTANCE; ++quad) {
      const auto base = static_cast<uint16_t>(quad * 4u);
      const std::array<uint16_t, 6> quadIndices{
          base, static_cast<uint16_t>(base + 1u), static_cast<uint16_t>(base + 2u),
          base, static_cast<uint16_t>(base + 2u), static_cast<uint16_t>(base + 3u)};
      std::memcpy(indices + quad * 6u, quadIndices.data(), sizeof(quadIndices));
    }
    stagingBufferMemory.unmapMemory();
    std::tie(quadIndexBuffer, quadIndexBufferMemory) =
        createBuffer(indexBufferSize, vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eTransferDst,
                     vk::MemoryPropertyFlagBits::eDeviceLocal);
    copyBuffer(stagingBuffer, quadIndexBuffer, indexBufferSize);
  }

  createWorkPoolBuffers();

  const vk::DeviceSize coordinateBufferSize = sizeof(world::ChunkLod) * MAX_HORIZONTAL_CHUNK_COUNT;
  const vk::BufferUsageFlags gpuOnly = vk::BufferUsageFlagBits::eStorageBuffer;
  // Set up by initWorkPool: the first remesh is a full rebuild, recorded before the first draw that reads it.
  std::tie(workPoolBuffer, workPoolBufferMemory) =
      createBuffer(sizeof(int32_t) * WORK_POOL_INTS,
                   gpuOnly | vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eTransferSrc,
                   vk::MemoryPropertyFlagBits::eDeviceLocal);
  std::tie(columnWorkSlotBuffer, columnWorkSlotBufferMemory) =
      createBuffer(sizeof(uint32_t) * MAX_HORIZONTAL_CHUNK_COUNT * world::kMaxColumnChunks, gpuOnly,
                   vk::MemoryPropertyFlagBits::eDeviceLocal);
  std::tie(columnHeightRangeBuffer, columnHeightRangeBufferMemory) =
      createBuffer(2u * sizeof(int32_t) * MAX_HORIZONTAL_CHUNK_COUNT * HEIGHT_GROUPS_PER_COLUMN, gpuOnly,
                   vk::MemoryPropertyFlagBits::eDeviceLocal);

  {
    const vk::DeviceSize pageBytes = sizeof(uint32_t) * OVERRIDE_POOL_WORDS;
    std::tie(overridePageBuffer, overridePageMemory) =
        createBuffer(pageBytes, vk::BufferUsageFlagBits::eStorageBuffer,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    overridePageMapped = static_cast<uint32_t *>(overridePageMemory.mapMemory(0, pageBytes));
    for (size_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
      const vk::DeviceSize indexBytes = sizeof(lod::IndexEntry) * OVERRIDE_INDEX_ENTRIES;
      auto [indexBuffer, indexMemory] =
          createBuffer(indexBytes, vk::BufferUsageFlagBits::eStorageBuffer,
                       vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
      overrideIndexBuffers.emplace_back(std::move(indexBuffer));
      overrideIndexMemories.emplace_back(std::move(indexMemory));
      overrideIndexMapped.push_back(static_cast<lod::IndexEntry *>(overrideIndexMemories.back().mapMemory(0, indexBytes)));
      std::memset(overrideIndexMapped.back(), 0, static_cast<size_t>(indexBytes));
    }
  }
  for (size_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
    auto [coordinateBuffer, coordinateBufferMemory] =
        createBuffer(coordinateBufferSize, vk::BufferUsageFlagBits::eStorageBuffer,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    chunkCoordinateBuffers.emplace_back(std::move(coordinateBuffer));
    chunkCoordinateBufferMemories.emplace_back(std::move(coordinateBufferMemory));
    chunkCoordinateBuffersMapped.emplace_back(
        chunkCoordinateBufferMemories.back().mapMemory(0, coordinateBufferSize));
    std::memset(chunkCoordinateBuffersMapped.back(), 0, static_cast<size_t>(coordinateBufferSize));

    const vk::DeviceSize neighborLodBufferSize = sizeof(uint32_t) * MAX_HORIZONTAL_CHUNK_COUNT;
    auto [neighborLodBuffer, neighborLodBufferMemory] =
        createBuffer(neighborLodBufferSize, vk::BufferUsageFlagBits::eStorageBuffer,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    chunkNeighborLodBuffers.emplace_back(std::move(neighborLodBuffer));
    chunkNeighborLodBufferMemories.emplace_back(std::move(neighborLodBufferMemory));
    chunkNeighborLodBuffersMapped.emplace_back(
        chunkNeighborLodBufferMemories.back().mapMemory(0, neighborLodBufferSize));
    std::memset(chunkNeighborLodBuffersMapped.back(), 0, static_cast<size_t>(neighborLodBufferSize));

    const vk::DeviceSize columnListSize = sizeof(uint32_t) * MAX_HORIZONTAL_CHUNK_COUNT;
    auto [columnListBuffer, columnListMemory] =
        createBuffer(columnListSize, vk::BufferUsageFlagBits::eStorageBuffer,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    columnListBuffers.emplace_back(std::move(columnListBuffer));
    columnListBufferMemories.emplace_back(std::move(columnListMemory));
    columnListBuffersMapped.emplace_back(columnListBufferMemories.back().mapMemory(0, columnListSize));

    const vk::DeviceSize retireListSize = sizeof(uint32_t) * MAX_HORIZONTAL_CHUNK_COUNT;
    auto [retireListBuffer, retireListMemory] =
        createBuffer(retireListSize, vk::BufferUsageFlagBits::eStorageBuffer,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    retireListBuffers.emplace_back(std::move(retireListBuffer));
    retireListBufferMemories.emplace_back(std::move(retireListMemory));
    retireListBuffersMapped.emplace_back(retireListBufferMemories.back().mapMemory(0, retireListSize));

    auto [readbackBuffer, readbackMemory] =
        createBuffer(READBACK_UINTS * sizeof(uint32_t), vk::BufferUsageFlagBits::eTransferDst,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    quadCountReadbackBuffers.emplace_back(std::move(readbackBuffer));
    quadCountReadbackMemories.emplace_back(std::move(readbackMemory));
    quadCountReadbackMapped.emplace_back(static_cast<const uint32_t *>(
        quadCountReadbackMemories.back().mapMemory(0, READBACK_UINTS * sizeof(uint32_t))));
  }
}

void VulkanEngine::createWorkPoolBuffers() {
  const vk::BufferUsageFlags gpuOnly = vk::BufferUsageFlagBits::eStorageBuffer;
  std::tie(quadClusterBuffer, quadClusterBufferMemory) =
      createBuffer(QUAD_CLUSTER_SIZE * QUAD_CLUSTERS_PER_CHUNK * workPoolCapacity,
                   gpuOnly | vk::BufferUsageFlagBits::eTransferDst, vk::MemoryPropertyFlagBits::eDeviceLocal);
  std::tie(waterClusterBuffer, waterClusterBufferMemory) =
      createBuffer(QUAD_CLUSTER_SIZE * QUAD_CLUSTERS_PER_CHUNK * workPoolCapacity,
                   gpuOnly | vk::BufferUsageFlagBits::eTransferDst, vk::MemoryPropertyFlagBits::eDeviceLocal);
  std::tie(chunkWorkBuffer, chunkWorkBufferMemory) = createBuffer(sizeof(std::array<int32_t, 4>) * workPoolCapacity,
                                                                  gpuOnly, vk::MemoryPropertyFlagBits::eDeviceLocal);
  std::tie(freeWorkSlotBuffer, freeWorkSlotBufferMemory) =
      createBuffer(sizeof(uint32_t) * workPoolCapacity, gpuOnly, vk::MemoryPropertyFlagBits::eDeviceLocal);
  std::tie(slotOwnerBuffer, slotOwnerBufferMemory) =
      createBuffer(sizeof(uint32_t) * workPoolCapacity, gpuOnly, vk::MemoryPropertyFlagBits::eDeviceLocal);
  std::tie(relocationScratchBuffer, relocationScratchBufferMemory) =
      createBuffer(2u * sizeof(uint32_t) * workPoolCapacity, gpuOnly, vk::MemoryPropertyFlagBits::eDeviceLocal);
}

void VulkanEngine::growWorkPool(uint64_t demand) {
  const uint32_t oldCapacity = workPoolCapacity;
  const uint64_t wanted = std::max<uint64_t>(2ull * workPoolCapacity, demand + demand / 4u);
  workPoolCapacity = static_cast<uint32_t>(std::min<uint64_t>(std::bit_ceil(wanted), WORK_POOL_MAX_CAPACITY));
  std::cerr << "GPU work slot pool: " << oldCapacity << " slots ran out, growing to " << workPoolCapacity << "\n";
  device.waitIdle();
  createWorkPoolBuffers();
  for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
    const std::array<std::pair<uint32_t, vk::Buffer>, 6> computeBindings{{{5u, *chunkWorkBuffer},
                                                                          {6u, *quadClusterBuffer},
                                                                          {13u, *freeWorkSlotBuffer},
                                                                          {16u, *slotOwnerBuffer},
                                                                          {17u, *relocationScratchBuffer},
                                                                          {18u, *waterClusterBuffer}}};
    std::array<vk::DescriptorBufferInfo, computeBindings.size() + 2> infos{};
    std::array<vk::WriteDescriptorSet, computeBindings.size() + 2> writes{};
    for (size_t binding = 0; binding < computeBindings.size(); ++binding) {
      infos[binding] = vk::DescriptorBufferInfo{
          .buffer = computeBindings[binding].second, .offset = 0, .range = vk::WholeSize};
      writes[binding] = {.dstSet = chunkComputeDescriptorSets[i],
                         .dstBinding = computeBindings[binding].first,
                         .descriptorCount = 1,
                         .descriptorType = vk::DescriptorType::eStorageBuffer,
                         .pBufferInfo = &infos[binding]};
    }
    // The GPU clipmap's graphics sets read the clusters too (task shader, binding 6).
    const size_t opaque = computeBindings.size();
    infos[opaque] = vk::DescriptorBufferInfo{.buffer = *quadClusterBuffer, .offset = 0, .range = vk::WholeSize};
    writes[opaque] = {.dstSet = descriptorSets[i],
                      .dstBinding = 6,
                      .descriptorCount = 1,
                      .descriptorType = vk::DescriptorType::eStorageBuffer,
                      .pBufferInfo = &infos[opaque]};
    infos[opaque + 1] = vk::DescriptorBufferInfo{.buffer = *waterClusterBuffer, .offset = 0, .range = vk::WholeSize};
    writes[opaque + 1] = {.dstSet = gpuTranslucentDescriptorSets[i],
                          .dstBinding = 6,
                          .descriptorCount = 1,
                          .descriptorType = vk::DescriptorType::eStorageBuffer,
                          .pBufferInfo = &infos[opaque + 1]};
    device.updateDescriptorSets(writes, {});
  }
  forceFullRebuild = true;
  chunkBuffersDirty = true;
}

void VulkanEngine::createCpuChunkBuffers() {
  const vk::BufferUsageFlags deviceUsage =
      vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst;
  const vk::DeviceSize quadBytes = sizeof(uint64_t) * CPU_MAX_QUADS;
  std::tie(cpuQuadBuffer, cpuQuadBufferMemory) =
      createBuffer(quadBytes, deviceUsage, vk::MemoryPropertyFlagBits::eDeviceLocal);
  std::tie(cpuChunkOffsetBuffer, cpuChunkOffsetBufferMemory) =
      createBuffer(quadBytes, deviceUsage, vk::MemoryPropertyFlagBits::eDeviceLocal);
  std::tie(cpuSmoothVertexBuffer, cpuSmoothVertexBufferMemory) =
      createBuffer(sizeof(cpuworld::SmoothVertex) * CPU_MAX_SMOOTH_VERTICES,
                   vk::BufferUsageFlagBits::eVertexBuffer | vk::BufferUsageFlagBits::eTransferDst,
                   vk::MemoryPropertyFlagBits::eDeviceLocal);
  std::tie(cpuClusterBuffer, cpuClusterBufferMemory) =
      createBuffer(QUAD_CLUSTER_SIZE * QUAD_CLUSTERS_PER_CHUNK * CPU_MAX_CHUNK_SLOTS, deviceUsage,
                   vk::MemoryPropertyFlagBits::eDeviceLocal);
  std::tie(cpuTranslucentClusterBuffer, cpuTranslucentClusterBufferMemory) =
      createBuffer(QUAD_CLUSTER_SIZE * QUAD_CLUSTERS_PER_CHUNK * CPU_MAX_CHUNK_SLOTS, deviceUsage,
                   vk::MemoryPropertyFlagBits::eDeviceLocal);
  std::tie(cpuQuadCountBuffer, cpuQuadCountBufferMemory) =
      createBuffer(2u * sizeof(uint32_t), deviceUsage, vk::MemoryPropertyFlagBits::eDeviceLocal);
  for (size_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
    auto [staging, stagingMemory] =
        createBuffer(CPU_STAGING_BYTES, vk::BufferUsageFlagBits::eTransferSrc,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    cpuStagingBuffers.emplace_back(std::move(staging));
    cpuStagingMemories.emplace_back(std::move(stagingMemory));
    cpuStagingMapped.push_back(static_cast<std::byte *>(cpuStagingMemories.back().mapMemory(0, CPU_STAGING_BYTES)));
  }
  auto commandBuffer = beginSingleTimeCommands();
  commandBuffer.fillBuffer(*cpuClusterBuffer, 0, vk::WholeSize, 0u);
  commandBuffer.fillBuffer(*cpuTranslucentClusterBuffer, 0, vk::WholeSize, 0u);
  commandBuffer.fillBuffer(*cpuQuadCountBuffer, 0, vk::WholeSize, 0u);
  endSingleTimeCommands(std::move(commandBuffer));
}
