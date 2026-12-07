// VulkanEngine: descriptor set layouts, pipelines and descriptor sets.
#include "vulkan_engine.hpp"

namespace {

constexpr vk::ColorComponentFlags WRITE_RGBA = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                                               vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;

// Viewport and scissor are dynamic everywhere, so a resize rebuilds no pipeline.
constexpr std::array<vk::DynamicState, 2> VIEWPORT_SCISSOR_STATES{vk::DynamicState::eViewport,
                                                                  vk::DynamicState::eScissor};

/** Color attachment written as is. */
constexpr vk::PipelineColorBlendAttachmentState NO_BLEND{.blendEnable = vk::False, .colorWriteMask = WRITE_RGBA};

/** Color attachment blended with `src * srcFactor + dst * dstFactor`; its alpha is kept. */
constexpr vk::PipelineColorBlendAttachmentState colorBlend(vk::BlendFactor srcFactor, vk::BlendFactor dstFactor) {
  return {.blendEnable = vk::True,
          .srcColorBlendFactor = srcFactor,
          .dstColorBlendFactor = dstFactor,
          .colorBlendOp = vk::BlendOp::eAdd,
          .srcAlphaBlendFactor = vk::BlendFactor::eZero,
          .dstAlphaBlendFactor = vk::BlendFactor::eOne,
          .alphaBlendOp = vk::BlendOp::eAdd,
          .colorWriteMask = WRITE_RGBA};
}

constexpr vk::DescriptorSetLayoutBinding layoutBinding(uint32_t binding, vk::DescriptorType type,
                                                       vk::ShaderStageFlags stages, uint32_t count = 1) {
  return {.binding = binding, .descriptorType = type, .descriptorCount = count, .stageFlags = stages};
}

} // namespace

void VulkanEngine::createDescriptorSetLayout() {
  auto indexingProperties =
      physicalDevice
          .template getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceDescriptorIndexingProperties>();
  const auto &indexingLimits = indexingProperties.template get<vk::PhysicalDeviceDescriptorIndexingProperties>();
  textureDescriptorCapacity =
      std::min({MAX_TEXTURE_COUNT, indexingLimits.maxPerStageDescriptorUpdateAfterBindSampledImages,
                indexingLimits.maxDescriptorSetUpdateAfterBindSampledImages});
  if (textureDescriptorCapacity == 0u) {
    throw std::runtime_error("device does not support sampled image descriptors");
  }

  const vk::ShaderStageFlags geometryStages =
      vk::ShaderStageFlagBits::eTaskEXT | vk::ShaderStageFlagBits::eMeshEXT | vk::ShaderStageFlagBits::eVertex;
  const vk::ShaderStageFlags fragment = vk::ShaderStageFlagBits::eFragment;
  const vk::ShaderStageFlags task = vk::ShaderStageFlagBits::eTaskEXT;
  using Type = vk::DescriptorType;
  constexpr uint32_t textureArrayBinding = 11;
  const std::array<vk::DescriptorSetLayoutBinding, 10> bindings{{
      layoutBinding(0, Type::eStorageBuffer, geometryStages),                    // QuadBuffer
      layoutBinding(1, Type::eUniformBuffer, geometryStages | fragment),         // gpu::SceneUniforms
      layoutBinding(2, Type::eSampler, fragment),                                // block texture sampler
      layoutBinding(3, Type::eStorageBuffer, geometryStages),                    // ChunkOffsets
      layoutBinding(4, Type::eStorageBuffer, vk::ShaderStageFlagBits::eVertex),  // SmoothHeights: smoothLodVertMain
      layoutBinding(5, Type::eStorageBuffer, fragment | vk::ShaderStageFlagBits::eVertex), // BlockFaces
      layoutBinding(6, Type::eStorageBuffer, task),                              // QuadClusters
      layoutBinding(7, Type::eSampledImage, task),                               // Hi-Z
      layoutBinding(8, Type::eSampledImage, fragment), // resolved opaque depth: fragWater, translucent sets only
      layoutBinding(textureArrayBinding, Type::eSampledImage, fragment, textureDescriptorCapacity), // bindless
  }};

  // Parallel to `bindings`: only the bindless texture array (last) is variable-sized and updated after bind.
  std::array<vk::DescriptorBindingFlags, bindings.size()> bindingFlags{};
  bindingFlags.back() =
      vk::DescriptorBindingFlagBits::eVariableDescriptorCount | vk::DescriptorBindingFlagBits::eUpdateAfterBind;
  const vk::DescriptorSetLayoutBindingFlagsCreateInfo bindingFlagsInfo{
      .bindingCount = static_cast<uint32_t>(bindingFlags.size()), .pBindingFlags = bindingFlags.data()};
  const vk::DescriptorSetLayoutCreateInfo layoutInfo{
      .pNext = &bindingFlagsInfo,
      .flags = vk::DescriptorSetLayoutCreateFlagBits::eUpdateAfterBindPool,
      .bindingCount = static_cast<uint32_t>(bindings.size()),
      .pBindings = bindings.data()};
  descriptorSetLayout = vk::raii::DescriptorSetLayout(device, layoutInfo);
}

void VulkanEngine::createTaaDescriptorSetLayout() {
  const vk::ShaderStageFlags fragment = vk::ShaderStageFlagBits::eFragment;
  const std::array<vk::DescriptorSetLayoutBinding, 4> bindings{{
      layoutBinding(0, vk::DescriptorType::eSampledImage, fragment), // scene color
      layoutBinding(1, vk::DescriptorType::eSampledImage, fragment), // history
      layoutBinding(2, vk::DescriptorType::eSampledImage, fragment), // motion
      layoutBinding(3, vk::DescriptorType::eSampler, fragment),
  }};
  taaDescriptorSetLayout = vk::raii::DescriptorSetLayout(
      device, vk::DescriptorSetLayoutCreateInfo{.bindingCount = static_cast<uint32_t>(bindings.size()),
                                                .pBindings = bindings.data()});
}

void VulkanEngine::createGraphicsPipeline() {
  vk::raii::ShaderModule shaderModule = createShaderModule(readFile("shaders/slang.spv"));

  // Separate module on purpose (driver workaround): with task and mesh in one SPIR-V module (two
  // TaskPayloadWorkgroupEXT variables), the NVIDIA driver handed meshMain an empty payload.
  vk::raii::ShaderModule taskShaderModule = createShaderModule(readFile("shaders/task.spv"));
  vk::PipelineShaderStageCreateInfo taskShaderStageInfo{
      .stage = vk::ShaderStageFlagBits::eTaskEXT, .module = taskShaderModule, .pName = "taskMain"};
  vk::PipelineShaderStageCreateInfo meshShaderStageInfo{
      .stage = vk::ShaderStageFlagBits::eMeshEXT, .module = shaderModule, .pName = "meshMain"};
  vk::PipelineShaderStageCreateInfo fragShaderStageInfo{
      .stage = vk::ShaderStageFlagBits::eFragment, .module = shaderModule, .pName = "fragMain"};
  vk::PipelineShaderStageCreateInfo shaderStages[] = {taskShaderStageInfo, meshShaderStageInfo, fragShaderStageInfo};
  vk::PipelineShaderStageCreateInfo smoothStages[] = {
      {.stage = vk::ShaderStageFlagBits::eVertex, .module = shaderModule, .pName = "smoothVertMain"},
      {.stage = vk::ShaderStageFlagBits::eFragment, .module = shaderModule, .pName = "smoothFragMain"}};
  const vk::PipelineShaderStageCreateInfo smoothLodStages[] = {
      {.stage = vk::ShaderStageFlagBits::eVertex, .module = shaderModule, .pName = "smoothLodVertMain"},
      {.stage = vk::ShaderStageFlagBits::eFragment, .module = shaderModule, .pName = "smoothLodFragMain"}};
  // Smooth LOD instances: (column slot, tile origin x, tile origin z, scale) per tile.
  const vk::VertexInputBindingDescription smoothLodBinding{
      .binding = 0, .stride = sizeof(std::array<int32_t, 4>), .inputRate = vk::VertexInputRate::eInstance};
  const vk::VertexInputAttributeDescription smoothLodAttribute{
      .location = 0, .binding = 0, .format = vk::Format::eR32G32B32A32Sint, .offset = 0};
  const vk::PipelineVertexInputStateCreateInfo smoothLodVertexInput{.vertexBindingDescriptionCount = 1,
                                                                    .pVertexBindingDescriptions = &smoothLodBinding,
                                                                    .vertexAttributeDescriptionCount = 1,
                                                                    .pVertexAttributeDescriptions =
                                                                        &smoothLodAttribute};
  // cpuworld::SmoothVertex: (x, y, z, material) as uint16 x4, then the packed normal / AO / skylight word.
  const vk::VertexInputBindingDescription smoothBinding{
      .binding = 0, .stride = sizeof(cpuworld::SmoothVertex), .inputRate = vk::VertexInputRate::eVertex};
  const std::array<vk::VertexInputAttributeDescription, 2> smoothAttributes{
      {{.location = 0, .binding = 0, .format = vk::Format::eR16G16B16A16Uint, .offset = 0},
       {.location = 1,
        .binding = 0,
        .format = vk::Format::eR32Uint,
        .offset = offsetof(cpuworld::SmoothVertex, normalLight)}}};
  const vk::PipelineVertexInputStateCreateInfo smoothVertexInput{
      .vertexBindingDescriptionCount = 1,
      .pVertexBindingDescriptions = &smoothBinding,
      .vertexAttributeDescriptionCount = static_cast<uint32_t>(smoothAttributes.size()),
      .pVertexAttributeDescriptions = smoothAttributes.data()};

  vk::PipelineVertexInputStateCreateInfo vertexInputInfo{};
  vk::PipelineInputAssemblyStateCreateInfo inputAssembly{.topology = vk::PrimitiveTopology::eTriangleList};
  vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 1, .scissorCount = 1};

  vk::PipelineRasterizationStateCreateInfo rasterizer{.depthClampEnable = vk::False,
                                                      .rasterizerDiscardEnable = vk::False,
                                                      .polygonMode = vk::PolygonMode::eFill,
                                                      .cullMode = vk::CullModeFlagBits::eBack,
                                                      .frontFace = vk::FrontFace::eCounterClockwise,
                                                      .depthBiasEnable = vk::False,
                                                      .lineWidth = 1.0f};

  vk::PipelineMultisampleStateCreateInfo multisampling{.rasterizationSamples = RENDER_SAMPLE_COUNT,
                                                       .sampleShadingEnable = vk::False};

  vk::PipelineDepthStencilStateCreateInfo depthStencil{.depthTestEnable = vk::True,
                                                       .depthWriteEnable = vk::True,
                                                       .depthCompareOp = vk::CompareOp::eGreater, // reverse-Z
                                                       .depthBoundsTestEnable = vk::False,
                                                       .stencilTestEnable = vk::False};
  const std::array<vk::PipelineColorBlendAttachmentState, 2> colorBlendAttachments{NO_BLEND, NO_BLEND};
  vk::PipelineColorBlendStateCreateInfo colorBlending{.logicOpEnable = vk::False,
                                                      .logicOp = vk::LogicOp::eCopy,
                                                      .attachmentCount =
                                                          static_cast<uint32_t>(colorBlendAttachments.size()),
                                                      .pAttachments = colorBlendAttachments.data()};

  // Cull mode is dynamic so the LOD freeze (G) can turn off hardware backface culling and leave it to the frozen
  // view's shader-side culling.
  const std::array<vk::DynamicState, 3> dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor,
                                                      vk::DynamicState::eCullMode};
  const vk::PipelineDynamicStateCreateInfo dynamicState{
      .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()), .pDynamicStates = dynamicStates.data()};

  const vk::PushConstantRange geometryPushRange{
      .stageFlags = GEOMETRY_PUSH_STAGES, .offset = 0, .size = sizeof(gpu::GeometryPushConstants)};
  vk::PipelineLayoutCreateInfo pipelineLayoutInfo{.setLayoutCount = 1,
                                                  .pSetLayouts = &*descriptorSetLayout,
                                                  .pushConstantRangeCount = 1,
                                                  .pPushConstantRanges = &geometryPushRange};
  pipelineLayout = vk::raii::PipelineLayout(device, pipelineLayoutInfo);

  vk::Format depthFormat = findDepthFormat();

  const std::array<vk::Format, 2> colorFormats{swapChainSurfaceFormat.format, MOTION_FORMAT};
  vk::StructureChain<vk::GraphicsPipelineCreateInfo, vk::PipelineRenderingCreateInfo> pipelineCreateInfoChain = {
      {.stageCount = 3,
       .pStages = shaderStages,
       .pVertexInputState = &vertexInputInfo,
       .pInputAssemblyState = &inputAssembly,
       .pViewportState = &viewportState,
       .pRasterizationState = &rasterizer,
       .pMultisampleState = &multisampling,
       .pDepthStencilState = &depthStencil,
       .pColorBlendState = &colorBlending,
       .pDynamicState = &dynamicState,
       .layout = pipelineLayout,
       .renderPass = nullptr},
      {.colorAttachmentCount = static_cast<uint32_t>(colorFormats.size()),
       .pColorAttachmentFormats = colorFormats.data(),
       .depthAttachmentFormat = depthFormat}};

  graphicsPipeline =
      vk::raii::Pipeline(device, pipelineCache, pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>());

  // Cutout: separate from the opaque pipeline so its shader has no discard and keeps early depth testing.
  shaderStages[2].pName = "fragCutout";
  cutoutPipeline =
      vk::raii::Pipeline(device, pipelineCache, pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>());
  shaderStages[2].pName = "fragMain";

  rasterizer.polygonMode = vk::PolygonMode::eLine;
  wireframePipeline =
      vk::raii::Pipeline(device, pipelineCache, pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>());

  // Smooth terrain: same state, vertex + fragment stages with a real vertex buffer.
  auto &smoothInfo = pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>();
  smoothInfo.stageCount = 2;
  smoothInfo.pStages = smoothStages;
  smoothInfo.pVertexInputState = &smoothVertexInput;
  smoothWireframePipeline = vk::raii::Pipeline(device, pipelineCache, smoothInfo);
  smoothInfo.pStages = smoothLodStages;
  smoothInfo.pVertexInputState = &smoothLodVertexInput;
  smoothLodWireframePipeline = vk::raii::Pipeline(device, pipelineCache, smoothInfo);
  rasterizer.polygonMode = vk::PolygonMode::eFill;
  smoothLodPipeline = vk::raii::Pipeline(device, pipelineCache, smoothInfo);
  smoothInfo.pStages = smoothStages;
  smoothInfo.pVertexInputState = &smoothVertexInput;
  smoothPipeline = vk::raii::Pipeline(device, pipelineCache, smoothInfo);
  smoothStages[1].pName = "smoothFragCutout";
  smoothCutoutPipeline = vk::raii::Pipeline(device, pipelineCache, smoothInfo);
  smoothInfo.stageCount = 3;
  smoothInfo.pStages = shaderStages;
  smoothInfo.pVertexInputState = &vertexInputInfo;

  // Water: blended over the terrain, keeping its depth and motion.
  rasterizer.cullMode = vk::CullModeFlagBits::eNone;
  depthStencil.depthWriteEnable = vk::False;
  const vk::PipelineColorBlendAttachmentState waterMotionBlend{.blendEnable = vk::False, .colorWriteMask = {}};
  const std::array<vk::PipelineColorBlendAttachmentState, 2> waterBlendAttachments{
      colorBlend(vk::BlendFactor::eSrcAlpha, vk::BlendFactor::eOneMinusSrcAlpha), waterMotionBlend};
  colorBlending.pAttachments = waterBlendAttachments.data();
  shaderStages[2].pName = "fragWater";
  waterPipeline =
      vk::raii::Pipeline(device, pipelineCache, pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>());
}

void VulkanEngine::createTaaPipeline() {
  vk::raii::ShaderModule shaderModule = createShaderModule(readFile("shaders/taa.spv"));
  const std::array<vk::PipelineShaderStageCreateInfo, 2> shaderStages{
      {{.stage = vk::ShaderStageFlagBits::eVertex, .module = shaderModule, .pName = "taaVertexMain"},
       {.stage = vk::ShaderStageFlagBits::eFragment, .module = shaderModule, .pName = "taaFragmentMain"}}};
  const vk::PipelineVertexInputStateCreateInfo vertexInputInfo{};
  const vk::PipelineInputAssemblyStateCreateInfo inputAssembly{.topology = vk::PrimitiveTopology::eTriangleList};
  const vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 1, .scissorCount = 1};
  const vk::PipelineRasterizationStateCreateInfo rasterizer{.polygonMode = vk::PolygonMode::eFill,
                                                            .cullMode = vk::CullModeFlagBits::eNone,
                                                            .frontFace = vk::FrontFace::eCounterClockwise,
                                                            .lineWidth = 1.0f};
  const vk::PipelineMultisampleStateCreateInfo multisampling{.rasterizationSamples = vk::SampleCountFlagBits::e1};
  // Swapchain image and next history image.
  const std::array<vk::PipelineColorBlendAttachmentState, 2> blendAttachments{NO_BLEND, NO_BLEND};
  const vk::PipelineColorBlendStateCreateInfo colorBlending{
      .logicOp = vk::LogicOp::eCopy,
      .attachmentCount = static_cast<uint32_t>(blendAttachments.size()),
      .pAttachments = blendAttachments.data()};
  const vk::PipelineDynamicStateCreateInfo dynamicState{
      .dynamicStateCount = static_cast<uint32_t>(VIEWPORT_SCISSOR_STATES.size()),
      .pDynamicStates = VIEWPORT_SCISSOR_STATES.data()};
  const vk::DescriptorSetLayout taaSetLayout = taaDescriptorSetLayout;
  const vk::PushConstantRange pushConstantRange{
      .stageFlags = vk::ShaderStageFlagBits::eFragment, .offset = 0, .size = sizeof(gpu::TaaParams)};
  taaPipelineLayout =
      vk::raii::PipelineLayout(device, vk::PipelineLayoutCreateInfo{.setLayoutCount = 1,
                                                                    .pSetLayouts = &taaSetLayout,
                                                                    .pushConstantRangeCount = 1,
                                                                    .pPushConstantRanges = &pushConstantRange});

  const std::array<vk::Format, 2> colorFormats{swapChainSurfaceFormat.format, TAA_HISTORY_FORMAT};
  vk::StructureChain<vk::GraphicsPipelineCreateInfo, vk::PipelineRenderingCreateInfo> pipelineCreateInfoChain = {
      {.stageCount = static_cast<uint32_t>(shaderStages.size()),
       .pStages = shaderStages.data(),
       .pVertexInputState = &vertexInputInfo,
       .pInputAssemblyState = &inputAssembly,
       .pViewportState = &viewportState,
       .pRasterizationState = &rasterizer,
       .pMultisampleState = &multisampling,
       .pColorBlendState = &colorBlending,
       .pDynamicState = &dynamicState,
       .layout = taaPipelineLayout,
       .renderPass = nullptr},
      {.colorAttachmentCount = static_cast<uint32_t>(colorFormats.size()),
       .pColorAttachmentFormats = colorFormats.data()}};
  taaPipeline =
      vk::raii::Pipeline(device, pipelineCache, pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>());
}

void VulkanEngine::createOverlayPipeline() {
  vk::raii::ShaderModule shaderModule = createShaderModule(readFile("shaders/overlay.spv"));
  const vk::PushConstantRange pushConstantRange{.stageFlags = vk::ShaderStageFlagBits::eVertex |
                                                              vk::ShaderStageFlagBits::eFragment,
                                                .offset = 0,
                                                .size = sizeof(gpu::OverlayParams)};
  const vk::DescriptorSetLayout setLayout = descriptorSetLayout;
  overlayPipelineLayout =
      vk::raii::PipelineLayout(device, vk::PipelineLayoutCreateInfo{.setLayoutCount = 1,
                                                                    .pSetLayouts = &setLayout,
                                                                    .pushConstantRangeCount = 1,
                                                                    .pPushConstantRanges = &pushConstantRange});
  overlayPipeline = createOverlayStylePipeline(shaderModule, "overlayVertexMain", "overlayFragmentMain",
                                               vk::BlendFactor::eSrcAlpha, vk::BlendFactor::eOneMinusSrcAlpha);
  crosshairPipeline = createOverlayStylePipeline(shaderModule, "crosshairVertexMain", "crosshairFragmentMain",
                                                 vk::BlendFactor::eOneMinusDstColor, vk::BlendFactor::eZero);
  vk::raii::ShaderModule guiModule = createShaderModule(readFile("shaders/gui.spv"));
  // gui::Quad per instance: rect, source, extent (vec4 each), then texture / color / kind / extra.
  const vk::VertexInputBindingDescription guiBinding{
      .binding = 0, .stride = sizeof(gui::Quad), .inputRate = vk::VertexInputRate::eInstance};
  const std::array<vk::VertexInputAttributeDescription, 4> guiAttributes{
      {{.location = 0, .binding = 0, .format = vk::Format::eR32G32B32A32Sfloat, .offset = offsetof(gui::Quad, rect)},
       {.location = 1, .binding = 0, .format = vk::Format::eR32G32B32A32Sfloat, .offset = offsetof(gui::Quad, source)},
       {.location = 2, .binding = 0, .format = vk::Format::eR32G32B32A32Sfloat, .offset = offsetof(gui::Quad, extent)},
       {.location = 3, .binding = 0, .format = vk::Format::eR32G32B32A32Uint, .offset = offsetof(gui::Quad, texture)}}};
  const vk::PipelineVertexInputStateCreateInfo guiVertexInput{
      .vertexBindingDescriptionCount = 1,
      .pVertexBindingDescriptions = &guiBinding,
      .vertexAttributeDescriptionCount = static_cast<uint32_t>(guiAttributes.size()),
      .pVertexAttributeDescriptions = guiAttributes.data()};
  guiPipeline = createOverlayStylePipeline(guiModule, "guiVertexMain", "guiFragmentMain", vk::BlendFactor::eSrcAlpha,
                                           vk::BlendFactor::eOneMinusSrcAlpha, &guiVertexInput);
}

void VulkanEngine::createOutlinePipeline() {
  vk::raii::ShaderModule shaderModule = createShaderModule(readFile("shaders/outline.spv"));
  const std::array<vk::PipelineShaderStageCreateInfo, 2> shaderStages{
      {{.stage = vk::ShaderStageFlagBits::eVertex, .module = shaderModule, .pName = "outlineVertexMain"},
       {.stage = vk::ShaderStageFlagBits::eFragment, .module = shaderModule, .pName = "outlineFragmentMain"}}};
  const vk::PipelineVertexInputStateCreateInfo vertexInputInfo{};
  const vk::PipelineInputAssemblyStateCreateInfo inputAssembly{.topology = vk::PrimitiveTopology::eTriangleList};
  const vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 1, .scissorCount = 1};
  const vk::PipelineRasterizationStateCreateInfo rasterizer{
      .polygonMode = vk::PolygonMode::eFill, .cullMode = vk::CullModeFlagBits::eNone, .lineWidth = 1.0f};
  const vk::PipelineMultisampleStateCreateInfo multisampling{.rasterizationSamples = RENDER_SAMPLE_COUNT};
  const vk::PipelineDepthStencilStateCreateInfo depthStencil{
      .depthTestEnable = vk::True, .depthWriteEnable = vk::False, .depthCompareOp = vk::CompareOp::eGreaterOrEqual};
  // Motion is overwritten: the outline lies on the surface it covers, so their motion matches anyway.
  const vk::PipelineColorBlendAttachmentState motionAttachment = NO_BLEND;
  const std::array<vk::PipelineColorBlendAttachmentState, 2> blendAttachments{
      colorBlend(vk::BlendFactor::eSrcAlpha, vk::BlendFactor::eOneMinusSrcAlpha), motionAttachment};
  const vk::PipelineColorBlendStateCreateInfo colorBlending{
      .attachmentCount = static_cast<uint32_t>(blendAttachments.size()), .pAttachments = blendAttachments.data()};
  const vk::PipelineDynamicStateCreateInfo dynamicState{
      .dynamicStateCount = static_cast<uint32_t>(VIEWPORT_SCISSOR_STATES.size()),
      .pDynamicStates = VIEWPORT_SCISSOR_STATES.data()};
  const vk::PushConstantRange pushConstantRange{
      .stageFlags = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
      .offset = 0,
      .size = sizeof(gpu::OutlineParams)};
  outlinePipelineLayout =
      vk::raii::PipelineLayout(device, vk::PipelineLayoutCreateInfo{.setLayoutCount = 1,
                                                                    .pSetLayouts = &*descriptorSetLayout,
                                                                    .pushConstantRangeCount = 1,
                                                                    .pPushConstantRanges = &pushConstantRange});

  const std::array<vk::Format, 2> colorFormats{swapChainSurfaceFormat.format, MOTION_FORMAT};
  vk::StructureChain<vk::GraphicsPipelineCreateInfo, vk::PipelineRenderingCreateInfo> pipelineCreateInfoChain = {
      {.stageCount = static_cast<uint32_t>(shaderStages.size()),
       .pStages = shaderStages.data(),
       .pVertexInputState = &vertexInputInfo,
       .pInputAssemblyState = &inputAssembly,
       .pViewportState = &viewportState,
       .pRasterizationState = &rasterizer,
       .pMultisampleState = &multisampling,
       .pDepthStencilState = &depthStencil,
       .pColorBlendState = &colorBlending,
       .pDynamicState = &dynamicState,
       .layout = outlinePipelineLayout,
       .renderPass = nullptr},
      {.colorAttachmentCount = static_cast<uint32_t>(colorFormats.size()),
       .pColorAttachmentFormats = colorFormats.data(),
       .depthAttachmentFormat = findDepthFormat()}};
  outlinePipeline =
      vk::raii::Pipeline(device, pipelineCache, pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>());

  // Cracks: the block's six faces, color = src * dst + dst * src (Minecraft's crumbling blend), alpha kept.
  const std::array<vk::PipelineShaderStageCreateInfo, 2> crackStages{
      {{.stage = vk::ShaderStageFlagBits::eVertex, .module = shaderModule, .pName = "crackVertexMain"},
       {.stage = vk::ShaderStageFlagBits::eFragment, .module = shaderModule, .pName = "crackFragmentMain"}}};
  const std::array<vk::PipelineColorBlendAttachmentState, 2> crackBlends{
      colorBlend(vk::BlendFactor::eDstColor, vk::BlendFactor::eSrcColor), motionAttachment};
  const vk::PipelineColorBlendStateCreateInfo crackColorBlending{
      .attachmentCount = static_cast<uint32_t>(crackBlends.size()), .pAttachments = crackBlends.data()};
  auto &crackInfo = pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>();
  crackInfo.pStages = crackStages.data();
  crackInfo.pColorBlendState = &crackColorBlending;
  crackPipeline = vk::raii::Pipeline(device, pipelineCache, crackInfo);

  // Item entities: opaque cubes in the opaque pass, depth written, one gpu::ItemInstance per instance.
  vk::raii::ShaderModule itemModule = createShaderModule(readFile("shaders/item_entity.spv"));
  const std::array<vk::PipelineShaderStageCreateInfo, 2> itemStages{
      {{.stage = vk::ShaderStageFlagBits::eVertex, .module = itemModule, .pName = "itemVertexMain"},
       {.stage = vk::ShaderStageFlagBits::eFragment, .module = itemModule, .pName = "itemFragmentMain"}}};
  const vk::VertexInputBindingDescription itemBinding{
      .binding = 0, .stride = sizeof(gpu::ItemInstance), .inputRate = vk::VertexInputRate::eInstance};
  const auto itemAttribute = [](uint32_t location, vk::Format format, uint32_t offset) {
    return vk::VertexInputAttributeDescription{.location = location, .binding = 0, .format = format, .offset = offset};
  };
  const vk::Format vec4 = vk::Format::eR32G32B32A32Sfloat;
  const std::array<vk::VertexInputAttributeDescription, 6> itemAttributes{
      itemAttribute(0, vec4, offsetof(gpu::ItemInstance, center)),
      itemAttribute(1, vec4, offsetof(gpu::ItemInstance, previousCenter)),
      itemAttribute(2, vec4, offsetof(gpu::ItemInstance, rotation)),
      itemAttribute(3, vec4, offsetof(gpu::ItemInstance, previousRotation)),
      itemAttribute(4, vk::Format::eR32G32B32A32Uint, offsetof(gpu::ItemInstance, faces)),
      itemAttribute(5, vec4, offsetof(gpu::ItemInstance, extra))};
  const vk::PipelineVertexInputStateCreateInfo itemVertexInput{
      .vertexBindingDescriptionCount = 1,
      .pVertexBindingDescriptions = &itemBinding,
      .vertexAttributeDescriptionCount = static_cast<uint32_t>(itemAttributes.size()),
      .pVertexAttributeDescriptions = itemAttributes.data()};
  const vk::PipelineDepthStencilStateCreateInfo itemDepth{
      .depthTestEnable = vk::True, .depthWriteEnable = vk::True, .depthCompareOp = vk::CompareOp::eGreaterOrEqual};
  const std::array<vk::PipelineColorBlendAttachmentState, 2> itemBlends{NO_BLEND, motionAttachment};
  const vk::PipelineColorBlendStateCreateInfo itemColorBlending{
      .attachmentCount = static_cast<uint32_t>(itemBlends.size()), .pAttachments = itemBlends.data()};
  auto &itemInfo = pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>();
  itemInfo.pStages = itemStages.data();
  itemInfo.pVertexInputState = &itemVertexInput;
  itemInfo.pDepthStencilState = &itemDepth;
  itemInfo.pColorBlendState = &itemColorBlending;
  itemEntityPipeline = vk::raii::Pipeline(device, pipelineCache, itemInfo);
}

vk::raii::Pipeline VulkanEngine::createOverlayStylePipeline(const vk::raii::ShaderModule &shaderModule,
                                                            const char *vertexEntry, const char *fragmentEntry,
                                                            vk::BlendFactor srcColorFactor,
                                                            vk::BlendFactor dstColorFactor,
                                                            const vk::PipelineVertexInputStateCreateInfo *vertexInput) {
  const std::array<vk::PipelineShaderStageCreateInfo, 2> shaderStages{
      {{.stage = vk::ShaderStageFlagBits::eVertex, .module = shaderModule, .pName = vertexEntry},
       {.stage = vk::ShaderStageFlagBits::eFragment, .module = shaderModule, .pName = fragmentEntry}}};
  const vk::PipelineVertexInputStateCreateInfo vertexInputInfo{};
  const vk::PipelineInputAssemblyStateCreateInfo inputAssembly{.topology = vk::PrimitiveTopology::eTriangleList};
  const vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 1, .scissorCount = 1};
  const vk::PipelineRasterizationStateCreateInfo rasterizer{
      .polygonMode = vk::PolygonMode::eFill, .cullMode = vk::CullModeFlagBits::eNone, .lineWidth = 1.0f};
  const vk::PipelineMultisampleStateCreateInfo multisampling{.rasterizationSamples = vk::SampleCountFlagBits::e1};
  const vk::PipelineColorBlendAttachmentState blendAttachment = colorBlend(srcColorFactor, dstColorFactor);
  const vk::PipelineColorBlendStateCreateInfo colorBlending{.attachmentCount = 1, .pAttachments = &blendAttachment};
  const vk::PipelineDynamicStateCreateInfo dynamicState{
      .dynamicStateCount = static_cast<uint32_t>(VIEWPORT_SCISSOR_STATES.size()),
      .pDynamicStates = VIEWPORT_SCISSOR_STATES.data()};
  const vk::Format colorFormat = swapChainSurfaceFormat.format;
  vk::StructureChain<vk::GraphicsPipelineCreateInfo, vk::PipelineRenderingCreateInfo> pipelineCreateInfoChain = {
      {.stageCount = static_cast<uint32_t>(shaderStages.size()),
       .pStages = shaderStages.data(),
       .pVertexInputState = vertexInput != nullptr ? vertexInput : &vertexInputInfo,
       .pInputAssemblyState = &inputAssembly,
       .pViewportState = &viewportState,
       .pRasterizationState = &rasterizer,
       .pMultisampleState = &multisampling,
       .pColorBlendState = &colorBlending,
       .pDynamicState = &dynamicState,
       .layout = overlayPipelineLayout,
       .renderPass = nullptr},
      {.colorAttachmentCount = 1, .pColorAttachmentFormats = &colorFormat}};
  return vk::raii::Pipeline(device, pipelineCache, pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>());
}

void VulkanEngine::createHzbPipelines() {
  const vk::ShaderStageFlags compute = vk::ShaderStageFlagBits::eCompute;
  const std::array<vk::DescriptorSetLayoutBinding, 2> bindings{{
      layoutBinding(0, vk::DescriptorType::eSampledImage, compute), // resolved depth
      // One storage view per mip; unused slots repeat the last mip.
      layoutBinding(1, vk::DescriptorType::eStorageImage, compute, gpu::MAX_HZB_MIPS),
  }};
  hzbSetLayout = vk::raii::DescriptorSetLayout(
      device, vk::DescriptorSetLayoutCreateInfo{.bindingCount = static_cast<uint32_t>(bindings.size()),
                                                .pBindings = bindings.data()});
  const vk::PushConstantRange pushRange{
      .stageFlags = vk::ShaderStageFlagBits::eCompute, .offset = 0, .size = sizeof(gpu::HzbParams)};
  const vk::DescriptorSetLayout setLayout = hzbSetLayout;
  hzbPipelineLayout =
      vk::raii::PipelineLayout(device, vk::PipelineLayoutCreateInfo{.setLayoutCount = 1,
                                                                    .pSetLayouts = &setLayout,
                                                                    .pushConstantRangeCount = 1,
                                                                    .pPushConstantRanges = &pushRange});
  const vk::raii::ShaderModule hzbModule = createShaderModule(readFile("shaders/hzb.spv"));
  auto createHzbPipeline = [&](const char *entry) {
    return vk::raii::Pipeline(
        device, pipelineCache,
        vk::ComputePipelineCreateInfo{
            .stage = {.stage = vk::ShaderStageFlagBits::eCompute, .module = hzbModule, .pName = entry},
            .layout = hzbPipelineLayout});
  };
  hzbBuildLowPipeline = createHzbPipeline("hzbBuildLow");
  hzbBuildHighPipeline = createHzbPipeline("hzbBuildHigh");
}

void VulkanEngine::createChunkComputeLayout() {
  std::array<vk::DescriptorSetLayoutBinding, CHUNK_COMPUTE_BINDINGS> bindings{};
  for (uint32_t binding = 0; binding < bindings.size(); ++binding) {
    bindings[binding] =
        layoutBinding(binding, vk::DescriptorType::eStorageBuffer, vk::ShaderStageFlagBits::eCompute);
  }
  chunkComputeDescriptorSetLayout = vk::raii::DescriptorSetLayout(
      device, vk::DescriptorSetLayoutCreateInfo{.bindingCount = static_cast<uint32_t>(bindings.size()),
                                                .pBindings = bindings.data()});

  const vk::PushConstantRange pushConstantRange{
      .stageFlags = vk::ShaderStageFlagBits::eCompute, .offset = 0, .size = sizeof(gpu::ChunkComputeParams)};
  const vk::DescriptorSetLayout computeSetLayout = chunkComputeDescriptorSetLayout;
  chunkComputePipelineLayout =
      vk::raii::PipelineLayout(device, vk::PipelineLayoutCreateInfo{.setLayoutCount = 1,
                                                                    .pSetLayouts = &computeSetLayout,
                                                                    .pushConstantRangeCount = 1,
                                                                    .pPushConstantRanges = &pushConstantRange});
}

void VulkanEngine::createChunkComputePipelines(worldgen::WorldType type) {
  vk::raii::ShaderModule shaderModule = createShaderModule(readFile(
      type == worldgen::WorldType::Minecraft ? "shaders/chunk_compute_mc.spv" : "shaders/chunk_compute.spv"));
  auto createComputePipeline = [&](const char *entryPoint) {
    const vk::PipelineShaderStageCreateInfo stage{
        .stage = vk::ShaderStageFlagBits::eCompute, .module = shaderModule, .pName = entryPoint};
    return vk::raii::Pipeline(device, pipelineCache,
                              vk::ComputePipelineCreateInfo{.stage = stage, .layout = chunkComputePipelineLayout});
  };

  generateHeightsPipeline = createComputePipeline("generateHeights");
  retireWorkPipeline = createComputePipeline("retireWork");
  allocateWorkPipeline = createComputePipeline("allocateWork");
  finalizeWorkPipeline = createComputePipeline("finalizeWork");
  initWorkPoolPipeline = createComputePipeline("initWorkPool");
  collectRelocationsPipeline = createComputePipeline("collectRelocations");
  relocateSlotsPipeline = createComputePipeline("relocateSlots");
  rebuildFreeStackPipeline = createComputePipeline("rebuildFreeStack");
  meshColumnsPipeline = createComputePipeline("meshColumns");
  resetNewWorkPipeline = createComputePipeline("resetNewWork");
  compactQuadsPipeline = createComputePipeline("compactQuads");
  copyCompactedQuadsPipeline = createComputePipeline("copyCompactedQuads");
}

void VulkanEngine::createDescriptorPool() {
  // Per frame in flight: SCENE_SET_KINDS scene sets, a chunk compute set and a TAA set.
  constexpr uint32_t sceneStorageBuffers = 5u; // bindings 0, 3, 4, 5, 6
  constexpr uint32_t taaSampledImages = 3u;
  const auto textureCount = static_cast<uint32_t>(textureImageViews.size());
  const std::array<vk::DescriptorPoolSize, 4> poolSizes{{
      {.type = vk::DescriptorType::eStorageBuffer,
       .descriptorCount = (SCENE_SET_KINDS * sceneStorageBuffers + CHUNK_COMPUTE_BINDINGS) * MAX_FRAMES_IN_FLIGHT},
      {.type = vk::DescriptorType::eUniformBuffer, .descriptorCount = SCENE_SET_KINDS * MAX_FRAMES_IN_FLIGHT},
      // Scene sets: the textures, Hi-Z and the opaque depth.
      {.type = vk::DescriptorType::eSampledImage,
       .descriptorCount = (SCENE_SET_KINDS * (textureCount + 2u) + taaSampledImages) * MAX_FRAMES_IN_FLIGHT},
      {.type = vk::DescriptorType::eSampler, .descriptorCount = (SCENE_SET_KINDS + 1u) * MAX_FRAMES_IN_FLIGHT},
  }};
  const vk::DescriptorPoolCreateInfo poolInfo{.flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet |
                                                       vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind,
                                              .maxSets = (SCENE_SET_KINDS + 2u) * MAX_FRAMES_IN_FLIGHT,
                                              .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
                                              .pPoolSizes = poolSizes.data()};
  descriptorPool = vk::raii::DescriptorPool(device, poolInfo);
}

std::array<std::vector<vk::raii::DescriptorSet> *, VulkanEngine::SCENE_SET_KINDS>
VulkanEngine::sceneDescriptorSetsByKind() {
  return {&descriptorSets, &cpuDescriptorSets, &cpuTranslucentDescriptorSets, &gpuTranslucentDescriptorSets};
}

void VulkanEngine::createDescriptorSets() {
  createSceneDescriptorSets();
  createChunkComputeDescriptorSets();
}

void VulkanEngine::createSceneDescriptorSets() {
  const auto textureCount = static_cast<uint32_t>(textureImageViews.size());
  const std::vector<vk::DescriptorSetLayout> layouts(MAX_FRAMES_IN_FLIGHT, descriptorSetLayout);
  const std::vector<uint32_t> textureDescriptorCounts(MAX_FRAMES_IN_FLIGHT, textureCount);
  const vk::DescriptorSetVariableDescriptorCountAllocateInfo variableCountInfo{
      .descriptorSetCount = static_cast<uint32_t>(textureDescriptorCounts.size()),
      .pDescriptorCounts = textureDescriptorCounts.data()};
  const vk::DescriptorSetAllocateInfo allocInfo{.pNext = &variableCountInfo,
                                                .descriptorPool = descriptorPool,
                                                .descriptorSetCount = static_cast<uint32_t>(layouts.size()),
                                                .pSetLayouts = layouts.data()};

  std::vector<vk::DescriptorImageInfo> textureImageInfos;
  textureImageInfos.reserve(textureImageViews.size());
  for (const auto &imageView : textureImageViews) {
    textureImageInfos.push_back(
        {.sampler = nullptr, .imageView = imageView, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal});
  }
  const vk::DescriptorImageInfo samplerInfo{
      .sampler = textureSampler, .imageView = nullptr, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
  const vk::DescriptorBufferInfo blockFaceBufferInfo{.buffer = blockFaceBuffer, .offset = 0, .range = vk::WholeSize};
  const vk::DescriptorBufferInfo smoothHeightBufferInfo{
      .buffer = smoothHeightBuffer, .offset = 0, .range = vk::WholeSize};

  const auto setsByKind = sceneDescriptorSetsByKind();
  for (size_t kind = 0; kind < SCENE_SET_KINDS; ++kind) {
    std::vector<vk::raii::DescriptorSet> &sets = *setsByKind[kind];
    sets.clear();
    sets = device.allocateDescriptorSets(allocInfo);

    // The CPU-meshed chunks have their own quad buffers; the translucent sets draw the ocean clusters.
    const bool cpuSet = setsByKind[kind] == &cpuDescriptorSets || setsByKind[kind] == &cpuTranslucentDescriptorSets;
    const bool translucentSet =
        setsByKind[kind] == &cpuTranslucentDescriptorSets || setsByKind[kind] == &gpuTranslucentDescriptorSets;
    const vk::DeviceSize quadBytes = cpuSet ? sizeof(uint64_t) * CPU_MAX_QUADS : QUAD_BUFFER_BYTES;
    const vk::DescriptorBufferInfo quadBufferInfo{
        .buffer = cpuSet ? *cpuQuadBuffer : *quadBuffer, .offset = 0, .range = quadBytes};
    const vk::DescriptorBufferInfo chunkOffsetBufferInfo{
        .buffer = cpuSet ? *cpuChunkOffsetBuffer : *chunkOffsetBuffer, .offset = 0, .range = quadBytes};
    const vk::DescriptorBufferInfo clusterBufferInfo{
        .buffer = cpuSet ? (translucentSet ? *cpuTranslucentClusterBuffer : *cpuClusterBuffer)
                         : (translucentSet ? *waterClusterBuffer : *quadClusterBuffer),
        .offset = 0,
        .range = vk::WholeSize};

    for (size_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
      const vk::DescriptorSet set = sets[frame];
      const vk::DescriptorBufferInfo uniformBufferInfo{
          .buffer = uniformBuffers[frame], .offset = 0, .range = sizeof(gpu::SceneUniforms)};
      const auto storageWrite = [set](uint32_t binding, const vk::DescriptorBufferInfo &info) {
        return vk::WriteDescriptorSet{.dstSet = set,
                                      .dstBinding = binding,
                                      .descriptorCount = 1,
                                      .descriptorType = vk::DescriptorType::eStorageBuffer,
                                      .pBufferInfo = &info};
      };
      const std::array<vk::WriteDescriptorSet, 8> writes{{
          storageWrite(0, quadBufferInfo),
          {.dstSet = set,
           .dstBinding = 1,
           .descriptorCount = 1,
           .descriptorType = vk::DescriptorType::eUniformBuffer,
           .pBufferInfo = &uniformBufferInfo},
          {.dstSet = set,
           .dstBinding = 2,
           .descriptorCount = 1,
           .descriptorType = vk::DescriptorType::eSampler,
           .pImageInfo = &samplerInfo},
          storageWrite(3, chunkOffsetBufferInfo),
          storageWrite(4, smoothHeightBufferInfo),
          storageWrite(5, blockFaceBufferInfo),
          storageWrite(6, clusterBufferInfo),
          {.dstSet = set,
           .dstBinding = 11,
           .descriptorCount = textureCount,
           .descriptorType = vk::DescriptorType::eSampledImage,
           .pImageInfo = textureImageInfos.data()},
      }};
      // Binding 7 (Hi-Z) is written by createHzbResources and binding 8 (translucent sets) by
      // createTaaDescriptorSets, on every swapchain rebuild.
      device.updateDescriptorSets(writes, {});
    }
  }
}

void VulkanEngine::createChunkComputeDescriptorSets() {
  const std::vector<vk::DescriptorSetLayout> computeLayouts(MAX_FRAMES_IN_FLIGHT, chunkComputeDescriptorSetLayout);
  chunkComputeDescriptorSets = device.allocateDescriptorSets(
      vk::DescriptorSetAllocateInfo{.descriptorPool = descriptorPool,
                                    .descriptorSetCount = static_cast<uint32_t>(computeLayouts.size()),
                                    .pSetLayouts = computeLayouts.data()});

  for (size_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
    // Indexed by binding (chunk_compute.slang [[vk::binding(n, 0)]]).
    const std::array<vk::DescriptorBufferInfo, CHUNK_COMPUTE_BINDINGS> bufferInfos{{
        {.buffer = chunkHeightBuffer, .offset = 0, .range = CHUNK_HEIGHT_BUFFER_BYTES},
        {.buffer = chunkCoordinateBuffers[frame], .offset = 0, .range = CHUNK_COORDINATE_BUFFER_BYTES},
        {.buffer = quadBuffer, .offset = 0, .range = QUAD_BUFFER_BYTES},
        {.buffer = chunkOffsetBuffer, .offset = 0, .range = QUAD_BUFFER_BYTES},
        {.buffer = quadCountBuffer, .offset = 0, .range = 2u * sizeof(uint32_t)},
        {.buffer = chunkWorkBuffer, .offset = 0, .range = vk::WholeSize},
        {.buffer = quadClusterBuffer, .offset = 0, .range = vk::WholeSize},
        {.buffer = smoothHeightBuffer, .offset = 0, .range = vk::WholeSize},
        {.buffer = chunkNeighborLodBuffers[frame],
         .offset = 0,
         .range = sizeof(uint32_t) * MAX_HORIZONTAL_CHUNK_COUNT},
        {.buffer = columnListBuffers[frame], .offset = 0, .range = vk::WholeSize},
        {.buffer = retireListBuffers[frame], .offset = 0, .range = vk::WholeSize},
        {.buffer = quadCompactBuffer, .offset = 0, .range = vk::WholeSize},
        {.buffer = workPoolBuffer, .offset = 0, .range = vk::WholeSize},
        {.buffer = freeWorkSlotBuffer, .offset = 0, .range = vk::WholeSize},
        {.buffer = columnWorkSlotBuffer, .offset = 0, .range = vk::WholeSize},
        {.buffer = columnHeightRangeBuffer, .offset = 0, .range = vk::WholeSize},
        {.buffer = slotOwnerBuffer, .offset = 0, .range = vk::WholeSize},
        {.buffer = relocationScratchBuffer, .offset = 0, .range = vk::WholeSize},
        {.buffer = waterClusterBuffer, .offset = 0, .range = vk::WholeSize},
        {.buffer = overrideIndexBuffers[frame], .offset = 0, .range = vk::WholeSize},
        {.buffer = overridePageBuffer, .offset = 0, .range = vk::WholeSize},
        {.buffer = mcTablesBuffer, .offset = 0, .range = vk::WholeSize}, // chunk_compute_mc.slang McTables
    }};
    std::array<vk::WriteDescriptorSet, CHUNK_COMPUTE_BINDINGS> writes{};
    for (uint32_t binding = 0; binding < writes.size(); ++binding) {
      writes[binding] = {.dstSet = chunkComputeDescriptorSets[frame],
                         .dstBinding = binding,
                         .dstArrayElement = 0,
                         .descriptorCount = 1,
                         .descriptorType = vk::DescriptorType::eStorageBuffer,
                         .pBufferInfo = &bufferInfos[binding]};
    }
    device.updateDescriptorSets(writes, {});
  }
}

void VulkanEngine::createTaaDescriptorSets() {
  static_assert(MAX_FRAMES_IN_FLIGHT == 2, "the descriptor pool holds MAX_FRAMES_IN_FLIGHT TAA sets, one per history");
  std::vector<vk::DescriptorSetLayout> layouts(taaHistoryImages.size(), taaDescriptorSetLayout);
  taaDescriptorSets = device.allocateDescriptorSets(
      vk::DescriptorSetAllocateInfo{.descriptorPool = descriptorPool,
                                    .descriptorSetCount = static_cast<uint32_t>(layouts.size()),
                                    .pSetLayouts = layouts.data()});
  for (uint32_t historyReadIndex = 0; historyReadIndex < taaDescriptorSets.size(); ++historyReadIndex) {
    const std::array<vk::DescriptorImageInfo, 4> imageInfos{
        {{.imageView = sceneColorImageView, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal},
         {.imageView = taaHistoryImageViews[historyReadIndex],
          .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal},
         {.imageView = motionImageView, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal},
         {.sampler = taaSampler}}};
    std::array<vk::WriteDescriptorSet, 4> writes{};
    for (uint32_t binding = 0; binding < writes.size(); ++binding) {
      writes[binding] = {.dstSet = taaDescriptorSets[historyReadIndex],
                         .dstBinding = binding,
                         .dstArrayElement = 0,
                         .descriptorCount = 1,
                         .descriptorType =
                             binding == 3u ? vk::DescriptorType::eSampler : vk::DescriptorType::eSampledImage,
                         .pImageInfo = &imageInfos[binding]};
    }
    device.updateDescriptorSets(writes, {});
  }

  // Translucent scene sets: the resolved opaque depth, for the water fog.
  const vk::DescriptorImageInfo depthInfo{.imageView = resolvedDepthImageView,
                                          .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
  std::vector<vk::WriteDescriptorSet> depthWrites;
  for (const auto *sets : {&cpuTranslucentDescriptorSets, &gpuTranslucentDescriptorSets}) {
    for (const auto &set : *sets) {
      depthWrites.push_back({.dstSet = *set,
                             .dstBinding = 8,
                             .descriptorCount = 1,
                             .descriptorType = vk::DescriptorType::eSampledImage,
                             .pImageInfo = &depthInfo});
    }
  }
  device.updateDescriptorSets(depthWrites, {});
}

vk::raii::ShaderModule VulkanEngine::createShaderModule(const std::vector<char> &code) const {
  const vk::ShaderModuleCreateInfo createInfo{.codeSize = code.size(),
                                              .pCode = reinterpret_cast<const uint32_t *>(code.data())};
  return vk::raii::ShaderModule(device, createInfo);
}
