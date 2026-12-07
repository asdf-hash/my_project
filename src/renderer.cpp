// VulkanEngine: Vulkan instance, device, swapchain and frame-loop lifetime.
#include "vulkan_engine.hpp"

#include "game.hpp"

namespace {

bool environmentHas(const char *name) { return std::getenv(name) != nullptr; }

/**
 * Whether saved pipeline cache data was written for this GPU and driver.
 *
 * Checks the VkPipelineCacheHeaderVersionOne header (version, vendor ID, device ID, cache UUID). Drivers must
 * ignore foreign data too, but some have not.
 */
bool pipelineCacheMatchesDevice(const std::vector<char> &data, const vk::PhysicalDeviceProperties &properties) {
  if (data.size() < sizeof(VkPipelineCacheHeaderVersionOne)) {
    return false;
  }
  VkPipelineCacheHeaderVersionOne header;
  std::memcpy(&header, data.data(), sizeof(header));
  return header.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE && header.vendorID == properties.vendorID &&
         header.deviceID == properties.deviceID &&
         std::memcmp(header.pipelineCacheUUID, properties.pipelineCacheUUID.data(), VK_UUID_SIZE) == 0;
}

/**
 * First name in `required` that no entry of `available` has.
 *
 * @param nameOf Name of an `available` entry.
 * @return that name, or nullptr if all are available.
 */
template <typename Properties, typename NameOf>
const char *firstMissing(const std::vector<const char *> &required, const std::vector<Properties> &available,
                         NameOf nameOf) {
  const auto missing = std::ranges::find_if(required, [&](const char *name) {
    return std::ranges::none_of(available, [&](const Properties &entry) { return strcmp(nameOf(entry), name) == 0; });
  });
  return missing != required.end() ? *missing : nullptr;
}

} // namespace

void VulkanEngine::run() {
  initWindow();
  initVulkan();
  // ENGINE_WORLD or a scripted test run opens that world directly; otherwise (or with ENGINE_MENU=1, testing) the
  // world screen picks one.
  const char *forceMenu = std::getenv("ENGINE_MENU");
  const bool menuForced = forceMenu != nullptr && forceMenu[0] == '1';
  const bool scriptedRun =
      environmentHas("ENGINE_WORLD") || environmentHas("ENGINE_SPAWN") || environmentHas("ENGINE_SCREENSHOT");
  if (scriptedRun && !menuForced) {
    const char *name = std::getenv("ENGINE_WORLD");
    startWorld(worldselect::Choice{.name = name != nullptr && name[0] != '\0' ? name : "world",
                                   .create = environmentWorldInfo()});
  } else {
    worldMenu.emplace();
  }
  mainLoop();
  if (game) {
    game->save();
    game.reset(); // holds the world and the store
  }
  pyramidBuilder.reset(); // its jobs read the store
  worldStore.reset(); // writes and joins (cpuWorld drops its reference with it)
  cleanup();
}

void VulkanEngine::initVulkan() {
  createInstance();
  setupDebugMessenger();
  createSurface();
  pickPhysicalDevice();
  createLogicalDevice();
  createPipelineCache();
  createSwapChain();
  createImageViews();
  createDescriptorSetLayout();
  createTaaDescriptorSetLayout();
  createGraphicsPipeline();
  createTaaPipeline();
  createOverlayPipeline();
  createOutlinePipeline();
  createChunkComputeLayout();
  createHzbPipelines();
  createCommandPool();
  createDepthResources();
  createTextureImages();
  createTextureImageViews();
  createTextureSampler();
  createTaaSampler();
  createBlockFaceBuffer();
  createUniformBuffers();
  createInstanceBuffers();
  createChunkBuffers();
  createCpuChunkBuffers();
  createDescriptorPool();
  createDescriptorSets();
  createTaaDescriptorSets();
  createHzbResources();
  createCommandBuffers();
  createSyncObjects();
  createTimestampQueryPool();
  applyStartupEnvironment();
  // The world (its generator, chunk compute pipelines, CPU world) starts in startWorld, after the world screen.
}

void VulkanEngine::mainLoop() {
  using Clock = std::chrono::steady_clock;
  constexpr double frameRateLimit = 144.0; // while the limit (L) is on
  constexpr auto frameDuration =
      std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / frameRateLimit));
  auto nextFrame = Clock::now();

  while (!glfwWindowShouldClose(window)) {
    beginCpuFrameTiming();
    glfwPollEvents();
    markCpuStage(CPU_POLL);
    if (worldMenu && worldMenu->choice()) {
      const worldselect::Choice choice = *worldMenu->choice();
      device.waitIdle();
      startWorld(choice);
    }
    drawFrame();
    countFrameForFps();
    if (fpsLimitEnabled) {
      nextFrame += frameDuration;
      std::this_thread::sleep_until(nextFrame);

      // More than a frame behind (a hitch): restart the pacing instead of rushing to catch up.
      const auto now = Clock::now();
      if (now > nextFrame + frameDuration) {
        nextFrame = now;
      }
    } else {
      nextFrame = Clock::now();
    }
  }

  device.waitIdle();
}

void VulkanEngine::beginCpuFrameTiming() {
  if (!gpuTimingEnabled) {
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  if (cpuFrameStart != std::chrono::steady_clock::time_point{}) {
    const double frameMs = std::chrono::duration<double, std::milli>(now - cpuFrameStart).count();
    cpuFrameSumMs += frameMs;
    cpuFrameMaxMs = std::max(cpuFrameMaxMs, frameMs);
    ++cpuFrameSamples;
  }
  cpuFrameStart = now;
  cpuStageStart = now;
}

void VulkanEngine::countFrameForFps() {
  constexpr float fpsWindowLengthSeconds = 0.5f;
  ++fpsWindowFrames;
  const auto now = std::chrono::steady_clock::now();
  const float fpsWindowSeconds = std::chrono::duration<float>(now - fpsWindowStart).count();
  if (fpsWindowSeconds >= fpsWindowLengthSeconds) {
    displayedFps = static_cast<float>(fpsWindowFrames) / fpsWindowSeconds;
    fpsWindowFrames = 0;
    fpsWindowStart = now;
  }
}

void VulkanEngine::destroySwapChainPipelines() {
  graphicsPipeline = nullptr;
  smoothPipeline = nullptr;
  smoothCutoutPipeline = nullptr;
  smoothLodPipeline = nullptr;
  smoothLodWireframePipeline = nullptr;
  cutoutPipeline = nullptr;
  wireframePipeline = nullptr;
  smoothWireframePipeline = nullptr;
  waterPipeline = nullptr;
  taaPipeline = nullptr;
  overlayPipeline = nullptr;
  crosshairPipeline = nullptr;
  guiPipeline = nullptr;
  outlinePipeline = nullptr;
  crackPipeline = nullptr;
  itemEntityPipeline = nullptr;
}

void VulkanEngine::cleanupSwapChain() {
  taaDescriptorSets.clear();
  for (auto &view : taaHistoryImageViews) {
    view = nullptr;
  }
  for (auto &image : taaHistoryImages) {
    image = nullptr;
  }
  for (auto &memory : taaHistoryImageMemories) {
    memory = nullptr;
  }
  sceneColorImageView = nullptr;
  sceneColorImage = nullptr;
  sceneColorImageMemory = nullptr;
  multisampleMotionImageView = nullptr;
  multisampleMotionImage = nullptr;
  multisampleMotionImageMemory = nullptr;
  motionImageView = nullptr;
  motionImage = nullptr;
  motionImageMemory = nullptr;
  multisampleColorImageView = nullptr;
  multisampleColorImage = nullptr;
  multisampleColorImageMemory = nullptr;
  hzbSet = nullptr;
  hzbDescriptorPool = nullptr;
  hzbMipViews.clear();
  hzbView = nullptr;
  hzbImage = nullptr;
  hzbImageMemory = nullptr;
  hzbImageInitialized = false;
  hzbValid = false;
  depthImageView = nullptr;
  resolvedDepthImageView = nullptr;
  resolvedDepthImage = nullptr;
  resolvedDepthImageMemory = nullptr;
  depthImage = nullptr;
  depthImageMemory = nullptr;
  swapChainImageViews.clear();
  swapChain = nullptr;
  taaHistoryValid = false;
  taaHistoryInitialized = false;
  taaHistoryWriteIndex = 0;
  previousMvpValid = false;
}

void VulkanEngine::cleanup() {
  savePipelineCache();
  destroySwapChainPipelines();
  cleanupSwapChain();
  surface = nullptr;
  glfwDestroyWindow(window);
  glfwTerminate();
}

void VulkanEngine::recreateSwapChain() {
  int width = 0, height = 0;
  while ((width == 0 || height == 0) && !glfwWindowShouldClose(window)) {
    glfwGetFramebufferSize(window, &width, &height);
    glfwWaitEvents();
  }
  if (glfwWindowShouldClose(window)) {
    return;
  }

  device.waitIdle();

  const vk::Format previousFormat = swapChainSurfaceFormat.format;
  renderFinishedSemaphores.clear();
  cleanupSwapChain();
  createSwapChain();
  createRenderFinishedSemaphores();
  createImageViews();
  // A resize keeps the surface format, and nothing else about the swapchain is baked into the pipelines.
  if (swapChainSurfaceFormat.format != previousFormat) {
    destroySwapChainPipelines();
    createGraphicsPipeline();
    createTaaPipeline();
    createOverlayPipeline();
    createOutlinePipeline();
  }
  createDepthResources();
  createTaaDescriptorSets();
  createHzbResources();
}

void VulkanEngine::createInstance() {
  constexpr vk::ApplicationInfo appInfo{.pApplicationName = "engine",
                                        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
                                        .pEngineName = "engine",
                                        .engineVersion = VK_MAKE_VERSION(1, 0, 0),
                                        .apiVersion = vk::ApiVersion14};

  std::vector<char const *> requiredLayers;
  if (enableValidationLayers) {
    requiredLayers.assign(validationLayers.begin(), validationLayers.end());
  }
  const char *missingLayer = firstMissing(requiredLayers, context.enumerateInstanceLayerProperties(),
                                          [](const vk::LayerProperties &layer) { return layer.layerName.data(); });
  if (missingLayer != nullptr) {
    throw std::runtime_error("Required layer not supported: " + std::string(missingLayer));
  }

  const std::vector<const char *> requiredExtensions = getRequiredInstanceExtensions();
  const char *missingExtension =
      firstMissing(requiredExtensions, context.enumerateInstanceExtensionProperties(),
                   [](const vk::ExtensionProperties &extension) { return extension.extensionName.data(); });
  if (missingExtension != nullptr) {
    throw std::runtime_error("Required extension not supported: " + std::string(missingExtension));
  }

  const vk::InstanceCreateInfo createInfo{.pApplicationInfo = &appInfo,
                                    .enabledLayerCount = static_cast<uint32_t>(requiredLayers.size()),
                                    .ppEnabledLayerNames = requiredLayers.data(),
                                    .enabledExtensionCount = static_cast<uint32_t>(requiredExtensions.size()),
                                    .ppEnabledExtensionNames = requiredExtensions.data()};
  instance = vk::raii::Instance(context, createInfo);
}

void VulkanEngine::setupDebugMessenger() {
  if (!enableValidationLayers) {
    return;
  }

  const vk::DebugUtilsMessageSeverityFlagsEXT severityFlags(vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning |
                                                      vk::DebugUtilsMessageSeverityFlagBitsEXT::eError);
  const vk::DebugUtilsMessageTypeFlagsEXT messageTypeFlags(vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral |
                                                     vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance |
                                                     vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation);
  const vk::DebugUtilsMessengerCreateInfoEXT createInfo{
      .messageSeverity = severityFlags, .messageType = messageTypeFlags, .pfnUserCallback = &debugCallback};
  debugMessenger = instance.createDebugUtilsMessengerEXT(createInfo);
}

void VulkanEngine::createSurface() {
  VkSurfaceKHR rawSurface;
  if (glfwCreateWindowSurface(*instance, window, nullptr, &rawSurface) != VK_SUCCESS) {
    throw std::runtime_error("failed to create window surface!");
  }
  surface = vk::raii::SurfaceKHR(instance, rawSurface);
}

std::optional<uint32_t> VulkanEngine::findRenderQueueFamily(vk::raii::PhysicalDevice const &candidateDevice) const {
  const std::vector<vk::QueueFamilyProperties> families = candidateDevice.getQueueFamilyProperties();
  for (uint32_t familyIndex = 0; familyIndex < families.size(); ++familyIndex) {
    const vk::QueueFlags flags = families[familyIndex].queueFlags;
    if ((flags & vk::QueueFlagBits::eGraphics) && (flags & vk::QueueFlagBits::eCompute) &&
        candidateDevice.getSurfaceSupportKHR(familyIndex, *surface)) {
      return familyIndex;
    }
  }
  return std::nullopt;
}

bool VulkanEngine::isDeviceSuitable(vk::raii::PhysicalDevice const &candidateDevice) {
  const vk::PhysicalDeviceProperties properties = candidateDevice.getProperties();
  const bool supportsVulkan1_3 = properties.apiVersion >= VK_API_VERSION_1_3;
  const bool supportsGraphicsAndPresent = findRenderQueueFamily(candidateDevice).has_value();

  const bool supportsAllRequiredExtensions =
      firstMissing(requiredDeviceExtension, candidateDevice.enumerateDeviceExtensionProperties(),
                   [](const vk::ExtensionProperties &extension) { return extension.extensionName.data(); }) == nullptr;

  // Everything createLogicalDevice enables.
  const auto features =
      candidateDevice.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan11Features,
                                   vk::PhysicalDeviceVulkan12Features, vk::PhysicalDeviceVulkan13Features,
                                   vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT,
                                   vk::PhysicalDeviceMeshShaderFeaturesEXT>();
  const vk::PhysicalDeviceFeatures &core = features.get<vk::PhysicalDeviceFeatures2>().features;
  const auto &vulkan11 = features.get<vk::PhysicalDeviceVulkan11Features>();
  const auto &vulkan12 = features.get<vk::PhysicalDeviceVulkan12Features>();
  const auto &vulkan13 = features.get<vk::PhysicalDeviceVulkan13Features>();
  const auto &dynamicState = features.get<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT>();
  const auto &meshShader = features.get<vk::PhysicalDeviceMeshShaderFeaturesEXT>();
  const bool supportsRequiredFeatures =
      core.samplerAnisotropy && core.shaderInt64 && core.shaderStorageImageArrayDynamicIndexing &&
      core.fillModeNonSolid && core.independentBlend && vulkan11.shaderDrawParameters &&
      vulkan12.runtimeDescriptorArray && vulkan12.descriptorBindingVariableDescriptorCount &&
      vulkan12.descriptorBindingSampledImageUpdateAfterBind && vulkan12.shaderSampledImageArrayNonUniformIndexing &&
      vulkan13.synchronization2 && vulkan13.dynamicRendering && dynamicState.extendedDynamicState &&
      meshShader.taskShader && meshShader.meshShader;

  const auto sampleCount = static_cast<vk::SampleCountFlags>(RENDER_SAMPLE_COUNT);
  const vk::PhysicalDeviceLimits &limits = properties.limits;
  const bool supportsRenderSampleCount =
      (limits.framebufferColorSampleCounts & sampleCount) && (limits.framebufferDepthSampleCounts & sampleCount);
  const auto supportsColorTarget = [&candidateDevice](vk::Format format) {
    const vk::FormatFeatureFlags required =
        vk::FormatFeatureFlagBits::eColorAttachment | vk::FormatFeatureFlagBits::eSampledImage;
    return (candidateDevice.getFormatProperties(format).optimalTilingFeatures & required) == required;
  };

  return supportsVulkan1_3 && supportsGraphicsAndPresent && supportsAllRequiredExtensions &&
         supportsRequiredFeatures && supportsRenderSampleCount && supportsColorTarget(MOTION_FORMAT) &&
         supportsColorTarget(TAA_HISTORY_FORMAT);
}

void VulkanEngine::pickPhysicalDevice() {
  std::vector<vk::raii::PhysicalDevice> physicalDevices = instance.enumeratePhysicalDevices();
  auto const suitableDevice = std::ranges::find_if(
      physicalDevices, [&](auto const &candidateDevice) { return isDeviceSuitable(candidateDevice); });
  if (suitableDevice == physicalDevices.end()) {
    throw std::runtime_error("failed to find a suitable GPU!");
  }
  physicalDevice = *suitableDevice;
}

void VulkanEngine::createLogicalDevice() {
  const std::optional<uint32_t> renderFamily = findRenderQueueFamily(physicalDevice);
  if (!renderFamily) {
    throw std::runtime_error("Could not find a queue for graphics and present -> terminating");
  }
  queueIndex = *renderFamily;

  vk::StructureChain<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan11Features,
                     vk::PhysicalDeviceVulkan12Features, vk::PhysicalDeviceVulkan13Features,
                     vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT, vk::PhysicalDeviceMeshShaderFeaturesEXT>
      featureChain = {
          {.features = {.independentBlend = true,
                        .fillModeNonSolid = true, // wireframe (T)
                        .samplerAnisotropy = true,
                        .shaderStorageImageArrayDynamicIndexing = true, // Hi-Z mip array (hzb.slang)
                        .shaderInt64 = true}},
          {.shaderDrawParameters = true}, // vk::PhysicalDeviceVulkan11Features
          {.shaderSampledImageArrayNonUniformIndexing = true,
           .descriptorBindingSampledImageUpdateAfterBind = true,
           .descriptorBindingVariableDescriptorCount = true,
           .runtimeDescriptorArray = true},                     // vk::PhysicalDeviceVulkan12Features
          {.synchronization2 = true, .dynamicRendering = true}, // vk::PhysicalDeviceVulkan13Features
          {.extendedDynamicState = true},                       // vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT
          {.taskShader = true, .meshShader = true}              // vk::PhysicalDeviceMeshShaderFeaturesEXT
  };

  const float queuePriority = 0.5f;
  const vk::DeviceQueueCreateInfo deviceQueueCreateInfo{
      .queueFamilyIndex = queueIndex, .queueCount = 1, .pQueuePriorities = &queuePriority};
  const vk::DeviceCreateInfo deviceCreateInfo{.pNext = &featureChain.get<vk::PhysicalDeviceFeatures2>(),
                                        .queueCreateInfoCount = 1,
                                        .pQueueCreateInfos = &deviceQueueCreateInfo,
                                        .enabledExtensionCount =
                                            static_cast<uint32_t>(requiredDeviceExtension.size()),
                                        .ppEnabledExtensionNames = requiredDeviceExtension.data()};

  device = vk::raii::Device(physicalDevice, deviceCreateInfo);
  queue = vk::raii::Queue(device, queueIndex, 0);
}

void VulkanEngine::createSwapChain() {
  vk::SurfaceCapabilitiesKHR surfaceCapabilities = physicalDevice.getSurfaceCapabilitiesKHR(*surface);
  swapChainExtent = chooseSwapExtent(surfaceCapabilities);
  uint32_t minImageCount = chooseSwapMinImageCount(surfaceCapabilities);

  std::vector<vk::SurfaceFormatKHR> availableFormats = physicalDevice.getSurfaceFormatsKHR(*surface);
  swapChainSurfaceFormat = chooseSwapSurfaceFormat(availableFormats);

  std::vector<vk::PresentModeKHR> availablePresentModes = physicalDevice.getSurfacePresentModesKHR(*surface);
  vk::PresentModeKHR presentMode = chooseSwapPresentMode(availablePresentModes);
  std::clog << "Present mode: " << vk::to_string(presentMode) << '\n';

  vk::SwapchainCreateInfoKHR swapChainCreateInfo{.surface = *surface,
                                                 .minImageCount = minImageCount,
                                                 .imageFormat = swapChainSurfaceFormat.format,
                                                 .imageColorSpace = swapChainSurfaceFormat.colorSpace,
                                                 .imageExtent = swapChainExtent,
                                                 .imageArrayLayers = 1,
                                                 // Transfer source only for ENGINE_SCREENSHOT: the extra usage can
                                                 // turn off framebuffer compression on some GPUs.
                                                 .imageUsage = vk::ImageUsageFlagBits::eColorAttachment |
                                                               (std::getenv("ENGINE_SCREENSHOT") != nullptr
                                                                    ? surfaceCapabilities.supportedUsageFlags &
                                                                          vk::ImageUsageFlagBits::eTransferSrc
                                                                    : vk::ImageUsageFlags{}),
                                                 .imageSharingMode = vk::SharingMode::eExclusive,
                                                 .preTransform = surfaceCapabilities.currentTransform,
                                                 .compositeAlpha = vk::CompositeAlphaFlagBitsKHR::eOpaque,
                                                 .presentMode = presentMode,
                                                 .clipped = true};

  swapChain = vk::raii::SwapchainKHR(device, swapChainCreateInfo);
  swapChainImages = swapChain.getImages();
}

void VulkanEngine::createImageViews() {
  assert(swapChainImageViews.empty());

  swapChainImageViews.reserve(swapChainImages.size());
  for (auto &image : swapChainImages) {
    swapChainImageViews.emplace_back(
        createImageView(image, swapChainSurfaceFormat.format, vk::ImageAspectFlagBits::eColor));
  }
}

void VulkanEngine::createCommandPool() {
  vk::CommandPoolCreateInfo poolInfo{.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                     .queueFamilyIndex = queueIndex};
  commandPool = vk::raii::CommandPool(device, poolInfo);
}

vk::raii::CommandBuffer VulkanEngine::beginSingleTimeCommands() {
  vk::CommandBufferAllocateInfo allocInfo{
      .commandPool = commandPool, .level = vk::CommandBufferLevel::ePrimary, .commandBufferCount = 1};
  vk::raii::CommandBuffer commandBuffer = std::move(vk::raii::CommandBuffers(device, allocInfo).front());

  vk::CommandBufferBeginInfo beginInfo{.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
  commandBuffer.begin(beginInfo);

  return commandBuffer;
}

void VulkanEngine::endSingleTimeCommands(vk::raii::CommandBuffer &&commandBuffer) {
  commandBuffer.end();

  vk::SubmitInfo submitInfo{.commandBufferCount = 1, .pCommandBuffers = &*commandBuffer};
  queue.submit(submitInfo, nullptr);
  queue.waitIdle();
}

void VulkanEngine::copyBuffer(vk::raii::Buffer &srcBuffer, vk::raii::Buffer &dstBuffer, vk::DeviceSize size) {
  vk::raii::CommandBuffer commandBuffer = beginSingleTimeCommands();
  commandBuffer.copyBuffer(*srcBuffer, *dstBuffer, vk::BufferCopy{.size = size});
  endSingleTimeCommands(std::move(commandBuffer));
}

uint32_t VulkanEngine::findMemoryType(uint32_t typeFilter, vk::MemoryPropertyFlags properties) {
  vk::PhysicalDeviceMemoryProperties memoryProperties = physicalDevice.getMemoryProperties();

  for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; i++) {
    if ((typeFilter & (1u << i)) && (memoryProperties.memoryTypes[i].propertyFlags & properties) == properties) {
      return i;
    }
  }

  throw std::runtime_error("failed to find suitable memory type!");
}

void VulkanEngine::createCommandBuffers() {
  commandBuffers.clear();
  vk::CommandBufferAllocateInfo allocInfo{.commandPool = commandPool,
                                          .level = vk::CommandBufferLevel::ePrimary,
                                          .commandBufferCount = MAX_FRAMES_IN_FLIGHT};
  commandBuffers = vk::raii::CommandBuffers(device, allocInfo);
}

void VulkanEngine::createSyncObjects() {
  assert(presentCompleteSemaphores.empty() && renderFinishedSemaphores.empty() && inFlightFences.empty());

  createRenderFinishedSemaphores();

  for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
    presentCompleteSemaphores.emplace_back(device, vk::SemaphoreCreateInfo());
    inFlightFences.emplace_back(device, vk::FenceCreateInfo{.flags = vk::FenceCreateFlagBits::eSignaled});
  }
}

void VulkanEngine::createRenderFinishedSemaphores() {
  for (size_t i = 0; i < swapChainImages.size(); i++) {
    renderFinishedSemaphores.emplace_back(device, vk::SemaphoreCreateInfo());
  }
}

uint32_t VulkanEngine::chooseSwapMinImageCount(vk::SurfaceCapabilitiesKHR const &surfaceCapabilities) {
  auto minImageCount = std::max(3u, surfaceCapabilities.minImageCount);
  if ((0 < surfaceCapabilities.maxImageCount) && (surfaceCapabilities.maxImageCount < minImageCount)) {
    minImageCount = surfaceCapabilities.maxImageCount;
  }
  return minImageCount;
}

vk::SurfaceFormatKHR VulkanEngine::chooseSwapSurfaceFormat(const std::vector<vk::SurfaceFormatKHR> &availableFormats) {
  assert(!availableFormats.empty());
  const auto srgbFormat = std::ranges::find_if(availableFormats, [](const auto &format) {
    return format.format == vk::Format::eB8G8R8A8Srgb && format.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear;
  });
  return srgbFormat != availableFormats.end() ? *srgbFormat : availableFormats[0];
}

vk::PresentModeKHR VulkanEngine::chooseSwapPresentMode(std::vector<vk::PresentModeKHR> const &availablePresentModes) {
  assert(std::ranges::any_of(availablePresentModes,
                             [](auto presentMode) { return presentMode == vk::PresentModeKHR::eFifo; }));
  // Uncapped first: mailbox (no tearing), then immediate (tears). Many Windows drivers (and Proton) offer only
  // immediate + FIFO.
  for (const vk::PresentModeKHR preferred : {vk::PresentModeKHR::eMailbox, vk::PresentModeKHR::eImmediate}) {
    if (std::ranges::find(availablePresentModes, preferred) != availablePresentModes.end()) {
      return preferred;
    }
  }
  return vk::PresentModeKHR::eFifo;
}

vk::Extent2D VulkanEngine::chooseSwapExtent(vk::SurfaceCapabilitiesKHR const &capabilities) {
  if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
    return capabilities.currentExtent;
  }
  int width = 0;
  int height = 0;
  glfwGetFramebufferSize(window, &width, &height);

  return {std::clamp(static_cast<uint32_t>(width), capabilities.minImageExtent.width,
                     capabilities.maxImageExtent.width),
          std::clamp(static_cast<uint32_t>(height), capabilities.minImageExtent.height,
                     capabilities.maxImageExtent.height)};
}

std::vector<const char *> VulkanEngine::getRequiredInstanceExtensions() {
  uint32_t glfwExtensionCount = 0;
  auto glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtensionCount);
  if (glfwExtensions == nullptr || glfwExtensionCount == 0) {
    throw std::runtime_error("failed to get required GLFW Vulkan extensions");
  }

  std::vector extensions(glfwExtensions, glfwExtensions + glfwExtensionCount);
  if (enableValidationLayers) {
    extensions.push_back(vk::EXTDebugUtilsExtensionName);
  }

  return extensions;
}

VKAPI_ATTR vk::Bool32 VKAPI_CALL
VulkanEngine::debugCallback(vk::DebugUtilsMessageSeverityFlagBitsEXT severity, vk::DebugUtilsMessageTypeFlagsEXT type,
                            const vk::DebugUtilsMessengerCallbackDataEXT *pCallbackData, void * /*userData*/) {
  if (severity == vk::DebugUtilsMessageSeverityFlagBitsEXT::eError ||
      severity == vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning) {
    std::cerr << "validation layer: type " << to_string(type) << " msg: " << pCallbackData->pMessage << std::endl;
  }

  return vk::False;
}

void VulkanEngine::createTimestampQueryPool() {
  const uint32_t validBits = physicalDevice.getQueueFamilyProperties()[queueIndex].timestampValidBits;
  if (validBits == 0u) {
    return; // P reports timings as unavailable
  }
  timestampMask = validBits >= 64u ? ~uint64_t{0} : (uint64_t{1} << validBits) - 1u;
  timestampPeriodNs = physicalDevice.getProperties().limits.timestampPeriod;
  timestampQueryPool = vk::raii::QueryPool(
      device, vk::QueryPoolCreateInfo{.queryType = vk::QueryType::eTimestamp,
                                      .queryCount = GPU_TIMESTAMP_COUNT * MAX_FRAMES_IN_FLIGHT});
}

void VulkanEngine::writeGpuTimestamp(vk::raii::CommandBuffer &commandBuffer, GpuTimestamp stamp) {
  if (gpuTimingEnabled) {
    // ALL_COMMANDS: written once every earlier command has finished, so each interval is that stage's GPU time.
    commandBuffer.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *timestampQueryPool,
                                  frameIndex * GPU_TIMESTAMP_COUNT + stamp);
  }
}

void VulkanEngine::collectGpuTimestamps() {
  if (!timestampsPending[frameIndex]) {
    return;
  }
  timestampsPending[frameIndex] = false;
  const auto [result, ticks] = timestampQueryPool.getResults<uint64_t>(
      frameIndex * GPU_TIMESTAMP_COUNT, GPU_TIMESTAMP_COUNT, GPU_TIMESTAMP_COUNT * sizeof(uint64_t),
      sizeof(uint64_t), vk::QueryResultFlagBits::e64);
  if (result != vk::Result::eSuccess) {
    return;
  }
  // Milliseconds between two timestamps; the mask handles wraparound of the valid bits.
  const auto elapsedMs = [&](uint64_t from, uint64_t to) {
    return static_cast<double>((to - from) & timestampMask) * timestampPeriodNs * 1e-6;
  };
  for (uint32_t stamp = 1; stamp < GPU_TIMESTAMP_COUNT; ++stamp) {
    gpuTimeSumsMs[stamp] += elapsedMs(ticks[stamp - 1u], ticks[stamp]);
  }
  gpuTimeSumsMs[0] += elapsedMs(ticks[TIMESTAMP_FRAME_START], ticks[GPU_TIMESTAMP_COUNT - 1u]);
  ++gpuTimeSamples;

  const auto now = std::chrono::steady_clock::now();
  if (now - gpuTimeWindowStart < std::chrono::seconds(1)) {
    return;
  }
  // One report line, built with snprintf; appends stop once it is full.
  char line[512];
  int length = 0;
  const auto append = [&](const char *format, auto... arguments) {
    if (length >= 0 && length < static_cast<int>(sizeof(line))) {
      length += std::snprintf(line + length, sizeof(line) - static_cast<size_t>(length), format, arguments...);
    }
  };
  append("GPU ms (avg of %u frames): total %.3f |", gpuTimeSamples, gpuTimeSumsMs[0] / gpuTimeSamples);
  for (uint32_t stamp = 1; stamp < GPU_TIMESTAMP_COUNT; ++stamp) {
    append(" %s %.3f", GPU_TIMESTAMP_NAMES[stamp], gpuTimeSumsMs[stamp] / gpuTimeSamples);
  }
  std::clog << line << '\n';
  if (cpuFrameSamples != 0u) {
    length = 0;
    append("CPU ms (avg of %u frames): frame %.3f (max %.3f) |", cpuFrameSamples, cpuFrameSumMs / cpuFrameSamples,
           cpuFrameMaxMs);
    for (uint32_t stage = 0; stage < CPU_TIMING_COUNT; ++stage) {
      append(" %s %.3f", CPU_TIMING_NAMES[stage], cpuTimeSumsMs[stage] / cpuFrameSamples);
    }
    std::clog << line << '\n';
  }
  cpuTimeSumsMs = {};
  cpuFrameSumMs = 0.0;
  cpuFrameMaxMs = 0.0;
  cpuFrameSamples = 0;
  gpuTimeSumsMs = {};
  gpuTimeSamples = 0;
  gpuTimeWindowStart = now;
}

void VulkanEngine::createPipelineCache() {
  std::vector<char> data;
  if (std::ifstream file(PIPELINE_CACHE_FILE, std::ios::binary | std::ios::ate); file) {
    data.resize(static_cast<size_t>(file.tellg()));
    file.seekg(0);
    file.read(data.data(), static_cast<std::streamsize>(data.size()));
  }
  if (!pipelineCacheMatchesDevice(data, physicalDevice.getProperties())) {
    data.clear();
  }
  pipelineCache = vk::raii::PipelineCache(
      device, vk::PipelineCacheCreateInfo{.initialDataSize = data.size(), .pInitialData = data.data()});
}

void VulkanEngine::savePipelineCache() {
  if (pipelineCache == nullptr) {
    return;
  }
  const std::vector<uint8_t> data = pipelineCache.getData();
  const std::string temporaryPath = std::string(PIPELINE_CACHE_FILE) + ".tmp";
  {
    std::ofstream file(temporaryPath, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!file) {
      return;
    }
  }
  std::rename(temporaryPath.c_str(), PIPELINE_CACHE_FILE);
}

std::vector<char> VulkanEngine::readFile(const std::string &filename) {
  std::ifstream file(filename, std::ios::ate | std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("failed to open file: " + filename);
  }

  const auto fileSize = file.tellg();
  if (fileSize <= 0) {
    throw std::runtime_error("file is empty or could not be sized: " + filename);
  }
  std::vector<char> buffer(static_cast<size_t>(fileSize));
  file.seekg(0, std::ios::beg);
  if (!file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()))) {
    throw std::runtime_error("failed to read file: " + filename);
  }
  return buffer;
}

void Renderer::run() {
  VulkanEngine app;
  app.run();
}
