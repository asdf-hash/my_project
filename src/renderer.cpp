// VulkanEngine: Vulkan instance, device, swapchain and frame-loop lifetime.
#include "vulkan_engine.hpp"

void VulkanEngine::run() {
  initWindow();
  initVulkan();
  // ENGINE_WORLD or a scripted test run opens that world directly; otherwise (or with ENGINE_MENU=1, testing) the
  // world screen picks one.
  const char *forceMenu = std::getenv("ENGINE_MENU");
  if ((forceMenu == nullptr || forceMenu[0] != '1') &&
      (std::getenv("ENGINE_WORLD") != nullptr || std::getenv("ENGINE_SPAWN") != nullptr ||
       std::getenv("ENGINE_SCREENSHOT") != nullptr)) {
    const char *name = std::getenv("ENGINE_WORLD");
    startWorld(worldselect::Choice{.name = name != nullptr && name[0] != '\0' ? name : "world",
                                   .create = environmentWorldInfo()});
  } else {
    worldMenu.emplace();
  }
  mainLoop();
  saveWorld();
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
  createChunkComputeLayout();
  createCommandPool();
  createDepthResources();
  createTextureImages();
  createTextureImageViews();
  createTextureSampler();
  createTaaSampler();
  createBlockFaceBuffer();
  createUniformBuffers();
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
  constexpr auto frameDuration =
      std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / 144.0));
  auto nextFrame = Clock::now();

  while (!glfwWindowShouldClose(window)) {
    if (gpuTimingEnabled) {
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
    glfwPollEvents();
    markCpuStage(CPU_POLL);
    if (worldMenu && worldMenu->choice()) {
      const worldselect::Choice choice = *worldMenu->choice();
      device.waitIdle();
      startWorld(choice);
    }
    drawFrame();
    ++fpsWindowFrames;
    const auto fpsNow = std::chrono::steady_clock::now();
    const float fpsWindowSeconds = std::chrono::duration<float>(fpsNow - fpsWindowStart).count();
    if (fpsWindowSeconds >= 0.5f) {
      displayedFps = static_cast<float>(fpsWindowFrames) / fpsWindowSeconds;
      fpsWindowFrames = 0;
      fpsWindowStart = fpsNow;
    }
    if (fpsLimitEnabled) {
      nextFrame += frameDuration;
      std::this_thread::sleep_until(nextFrame);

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

  auto layerProperties = context.enumerateInstanceLayerProperties();
  auto unsupportedLayerIt = std::ranges::find_if(requiredLayers, [&layerProperties](auto const &requiredLayer) {
    return std::ranges::none_of(layerProperties, [requiredLayer](auto const &layerProperty) {
      return strcmp(layerProperty.layerName, requiredLayer) == 0;
    });
  });
  if (unsupportedLayerIt != requiredLayers.end()) {
    throw std::runtime_error("Required layer not supported: " + std::string(*unsupportedLayerIt));
  }

  auto requiredExtensions = getRequiredInstanceExtensions();

  auto extensionProperties = context.enumerateInstanceExtensionProperties();
  auto unsupportedPropertyIt =
      std::ranges::find_if(requiredExtensions, [&extensionProperties](auto const &requiredExtension) {
        return std::ranges::none_of(extensionProperties, [requiredExtension](auto const &extensionProperty) {
          return strcmp(extensionProperty.extensionName, requiredExtension) == 0;
        });
      });
  if (unsupportedPropertyIt != requiredExtensions.end()) {
    throw std::runtime_error("Required extension not supported: " + std::string(*unsupportedPropertyIt));
  }

  vk::InstanceCreateInfo createInfo{.pApplicationInfo = &appInfo,
                                    .enabledLayerCount = static_cast<uint32_t>(requiredLayers.size()),
                                    .ppEnabledLayerNames = requiredLayers.data(),
                                    .enabledExtensionCount = static_cast<uint32_t>(requiredExtensions.size()),
                                    .ppEnabledExtensionNames = requiredExtensions.data()};
  instance = vk::raii::Instance(context, createInfo);
}

void VulkanEngine::setupDebugMessenger() {
  if (!enableValidationLayers)
    return;

  vk::DebugUtilsMessageSeverityFlagsEXT severityFlags(vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning |
                                                      vk::DebugUtilsMessageSeverityFlagBitsEXT::eError);
  vk::DebugUtilsMessageTypeFlagsEXT messageTypeFlags(vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral |
                                                     vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance |
                                                     vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation);
  vk::DebugUtilsMessengerCreateInfoEXT debugUtilsMessengerCreateInfoEXT{
      .messageSeverity = severityFlags, .messageType = messageTypeFlags, .pfnUserCallback = &debugCallback};
  debugMessenger = instance.createDebugUtilsMessengerEXT(debugUtilsMessengerCreateInfoEXT);
}

void VulkanEngine::createSurface() {
  VkSurfaceKHR rawSurface;
  if (glfwCreateWindowSurface(*instance, window, nullptr, &rawSurface) != 0) {
    throw std::runtime_error("failed to create window surface!");
  }
  surface = vk::raii::SurfaceKHR(instance, rawSurface);
}

bool VulkanEngine::isDeviceSuitable(vk::raii::PhysicalDevice const &candidateDevice) {
  bool supportsVulkan1_3 = candidateDevice.getProperties().apiVersion >= VK_API_VERSION_1_3;

  auto queueFamilies = candidateDevice.getQueueFamilyProperties();
  uint32_t familyIndex = 0;
  bool supportsGraphicsAndPresent = std::ranges::any_of(
      queueFamilies, [&candidateDevice, &surface = this->surface, &familyIndex](auto const &family) {
        bool const suitable = (family.queueFlags & vk::QueueFlagBits::eGraphics) &&
                              (family.queueFlags & vk::QueueFlagBits::eCompute) &&
                              candidateDevice.getSurfaceSupportKHR(familyIndex, *surface);
        familyIndex++;
        return suitable;
      });

  auto availableDeviceExtensions = candidateDevice.enumerateDeviceExtensionProperties();
  bool supportsAllRequiredExtensions =
      std::ranges::all_of(requiredDeviceExtension, [&availableDeviceExtensions](auto const &requiredDeviceExtension) {
        return std::ranges::any_of(
            availableDeviceExtensions, [requiredDeviceExtension](auto const &availableDeviceExtension) {
              return strcmp(availableDeviceExtension.extensionName, requiredDeviceExtension) == 0;
            });
      });

  auto features =
      candidateDevice.template getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan11Features,
                                           vk::PhysicalDeviceVulkan12Features, vk::PhysicalDeviceVulkan13Features,
                                           vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT,
                                           vk::PhysicalDeviceMeshShaderFeaturesEXT>();
  bool supportsRequiredFeatures =
      features.template get<vk::PhysicalDeviceFeatures2>().features.samplerAnisotropy &&
      features.template get<vk::PhysicalDeviceFeatures2>().features.shaderInt64 &&
      features.template get<vk::PhysicalDeviceFeatures2>().features.shaderStorageImageArrayDynamicIndexing &&
      features.template get<vk::PhysicalDeviceFeatures2>().features.fillModeNonSolid &&
      features.template get<vk::PhysicalDeviceFeatures2>().features.independentBlend &&
      features.template get<vk::PhysicalDeviceVulkan11Features>().shaderDrawParameters &&
      features.template get<vk::PhysicalDeviceVulkan12Features>().runtimeDescriptorArray &&
      features.template get<vk::PhysicalDeviceVulkan12Features>().descriptorBindingVariableDescriptorCount &&
      features.template get<vk::PhysicalDeviceVulkan12Features>().descriptorBindingSampledImageUpdateAfterBind &&
      features.template get<vk::PhysicalDeviceVulkan12Features>().shaderSampledImageArrayNonUniformIndexing &&
      features.template get<vk::PhysicalDeviceVulkan13Features>().dynamicRendering &&
      features.template get<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT>().extendedDynamicState &&
      features.template get<vk::PhysicalDeviceMeshShaderFeaturesEXT>().meshShader;
  const auto sampleCount = static_cast<vk::SampleCountFlags>(RENDER_SAMPLE_COUNT);
  const auto &limits = candidateDevice.getProperties().limits;
  const bool supportsRenderSampleCount =
      (limits.framebufferColorSampleCounts & sampleCount) && (limits.framebufferDepthSampleCounts & sampleCount);
  const auto motionFeatures = candidateDevice.getFormatProperties(MOTION_FORMAT).optimalTilingFeatures;
  const auto requiredMotionFeatures =
      vk::FormatFeatureFlagBits::eColorAttachment | vk::FormatFeatureFlagBits::eSampledImage;
  const bool supportsMotionFormat = (motionFeatures & requiredMotionFeatures) == requiredMotionFeatures;
  const auto historyFeatures = candidateDevice.getFormatProperties(TAA_HISTORY_FORMAT).optimalTilingFeatures;
  const auto requiredHistoryFeatures =
      vk::FormatFeatureFlagBits::eColorAttachment | vk::FormatFeatureFlagBits::eSampledImage;
  const bool supportsHistoryFormat = (historyFeatures & requiredHistoryFeatures) == requiredHistoryFeatures;

  return supportsVulkan1_3 && supportsGraphicsAndPresent && supportsAllRequiredExtensions &&
         supportsRequiredFeatures && supportsRenderSampleCount && supportsMotionFormat && supportsHistoryFormat;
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
  std::vector<vk::QueueFamilyProperties> queueFamilyProperties = physicalDevice.getQueueFamilyProperties();

  for (uint32_t familyIndex = 0; familyIndex < queueFamilyProperties.size(); familyIndex++) {
    if ((queueFamilyProperties[familyIndex].queueFlags & vk::QueueFlagBits::eGraphics) &&
        (queueFamilyProperties[familyIndex].queueFlags & vk::QueueFlagBits::eCompute) &&
        physicalDevice.getSurfaceSupportKHR(familyIndex, *surface)) {
      queueIndex = familyIndex;
      break;
    }
  }
  if (queueIndex == ~0u) {
    throw std::runtime_error("Could not find a queue for graphics and present -> terminating");
  }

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

  float queuePriority = 0.5f;
  vk::DeviceQueueCreateInfo deviceQueueCreateInfo{
      .queueFamilyIndex = queueIndex, .queueCount = 1, .pQueuePriorities = &queuePriority};
  vk::DeviceCreateInfo deviceCreateInfo{.pNext = &featureChain.get<vk::PhysicalDeviceFeatures2>(),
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
  int width, height;
  glfwGetFramebufferSize(window, &width, &height);

  return {std::clamp<uint32_t>(width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width),
          std::clamp<uint32_t>(height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height)};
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

VKAPI_ATTR vk::Bool32 VKAPI_CALL VulkanEngine::debugCallback(vk::DebugUtilsMessageSeverityFlagBitsEXT severity,
                                                      vk::DebugUtilsMessageTypeFlagsEXT type,
                                                      const vk::DebugUtilsMessengerCallbackDataEXT *pCallbackData,
                                                      void *) {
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
  char line[512];
  int length = std::snprintf(line, sizeof(line), "GPU ms (avg of %u frames): total %.3f |", gpuTimeSamples,
                             gpuTimeSumsMs[0] / gpuTimeSamples);
  for (uint32_t stamp = 1; stamp < GPU_TIMESTAMP_COUNT && length > 0 && length < static_cast<int>(sizeof(line));
       ++stamp) {
    length += std::snprintf(line + length, sizeof(line) - static_cast<size_t>(length), " %s %.3f",
                            GPU_TIMESTAMP_NAMES[stamp], gpuTimeSumsMs[stamp] / gpuTimeSamples);
  }
  std::clog << line << '\n';
  if (cpuFrameSamples != 0u) {
    length = std::snprintf(line, sizeof(line), "CPU ms (avg of %u frames): frame %.3f (max %.3f) |", cpuFrameSamples,
                           cpuFrameSumMs / cpuFrameSamples, cpuFrameMaxMs);
    for (uint32_t stage = 0; stage < CPU_TIMING_COUNT && length > 0 && length < static_cast<int>(sizeof(line));
         ++stage) {
      length += std::snprintf(line + length, sizeof(line) - static_cast<size_t>(length), " %s %.3f",
                              CPU_TIMING_NAMES[stage], cpuTimeSumsMs[stage] / cpuFrameSamples);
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
  // Header version one: length, version, vendor ID, device ID, cache UUID. Data from another GPU or driver is
  // dropped here (drivers must ignore it too, but some have not).
  const vk::PhysicalDeviceProperties properties = physicalDevice.getProperties();
  const auto readU32 = [&](size_t offset) {
    uint32_t value;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    return value;
  };
  constexpr size_t headerSize = 16u + VK_UUID_SIZE;
  if (data.size() < headerSize || readU32(4) != static_cast<uint32_t>(vk::PipelineCacheHeaderVersion::eOne) ||
      readU32(8) != properties.vendorID || readU32(12) != properties.deviceID ||
      std::memcmp(data.data() + 16, properties.pipelineCacheUUID.data(), VK_UUID_SIZE) != 0) {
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
