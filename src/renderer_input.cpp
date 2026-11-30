// VulkanEngine: window, GLFW input callbacks and environment test hooks.
#include "vulkan_engine.hpp"

void VulkanEngine::initWindow() {
  if (glfwInit() != GLFW_TRUE) {
    throw std::runtime_error("failed to initialize GLFW");
  }

  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

  window = glfwCreateWindow(WIDTH, HEIGHT, "Vulkan", nullptr, nullptr);
  if (window == nullptr) {
    glfwTerminate();
    throw std::runtime_error("failed to create GLFW window");
  }
  glfwSetWindowUserPointer(window, this);
  glfwSetFramebufferSizeCallback(window, framebufferResizeCallback);
  glfwSetKeyCallback(window, keyCallback);
  glfwSetMouseButtonCallback(window, mouseButtonCallback);
  glfwSetScrollCallback(window, scrollCallback);
  glfwSetCursorPosCallback(window, cursorPosCallback);
  glfwSetCharCallback(window, charCallback);
  camera.initialize(window);
  // Starts windowed; F11 toggles fullscreen.
}

void VulkanEngine::setFullscreen(bool enable) {
  if (enable == fullscreen) {
    return;
  }
  if (enable) {
    GLFWmonitor *monitor = glfwGetPrimaryMonitor();
    if (monitor == nullptr) {
      return;
    }
    glfwGetWindowPos(window, &windowedRect[0], &windowedRect[1]);
    glfwGetWindowSize(window, &windowedRect[2], &windowedRect[3]);
    const GLFWvidmode *mode = glfwGetVideoMode(monitor);
    glfwSetWindowMonitor(window, monitor, 0, 0, mode->width, mode->height, mode->refreshRate);
  } else {
    glfwSetWindowMonitor(window, nullptr, windowedRect[0], windowedRect[1], windowedRect[2], windowedRect[3],
                         GLFW_DONT_CARE);
  }
  fullscreen = enable;
  framebufferResized = true; // recreate the swapchain at the new size
}

void VulkanEngine::framebufferResizeCallback(GLFWwindow *window, int /*width*/, int /*height*/) {
  auto app = reinterpret_cast<VulkanEngine *>(glfwGetWindowUserPointer(window));
  app->framebufferResized = true;
}

const char *VulkanEngine::terrainViewName(TerrainView view) {
  switch (view) {
  case TerrainView::LodOnly:
    return "LOD ONLY";
  case TerrainView::RealOnly:
    return "REAL ONLY";
  case TerrainView::Debug:
    return "DEBUG";
  default:
    return "LOD + REAL";
  }
}

void VulkanEngine::mouseButtonCallback(GLFWwindow *window, int button, int action, int mods) {
  auto app = reinterpret_cast<VulkanEngine *>(glfwGetWindowUserPointer(window));
  if (!app->worldStarted) {
    return; // world screen: keyboard only
  }
  if (app->screen) {
    const int screenButton = button == GLFW_MOUSE_BUTTON_LEFT    ? 0
                             : button == GLFW_MOUSE_BUTTON_RIGHT ? 1
                             : button == GLFW_MOUSE_BUTTON_MIDDLE ? 2
                                                                  : -1;
    if (action == GLFW_PRESS) {
      app->screen->mousePress(screenButton, (mods & GLFW_MOD_SHIFT) != 0, glfwGetTime());
    } else if (action == GLFW_RELEASE) {
      app->screen->mouseRelease(screenButton);
    }
    return;
  }
  if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS) {
    app->breakClickPending = true; // a click shorter than a frame still breaks
  }
  if (button == GLFW_MOUSE_BUTTON_RIGHT && action == GLFW_PRESS) {
    app->placeClickPending = true;
  }
  if (button == GLFW_MOUSE_BUTTON_MIDDLE && action == GLFW_PRESS) {
    app->pickClickPending = true;
  }
}

const char *VulkanEngine::gameModeName(Player::GameMode mode) {
  switch (mode) {
  case Player::GameMode::Creative:
    return "Creative Mode";
  case Player::GameMode::Adventure:
    return "Adventure Mode";
  case Player::GameMode::Spectator:
    return "Spectator Mode";
  default:
    return "Survival Mode";
  }
}

void VulkanEngine::scrollCallback(GLFWwindow *window, double /*xOffset*/, double yOffset) {
  auto app = reinterpret_cast<VulkanEngine *>(glfwGetWindowUserPointer(window));
  if (!app->worldStarted) {
    return; // world screen: keyboard only
  }
  if (app->screen) {
    app->screen->scroll(yOffset);
    return;
  }
  const int steps = yOffset > 0.0 ? 1 : (yOffset < 0.0 ? -1 : 0);
  if (steps == 0) {
    return;
  }
  if (app->player.gameMode() == Player::GameMode::Spectator) {
    app->player.scrollSpectatorSpeed(steps);
    return;
  }
  constexpr int slots = inv::kHotbarSlots;
  app->inventory.selected = ((app->inventory.selected - steps) % slots + slots) % slots;
}

bool VulkanEngine::handleDebugCombo(int key, int action) {
  if (key == GLFW_KEY_F3) {
    if (action == GLFW_PRESS) {
      f3Held = true;
    } else if (action == GLFW_RELEASE) {
      f3Held = false;
      if (gameModeSwitcherOpen) {
        gameModeSwitcherOpen = false;
        closeInventory(); // its layout depends on the game mode
        player.setGameMode(gameModeSelection);
        std::clog << "Game mode: " << gameModeName(gameModeSelection) << '\n';
      }
    }
    return true;
  }
  if (!f3Held || action != GLFW_PRESS) {
    return false;
  }
  if (key == GLFW_KEY_F4) {
    if (!gameModeSwitcherOpen) {
      // Minecraft starts on the previous game mode (creative <-> survival on a fresh world).
      gameModeSwitcherOpen = true;
      gameModeSelection = player.previousGameMode() != player.gameMode() ? player.previousGameMode()
                          : player.gameMode() == Player::GameMode::Creative ? Player::GameMode::Survival
                                                                            : Player::GameMode::Creative;
    } else {
      gameModeSelection =
          static_cast<Player::GameMode>((static_cast<int>(gameModeSelection) + 1) % Player::kGameModeCount);
    }
    return true;
  }
  return false;
}

void VulkanEngine::openInventory() {
  screen.emplace(inventory, player.gameMode() == Player::GameMode::Creative, creativeCatalog, &savedHotbars,
                 [this](const ItemStack &stack) { dropItem(stack); });
  camera.setCaptured(window, true); // reset mouse-look state before releasing
  camera.setCaptured(window, false);
  double x = 0.0;
  double y = 0.0;
  glfwGetCursorPos(window, &x, &y);
  const glm::dvec2 gui = cursorToGui(x, y);
  screen->mouseMove(gui.x, gui.y);
}

void VulkanEngine::closeInventory() {
  if (!screen) {
    return;
  }
  screen->close();
  screen.reset();
  camera.setCaptured(window, true);
}

glm::dvec2 VulkanEngine::cursorToGui(double x, double y) const {
  int windowWidth = 0;
  int windowHeight = 0;
  glfwGetWindowSize(window, &windowWidth, &windowHeight);
  const double toFramebufferX = windowWidth > 0 ? swapChainExtent.width / static_cast<double>(windowWidth) : 1.0;
  const double toFramebufferY = windowHeight > 0 ? swapChainExtent.height / static_cast<double>(windowHeight) : 1.0;
  const double scale = gui::guiScale(static_cast<int>(swapChainExtent.height));
  return {x * toFramebufferX / scale, y * toFramebufferY / scale};
}

void VulkanEngine::cursorPosCallback(GLFWwindow *window, double x, double y) {
  auto app = reinterpret_cast<VulkanEngine *>(glfwGetWindowUserPointer(window));
  if (!app->worldStarted) {
    return; // world screen: keyboard only
  }
  if (app->screen && !app->cursorPinned) {
    const glm::dvec2 gui = app->cursorToGui(x, y);
    app->screen->mouseMove(gui.x, gui.y);
  }
}

void VulkanEngine::charCallback(GLFWwindow *window, unsigned codepoint) {
  auto app = reinterpret_cast<VulkanEngine *>(glfwGetWindowUserPointer(window));
  if (!app->worldStarted) {
    if (app->worldMenu) {
      app->worldMenu->character(codepoint);
    }
    return;
  }
  if (app->screen) {
    app->screen->character(codepoint);
  }
}

void VulkanEngine::handleScreenKey(int key, int action, int mods) {
  if (action != GLFW_PRESS && action != GLFW_REPEAT) {
    return;
  }
  if (key == GLFW_KEY_ESCAPE || (key == GLFW_KEY_E && action == GLFW_PRESS && !screen->typing())) {
    closeInventory();
    return;
  }
  if (key == GLFW_KEY_BACKSPACE) {
    screen->backspace();
    return;
  }
  if (screen->typing() || action != GLFW_PRESS) {
    return;
  }
  if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9) {
    screen->hotbarKey(key - GLFW_KEY_1);
  } else if (key == GLFW_KEY_F) {
    screen->offhandKey();
  } else if (key == GLFW_KEY_Q) {
    screen->dropKey((mods & GLFW_MOD_CONTROL) != 0);
  }
}

bool VulkanEngine::handleSavedHotbarKey(int key, int action) {
  if (action != GLFW_PRESS || key < GLFW_KEY_1 || key > GLFW_KEY_9 ||
      player.gameMode() != Player::GameMode::Creative || (screen && screen->typing())) {
    return false;
  }
  const bool save = glfwGetKey(window, GLFW_KEY_C) == GLFW_PRESS;
  const bool load = glfwGetKey(window, GLFW_KEY_X) == GLFW_PRESS;
  if (save == load) {
    return false;
  }
  auto &row = savedHotbars[static_cast<size_t>(key - GLFW_KEY_1)];
  if (save) {
    std::copy_n(inventory.items.begin(), inv::kHotbarSlots, row.begin());
    std::clog << "Saved hotbar " << (key - GLFW_KEY_1 + 1) << '\n';
  } else {
    std::copy(row.begin(), row.end(), inventory.items.begin());
  }
  if (screen && screen->selectedTab() == gui::InventoryScreen::kSavedHotbars) {
    screen->selectTab(gui::InventoryScreen::kSavedHotbars); // refresh the rows
  }
  return true;
}

void VulkanEngine::keyCallback(GLFWwindow *window, int key, int /*scancode*/, int action, int mods) {
  auto app = reinterpret_cast<VulkanEngine *>(glfwGetWindowUserPointer(window));
  if (!app->worldStarted) {
    if (app->worldMenu && (action == GLFW_PRESS || action == GLFW_REPEAT)) {
      app->worldMenu->key(key);
    }
    return;
  }
  if (app->handleDebugCombo(key, action)) {
    return;
  }
  if (app->handleSavedHotbarKey(key, action)) {
    return;
  }
  if (app->screen) {
    app->handleScreenKey(key, action, mods);
    return;
  }
  if (key == GLFW_KEY_E && action == GLFW_PRESS && app->player.gameMode() != Player::GameMode::Spectator &&
      !app->gameModeSwitcherOpen) {
    app->openInventory();
    return;
  }
  app->camera.handleKey(window, key, action);
  app->player.handleKey(key, action);
  if (action != GLFW_PRESS) {
    return;
  }

  if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9) {
    app->inventory.selected = key - GLFW_KEY_1;
  }
  if (key == GLFW_KEY_F11) {
    app->setFullscreen(!app->fullscreen);
  }
  if (key == GLFW_KEY_Q && app->player.gameMode() != Player::GameMode::Spectator) {
    app->dropSelected((mods & GLFW_MOD_CONTROL) != 0);
  }
  if (key == GLFW_KEY_F && app->player.gameMode() != Player::GameMode::Spectator) {
    std::swap(app->inventory.selectedStack(), app->inventory.offhand()); // vanilla swap-offhand
  }
  if (key == GLFW_KEY_L) {
    app->fpsLimitEnabled = !app->fpsLimitEnabled;
    std::clog << "FPS limit " << (app->fpsLimitEnabled ? "enabled" : "disabled") << '\n';
  }
  if (key == GLFW_KEY_R) {
    app->hzbOcclusionEnabled = !app->hzbOcclusionEnabled;
    std::clog << "Hi-Z occlusion culling " << (app->hzbOcclusionEnabled ? "enabled" : "disabled") << '\n';
  }
  if (key == GLFW_KEY_T) {
    app->wireframeEnabled = !app->wireframeEnabled;
    std::clog << "Wireframe " << (app->wireframeEnabled ? "enabled" : "disabled") << '\n';
  }
  if (key == GLFW_KEY_H) {
    app->contourEnabled = !app->contourEnabled;
    std::clog << "Elevation view " << (app->contourEnabled ? "enabled" : "disabled") << '\n';
  }
  if (key == GLFW_KEY_X) {
    app->terrainView = static_cast<TerrainView>((static_cast<int>(app->terrainView) + 1) % 4);
    std::clog << "Terrain view: " << terrainViewName(app->terrainView) << '\n';
  }
  if (key == GLFW_KEY_V) {
    app->smoothTerrain = !app->smoothTerrain;
    std::clog << "Near terrain: " << (app->smoothTerrain ? "smooth (Surface Nets)" : "blocks (greedy mesh)") << '\n';
  }
  if (key == GLFW_KEY_P) {
    if (app->timestampMask == 0u) {
      std::clog << "GPU timings unavailable: this queue has no timestamps\n";
    } else {
      app->gpuTimingEnabled = !app->gpuTimingEnabled;
      app->gpuTimeSumsMs = {};
      app->gpuTimeSamples = 0;
      app->gpuTimeWindowStart = std::chrono::steady_clock::now();
      std::clog << "GPU timings " << (app->gpuTimingEnabled ? "enabled (printed every second)" : "disabled")
                << '\n';
    }
  }
  if (key == GLFW_KEY_G) {
    app->lodFreezeRequested = !app->lodFreezeRequested;
    std::clog << "LOD / chunk updates " << (app->lodFreezeRequested ? "frozen" : "unfrozen") << '\n';
  }
}

std::optional<save::WorldInfo> VulkanEngine::environmentWorldInfo() {
  save::WorldInfo info;
  if (const char *env = std::getenv("ENGINE_WORLD_TYPE"); env != nullptr) {
    if (const auto type = worldgen::typeFromName(env)) {
      info.type = static_cast<uint8_t>(*type);
    } else {
      std::cerr << "Unknown ENGINE_WORLD_TYPE " << env << ", using default\n";
    }
  }
  const char *seed = std::getenv("ENGINE_SEED");
  info.seed = seed != nullptr && seed[0] != '\0' ? mcseed::seedFromText(seed) : worldselect::randomSeed();
  info.seeded = 1;
  return info;
}

void VulkanEngine::applyStartupEnvironment() {
  // ENGINE_SCREENSHOT=path[,seconds] saves the presented image as a PNG once `seconds` (default 8) have passed,
  // then quits (testing without desktop captures).
  if (const char *env = std::getenv("ENGINE_SCREENSHOT"); env != nullptr && env[0] != '\0') {
    const std::string_view value = env;
    const size_t comma = value.rfind(',');
    screenshotPath = std::string(value.substr(0, comma));
    if (comma != std::string_view::npos) {
      screenshotSeconds = std::atof(env + comma + 1);
    }
  }
}

void VulkanEngine::applyTestEnvironment() {
  // ENGINE_GAMEMODE=creative|survival|adventure|spectator; ENGINE_SWITCHER=1 shows the F3+F4 switcher (testing).
  if (const char *env = std::getenv("ENGINE_GAMEMODE"); env != nullptr) {
    static constexpr std::array<std::string_view, Player::kGameModeCount> names{"creative", "survival", "adventure",
                                                                               "spectator"};
    for (size_t i = 0; i < names.size(); ++i) {
      if (names[i] == env) {
        player.setGameMode(static_cast<Player::GameMode>(i));
      }
    }
  }
  if (const char *env = std::getenv("ENGINE_SWITCHER"); env != nullptr && env[0] == '1') {
    gameModeSwitcherOpen = true;
    gameModeSelection = Player::GameMode::Survival;
  }
  // ENGINE_FILL=1 fills the inventory with every creative block in varied counts (testing).
  if (const char *env = std::getenv("ENGINE_FILL"); env != nullptr && env[0] == '1' && !creativeCatalog.empty()) {
    for (int i = 0; i < inv::kMainSlots; ++i) {
      inventory.items[static_cast<size_t>(i)] = ItemStack{
          .block = creativeCatalog[static_cast<size_t>(i) % creativeCatalog.size()].block,
          .count = static_cast<uint16_t>((i * 7) % 64 + 1)};
    }
    inventory.offhand() = ItemStack{.block = creativeCatalog.front().block, .count = 12};
  }
  // ENGINE_DROPS=n drops n stacks of the creative blocks a few blocks ahead of the spawn (testing item entities).
  if (const char *env = std::getenv("ENGINE_DROPS"); env != nullptr && !creativeCatalog.empty()) {
    const int count = std::max(std::atoi(env), 0);
    const glm::dvec3 feet = player.feetPosition();
    const glm::dvec3 ahead = glm::normalize(glm::dvec3(camera.front().x, 0.0, camera.front().z));
    for (int i = 0; i < count; ++i) {
      const double angle = i * 2.399963;
      const glm::dvec3 spot = feet + ahead * 4.0 + glm::dvec3(std::cos(angle), 0.0, std::sin(angle)) * (0.4 + 0.15 * std::sqrt(i));
      const uint16_t block = creativeCatalog[static_cast<size_t>(i) % creativeCatalog.size()].block;
      items.spawn(spot + glm::dvec3(0.0, 2.0, 0.0), glm::dvec3(0.0, 2.0, 0.0), randomSpin(static_cast<uint32_t>(i + 1)),
                  itemDensity(block), ItemStack{.block = block, .count = static_cast<uint16_t>(1 + (i * 13) % 64)},
                  ItemEntityWorld::kThrowPickupDelay, static_cast<uint32_t>(i + 1));
    }
  }
  // ENGINE_FILL_BOX="x0,y0,z0,x1,y1,z1,block[;...]" fills boxes (block name, or "air") once their columns load (testing
  // saves and distant edits).
  if (const char *env = std::getenv("ENGINE_FILL_BOX"); env != nullptr) {
    std::string_view rest = env;
    while (!rest.empty()) {
      const size_t end = rest.find(';');
      const std::string spec(rest.substr(0, end));
      rest = end == std::string_view::npos ? std::string_view{} : rest.substr(end + 1);
      PendingFill fill;
      char name[64] = {};
      if (std::sscanf(spec.c_str(), "%d,%d,%d,%d,%d,%d,%63s", &fill.min[0], &fill.min[1], &fill.min[2], &fill.max[0],
                      &fill.max[1], &fill.max[2], name) == 7) {
        fill.id = std::string_view(name) == "air" ? cpuworld::kAir : static_cast<uint16_t>(blockRegistry.idOf(name));
        pendingFills.push_back(fill);
      }
    }
  }
  // ENGINE_SCREEN=inventory[:tab] opens the inventory screen (creative tab index 0-13); ENGINE_CURSOR=x,y pins the
  // cursor there in GUI pixels (testing).
  if (const char *env = std::getenv("ENGINE_SCREEN"); env != nullptr && env[0] != '\0') {
    openInventory();
    if (const char *colon = std::strchr(env, ':'); colon != nullptr) {
      screen->selectTab(std::atoi(colon + 1));
    }
  }
  if (const char *env = std::getenv("ENGINE_CURSOR"); env != nullptr) {
    double x = 0.0;
    double y = 0.0;
    if (std::sscanf(env, "%lf,%lf", &x, &y) == 2) {
      cursorPinned = true;
      if (screen) {
        screen->mouseMove(x, y);
      }
    }
  }
  // ENGINE_GPU_TIMING=1 starts with the timings on (same as pressing P).
  if (const char *env = std::getenv("ENGINE_GPU_TIMING"); env != nullptr && env[0] == '1') {
    gpuTimingEnabled = true;
    gpuTimeWindowStart = std::chrono::steady_clock::now();
  }
}

void VulkanEngine::applyDebugEnvironment() {
  if (const char *env = std::getenv("ENGINE_LOOK"); env != nullptr) {
    float yaw = -90.0f;
    float pitch = -20.0f;
    std::sscanf(env, "%f,%f", &yaw, &pitch);
    camera.setLook(yaw, pitch);
  }
  if (const char *env = std::getenv("ENGINE_FORCE_LOD"); env != nullptr) {
    gForcedMinLod = static_cast<uint32_t>(std::atoi(env));
  }
  if (const char *env = std::getenv("ENGINE_VIEW"); env != nullptr) {
    terrainView = static_cast<TerrainView>(std::atoi(env) % 4);
  }
  if (const char *env = std::getenv("ENGINE_CONTOUR"); env != nullptr && env[0] == '1') {
    contourEnabled = true;
  }
  if (const char *env = std::getenv("ENGINE_SMOOTH"); env != nullptr && env[0] == '1') {
    smoothTerrain = true;
  }
}
