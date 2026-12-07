// VulkanEngine: window, GLFW input callbacks and environment test hooks.
#include "vulkan_engine.hpp"

#include "game.hpp"

namespace {

constexpr int kTerrainViewCount = static_cast<int>(TerrainView::Debug) + 1; // Debug is the last view

/** The engine registered as `window`'s user pointer in initWindow. */
VulkanEngine *engineOf(GLFWwindow *window) { return static_cast<VulkanEngine *>(glfwGetWindowUserPointer(window)); }

/** Flip `flag` and log its new state as "<name> enabled|disabled". */
void toggle(bool &flag, const char *name) {
  flag = !flag;
  std::clog << name << ' ' << (flag ? "enabled" : "disabled") << '\n';
}

} // namespace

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
  VulkanEngine *app = engineOf(window);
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
  VulkanEngine *app = engineOf(window);
  if (app->game) { // the world screen is keyboard only
    app->game->mouseButton(button, action, mods);
  }
}

void VulkanEngine::scrollCallback(GLFWwindow *window, double /*xOffset*/, double yOffset) {
  VulkanEngine *app = engineOf(window);
  if (app->game) {
    app->game->scroll(yOffset);
  }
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
  VulkanEngine *app = engineOf(window);
  if (app->game) {
    app->game->cursorMoved(x, y);
  }
}

void VulkanEngine::charCallback(GLFWwindow *window, unsigned codepoint) {
  VulkanEngine *app = engineOf(window);
  if (!app->worldStarted) {
    if (app->worldMenu) {
      app->worldMenu->character(codepoint);
    }
    return;
  }
  app->game->character(codepoint);
}

void VulkanEngine::keyCallback(GLFWwindow *window, int key, int /*scancode*/, int action, int mods) {
  VulkanEngine *app = engineOf(window);
  if (!app->worldStarted) {
    if (app->worldMenu && (action == GLFW_PRESS || action == GLFW_REPEAT)) {
      app->worldMenu->key(key);
    }
    return;
  }
  if (app->game->key(key, action, mods)) {
    return;
  }
  switch (key) {
  case GLFW_KEY_F11:
    app->setFullscreen(!app->fullscreen);
    break;
  case GLFW_KEY_L:
    toggle(app->fpsLimitEnabled, "FPS limit");
    break;
  case GLFW_KEY_R:
    toggle(app->hzbOcclusionEnabled, "Hi-Z occlusion culling");
    break;
  case GLFW_KEY_T:
    toggle(app->wireframeEnabled, "Wireframe");
    break;
  case GLFW_KEY_H:
    toggle(app->contourEnabled, "Elevation view");
    break;
  case GLFW_KEY_X:
    app->terrainView = static_cast<TerrainView>((static_cast<int>(app->terrainView) + 1) % kTerrainViewCount);
    std::clog << "Terrain view: " << terrainViewName(app->terrainView) << '\n';
    break;
  case GLFW_KEY_V:
    app->smoothTerrain = !app->smoothTerrain;
    std::clog << "Near terrain: " << (app->smoothTerrain ? "smooth (Surface Nets)" : "blocks (greedy mesh)") << '\n';
    break;
  case GLFW_KEY_P:
    if (app->timestampMask == 0u) {
      std::clog << "GPU timings unavailable: this queue has no timestamps\n";
      break;
    }
    app->gpuTimingEnabled = !app->gpuTimingEnabled;
    app->gpuTimeSumsMs = {};
    app->gpuTimeSamples = 0;
    app->gpuTimeWindowStart = std::chrono::steady_clock::now();
    std::clog << "GPU timings " << (app->gpuTimingEnabled ? "enabled (printed every second)" : "disabled") << '\n';
    break;
  case GLFW_KEY_G:
    app->lodFreezeRequested = !app->lodFreezeRequested;
    std::clog << "LOD / chunk updates " << (app->lodFreezeRequested ? "frozen" : "unfrozen") << '\n';
    break;
  default:
    break;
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
        game->player().setGameMode(static_cast<Player::GameMode>(i));
      }
    }
  }
  if (const char *env = std::getenv("ENGINE_SWITCHER"); env != nullptr && env[0] == '1') {
    game->showGameModeSwitcher();
  }
  // ENGINE_FILL=1 fills the inventory with every creative block in varied counts (testing).
  if (const char *env = std::getenv("ENGINE_FILL"); env != nullptr && env[0] == '1') {
    game->fillInventory();
  }
  // ENGINE_DROPS=n drops n stacks of the creative blocks a few blocks ahead of the spawn (testing item entities).
  if (const char *env = std::getenv("ENGINE_DROPS"); env != nullptr) {
    game->dropTestItems(std::max(std::atoi(env), 0));
  }

  // ENGINE_FILL_BOX="x0,y0,z0,x1,y1,z1,block[;...]" fills boxes (block name, or "air") once their columns load
  // (testing saves and distant edits).
  if (const char *env = std::getenv("ENGINE_FILL_BOX"); env != nullptr) {
    std::string_view rest = env;
    while (!rest.empty()) {
      const size_t end = rest.find(';');
      const std::string spec(rest.substr(0, end));
      rest = end == std::string_view::npos ? std::string_view{} : rest.substr(end + 1);
      Game::PendingFill fill;
      char name[64] = {};
      if (std::sscanf(spec.c_str(), "%d,%d,%d,%d,%d,%d,%63s", &fill.min[0], &fill.min[1], &fill.min[2], &fill.max[0],
                      &fill.max[1], &fill.max[2], name) == 7) {
        fill.id = std::string_view(name) == "air" ? cpuworld::kAir : static_cast<uint16_t>(blockRegistry.idOf(name));
        game->queueFill(fill);
      }
    }
  }
  // ENGINE_SCREEN=inventory[:tab] opens the inventory screen (creative tab index 0-13); ENGINE_CURSOR=x,y pins the
  // cursor there in GUI pixels (testing).
  if (const char *env = std::getenv("ENGINE_SCREEN"); env != nullptr && env[0] != '\0') {
    game->openInventory();
    if (const char *colon = std::strchr(env, ':'); colon != nullptr) {
      game->selectCreativeTab(std::atoi(colon + 1));
    }
  }
  if (const char *env = std::getenv("ENGINE_CURSOR"); env != nullptr) {
    double x = 0.0;
    double y = 0.0;
    if (std::sscanf(env, "%lf,%lf", &x, &y) == 2) {
      game->pinCursor(x, y);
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
    game->setLook(yaw, pitch);
  }
  if (const char *env = std::getenv("ENGINE_FORCE_LOD"); env != nullptr) {
    gForcedMinLod = static_cast<uint32_t>(std::atoi(env));
  }
  if (const char *env = std::getenv("ENGINE_VIEW"); env != nullptr) {
    terrainView = static_cast<TerrainView>(std::atoi(env) % kTerrainViewCount);
  }
  if (const char *env = std::getenv("ENGINE_FULLSCREEN"); env != nullptr && env[0] == '1') {
    setFullscreen(true); // the LOD distances and the Hi-Z follow the screen size
  }
  if (const char *env = std::getenv("ENGINE_CONTOUR"); env != nullptr && env[0] == '1') {
    contourEnabled = true;
  }
  if (const char *env = std::getenv("ENGINE_SMOOTH"); env != nullptr && env[0] == '1') {
    smoothTerrain = true;
  }
}
