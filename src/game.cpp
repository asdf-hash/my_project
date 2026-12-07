#include "game.hpp"

#include "terrain_cpu.hpp"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <utility>

namespace {

// Radians; stepping by it spreads successive items evenly around a circle.
constexpr double kGoldenAngle = 2.399963;
// Fractional part of the golden ratio; seed * it (mod 1) is an evenly spread sequence in [0, 1).
constexpr double kGoldenRatioFraction = 0.618034;
// Item density when the block is not in the registry (Block::density's default), kg/m^3.
constexpr double kDefaultItemDensity = 1500.0;
// Ticks of simulation a frame may catch up on after a stall; the rest of the time is dropped.
constexpr double kMaxCatchUpTicks = 10.0;
// Item pickup box around the feet: the standing player's box (Player: 0.6 x 1.8).
constexpr double kPickupHalfWidth = 0.3;
constexpr double kPickupHeight = 1.8;

/** Spin of a spawned item body (rad/s per axis), varied by seed. */
glm::dvec3 randomSpin(std::uint32_t seed) {
  const double a = seed * kGoldenAngle;
  return glm::dvec3(std::sin(a), std::cos(a * 1.7), std::sin(a * 2.3)) * 4.0;
}

/** Uniform values in [0, 1) from a xorshift state seeded by `seed` and `salt`. */
class ItemRandom {
public:
  ItemRandom(std::uint32_t seed, std::uint32_t salt) : state_(seed * 0x9e3779b9u + salt) {}
  double next() {
    state_ ^= state_ << 13u;
    state_ ^= state_ >> 17u;
    state_ ^= state_ << 5u;
    return static_cast<double>(state_ >> 8u) / 16777216.0;
  }

private:
  std::uint32_t state_;
};

/** The inventory screen's button number (0 left, 1 right, 2 middle, -1 other) of a GLFW mouse button. */
int screenButton(int glfwButton) {
  switch (glfwButton) {
  case GLFW_MOUSE_BUTTON_LEFT:
    return 0;
  case GLFW_MOUSE_BUTTON_RIGHT:
    return 1;
  case GLFW_MOUSE_BUTTON_MIDDLE:
    return 2;
  default:
    return -1;
  }
}

/** Whether `key` is one of the number keys 1-9 (hotbar slots). */
bool isHotbarKey(int key) { return key >= GLFW_KEY_1 && key <= GLFW_KEY_9; }

/** Hotbar slot 0-8 of a number key 1-9. */
int hotbarSlotOf(int key) { return key - GLFW_KEY_1; }

} // namespace

Game::Game(Services services) : services_(std::move(services)), world_(*services_.world) {
  camera_.initialize(services_.window);
}

Game::~Game() = default;

const char *Game::gameModeName(Player::GameMode mode) {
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

// ---- Saving ----

bool Game::restore() {
  const auto bytes = services_.store->loadWorldData();
  if (!bytes) {
    return false;
  }
  save::Reader in{.data = bytes->data(), .size = bytes->size()};
  if (in.get<uint32_t>() != WORLD_DATA_VERSION) {
    return false;
  }
  const auto feet = in.get<glm::dvec3>();
  const auto spawn = in.get<glm::dvec3>();
  const auto yaw = in.get<float>();
  const auto pitch = in.get<float>();
  const auto mode = in.get<uint8_t>();
  const auto health = in.get<float>();
  const auto selected = in.get<int32_t>();
  inv::Inventory restored;
  for (ItemStack &stack : restored.items) {
    stack = in.get<ItemStack>();
  }
  gui::SavedHotbars hotbars{};
  for (auto &row : hotbars) {
    for (ItemStack &stack : row) {
      stack = in.get<ItemStack>();
    }
  }
  if (!in.ok || mode >= Player::kGameModeCount) {
    std::cerr << "ignoring unreadable world.dat\n";
    return false;
  }
  restored.selected = std::clamp(selected, 0, inv::kHotbarSlots - 1);
  inventory_ = restored;
  savedHotbars_ = hotbars;
  player_.restore(feet, spawn, health, static_cast<Player::GameMode>(mode));
  camera_.restoreLook(yaw, pitch);
  return true;
}

void Game::spawnAt(int32_t x, int32_t z, int32_t above) {
  const int32_t ground =
      std::max(static_cast<int32_t>(std::floor(terrain::sampleHeight(x, z))), world::kMinTerrainHeight);
  player_.spawn({x + 0.5, static_cast<double>(ground + above), z + 0.5});
  if (above > 0) {
    player_.setSpectator(); // stay up there (no gravity)
  }
}

std::vector<uint8_t> Game::encodeWorldData() const {
  save::Writer out;
  out.put(WORLD_DATA_VERSION);
  out.put(player_.feetPosition());
  out.put(player_.spawnPosition());
  out.put(camera_.yaw());
  out.put(camera_.pitch());
  out.put(static_cast<uint8_t>(player_.gameMode()));
  out.put(player_.health());
  out.put(static_cast<int32_t>(inventory_.selected));
  for (const ItemStack &stack : inventory_.items) {
    out.put(stack);
  }
  for (const auto &row : savedHotbars_) {
    for (const ItemStack &stack : row) {
      out.put(stack);
    }
  }
  return std::move(out.bytes);
}

void Game::save() {
  world_.saveLoaded();
  std::vector<std::array<int32_t, 2>> stored;
  for (const auto &[cx, cz] : items_.occupiedColumns(CHUNK_SIZE)) {
    const bool loaded = world_.columnLoaded(cx, cz);
    services_.store->storeItems(cx, cz, items_.saveColumn(cx, cz, CHUNK_SIZE, !loaded));
    if (loaded) {
      stored.push_back({cx, cz});
    }
  }
  // Loaded columns whose items were all picked up since the last save: clear their stored items.
  for (const auto &column : savedItemColumns_) {
    if (std::ranges::find(stored, column) == stored.end() && world_.columnLoaded(column[0], column[1])) {
      services_.store->storeItems(column[0], column[1], {});
    }
  }
  savedItemColumns_ = std::move(stored);
  services_.store->storeWorldData(encodeWorldData());
  services_.store->flush();
}

void Game::autosave(float frameSeconds) {
  autosaveTimer_ += frameSeconds;
  if (autosaveTimer_ >= AUTOSAVE_SECONDS) {
    autosaveTimer_ = 0.0;
    save();
  }
}

void Game::columnUnloaded(int32_t cx, int32_t cz) {
  services_.store->storeItems(cx, cz, items_.saveColumn(cx, cz, CHUNK_SIZE, true));
}

void Game::columnLoaded(int32_t cx, int32_t cz) { items_.loadSaved(services_.store->takeItems(cx, cz)); }

// ---- Frame ----

void Game::tick(float frameSeconds) {
  camera_.updateLook(services_.window);
  player_.update(services_.window, frameSeconds, camera_, world_);
  applyPendingFills();
  updateBlockInteraction(glm::vec3(player_.eyePosition()), frameSeconds);
  updateItems(frameSeconds);
  autosave(frameSeconds);
}

void Game::applyPendingFills() {
  std::erase_if(pendingFills_, [&](const PendingFill &fill) {
    if (!columnsLoaded(fill)) {
      return false;
    }
    std::clog << "Filled " << world_.fillBox(fill.min, fill.max, fill.id) << " cells\n";
    return true;
  });
}

bool Game::columnsLoaded(const PendingFill &fill) const {
  const int32_t minCx = cpuworld::floorDiv(fill.min[0], CHUNK_SIZE);
  const int32_t maxCx = cpuworld::floorDiv(fill.max[0], CHUNK_SIZE);
  const int32_t minCz = cpuworld::floorDiv(fill.min[2], CHUNK_SIZE);
  const int32_t maxCz = cpuworld::floorDiv(fill.max[2], CHUNK_SIZE);
  for (int32_t cz = minCz; cz <= maxCz; ++cz) {
    for (int32_t cx = minCx; cx <= maxCx; ++cx) {
      if (!world_.columnLoaded(cx, cz)) {
        return false;
      }
    }
  }
  return true;
}

void Game::updateBlockInteraction(const glm::vec3 &eye, float frameSeconds) {
  const bool breakClicked = std::exchange(breakClickPending_, false) && camera_.cursorCaptured();
  const bool placeClicked = std::exchange(placeClickPending_, false) && camera_.cursorCaptured();
  const bool pickClicked = std::exchange(pickClickPending_, false) && camera_.cursorCaptured();
  outlineTarget_.reset();
  world_.tickFluids(glfwGetTime()); // ocean flowing into dug cells, one block per flow step
  const Player::GameMode gameMode = player_.gameMode();
  if (gameMode == Player::GameMode::Spectator) {
    destroyTarget_.reset();
    return;
  }
  Interaction interaction{.eye = eye, .gameMode = gameMode, .hit = raycastFrom(eye)};

  // Clicks act at once (Minecraft's startDestroyBlock / useItemOn), holding acts in ticks.
  if (breakClicked && interaction.hit && interaction.canEdit()) {
    startBreaking(interaction);
  }
  if (placeClicked && interaction.canEdit()) {
    placeOnTarget(interaction);
    useDelayTicks_ = BLOCK_USE_DELAY_TICKS;
  }
  if (pickClicked && interaction.hit) {
    const cpuworld::BlockXYZ &picked = interaction.hit->block;
    pickBlock(world_.blockId(picked[0], picked[1], picked[2]), interaction.creative());
  }

  const bool breakHeld = mouseButtonHeld(GLFW_MOUSE_BUTTON_LEFT);
  const bool placeHeld = mouseButtonHeld(GLFW_MOUSE_BUTTON_RIGHT);
  if (!breakHeld) {
    resetDestroyProgress();
  }
  interactionTickAccumulator_ =
      std::min(interactionTickAccumulator_ + static_cast<double>(frameSeconds), kMaxCatchUpTicks * TICK_SECONDS);
  while (interactionTickAccumulator_ >= TICK_SECONDS) {
    interactionTickAccumulator_ -= TICK_SECONDS;
    interactionTick(interaction, breakHeld, placeHeld);
  }
  if (interaction.hit) {
    outlineTarget_ = interaction.hit->block;
  }
}

std::optional<cpuworld::BlockHit> Game::raycastFrom(const glm::vec3 &eye) const {
  const glm::vec3 &front = camera_.front();
  return world_.raycast({eye.x, eye.y, eye.z}, {front.x, front.y, front.z}, BLOCK_REACH);
}

bool Game::mouseButtonHeld(int button) const {
  return camera_.cursorCaptured() && glfwGetMouseButton(services_.window, button) == GLFW_PRESS;
}

void Game::resetDestroyProgress() {
  destroyTarget_.reset();
  destroyProgress_ = 0.0f;
}

void Game::startBreaking(Interaction &interaction) {
  const cpuworld::BlockXYZ target = interaction.hit->block;
  if (interaction.creative() || destroyProgressPerTick(target) >= 1.0f) {
    breakTarget(interaction);
    destroyDelayTicks_ = interaction.creative() ? BLOCK_DESTROY_DELAY_TICKS : 0;
  } else {
    destroyTarget_ = target;
    destroyProgress_ = 0.0f;
  }
}

void Game::interactionTick(Interaction &interaction, bool breakHeld, bool placeHeld) {
  if (useDelayTicks_ > 0) {
    --useDelayTicks_;
  } else if (placeHeld && interaction.canEdit()) {
    placeOnTarget(interaction);
    useDelayTicks_ = BLOCK_USE_DELAY_TICKS;
  }
  if (destroyDelayTicks_ > 0) {
    --destroyDelayTicks_;
    return;
  }
  if (!breakHeld || !interaction.hit || !interaction.canEdit()) {
    return;
  }
  if (interaction.creative()) {
    breakTarget(interaction);
    destroyDelayTicks_ = BLOCK_DESTROY_DELAY_TICKS;
    return;
  }
  const cpuworld::BlockXYZ target = interaction.hit->block;
  if (destroyTarget_ != target) { // looked at another block: start over
    destroyTarget_ = target;
    destroyProgress_ = 0.0f;
  }
  destroyProgress_ += destroyProgressPerTick(target);
  if (destroyProgress_ >= 1.0f) {
    breakTarget(interaction);
    destroyDelayTicks_ = BLOCK_DESTROY_DELAY_TICKS;
  }
}

void Game::breakTarget(Interaction &interaction) {
  const cpuworld::BlockXYZ cell = interaction.hit->block;
  const uint16_t brokenId = world_.blockId(cell[0], cell[1], cell[2]);
  if (world_.breakBlock(cell[0], cell[1], cell[2])) {
    items_.wakeAround(cell[0], cell[1], cell[2]);
    if (!interaction.creative()) {
      dropBrokenBlock(cell, brokenId);
    }
  }
  resetDestroyProgress();
  interaction.hit = raycastFrom(interaction.eye);
}

ItemStack *Game::placeableStack() {
  // Main hand, else the offhand (vanilla tries both hands).
  if (!inventory_.selectedStack().empty()) {
    return &inventory_.selectedStack();
  }
  if (!inventory_.offhand().empty()) {
    return &inventory_.offhand();
  }
  return nullptr;
}

void Game::placeOnTarget(Interaction &interaction) {
  ItemStack *held = placeableStack();
  const std::optional<cpuworld::BlockHit> &hit = interaction.hit;
  if (!hit || hit->normal == cpuworld::BlockXYZ{} || held == nullptr) {
    return;
  }
  const cpuworld::BlockXYZ cell{hit->block[0] + hit->normal[0], hit->block[1] + hit->normal[1],
                                hit->block[2] + hit->normal[2]};
  if (player_.overlapsBlock(cell[0], cell[1], cell[2]) || !world_.placeBlock(cell[0], cell[1], cell[2], held->block)) {
    return;
  }
  items_.wakeAround(cell[0], cell[1], cell[2]);
  if (!interaction.creative()) {
    --held->count;
    held->clearIfEmpty();
  }
  interaction.hit = raycastFrom(interaction.eye);
}

float Game::destroyProgressPerTick(const cpuworld::BlockXYZ &cell) const {
  const blocks::Block *block = findBlock(world_.blockId(cell[0], cell[1], cell[2]));
  if (block == nullptr || block->hardness <= 0.0f) {
    return 1.0f;
  }
  float speed = 1.0f;
  if (player_.eyesUnderwater()) {
    speed /= 5.0f;
  }
  if (!player_.grounded()) {
    speed /= 5.0f;
  }
  return speed / block->hardness / (block->requiresTool ? 100.0f : 30.0f);
}

const blocks::Block *Game::findBlock(uint16_t id) const {
  const auto &blocks = services_.blocks->blocks;
  const auto block = std::ranges::find_if(blocks, [&](const blocks::Block &b) { return b.id == id; });
  return block != blocks.end() ? &*block : nullptr;
}

void Game::pickBlock(uint16_t block, bool creative) {
  const auto &icons = services_.gui->icons;
  if (block >= icons.size() || !icons[block].valid) {
    return;
  }
  const int found = inventory_.find(block);
  if (found >= 0 && found < inv::kHotbarSlots) {
    inventory_.selected = found;
    return;
  }
  if (creative) {
    selectFreeHotbarSlot();
    inventory_.selectedStack() = ItemStack{.block = block, .count = 1};
    return;
  }
  if (found >= 0) {
    selectFreeHotbarSlot();
    std::swap(inventory_.selectedStack(), inventory_.items[static_cast<size_t>(found)]);
  }
}

void Game::selectFreeHotbarSlot() {
  const int free = inventory_.freeHotbarSlot();
  if (free >= 0) {
    inventory_.selected = free;
  }
}

// ---- Dropped items ----

void Game::updateItems(float frameSeconds) {
  advanceItemFlights(frameSeconds);
  dropInventoryOnDeath();
  itemTickAccumulator_ = std::min(itemTickAccumulator_ + frameSeconds, kMaxCatchUpTicks * TICK_SECONDS);
  if (itemTickAccumulator_ < TICK_SECONDS) {
    return;
  }
  const cpuworld::WorldCells cells(world_);
  const bool canCollect = player_.gameMode() != Player::GameMode::Spectator;
  const ItemEntityWorld::Collector pickup = playerCollector();
  while (itemTickAccumulator_ >= TICK_SECONDS) {
    itemTickAccumulator_ -= TICK_SECONDS;
    items_.tick(cells, itemPool_.get(), canCollect ? &pickup : nullptr);
  }
  for (ItemEntityWorld::Flight &flight : items_.takeFlights()) {
    itemFlights_.push_back(ItemFlightAnimation{.flight = flight, .seconds = 0.0});
  }
}

void Game::advanceItemFlights(float frameSeconds) {
  for (ItemFlightAnimation &animation : itemFlights_) {
    animation.seconds += frameSeconds;
  }
  std::erase_if(itemFlights_, [](const ItemFlightAnimation &a) { return a.seconds >= ITEM_FLIGHT_SECONDS; });
}

ItemEntityWorld::Collector Game::playerCollector() {
  const glm::dvec3 feet = player_.feetPosition();
  return {.box = {feet - glm::dvec3(kPickupHalfWidth, 0.0, kPickupHalfWidth),
                  feet + glm::dvec3(kPickupHalfWidth, kPickupHeight, kPickupHalfWidth)},
          .take = [this](const ItemStack &stack) {
            const int fits = inventory_.room(stack.block, stack.count);
            if (fits > 0) {
              inventory_.add(ItemStack{.block = stack.block, .count = static_cast<uint16_t>(fits)});
            }
            return fits;
          }};
}

void Game::dropInventoryOnDeath() {
  if (player_.deathCount() == handledDeaths_) {
    return;
  }
  handledDeaths_ = player_.deathCount();
  const glm::dvec3 deathFeet = player_.deathPosition();
  for (ItemStack &stack : inventory_.items) {
    if (stack.empty()) {
      continue;
    }
    const std::uint32_t seed = ++itemSeed_;
    const double angle = seed * kGoldenAngle; // spread around the death spot
    const double speed = 0.1 + 0.4 * std::fmod(seed * kGoldenRatioFraction, 1.0);
    spawnItem(deathFeet + glm::dvec3(0.0, 1.0, 0.0), glm::dvec3(-std::sin(angle) * speed, 0.2, std::cos(angle) * speed),
              stack, ItemEntityWorld::kThrowPickupDelay, seed, ItemEntityWorld::kThrowMergeDelay);
    stack = {};
  }
}

void Game::dropSelected(bool wholeStack) {
  ItemStack &held = inventory_.selectedStack();
  if (held.empty()) {
    return;
  }
  const auto count = static_cast<uint16_t>(wholeStack ? held.count : 1);
  dropItem(ItemStack{.block = held.block, .count = count});
  held.count = static_cast<uint16_t>(held.count - count);
  held.clearIfEmpty();
}

void Game::dropItem(const ItemStack &stack) {
  if (stack.empty()) {
    return;
  }
  ItemRandom random(++itemSeed_, 1u);
  // From just below the eyes, along the look direction with a little random spread.
  const glm::dvec3 eye = player_.eyePosition();
  const glm::dvec3 center = eye - glm::dvec3(0.0, 0.3, 0.0);
  const glm::dvec3 look = glm::dvec3(camera_.front());
  const double angle = random.next() * 2.0 * std::numbers::pi;
  const double spread = 0.02 * random.next();
  const double lift = 0.1 + (random.next() - random.next()) * 0.1;
  const glm::dvec3 velocity = look * 0.3 + glm::dvec3(std::cos(angle) * spread, lift, std::sin(angle) * spread);
  spawnItem(center, velocity, stack, ItemEntityWorld::kThrowPickupDelay, itemSeed_, ItemEntityWorld::kThrowMergeDelay);
}

void Game::dropBrokenBlock(const cpuworld::BlockXYZ &cell, uint16_t blockId) {
  const blocks::Block *block = findBlock(blockId);
  if (block == nullptr || block->dropsNothing) {
    return;
  }
  ItemRandom random(++itemSeed_, 7u);
  const double offsetX = (random.next() - 0.5) * 0.5;
  const double offsetY = (random.next() - 0.5) * 0.5;
  const double offsetZ = (random.next() - 0.5) * 0.5;
  const glm::dvec3 center(cell[0] + 0.5 + offsetX, cell[1] + 0.5 + offsetY, cell[2] + 0.5 + offsetZ);
  const double velocityX = random.next() * 0.2 - 0.1;
  const double velocityZ = random.next() * 0.2 - 0.1;
  const glm::dvec3 velocity(velocityX, 0.2, velocityZ);
  const auto dropId = static_cast<uint16_t>(block->dropId);
  spawnItem(center, velocity, ItemStack{.block = dropId, .count = 1}, ItemEntityWorld::kDropPickupDelay, itemSeed_);
}

void Game::spawnItem(const glm::dvec3 &center, const glm::dvec3 &blocksPerTick, const ItemStack &stack, int pickupDelay,
                     uint32_t seed, int mergeDelay) {
  // Vanilla speeds are blocks per tick; bodies use m/s.
  items_.spawn(center, blocksPerTick / ItemEntityWorld::kTickSeconds, randomSpin(seed), itemDensity(stack.block), stack,
               pickupDelay, seed, mergeDelay);
}

double Game::itemDensity(uint16_t blockId) const {
  const blocks::Block *block = findBlock(blockId);
  return block != nullptr ? block->density : kDefaultItemDensity;
}

// ---- Input ----

void Game::openInventory() {
  screen_.emplace(inventory_, player_.gameMode() == Player::GameMode::Creative, services_.creativeCatalog,
                  &savedHotbars_, [this](const ItemStack &stack) { dropItem(stack); });
  camera_.setCaptured(services_.window, true); // reset mouse-look state before releasing
  camera_.setCaptured(services_.window, false);
  double x = 0.0;
  double y = 0.0;
  glfwGetCursorPos(services_.window, &x, &y);
  const glm::dvec2 gui = services_.cursorToGui(x, y);
  screen_->mouseMove(gui.x, gui.y);
}

void Game::closeInventory() {
  if (!screen_) {
    return;
  }
  screen_->close();
  screen_.reset();
  camera_.setCaptured(services_.window, true);
}

void Game::mouseButton(int button, int action, int mods) {
  if (screen_) {
    if (action == GLFW_PRESS) {
      screen_->mousePress(screenButton(button), (mods & GLFW_MOD_SHIFT) != 0, glfwGetTime());
    } else if (action == GLFW_RELEASE) {
      screen_->mouseRelease(screenButton(button));
    }
    return;
  }
  if (action != GLFW_PRESS) {
    return;
  }
  breakClickPending_ = breakClickPending_ || button == GLFW_MOUSE_BUTTON_LEFT;
  placeClickPending_ = placeClickPending_ || button == GLFW_MOUSE_BUTTON_RIGHT;
  pickClickPending_ = pickClickPending_ || button == GLFW_MOUSE_BUTTON_MIDDLE;
}

void Game::scroll(double yOffset) {
  if (screen_) {
    screen_->scroll(yOffset);
    return;
  }
  const int steps = yOffset > 0.0 ? 1 : (yOffset < 0.0 ? -1 : 0);
  if (steps == 0) {
    return;
  }
  if (player_.gameMode() == Player::GameMode::Spectator) {
    player_.scrollSpectatorSpeed(steps);
    return;
  }
  constexpr int slots = inv::kHotbarSlots;
  inventory_.selected = ((inventory_.selected - steps) % slots + slots) % slots;
}

void Game::cursorMoved(double x, double y) {
  if (screen_ && !cursorPinned_) {
    const glm::dvec2 gui = services_.cursorToGui(x, y);
    screen_->mouseMove(gui.x, gui.y);
  }
}

void Game::character(unsigned codepoint) {
  if (screen_) {
    screen_->character(codepoint);
  }
}

bool Game::key(int key, int action, int mods) {
  if (handleGameModeKey(key, action) || handleSavedHotbarKey(key, action)) {
    return true;
  }
  if (screen_) {
    handleScreenKey(key, action, mods);
    return true;
  }
  const bool canUseItems = player_.gameMode() != Player::GameMode::Spectator;
  if (key == GLFW_KEY_E && action == GLFW_PRESS && canUseItems && !gameModeSwitcherOpen_) {
    openInventory();
    return true;
  }
  camera_.handleKey(services_.window, key, action);
  player_.handleKey(key, action);
  if (action != GLFW_PRESS) {
    return true;
  }
  if (isHotbarKey(key)) {
    inventory_.selected = hotbarSlotOf(key);
  }
  if (key == GLFW_KEY_Q && canUseItems) {
    dropSelected((mods & GLFW_MOD_CONTROL) != 0);
  }
  if (key == GLFW_KEY_F && canUseItems) {
    std::swap(inventory_.selectedStack(), inventory_.offhand()); // vanilla swap-offhand
  }
  return false;
}

bool Game::handleGameModeKey(int key, int action) {
  if (key == GLFW_KEY_F3) {
    if (action == GLFW_PRESS) {
      f3Held_ = true;
    } else if (action == GLFW_RELEASE) {
      f3Held_ = false;
      applyGameModeSwitcher();
    }
    return true;
  }
  if (!f3Held_ || action != GLFW_PRESS || key != GLFW_KEY_F4) {
    return false;
  }
  if (gameModeSwitcherOpen_) {
    gameModeSelection_ =
        static_cast<Player::GameMode>((static_cast<int>(gameModeSelection_) + 1) % Player::kGameModeCount);
  } else {
    gameModeSwitcherOpen_ = true;
    gameModeSelection_ = initialGameModeSelection();
  }
  return true;
}

void Game::applyGameModeSwitcher() {
  if (!gameModeSwitcherOpen_) {
    return;
  }
  gameModeSwitcherOpen_ = false;
  closeInventory(); // its layout depends on the game mode
  player_.setGameMode(gameModeSelection_);
  std::clog << "Game mode: " << gameModeName(gameModeSelection_) << '\n';
}

Player::GameMode Game::initialGameModeSelection() const {
  // Minecraft starts on the previous game mode (creative <-> survival on a fresh world).
  if (player_.previousGameMode() != player_.gameMode()) {
    return player_.previousGameMode();
  }
  return player_.gameMode() == Player::GameMode::Creative ? Player::GameMode::Survival : Player::GameMode::Creative;
}

bool Game::handleSavedHotbarKey(int key, int action) {
  if (action != GLFW_PRESS || !isHotbarKey(key) || player_.gameMode() != Player::GameMode::Creative ||
      (screen_ && screen_->typing())) {
    return false;
  }
  const bool save = glfwGetKey(services_.window, GLFW_KEY_C) == GLFW_PRESS;
  const bool load = glfwGetKey(services_.window, GLFW_KEY_X) == GLFW_PRESS;
  if (save == load) {
    return false;
  }
  const int rowIndex = hotbarSlotOf(key);
  auto &row = savedHotbars_[static_cast<size_t>(rowIndex)];
  if (save) {
    std::copy_n(inventory_.items.begin(), inv::kHotbarSlots, row.begin());
    std::clog << "Saved hotbar " << (rowIndex + 1) << '\n';
  } else {
    std::copy(row.begin(), row.end(), inventory_.items.begin());
  }
  if (screen_ && screen_->selectedTab() == gui::InventoryScreen::kSavedHotbars) {
    screen_->selectTab(gui::InventoryScreen::kSavedHotbars); // refresh the rows
  }
  return true;
}

void Game::handleScreenKey(int key, int action, int mods) {
  if (action != GLFW_PRESS && action != GLFW_REPEAT) {
    return;
  }
  if (key == GLFW_KEY_ESCAPE || (key == GLFW_KEY_E && action == GLFW_PRESS && !screen_->typing())) {
    closeInventory();
    return;
  }
  if (key == GLFW_KEY_BACKSPACE) {
    screen_->backspace();
    return;
  }
  if (screen_->typing() || action != GLFW_PRESS) {
    return;
  }
  if (isHotbarKey(key)) {
    screen_->hotbarKey(hotbarSlotOf(key));
  } else if (key == GLFW_KEY_F) {
    screen_->offhandKey();
  } else if (key == GLFW_KEY_Q) {
    screen_->dropKey((mods & GLFW_MOD_CONTROL) != 0);
  }
}

// ---- Test hooks ----

void Game::selectCreativeTab(int tab) {
  if (screen_) {
    screen_->selectTab(tab);
  }
}

void Game::pinCursor(double x, double y) {
  cursorPinned_ = true;
  if (screen_) {
    screen_->mouseMove(x, y);
  }
}

void Game::showGameModeSwitcher() {
  gameModeSwitcherOpen_ = true;
  gameModeSelection_ = Player::GameMode::Survival;
}

void Game::fillInventory() {
  const auto &catalog = services_.creativeCatalog;
  if (catalog.empty()) {
    return;
  }
  for (int i = 0; i < inv::kMainSlots; ++i) {
    inventory_.items[static_cast<size_t>(i)] =
        ItemStack{.block = catalog[static_cast<size_t>(i) % catalog.size()].block,
                  .count = static_cast<uint16_t>((i * 7) % 64 + 1)};
  }
  inventory_.offhand() = ItemStack{.block = catalog.front().block, .count = 12};
}

void Game::dropTestItems(int count) {
  const auto &catalog = services_.creativeCatalog;
  if (catalog.empty()) {
    return;
  }
  const glm::dvec3 feet = player_.feetPosition();
  const glm::dvec3 ahead = glm::normalize(glm::dvec3(camera_.front().x, 0.0, camera_.front().z));
  for (int i = 0; i < count; ++i) {
    const double angle = i * kGoldenAngle;
    const glm::dvec3 spot =
        feet + ahead * 4.0 + glm::dvec3(std::cos(angle), 0.0, std::sin(angle)) * (0.4 + 0.15 * std::sqrt(i));
    const uint16_t block = catalog[static_cast<size_t>(i) % catalog.size()].block;
    items_.spawn(spot + glm::dvec3(0.0, 2.0, 0.0), glm::dvec3(0.0, 2.0, 0.0), randomSpin(static_cast<uint32_t>(i + 1)),
                 itemDensity(block), ItemStack{.block = block, .count = static_cast<uint16_t>(1 + (i * 13) % 64)},
                 ItemEntityWorld::kThrowPickupDelay, static_cast<uint32_t>(i + 1));
  }
}
