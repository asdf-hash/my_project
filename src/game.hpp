#pragma once

// The game played in a loaded world: the player and their view, the inventory and its screen, breaking and placing
// blocks, dropped items, and saving. Nothing here renders: VulkanEngine draws the game and forwards input to it.

#include "block_registry.hpp"
#include "camera.hpp"
#include "cpu_world.hpp"
#include "gui.hpp"
#include "inventory.hpp"
#include "item_entity.hpp"
#include "job_pool.hpp"
#include "player.hpp"
#include "screens.hpp"
#include "world_save.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

struct GLFWwindow;

class Game {
public:
  // What the game uses of the engine.
  struct Services {
    GLFWwindow *window = nullptr;             // input polling and cursor capture
    cpuworld::CpuWorld *world = nullptr;      // outlives the game
    std::shared_ptr<save::WorldStore> store;  // the world's save
    const blocks::Registry *blocks = nullptr; // densities, drops, hardness
    const gui::Context *gui = nullptr;        // block icons (only blocks with one can be picked)
    std::vector<gui::CreativeItem> creativeCatalog;
    std::function<glm::dvec2(double, double)> cursorToGui; // window cursor position to GUI pixels
  };
  // A box of cells to fill once its columns load (ENGINE_FILL_BOX).
  struct PendingFill {
    cpuworld::BlockXYZ min{};
    cpuworld::BlockXYZ max{};
    uint16_t id = cpuworld::kAir;
  };
  // Picked-up / merged items flying to the player or their new stack (vanilla ItemPickupParticle: 3 ticks).
  struct ItemFlightAnimation {
    ItemEntityWorld::Flight flight;
    double seconds = 0.0; // time since it started
  };
  static constexpr double ITEM_FLIGHT_SECONDS = 3.0 / 20.0;
  // Interaction and item physics run in 20 Hz ticks, like Minecraft.
  static constexpr double TICK_SECONDS = 1.0 / 20.0;

  explicit Game(Services services);
  ~Game();
  Game(const Game &) = delete;
  Game &operator=(const Game &) = delete;

  /** Place the player from the save; false when there is none (or it is unreadable). */
  bool restore();
  /** Spawn over world block (x, z), `above` blocks over the ground; above it, the player hovers as a spectator. */
  void spawnAt(int32_t x, int32_t z, int32_t above);
  /** Store the loaded world, the dropped items, the player and the inventory, and flush. */
  void save();

  /**
   * One frame of simulation: look and movement, pending fills, block interaction, dropped items, autosave. Runs
   * before the CPU world streams, so remeshed chunks reach the GPU this frame.
   */
  void tick(float frameSeconds);

  // Input, forwarded by VulkanEngine's GLFW callbacks (world screen excluded).
  /** Mouse button: the open screen's click, else break / place / pick. */
  void mouseButton(int button, int action, int mods);
  /** Scroll: the open screen, the spectator speed, or the hotbar selection. */
  void scroll(double yOffset);
  /** Cursor moved to window position (x, y). */
  void cursorMoved(double x, double y);
  /** Text input for the open screen. */
  void character(unsigned codepoint);
  /**
   * A key event. Returns true when the game used it up; otherwise the engine may act on it too (debug keys), as
   * movement keys and the hotbar never conflict with those.
   */
  bool key(int key, int action, int mods);

  // Test hooks (ENGINE_* environment, VulkanEngine::applyTestEnvironment).
  void openInventory();
  void selectCreativeTab(int tab);
  /** Freeze the screen cursor at GUI position (x, y), ignoring real mouse motion. */
  void pinCursor(double x, double y);
  void showGameModeSwitcher();
  /** Fill the main inventory with the creative blocks in varied counts. */
  void fillInventory();
  /** Drop `count` stacks of the creative blocks a few blocks ahead of the player. */
  void dropTestItems(int count);
  void queueFill(const PendingFill &fill) { pendingFills_.push_back(fill); }
  void setLook(float yaw, float pitch) { camera_.setLook(yaw, pitch); }

  /** Items of chunk column (cx, cz) went to the save with it (it unloaded). */
  void columnUnloaded(int32_t cx, int32_t cz);
  /** Chunk column (cx, cz) loaded: its saved items come back. */
  void columnLoaded(int32_t cx, int32_t cz);

  // What the renderer draws.
  const Player &player() const { return player_; }
  Player &player() { return player_; }
  const Camera &camera() const { return camera_; }
  const inv::Inventory &inventory() const { return inventory_; }
  const std::optional<gui::InventoryScreen> &screen() const { return screen_; }
  std::optional<gui::InventoryScreen> &screen() { return screen_; }
  const ItemEntityWorld &items() const { return items_; }
  const std::vector<ItemFlightAnimation> &itemFlights() const { return itemFlights_; }
  /** Block under the crosshair, outlined. */
  const std::optional<cpuworld::BlockXYZ> &outlineTarget() const { return outlineTarget_; }
  /** Survival: the block being broken and its progress 0..1 (crack stages). */
  const std::optional<cpuworld::BlockXYZ> &destroyTarget() const { return destroyTarget_; }
  float destroyProgress() const { return destroyProgress_; }
  /** How far the items are between their last two ticks, 0..1 (render interpolation). */
  double itemTickFraction() const { return std::min(itemTickAccumulator_ / TICK_SECONDS, 1.0); }
  bool gameModeSwitcherOpen() const { return gameModeSwitcherOpen_; }
  Player::GameMode gameModeSelection() const { return gameModeSelection_; }

  static const char *gameModeName(Player::GameMode mode);

private:
  // Block breaking (left mouse) and placing (right mouse) by Minecraft's rules, in 20 Hz interaction ticks:
  // creative breaks on click, then every BLOCK_DESTROY_DELAY_TICKS while held; survival holds the button on one block
  // until its destroy progress reaches 1 (see destroyProgressPerTick), then waits the same delay. Placing repeats every
  // BLOCK_USE_DELAY_TICKS. Adventure and spectator do neither.
  static constexpr float BLOCK_REACH = 5.0f;
  static constexpr int BLOCK_DESTROY_DELAY_TICKS = 5;
  static constexpr int BLOCK_USE_DELAY_TICKS = 4;
  static constexpr double AUTOSAVE_SECONDS = 60.0;
  static constexpr uint32_t WORLD_DATA_VERSION = 1;

  // One frame's block interaction: where the player looks from, and the block under the crosshair (re-cast after
  // every edit).
  struct Interaction {
    glm::vec3 eye{};
    Player::GameMode gameMode = Player::GameMode::Survival;
    std::optional<cpuworld::BlockHit> hit;

    bool creative() const { return gameMode == Player::GameMode::Creative; }
    /** Adventure may not break or place blocks. */
    bool canEdit() const { return gameMode != Player::GameMode::Adventure; }
  };

  /** Fill the pending boxes whose columns are all loaded. */
  void applyPendingFills();
  /** Whether every chunk column the fill box touches is loaded. */
  bool columnsLoaded(const PendingFill &fill) const;
  void updateBlockInteraction(const glm::vec3 &eye, float frameSeconds);
  /** The block under the crosshair within reach, seen from `eye`. */
  std::optional<cpuworld::BlockHit> raycastFrom(const glm::vec3 &eye) const;
  /** Whether the GLFW mouse `button` is held while the cursor is captured. */
  bool mouseButtonHeld(int button) const;
  /** A break click: break the target at once if it can, else start destroying it (survival). */
  void startBreaking(Interaction &interaction);
  /** One 20 Hz interaction tick of held buttons: repeat placing, keep destroying. */
  void interactionTick(Interaction &interaction, bool breakHeld, bool placeHeld);
  /** Break the targeted block (dropping it outside creative) and re-cast the target. */
  void breakTarget(Interaction &interaction);
  /** Place the held block against the targeted face and re-cast the target. */
  void placeOnTarget(Interaction &interaction);
  /** The stack a placement uses: the main hand, else the offhand; null when both are empty. */
  ItemStack *placeableStack();
  void resetDestroyProgress();
  /** Dropped items: flights, the death drop, 20 Hz physics and pickup. */
  void updateItems(float frameSeconds);
  /** Age the pickup / merge animations and drop the finished ones. */
  void advanceItemFlights(float frameSeconds);
  /** The player as item collector: their standing box, taking what fits in the inventory. */
  ItemEntityWorld::Collector playerCollector();
  void autosave(float frameSeconds);
  /** Middle click: select `block` in the hotbar, or (creative) put it there. */
  void pickBlock(uint16_t block, bool creative);
  /** Select the first empty hotbar slot, if there is one. */
  void selectFreeHotbarSlot();
  /** Throw the selected stack (or one of it). */
  void dropSelected(bool wholeStack);
  /** Throw `stack` from the player's eyes along the look direction. */
  void dropItem(const ItemStack &stack);
  /** A broken block's drop, popping out of its cell. */
  void dropBrokenBlock(const cpuworld::BlockXYZ &cell, uint16_t blockId);
  /** Spawn the inventory around where the player died, once per death. */
  void dropInventoryOnDeath();
  /**
   * Spawn a dropped item with a seeded spin and its block's density.
   *
   * @param blocksPerTick Initial velocity in vanilla units (blocks per tick).
   */
  void spawnItem(const glm::dvec3 &center, const glm::dvec3 &blocksPerTick, const ItemStack &stack, int pickupDelay,
                 uint32_t seed, int mergeDelay = 0);
  double itemDensity(uint16_t blockId) const;
  /** The registry entry of block `id`, or null. */
  const blocks::Block *findBlock(uint16_t id) const;
  /** Survival destroy progress per tick on `cell` (Minecraft's getDestroyProgress). */
  float destroyProgressPerTick(const cpuworld::BlockXYZ &cell) const;
  void closeInventory();
  /** F3 + F4: open and cycle the game mode switcher; releasing F3 applies it. */
  bool handleGameModeKey(int key, int action);
  /** F3 released: close an open switcher and switch to its selection. */
  void applyGameModeSwitcher();
  /** Where the switcher opens. */
  Player::GameMode initialGameModeSelection() const;
  /** Creative C / X + 1-9: save or load a hotbar row. */
  bool handleSavedHotbarKey(int key, int action);
  /** Keys while the inventory screen is open. */
  void handleScreenKey(int key, int action, int mods);
  std::vector<uint8_t> encodeWorldData() const;

  Services services_;
  cpuworld::CpuWorld &world_;
  Camera camera_;
  Player player_;
  inv::Inventory inventory_; // inventory_.selected is the hotbar slot (keys 1-9 or the scroll wheel)
  gui::SavedHotbars savedHotbars_{};
  std::optional<gui::InventoryScreen> screen_; // open inventory screen (E); the cursor is free while it is open
  bool cursorPinned_ = false;
  // F3+F4 game mode switcher: opens on F4 while F3 is held, F4 again cycles, releasing F3 applies the selection.
  bool f3Held_ = false;
  bool gameModeSwitcherOpen_ = false;
  Player::GameMode gameModeSelection_ = Player::GameMode::Creative;

  bool breakClickPending_ = false; // a click shorter than a frame still acts
  bool placeClickPending_ = false;
  bool pickClickPending_ = false;
  double interactionTickAccumulator_ = 0.0;
  int destroyDelayTicks_ = 0;
  int useDelayTicks_ = 0;
  std::optional<cpuworld::BlockXYZ> destroyTarget_;
  float destroyProgress_ = 0.0f;
  std::optional<cpuworld::BlockXYZ> outlineTarget_;
  std::vector<PendingFill> pendingFills_;

  // Dropped items: 20 Hz physics on a small worker pool (the terrain workers stay busy generating).
  ItemEntityWorld items_;
  std::unique_ptr<JobPool> itemPool_ = std::make_unique<JobPool>(2);
  double itemTickAccumulator_ = 0.0;
  std::vector<ItemFlightAnimation> itemFlights_;
  uint32_t itemSeed_ = 0;
  uint32_t handledDeaths_ = 0;

  double autosaveTimer_ = 0.0;
  std::vector<std::array<int32_t, 2>> savedItemColumns_; // loaded columns whose items the last save stored
};
