#pragma once

// Plain-text world selection shown at startup: pick a saved world, or create one (name, world type, seed).

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "gui.hpp"
#include "world_save.hpp"

namespace worldselect {

/** The world to play: an existing one (create empty) or a new one with its level.dat contents. */
struct Choice {
  std::string name;
  std::optional<save::WorldInfo> create;
};

/** "Default" / "Minecraft, seed N" for a world's level.dat (worlds without one are Default). */
std::string describe(const std::optional<save::WorldInfo> &info);

/** A random 64-bit seed for a new world. */
std::int64_t randomSeed();

class Menu {
public:
  /** Lists saves/ (save::listWorlds). */
  Menu();

  /** GLFW key press or repeat (GLFW_KEY_*). */
  void key(int key);
  /** Typed character (GLFW char callback). */
  void character(unsigned codepoint);
  void draw(gui::Batch &batch, const gui::Context &context) const;

  /** Set once the player picked or created a world. */
  const std::optional<Choice> &choice() const { return chosen; }

private:
  enum Field { kName, kType, kSeed, kCreate, kFieldCount };

  struct Lines;

  void worldListKey(int key);
  void createFormKey(int key);
  void createWorld();
  void drawWorldList(Lines &lines) const;
  void drawCreateForm(Lines &lines) const;

  std::vector<std::string> worlds;
  std::vector<std::string> descriptions;
  int selected = 0; // index into worlds; worlds.size() is "New world"
  bool creating = false;
  int field = kName;
  std::string name;
  int typeIndex = 0; // worldgen::kWorldTypes: Minecraft by default for new worlds
  std::string seedText;
  std::string error;
  std::optional<Choice> chosen;
};

} // namespace worldselect
