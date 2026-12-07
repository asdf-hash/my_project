#include "world_select.hpp"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <random>

#include "mc_seed.hpp"
#include "world_gen.hpp"

namespace worldselect {
namespace {

constexpr std::uint32_t kGray = 0xffa0a0a0u;
constexpr std::uint32_t kYellow = 0xffffff55u;
constexpr std::uint32_t kRed = 0xffff5555u;
constexpr std::uint32_t kBackground = 0xff202428u;
constexpr std::size_t kMaxNameLength = 32;
constexpr std::size_t kMaxSeedLength = 32;
constexpr int kLineHeight = 12;
constexpr int kTitleAboveCenter = 80; // the menu starts this far above the screen center
constexpr int kTopMargin = 8;

bool isPrintableAscii(unsigned codepoint) { return codepoint >= 0x20u && codepoint <= 0x7eu; }

char toLower(char c) { return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c); }

/** Whether `c` (lowercase) may appear in a world's folder name: letters, digits, '-' and '_'. */
bool isFolderSafe(char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_'; }

/** Display name of a world type: "Default", "Minecraft". */
std::string typeLabel(worldgen::WorldType type) {
  std::string label(worldgen::typeName(type));
  label[0] = static_cast<char>(label[0] - 'a' + 'A');
  return label;
}

} // namespace

std::string describe(const std::optional<save::WorldInfo> &info) {
  const auto type = static_cast<worldgen::WorldType>(info ? info->type : 0);
  if (type != worldgen::WorldType::Minecraft) {
    return typeLabel(worldgen::WorldType::Default);
  }
  return typeLabel(type) + ", seed " + std::to_string(info->seed);
}

std::int64_t randomSeed() {
  std::random_device device;
  return static_cast<std::int64_t>((static_cast<std::uint64_t>(device()) << 32u) | device());
}

Menu::Menu() : worlds(save::listWorlds()) {
  for (const std::string &world : worlds) {
    descriptions.push_back(describe(save::readWorldInfo(save::worldDirectory(world))));
  }
}

void Menu::key(int key) {
  if (chosen) {
    return;
  }
  if (creating) {
    createFormKey(key);
  } else {
    worldListKey(key);
  }
}

void Menu::worldListKey(int key) {
  const int count = static_cast<int>(worlds.size()) + 1; // + "New world"
  if (key == GLFW_KEY_UP) {
    selected = (selected + count - 1) % count;
  } else if (key == GLFW_KEY_DOWN) {
    selected = (selected + 1) % count;
  } else if (key == GLFW_KEY_ENTER || key == GLFW_KEY_KP_ENTER) {
    if (selected < static_cast<int>(worlds.size())) {
      chosen = Choice{.name = worlds[static_cast<std::size_t>(selected)], .create = std::nullopt};
    } else {
      creating = true;
      field = kName;
      error.clear();
    }
  }
}

void Menu::createFormKey(int key) {
  switch (key) {
  case GLFW_KEY_ESCAPE:
    creating = false;
    error.clear();
    break;
  case GLFW_KEY_UP:
    field = (field + kFieldCount - 1) % kFieldCount;
    break;
  case GLFW_KEY_DOWN:
  case GLFW_KEY_TAB:
    field = (field + 1) % kFieldCount;
    break;
  case GLFW_KEY_LEFT:
  case GLFW_KEY_RIGHT:
    if (field == kType) {
      const int types = static_cast<int>(worldgen::kWorldTypes.size());
      typeIndex = (typeIndex + (key == GLFW_KEY_LEFT ? types - 1 : 1)) % types;
    }
    break;
  case GLFW_KEY_BACKSPACE: {
    std::string *text = field == kName ? &name : (field == kSeed ? &seedText : nullptr);
    if (text != nullptr && !text->empty()) {
      text->pop_back();
    }
    break;
  }
  case GLFW_KEY_ENTER:
  case GLFW_KEY_KP_ENTER:
    if (field == kCreate) {
      createWorld();
    } else {
      field = (field + 1) % kFieldCount;
    }
    break;
  default:
    break;
  }
}

void Menu::character(unsigned codepoint) {
  if (!creating || chosen || !isPrintableAscii(codepoint)) {
    return; // printable ASCII only (the GUI font)
  }
  const char c = static_cast<char>(codepoint);
  if (field == kName && name.size() < kMaxNameLength) {
    // Folder-safe names, lowercase; spaces become '_'.
    const char lower = toLower(c);
    if (isFolderSafe(lower)) {
      name.push_back(lower);
    } else if (lower == ' ') {
      name.push_back('_');
    }
  } else if (field == kSeed && seedText.size() < kMaxSeedLength) {
    seedText.push_back(c);
  }
}

void Menu::createWorld() {
  if (name.empty()) {
    error = "Enter a name";
    field = kName;
    return;
  }
  if (std::ranges::find(worlds, name) != worlds.end()) {
    error = "A world named " + name + " exists";
    field = kName;
    return;
  }
  save::WorldInfo info;
  info.type = static_cast<std::uint8_t>(worldgen::kWorldTypes[static_cast<std::size_t>(typeIndex)]);
  info.seed = seedText.empty() ? randomSeed() : mcseed::seedFromText(seedText);
  info.seeded = 1;
  chosen = Choice{.name = name, .create = info};
}

// Lines of centered text going down the screen.
struct Menu::Lines {
  gui::Batch &batch;
  const gui::Font &font;
  int centerX;
  int y;

  void line(std::string_view text, std::uint32_t color) {
    batch.centeredText(font, text, centerX, y, color);
    y += kLineHeight;
  }
  void gap() { y += kLineHeight / 2; }
};

void Menu::draw(gui::Batch &batch, const gui::Context &context) const {
  batch.fill(0, 0, batch.width(), batch.height(), kBackground);
  Lines lines{.batch = batch,
              .font = *context.font,
              .centerX = batch.width() / 2,
              .y = std::max(batch.height() / 2 - kTitleAboveCenter, kTopMargin)};
  if (creating) {
    drawCreateForm(lines);
  } else {
    drawWorldList(lines);
  }
}

void Menu::drawWorldList(Lines &lines) const {
  lines.line("Select World", gui::kWhite);
  lines.gap();
  for (std::size_t i = 0; i <= worlds.size(); ++i) {
    const bool isNew = i == worlds.size();
    const std::string label = isNew ? "[ New world ]" : worlds[i] + "  (" + descriptions[i] + ")";
    const bool active = static_cast<int>(i) == selected;
    lines.line(active ? "> " + label + " <" : label, active ? kYellow : (isNew ? kGray : gui::kWhite));
  }
  lines.gap();
  lines.line("Up/Down: choose   Enter: play", kGray);
}

void Menu::drawCreateForm(Lines &lines) const {
  const auto worldType = worldgen::kWorldTypes[static_cast<std::size_t>(typeIndex)];
  const std::string cursor = "_";
  const std::string seedLabel =
      seedText.empty() && field != kSeed ? std::string("(random)") : seedText + (field == kSeed ? cursor : "");
  const std::string fields[kFieldCount] = {"Name: " + name + (field == kName ? cursor : ""),
                                           "Type: < " + typeLabel(worldType) + " >", "Seed: " + seedLabel,
                                           "[ Create ]"};
  lines.line("Create World", gui::kWhite);
  lines.gap();
  for (int f = 0; f < kFieldCount; ++f) {
    lines.line(f == field ? "> " + fields[f] + " <" : fields[f], f == field ? kYellow : gui::kWhite);
  }
  lines.gap();
  if (!error.empty()) {
    lines.line(error, kRed);
  }
  lines.line("Up/Down: field   Left/Right: type   Enter: next / create   Esc: back", kGray);
}

} // namespace worldselect
