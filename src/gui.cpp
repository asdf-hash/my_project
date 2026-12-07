#include "gui.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gui {

namespace {

constexpr int kFontGridCells = 16; // the font image is a 16 x 16 grid of glyphs
constexpr int kFontGlyphs = kFontGridCells * kFontGridCells;
constexpr std::uint8_t kSpaceAdvance = 4;
constexpr int kItemSize = 16; // item and block icons, in GUI pixels
constexpr double kScreenPixelsPerScale = 333.0; // window height per step of the automatic GUI scale
constexpr std::uint32_t kAqua = 0xff55ffffu;

// Vanilla Gui HUD layout, in GUI pixels.
constexpr int kHotbarHalfWidth = 91;
constexpr int kHotbarHeight = 22;
constexpr int kHotbarSlotSpacing = 20;
constexpr int kStatusIcons = 10; // hearts, and hunger icons
constexpr int kStatusIconSpacing = 8;
constexpr int kStatusRowHeight = 39; // hearts and hunger row, above the bottom

constexpr std::string_view kSpriteNames[] = {
    // HUD
    "sprites/hud/hotbar",
    "sprites/hud/hotbar_selection",
    "sprites/hud/hotbar_offhand_left",
    "sprites/hud/hotbar_offhand_right",
    "sprites/hud/experience_bar_background",
    "sprites/hud/food_empty",
    "sprites/hud/food_half",
    "sprites/hud/food_full",
    "sprites/hud/heart/container",
    "sprites/hud/heart/container_blinking",
    "sprites/hud/heart/full",
    "sprites/hud/heart/half",
    // Game mode switcher
    "container/gamemode_switcher",
    "sprites/gamemode_switcher/slot",
    "sprites/gamemode_switcher/selection",
    // Inventory screens
    "container/inventory",
    "container/creative_inventory/tab_items",
    "container/creative_inventory/tab_item_search",
    "container/creative_inventory/tab_inventory",
    "sprites/container/creative_inventory/scroller",
    "sprites/container/creative_inventory/scroller_disabled",
    "sprites/container/creative_inventory/tab_top_selected_1",
    "sprites/container/creative_inventory/tab_top_selected_2",
    "sprites/container/creative_inventory/tab_top_selected_3",
    "sprites/container/creative_inventory/tab_top_selected_4",
    "sprites/container/creative_inventory/tab_top_selected_5",
    "sprites/container/creative_inventory/tab_top_selected_6",
    "sprites/container/creative_inventory/tab_top_selected_7",
    "sprites/container/creative_inventory/tab_top_unselected_1",
    "sprites/container/creative_inventory/tab_top_unselected_2",
    "sprites/container/creative_inventory/tab_top_unselected_3",
    "sprites/container/creative_inventory/tab_top_unselected_4",
    "sprites/container/creative_inventory/tab_top_unselected_5",
    "sprites/container/creative_inventory/tab_top_unselected_6",
    "sprites/container/creative_inventory/tab_top_unselected_7",
    "sprites/container/creative_inventory/tab_bottom_selected_1",
    "sprites/container/creative_inventory/tab_bottom_selected_2",
    "sprites/container/creative_inventory/tab_bottom_selected_3",
    "sprites/container/creative_inventory/tab_bottom_selected_4",
    "sprites/container/creative_inventory/tab_bottom_selected_5",
    "sprites/container/creative_inventory/tab_bottom_selected_6",
    "sprites/container/creative_inventory/tab_bottom_selected_7",
    "sprites/container/creative_inventory/tab_bottom_unselected_1",
    "sprites/container/creative_inventory/tab_bottom_unselected_2",
    "sprites/container/creative_inventory/tab_bottom_unselected_3",
    "sprites/container/creative_inventory/tab_bottom_unselected_4",
    "sprites/container/creative_inventory/tab_bottom_unselected_5",
    "sprites/container/creative_inventory/tab_bottom_unselected_6",
    "sprites/container/creative_inventory/tab_bottom_unselected_7",
    "sprites/container/slot_highlight_back",
    "sprites/container/slot_highlight_front",
    "sprites/container/slot/helmet",
    "sprites/container/slot/chestplate",
    "sprites/container/slot/leggings",
    "sprites/container/slot/boots",
    "sprites/container/slot/shield",
    "sprites/tooltip/background",
    "sprites/tooltip/frame",
};

bool isJsonSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
bool isDigit(char c) { return c >= '0' && c <= '9'; }

/** Integer value after `"key":` in a JSON text, or `fallback`. */
int jsonInt(std::string_view json, std::string_view key, int fallback) {
  const std::string quoted = "\"" + std::string(key) + "\"";
  std::size_t at = json.find(quoted);
  if (at == std::string_view::npos) {
    return fallback;
  }
  at = json.find(':', at + quoted.size());
  if (at == std::string_view::npos) {
    return fallback;
  }
  ++at;
  while (at < json.size() && isJsonSpace(json[at])) {
    ++at;
  }
  int value = 0;
  bool any = false;
  while (at < json.size() && isDigit(json[at])) {
    value = value * 10 + (json[at] - '0');
    any = true;
    ++at;
  }
  return any ? value : fallback;
}

/**
 * Width of the glyph in the cell at (cellX, cellY): one past its rightmost column with any alpha, 0 if empty.
 *
 * @param rgba Image pixels, 4 bytes each.
 */
int glyphWidth(const std::uint8_t *rgba, int width, int height, int cellX, int cellY, int cell) {
  constexpr std::size_t kAlphaByte = 3;
  for (int x = cell - 1; x >= 0; --x) {
    for (int y = 0; y < cell && cellY + y < height; ++y) {
      const std::size_t pixel = static_cast<std::size_t>(cellY + y) * static_cast<std::size_t>(width) +
                                static_cast<std::size_t>(cellX + x);
      if (rgba[pixel * 4u + kAlphaByte] != 0) {
        return x + 1;
      }
    }
  }
  return 0;
}

} // namespace

void parseScaling(std::string_view mcmeta, Sprite &sprite) {
  if (mcmeta.find("\"scaling\"") == std::string_view::npos) {
    return;
  }
  if (mcmeta.find("\"nine_slice\"") != std::string_view::npos) {
    sprite.scaling = Scaling::NineSlice;
    sprite.border = jsonInt(mcmeta, "border", 0);
    sprite.stretchInner = mcmeta.find("\"stretch_inner\": true") != std::string_view::npos ||
                          mcmeta.find("\"stretch_inner\":true") != std::string_view::npos;
  } else if (mcmeta.find("\"tile\"") != std::string_view::npos) {
    sprite.scaling = Scaling::Tile;
  }
}

std::span<const std::string_view> spriteNames() { return kSpriteNames; }

const Sprite &Sprites::operator[](std::string_view name) const {
  const auto it = byName.find(std::string(name));
  if (it == byName.end()) {
    throw std::runtime_error("GUI sprite not loaded: " + std::string(name));
  }
  return it->second;
}

Font Font::fromPixels(const std::uint8_t *rgba, int width, int height, std::uint32_t texture) {
  Font font;
  font.texture = texture;
  font.cellSize = width / kFontGridCells;
  const int cell = font.cellSize;
  for (int c = 0; c < kFontGlyphs; ++c) {
    const int cellX = (c % kFontGridCells) * cell;
    const int cellY = (c / kFontGridCells) * cell;
    font.advance[static_cast<std::size_t>(c)] =
        static_cast<std::uint8_t>(glyphWidth(rgba, width, height, cellX, cellY, cell) + 1);
  }
  font.advance[' '] = kSpaceAdvance;
  return font;
}

int Font::width(std::string_view text) const {
  int total = 0;
  for (const char c : text) {
    total += advance[static_cast<unsigned char>(c)];
  }
  return total;
}

int guiScale(int screenHeight) {
  return std::max(1, static_cast<int>(std::lround(screenHeight / kScreenPixelsPerScale)));
}

void Batch::begin(int screenWidth, int screenHeight, int scale) {
  quadList.clear();
  guiScaleFactor = std::max(scale, 1);
  guiWidth = (screenWidth + guiScaleFactor - 1) / guiScaleFactor;
  guiHeight = (screenHeight + guiScaleFactor - 1) / guiScaleFactor;
}

glm::vec4 Batch::screenRect(int x, int y, int w, int h) const {
  const auto s = static_cast<float>(guiScaleFactor);
  return {static_cast<float>(x) * s, static_cast<float>(y) * s, static_cast<float>(w) * s, static_cast<float>(h) * s};
}

void Batch::emit(const Sprite &sprite, int x, int y, int w, int h, int u, int v, int sw, int sh, bool tile,
                 std::uint32_t color) {
  if (w <= 0 || h <= 0 || sw <= 0 || sh <= 0) {
    return;
  }
  quadList.push_back(Quad{
      .rect = screenRect(x, y, w, h),
      .source = {static_cast<float>(u), static_cast<float>(v), static_cast<float>(sw), static_cast<float>(sh)},
      .extent = {static_cast<float>(tile ? w : sw), static_cast<float>(tile ? h : sh), 0.0f, 0.0f},
      .texture = sprite.texture,
      .color = color,
      .kind = kSprite,
      .extra = 0});
}

void Batch::sprite(const Sprite &sprite, int x, int y, std::uint32_t argb) {
  emit(sprite, x, y, sprite.width, sprite.height, 0, 0, sprite.width, sprite.height, false, packArgb(argb));
}

void Batch::sprite(const Sprite &sprite, int x, int y, int w, int h, std::uint32_t argb) {
  const std::uint32_t color = packArgb(argb);
  if (sprite.scaling == Scaling::Tile) {
    emit(sprite, x, y, w, h, 0, 0, sprite.width, sprite.height, true, color);
    return;
  }
  if (sprite.scaling != Scaling::NineSlice || (w == sprite.width && h == sprite.height)) {
    emit(sprite, x, y, w, h, 0, 0, sprite.width, sprite.height, false, color);
    return;
  }
  // Nine-slice: corners 1:1, edges and center tiled (or stretched with stretch_inner). Borders shrink when the
  // destination is smaller than two borders.
  const int bx = std::min(sprite.border, w / 2);
  const int by = std::min(sprite.border, h / 2);
  const int innerW = w - 2 * bx;
  const int innerH = h - 2 * by;
  const int srcInnerW = sprite.width - 2 * sprite.border;
  const int srcInnerH = sprite.height - 2 * sprite.border;
  const bool tile = !sprite.stretchInner;
  const int sb = sprite.border;
  const int rightU = sprite.width - bx;
  const int bottomV = sprite.height - by;
  // Corners.
  emit(sprite, x, y, bx, by, 0, 0, bx, by, false, color);
  emit(sprite, x + w - bx, y, bx, by, rightU, 0, bx, by, false, color);
  emit(sprite, x, y + h - by, bx, by, 0, bottomV, bx, by, false, color);
  emit(sprite, x + w - bx, y + h - by, bx, by, rightU, bottomV, bx, by, false, color);
  // Edges.
  emit(sprite, x + bx, y, innerW, by, sb, 0, srcInnerW, by, tile, color);
  emit(sprite, x + bx, y + h - by, innerW, by, sb, bottomV, srcInnerW, by, tile, color);
  emit(sprite, x, y + by, bx, innerH, 0, sb, bx, srcInnerH, tile, color);
  emit(sprite, x + w - bx, y + by, bx, innerH, rightU, sb, bx, srcInnerH, tile, color);
  // Center.
  emit(sprite, x + bx, y + by, innerW, innerH, sb, sb, srcInnerW, srcInnerH, tile, color);
}

void Batch::region(const Sprite &sprite, int x, int y, int u, int v, int w, int h, std::uint32_t argb) {
  emit(sprite, x, y, w, h, u, v, w, h, false, packArgb(argb));
}

void Batch::fill(int x0, int y0, int x1, int y1, std::uint32_t argb) {
  if (x1 <= x0 || y1 <= y0) {
    return;
  }
  quadList.push_back(Quad{.rect = screenRect(x0, y0, x1 - x0, y1 - y0),
                          .source = {},
                          .extent = {},
                          .texture = 0,
                          .color = packArgb(argb),
                          .kind = kFill,
                          .extra = 0});
}

void Batch::blockIcon(const BlockIcon &icon, int x, int y) {
  if (!icon.valid) {
    return;
  }
  quadList.push_back(Quad{.rect = screenRect(x, y, kItemSize, kItemSize),
                          .source = {},
                          .extent = {},
                          .texture = icon.top,
                          .color = icon.tint,
                          .kind = kBlockIcon,
                          .extra = icon.side});
}

void Batch::emitGlyphs(const Font &font, std::string_view text, int x, int y, std::uint32_t color) {
  const int cell = font.cellSize;
  const Sprite fontSprite{
      .texture = font.texture, .width = cell * kFontGridCells, .height = cell * kFontGridCells};
  for (const char ch : text) {
    const auto c = static_cast<unsigned char>(ch);
    if (c != ' ') {
      emit(fontSprite, x, y, cell, cell, (c % kFontGridCells) * cell, (c / kFontGridCells) * cell, cell, cell, false,
           color);
    }
    x += font.advance[c];
  }
}

int Batch::text(const Font &font, std::string_view text, int x, int y, std::uint32_t argb, bool shadow) {
  if (shadow) {
    // Vanilla's shadow: a quarter of the color, one pixel down-right.
    const std::uint32_t shadowArgb = (argb & 0xff000000u) | ((argb & 0x00fcfcfcu) >> 2u);
    const int offset = static_cast<int>(kTextShadowOffset);
    emitGlyphs(font, text, x + offset, y + offset, packArgb(shadowArgb));
  }
  emitGlyphs(font, text, x, y, packArgb(argb));
  return font.width(text);
}

void Batch::centeredText(const Font &font, std::string_view text, int x, int y, std::uint32_t argb) {
  this->text(font, text, x - font.width(text) / 2, y, argb, true);
}

void Batch::item(const Context &context, const ItemStack &stack, int x, int y) {
  if (stack.empty() || stack.block >= context.icons.size()) {
    return;
  }
  blockIcon(context.icons[stack.block], x, y);
  if (stack.count > 1) {
    // Vanilla renderItemDecorations' offsets: right-aligned 2 px short of 19, baseline 6 + 3 below the slot top.
    const std::string count = std::to_string(stack.count);
    text(*context.font, count, x + 19 - 2 - context.font->width(count), y + 6 + 3, kWhite, true);
  }
}

void drawHud(Batch &batch, const Context &context, const HudState &state) {
  const Sprites &sprites = *context.sprites;
  const int centerX = batch.width() / 2;
  const int bottom = batch.height();
  // Hotbar, selection frame and offhand (vanilla Gui.renderItemHotbar).
  const int hotbarX = centerX - kHotbarHalfWidth;
  const int hotbarY = bottom - kHotbarHeight;
  const int itemY = bottom - kItemSize - 3;
  batch.sprite(sprites["sprites/hud/hotbar"], hotbarX, hotbarY);
  batch.sprite(sprites["sprites/hud/hotbar_selection"], hotbarX - 1 + state.selected * kHotbarSlotSpacing,
               hotbarY - 1);
  if (!state.offhand.empty()) {
    batch.sprite(sprites["sprites/hud/hotbar_offhand_left"], hotbarX - 29, bottom - 23);
  }
  for (int slot = 0; slot < static_cast<int>(state.hotbar.size()); ++slot) {
    batch.item(context, state.hotbar[static_cast<std::size_t>(slot)], hotbarX + slot * kHotbarSlotSpacing + 3, itemY);
  }
  if (!state.offhand.empty()) {
    batch.item(context, state.offhand, hotbarX - 26, itemY);
  }
  if (!state.survivalLike) {
    return;
  }
  // XP bar (no experience yet: background only).
  batch.sprite(sprites["sprites/hud/experience_bar_background"], hotbarX, bottom - 32 + 3);
  // Hearts (left) and hunger (right), row 39 above the bottom (vanilla Gui.renderPlayerHealth).
  const int rowY = bottom - kStatusRowHeight;
  const Sprite &container =
      sprites[state.hurtFlash ? "sprites/hud/heart/container_blinking" : "sprites/hud/heart/container"];
  for (int heart = 0; heart < kStatusIcons; ++heart) {
    const int x = hotbarX + heart * kStatusIconSpacing;
    batch.sprite(container, x, rowY);
    const int points = heart * 2; // half hearts before this one
    if (points + 1 < state.health) {
      batch.sprite(sprites["sprites/hud/heart/full"], x, rowY);
    } else if (points + 1 == state.health) {
      batch.sprite(sprites["sprites/hud/heart/half"], x, rowY);
    }
  }
  // Hunger: always full (no food yet), right to left.
  const int rightX = centerX + kHotbarHalfWidth;
  for (int icon = 0; icon < kStatusIcons; ++icon) {
    const int x = rightX - icon * kStatusIconSpacing - 9;
    batch.sprite(sprites["sprites/hud/food_empty"], x, rowY);
    batch.sprite(sprites["sprites/hud/food_full"], x, rowY);
  }
}

void drawGameModeSwitcher(Batch &batch, const Context &context, int selected, std::string_view title,
                          const std::array<std::uint16_t, 4> &iconBlocks) {
  const Sprites &sprites = *context.sprites;
  const int centerX = batch.width() / 2;
  const int centerY = batch.height() / 2;
  constexpr int kPanelWidth = 125;
  constexpr int kPanelHeight = 75;
  constexpr int kSlotSpacing = 31;
  const int slotY = centerY - 31;
  batch.region(sprites["container/gamemode_switcher"], centerX - 62, slotY - 27, 0, 0, kPanelWidth, kPanelHeight);
  batch.centeredText(*context.font, title, centerX, slotY - 20, kWhite);
  const int slots = static_cast<int>(iconBlocks.size());
  const int allSlotsWidth = slots * kSlotSpacing - 5;
  for (int slot = 0; slot < slots; ++slot) {
    const int x = centerX - allSlotsWidth / 2 + slot * kSlotSpacing;
    batch.sprite(sprites["sprites/gamemode_switcher/slot"], x, slotY);
    batch.item(context, ItemStack{.block = iconBlocks[static_cast<std::size_t>(slot)], .count = 1}, x + 5, slotY + 5);
    if (slot == selected) {
      batch.sprite(sprites["sprites/gamemode_switcher/selection"], x, slotY);
    }
  }
  // "[ F4 ] Next" with the key in aqua (vanilla debug.gamemodes.select_next).
  constexpr std::string_view key = "[ F4 ]";
  constexpr std::string_view rest = " Next";
  const Font &font = *context.font;
  const int x = centerX - (font.width(key) + font.width(rest)) / 2;
  const int keyWidth = batch.text(font, key, x, centerY + 5, kAqua, true);
  batch.text(font, rest, x + keyWidth, centerY + 5, kWhite, true);
}

} // namespace gui
