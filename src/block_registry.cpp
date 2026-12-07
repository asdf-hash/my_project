#include "block_registry.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace blocks {
namespace {

using FaceMask = std::uint32_t; // bit i = face i

constexpr FaceMask kAllFaces = 0b111111u;

/**
 * Map a face selector name (all, side, top, bottom, positive_x, ...) to its face mask.
 *
 * @return the mask, or std::nullopt for an unknown name.
 */
std::optional<FaceMask> parseFaceSelector(std::string_view selector) {
  static constexpr std::pair<std::string_view, FaceMask> selectors[] = {
      {"all", kAllFaces},      {"side", 0b110011u},     {"top", 1u << 2},        {"bottom", 1u << 3},
      {"positive_x", 1u << 0}, {"negative_x", 1u << 1}, {"positive_y", 1u << 2}, {"negative_y", 1u << 3},
      {"positive_z", 1u << 4}, {"negative_z", 1u << 5},
  };
  for (const auto &[name, mask] : selectors) {
    if (name == selector) {
      return mask;
    }
  }
  return std::nullopt;
}

/**
 * Map a `lod_<face selector>` key (lod_all, lod_side, ...) to its face mask.
 *
 * @return the mask, or std::nullopt for any other key.
 */
std::optional<FaceMask> parseLodFaceSelector(std::string_view key) {
  constexpr std::string_view prefix = "lod_";
  if (!key.starts_with(prefix)) {
    return std::nullopt;
  }
  return parseFaceSelector(key.substr(prefix.size()));
}

/** Strip leading and trailing whitespace. */
std::string_view trim(std::string_view value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) {
    return {};
  }
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

/** Remove one pair of surrounding double quotes, if present. */
std::string_view unquote(std::string_view text) {
  if (text.size() >= 2 && text.front() == '"' && text.back() == '"') {
    return text.substr(1, text.size() - 2);
  }
  return text;
}

/** Default display name of a block: its words title-cased ("oak_log" -> "Oak Log"). */
std::string titleCase(std::string_view name) {
  std::string display(name);
  for (std::size_t i = 0; i < display.size(); ++i) {
    if (display[i] == '_') {
      display[i] = ' ';
    }
    if (i == 0 || display[i - 1] == ' ') {
      display[i] = static_cast<char>(std::toupper(static_cast<unsigned char>(display[i])));
    }
  }
  return display;
}

/** Split on spaces / tabs, dropping empty words. */
std::vector<std::string_view> splitWords(std::string_view value) {
  std::vector<std::string_view> words;
  while (!(value = trim(value)).empty()) {
    const auto end = value.find_first_of(" \t");
    words.push_back(value.substr(0, end));
    value = end == std::string_view::npos ? std::string_view{} : value.substr(end);
  }
  return words;
}

// Line-oriented parser for blocks.txt: `[name]` headers followed by `key = value` lines; `#` starts a comment.
class Parser {
public:
  Parser(std::string path, std::string textureDirectory)
      : path_(std::move(path)), textureDirectory_(std::move(textureDirectory)) {}

  /**
   * Parse the whole file.
   *
   * @return the filled registry; throws std::runtime_error on open failure, syntax errors or no blocks.
   */
  Registry parse() {
    std::ifstream file(path_);
    if (!file) {
      throw std::runtime_error("failed to open block definitions: " + path_);
    }

    std::string line;
    while (std::getline(file, line)) {
      ++lineNumber_;
      std::string_view content = line;
      content = trim(content.substr(0, content.find('#')));
      if (content.empty()) {
        continue;
      }
      if (content.front() == '[') {
        beginBlock(content);
      } else {
        parseProperty(content);
      }
    }
    finishBlock();

    if (registry_.blocks.empty()) {
      throw std::runtime_error("no blocks defined in " + path_);
    }
    resolveDrops();
    return std::move(registry_);
  }

private:
  /** Turn each block's `drops` name into Block::dropId (`drops` may name a block defined later in the file). */
  void resolveDrops() {
    for (std::size_t i = 0; i < registry_.blocks.size(); ++i) {
      Block &block = registry_.blocks[i];
      const std::string &drops = dropNames_[i];
      if (drops.empty()) {
        block.dropId = block.id;
      } else if (drops == "none") {
        block.dropsNothing = true;
      } else {
        const auto it = std::ranges::find_if(registry_.blocks, [&](const Block &b) { return b.name == drops; });
        if (it == registry_.blocks.end()) {
          throw std::runtime_error(path_ + ": block '" + block.name + "' drops unknown block '" + drops + "'");
        }
        block.dropId = it->id;
      }
    }
  }

  /** Throw a std::runtime_error prefixed with the current file:line. */
  [[noreturn]] void fail(const std::string &message) const {
    throw std::runtime_error(path_ + ":" + std::to_string(lineNumber_) + ": " + message);
  }

  /**
   * Validate the previous block and start a new one.
   *
   * @param header Trimmed `[block_name]` line.
   */
  void beginBlock(std::string_view header) {
    finishBlock();
    if (header.back() != ']') {
      fail("expected [block_name]");
    }
    const std::string name(trim(header.substr(1, header.size() - 2)));
    if (name.empty()) {
      fail("empty block name");
    }
    if (std::ranges::any_of(registry_.blocks, [&](const Block &block) { return block.name == name; })) {
      fail("duplicate block '" + name + "'");
    }
    registry_.blocks.push_back({.name = name, .displayName = titleCase(name)});
    dropNames_.emplace_back();
    definedFaces_ = 0;
    hasLodTint_ = false;
    blockLine_ = lineNumber_;
  }

  /** Assign the current block its ID and validate it (all faces textured, fluid rules, lod_tint use). */
  void finishBlock() {
    if (registry_.blocks.empty()) {
      return;
    }
    Block &block = registry_.blocks.back();
    const auto blockError = [&](const std::string &message) {
      return std::runtime_error(path_ + ":" + std::to_string(blockLine_) + ": " + message);
    };
    if (block.opaque) {
      if (opaqueCount_ >= kMaxOpaqueBlocks) {
        throw blockError("too many opaque blocks (max " + std::to_string(kMaxOpaqueBlocks) + ")");
      }
      block.id = static_cast<std::uint32_t>(opaqueCount_++);
    } else {
      if (nonOpaqueCount_ >= kMaxNonOpaqueBlocks) {
        throw blockError("too many non-opaque blocks (max " + std::to_string(kMaxNonOpaqueBlocks) + ")");
      }
      block.id = kNonOpaqueBit + static_cast<std::uint32_t>(nonOpaqueCount_++);
    }
    if (block.fluid != Fluid::None && block.opaque) {
      throw blockError("block '" + block.name + "' is a fluid, so it must set opaque = false");
    }
    if (definedFaces_ != kAllFaces) {
      throw blockError("block '" + block.name + "' must give every face a texture (use all/side/top/bottom)");
    }
    if (hasLodTint_ && std::ranges::none_of(block.faces, [](const Face &face) { return face.hasLodTexture; })) {
      throw blockError("block '" + block.name + "' sets lod_tint without any lod_<face> texture");
    }
  }

  /**
   * Apply one `key = value` line to the current block.
   *
   * @param content Trimmed line with any comment removed.
   */
  void parseProperty(std::string_view content) {
    if (registry_.blocks.empty()) {
      fail("property outside of a [block] section");
    }
    const auto separator = content.find('=');
    if (separator == std::string_view::npos) {
      fail("expected key = value");
    }
    const std::string_view key = trim(content.substr(0, separator));
    const std::string_view value = trim(content.substr(separator + 1));
    if (value.empty()) {
      fail("missing value for '" + std::string(key) + "'");
    }
    Block &block = registry_.blocks.back();

    if (const auto faces = parseFaceSelector(key)) {
      const std::uint32_t texture = textureIndex(value);
      forEachFace(*faces, block, [&](Face &face) { face.texture = texture; });
      definedFaces_ |= *faces;
    } else if (const auto lodFaces = parseLodFaceSelector(key)) {
      const std::uint32_t texture = textureIndex(value);
      forEachFace(*lodFaces, block, [&](Face &face) {
        face.lodTexture = texture;
        face.hasLodTexture = true;
      });
    } else if (key == "lod_tint") {
      parseColor(key, value, block.lodTint);
      hasLodTint_ = true;
    } else if (key == "frame_time") {
      block.frameTime = parseNumber(
          value, [](float seconds) { return seconds > 0.0f; }, "frame_time expects a positive number of seconds");
    } else if (key == "hardness") {
      block.hardness =
          parseNumber(value, [](float hardness) { return hardness >= 0.0f; }, "hardness expects a non-negative number");
    } else if (key == "requires_tool") {
      block.requiresTool = parseBool(key, value);
    } else if (key == "density") {
      block.density = parseNumber(
          value, [](float density) { return density > 0.0f; }, "density expects a positive number (kg/m^3)");
    } else if (key == "display_name") {
      const std::string_view text = unquote(value);
      if (text.empty()) {
        fail("display_name expects a name");
      }
      block.displayName = std::string(text);
    } else if (key == "category") {
      if (std::ranges::find(kCategories, value) == kCategories.end()) {
        fail("unknown category '" + std::string(value) + "'");
      }
      block.category = std::string(value);
    } else if (key == "creative") {
      block.creative = parseBool(key, value);
    } else if (key == "drops") {
      dropNames_.back() = std::string(value);
    } else if (key == "far_tint") {
      parseColor(key, value, block.farTint);
    } else if (key == "tint") {
      parseColor(key, value, block.tint);
    } else if (key == "fluid") {
      if (value == "none") {
        block.fluid = Fluid::None;
      } else if (value == "ocean") {
        block.fluid = Fluid::Ocean;
      } else {
        fail("fluid expects none or ocean");
      }
    } else if (key == "opaque") {
      block.opaque = parseBool(key, value);
    } else if (key == "random_rotation") {
      for (const std::string_view word : splitWords(value)) {
        const auto wordFaces = parseFaceSelector(word);
        if (!wordFaces) {
          fail("unknown face '" + std::string(word) + "' in random_rotation");
        }
        forEachFace(*wordFaces, block, [](Face &face) { face.randomRotation = true; });
      }
    } else {
      fail("unknown key '" + std::string(key) + "'");
    }
  }

  /**
   * Parse a number that must make up the whole value.
   *
   * @param valid Range check on the parsed number (comparisons are false for NaN, so it rejects "nan").
   * @param message Error reported when the value is not a number or fails `valid`.
   */
  template <typename Valid> float parseNumber(std::string_view value, Valid valid, const std::string &message) const {
    float number = 0.0f;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number);
    if (error != std::errc{} || end != value.data() + value.size() || !valid(number)) {
      fail(message);
    }
    return number;
  }

  /**
   * Parse `true` or `false`.
   *
   * @param key Property name, for error messages.
   */
  bool parseBool(std::string_view key, std::string_view value) const {
    if (value != "true" && value != "false") {
      fail(std::string(key) + " expects true or false");
    }
    return value == "true";
  }

  /**
   * Parse three space-separated numbers ("r g b") into `color`.
   *
   * @param key Property name, for error messages.
   */
  void parseColor(std::string_view key, std::string_view value, std::array<float, 3> &color) const {
    const auto words = splitWords(value);
    if (words.size() != 3) {
      fail(std::string(key) + " expects three numbers (r g b)");
    }
    for (std::size_t i = 0; i < 3; ++i) {
      const auto [end, error] = std::from_chars(words[i].data(), words[i].data() + words[i].size(), color[i]);
      if (error != std::errc{} || end != words[i].data() + words[i].size()) {
        fail("invalid number '" + std::string(words[i]) + "' in " + std::string(key));
      }
    }
  }

  /**
   * Call `fn` on each face of `block` selected by `faces`.
   *
   * @param faces Bit i selects face i.
   */
  template <typename Fn> static void forEachFace(FaceMask faces, Block &block, Fn &&fn) {
    for (std::size_t i = 0; i < kFaceCount; ++i) {
      if (faces & (1u << i)) {
        fn(block.faces[i]);
      }
    }
  }

  /**
   * Intern a texture path (textureDirectory_ + name).
   *
   * @return index into Registry::texturePaths, adding the path on first use.
   */
  std::uint32_t textureIndex(std::string_view name) {
    const std::string texturePath = textureDirectory_ + std::string(name);
    const auto [it, inserted] =
        textureIndices_.emplace(texturePath, static_cast<std::uint32_t>(registry_.texturePaths.size()));
    if (inserted) {
      registry_.texturePaths.push_back(texturePath);
    }
    return it->second;
  }

  std::string path_;
  std::string textureDirectory_;
  Registry registry_;
  std::unordered_map<std::string, std::uint32_t> textureIndices_;
  std::size_t lineNumber_ = 0;
  std::size_t blockLine_ = 0; // header line of the current block, for its errors
  FaceMask definedFaces_ = 0; // faces of the current block given a texture so far
  bool hasLodTint_ = false;
  std::size_t opaqueCount_ = 0;
  std::size_t nonOpaqueCount_ = 0;
  std::vector<std::string> dropNames_; // per block: blocks.txt `drops` (empty = itself)
};

} // namespace

std::uint32_t Registry::idOf(std::string_view name) const {
  const auto it = std::ranges::find_if(blocks, [&](const Block &block) { return block.name == name; });
  if (it == blocks.end()) {
    throw std::runtime_error("unknown block '" + std::string(name) + "'");
  }
  return it->id;
}

std::uint32_t Registry::maxId() const {
  std::uint32_t id = 0;
  for (const Block &block : blocks) {
    id = std::max(id, block.id);
  }
  return id;
}

Registry loadRegistry(const std::string &path, const std::string &textureDirectory) {
  return Parser(path, textureDirectory).parse();
}

} // namespace blocks
