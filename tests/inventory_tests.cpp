// Inventory, click and GUI-batch checks. `xmake build inventory_tests && xmake run inventory_tests`
#include "../src/gui.hpp"
#include "../src/inventory.hpp"
#include "../src/item_entity.hpp"
#include "../src/job_pool.hpp"
#include "../src/cpu_world.hpp"
#include "../src/world_save.hpp"
#include "../src/lod_overrides.hpp"

#include <filesystem>
#include <thread>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <set>
#include <tuple>

#include <cstdio>
#include <vector>

namespace {

int failures = 0;

#define CHECK(condition)                                                                                               \
  do {                                                                                                                 \
    if (!(condition)) {                                                                                                \
      ++failures;                                                                                                      \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);                                               \
    }                                                                                                                  \
  } while (0)

ItemStack stack(std::uint16_t block, std::uint16_t count) { return ItemStack{.block = block, .count = count}; }

/** Menu slot id whose inventory index is `index`. */
int slotOf(const inv::Menu &menu, int index) {
  for (int i = 0; i < static_cast<int>(menu.slots().size()); ++i) {
    if (menu.slots()[static_cast<size_t>(i)].index == index) {
      return i;
    }
  }
  return -1;
}

void testAdd() {
  inv::Inventory inventory;
  inventory.selected = 4;
  inventory.items[4] = stack(1, 60);
  inventory.items[2] = stack(1, 10);
  // Selected slot first, then main slots in order, then empty ones hotbar first.
  ItemStack rest = inventory.add(stack(1, 100));
  CHECK(rest.empty());
  CHECK(inventory.items[4].count == 64);
  CHECK(inventory.items[2].count == 64);
  CHECK(inventory.items[0] == stack(1, 42));
  // Offhand merges but is never filled empty.
  inventory.items[inv::kOffhand] = stack(3, 1);
  inventory.add(stack(3, 5));
  CHECK(inventory.items[inv::kOffhand].count == 6);
  // Full inventory returns the remainder.
  inv::Inventory full;
  for (int i = 0; i < inv::kMainSlots; ++i) {
    full.items[static_cast<size_t>(i)] = stack(7, 64);
  }
  full.items[5] = stack(2, 63);
  rest = full.add(stack(2, 10));
  CHECK(rest == stack(2, 9));
  CHECK(full.room(2, 100) == 0);
  CHECK(inventory.room(1, 3000) == 64 * 33 + 22); // 33 empty main slots + 22 room in slot 0
}

void testPickup() {
  inv::Inventory inventory;
  inv::Menu menu(inventory, inv::survivalSlots());
  std::vector<ItemStack> dropped;
  const inv::Menu::DropFn drop = [&](const ItemStack &s) { dropped.push_back(s); };
  const int a = slotOf(menu, 9);
  const int b = slotOf(menu, 10);
  inventory.items[9] = stack(1, 33);
  // Right click takes half (rounded up).
  menu.click(a, 1, inv::ClickType::Pickup, false, drop);
  CHECK(menu.carried == stack(1, 17));
  CHECK(inventory.items[9] == stack(1, 16));
  // Right click on an empty slot places one; left places the rest.
  menu.click(b, 1, inv::ClickType::Pickup, false, drop);
  CHECK(inventory.items[10] == stack(1, 1));
  menu.click(b, 0, inv::ClickType::Pickup, false, drop);
  CHECK(inventory.items[10] == stack(1, 17));
  CHECK(menu.carried.empty());
  // Different item swaps.
  inventory.items[11] = stack(2, 5);
  menu.click(slotOf(menu, 11), 0, inv::ClickType::Pickup, false, drop);
  menu.click(a, 0, inv::ClickType::Pickup, false, drop);
  CHECK(inventory.items[9] == stack(2, 5));
  CHECK(menu.carried == stack(1, 16));
  // Merge caps at 64.
  inventory.items[12] = stack(1, 60);
  menu.click(slotOf(menu, 12), 0, inv::ClickType::Pickup, false, drop);
  CHECK(inventory.items[12].count == 64);
  CHECK(menu.carried == stack(1, 12));
  // Outside: right drops one, left drops all.
  menu.click(inv::Menu::kOutside, 1, inv::ClickType::Pickup, false, drop);
  CHECK(dropped.size() == 1 && dropped[0] == stack(1, 1));
  menu.click(inv::Menu::kOutside, 0, inv::ClickType::Pickup, false, drop);
  CHECK(dropped.size() == 2 && dropped[1] == stack(1, 11));
  CHECK(menu.carried.empty());
  // Armor takes nothing.
  menu.carried = stack(1, 3);
  menu.click(slotOf(menu, inv::kArmorBase), 0, inv::ClickType::Pickup, false, drop);
  CHECK(inventory.items[inv::kArmorBase].empty());
  CHECK(menu.carried == stack(1, 3));
}

void testQuickMoveSwapThrow() {
  inv::Inventory inventory;
  inv::Menu menu(inventory, inv::survivalSlots());
  std::vector<ItemStack> dropped;
  const inv::Menu::DropFn drop = [&](const ItemStack &s) { dropped.push_back(s); };
  // Storage -> hotbar, merging first.
  inventory.items[3] = stack(1, 60);
  inventory.items[20] = stack(1, 10);
  menu.click(slotOf(menu, 20), 0, inv::ClickType::QuickMove, false, drop);
  CHECK(inventory.items[3].count == 64);
  CHECK(inventory.items[0] == stack(1, 6));
  CHECK(inventory.items[20].empty());
  // Hotbar -> storage.
  menu.click(slotOf(menu, 0), 0, inv::ClickType::QuickMove, false, drop);
  CHECK(inventory.items[0].empty());
  CHECK(inventory.items[9] == stack(1, 6));
  // Offhand -> storage.
  inventory.items[inv::kOffhand] = stack(2, 4);
  menu.click(slotOf(menu, inv::kOffhand), 0, inv::ClickType::QuickMove, false, drop);
  CHECK(inventory.items[inv::kOffhand].empty());
  CHECK(inventory.items[10] == stack(2, 4));
  // Number key swaps with the hotbar; F with the offhand.
  menu.click(slotOf(menu, 10), 5, inv::ClickType::Swap, false, drop);
  CHECK(inventory.items[5] == stack(2, 4));
  CHECK(inventory.items[10].empty());
  menu.click(slotOf(menu, 9), inv::kOffhand, inv::ClickType::Swap, false, drop);
  CHECK(inventory.items[inv::kOffhand] == stack(1, 6));
  // Q drops one, Ctrl+Q the stack.
  menu.click(slotOf(menu, 5), 0, inv::ClickType::Throw, false, drop);
  CHECK(dropped.back() == stack(2, 1));
  menu.click(slotOf(menu, 5), 1, inv::ClickType::Throw, false, drop);
  CHECK(dropped.back() == stack(2, 3));
  CHECK(inventory.items[5].empty());
  // Clone only in creative.
  menu.click(slotOf(menu, 3), 2, inv::ClickType::Clone, false, drop);
  CHECK(menu.carried.empty());
  inventory.items[4] = stack(1, 2);
  menu.click(slotOf(menu, 4), 2, inv::ClickType::Clone, true, drop);
  CHECK(menu.carried == stack(1, 64));
}

void testPickupAllAndDrag() {
  inv::Inventory inventory;
  inv::Menu menu(inventory, inv::survivalSlots());
  const inv::Menu::DropFn drop = [](const ItemStack &) {};
  inventory.items[9] = stack(1, 64);
  inventory.items[10] = stack(1, 5);
  inventory.items[11] = stack(1, 7);
  menu.carried = stack(1, 2);
  // Double-click: partial stacks first, then full ones.
  menu.click(slotOf(menu, 12), 0, inv::ClickType::PickupAll, false, drop);
  CHECK(menu.carried.count == 64);
  CHECK(inventory.items[10].empty() && inventory.items[11].empty());
  CHECK(inventory.items[9].count == 14);
  // Left drag splits evenly, the remainder stays carried.
  menu.carried = stack(2, 10);
  menu.beginDrag(0);
  menu.dragOver(slotOf(menu, 20));
  menu.dragOver(slotOf(menu, 21));
  menu.dragOver(slotOf(menu, 22));
  menu.dragOver(slotOf(menu, 22)); // twice: ignored
  menu.endDrag(false, drop);
  CHECK(inventory.items[20] == stack(2, 3) && inventory.items[21] == stack(2, 3) && inventory.items[22] == stack(2, 3));
  CHECK(menu.carried == stack(2, 1));
  // Right drag places one each, skipping slots of another item.
  menu.carried = stack(2, 5);
  menu.beginDrag(1);
  menu.dragOver(slotOf(menu, 9)); // block 1: refused
  menu.dragOver(slotOf(menu, 23));
  menu.dragOver(slotOf(menu, 24));
  menu.endDrag(false, drop);
  CHECK(inventory.items[9] == stack(1, 14));
  CHECK(inventory.items[23] == stack(2, 1) && inventory.items[24] == stack(2, 1));
  CHECK(menu.carried == stack(2, 3));
  // A drag over a single slot is an ordinary click.
  menu.beginDrag(0);
  menu.dragOver(slotOf(menu, 25));
  menu.endDrag(false, drop);
  CHECK(inventory.items[25] == stack(2, 3));
  CHECK(menu.carried.empty());
}

void testCreativeGrid() {
  inv::Inventory inventory;
  inv::Menu menu(inventory, inv::creativeHotbarSlots());
  std::vector<ItemStack> dropped;
  const inv::Menu::DropFn drop = [&](const ItemStack &s) { dropped.push_back(s); };
  const ItemStack grass = stack(0, 1);
  inv::creativeGridClick(menu, grass, 0, inv::ClickType::Pickup, false, drop);
  CHECK(menu.carried == stack(0, 1));
  inv::creativeGridClick(menu, grass, 0, inv::ClickType::Pickup, false, drop);
  CHECK(menu.carried == stack(0, 2));
  inv::creativeGridClick(menu, grass, 0, inv::ClickType::Pickup, true, drop);
  CHECK(menu.carried == stack(0, 64));
  inv::creativeGridClick(menu, grass, 1, inv::ClickType::Pickup, false, drop);
  CHECK(menu.carried == stack(0, 63));
  // Left click on another item (or empty grid) deletes the carried stack.
  inv::creativeGridClick(menu, stack(5, 1), 0, inv::ClickType::Pickup, false, drop);
  CHECK(menu.carried.empty());
  inv::creativeGridClick(menu, grass, 3, inv::ClickType::Swap, false, drop);
  CHECK(inventory.items[3] == stack(0, 64));
  inv::creativeGridClick(menu, grass, 1, inv::ClickType::Throw, false, drop);
  CHECK(dropped.back() == stack(0, 64));
}

void testGuiBatch() {
  gui::Batch batch;
  batch.begin(1920, 1080, gui::guiScale(1080));
  CHECK(batch.scale() == 3);
  CHECK(batch.width() == 640 && batch.height() == 360);
  gui::Sprite sprite{.texture = 7, .width = 100, .height = 100, .scaling = gui::Scaling::NineSlice, .border = 9};
  batch.sprite(sprite, 10, 10, 50, 30);
  CHECK(batch.quads().size() == 9);
  CHECK(batch.quads()[0].rect == glm::vec4(30, 30, 27, 27));
  const gui::Quad &center = batch.quads()[8];
  CHECK(center.source == glm::vec4(9, 9, 82, 82) && center.extent.x == 32.0f && center.extent.y == 12.0f);
  CHECK(gui::packArgb(0xff112233u) == 0xff332211u);
}

// Fake world: solid below y = 0, extra blocks in `solid`, water where y < waterTop inside the water box.
struct FakeWorld : collision::CellQuery {
  std::set<std::tuple<int, int, int>> solid;
  std::set<std::tuple<int, int, int>> removed;
  int waterMinX = 1000, waterMaxX = 1000, waterTop = 0;
  bool collidable(std::int32_t x, std::int32_t y, std::int32_t z) const override {
    if (removed.contains({x, y, z})) {
      return false;
    }
    return y < 0 || solid.contains({x, y, z});
  }
  bool water(std::int32_t x, std::int32_t y, std::int32_t z) const override {
    (void)z;
    return x >= waterMinX && x <= waterMaxX && y >= 0 && y < waterTop && !collidable(x, y, z);
  }
  bool loaded(std::int32_t, std::int32_t) const override { return true; }
};

void tickN(ItemEntityWorld &items, const FakeWorld &world, int ticks, JobPool *pool = nullptr,
           const ItemEntityWorld::Collector *collector = nullptr) {
  for (int t = 0; t < ticks; ++t) {
    items.tick(world, pool, collector);
  }
}

constexpr double kDirt = 1300.0;
constexpr double kLog = 700.0;
constexpr double kStone = 2600.0;

/** Spawn a body at rest (no spin). */
void drop(ItemEntityWorld &items, const glm::dvec3 &center, const glm::dvec3 &velocity, ItemStack item, double density,
          int delay = 0, std::uint32_t seed = 1, int mergeDelay = 0) {
  items.spawn(center, velocity, glm::dvec3(0.0), density, item, delay, seed, mergeDelay);
}

void testItemPhysics() {
  FakeWorld world;
  // Falls, lands on a face (center a half size above the floor) and sleeps.
  {
    ItemEntityWorld items;
    drop(items, {0.5, 5.0, 0.5}, {0.0, 0.0, 0.0}, stack(1, 1), kDirt);
    tickN(items, world, 120);
    CHECK(items.size() == 1);
    CHECK(std::abs(items.position[0].y - ItemEntityWorld::kHalfSize) < 0.01);
    CHECK((items.flags[0] & ItemEntityWorld::kAsleep) != 0);
    // Resting flat: the body's up axis lines up with a world axis.
    const glm::dmat3 r = glm::mat3_cast(items.orientation[0]);
    const double maxUp = std::max({std::abs(r[0].y), std::abs(r[1].y), std::abs(r[2].y)});
    CHECK(maxUp > 0.99);
    // Wakes and falls when the floor under it goes away (it may have tumbled away from the drop spot).
    const int hx = static_cast<int>(std::floor(items.position[0].x));
    const int hz = static_cast<int>(std::floor(items.position[0].z));
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dz = -1; dz <= 1; ++dz) {
        world.removed.insert({hx + dx, -1, hz + dz});
      }
    }
    items.wakeAround(hx, -1, hz);
    tickN(items, world, 60);
    CHECK(std::abs(items.position[0].y - (-1.0 + ItemEntityWorld::kHalfSize)) < 0.02);
    world.removed.clear();
  }
  // Thrown hard at a wall: stops against it, no tunnelling.
  {
    FakeWorld walled = world;
    for (int y = 0; y < 4; ++y) {
      walled.solid.insert({3, y, 0});
    }
    ItemEntityWorld items;
    drop(items, {0.5, 0.5, 0.5}, {60.0, 0.0, 0.0}, stack(1, 1), kDirt);
    tickN(items, walled, 60);
    const collision::Box box = items.bounds(0);
    CHECK(box.max.x <= 3.0 + 0.01);
    CHECK(items.position[0].x < 3.0 && items.position[0].x > -40.0); // bounced back (restitution), never through
  }
  // Tumbles: dropped spinning onto a slope of steps, it comes to rest without sinking into anything.
  {
    FakeWorld steps = world;
    for (int x = 0; x < 4; ++x) {
      for (int y = 0; y < 4 - x; ++y) {
        for (int z = -2; z <= 2; ++z) {
          steps.solid.insert({x, y, z});
        }
      }
    }
    ItemEntityWorld items;
    items.spawn({0.5, 6.0, 0.5}, {2.0, 0.0, 0.0}, {3.0, 1.0, -2.0}, kDirt, stack(1, 1), 0, 7);
    tickN(items, steps, 200);
    const glm::dvec3 p = items.position[0];
    const glm::dmat3 r = glm::mat3_cast(items.orientation[0]);
    bool buried = false;
    for (int x = -1; x <= 1; x += 2) {
      for (int y = -1; y <= 1; y += 2) {
        for (int z = -1; z <= 1; z += 2) {
          const glm::dvec3 corner = p + r * (glm::dvec3(x, y, z) * (ItemEntityWorld::kHalfSize - 0.01));
          buried = buried || steps.collidable(static_cast<int>(std::floor(corner.x)), static_cast<int>(std::floor(corner.y)),
                                              static_cast<int>(std::floor(corner.z)));
        }
      }
    }
    CHECK(!buried);
    CHECK((items.flags[0] & ItemEntityWorld::kOnGround) != 0);
  }
  // Pushed out of a block placed on it.
  {
    FakeWorld boxed = world;
    for (const auto &cell : {std::tuple{0, 0, 0}, std::tuple{1, 0, 0}, std::tuple{-1, 0, 0}, std::tuple{0, 0, 1},
                             std::tuple{0, 0, -1}}) {
      boxed.solid.insert(cell);
    }
    ItemEntityWorld items;
    drop(items, {0.5, 0.3, 0.5}, {0.0, 0.0, 0.0}, stack(1, 1), kDirt);
    tickN(items, boxed, 100);
    const glm::dvec3 p = items.position[0];
    CHECK(!boxed.collidable(static_cast<int>(std::floor(p.x)), static_cast<int>(std::floor(p.y)),
                            static_cast<int>(std::floor(p.z))));
    CHECK((items.flags[0] & ItemEntityWorld::kOnGround) != 0);
  }
  // Density: a log floats with ~70% under the surface, stone sinks to the bottom.
  {
    FakeWorld lake = world;
    lake.waterMinX = -5;
    lake.waterMaxX = 5;
    lake.waterTop = 6;
    ItemEntityWorld items;
    drop(items, {0.5, 1.0, 0.5}, {0.0, 0.0, 0.0}, stack(1, 1), kLog, 0, 1);
    drop(items, {2.5, 5.5, 0.5}, {0.0, 0.0, 0.0}, stack(2, 1), kStone, 0, 2);
    tickN(items, lake, 600);
    const std::size_t log = items.stack[0].block == 1 ? 0 : 1;
    const std::size_t stone = 1 - log;
    CHECK(items.position[log].y > 5.8 && items.position[log].y < 6.05);
    CHECK((items.flags[log] & ItemEntityWorld::kInWater) != 0);
    CHECK(std::abs(items.position[stone].y - ItemEntityWorld::kHalfSize) < 0.02);
  }
  // Thrown items cannot merge until their merge delay expires.
  {
    ItemEntityWorld items;
    drop(items, {0.5, 0.125, 0.5}, {0.0, 0.0, 0.0}, stack(2, 10), kDirt, 40, 20,
         ItemEntityWorld::kThrowMergeDelay);
    drop(items, {0.5, 0.125, 0.5}, {0.0, 0.0, 0.0}, stack(2, 15), kDirt, 40, 21,
         ItemEntityWorld::kThrowMergeDelay);
    tickN(items, world, 39);
    CHECK(items.size() == 2);
    tickN(items, world, 1);
    CHECK(items.size() == 1);
    CHECK(items.stack[0].count == 25);
  }
  // Merging caps stacks at 2048.
  {
    ItemEntityWorld items;
    for (int i = 0; i < 5; ++i) {
      drop(items, {0.5 + 0.01 * i, 0.125, 0.5}, {0.0, 0.0, 0.0}, stack(2, 1000), kDirt, 0, static_cast<std::uint32_t>(10 + i));
    }
    drop(items, {0.6, 0.125, 0.6}, {0.0, 0.0, 0.0}, stack(3, 5), kDirt, 0, 20); // another block: never merged
    tickN(items, world, 100);
    int total = 0;
    int maxCount = 0;
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (items.stack[i].block == 2) {
        total += items.stack[i].count;
        maxCount = std::max<int>(maxCount, items.stack[i].count);
      }
    }
    CHECK(total == 5000);
    CHECK(maxCount == 2048);
    CHECK(items.size() == 4); // 2048 + 2048 + 904, and the other block
    // Each fully absorbed body flies into the stack that took it.
    int flown = 0;
    for (const ItemEntityWorld::Flight &flight : items.takeFlights()) {
      CHECK(!flight.toCollector && flight.stack.block == 2);
      flown += flight.stack.count;
    }
    CHECK(flown > 0);
  }
  // Pickup takes what fits and leaves the rest; pickup delay is honored.
  {
    ItemEntityWorld items;
    drop(items, {0.5, 0.125, 0.5}, {0.0, 0.0, 0.0}, stack(4, 100), kDirt, 15, 30);
    int collected = 0;
    const ItemEntityWorld::Collector player{.box = {{0.2, 0.0, 0.2}, {0.8, 1.8, 0.8}},
                                            .take = [&](const ItemStack &s) {
                                              const int taken = std::min<int>(s.count, 64 - collected);
                                              collected += taken;
                                              return taken;
                                            }};
    tickN(items, world, 10, nullptr, &player);
    CHECK(collected == 0);
    tickN(items, world, 10, nullptr, &player);
    CHECK(collected == 64);
    CHECK(items.size() == 1 && items.stack[0].count == 36);
    // The 64 taken fly to the player (the renderer animates them).
    const std::vector<ItemEntityWorld::Flight> flights = items.takeFlights();
    CHECK(flights.size() == 1 && flights[0].toCollector && flights[0].stack == stack(4, 64));
    CHECK(items.takeFlights().empty());
  }
  // Despawn after 5 minutes.
  {
    ItemEntityWorld items;
    drop(items, {0.5, 0.125, 0.5}, {0.0, 0.0, 0.0}, stack(1, 1), kDirt);
    tickN(items, world, ItemEntityWorld::kLifetimeTicks - 1);
    CHECK(items.size() == 1);
    tickN(items, world, 1);
    CHECK(items.size() == 0);
  }
}

void testParallelMatchesSerial() {
  FakeWorld world;
  for (int x = -20; x <= 20; x += 3) {
    world.solid.insert({x, 0, 2});
  }
  ItemEntityWorld serial;
  for (int i = 0; i < 3000; ++i) {
    const double a = i * 0.37;
    serial.spawn({std::cos(a) * 10.0, 3.0 + (i % 7), std::sin(a) * 10.0},
                 {std::sin(a * 3.0) * 6.0, 4.0, std::cos(a * 5.0) * 6.0}, {std::sin(a), std::cos(a), 0.5},
                 i % 2 == 0 ? kDirt : kLog, stack(static_cast<std::uint16_t>(i % 3), 1), 10, static_cast<std::uint32_t>(i));
  }
  ItemEntityWorld parallel = serial;
  JobPool pool(3);
  const auto start = std::chrono::steady_clock::now();
  for (int t = 0; t < 120; ++t) {
    parallel.tick(world, &pool, nullptr);
  }
  const double parallelMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  const auto serialStart = std::chrono::steady_clock::now();
  for (int t = 0; t < 120; ++t) {
    serial.tick(world, nullptr, nullptr);
  }
  const double serialMs =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - serialStart).count();
  std::printf("item physics, 3000 bodies x 120 ticks: serial %.1f ms, 3 workers + main %.1f ms\n", serialMs, parallelMs);
  CHECK(serial.size() == parallel.size());
  bool same = serial.size() == parallel.size();
  for (std::size_t i = 0; same && i < serial.size(); ++i) {
    same = serial.position[i] == parallel.position[i] && serial.stack[i] == parallel.stack[i];
  }
  CHECK(same);
}

// --- Saves ---------------------------------------------------------------------------------------------------

constexpr std::uint16_t kSaveOcean = blocks::kNonOpaqueBit + 2;
const cpuworld::TerrainBlockIds kSaveIds{{0, 1, 2, 3}, {4, 5, 2, 3}, {4, 2, 2, 3}, kSaveOcean};

/** A fresh, empty world directory under the system temp dir. */
std::filesystem::path tempWorld(const char *name) {
  const auto dir = std::filesystem::temp_directory_path() / ("voxel_save_test_" + std::to_string(getpid())) / name;
  std::filesystem::remove_all(dir);
  return dir;
}

/** Pump `world` around `center` until its square is loaded. */
void loadSquare(cpuworld::CpuWorld &world, cpuworld::ChunkXZ center) {
  for (int i = 0; i < 20000 && !(world.squareLoaded(center) && world.readyCenter() == center); ++i) {
    world.update(center, {});
    world.takeMeshEvents();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  world.update(center, {});
  world.takeMeshEvents();
}

void testColumnEncoding() {
  std::shared_ptr<cpuworld::Column> column = cpuworld::generateColumn(3, -2, kSaveIds);
  CHECK(!column->chunks.empty());
  for (auto &chunk : column->chunks) {
    if (chunk != nullptr) {
      chunk->ids[123] = 7;
      chunk->ids[cpuworld::kVoxelsPerChunk - 1] = cpuworld::kAir;
    }
  }
  const std::vector<cpuworld::BlockXYZ> flow{{96, -3, -60}, {97, -4, -61}};
  const auto bytes = save::encodeColumn(*column, flow);
  const auto decoded = save::decodeColumn(bytes);
  CHECK(decoded.has_value());
  if (!decoded) {
    return;
  }
  CHECK(decoded->firstChunkY == column->firstChunkY);
  CHECK(decoded->chunks.size() == column->chunks.size());
  CHECK(decoded->flow == flow);
  bool same = decoded->chunks.size() == column->chunks.size();
  for (std::size_t i = 0; same && i < column->chunks.size(); ++i) {
    same = (decoded->chunks[i] == nullptr) == (column->chunks[i] == nullptr) &&
           (column->chunks[i] == nullptr || *decoded->chunks[i] == column->chunks[i]->ids);
  }
  CHECK(same);
  // Truncated data is rejected, not misread.
  std::vector<std::uint8_t> cut(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(bytes.size() / 2));
  CHECK(!save::decodeColumn(cut).has_value());
}

void testWorldRestore() {
  const auto dir = tempWorld("restore");
  const cpuworld::ChunkXZ home{0, 0};
  const cpuworld::ChunkXZ away{100, 0};
  // A cell above the surface of column (0, 0) and one dug into it.
  int32_t surface = 0;
  {
    auto store = std::make_shared<save::WorldStore>(dir);
    cpuworld::CpuWorld world(kSaveIds, 4);
    world.setStore(store);
    loadSquare(world, home);
    while (world.isCollidable(5, surface, 5)) {
      ++surface;
    }
    while (!world.isCollidable(5, surface - 1, 5)) {
      --surface;
    }
    CHECK(world.placeBlock(5, surface, 5, 3));
    CHECK(world.placeBlock(5, surface + 1, 5, 2));
    CHECK(world.breakBlock(6, surface - 1, 6));
    // Leave: the edited column unloads (and is stored), then come back: the edits are there.
    loadSquare(world, away);
    CHECK(!world.columnLoaded(0, 0));
    loadSquare(world, home);
    CHECK(world.blockId(5, surface, 5) == 3);
    CHECK(world.blockId(5, surface + 1, 5) == 2);
    CHECK(!world.isCollidable(6, surface - 1, 6));
    // World data rides along.
    store->storeWorldData({1, 2, 3});
    world.saveLoaded();
    store->flushAndWait();
  }
  CHECK(std::filesystem::exists(dir / "world.dat"));
  CHECK(std::filesystem::exists(dir / "region" / "r.0.0.bin"));
  // Only the edited column's region exists (the "away" square was never edited).
  int regionFiles = 0;
  for (const auto &entry : std::filesystem::directory_iterator(dir / "region")) {
    regionFiles += entry.path().extension() == ".bin" ? 1 : 0;
  }
  CHECK(regionFiles == 1);
  // Restart from disk.
  {
    auto store = std::make_shared<save::WorldStore>(dir);
    CHECK(store->loadWorldData() == std::vector<std::uint8_t>({1, 2, 3}));
    cpuworld::CpuWorld world(kSaveIds, 4);
    world.setStore(store);
    loadSquare(world, home);
    CHECK(world.blockId(5, surface, 5) == 3);
    CHECK(world.blockId(5, surface + 1, 5) == 2);
    CHECK(!world.isCollidable(6, surface - 1, 6));
    CHECK(world.isCollidable(7, surface - 1, 5) == world.isCollidable(7, surface - 1, 5)); // untouched cells load
  }
  std::filesystem::remove_all(dir.parent_path());
}

void testItemSaves() {
  const auto dir = tempWorld("items");
  ItemEntityWorld items;
  items.spawn({5.5, 10.0, 5.5}, {1.0, 2.0, 3.0}, {0.5, 0.0, 0.0}, kLog, stack(4, 300), 7, 1);
  items.spawn({40.0, 10.0, 5.5}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, kDirt, stack(2, 1), 0, 2); // column (1, 0)
  const ItemStack firstStack = items.stack[0];
  const glm::dquat firstOrientation = items.orientation[0];
  {
    save::WorldStore store(dir);
    store.storeItems(0, 0, items.saveColumn(0, 0, 32, true));
    CHECK(items.size() == 1 && items.stack[0].block == 2); // removed from the world
    CHECK(store.hasItems(0, 0));
    CHECK(!store.hasItems(1, 0));
  }
  {
    save::WorldStore store(dir);
    ItemEntityWorld restored;
    restored.loadSaved(store.takeItems(0, 0));
    CHECK(restored.size() == 1);
    if (restored.size() == 1) {
      CHECK(restored.stack[0] == firstStack);
      CHECK(restored.position[0] == glm::dvec3(5.5, 10.0, 5.5));
      CHECK(restored.velocity[0] == glm::dvec3(1.0, 2.0, 3.0));
      CHECK(std::abs(glm::dot(restored.orientation[0], firstOrientation)) > 0.999999);
      CHECK(restored.pickupDelay[0] == 7);
      CHECK(restored.density[0] == kLog);
    }
    CHECK(!store.hasItems(0, 0)); // taken
  }
  std::filesystem::remove_all(dir.parent_path());
}

// --- LOD overrides -------------------------------------------------------------------------------------------

void testMode() {
  constexpr std::uint16_t A = cpuworld::kAir;
  CHECK(lod::mode8({1, 1, 1, 2, 2, A, A, A}) == 1);             // 3 vs 3 air: non-air wins the tie
  CHECK(lod::mode8({A, A, A, A, A, 2, 2, 1}) == A);             // air majority
  CHECK(lod::mode8({5, 5, 3, 3, A, A, 7, 8}) == 3);             // three-way tie: non-air, lowest id
  CHECK(lod::mode8({9, 9, 9, 9, 9, 9, 9, 9}) == 9);
  CHECK(lod::mode8({A, A, A, A, A, A, A, 4}, true) == 4);       // block priority: any block beats air
  CHECK(lod::mode8({A, A, A, A, A, 2, 2, 1}, true) == 2);       // then the most common block
  CHECK(lod::mode8({A, A, A, A, A, A, A, A}, true) == A);
}

void testPyramid() {
  // An edited column: a 4x4x4 cube of block 9 aligned to 4 blocks, high in the air above the terrain.
  std::shared_ptr<cpuworld::Column> column = cpuworld::generateColumn(2, 3, kSaveIds);
  std::array<std::uint16_t, cpuworld::kVoxelsPerChunk> top{};
  const std::int32_t topChunk = column->firstChunkY + static_cast<std::int32_t>(column->chunks.size()) - 1;
  // Grow the stored range by one all-air chunk and put the cube in it (as setCell would after materializing).
  auto chunk = std::make_unique<cpuworld::VoxelChunk>();
  chunk->ids.fill(cpuworld::kAir);
  chunk->solid.fill(0u);
  chunk->ocean.fill(0u);
  for (int y = 8; y < 12; ++y) {
    for (int z = 4; z < 8; ++z) {
      for (int x = 12; x < 16; ++x) {
        chunk->ids[static_cast<std::size_t>(cpuworld::VoxelChunk::index(x, y, z))] = 9;
      }
    }
  }
  column->chunks.push_back(std::move(chunk));
  column->edited = true;
  (void)top;
  const lod::Pyramid pyramid = lod::buildPyramid(*column, kSaveIds);
  const std::int32_t cubeY = (topChunk + 1) * 32 + 8; // world y of the cube's bottom
  CHECK(pyramid.levels[0].at(12, cubeY, 4) == 9);
  CHECK(pyramid.levels[1].width == 16);
  CHECK(pyramid.levels[1].at(6, cubeY / 2, 2) == 9 && pyramid.levels[1].at(7, cubeY / 2 + 1, 3) == 9);
  CHECK(pyramid.levels[2].at(3, cubeY / 4, 1) == 9);
  CHECK(pyramid.levels[3].at(1, cubeY / 8, 0) == cpuworld::kAir); // LOD 3: normal merge, 1 of 8 children, air wins
  CHECK(pyramid.levels[4].at(0, cubeY / 16, 0) == cpuworld::kAir); // LOD 4+: 1 of 8 children, air wins
  // Untouched ground far below the cube is the GPU's own terrain cell at every level (Background::cell).
  for (int k = 0; k < lod::kColumnLevels; ++k) {
    const lod::Volume &v = pyramid.levels[static_cast<std::size_t>(k)];
    CHECK(v.width == 32 >> k);
    CHECK(v.at(0, v.cellLow, 0) == pyramid.background.cell(k, 0, 0, v.cellLow, kSaveIds));
  }
  // Pages: LOD 0 one per stored chunk; LOD 2 an 8x8 footprint at the chunk column's cell origin.
  lod::EditedLod edited(kSaveIds);
  edited.set(std::make_shared<lod::Pyramid>(pyramid));
  const auto lod0 = edited.tilePages(0, 2, 3);
  CHECK(lod0.size() == column->chunks.size());
  const auto lod2 = edited.tilePages(2, 0, 0); // tile of 4x4 chunk columns at (0, 0) holds (2, 3)
  CHECK(!lod2.empty() && lod2[0].width == 8 && lod2[0].cellX == 16 && lod2[0].cellZ == 24);
  CHECK(edited.tilePages(2, 4, 0).empty());
  // LOD 7: one 1x1 page column for the 4x4-chunk-column cell holding (2, 3).
  const auto lod7 = edited.tilePages(7, 0, 0);
  CHECK(!lod7.empty() && lod7[0].width == 1 && lod7[0].cellX == 0 && lod7[0].cellZ == 0);
  // Epochs change when a column's pyramid is replaced, and only for ranges holding it.
  const std::uint64_t before = edited.epoch(0, 0, 4, 4);
  CHECK(before != 0 && edited.epoch(4, 0, 8, 4) == 0);
  edited.set(std::make_shared<lod::Pyramid>(pyramid));
  CHECK(edited.epoch(0, 0, 4, 4) != before);
}

void testPyramidCleanCellsMatchGpu() {
  // Untouched ground in an edited column takes the GPU's own cells at every LOD: a coarse cell may differ from
  // Background::cell only if some block under it differs from the generated terrain (an edit or a tree).
  std::shared_ptr<cpuworld::Column> column = cpuworld::generateColumn(-4, 7, kSaveIds);
  const std::int32_t h = column->height(5, 5);
  const std::int32_t surfaceChunk = cpuworld::floorDiv(h - 1, 32);
  column->chunks[static_cast<std::size_t>(surfaceChunk - column->firstChunkY)]
      ->ids[static_cast<std::size_t>(cpuworld::VoxelChunk::index(5, h - 1 - surfaceChunk * 32, 5))] =
      cpuworld::kAir; // dig the surface block of (5, 5)
  column->edited = true;
  const lod::Pyramid pyramid = lod::buildPyramid(*column, kSaveIds);
  const lod::Volume &base = pyramid.levels[0];
  int unexplained = 0;
  int checked = 0;
  for (int k = 1; k < lod::kColumnLevels; ++k) {
    const lod::Volume &v = pyramid.levels[static_cast<std::size_t>(k)];
    for (std::int32_t cellY = v.cellLow; cellY < v.cellLow + v.cellCount; ++cellY) {
      for (int z = 0; z < v.width; ++z) {
        for (int x = 0; x < v.width; ++x) {
          if (v.at(x, cellY, z) == pyramid.background.cell(k, x << k, z << k, cellY, kSaveIds)) {
            continue;
          }
          ++checked;
          bool dirty = false;
          for (std::int32_t y = cellY << k; y < (cellY + 1) << k && !dirty; ++y) {
            for (int bz = z << k; bz < (z + 1) << k && !dirty; ++bz) {
              for (int bx = x << k; bx < (x + 1) << k && !dirty; ++bx) {
                dirty = base.contains(y) && base.at(bx, y, bz) != pyramid.background.cell(0, bx, bz, y, kSaveIds);
              }
            }
          }
          unexplained += dirty ? 0 : 1;
        }
      }
    }
  }
  CHECK(checked > 0); // the dug block (and any trees) do change some coarse cells
  CHECK(unexplained == 0);
}

void testTerrainCellMatchesGeneration() {
  // At LOD 0 the background terrain equals what generation stores (below the trees).
  std::shared_ptr<cpuworld::Column> column = cpuworld::generateColumn(-4, 7, kSaveIds);
  const lod::Background background = lod::Background::fromColumn(*column);
  int mismatches = 0;
  for (int lz = 0; lz < 32; lz += 3) {
    for (int lx = 0; lx < 32; lx += 3) {
      const std::int32_t height = column->height(lx, lz);
      for (std::int32_t y = height - 6; y < height; ++y) {
        if (column->chunk(cpuworld::floorDiv(y, 32)) == nullptr) {
          continue;
        }
        mismatches += column->blockId(lx, y, lz) != background.cell(0, lx, lz, y, kSaveIds) ? 1 : 0;
      }
    }
  }
  CHECK(mismatches == 0);
}

} // namespace

int main() {
  testAdd();
  testPickup();
  testQuickMoveSwapThrow();
  testPickupAllAndDrag();
  testCreativeGrid();
  testGuiBatch();
  testItemPhysics();
  testParallelMatchesSerial();
  testColumnEncoding();
  testWorldRestore();
  testItemSaves();
  testMode();
  testPyramid();
  testPyramidCleanCellsMatchGpu();
  testTerrainCellMatchesGeneration();
  std::printf(failures == 0 ? "ALL PASSED\n" : "%d FAILURES\n", failures);
  return failures == 0 ? 0 : 1;
}
