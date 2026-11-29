// Minecraft world type checks: seeding matches tools/gen_mc_terrain.py, the cached CPU sampler matches the shared
// shader code, heights stay in range, and the CPU world generates. `xmake build mc_terrain_tests && xmake run
// mc_terrain_tests`

#include "../src/cpu_world.hpp"
#include "../src/mc_seed.hpp"
#include "../src/mc_terrain_cpu.hpp"
#include "../src/terrain_cpu.hpp"
#include "../src/world.hpp"
#include "../src/world_gen.hpp"
#include "data/mc_tables_seed0.inc"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

int gFailures = 0;

void check(bool ok, const char *what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  gFailures += ok ? 0 : 1;
}

void testSeedTables() {
  const mcseed::Tables tables = mcseed::makeTables(0);
  bool offsets = true;
  for (std::size_t i = 0; i < mcseed::kOffsets; ++i) {
    offsets = offsets && tables.offsets[i] == kMcSeed0Offsets[i];
  }
  bool perm = true;
  for (std::size_t i = 0; i < mcseed::kPermWords; ++i) {
    perm = perm && tables.perm[i] == kMcSeed0Perm[i];
  }
  check(offsets, "seed 0 offsets match gen_mc_terrain.py");
  check(perm, "seed 0 permutations match gen_mc_terrain.py");
  check(mcseed::makeTables(1).perm != tables.perm, "seed 1 differs from seed 0");
}

void testSeedText() {
  check(mcseed::seedFromText("12345") == 12345, "numeric seed text is the number");
  check(mcseed::seedFromText("-7") == -7, "negative seed text");
  check(mcseed::seedFromText("hello") == 99162322, "text seed is Java String.hashCode");
}

void testHeights() {
  worldgen::setActive(worldgen::WorldType::Minecraft, 0);
  // Cached 8-wide sampler vs the shader's exact code path, over a patch crossing cell and sign boundaries.
  bool same = true;
  float low = 1e9f, high = -1e9f;
  int underwater = 0, samples = 0;
  for (std::int32_t z = -40; z < 40; z += 3) {
    for (std::int32_t x0 = -64; x0 < 64; x0 += 8) {
      std::int32_t xs[8], zs[8];
      float heights[8];
      for (int l = 0; l < 8; ++l) {
        xs[l] = x0 + l;
        zs[l] = z;
      }
      terrain::sampleHeights8(xs, zs, heights);
      for (int l = 0; l < 8; ++l) {
        same = same && heights[l] == mcterrain::sampleHeightUncached(xs[l], zs[l]);
      }
    }
  }
  check(same, "cached CPU heights equal mcTerrainHeight");
  for (std::int32_t z = -20000; z <= 20000; z += 400) {
    for (std::int32_t x = -20000; x <= 20000; x += 400) {
      const float h = terrain::sampleHeight(x, z);
      low = std::min(low, h);
      high = std::max(high, h);
      underwater += h <= 0.0f ? 1 : 0;
      ++samples;
    }
  }
  std::printf("     heights over 40k x 40k: %.0f .. %.0f, %.0f%% at or below sea level\n", low, high,
              100.0 * underwater / samples);
  check(low >= -127.0f && high <= 193.0f, "heights within vanilla y -64 .. 256");
  check(underwater > samples / 20 && underwater < samples * 19 / 20, "both land and ocean");
  check(low >= world::kMinTerrainHeight && high <= world::kMaxTerrainHeight, "heights within the engine envelope");

  worldgen::setActive(worldgen::WorldType::Minecraft, 42);
  bool differs = false;
  for (std::int32_t x = 0; x < 4000 && !differs; x += 97) {
    worldgen::setActive(worldgen::WorldType::Minecraft, 0);
    const float a = terrain::sampleHeight(x, x / 2);
    worldgen::setActive(worldgen::WorldType::Minecraft, 42);
    differs = a != terrain::sampleHeight(x, x / 2);
  }
  check(differs, "another seed gives other terrain");
}

void testColumnTiming() {
  worldgen::setActive(worldgen::WorldType::Minecraft, 0);
  const cpuworld::TerrainBlockIds ids{};
  const auto start = std::chrono::steady_clock::now();
  constexpr int kColumns = 64;
  int nonEmpty = 0;
  for (int i = 0; i < kColumns; ++i) {
    const auto column = cpuworld::generateColumn(i % 8, i / 8, ids);
    nonEmpty += column != nullptr ? 1 : 0;
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  std::printf("     %d chunk columns in %.1f ms (%.2f ms each)\n", kColumns, ms, ms / kColumns);
  check(nonEmpty == kColumns, "CPU world generates Minecraft columns");
}

} // namespace

int main() {
  testSeedTables();
  testSeedText();
  testHeights();
  testColumnTiming();
  std::printf(gFailures == 0 ? "all passed\n" : "%d failed\n", gFailures);
  return gFailures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
