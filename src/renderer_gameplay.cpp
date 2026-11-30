// VulkanEngine: block interaction, item drops and world saving.
#include "vulkan_engine.hpp"

void VulkanEngine::startWorld(const worldselect::Choice &choice) {
  const std::filesystem::path directory = save::worldDirectory(choice.name);
  std::optional<save::WorldInfo> info = save::readWorldInfo(directory);
  if (!info) {
    // A world from before level.dat is Default; a new one takes the requested type and seed.
    std::error_code error;
    const bool exists = std::filesystem::exists(directory, error);
    info = exists || !choice.create ? save::WorldInfo{} : *choice.create;
    save::writeWorldInfo(directory, *info);
  }
  const auto type = static_cast<worldgen::WorldType>(info->type) == worldgen::WorldType::Minecraft
                        ? worldgen::WorldType::Minecraft
                        : worldgen::WorldType::Default;
  worldgen::setActive(type, info->seed, info->seeded != 0);
  std::clog << "World type: " << worldgen::typeName(type) << ", seed " << info->seed
            << (info->seeded != 0 ? "" : " (legacy: terrain ignores the seed)") << '\n';
  if (type == worldgen::WorldType::Minecraft) {
    const mcseed::Tables &tables = worldgen::activeMcTables();
    std::memcpy(mcTablesMapped, tables.perm.data(), sizeof(tables.perm));
    std::memcpy(static_cast<uint8_t *>(mcTablesMapped) + sizeof(tables.perm), tables.offsets.data(),
                sizeof(tables.offsets));
  }
  createChunkComputePipelines(type);
  createCpuWorld(choice.name);
  applyTestEnvironment();
  applyDebugEnvironment();
  savePipelineCache(); // every pipeline exists now; saved again on exit
  worldMenu.reset();
  worldStarted = true;
  glfwSetWindowTitle(window, ("Vulkan - " + choice.name).c_str());
}

void VulkanEngine::updateBlockInteraction(const glm::vec3 &eye, float frameDeltaSeconds) {
  const bool breakClicked = std::exchange(breakClickPending, false) && camera.cursorCaptured();
  const bool placeClicked = std::exchange(placeClickPending, false) && camera.cursorCaptured();
  const bool pickClicked = std::exchange(pickClickPending, false) && camera.cursorCaptured();
  outlineTarget.reset();
  cpuWorld->tickFluids(glfwGetTime()); // ocean flowing into dug cells, one block per flow step
  const Player::GameMode gameMode = player.gameMode();
  if (gameMode == Player::GameMode::Spectator) {
    destroyTarget.reset();
    return;
  }
  const bool canEdit = gameMode != Player::GameMode::Adventure;
  const glm::vec3 &front = camera.front();
  const auto raycastTarget = [&] {
    return cpuWorld->raycast({eye.x, eye.y, eye.z}, {front.x, front.y, front.z}, BLOCK_REACH);
  };
  std::optional<cpuworld::BlockHit> hit = raycastTarget();
  const auto breakTarget = [&] {
    const uint16_t brokenId = cpuWorld->blockId(hit->block[0], hit->block[1], hit->block[2]);
    if (cpuWorld->breakBlock(hit->block[0], hit->block[1], hit->block[2])) {
      items.wakeAround(hit->block[0], hit->block[1], hit->block[2]);
      if (gameMode != Player::GameMode::Creative) {
        dropBrokenBlock(hit->block, brokenId);
      }
    }
    destroyTarget.reset();
    destroyProgress = 0.0f;
    hit = raycastTarget();
  };
  const auto placeOnTarget = [&] {
    // Main hand, else the offhand (vanilla tries both hands).
    ItemStack *held = !inventory.selectedStack().empty() ? &inventory.selectedStack()
                      : !inventory.offhand().empty()     ? &inventory.offhand()
                                                         : nullptr;
    if (!hit || hit->normal == cpuworld::BlockXYZ{} || held == nullptr) {
      return;
    }
    const cpuworld::BlockXYZ cell{hit->block[0] + hit->normal[0], hit->block[1] + hit->normal[1],
                                  hit->block[2] + hit->normal[2]};
    if (!player.overlapsBlock(cell[0], cell[1], cell[2])) {
      if (cpuWorld->placeBlock(cell[0], cell[1], cell[2], held->block)) {
        items.wakeAround(cell[0], cell[1], cell[2]);
        if (gameMode != Player::GameMode::Creative) {
          --held->count;
          if (held->empty()) {
            *held = {};
          }
        }
        hit = raycastTarget();
      }
    }
  };

  // Clicks act at once (Minecraft's startDestroyBlock / useItemOn), holding acts in ticks.
  if (breakClicked && hit && canEdit) {
    if (gameMode == Player::GameMode::Creative || destroyProgressPerTick(hit->block) >= 1.0f) {
      breakTarget();
      destroyDelayTicks = gameMode == Player::GameMode::Creative ? BLOCK_DESTROY_DELAY_TICKS : 0;
    } else {
      destroyTarget = hit->block;
      destroyProgress = 0.0f;
    }
  }
  if (placeClicked && canEdit) {
    placeOnTarget();
    useDelayTicks = BLOCK_USE_DELAY_TICKS;
  }
  if (pickClicked && hit) {
    pickBlock(cpuWorld->blockId(hit->block[0], hit->block[1], hit->block[2]), gameMode == Player::GameMode::Creative);
  }

  const bool breakHeld = camera.cursorCaptured() && glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
  const bool placeHeld = camera.cursorCaptured() && glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
  if (!breakHeld) {
    destroyTarget.reset();
    destroyProgress = 0.0f;
  }
  interactionTickAccumulator = std::min(interactionTickAccumulator + static_cast<double>(frameDeltaSeconds),
                                        10.0 * INTERACTION_TICK_SECONDS);
  while (interactionTickAccumulator >= INTERACTION_TICK_SECONDS) {
    interactionTickAccumulator -= INTERACTION_TICK_SECONDS;
    if (useDelayTicks > 0) {
      --useDelayTicks;
    } else if (placeHeld && canEdit) {
      placeOnTarget();
      useDelayTicks = BLOCK_USE_DELAY_TICKS;
    }
    if (destroyDelayTicks > 0) {
      --destroyDelayTicks;
      continue;
    }
    if (!breakHeld || !hit || !canEdit) {
      continue;
    }
    if (gameMode == Player::GameMode::Creative) {
      breakTarget();
      destroyDelayTicks = BLOCK_DESTROY_DELAY_TICKS;
      continue;
    }
    if (destroyTarget != hit->block) { // looked at another block: start over
      destroyTarget = hit->block;
      destroyProgress = 0.0f;
    }
    destroyProgress += destroyProgressPerTick(hit->block);
    if (destroyProgress >= 1.0f) {
      breakTarget();
      destroyDelayTicks = BLOCK_DESTROY_DELAY_TICKS;
    }
  }
  if (hit) {
    outlineTarget = hit->block;
  }
}

void VulkanEngine::pickBlock(uint16_t block, bool creative) {
  if (block >= guiContext.icons.size() || !guiContext.icons[block].valid) {
    return;
  }
  const int found = inventory.find(block);
  if (found >= 0 && found < inv::kHotbarSlots) {
    inventory.selected = found;
    return;
  }
  if (creative) {
    const int free = inventory.freeHotbarSlot();
    if (free >= 0) {
      inventory.selected = free;
    }
    inventory.selectedStack() = ItemStack{.block = block, .count = 1};
    return;
  }
  if (found >= 0) {
    const int free = inventory.freeHotbarSlot();
    if (free >= 0) {
      inventory.selected = free;
    }
    std::swap(inventory.selectedStack(), inventory.items[static_cast<size_t>(found)]);
  }
}

void VulkanEngine::dropSelected(bool wholeStack) {
  ItemStack &held = inventory.selectedStack();
  if (held.empty()) {
    return;
  }
  const auto count = static_cast<uint16_t>(wholeStack ? held.count : 1);
  dropItem(ItemStack{.block = held.block, .count = count});
  held.count = static_cast<uint16_t>(held.count - count);
  if (held.empty()) {
    held = {};
  }
}

void VulkanEngine::dropItem(const ItemStack &stack) {
  if (stack.empty()) {
    return;
  }
  std::uint32_t state = ++itemSeed * 0x9e3779b9u + 1u;
  const auto random = [&] {
    state ^= state << 13u;
    state ^= state >> 17u;
    state ^= state << 5u;
    return static_cast<double>(state >> 8u) / 16777216.0;
  };
  // From just below the eyes, along the look direction with a little random spread.
  const glm::dvec3 eye = glm::dvec3(player.eyePosition());
  const glm::dvec3 center = eye - glm::dvec3(0.0, 0.3, 0.0);
  const glm::dvec3 look = glm::dvec3(camera.front());
  const double angle = random() * 2.0 * 3.14159265358979;
  const double spread = 0.02 * random();
  const glm::dvec3 velocity =
      look * 0.3 + glm::dvec3(std::cos(angle) * spread, 0.1 + (random() - random()) * 0.1, std::sin(angle) * spread);
  // Vanilla speeds are blocks per tick; bodies use m/s.
  items.spawn(center, velocity / ItemEntityWorld::kTickSeconds, randomSpin(itemSeed), itemDensity(stack.block), stack,
              ItemEntityWorld::kThrowPickupDelay, itemSeed, ItemEntityWorld::kThrowMergeDelay);
}

double VulkanEngine::itemDensity(uint16_t blockId) const {
  const auto block = std::ranges::find_if(blockRegistry.blocks, [&](const blocks::Block &b) { return b.id == blockId; });
  return block != blockRegistry.blocks.end() ? block->density : 1500.0;
}

glm::dvec3 VulkanEngine::randomSpin(std::uint32_t seed) const {
  const double a = seed * 2.399963;
  return glm::dvec3(std::sin(a), std::cos(a * 1.7), std::sin(a * 2.3)) * 4.0;
}

void VulkanEngine::dropBrokenBlock(const cpuworld::BlockXYZ &cell, uint16_t blockId) {
  const auto block = std::ranges::find_if(blockRegistry.blocks, [&](const blocks::Block &b) { return b.id == blockId; });
  if (block == blockRegistry.blocks.end() || block->dropsNothing) {
    return;
  }
  std::uint32_t state = ++itemSeed * 0x9e3779b9u + 7u;
  const auto random = [&] {
    state ^= state << 13u;
    state ^= state >> 17u;
    state ^= state << 5u;
    return static_cast<double>(state >> 8u) / 16777216.0;
  };
  const glm::dvec3 center(cell[0] + 0.5 + (random() - 0.5) * 0.5, cell[1] + 0.5 + (random() - 0.5) * 0.5,
                          cell[2] + 0.5 + (random() - 0.5) * 0.5);
  const glm::dvec3 velocity(random() * 0.2 - 0.1, 0.2, random() * 0.2 - 0.1); // blocks per tick (vanilla)
  const auto dropId = static_cast<uint16_t>(block->dropId);
  items.spawn(center, velocity / ItemEntityWorld::kTickSeconds, randomSpin(itemSeed), itemDensity(dropId),
              ItemStack{.block = dropId, .count = 1}, ItemEntityWorld::kDropPickupDelay, itemSeed);
}

void VulkanEngine::updateItems(float frameDeltaSeconds) {
  autosaveTimer += frameDeltaSeconds;
  if (autosaveTimer >= AUTOSAVE_SECONDS) {
    autosaveTimer = 0.0;
    saveWorld();
  }
  for (ItemFlightAnimation &animation : itemFlights) {
    animation.seconds += frameDeltaSeconds;
  }
  std::erase_if(itemFlights, [](const ItemFlightAnimation &a) { return a.seconds >= ITEM_FLIGHT_SECONDS; });
  if (player.deathCount() != handledDeaths) {
    handledDeaths = player.deathCount();
    const glm::dvec3 deathFeet = player.deathPosition();
    for (ItemStack &stack : inventory.items) {
      if (!stack.empty()) {
        const std::uint32_t seed = ++itemSeed;
        const double angle = seed * 2.399963; // golden angle: spread around the death spot
        const double speed = 0.1 + 0.4 * std::fmod(seed * 0.618034, 1.0);
        items.spawn(deathFeet + glm::dvec3(0.0, 1.0, 0.0),
                    glm::dvec3(-std::sin(angle) * speed, 0.2, std::cos(angle) * speed) / ItemEntityWorld::kTickSeconds,
                    randomSpin(seed), itemDensity(stack.block), stack, ItemEntityWorld::kThrowPickupDelay, seed,
                    ItemEntityWorld::kThrowMergeDelay);
        stack = {};
      }
    }
  }
  itemTickAccumulator = std::min(itemTickAccumulator + frameDeltaSeconds, 10.0 * INTERACTION_TICK_SECONDS);
  if (itemTickAccumulator < INTERACTION_TICK_SECONDS) {
    return;
  }
  CpuWorldCells cells;
  cells.world = cpuWorld.get();
  const glm::dvec3 feet = player.feetPosition();
  const bool canCollect = player.gameMode() != Player::GameMode::Spectator;
  const ItemEntityWorld::Collector pickup{
      .box = {feet - glm::dvec3(0.3, 0.0, 0.3), feet + glm::dvec3(0.3, 1.8, 0.3)},
      .take = [&](const ItemStack &stack) {
        const int fits = inventory.room(stack.block, stack.count);
        if (fits > 0) {
          inventory.add(ItemStack{.block = stack.block, .count = static_cast<uint16_t>(fits)});
        }
        return fits;
      }};
  while (itemTickAccumulator >= INTERACTION_TICK_SECONDS) {
    itemTickAccumulator -= INTERACTION_TICK_SECONDS;
    items.tick(cells, itemPool.get(), canCollect ? &pickup : nullptr);
  }
  for (ItemEntityWorld::Flight &flight : items.takeFlights()) {
    itemFlights.push_back(ItemFlightAnimation{.flight = flight, .seconds = 0.0});
  }
}

float VulkanEngine::destroyProgressPerTick(const cpuworld::BlockXYZ &cell) const {
  const uint16_t id = cpuWorld->blockId(cell[0], cell[1], cell[2]);
  const auto block = std::ranges::find_if(blockRegistry.blocks, [&](const blocks::Block &b) { return b.id == id; });
  if (block == blockRegistry.blocks.end() || block->hardness <= 0.0f) {
    return 1.0f;
  }
  float speed = 1.0f;
  if (player.eyesUnderwater()) {
    speed /= 5.0f;
  }
  if (!player.grounded()) {
    speed /= 5.0f;
  }
  return speed / block->hardness / (block->requiresTool ? 100.0f : 30.0f);
}

std::vector<uint8_t> VulkanEngine::encodeWorldData() const {
  save::Writer out;
  out.put(WORLD_DATA_VERSION);
  out.put(player.feetPosition());
  out.put(player.spawnPosition());
  out.put(camera.yaw());
  out.put(camera.pitch());
  out.put(static_cast<uint8_t>(player.gameMode()));
  out.put(player.health());
  out.put(static_cast<int32_t>(inventory.selected));
  for (const ItemStack &stack : inventory.items) {
    out.put(stack);
  }
  for (const auto &row : savedHotbars) {
    for (const ItemStack &stack : row) {
      out.put(stack);
    }
  }
  return std::move(out.bytes);
}

bool VulkanEngine::restoreWorldData() {
  const auto bytes = worldStore->loadWorldData();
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
  inventory = restored;
  savedHotbars = hotbars;
  player.restore(feet, spawn, health, static_cast<Player::GameMode>(mode));
  camera.restoreLook(yaw, pitch);
  return true;
}

void VulkanEngine::saveWorld() {
  if (worldStore == nullptr || cpuWorld == nullptr) {
    return;
  }
  cpuWorld->saveLoaded();
  std::vector<std::array<int32_t, 2>> stored;
  for (const auto &[cx, cz] : items.occupiedColumns(CHUNK_SIZE)) {
    const bool loaded = cpuWorld->columnLoaded(cx, cz);
    worldStore->storeItems(cx, cz, items.saveColumn(cx, cz, CHUNK_SIZE, !loaded));
    if (loaded) {
      stored.push_back({cx, cz});
    }
  }
  // Loaded columns whose items were all picked up since the last save: clear their stored items.
  for (const auto &column : savedItemColumns) {
    if (std::ranges::find(stored, column) == stored.end() && cpuWorld->columnLoaded(column[0], column[1])) {
      worldStore->storeItems(column[0], column[1], {});
    }
  }
  savedItemColumns = std::move(stored);
  worldStore->storeWorldData(encodeWorldData());
  worldStore->flush();
}
