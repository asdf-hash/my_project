#include "inventory.hpp"

#include <algorithm>

namespace inv {

namespace {

constexpr int kMax = kMaxInventoryStack;

/** Free space left in an inventory stack (negative if it is over the limit). */
int roomIn(const ItemStack &stack) { return kMax - stack.count; }

/**
 * Move up to `limit` items from `from` onto `to`; `to` must hold the same block or be empty with its block set.
 *
 * @return the count moved.
 */
int moveItems(ItemStack &from, ItemStack &to, int limit) {
  const int moved = std::min<int>(from.count, limit);
  to.count = static_cast<std::uint16_t>(to.count + moved);
  from.count = static_cast<std::uint16_t>(from.count - moved);
  return moved;
}

} // namespace

ItemStack Inventory::add(ItemStack stack) {
  if (stack.empty()) {
    return stack;
  }
  const auto mergeInto = [&](int index) {
    ItemStack &slot = items[static_cast<size_t>(index)];
    if (slot.sameItem(stack) && slot.count < kMax) {
      moveItems(stack, slot, roomIn(slot));
    }
  };
  // Vanilla getSlotWithRemainingSpace: selected slot, offhand, then main slots in order.
  mergeInto(selected);
  if (!stack.empty()) {
    mergeInto(kOffhand);
  }
  for (int i = 0; i < kMainSlots && !stack.empty(); ++i) {
    mergeInto(i);
  }
  for (int i = 0; i < kMainSlots && !stack.empty(); ++i) {
    ItemStack &slot = items[static_cast<size_t>(i)];
    if (slot.empty()) {
      slot = ItemStack{.block = stack.block};
      moveItems(stack, slot, kMax);
    }
  }
  stack.clearIfEmpty();
  return stack;
}

int Inventory::room(std::uint16_t block, int limit) const {
  int total = 0;
  const auto roomInSlot = [&](int index) {
    const ItemStack &slot = items[static_cast<size_t>(index)];
    if (slot.empty()) {
      return index == kOffhand ? 0 : kMax; // add() never fills an empty offhand
    }
    return slot.block == block ? roomIn(slot) : 0;
  };
  for (int i = 0; i < kMainSlots && total < limit; ++i) {
    total += roomInSlot(i);
  }
  if (total < limit) {
    total += roomInSlot(kOffhand);
  }
  return std::min(total, limit);
}

int Inventory::find(std::uint16_t block) const {
  for (int i = 0; i < kMainSlots; ++i) {
    const ItemStack &slot = items[static_cast<size_t>(i)];
    if (!slot.empty() && slot.block == block) {
      return i;
    }
  }
  return -1;
}

int Inventory::freeHotbarSlot() const {
  for (int i = 0; i < kHotbarSlots; ++i) {
    if (items[static_cast<size_t>(i)].empty()) {
      return i;
    }
  }
  return -1;
}

bool Menu::mayPlace(int slotId, const ItemStack &stack) const {
  (void)stack;
  return slotList[static_cast<size_t>(slotId)].kind != SlotKind::Armor; // no armor items yet
}

std::pair<int, int> Menu::range(SlotKind kind) const {
  int begin = -1;
  int end = -1;
  for (int i = 0; i < static_cast<int>(slotList.size()); ++i) {
    if (slotList[static_cast<size_t>(i)].kind == kind) {
      if (begin < 0) {
        begin = i;
      }
      end = i + 1;
    }
  }
  return begin < 0 ? std::pair{0, 0} : std::pair{begin, end};
}

void Menu::moveTo(ItemStack &stack, int begin, int end) {
  for (int i = begin; i < end && !stack.empty(); ++i) {
    ItemStack &slot = slotItem(i);
    if (slot.sameItem(stack) && slot.count < kMax && mayPlace(i, stack)) {
      moveItems(stack, slot, roomIn(slot));
    }
  }
  for (int i = begin; i < end && !stack.empty(); ++i) {
    ItemStack &slot = slotItem(i);
    if (slot.empty() && mayPlace(i, stack)) {
      slot = stack;
      stack = {};
    }
  }
  stack.clearIfEmpty();
}

void Menu::quickMove(int slotId) {
  ItemStack stack = slotItem(slotId);
  if (stack.empty()) {
    return;
  }
  const auto [storageBegin, storageEnd] = range(SlotKind::Storage);
  const auto [hotbarBegin, hotbarEnd] = range(SlotKind::Hotbar);
  switch (slotList[static_cast<size_t>(slotId)].kind) {
  case SlotKind::Storage:
    moveTo(stack, hotbarBegin, hotbarEnd);
    break;
  case SlotKind::Hotbar:
    moveTo(stack, storageBegin, storageEnd);
    break;
  case SlotKind::Armor:
  case SlotKind::Offhand:
    moveTo(stack, storageBegin, storageEnd);
    moveTo(stack, hotbarBegin, hotbarEnd);
    break;
  }
  slotItem(slotId) = stack;
}

void Menu::click(int slotId, int button, ClickType type, bool creative, const DropFn &drop) {
  if (slotId == kOutside) {
    if ((type == ClickType::Pickup || type == ClickType::QuickMove) && !carried.empty()) {
      throwCarried(button, drop);
    }
    return;
  }
  if (slotId < 0 || slotId >= static_cast<int>(slotList.size())) {
    return;
  }
  ItemStack &slot = slotItem(slotId);
  switch (type) {
  case ClickType::Pickup:
    if (button != 0 && button != 1) {
      return;
    }
    pickup(slotId, button);
    break;
  case ClickType::QuickMove:
    quickMove(slotId);
    break;
  case ClickType::Swap: {
    if (button != kOffhand && (button < 0 || button >= kHotbarSlots)) {
      return;
    }
    ItemStack &source = inventory->items[static_cast<size_t>(button)];
    if (&source == &slot || (source.empty() && slot.empty())) {
      return;
    }
    if (source.empty() || (mayPlace(slotId, source) && (slot.empty() || source.count <= kMax))) {
      std::swap(source, slot);
    }
    break;
  }
  case ClickType::Clone:
    if (creative && carried.empty() && !slot.empty()) {
      carried = ItemStack{.block = slot.block, .count = kMax};
    }
    break;
  case ClickType::Throw:
    if (carried.empty() && !slot.empty()) {
      const int thrown = button == 0 ? 1 : slot.count;
      drop(ItemStack{.block = slot.block, .count = static_cast<std::uint16_t>(thrown)});
      slot.count = static_cast<std::uint16_t>(slot.count - thrown);
    }
    break;
  case ClickType::PickupAll:
    if (!carried.empty()) {
      gatherCarried(button);
    }
    break;
  }
  slot.clearIfEmpty();
  carried.clearIfEmpty();
}

void Menu::throwCarried(int button, const DropFn &drop) {
  if (button == 0) {
    drop(carried);
    carried = {};
  } else if (button == 1) {
    drop(ItemStack{.block = carried.block, .count = 1});
    carried.count = static_cast<std::uint16_t>(carried.count - 1);
    carried.clearIfEmpty();
  }
}

void Menu::pickup(int slotId, int button) {
  ItemStack &slot = slotItem(slotId);
  if (slot.empty()) {
    if (!carried.empty() && mayPlace(slotId, carried)) {
      slot = ItemStack{.block = carried.block};
      moveItems(carried, slot, button == 0 ? kMax : 1);
    }
  } else if (carried.empty()) {
    carried = ItemStack{.block = slot.block};
    moveItems(slot, carried, button == 0 ? slot.count : (slot.count + 1) / 2);
  } else if (mayPlace(slotId, carried)) {
    if (slot.sameItem(carried)) {
      const int wanted = button == 0 ? carried.count : 1;
      moveItems(carried, slot, std::max(std::min(wanted, roomIn(slot)), 0));
    } else if (carried.count <= kMax) {
      std::swap(slot, carried);
    }
  } else if (slot.sameItem(carried)) {
    // Can't place here: pick up into the carried stack instead.
    moveItems(slot, carried, roomIn(carried));
  }
}

void Menu::gatherCarried(int button) {
  // Two passes like vanilla: partial stacks first, then full ones; left button scans forward.
  const int count = static_cast<int>(slotList.size());
  for (int pass = 0; pass < 2 && carried.count < kMax; ++pass) {
    for (int k = 0; k < count && carried.count < kMax; ++k) {
      const int i = button == 0 ? k : count - 1 - k;
      ItemStack &other = slotItem(i);
      if (!other.sameItem(carried) || (pass == 0 && other.count == kMax)) {
        continue;
      }
      moveItems(other, carried, roomIn(carried));
    }
  }
}

void Menu::beginDrag(int button) {
  dragSlotIds.clear();
  dragButton = carried.empty() ? -1 : button;
}

void Menu::dragOver(int slotId) {
  if (dragButton < 0 || slotId < 0 || slotId >= static_cast<int>(slotList.size()) ||
      std::ranges::find(dragSlotIds, slotId) != dragSlotIds.end()) {
    return;
  }
  const ItemStack &slot = slotItem(slotId);
  const bool fits = slot.empty() || (slot.sameItem(carried) && slot.count < kMax);
  // Left and right drags place at least one item per slot: no more slots than items carried.
  const bool placesItems = dragButton == 0 || dragButton == 1;
  const bool itemLeftForSlot = !placesItems || static_cast<int>(dragSlotIds.size()) < carried.count;
  if (fits && itemLeftForSlot && mayPlace(slotId, carried)) {
    dragSlotIds.push_back(slotId);
  }
}

std::vector<ItemStack> Menu::dragPreview(ItemStack &remaining) const {
  std::vector<ItemStack> result;
  remaining = carried;
  if (dragButton < 0 || dragSlotIds.empty()) {
    return result;
  }
  const int n = static_cast<int>(dragSlotIds.size());
  for (const int id : dragSlotIds) {
    ItemStack slot = slotItem(id);
    const int per = dragButton == 0 ? carried.count / n : (dragButton == 1 ? 1 : kMax);
    const int before = slot.empty() ? 0 : slot.count;
    const int after = std::min(before + per, kMax);
    const int added = std::max(after - before, 0);
    slot = ItemStack{.block = carried.block, .count = static_cast<std::uint16_t>(after)};
    if (dragButton != 2) {
      remaining.count = static_cast<std::uint16_t>(remaining.count - std::min<int>(added, remaining.count));
    }
    result.push_back(slot);
  }
  remaining.clearIfEmpty();
  return result;
}

void Menu::endDrag(bool creative, const DropFn &drop) {
  if (dragButton < 0) {
    return;
  }
  const int button = dragButton;
  if (dragSlotIds.size() == 1) {
    const int id = dragSlotIds.front();
    dragButton = -1;
    dragSlotIds.clear();
    if (button <= 1) {
      click(id, button, ClickType::Pickup, creative, drop);
    } else if (creative) {
      // Middle drag over one slot: a full stack there (creative).
      ItemStack &slot = slotItem(id);
      if (slot.empty()) {
        slot = ItemStack{.block = carried.block, .count = kMax};
      }
    }
    return;
  }
  if (button == 2 && !creative) {
    dragButton = -1;
    dragSlotIds.clear();
    return;
  }
  ItemStack remaining;
  const std::vector<ItemStack> preview = dragPreview(remaining);
  for (size_t i = 0; i < dragSlotIds.size(); ++i) {
    slotItem(dragSlotIds[i]) = preview[i];
  }
  carried = remaining;
  dragButton = -1;
  dragSlotIds.clear();
}

void Menu::returnCarried(const DropFn &drop) {
  if (carried.empty()) {
    return;
  }
  const ItemStack rest = inventory->add(carried);
  carried = {};
  if (!rest.empty()) {
    drop(rest);
  }
}

namespace {

constexpr int kSlotPitch = 18; // GUI pixels between neighbouring slots
constexpr int kArmorSlots = 4;
constexpr int kStorageRows = 3;

/** The 27 main storage slots (inventory 9-35) as 3 rows of 9, first item corner at (left, top). */
void addStorageRows(std::vector<Slot> &slots, int left, int top) {
  for (int row = 0; row < kStorageRows; ++row) {
    for (int col = 0; col < kHotbarSlots; ++col) {
      slots.push_back(Slot{.index = kHotbarSlots + col + row * kHotbarSlots,
                           .x = left + col * kSlotPitch,
                           .y = top + row * kSlotPitch,
                           .kind = SlotKind::Storage});
    }
  }
}

/** The hotbar slots (inventory 0-8) as one row, first item corner at (left, top). */
void addHotbarRow(std::vector<Slot> &slots, int left, int top) {
  for (int col = 0; col < kHotbarSlots; ++col) {
    slots.push_back(Slot{.index = col, .x = left + col * kSlotPitch, .y = top, .kind = SlotKind::Hotbar});
  }
}

/** Inventory index of the i-th armor slot counted from the head (vanilla stores feet first). */
int armorFromHead(int i) { return kArmorBase + kArmorSlots - 1 - i; }

} // namespace

std::vector<Slot> survivalSlots() {
  std::vector<Slot> slots;
  for (int i = 0; i < kArmorSlots; ++i) { // head first, like vanilla's InventoryMenu
    slots.push_back(Slot{.index = armorFromHead(i), .x = 8, .y = 8 + i * kSlotPitch, .kind = SlotKind::Armor});
  }
  addStorageRows(slots, 8, 84);
  addHotbarRow(slots, 8, 142);
  slots.push_back(Slot{.index = kOffhand, .x = 77, .y = 62, .kind = SlotKind::Offhand});
  return slots;
}

std::vector<Slot> creativeInventorySlots() {
  std::vector<Slot> slots;
  for (int i = 0; i < kArmorSlots; ++i) { // head, chest, legs, feet in two columns (vanilla selectTab)
    slots.push_back(
        Slot{.index = armorFromHead(i), .x = 54 + (i / 2) * 54, .y = 6 + (i % 2) * 27, .kind = SlotKind::Armor});
  }
  addStorageRows(slots, 9, 54);
  addHotbarRow(slots, 9, 112);
  slots.push_back(Slot{.index = kOffhand, .x = 35, .y = 20, .kind = SlotKind::Offhand});
  return slots;
}

std::vector<Slot> creativeHotbarSlots() {
  std::vector<Slot> slots;
  addHotbarRow(slots, 9, 112);
  return slots;
}

void creativeGridClick(Menu &menu, const ItemStack &item, int button, ClickType type, bool shift,
                       const Menu::DropFn &drop) {
  ItemStack &carried = menu.carried;
  switch (type) {
  case ClickType::Swap:
    if (!item.empty() && button >= 0 && button < kHotbarSlots) {
      menu.inv().items[static_cast<size_t>(button)] = ItemStack{.block = item.block, .count = kMax};
    }
    return;
  case ClickType::Clone:
    if (carried.empty() && !item.empty()) {
      carried = ItemStack{.block = item.block, .count = kMax};
    }
    return;
  case ClickType::Throw:
    if (!item.empty()) {
      drop(ItemStack{.block = item.block, .count = static_cast<std::uint16_t>(button == 0 ? 1 : kMax)});
    }
    return;
  default:
    break;
  }
  if (!carried.empty() && !item.empty() && carried.block == item.block) {
    if (button == 0) {
      if (shift) {
        carried.count = kMax;
      } else if (carried.count < kMax) {
        ++carried.count;
      }
    } else {
      --carried.count;
    }
  } else if (!item.empty() && carried.empty()) {
    carried = ItemStack{.block = item.block, .count = static_cast<std::uint16_t>(shift ? kMax : 1)};
  } else if (button == 0) {
    carried = {};
  } else if (!carried.empty()) {
    --carried.count;
  }
  carried.clearIfEmpty();
}

} // namespace inv
