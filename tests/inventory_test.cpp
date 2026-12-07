#include "inventory.hpp"

#include <gtest/gtest.h>

#include <ostream>
#include <vector>

/** Readable failure messages (gtest finds this by argument-dependent lookup). */
void PrintTo(const ItemStack &stack, std::ostream *out) { *out << stack.count << " x block " << stack.block; }

namespace {

constexpr std::uint16_t kStone = 1;
constexpr std::uint16_t kDirt = 2;

const inv::Menu::DropFn kKeepDrops = [](const ItemStack &) {};

/** Slot id of inventory index `index` in `menu`. */
int slotIdOf(const inv::Menu &menu, int index) {
  const std::vector<inv::Slot> &slots = menu.slots();
  for (int id = 0; id < static_cast<int>(slots.size()); ++id) {
    if (slots[static_cast<std::size_t>(id)].index == index) {
      return id;
    }
  }
  return -1;
}

class SurvivalMenu : public ::testing::Test {
protected:
  inv::Inventory inventory;
  inv::Menu menu{inventory, inv::survivalSlots()};

  void leftClick(int index) { menu.click(slotIdOf(menu, index), 0, inv::ClickType::Pickup, false, kKeepDrops); }
  void rightClick(int index) { menu.click(slotIdOf(menu, index), 1, inv::ClickType::Pickup, false, kKeepDrops); }
};

TEST(InventoryAdd, MergesIntoTheSelectedSlotFirst) {
  inv::Inventory inventory;
  inventory.items[0] = {kStone, 10};
  inventory.items[4] = {kStone, 10};
  inventory.selected = 4;
  inventory.add({kStone, 5});
  EXPECT_EQ(inventory.items[4], (ItemStack{kStone, 15}));
}

TEST(InventoryAdd, NewItemsGoToTheFirstEmptySlot) {
  inv::Inventory inventory;
  inventory.selected = 4;
  inventory.add({kStone, 10});
  EXPECT_EQ(inventory.items[0], (ItemStack{kStone, 10}));
}

TEST(InventoryAdd, OverflowGoesToTheFirstEmptySlot) {
  inv::Inventory inventory;
  inventory.add({kStone, 100});
  EXPECT_EQ(inventory.items[1], (ItemStack{kStone, 100 - kMaxInventoryStack}));
}

TEST(InventoryAdd, ReturnsWhatDoesNotFit) {
  inv::Inventory inventory;
  for (int i = 0; i < inv::kMainSlots; ++i) {
    inventory.items[static_cast<std::size_t>(i)] = {kDirt, kMaxInventoryStack};
  }
  EXPECT_EQ(inventory.add({kStone, 5}), (ItemStack{kStone, 5}));
}

TEST_F(SurvivalMenu, LeftClickPicksUpTheWholeStack) {
  inventory.items[9] = {kStone, 30};
  leftClick(9);
  EXPECT_EQ(menu.carried, (ItemStack{kStone, 30}));
}

TEST_F(SurvivalMenu, RightClickPicksUpTheLargerHalf) {
  inventory.items[9] = {kStone, 31};
  rightClick(9);
  EXPECT_EQ(menu.carried, (ItemStack{kStone, 16}));
}

TEST_F(SurvivalMenu, RightClickPlacesOne) {
  menu.carried = {kStone, 5};
  rightClick(9);
  EXPECT_EQ(inventory.items[9], (ItemStack{kStone, 1}));
}

TEST_F(SurvivalMenu, LeftClickMergesUpToTheStackLimit) {
  inventory.items[9] = {kStone, 60};
  menu.carried = {kStone, 10};
  leftClick(9);
  EXPECT_EQ(menu.carried, (ItemStack{kStone, 6}));
}

TEST_F(SurvivalMenu, LeftClickSwapsDifferentItems) {
  inventory.items[9] = {kDirt, 3};
  menu.carried = {kStone, 7};
  leftClick(9);
  EXPECT_EQ(menu.carried, (ItemStack{kDirt, 3}));
}

TEST_F(SurvivalMenu, ClickOutsideDropsTheCarriedStack) {
  std::vector<ItemStack> dropped;
  menu.carried = {kStone, 7};
  menu.click(inv::Menu::kOutside, 0, inv::ClickType::Pickup, false,
             [&](const ItemStack &stack) { dropped.push_back(stack); });
  EXPECT_EQ(dropped, (std::vector<ItemStack>{{kStone, 7}}));
}

} // namespace
