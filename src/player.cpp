#include "player.hpp"

#include "camera.hpp"
#include "cpu_world.hpp"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>

namespace {

// Vanilla constants (per tick, blocks).
constexpr double kTickSeconds = 1.0 / 20.0;
constexpr double kHalfWidth = 0.3;
constexpr double kStandingHeight = 1.8;
constexpr double kSneakingHeight = 1.5;
constexpr float kStandingEye = 1.62f;
constexpr float kSneakingEye = 1.27f;
constexpr double kGravity = 0.08;
constexpr double kVerticalDrag = 0.98;
constexpr double kJumpVelocity = 0.42;
constexpr double kSprintJumpBoost = 0.2;
constexpr double kGroundSlipperiness = 0.6;
constexpr double kAirFriction = 0.91;
constexpr double kWalkSpeed = 0.1;
constexpr double kSprintMultiplier = 1.3;
constexpr double kAirSpeed = 0.02;
constexpr double kSneakInputScale = 0.3;
constexpr double kFlySpeed = 0.05;
constexpr double kFlyVertical = kFlySpeed * 3.0;
constexpr double kFlyVerticalDamping = 0.6;
// Water (vanilla 1.13+ LivingEntity.travel).
constexpr double kWaterSpeed = 0.02;
constexpr double kWaterFriction = 0.8;
constexpr double kSwimFriction = 0.9;
constexpr double kWaterVerticalDrag = 0.8;
constexpr double kWaterGravity = 0.005; // kGravity / 16
constexpr double kWaterVerticalPush = 0.04;
constexpr double kLedgeJump = 0.3;
constexpr double kWaterBoxShrink = 0.4;  // grow(0, -0.4, 0)
constexpr double kEyeWaterOffset = 0.11; // vanilla eye-in-fluid check
constexpr double kSwimmingHeight = 0.6;
constexpr float kSwimmingEye = 0.4f;
constexpr double kDoubleTapSeconds = 0.35; // 7 ticks
constexpr int kMaxTicksPerFrame = 10;      // after a stall, drop time instead of spiraling
// Fall damage follows the real-world injury of the same drop height (1 block = 1 m), not Minecraft's ~32 m/s^2
// gravity: superlinear in height, +-20% per landing. Water only cushions dives under ~12 m.
constexpr double kSafeFallHeight = 2.5;
constexpr double kFatalFallHeight = 15.0;
constexpr double kSafeWaterFallHeight = 12.0;
constexpr double kFatalWaterFallHeight = 50.0;
constexpr double kFallDamageExponent = 1.5;
constexpr double kFallDamageVariation = 0.2;
constexpr int kHurtFlashTicks = 10;
constexpr double kStepHeight = 1.0;     // walking up ledges this tall without jumping (vanilla: 0.6)
constexpr float kStepSmoothing = 12.0f; // camera catch-up rate after a step (1/s)
constexpr int kRegenIntervalTicks = 80; // one health point per 4 seconds
constexpr float kViewSmoothing = 15.0f; // eye height and FOV catch-up rate (1/s)
constexpr float kSprintFovScale = 1.1f;
constexpr double kStopSpeed = 0.003; // blocks / tick: slower motion components snap to 0 (vanilla)
constexpr double kMinInputLength = 1.0e-4;
// 0.16277136 / slipperiness^3 == 1 for normal blocks: walking speed comes out as the base movement speed.
constexpr double kGroundAccelerationScale = 0.16277136;
constexpr double kLedgeHopClearance = 0.6; // blocks the box is raised to test a swim ledge hop
// Sprint-swimming pulls motion.y toward the look direction faster when looking steeply down.
constexpr double kSteepDiveLookY = -0.2;
constexpr double kDivePullRate = 0.085;
constexpr double kSwimPullRate = 0.06;
constexpr double kHeadWaterOffset = 0.1; // the "water above the head" cell is this far under the box top
constexpr double kSneakGuardStep = 0.05; // blocks the sneak guard shortens a move by per try
constexpr double kStepEpsilon = 1.0e-9;

/** Whether `key` is held, counting only while the cursor is captured (an open screen owns the keyboard). */
bool keyDown(GLFWwindow *window, bool captured, int key) { return captured && glfwGetKey(window, key) == GLFW_PRESS; }

/** +1 when only `positive` is held, -1 when only `negative` is, else 0. */
float keyAxis(GLFWwindow *window, bool captured, int positive, int negative) {
  return (keyDown(window, captured, positive) ? 1.0f : 0.0f) - (keyDown(window, captured, negative) ? 1.0f : 0.0f);
}

/** A sneak-guarded move component shortened by one step toward 0 (snapping to 0 when shorter than a step). */
double shortenTowardZero(double move) {
  return std::abs(move) < kSneakGuardStep ? 0.0 : move - std::copysign(kSneakGuardStep, move);
}

/** Cell coordinate containing `v`. */
int cellOf(double v) { return static_cast<int>(std::floor(v)); }

} // namespace

void Player::spawn(const glm::dvec3 &feet) {
  stepLift = 0.0f;
  spawnPoint = feet;
  position = previousPosition = feet;
  motion = glm::dvec3(0.0);
  fallDistance = 0.0;
  frozen = true;
}

void Player::restore(const glm::dvec3 &feet, const glm::dvec3 &spawn, float health, GameMode mode) {
  setGameMode(mode);
  spawnPoint = spawn;
  position = previousPosition = feet;
  motion = glm::dvec3(0.0);
  fallDistance = 0.0;
  hp = std::clamp(health, 1.0f, kMaxHealth);
  stepLift = 0.0f;
  frozen = true;
}

void Player::setGameMode(GameMode mode) {
  if (mode == currentGameMode) {
    return;
  }
  lastGameMode = currentGameMode;
  currentGameMode = mode;
  fallDistance = 0.0;
  if (mode == GameMode::Spectator) {
    currentMode = Mode::Spectator;
    motion = glm::dvec3(0.0);
    previousPosition = position;
    sprinting = sneaking = swimmingPose = false;
  } else if (mode == GameMode::Creative) {
    if (currentMode == Mode::Spectator) {
      currentMode = Mode::Flying;
    }
  } else {
    currentMode = Mode::Walking;
  }
}

void Player::scrollSpectatorSpeed(int steps) {
  const int count = static_cast<int>(spectatorSpeeds.size());
  const int index = std::clamp(static_cast<int>(spectatorSpeedIndex) + steps, 0, count - 1);
  spectatorSpeedIndex = static_cast<std::size_t>(index);
}

void Player::damage(float amount) {
  if (amount <= 0.0f || !survivalLike()) {
    return;
  }
  hp = std::max(hp - amount, 0.0f);
  hurtTicks = kHurtFlashTicks;
  regenTicks = 0;
  if (hp <= 0.0f) {
    respawn();
  }
}

void Player::respawn() {
  stepLift = 0.0f;
  std::clog << "You died\n";
  ++deaths;
  lastDeathPosition = position;
  currentMode = Mode::Walking; // only survival and adventure die
  position = previousPosition = spawnPoint;
  motion = glm::dvec3(0.0);
  fallDistance = 0.0;
  hp = kMaxHealth;
  sprinting = sneaking = swimmingPose = false;
  frozen = true; // wait for the spawn column, like spawn()
}

namespace {

/**
 * Health points lost from a fall.
 *
 * @param height Fall distance, in blocks.
 * @param safeHeight Largest harmless fall (ground or water constant).
 * @param fatalHeight Fall that costs about kMaxHealth (ground or water constant).
 * @param random Source of the +-kFallDamageVariation randomization.
 * @return whole health points.
 */
float fallDamage(double height, double safeHeight, double fatalHeight, std::mt19937 &random) {
  if (height <= safeHeight) {
    return 0.0f;
  }
  std::uniform_real_distribution<double> variation(1.0 - kFallDamageVariation, 1.0 + kFallDamageVariation);
  const double severity = (height - safeHeight) / (fatalHeight - safeHeight);
  const double points = Player::kMaxHealth * std::pow(severity, kFallDamageExponent) * variation(random);
  return static_cast<float>(std::round(points)); // whole points; a tiny jolt rounds to nothing
}

} // namespace

void Player::updateFall(double deltaY) {
  if (currentMode != Mode::Walking) {
    fallDistance = 0.0;
    return;
  }
  if (inWater) {
    // Only the tick you hit the water carries a fall; it resets every tick after.
    damage(fallDamage(fallDistance, kSafeWaterFallHeight, kFatalWaterFallHeight, fallRandom));
    fallDistance = 0.0;
    return;
  }
  if (onGround) {
    damage(fallDamage(fallDistance, kSafeFallHeight, kFatalFallHeight, fallRandom));
    fallDistance = 0.0;
  } else if (deltaY < 0.0) {
    fallDistance -= deltaY;
  }
}

void Player::handleKey(int key, int action) {
  if (action != GLFW_PRESS) {
    return;
  }
  const double now = glfwGetTime();
  if (key == GLFW_KEY_E && currentMode == Mode::Spectator) {
    spectatorSpeedIndex = (spectatorSpeedIndex + 1) % spectatorSpeeds.size();
  }
  if (key == GLFW_KEY_SPACE && currentGameMode == GameMode::Creative) {
    if (now - lastJumpPress < kDoubleTapSeconds) {
      currentMode = currentMode == Mode::Flying ? Mode::Walking : Mode::Flying;
      motion.y = 0.0;
      lastJumpPress = -1.0;
    } else {
      lastJumpPress = now;
    }
  }
  if (key == GLFW_KEY_W) {
    if (now - lastForwardPress < kDoubleTapSeconds) {
      sprintFromDoubleTap = true;
    }
    lastForwardPress = now;
  }
}

double Player::boxHeight() const {
  if (swimmingPose) {
    return kSwimmingHeight;
  }
  return sneaking ? kSneakingHeight : kStandingHeight;
}

glm::dvec3 Player::eyePosition() const {
  const double alpha = std::clamp(tickAccumulator / kTickSeconds, 0.0, 1.0);
  const glm::dvec3 feet = currentMode == Mode::Spectator ? position : glm::mix(previousPosition, position, alpha);
  return feet + glm::dvec3(0.0, static_cast<double>(eyeHeight - stepLift), 0.0);
}

void Player::update(GLFWwindow *window, float deltaTime, const Camera &camera, const cpuworld::CpuWorld &world) {
  if (currentMode == Mode::Spectator) {
    flySpectator(window, deltaTime, camera);
    return;
  }

  // Hold still until the terrain under the player is in RAM (Minecraft's "loading terrain").
  const int32_t columnX = cpuworld::floorDiv(static_cast<int32_t>(std::floor(position.x)), CHUNK_SIZE);
  const int32_t columnZ = cpuworld::floorDiv(static_cast<int32_t>(std::floor(position.z)), CHUNK_SIZE);
  frozen = !world.columnLoaded(columnX, columnZ);
  if (frozen) {
    tickAccumulator = 0.0;
    previousPosition = position;
    return;
  }
  popOutOfTerrain(world);

  const Input input = readInput(window, camera.cursorCaptured());
  tickAccumulator += static_cast<double>(deltaTime);
  int ticks = 0;
  while (tickAccumulator >= kTickSeconds) {
    tickAccumulator -= kTickSeconds;
    if (++ticks > kMaxTicksPerFrame) {
      tickAccumulator = 0.0;
      break;
    }
    previousPosition = position;
    tick(input, camera.yaw(), camera.front().y, world);
    if (frozen) { // died and respawned: wait for the spawn column before simulating again
      tickAccumulator = 0.0;
      break;
    }
  }
  smoothView(deltaTime);
}

void Player::flySpectator(GLFWwindow *window, float deltaTime, const Camera &camera) {
  // The old free-fly camera: no collision, no ticks.
  const bool captured = camera.cursorCaptured();
  const glm::vec3 front = camera.front();
  const glm::vec3 right = glm::normalize(glm::cross(front, glm::vec3(0.0f, 1.0f, 0.0f)));
  const double step = spectatorSpeeds[spectatorSpeedIndex] * static_cast<double>(deltaTime);
  glm::dvec3 delta(0.0);
  if (keyDown(window, captured, GLFW_KEY_W)) {
    delta += glm::dvec3(front);
  }
  if (keyDown(window, captured, GLFW_KEY_S)) {
    delta -= glm::dvec3(front);
  }
  if (keyDown(window, captured, GLFW_KEY_D)) {
    delta += glm::dvec3(right);
  }
  if (keyDown(window, captured, GLFW_KEY_A)) {
    delta -= glm::dvec3(right);
  }
  if (keyDown(window, captured, GLFW_KEY_SPACE)) {
    delta.y += 1.0;
  }
  if (keyDown(window, captured, GLFW_KEY_LEFT_SHIFT)) {
    delta.y -= 1.0;
  }
  position += delta * step;
  previousPosition = position;
  stepLift = 0.0f;
  eyeHeight = kStandingEye;
  fovScale = 1.0f;
  swimmingPose = false;
  sneaking = false;
  frozen = false;
}

void Player::popOutOfTerrain(const cpuworld::CpuWorld &world) {
  // Spawned inside terrain (or the terrain changed): pop up to the first free spot.
  const cpuworld::WorldCells cells(world);
  while (collision::collides(boxAt(position, boxHeight()), cells) && position.y < world::kMaxTerrainHeight + 2) {
    position.y = std::floor(position.y) + 1.0;
    previousPosition = position;
  }
}

Player::Input Player::readInput(GLFWwindow *window, bool captured) {
  Input input;
  input.forward = keyAxis(window, captured, GLFW_KEY_W, GLFW_KEY_S);
  input.strafe = keyAxis(window, captured, GLFW_KEY_D, GLFW_KEY_A);
  input.jump = keyDown(window, captured, GLFW_KEY_SPACE);
  input.sneak = keyDown(window, captured, GLFW_KEY_LEFT_SHIFT);
  if (!keyDown(window, captured, GLFW_KEY_W)) {
    sprintFromDoubleTap = false;
  }
  input.sprint = keyDown(window, captured, GLFW_KEY_LEFT_CONTROL) || sprintFromDoubleTap;
  return input;
}

void Player::smoothView(float deltaTime) {
  // Smooth the eye height and FOV toward their targets (per frame, frame-rate independent).
  const float blend = 1.0f - std::exp(-deltaTime * kViewSmoothing);
  stepLift *= std::exp(-deltaTime * kStepSmoothing);
  const float targetEye = swimmingPose                               ? kSwimmingEye
                          : sneaking && currentMode == Mode::Walking ? kSneakingEye
                                                                     : kStandingEye;
  eyeHeight += (targetEye - eyeHeight) * blend;
  const float targetFov = sprinting ? kSprintFovScale : 1.0f;
  fovScale += (targetFov - fovScale) * blend;
}

void Player::tick(const Input &input, float yawDegrees, float lookY, const cpuworld::CpuWorld &world) {
  const bool flying = currentMode == Mode::Flying;
  const cpuworld::WorldCells cells(world);
  auto fullBoxFree = [&] { return !collision::collides(boxAt(position, kStandingHeight), cells); };

  updateWaterState(world);
  const bool swimPhysics = inWater && !flying;

  // Sneaking shrinks the box; standing back up needs room for the full height.
  if (flying) {
    sneaking = false;
  } else if (input.sneak) {
    sneaking = true;
  } else if (sneaking) {
    sneaking = !fullBoxFree();
  }

  // Sprint: needs forward input; stops on sneaking or running into a wall.
  if (input.sprint && input.forward > 0.0f && !sneaking) {
    sprinting = true;
  }
  if (input.forward <= 0.0f || sneaking || collidedHorizontally) {
    sprinting = false;
  }

  // Sprint-swim pose: starts when sprinting with the eyes underwater; leaving it needs headroom (else crawl).
  if (!swimmingPose && sprinting && eyesInWater && !flying) {
    swimmingPose = true;
  } else if (swimmingPose && (!sprinting || !inWater || flying)) {
    swimmingPose = !fullBoxFree();
  }
  const bool sprintSwimming = swimmingPose && sprinting && swimPhysics;
  const bool crawling = swimmingPose && !sprintSwimming && !swimPhysics && !flying;

  double forward = input.forward;
  double strafe = input.strafe;
  if ((sneaking && !swimmingPose) || crawling) {
    forward *= kSneakInputScale;
    strafe *= kSneakInputScale;
  }

  const double yaw = glm::radians(static_cast<double>(yawDegrees));
  // Camera yaw -90 faces -z; forward is (cos yaw, sin yaw) in x/z, right is (-sin yaw, cos yaw).
  const glm::dvec2 forwardDir(std::cos(yaw), std::sin(yaw));
  const glm::dvec2 rightDir(-std::sin(yaw), std::cos(yaw));

  if (flying) {
    if (input.sneak) {
      motion.y -= kFlyVertical;
    }
    if (input.jump) {
      motion.y += kFlyVertical;
    }
  } else if (swimPhysics) {
    if (input.jump)
      motion.y += kWaterVerticalPush; // handleFluidJump
    if (input.sneak) {
      motion.y -= kWaterVerticalPush;
    }
  } else if (input.jump && onGround) {
    motion.y = kJumpVelocity;
    if (sprinting) {
      motion.x += forwardDir.x * kSprintJumpBoost;
      motion.z += forwardDir.y * kSprintJumpBoost;
    }
  }

  // Sprint-swimming steers vertically toward the look direction (PlayerEntity.travel). Looking up only pulls you
  // up while holding Space or with water above the head, so it doesn't launch you out at the surface.
  if (sprintSwimming) {
    const double look = static_cast<double>(lookY);
    const double pullRate = look < kSteepDiveLookY ? kDivePullRate : kSwimPullRate;
    const bool waterAbove =
        world.isInfiniteSource(cellOf(position.x), cellOf(position.y + 1.0 - kHeadWaterOffset), cellOf(position.z));
    if (look <= 0.0 || input.jump || waterAbove) {
      motion.y += (look - motion.y) * pullRate;
    }
  }

  // Acceleration from input (Entity.moveRelative): input normalized to at most 1, times the movement factor.
  const Traction traction = currentTraction(flying, swimPhysics, sprintSwimming);
  const double speed = traction.speed;
  double inputLength = std::sqrt(forward * forward + strafe * strafe);
  if (inputLength >= kMinInputLength) {
    inputLength = std::max(inputLength, 1.0);
    const double scale = speed / inputLength;
    const double forwardAccel = forward * scale;
    const double strafeAccel = strafe * scale;
    motion.x += forwardDir.x * forwardAccel + rightDir.x * strafeAccel;
    motion.z += forwardDir.y * forwardAccel + rightDir.y * strafeAccel;
  }

  move(motion, (sneaking || crawling) && onGround && !flying && !inWater, world);
  updateFall(position.y - previousPosition.y);
  updateHealthTimers();

  if (flying) {
    motion.y *= kFlyVerticalDamping;
    if (onGround) {
      currentMode = Mode::Walking; // landing ends flight
    }
  } else if (swimPhysics) {
    motion.y *= kWaterVerticalDrag;
    if (!sprintSwimming) {
      motion.y -= kWaterGravity;
    }
  } else {
    motion.y = (motion.y - kGravity) * kVerticalDrag;
  }
  motion.x *= traction.friction;
  motion.z *= traction.friction;

  // Swimming into a ledge: hop out if the box raised by 0.6 (plus this tick's motion) is free and dry.
  if (swimPhysics && collidedHorizontally) {
    const glm::dvec3 offset(motion.x, motion.y + kLedgeHopClearance - (position.y - previousPosition.y), motion.z);
    const collision::Box raised = boxAt(position + offset, boxHeight());
    if (!collision::collides(raised, cells) && !collision::inWater(raised, cells)) {
      motion.y = kLedgeJump;
    }
  }

  // Minecraft zeroes tiny velocities so the player comes to a full stop.
  for (int axis = 0; axis < 3; ++axis) {
    if (std::abs(motion[axis]) < kStopSpeed) {
      motion[axis] = 0.0;
    }
  }
}

void Player::updateWaterState(const cpuworld::CpuWorld &world) {
  // The box shrunk by 0.4 top and bottom (a 0.6 box ends up as [0.2, 0.4]), and the cell just below the eyes.
  double low = position.y + kWaterBoxShrink;
  double high = position.y + boxHeight() - kWaterBoxShrink;
  if (low > high) {
    std::swap(low, high);
  }
  inWater = collision::inWater({glm::dvec3(position.x - kHalfWidth, low, position.z - kHalfWidth),
                                glm::dvec3(position.x + kHalfWidth, high, position.z + kHalfWidth)},
                               cpuworld::WorldCells(world));
  const double eyeY = position.y + static_cast<double>(eyeHeight) - kEyeWaterOffset;
  eyesInWater = world.isInfiniteSource(cellOf(position.x), cellOf(eyeY), cellOf(position.z));
}

Player::Traction Player::currentTraction(bool flying, bool swimPhysics, bool sprintSwimming) const {
  const double sprintFactor = sprinting ? kSprintMultiplier : 1.0;
  if (flying) {
    return {.speed = sprinting ? kFlySpeed * 2.0 : kFlySpeed, .friction = kAirFriction};
  }
  if (swimPhysics) {
    return {.speed = kWaterSpeed, .friction = sprintSwimming ? kSwimFriction : kWaterFriction};
  }
  if (onGround) {
    const double slipperiness = kGroundSlipperiness * kAirFriction;
    return {.speed =
                kWalkSpeed * sprintFactor * (kGroundAccelerationScale / (slipperiness * slipperiness * slipperiness)),
            .friction = slipperiness};
  }
  return {.speed = kAirSpeed * sprintFactor, .friction = kAirFriction};
}

void Player::updateHealthTimers() {
  if (hurtTicks > 0) {
    --hurtTicks;
  }
  if (hp < kMaxHealth && ++regenTicks >= kRegenIntervalTicks) {
    hp = std::min(hp + 1.0f, kMaxHealth);
    regenTicks = 0;
  }
}

bool Player::overlapsBlock(int x, int y, int z) const {
  if (currentMode == Mode::Spectator) {
    return false;
  }
  return collision::overlapsCell(boxAt(position, boxHeight()), x, y, z);
}

collision::Box Player::boxAt(const glm::dvec3 &feet, double height) const {
  return {feet + glm::dvec3(-kHalfWidth, 0.0, -kHalfWidth), feet + glm::dvec3(kHalfWidth, height, kHalfWidth)};
}

void Player::move(glm::dvec3 delta, bool sneakGuard, const cpuworld::CpuWorld &world) {
  const cpuworld::WorldCells cells(world);
  const double height = boxHeight();
  collision::Box box = boxAt(position, height);
  const glm::dvec3 wanted = delta;

  // Sneaking on the ground: shrink the horizontal move until the box would still stand on something.
  if (sneakGuard) {
    /** Whether the box shifted by (dx, dz) still has a collidable block within 1 block below it. */
    auto supported = [&](double dx, double dz) {
      return collision::collides({box.min + glm::dvec3(dx, -1.0, dz), box.max + glm::dvec3(dx, -height, dz)}, cells);
    };
    while (delta.x != 0.0 && !supported(delta.x, 0.0)) {
      delta.x = shortenTowardZero(delta.x);
    }
    while (delta.z != 0.0 && !supported(0.0, delta.z)) {
      delta.z = shortenTowardZero(delta.z);
    }
    while (delta.x != 0.0 && delta.z != 0.0 && !supported(delta.x, delta.z)) {
      delta.x = shortenTowardZero(delta.x);
      delta.z = shortenTowardZero(delta.z);
    }
  }

  const collision::Box start = box;
  const glm::dvec3 guarded = delta; // after the sneak guard
  const auto clipAxis = [&](int axis, double d) { return collision::clipAxis(box, axis, d, cells); };
  delta.y = clipAxis(1, delta.y);
  delta.x = clipAxis(0, delta.x);
  delta.z = clipAxis(2, delta.z);
  bool landed = delta.y != guarded.y && guarded.y < 0.0;

  // Step up (Entity.move's stepHeight): walking into a ledge up to kStepHeight tall, retry the move raised by that
  // much, then settle back down onto whatever is there. Kept only if it gets further horizontally.
  const bool blockedHorizontally = delta.x != guarded.x || delta.z != guarded.z;
  if (currentMode == Mode::Walking && blockedHorizontally && (onGround || landed)) {
    const collision::Box normal = box;
    const glm::dvec3 normalDelta = delta;
    box = start;
    glm::dvec3 stepped;
    const double stepUp = clipAxis(1, kStepHeight);
    stepped.x = clipAxis(0, guarded.x);
    stepped.z = clipAxis(2, guarded.z);
    const double settleDown = clipAxis(1, -stepUp + std::min(guarded.y, 0.0));
    stepped.y = stepUp + settleDown;
    const double normalDist = normalDelta.x * normalDelta.x + normalDelta.z * normalDelta.z;
    const double steppedDist = stepped.x * stepped.x + stepped.z * stepped.z;
    if (steppedDist > normalDist + kStepEpsilon && stepped.y > kStepEpsilon) {
      delta = stepped;
      landed = true;
      // The camera eases up instead of popping a full block: the render interpolation starts from the raised
      // height, and stepLift (decaying per frame) holds the eye back.
      stepLift += static_cast<float>(stepped.y);
      previousPosition.y += stepped.y;
    } else {
      box = normal;
    }
  }

  position = glm::dvec3((box.min.x + box.max.x) * 0.5, box.min.y, (box.min.z + box.max.z) * 0.5);
  const bool collidedVertically = delta.y != wanted.y;
  collidedHorizontally = delta.x != wanted.x || delta.z != wanted.z;
  onGround = landed;
  if (delta.x != wanted.x) {
    motion.x = 0.0;
  }
  if (delta.z != wanted.z) {
    motion.z = 0.0;
  }
  if (collidedVertically) {
    motion.y = 0.0;
  }
}
