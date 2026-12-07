#pragma once

// Just enough HLSL to compile shaders/terrain_noise.hlsl as C++ (terrain_parity_test.cpp): float2/3/4 with
// component-wise arithmetic, and the intrinsics that file calls. Scalar code, built with -ffp-contract=off like the
// SIMD port, so both round the same way the shader does.

#include "shaders/vegetation_shared.hlsl"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace hlsl {

using uint = std::uint32_t;
using vegetation::int2;
using std::abs;
using std::clamp;
using std::floor;
using std::max;
using std::sqrt;

struct float2 {
  float x = 0.0f;
  float y = 0.0f;

  constexpr float2() = default;
  constexpr float2(float value) : x(value), y(value) {} // NOLINT: HLSL splats scalars implicitly
  constexpr float2(float x_, float y_) : x(x_), y(y_) {}
  constexpr explicit float2(int2 cell) : x(static_cast<float>(cell.x)), y(static_cast<float>(cell.y)) {}
  /** HLSL int2(float2): truncates toward zero. */
  constexpr explicit operator int2() const { return {static_cast<std::int32_t>(x), static_cast<std::int32_t>(y)}; }
};

struct float3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;

  constexpr float3() = default;
  constexpr float3(float value) : x(value), y(value), z(value) {} // NOLINT: HLSL splats scalars implicitly
  constexpr float3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
  constexpr float3(float x_, float2 yz_) : x(x_), y(yz_.x), z(yz_.y) {}
  /** The .yz swizzle; terrain_parity_test.cpp maps `.yz` onto this while including the shader. */
  constexpr float2 yz() const { return {y, z}; }
};

struct float4 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float w = 0.0f;

  constexpr float &operator[](uint i) { return i == 0u ? x : i == 1u ? y : i == 2u ? z : w; }
};

constexpr float2 operator+(float2 a, float2 b) { return {a.x + b.x, a.y + b.y}; }
constexpr float2 operator-(float2 a, float2 b) { return {a.x - b.x, a.y - b.y}; }
constexpr float2 operator*(float2 a, float2 b) { return {a.x * b.x, a.y * b.y}; }
constexpr float2 operator/(float2 a, float2 b) { return {a.x / b.x, a.y / b.y}; }
constexpr float2 &operator+=(float2 &a, float2 b) { return a = a + b; }

constexpr float3 operator+(float3 a, float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
constexpr float3 operator*(float3 a, float3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
constexpr float3 operator/(float3 a, float3 b) { return {a.x / b.x, a.y / b.y, a.z / b.z}; }
constexpr float3 &operator+=(float3 &a, float3 b) { return a = a + b; }

constexpr int2 operator+(int2 a, int2 b) { return {a.x + b.x, a.y + b.y}; }

inline float2 floor(float2 v) { return {std::floor(v.x), std::floor(v.y)}; }
constexpr float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
inline float length(float2 v) { return std::sqrt(dot(v, v)); }
/** SPIR-V FMix, which HLSL lerp compiles to, in its specified operation order. */
constexpr float lerp(float x, float y, float s) { return x * (1.0f - s) + y * s; }
constexpr float saturate(float v) { return std::clamp(v, 0.0f, 1.0f); }
constexpr float sign(float v) { return v > 0.0f ? 1.0f : v < 0.0f ? -1.0f : 0.0f; }
constexpr float asfloat(uint bits) { return std::bit_cast<float>(bits); }

} // namespace hlsl
