#pragma once

// Private to the engine target: VulkanEngine's state and methods, defined across the renderer*.cpp files.
#include "renderer.hpp"
#include "block_registry.hpp"
#include "camera.hpp"
#include "chunk_slots.hpp"
#include "clipmap_culler.hpp"
#include "cpu_world.hpp"
#include "gui.hpp"
#include "inventory.hpp"
#include "item_entity.hpp"
#include "lod_overrides.hpp"
#include "job_pool.hpp"
#include "screens.hpp"
#include "lod.hpp"
#include "player.hpp"
#include "terrain_cpu.hpp"
#include "world.hpp"
#include "world_save.hpp"
#include "world_gen.hpp"
#include "world_select.hpp"

#include <algorithm>
#include <array>
#include <assert.h>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <vulkan/vulkan_raii.hpp>

// GLFW_INCLUDE_VULKAN (for glfwCreateWindowSurface) is defined in pch.hpp, which includes these first. No GLM_FORCE_*
// defines here: they would have no effect after the PCH (see the projection in updateUniformBuffer).
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <stb/stb_image.h> // implementation in stb_image_impl.cpp
#include <stb/stb_image_write.h>

constexpr uint32_t WIDTH = 800;
constexpr uint32_t HEIGHT = 600;
constexpr int MAX_FRAMES_IN_FLIGHT = 2;
constexpr vk::SampleCountFlagBits RENDER_SAMPLE_COUNT = vk::SampleCountFlagBits::e2;
constexpr float BASE_FOV_RADIANS = glm::radians(70.0f);
constexpr vk::Format TAA_HISTORY_FORMAT = vk::Format::eR16G16B16A16Sfloat;
static_assert(sizeof(world::ChunkLod) == sizeof(int32_t) * 4);

inline const std::vector<char const *> validationLayers = {"VK_LAYER_KHRONOS_validation"};

#ifdef NDEBUG
constexpr bool enableValidationLayers = false;
#else
constexpr bool enableValidationLayers = true;
#endif

struct alignas(16) UniformBufferObject {
  glm::mat4 mvp;
  glm::mat4 previousMvp;
  glm::vec2 renderSize;
  uint32_t contourMode; // 1: elevation view (H), see scene_ubo.hlsl
  float farTintStart;   // see scene_ubo.hlsl
  float lodAoLighteningPerLevel;
  float nearPlane; // projection planes, for view depth from the depth buffer (water fog)
  float farPlane;
  alignas(16) glm::vec4 cameraPosition;
  glm::vec4 viewRayScale; // xy: 1 / proj[0][0], 1 / proj[1][1]; view ray per NDC unit, for fog distance. z: underwater
                          // w: border fog end (camera distance where the air fog is opaque)
  glm::vec4 hzbParams;    // xy: Hi-Z mip 0 size, z: mip count, w: 1 when it holds last frame's depth
  glm::mat4 cullMvp;      // task-shader frustum test: mvp, or the frozen one while LOD freeze (G) is on
  glm::vec4 cullCameraPosition; // run / quad facing tests: camera, or the frozen eye
  glm::mat4 cullPreviousMvp;    // Hi-Z test: the matrices the Hi-Z was built with (frozen with it under G)
  glm::vec4 layerHeights;       // xyz: the world type's layer tops (smooth mode)
  glm::vec4 layerDither;        // xyz: their per-column dither
};
static_assert(offsetof(UniformBufferObject, previousMvp) == 64);
static_assert(offsetof(UniformBufferObject, renderSize) == 128);
static_assert(offsetof(UniformBufferObject, contourMode) == 136);
static_assert(offsetof(UniformBufferObject, lodAoLighteningPerLevel) == 144);
static_assert(offsetof(UniformBufferObject, nearPlane) == 148);
static_assert(offsetof(UniformBufferObject, farPlane) == 152);
static_assert(offsetof(UniformBufferObject, cameraPosition) == 160);
static_assert(offsetof(UniformBufferObject, viewRayScale) == 176);
static_assert(offsetof(UniformBufferObject, hzbParams) == 192);
static_assert(offsetof(UniformBufferObject, cullMvp) == 208);
static_assert(offsetof(UniformBufferObject, cullCameraPosition) == 272);
static_assert(offsetof(UniformBufferObject, cullPreviousMvp) == 288);
static_assert(offsetof(UniformBufferObject, layerHeights) == 352);
static_assert(offsetof(UniformBufferObject, layerDither) == 368);
static_assert(sizeof(UniformBufferObject) == 384);

struct ChunkComputeParams {
  uint32_t horizontalChunkCount; // new columns this remesh (ColumnList entries)
  uint32_t retireCount;          // retired column slots (RetireList entries)
  uint32_t workPoolCapacity;     // work slots on the GPU (initWorkPool)
  uint32_t oceanBlock;           // block ID of the GPU clipmap's ocean surface quads
  // Block ID per terrain height layer (world::kTerrainLayerBlocks) and below the top block (kTerrainLayerFillerBlocks).
  std::array<uint32_t, world::kTerrainLayerBlocks.size()> layerBlocks;
  std::array<uint32_t, world::kTerrainLayerBlocks.size()> layerFillerBlocks;
  std::array<uint32_t, world::kTerrainLayerBlocks.size()> layerDeepBlocks; // kTerrainLayerDeepBlocks
  // First item of a batched dispatch (see dispatchBatchedZ): item = groupID.z + zBase.
  uint32_t zBase;
  uint32_t logBlock;    // world::kTreeLogBlock (tree placement: shaders/vegetation_shared.hlsl)
  uint32_t leavesBlock; // world::kTreeLeavesBlock
  uint32_t overrideMask; // edited-voxel index capacity - 1; 0: none (lod_overrides.hpp)
  uint32_t worldSalt;    // vegetation::gWorldSalt (hashCell in shaders/vegetation_shared.hlsl)
};
static_assert(offsetof(ChunkComputeParams, layerBlocks) == 16);
static_assert(offsetof(ChunkComputeParams, layerFillerBlocks) == 32);
static_assert(offsetof(ChunkComputeParams, layerDeepBlocks) == 48);
static_assert(offsetof(ChunkComputeParams, zBase) == 64);
static_assert(offsetof(ChunkComputeParams, leavesBlock) == 72);
static_assert(offsetof(ChunkComputeParams, overrideMask) == 76);
static_assert(offsetof(ChunkComputeParams, worldSalt) == 80);

// One entry per (block, face), indexed blockId * 6 + normalIndex. Matches BlockFace in slang.slang.
struct GpuBlockFace {
  uint32_t texture;
  uint32_t lodTexture;
  uint32_t flags; // BLOCK_FACE_* bits
  // Frame strips: frames of texture (bits 0-7) and lodTexture (8-15), ms per frame (16-31). Frame k of a texture is
  // at its slot + k.
  uint32_t animation;
  std::array<float, 4> lodTint;
  std::array<float, 4> tint;    // every LOD (blocks.txt `tint`)
  std::array<float, 4> farTint; // faded in with distance (blocks.txt `far_tint`)
};
static_assert(sizeof(GpuBlockFace) == 64);
constexpr uint32_t BLOCK_FACE_RANDOM_ROTATION = 1u << 0;
constexpr uint32_t BLOCK_FACE_HAS_LOD_TEXTURE = 1u << 1;
constexpr uint32_t BLOCK_FACE_FLUID = 1u << 2; // a liquid (drawn in the translucent pass)

// Push constant of the scene pipelines (geometry_shared.hlsl drawParams): which cluster set the task shader walks,
// and the debug view's tint (DEBUG_TINT_*).
struct GeometryPushConstants {
  uint32_t clusterCount;
  uint32_t debugTint;
  uint32_t pass;        // GEOMETRY_PASS_*
  uint32_t clusterBase; // mesh path: first cluster of this draw (CPU frustum culling draws runs of visible chunk slots)
  std::array<int32_t, 3> smoothOrigin; // smooth path: world block origin of the drawn chunk
  uint32_t padding;
  // Smooth LOD terrain (smoothLodFragMain): block ID per height layer, as ChunkComputeParams.
  std::array<uint32_t, 4> layerBlocks;
  std::array<uint32_t, 4> layerFillerBlocks;
  std::array<uint32_t, 4> layerDeepBlocks;
};
static_assert(sizeof(GeometryPushConstants) == 80);
constexpr uint32_t GEOMETRY_PASS_OPAQUE = 0u;
constexpr uint32_t GEOMETRY_PASS_TRANSLUCENT = 1u; // blended water: no back-face culling
constexpr uint32_t GEOMETRY_PASS_CUTOUT = 2u;      // non-opaque blocks: alpha-tested (fragCutout)
constexpr uint32_t DEBUG_TINT_OFF = 0u;
constexpr uint32_t DEBUG_TINT_LOD = 1u;
constexpr uint32_t DEBUG_TINT_CPU = 2u;
constexpr vk::ShaderStageFlags GEOMETRY_PUSH_STAGES =
    vk::ShaderStageFlagBits::eTaskEXT | vk::ShaderStageFlagBits::eMeshEXT | vk::ShaderStageFlagBits::eVertex |
    vk::ShaderStageFlagBits::eFragment;

// What the scene pass draws; X cycles through them.
enum class TerrainView { Both, LodOnly, RealOnly, Debug };

struct TaaParams {
  glm::vec2 inverseRenderSize;
  uint32_t historyValid;
  float depthRejectionThreshold;
};
static_assert(sizeof(TaaParams) == 16);

constexpr uint32_t TEXTURE_MIP_LEVELS = 5;
constexpr vk::Format TEXTURE_FORMAT = vk::Format::eR8G8B8A8Srgb;
constexpr vk::Format MOTION_FORMAT = vk::Format::eR16G16B16A16Sfloat;

class VulkanEngine {
public:
  /** Create the window and Vulkan state, run the main loop, then tear everything down. */
  void run();

private:
#pragma region Renderer State
#pragma region Window State
  GLFWwindow *window = nullptr;
#pragma endregion

#pragma region Vulkan State
  vk::raii::Context context;
  vk::raii::Instance instance = nullptr;
  vk::raii::DebugUtilsMessengerEXT debugMessenger = nullptr;
  vk::raii::SurfaceKHR surface = nullptr;
  vk::raii::PhysicalDevice physicalDevice = nullptr;
  vk::raii::Device device = nullptr;
  uint32_t queueIndex = ~0u;
  vk::raii::Queue queue = nullptr;
#pragma endregion

#pragma region Swapchain State
  vk::raii::SwapchainKHR swapChain = nullptr;
  std::vector<vk::Image> swapChainImages;
  vk::SurfaceFormatKHR swapChainSurfaceFormat;
  vk::Extent2D swapChainExtent;
  std::vector<vk::raii::ImageView> swapChainImageViews;
#pragma endregion

#pragma region Pipeline State
  // Every pipeline is created through this cache, saved to PIPELINE_CACHE_FILE on exit and loaded at startup, so later
  // launches skip the driver's shader compilation.
  static constexpr const char *PIPELINE_CACHE_FILE = "pipeline_cache.bin";
  vk::raii::PipelineCache pipelineCache = nullptr;
  vk::raii::DescriptorSetLayout descriptorSetLayout = nullptr;
  vk::raii::PipelineLayout pipelineLayout = nullptr;
  vk::raii::Pipeline graphicsPipeline = nullptr;
  // Non-opaque blocks (leaves, glass): alpha-tested fragCutout, drawn after the opaque pipelines (GEOMETRY_PASS_CUTOUT).
  vk::raii::Pipeline cutoutPipeline = nullptr;
  // Smooth terrain (V): the CPU-meshed chunks' opaque faces as Surface Nets quads (ChunkMesh::smoothVertices) from a
  // vertex buffer, instead of their greedy cube quads. The GPU clipmap, cutout and water passes stay on the mesh path.
  vk::raii::Pipeline smoothPipeline = nullptr;
  vk::raii::Pipeline smoothCutoutPipeline = nullptr; // the foliage surface (smoothFragCutout)
  // Smooth mode's GPU clipmap: every live column slot a heightfield grid over SmoothHeights (smoothLodVertMain), one
  // instance per tile in the frustum.
  vk::raii::Pipeline smoothLodPipeline = nullptr;
  vk::raii::Pipeline smoothLodWireframePipeline = nullptr;
  bool smoothTerrain = false;
  // Line-mode copies of the two pipelines above. Toggle with T.
  vk::raii::Pipeline wireframePipeline = nullptr;
  vk::raii::Pipeline smoothWireframePipeline = nullptr;
  // Translucent pass (ocean): same shaders, alpha blended, no depth writes (kept out of the Hi-Z and TAA depth), no
  // motion writes, no culling (the surface is seen from below too).
  vk::raii::Pipeline waterPipeline = nullptr;
  bool wireframeEnabled = false;
  bool contourEnabled = false; // elevation view (H)
  TerrainView terrainView = TerrainView::Both;
  vk::raii::DescriptorSetLayout taaDescriptorSetLayout = nullptr;
  vk::raii::PipelineLayout taaPipelineLayout = nullptr;
  vk::raii::Pipeline taaPipeline = nullptr;
  vk::raii::DescriptorSetLayout chunkComputeDescriptorSetLayout = nullptr;
  static constexpr uint32_t CHUNK_COMPUTE_BINDINGS = 22; // chunk_compute.slang [[vk::binding(0..21, 0)]]
  vk::raii::PipelineLayout chunkComputePipelineLayout = nullptr;
  vk::raii::Pipeline generateHeightsPipeline = nullptr;
  vk::raii::Pipeline retireWorkPipeline = nullptr;
  vk::raii::Pipeline allocateWorkPipeline = nullptr;
  vk::raii::Pipeline finalizeWorkPipeline = nullptr;
  vk::raii::Pipeline initWorkPoolPipeline = nullptr;
  vk::raii::Pipeline collectRelocationsPipeline = nullptr;
  vk::raii::Pipeline relocateSlotsPipeline = nullptr;
  vk::raii::Pipeline rebuildFreeStackPipeline = nullptr;
  vk::raii::Pipeline meshColumnsPipeline = nullptr;
  vk::raii::Pipeline resetNewWorkPipeline = nullptr;
  vk::raii::Pipeline compactQuadsPipeline = nullptr;
  vk::raii::Pipeline copyCompactedQuadsPipeline = nullptr;
  vk::raii::PipelineLayout overlayPipelineLayout = nullptr;
  vk::raii::Pipeline overlayPipeline = nullptr;
  vk::raii::Pipeline guiPipeline = nullptr;     // overlayPipelineLayout, alpha blend, gui::Quad instances
  vk::raii::Pipeline crosshairPipeline = nullptr; // overlayPipelineLayout, inverting blend
  vk::raii::PipelineLayout outlinePipelineLayout = nullptr;
  vk::raii::Pipeline outlinePipeline = nullptr;
  vk::raii::Pipeline itemEntityPipeline = nullptr; // outlinePipelineLayout; item_entity.slang
  vk::raii::Pipeline crackPipeline = nullptr; // outlinePipelineLayout; block-breaking cracks, Minecraft's 2*src*dst blend
  // Hi-Z occlusion (mesh path): farthest-depth pyramid of last frame's depth, read by taskMain (hzb.slang).
  vk::raii::DescriptorSetLayout hzbSetLayout = nullptr;
  vk::raii::PipelineLayout hzbPipelineLayout = nullptr;
  vk::raii::Pipeline hzbBuildLowPipeline = nullptr;     // resolved depth -> mips 0..4
  vk::raii::Pipeline hzbBuildHighPipeline = nullptr;    // mip 4 -> mips 5..last
  vk::raii::DescriptorPool hzbDescriptorPool = nullptr; // own pool: rebuilt with the swapchain-sized resources
  vk::raii::DescriptorSet hzbSet{nullptr};              // the resolved depth + every mip
  vk::raii::Image hzbImage = nullptr;
  vk::raii::DeviceMemory hzbImageMemory = nullptr;
  vk::raii::ImageView hzbView = nullptr; // all mips, for taskMain
  std::vector<vk::raii::ImageView> hzbMipViews;
  vk::Extent2D hzbSize{};
  uint32_t hzbMipCount = 0;
  bool hzbImageInitialized = false;
  bool hzbValid = false; // holds the previous frame's depth, matching ubo.previousMvp
  // Toggle with R. Cost on an RTX 3070 at 1000x750: ~20 us for the depth resolve plus ~18 us for the two-dispatch
  // pyramid build (hzb.slang). Reading the MSAA depth directly cost ~53 us. Ground-level views saved 20-110 us
  // net; the top-down spawn view, with nothing occluded, lost ~40 us.
  bool hzbOcclusionEnabled = true;
  static constexpr uint32_t MAX_HZB_MIPS = 16u;        // MAX_HZB_MIPS in hzb.slang
  static constexpr uint32_t HZB_LOW_MIPS = 5u;         // mips written by hzbBuildLow (LOW_MIPS)
  static constexpr uint32_t HZB_MAX_MIP0_SIDE = 2048u; // hzbBuildHigh holds mip 5 (<= 64x64) in shared memory
  // Depth closer than this (view depth, blocks) is left out of the Hi-Z: near geometry disoccludes within a frame or
  // two of camera motion, and last frame's depth of it would cull what is newly visible behind it.
  static constexpr float HZB_IGNORE_NEAR_DISTANCE = 20.0f;
  struct HzbPushParams {
    std::array<uint32_t, 2> mip0Size;
    std::array<uint32_t, 2> depthSize;
    uint32_t mipCount;
    float ignoreNearerDepth; // reverse-Z depth at HZB_IGNORE_NEAR_DISTANCE: samples above it count as far
  };
  static constexpr float NEAR_PLANE = 0.1f;
  static constexpr float FAR_PLANE = 1000000.0f;
  /**
   * Reverse-Z depth (1 at NEAR_PLANE, 0 at FAR_PLANE) of a view depth; linear in 1 / d.
   *
   * @param d View depth, in blocks.
   * @return reverse-Z depth of `d`.
   */
  static constexpr float reverseZDepth(float d) {
    return NEAR_PLANE * (FAR_PLANE - d) / (d * (FAR_PLANE - NEAR_PLANE));
  }
#pragma endregion

#pragma region Image State
  vk::raii::Image multisampleColorImage{nullptr};
  vk::raii::DeviceMemory multisampleColorImageMemory{nullptr};
  vk::raii::ImageView multisampleColorImageView{nullptr};
  vk::raii::Image sceneColorImage{nullptr};
  vk::raii::DeviceMemory sceneColorImageMemory{nullptr};
  vk::raii::ImageView sceneColorImageView{nullptr};
  vk::raii::Image multisampleMotionImage{nullptr};
  vk::raii::DeviceMemory multisampleMotionImageMemory{nullptr};
  vk::raii::ImageView multisampleMotionImageView{nullptr};
  vk::raii::Image motionImage{nullptr};
  vk::raii::DeviceMemory motionImageMemory{nullptr};
  vk::raii::ImageView motionImageView{nullptr};
  std::array<vk::raii::Image, 2> taaHistoryImages{nullptr, nullptr};
  std::array<vk::raii::DeviceMemory, 2> taaHistoryImageMemories{nullptr, nullptr};
  std::array<vk::raii::ImageView, 2> taaHistoryImageViews{nullptr, nullptr};
  vk::raii::Image depthImage{nullptr};
  vk::raii::DeviceMemory depthImageMemory{nullptr};
  vk::raii::ImageView depthImageView{nullptr};
  // Single-sample MIN resolve of depthImage (farthest sample per pixel under reverse-Z), written by the opaque pass;
  // the water fog reads it, and recordHzb builds the pyramid from it. Reading the MSAA depth directly forced a ~40 us
  // decompression.
  vk::raii::Image resolvedDepthImage{nullptr};
  vk::raii::DeviceMemory resolvedDepthImageMemory{nullptr};
  vk::raii::ImageView resolvedDepthImageView{nullptr};

  static constexpr uint32_t MAX_TEXTURE_COUNT = 1024;
  uint32_t textureDescriptorCapacity = 0;
  std::vector<vk::raii::Image> textureImages; // one per animation frame
  std::vector<uint32_t> textureMipLevels;      // per textureImages entry (GUI sprites have 1)
  // Per registry texture index: first bindless slot and frame count (createTextureImages).
  std::vector<uint32_t> textureSlots;
  std::vector<uint32_t> textureFrames;
  // One dropped-item cube; must match ItemInstance in item_entity.slang.
  struct ItemInstance {
    glm::vec4 center;           // xyz: world center, w: edge length
    glm::vec4 previousCenter;   // xyz: last frame's center
    glm::vec4 rotation;         // quaternion (x, y, z, w)
    glm::vec4 previousRotation; // last frame's
    glm::uvec4 faces;           // top, side, bottom texture slots, tint RGBA8
    glm::vec4 extra;            // x: skylight
  };
  static constexpr uint32_t ITEM_MAX_INSTANCES = 16384;
  // ENGINE_SCREENSHOT: output path, capture time (glfwGetTime seconds), and the readback buffer.
  std::string screenshotPath;
  double screenshotSeconds = 8.0;
  bool screenshotCaptureThisFrame = false;
  vk::raii::Buffer screenshotBuffer = nullptr;
  vk::raii::DeviceMemory screenshotMemory = nullptr;
  // GUI sprites (textures/gui) and the bitmap font, bindless after the block textures (gui.hpp).
  gui::Sprites guiSprites;
  gui::Font guiFont;
  gui::Context guiContext;
  gui::Batch guiBatch;
  // Startup world screen (worldselect::Menu) until startWorld; then the world runs.
  std::optional<worldselect::Menu> worldMenu;
  bool worldStarted = false;
  // Minecraft world type: the seed's noise tables (mcseed::Tables), chunk compute binding 21.
  vk::raii::Buffer mcTablesBuffer = nullptr;
  vk::raii::DeviceMemory mcTablesMemory = nullptr;
  void *mcTablesMapped = nullptr;
  // Per frame in flight: host-visible instance buffer of gui::Quad (guiPipeline).
  static constexpr uint32_t GUI_MAX_QUADS = 16384;
  std::vector<vk::raii::Buffer> guiQuadBuffers;
  std::vector<vk::raii::DeviceMemory> guiQuadMemories;
  std::vector<gui::Quad *> guiQuadMapped;
  // Per frame in flight: item entity cube instances (recordItemEntities).
  std::vector<vk::raii::Buffer> itemInstanceBuffers;
  std::vector<vk::raii::DeviceMemory> itemInstanceMemories;
  std::vector<ItemInstance *> itemInstanceMapped;
  float lastFrameDeltaSeconds = 0.0f;
  // Bindless slot of textures/overlay/destroy_stage_0.png; stages 1-9 follow (after the GUI sprites).
  static constexpr uint32_t DESTROY_STAGES = 10;
  uint32_t destroyStageSlot = 0;
  std::vector<vk::raii::DeviceMemory> textureImageMemories;
  std::vector<vk::raii::ImageView> textureImageViews;
  blocks::Registry blockRegistry;
  std::array<uint32_t, world::kTerrainLayerBlocks.size()> terrainLayerBlocks{};
  std::array<uint32_t, world::kTerrainLayerBlocks.size()> terrainLayerFillerBlocks{};
  std::array<uint32_t, world::kTerrainLayerBlocks.size()> terrainLayerDeepBlocks{};
  uint32_t treeLogBlock = 0;
  uint32_t treeLeavesBlock = 0;
  vk::raii::Buffer blockFaceBuffer = nullptr;
  vk::raii::DeviceMemory blockFaceBufferMemory = nullptr;
  vk::raii::Sampler textureSampler = nullptr;
  vk::raii::Sampler taaSampler = nullptr;
#pragma endregion

#pragma region Buffer State
  std::vector<vk::raii::Buffer> uniformBuffers;
  std::vector<vk::raii::DeviceMemory> uniformBuffersMemory;
  std::vector<void *> uniformBuffersMapped;

  static constexpr uint32_t MAX_QUAD_COUNT = 1u << 24u;
  // Quads covered by quadIndexBuffer's pattern (one smooth-terrain draw). 4 vertices per quad must fit a uint16 index.
  static constexpr uint32_t VERTEX_QUADS_PER_INSTANCE = 16384u;
  static_assert(VERTEX_QUADS_PER_INSTANCE * 4u - 1u <= UINT16_MAX);
  // Debug text overlay; must match overlay.slang.
  static constexpr uint32_t OVERLAY_LINES = 4u;
  static constexpr uint32_t OVERLAY_COLUMNS = 28u;
  struct OverlayParams {
    glm::vec2 screenSize;
    float scale;
    uint32_t columns;
    std::array<uint32_t, OVERLAY_LINES * OVERLAY_COLUMNS / 4u> text; // glyph indices, one byte each
  };
  static_assert(sizeof(OverlayParams) == 128); // Vulkan's guaranteed maxPushConstantsSize
  // Targeted block outline; must match outline.slang.
  struct OutlineParams {
    glm::vec4 boxMin; // world space; w = line width in pixels (cracks: bindless texture slot)
    glm::vec4 boxMax;
  };
  static_assert(sizeof(OutlineParams) == 32);
  // QuadCluster in chunk_compute.slang / slang.slang: one per meshColumns group, 16 groups per chunk.
  static constexpr vk::DeviceSize QUAD_CLUSTER_SIZE = 48u;
  static constexpr uint32_t QUAD_CLUSTERS_PER_CHUNK = 16u;
  static constexpr uint32_t MAX_HORIZONTAL_CHUNK_COUNT = kClipmapMaxChunkCount; // clipmap_culler.hpp
  // Work slots (one per meshed vertical chunk, 16 QuadClusters each), handed out on the GPU by allocateWork. The pool
  // doubles (growWorkPool) whenever allocateWork runs dry, up to the most the clipmap could ever need.
  static constexpr uint32_t WORK_POOL_INITIAL_CAPACITY = 1u << 15u;
  static constexpr uint32_t WORK_POOL_MAX_CAPACITY =
      MAX_HORIZONTAL_CHUNK_COUNT * static_cast<uint32_t>(world::kMaxColumnChunks);
  uint32_t workPoolCapacity = WORK_POOL_INITIAL_CAPACITY;
  // WorkPool (compute binding 12) layout in ints; must match WORK_POOL_* in chunk_compute.slang.
  static constexpr uint32_t WORK_POOL_INTS = 16u;
  static constexpr vk::DeviceSize WORK_POOL_MESH_ARGS_OFFSET = 4u * sizeof(int32_t);
  static constexpr vk::DeviceSize WORK_POOL_COMPACT_ARGS_OFFSET = 8u * sizeof(int32_t);
  static constexpr vk::DeviceSize WORK_POOL_TASK_ARGS_OFFSET = 12u * sizeof(int32_t);
  static constexpr uint32_t HEIGHT_GROUPS_PER_COLUMN = 19u; // generateHeights groups, each with a height range
  std::vector<world::ChunkLod> visibleChunkSet;
  std::vector<uint32_t> visibleChunkNeighborLods; // parallel to visibleChunkSet
  ClipmapCuller clipmapCuller;
  std::optional<ClipmapView> lastSubmittedClipmapView;
  std::optional<ClipmapView> lastAppliedClipmapView;
  std::uint64_t latestSubmittedClipmapSequence = 0;
  std::uint64_t lastAppliedClipmapSequence = 0;
  // KNOWN ISSUE (-O0 only): at full freecam speed the drawn CPU square lags the player and GPU LOD terrain shows
  // under them. CPU generation keeps up; the lag is in the clipmap hand-over (applied clipmap vs advertised square).

  // CPU square centers of clipmap jobs submitted after the applied one (sequence, center). Their squares stay pinned
  // in cpuWorld so whichever job finishes can be applied without a hole; dropped once a newer result is applied.
  std::deque<std::pair<std::uint64_t, cpuworld::ChunkXZ>> inFlightCpuCenters;
  bool chunkBuffersDirty = true;
  // Incremental remeshing: persistent GPU slots for the visible columns and their vertical chunks. A clipmap change
  // only meshes what is new and retires what left; dead quads pile up in QuadBuffer until compactQuads packs them out.
  ChunkSlotTable chunkSlots;
  ChunkRemeshPlan remeshPlan; // built in updateUniformBuffer, recorded by recordChunkCompute in the same frame
  bool forceFullRebuild = true;
  // Pack QuadBuffer (compactQuads) at the start of the next recordChunkCompute. Bumping quadCountEpoch invalidates
  // readbacks recorded before the compaction, so a stale count can't trigger a second one.
  bool compactQuadsPending = false;
  uint32_t quadCountEpoch = 0;
  std::array<uint32_t, 8> quadCountReadbackEpoch{};

  // Compact once dead quads outnumber the live ones, or
  // once the buffer is 3/4 used and compacting would free space. A full rebuild is only for an overflowed QuadBuffer.
  static constexpr uint32_t REBUILD_MIN_DEAD_QUADS = 1u << 18u;
  static constexpr uint32_t COPY_COMPACTED_GROUPS = 1024u; // must match copyCompactedQuads in chunk_compute.slang
  // Copied back after each remesh, per frame in flight: QuadCount ({appended, live}), then WorkPool[0..3] (free-stack
  // top, high water, new work, overflow).
  static constexpr uint32_t READBACK_UINTS = 6u;
  std::vector<vk::raii::Buffer> quadCountReadbackBuffers;
  std::vector<vk::raii::DeviceMemory> quadCountReadbackMemories;
  std::vector<const uint32_t *> quadCountReadbackMapped;
  std::array<bool, 8> quadCountReadbackPending{};
  // Per frame: this remesh's new column slots (binding 9) and retired column slots (binding 10).
  std::vector<vk::raii::Buffer> columnListBuffers;
  std::vector<vk::raii::DeviceMemory> columnListBufferMemories;
  std::vector<void *> columnListBuffersMapped;
  std::vector<vk::raii::Buffer> retireListBuffers;
  std::vector<vk::raii::DeviceMemory> retireListBufferMemories;
  std::vector<void *> retireListBuffersMapped;
  std::array<float, MAX_LOD> lodDistanceSquared =
      initializeLodDistanceSquared(TARGET_SCREEN_PERCENTAGE, BASE_FOV_RADIANS, {WIDTH, HEIGHT});
  std::array<float, MAX_LOD> baseLodDistanceSquared = lodDistanceSquared; // base FOV: tiles outside the frustum
  bool quadOverflowWarned = false;
  float cachedLodFov = BASE_FOV_RADIANS;
  vk::Extent2D cachedLodExtent{WIDTH, HEIGHT};

  // CPU-meshed near chunks (cpu_world.hpp): same packed formats as the GPU-meshed buffers, drawn with a second
  // descriptor set. A column is drawn only inside the square the applied clipmap leaves out, so CPU and GPU terrain
  // never overlap or leave a gap during a hand-over. Hidden chunks keep their quads but have zeroed clusters.
  static constexpr uint32_t CPU_MAX_QUADS = 1u << 22u;
  static constexpr uint32_t CPU_MAX_CHUNK_SLOTS = 8192u;
  static constexpr vk::DeviceSize CPU_STAGING_BYTES = 16ull << 20u; // per frame in flight
  // Smooth terrain vertices (cpuworld::SmoothVertex, 4 per opaque face): 96 MiB.
  static constexpr uint32_t CPU_MAX_SMOOTH_VERTICES = 1u << 23u;
  std::unique_ptr<cpuworld::CpuWorld> cpuWorld;
  Player player;
  vk::raii::Buffer cpuQuadBuffer = nullptr;
  vk::raii::DeviceMemory cpuQuadBufferMemory = nullptr;
  vk::raii::Buffer cpuSmoothVertexBuffer = nullptr; // vertex buffer of the smooth pipelines
  vk::raii::DeviceMemory cpuSmoothVertexBufferMemory = nullptr;
  vk::raii::Buffer cpuChunkOffsetBuffer = nullptr;
  vk::raii::DeviceMemory cpuChunkOffsetBufferMemory = nullptr;
  vk::raii::Buffer cpuClusterBuffer = nullptr;
  vk::raii::DeviceMemory cpuClusterBufferMemory = nullptr;
  // Same layout for the translucent (ocean) clusters; their quads follow the opaque ones in each allocation.
  vk::raii::Buffer cpuTranslucentClusterBuffer = nullptr;
  vk::raii::DeviceMemory cpuTranslucentClusterBufferMemory = nullptr;
  vk::raii::Buffer cpuQuadCountBuffer = nullptr; // binding 4 of the CPU set: quad high water (no shader reads it now)
  vk::raii::DeviceMemory cpuQuadCountBufferMemory = nullptr;
  std::vector<vk::raii::Buffer> cpuStagingBuffers;
  std::vector<vk::raii::DeviceMemory> cpuStagingMemories;
  std::vector<std::byte *> cpuStagingMapped;
  struct CpuChunkAllocation {
    int32_t cy; // chunk y, in chunks
    uint32_t slot;
    uint32_t quadOffset;
    uint32_t quadCount;
    std::array<cpuworld::QuadCluster, cpuworld::kClustersPerChunk> clusters;            // rebased onto quadOffset
    std::array<cpuworld::QuadCluster, cpuworld::kClustersPerChunk> translucentClusters; // rebased too
    uint32_t smoothOffset;        // first vertex in cpuSmoothVertexBuffer
    uint32_t smoothCount;         // vertices (4 per quad)
    uint32_t smoothOpaqueCount;   // of those, the opaque surface's; the rest are foliage (cutout pass)
  };
  struct CpuColumnGpu {
    int32_t cx; // chunk column x, in chunks
    int32_t cz; // chunk column z, in chunks
    bool visible;
    std::vector<CpuChunkAllocation> chunks;
  };
  std::unordered_map<uint64_t, CpuColumnGpu> cpuColumns;
  SlotAllocator cpuChunkSlots;
  // CPU frustum cull of the CPU-meshed chunks (mesh path), rebuilt once per recorded frame from cullMvpCpu.
  glm::mat4 cullMvpCpu{1.0f}; // = ubo.cullMvp
  std::vector<uint8_t> cpuSlotVisible;
  std::vector<std::pair<uint32_t, uint32_t>> cpuVisibleSlotRuns; // [first slot, slot count)
  RangeAllocator cpuQuadRanges{CPU_MAX_QUADS};
  RangeAllocator cpuSmoothRanges{CPU_MAX_SMOOTH_VERTICES};
  std::deque<cpuworld::ColumnMeshEvent> cpuPendingEvents; // waiting for staging space
  // Center offered to the clipmap: the CPU's ready center, once all of its geometry is uploaded.
  std::optional<cpuworld::ChunkXZ> cpuAdvertisedCenter;
  std::vector<cpuworld::ChunkXZ> pinnedCpuCenters; // reused every frame by the CPU world update
  // The camera is too far above the CPU square (world::kCpuHideHeightChunks): it stays loaded (collision), but is
  // left out of the clipmap, which hides its chunks and lets the GPU draw those columns.
  bool cpuHiddenByHeight = false;
  uint32_t maxComputeGroupsZ = 0;                  // device limit (capped at 65535), queried on first remesh
  // Debug (G): while set, the clipmap and the CPU world are driven by this frozen view / eye instead of the camera,
  // so LOD tiles and CPU chunks keep their quality and positions while the camera flies around them.
  bool lodFreezeRequested = false;
  std::optional<ClipmapView> frozenLodView;
  glm::vec3 frozenLodEye{0.0f};
  glm::mat4 frozenCullMvp{1.0f}; // set on the first frozen frame, from that frame's mvp
  glm::mat4 frozenHzbMvp{1.0f};  // the previousMvp of that frame: the view the (no longer rebuilt) Hi-Z holds
  bool frozenCullMvpValid = false;
  // This frame's CPU geometry transfers, recorded by recordCpuUploads.
  std::vector<vk::BufferCopy> cpuQuadCopies;
  std::vector<vk::BufferCopy> cpuOffsetCopies;
  std::vector<vk::BufferCopy> cpuSmoothCopies;
  std::vector<vk::BufferCopy> cpuClusterCopies;
  std::vector<vk::BufferCopy> cpuTranslucentClusterCopies;
  std::vector<uint32_t> cpuClearedSlots;
  vk::DeviceSize cpuStagingUsed = 0;
  bool cpuQuadCountDirty = false;
  bool cpuCapacityWarned = false;

  vk::raii::Buffer quadBuffer = nullptr;
  vk::raii::DeviceMemory quadBufferMemory = nullptr;
  vk::raii::Buffer chunkOffsetBuffer = nullptr;
  vk::raii::Buffer quadCompactBuffer = nullptr; // compute binding 11, see compactQuads
  vk::raii::DeviceMemory quadCompactBufferMemory = nullptr;
  vk::raii::DeviceMemory chunkOffsetBufferMemory = nullptr;
  vk::raii::Buffer chunkHeightBuffer = nullptr;
  vk::raii::DeviceMemory chunkHeightBufferMemory = nullptr;
  // SmoothHeights (chunk_compute.slang): float surface height and layer dither per padded column corner and slot.
  vk::raii::Buffer smoothHeightBuffer = nullptr;
  vk::raii::DeviceMemory smoothHeightBufferMemory = nullptr;
  // Smooth LOD grid: LOD_GRID_SIDE^2 vertices (33 x 33 tile corners plus a skirt ring), uint16 triangle list.
  static constexpr uint32_t LOD_GRID_SIDE = CHUNK_SIZE + 3u;
  static constexpr uint32_t LOD_GRID_INDEX_COUNT = (LOD_GRID_SIDE - 1u) * (LOD_GRID_SIDE - 1u) * 6u;
  vk::raii::Buffer lodGridIndexBuffer = nullptr;
  vk::raii::DeviceMemory lodGridIndexBufferMemory = nullptr;
  // Per frame in flight: the smooth LOD draw's instances (column slot, tile origin x / z in blocks, scale).
  std::vector<vk::raii::Buffer> smoothLodInstanceBuffers;
  std::vector<vk::raii::DeviceMemory> smoothLodInstanceBufferMemories;
  std::vector<std::array<int32_t, 4> *> smoothLodInstancesMapped;
  vk::raii::Buffer quadCountBuffer = nullptr;
  vk::raii::DeviceMemory quadCountBufferMemory = nullptr;
  vk::raii::Buffer quadIndexBuffer = nullptr;
  vk::raii::DeviceMemory quadIndexBufferMemory = nullptr;
  vk::raii::Buffer quadClusterBuffer = nullptr;
  vk::raii::DeviceMemory quadClusterBufferMemory = nullptr;
  // Same layout: each tile's ocean surface quads (translucent pass). Binding 18 of the compute set.
  vk::raii::Buffer waterClusterBuffer = nullptr;
  vk::raii::DeviceMemory waterClusterBufferMemory = nullptr;
  std::vector<vk::raii::Buffer> chunkCoordinateBuffers;
  std::vector<vk::raii::DeviceMemory> chunkCoordinateBufferMemories;
  std::vector<void *> chunkCoordinateBuffersMapped;
  // Edited voxels for the GPU LOD (lod_overrides.hpp): pyramids of edited chunk columns, their pages in one
  // host-visible pool, and per frame in flight the hash index chunk_compute.slang probes.
  static constexpr uint32_t OVERRIDE_POOL_WORDS = 16u << 20u; // 64 MiB
  static constexpr uint32_t OVERRIDE_INDEX_ENTRIES = 1u << 16u;
  std::unique_ptr<lod::EditedLod> editedLod;
  std::unique_ptr<lod::PyramidBuilder> pyramidBuilder;
  lod::PagePool overridePool{OVERRIDE_POOL_WORDS, OVERRIDE_INDEX_ENTRIES};
  vk::raii::Buffer overridePageBuffer = nullptr;
  vk::raii::DeviceMemory overridePageMemory = nullptr;
  uint32_t *overridePageMapped = nullptr;
  std::vector<vk::raii::Buffer> overrideIndexBuffers;
  std::vector<vk::raii::DeviceMemory> overrideIndexMemories;
  std::vector<lod::IndexEntry *> overrideIndexMapped;
  std::array<uint64_t, MAX_FRAMES_IN_FLIGHT> overrideIndexVersion{};
  std::array<uint32_t, MAX_FRAMES_IN_FLIGHT> overrideIndexMask{};
  uint64_t frameNumber = 0;
  bool overridePoolFullWarned = false;
  // GPU-side work slot allocation (allocateWork / retireWork): bindings 5 and 12-15.
  vk::raii::Buffer chunkWorkBuffer = nullptr;
  vk::raii::DeviceMemory chunkWorkBufferMemory = nullptr;
  vk::raii::Buffer workPoolBuffer = nullptr;
  vk::raii::DeviceMemory workPoolBufferMemory = nullptr;
  vk::raii::Buffer freeWorkSlotBuffer = nullptr;
  vk::raii::DeviceMemory freeWorkSlotBufferMemory = nullptr;
  vk::raii::Buffer columnWorkSlotBuffer = nullptr;
  vk::raii::DeviceMemory columnWorkSlotBufferMemory = nullptr;
  vk::raii::Buffer columnHeightRangeBuffer = nullptr;
  vk::raii::DeviceMemory columnHeightRangeBufferMemory = nullptr;
  vk::raii::Buffer slotOwnerBuffer = nullptr; // binding 16
  vk::raii::DeviceMemory slotOwnerBufferMemory = nullptr;
  vk::raii::Buffer relocationScratchBuffer = nullptr; // binding 17
  vk::raii::DeviceMemory relocationScratchBufferMemory = nullptr;
  // Per frame: ClipmapResult::neighborLods for visibleChunkSet (compute binding 8).
  std::vector<vk::raii::Buffer> chunkNeighborLodBuffers;
  std::vector<vk::raii::DeviceMemory> chunkNeighborLodBufferMemories;
  std::vector<void *> chunkNeighborLodBuffersMapped;
#pragma endregion

#pragma region Descriptor State
  // Members are destroyed in reverse declaration order: every set from descriptorPool must be declared after it.
  vk::raii::DescriptorPool descriptorPool = nullptr;
  std::vector<vk::raii::DescriptorSet> descriptorSets;
  std::vector<vk::raii::DescriptorSet> cpuDescriptorSets;
  // As cpuDescriptorSets / descriptorSets, with the translucent (ocean) clusters at binding 6.
  std::vector<vk::raii::DescriptorSet> cpuTranslucentDescriptorSets;
  std::vector<vk::raii::DescriptorSet> gpuTranslucentDescriptorSets;
  std::vector<vk::raii::DescriptorSet> taaDescriptorSets;
  std::vector<vk::raii::DescriptorSet> chunkComputeDescriptorSets;
#pragma endregion

#pragma region Command State
  vk::raii::CommandPool commandPool = nullptr;
  std::vector<vk::raii::CommandBuffer> commandBuffers;
#pragma endregion

#pragma region Sync State
  std::vector<vk::raii::Semaphore> presentCompleteSemaphores;
  std::vector<vk::raii::Semaphore> renderFinishedSemaphores;
  std::vector<vk::raii::Fence> inFlightFences;
  uint32_t frameIndex = 0;
  uint32_t taaHistoryWriteIndex = 0;
  uint32_t taaJitterIndex = 0;
  bool taaHistoryValid = false;
  bool taaHistoryInitialized = false;
  bool previousMvpValid = false;
  glm::mat4 previousMvp{1.0f};
#pragma endregion

#pragma region Input State
  bool framebufferResized = false;
  bool fpsLimitEnabled = true; // L: cap the frame rate at 144 (on by default)
  // F11: windowed / fullscreen on the window's monitor (starts fullscreen). The windowed placement is restored.
  bool fullscreen = false;
  std::array<int, 4> windowedRect{0, 0, static_cast<int>(WIDTH), static_cast<int>(HEIGHT)}; // x, y, width, height
  // Debug overlay (top right): frames counted over a short window, shown as FPS.
  std::chrono::steady_clock::time_point fpsWindowStart = std::chrono::steady_clock::now();
  uint32_t fpsWindowFrames = 0;
  float displayedFps = 0.0f;

  // GPU pass timings (P): a timestamp after each stage of the frame, averaged and printed once a second.
  enum GpuTimestamp : uint32_t {
    TIMESTAMP_FRAME_START,
    TIMESTAMP_UPLOADS,      // CPU chunk uploads
    TIMESTAMP_COMPUTE,      // GPU chunk generation and meshing (only when something remeshes)
    TIMESTAMP_OPAQUE,       // frame-start barriers, clears, opaque terrain
    TIMESTAMP_CUTOUT,       // non-opaque terrain, then the MSAA resolves at the end of the pass
    TIMESTAMP_WATER,        // water, block outline, resolves
    TIMESTAMP_HZB,          // Hi-Z pyramid build
    TIMESTAMP_TAA,          // TAA resolve to the swapchain image
    TIMESTAMP_OVERLAY,      // debug text and crosshair
    GPU_TIMESTAMP_COUNT
  };
  static constexpr std::array<const char *, GPU_TIMESTAMP_COUNT> GPU_TIMESTAMP_NAMES{
      "", "uploads", "compute", "opaque", "cutout", "water", "hi-z", "taa", "overlay"};
  bool gpuTimingEnabled = false;
  vk::raii::QueryPool timestampQueryPool = nullptr;
  uint64_t timestampMask = 0;    // valid bits of a timestamp (0: the queue has no timestamps)
  double timestampPeriodNs = 0.0; // nanoseconds per timestamp tick
  std::array<bool, MAX_FRAMES_IN_FLIGHT> timestampsPending{};
  std::array<double, GPU_TIMESTAMP_COUNT> gpuTimeSumsMs{}; // [0]: whole frame
  // CPU side of the same report: where each frame's wall time goes, and the slowest frame of the window.
  enum CpuTiming : uint32_t { CPU_POLL, CPU_FENCE, CPU_ACQUIRE, CPU_UPDATE, CPU_RECORD, CPU_SUBMIT, CPU_PRESENT,
                              CPU_TIMING_COUNT };
  static constexpr std::array<const char *, CPU_TIMING_COUNT> CPU_TIMING_NAMES{
      "poll", "fence", "acquire", "update", "record", "submit", "present"};
  std::array<double, CPU_TIMING_COUNT> cpuTimeSumsMs{};
  double cpuFrameSumMs = 0.0;
  double cpuFrameMaxMs = 0.0;
  uint32_t cpuFrameSamples = 0;
  std::chrono::steady_clock::time_point cpuStageStart{};
  std::chrono::steady_clock::time_point cpuFrameStart{};

  /** Close CPU timing stage `stage` (it ran since the previous call) while GPU timing is on. */
  void markCpuStage(CpuTiming stage) {
    if (!gpuTimingEnabled) {
      return;
    }
    const auto now = std::chrono::steady_clock::now();
    cpuTimeSumsMs[stage] += std::chrono::duration<double, std::milli>(now - cpuStageStart).count();
    cpuStageStart = now;
  }
  uint32_t gpuTimeSamples = 0;
  std::chrono::steady_clock::time_point gpuTimeWindowStart{};
  Camera camera;
  // Block breaking (left mouse) and placing (right mouse) by Minecraft's rules, in 20 Hz interaction ticks:
  // creative breaks on click, then every BLOCK_DESTROY_DELAY_TICKS while held; survival holds the button on one block
  // until its destroy progress reaches 1 (see destroyProgressPerTick), then waits the same delay. Placing repeats every
  // BLOCK_USE_DELAY_TICKS. Adventure and spectator do neither.
  static constexpr float BLOCK_REACH = 5.0f;
  static constexpr double INTERACTION_TICK_SECONDS = 1.0 / 20.0;
  static constexpr int BLOCK_DESTROY_DELAY_TICKS = 5;
  static constexpr int BLOCK_USE_DELAY_TICKS = 4;
  bool breakClickPending = false;
  bool placeClickPending = false;
  double interactionTickAccumulator = 0.0;
  int destroyDelayTicks = 0;
  int useDelayTicks = 0;
  std::optional<cpuworld::BlockXYZ> destroyTarget; // survival: block being broken
  float destroyProgress = 0.0f;                    // 0..1 on destroyTarget
  // The player's inventory; inventory.selected is the hotbar slot (keys 1-9 or the scroll wheel).
  inv::Inventory inventory;
  bool pickClickPending = false; // middle mouse: pick block
  // Open inventory screen (E), if any; the cursor is free while it is open.
  std::optional<gui::InventoryScreen> screen;
  std::vector<gui::CreativeItem> creativeCatalog; // registry blocks listed by the creative tabs
  gui::SavedHotbars savedHotbars{};
  bool cursorPinned = false; // ENGINE_CURSOR: ignore real mouse motion in screens
  struct PendingFill {
    cpuworld::BlockXYZ min{};
    cpuworld::BlockXYZ max{};
    uint16_t id = cpuworld::kAir;
  };
  std::vector<PendingFill> pendingFills; // ENGINE_FILL_BOX
  // Dropped items: 20 Hz physics on a small worker pool (the terrain workers stay busy generating).
  ItemEntityWorld items;
  std::unique_ptr<JobPool> itemPool = std::make_unique<JobPool>(2);
  double itemTickAccumulator = 0.0;
  // Named world save (ENGINE_WORLD, default "world"): edited columns, items, player and inventory.
  std::shared_ptr<save::WorldStore> worldStore;
  static constexpr double AUTOSAVE_SECONDS = 60.0;
  double autosaveTimer = 0.0;
  std::vector<std::array<int32_t, 2>> savedItemColumns; // loaded columns whose items the last autosave stored
  // Picked-up / merged items flying to the player or their new stack (vanilla ItemPickupParticle: 3 ticks).
  struct ItemFlightAnimation {
    ItemEntityWorld::Flight flight;
    double seconds = 0.0; // time since it started
  };
  static constexpr double ITEM_FLIGHT_SECONDS = 3.0 / 20.0;
  std::vector<ItemFlightAnimation> itemFlights;
  uint32_t itemSeed = 0;
  uint32_t handledDeaths = 0;
  // CpuWorld cells for item physics. Read-only on the item pool while the main thread waits in tick(), so no edit
  // can run concurrently (CpuWorld's const queries are safe for concurrent readers then).
  struct CpuWorldCells final : collision::CellQuery {
    const cpuworld::CpuWorld *world = nullptr;
    bool collidable(int32_t x, int32_t y, int32_t z) const override { return world->isCollidable(x, y, z); }
    bool water(int32_t x, int32_t y, int32_t z) const override { return world->isInfiniteSource(x, y, z); }
    bool loaded(int32_t x, int32_t z) const override {
      const auto floorDiv = [](int32_t a) { return a >= 0 ? a / CHUNK_SIZE : -((-a + CHUNK_SIZE - 1) / CHUNK_SIZE); };
      return world->columnLoaded(floorDiv(x), floorDiv(z));
    }
  };
  // F3+F4 game mode switcher: opens on F4 while F3 is held, F4 again cycles, releasing F3 applies the selection.
  bool f3Held = false;
  bool gameModeSwitcherOpen = false;
  Player::GameMode gameModeSelection = Player::GameMode::Creative;
  uint16_t oceanBlockId = cpuworld::kAir;
  bool cameraUnderwater = false;                   // set by updateUniformBuffer
  std::optional<cpuworld::BlockXYZ> outlineTarget; // block under the crosshair, outlined by recordOutline
#pragma endregion

#pragma region Device Extensions
  std::vector<const char *> requiredDeviceExtension = {vk::KHRSwapchainExtensionName, vk::KHRSpirv14ExtensionName,
                                                       vk::KHRSynchronization2ExtensionName,
                                                       vk::EXTMeshShaderExtensionName};
#pragma endregion
#pragma endregion

#pragma region Application Lifecycle
#pragma region Window Setup
  /** Create the GLFW window (no client API) and install the input callbacks. */
  void initWindow();

  /** Switch between a window and fullscreen at the current monitor's video mode (F11). */
  void setFullscreen(bool enable);

  /** GLFW resize callback: flags the swapchain for recreation. */
  static void framebufferResizeCallback(GLFWwindow *window, int /*width*/, int /*height*/);

  /** Display name of a terrain view mode, for the log. */
  static const char *terrainViewName(TerrainView view);

  /** GLFW mouse callback: queues a block break (left) or place (right) for the next frame. */
  static void mouseButtonCallback(GLFWwindow *window, int button, int action, int mods);

  /** Display name of a game mode, as the F3+F4 switcher titles it. */
  static const char *gameModeName(Player::GameMode mode);

  /**
   * GLFW scroll callback: cycles the hotbar like Minecraft (down = next slot, wrapping); in spectator it changes the
   * fly speed instead.
   */
  static void scrollCallback(GLFWwindow *window, double /*xOffset*/, double yOffset);

  /**
   * F3 combos: F3+F4 opens the game mode switcher (or moves to the next mode while open), and releasing F3 applies
   * the switcher's selection.
   *
   * @return true if the key was consumed by a combo.
   */
  bool handleDebugCombo(int key, int action);

  /** Open the inventory screen for the current game mode and free the cursor. */
  void openInventory();

  /** Close the inventory screen (the carried stack returns to the inventory) and capture the cursor. */
  void closeInventory();

  /** Window cursor coordinates to GUI pixels. */
  glm::dvec2 cursorToGui(double x, double y) const;

  /** GLFW cursor callback: hover and drags in the inventory screen. */
  static void cursorPosCallback(GLFWwindow *window, double x, double y);

  /** GLFW text callback: creative search. */
  static void charCallback(GLFWwindow *window, unsigned codepoint);

  /** Keys while a screen is open: E / Esc close it, 1-9 / F / Q act on the hovered slot. */
  void handleScreenKey(int key, int action, int mods);

  /**
   * Creative saved hotbars (vanilla): C+1..9 saves the hotbar into that row, X+1..9 loads it.
   *
   * @return true if the key was consumed.
   */
  bool handleSavedHotbarKey(int key, int action);

  /** GLFW key callback: F3 combos, the camera and player, then hotbar slots (1-9) and debug toggles. */
  static void keyCallback(GLFWwindow *window, int key, int /*scancode*/, int action, int mods);
#pragma endregion

#pragma region Renderer Initialization
  /** Create every Vulkan object the renderer needs, in dependency order. */
  void initVulkan();

  /**
   * level.dat for a world created by a scripted run: ENGINE_WORLD_TYPE=default|minecraft (default: default) and
   * ENGINE_SEED (number or text; default: random). Ignored for worlds that exist.
   */
  static std::optional<save::WorldInfo> environmentWorldInfo();

  /**
   * Open (or create) a world and start everything that depends on it: its generator and seed, the chunk compute
   * pipelines of its type, the CPU world and the player, then the testing environment.
   */
  void startWorld(const worldselect::Choice &choice);
#pragma endregion

#pragma region Main Loop
  /** Poll events and draw frames until the window closes, capping at 144 FPS while the limit (L) is on. */
  void mainLoop();
#pragma endregion

#pragma region Cleanup
  /** Destroy the pipelines that depend on the swapchain (its surface format only: viewport and scissor are dynamic). */
  void destroySwapChainPipelines();

  /** Destroy the swapchain and every swapchain-sized resource, and invalidate the history that depended on them. */
  void cleanupSwapChain();

  /** Save the pipeline cache and destroy what RAII does not (swapchain resources, surface, window). */
  void cleanup();
#pragma endregion

#pragma region Swapchain Recreation
  /** Rebuild the swapchain and its sized resources after a resize; waits while the window is minimized. */
  void recreateSwapChain();
#pragma endregion
#pragma endregion

#pragma region Vulkan Setup
#pragma region Surface Setup
  /** Create the Vulkan instance, checking that the required layers and extensions are available. */
  void createInstance();

  /** Install the validation message callback (validation builds only). */
  void setupDebugMessenger();

  /** Create the window surface through GLFW. */
  void createSurface();
#pragma endregion

#pragma region Device Selection
  /**
   * Whether a GPU has everything the renderer needs.
   *
   * @return true if `candidateDevice` supports Vulkan 1.3, a graphics + compute + present queue, the required
   * extensions, features, MSAA sample count and render target formats.
   */
  bool isDeviceSuitable(vk::raii::PhysicalDevice const &candidateDevice);

  /** Select the first suitable GPU (isDeviceSuitable). */
  void pickPhysicalDevice();
#pragma endregion

#pragma region Logical Device
  /** Create the device with the required features, on the first graphics + compute + present queue family. */
  void createLogicalDevice();
#pragma endregion
#pragma endregion

#pragma region Render Setup
#pragma region Swapchain Setup
  /** Create the swapchain for the current surface size, format and present mode. */
  void createSwapChain();

  /** Create a color view per swapchain image. */
  void createImageViews();
#pragma endregion

#pragma region Descriptor Layout
  /** Create the scene pipelines' set layout; the bindless texture array is sized to the device limit. */
  void createDescriptorSetLayout();

  /** Create the TAA set layout: scene color, history, motion and a sampler. */
  void createTaaDescriptorSetLayout();

#pragma endregion

#pragma region Pipeline Setup
  /**
   * Create the scene pipeline layout and every terrain pipeline: mesh-shader and vertex-pulling variants of the
   * opaque, cutout, wireframe and water passes.
   */
  void createGraphicsPipeline();

  /** Create the TAA resolve pipeline, writing the swapchain image and the next history image. */
  void createTaaPipeline();

  /**
   * Create the screen-space overlay pipelines (text, HUD, health: alpha blend; crosshair: inverting blend,
   * 1 - destination), all on OverlayParams push constants, and the block outline pipeline.
   */
  void createOverlayPipeline();

  /**
   * Create the block outline pipeline: a scene-pass pipeline (MSAA, color + motion, depth test without writes) on the
   * scene uniform buffer, so the outline is jittered and reprojected like the terrain.
   */
  void createOutlinePipeline();

  /**
   * Draw the dropped items (item_entity.slang) at the end of the opaque pass: build this frame's cube instances,
   * interpolated between ticks, bobbing and spinning like vanilla's ItemEntityRenderer.
   */
  void recordItemEntities(vk::raii::CommandBuffer &commandBuffer);

  /** Draw the targeted block's outline; last draw of the scene pass (reuses its viewport and scissor). */
  void recordOutline(vk::raii::CommandBuffer &commandBuffer);

  /**
   * Create a single-sample, depthless, fullscreen-style overlay pipeline on overlayPipelineLayout.
   *
   * @param vertexEntry Vertex entry point name in `shaderModule`.
   * @param fragmentEntry Fragment entry point name in `shaderModule`.
   * @param srcColorFactor Source color blend factor.
   * @param dstColorFactor Destination color blend factor.
   * @param vertexInput Vertex input state (default: none, the shader builds its vertices).
   * @return the pipeline.
   */
  vk::raii::Pipeline createOverlayStylePipeline(const vk::raii::ShaderModule &shaderModule, const char *vertexEntry,
                                                const char *fragmentEntry, vk::BlendFactor srcColorFactor,
                                                vk::BlendFactor dstColorFactor,
                                                const vk::PipelineVertexInputStateCreateInfo *vertexInput = nullptr);

  /**
   * Glyph index of a character in overlay.slang's FONT table (must match its order).
   *
   * @return the glyph index of `c` (case-insensitive), or 0 (space) if the font lacks it.
   */
  static uint8_t overlayGlyphIndex(char c);

  /**
   * Draw the HUD on the presented image after TAA: top-right debug text (FPS, geometry path, terrain view, player
   * position), the selected block's texture, the crosshair and health.
   *
   * @param imageIndex Swapchain image to draw on.
   */
  void recordOverlay(vk::raii::CommandBuffer &commandBuffer, uint32_t imageIndex);

  /** Copy the swapchain image (color attachment, after the overlay) to screenshotBuffer; leaves it transfer-source. */
  void recordScreenshotCopy(vk::raii::CommandBuffer &commandBuffer, uint32_t imageIndex);

  /** Wait for the frame with the screenshot copy, write it as a PNG (RGBA), and close the window. */
  void writeScreenshot();

  /** Build this frame's GUI (gui.hpp): HUD and the F3+F4 switcher, then draw it in one instanced call. */
  void recordGui(vk::raii::CommandBuffer &commandBuffer);

  /** Create the Hi-Z set layout, pipeline layout and the two pyramid build pipelines (hzb.slang). */
  void createHzbPipelines();

  /**
   * Create the swapchain-sized Hi-Z resources: the pyramid (mip 0 is half the next power of two of the swapchain
   * size), its views, its descriptor set, and binding 7 of every scene set.
   */
  void createHzbResources();

  /** Build the Hi-Z pyramid from the resolved depth after the scene pass, for the next frame's taskMain. */
  void recordHzb(vk::raii::CommandBuffer &commandBuffer);

  /** Create the chunk compute set layout (22 storage buffers), its pipeline layout and the Hi-Z pipelines. */
  void createChunkComputeLayout();

  /**
   * Create every chunk compute pipeline from the world type's build of chunk_compute.slang: chunk_compute.spv
   * (Default) or chunk_compute_mc.spv (Minecraft).
   */
  void createChunkComputePipelines(worldgen::WorldType type);
#pragma endregion
#pragma endregion

#pragma region Resource Setup
#pragma region Command Pool
  /** Create the resettable command pool on the render queue family. */
  void createCommandPool();
#pragma endregion

#pragma region Depth Image
  /**
   * Create the swapchain-sized render targets: scene color, MSAA color and motion, their resolves, MSAA depth, the
   * resolved depth and the two TAA history images.
   */
  void createDepthResources();

  /**
   * First format of `candidates` that supports `features` with `tiling`.
   *
   * @return the format; throws if none qualifies.
   */
  vk::Format findSupportedFormat(const std::vector<vk::Format> &candidates, vk::ImageTiling tiling,
                                 vk::FormatFeatureFlags features);

  /** Depth format usable as an attachment and sampled image (D32 preferred). */
  vk::Format findDepthFormat();
#pragma endregion

#pragma region Texture Setup
  /**
   * Upload one 16x16 RGBA texture frame into a new image and blit its mip chain.
   *
   * @param pixels 16 rows of 64 bytes (RGBA8).
   * @param image Receives the created image.
   * @param imageMemory Receives its memory.
   */
  void createTextureImage(const stbi_uc *pixels, int texWidth, int texHeight, vk::raii::Image &image,
                          vk::raii::DeviceMemory &imageMemory, uint32_t mipLevels = TEXTURE_MIP_LEVELS);

  /** Load the block registry, resolve the terrain block IDs, and upload every texture frame to the bindless array. */
  void createTextureImages();

  /** Upload the per-face block table (GpuBlockFace), read by the shaders by block ID and normal. */
  void createBlockFaceBuffer();

  /** Create a mipmapped view per texture frame. */
  void createTextureImageViews();

  /** Create the block texture sampler: nearest texels, linear mips, max anisotropy. */
  void createTextureSampler();

  /** Create the TAA sampler: bilinear, clamped, single mip. */
  void createTaaSampler();
#pragma endregion

#pragma region Image Helpers
  /** Create a 2D view of the first `mipLevels` mips of `image`. */
  vk::raii::ImageView createImageView(vk::Image const &image, vk::Format format, vk::ImageAspectFlags aspectFlags,
                                      uint32_t mipLevels = 1);

  /**
   * Create a 2D image and bind it to newly allocated memory.
   *
   * @param properties Required memory properties.
   * @return the image and its memory.
   */
  std::pair<vk::raii::Image, vk::raii::DeviceMemory>
  createImage(uint32_t width, uint32_t height, vk::Format format, vk::ImageTiling tiling, vk::ImageUsageFlags usage,
              vk::MemoryPropertyFlags properties, uint32_t mipLevels = 1,
              vk::SampleCountFlagBits samples = vk::SampleCountFlagBits::e1);
#pragma endregion

#pragma region Upload Helpers
  /**
   * Record a layout transition of a color image's mips for the texture upload path.
   *
   * Supports undefined -> transfer dst, transfer dst -> transfer src, and transfer dst/src -> shader read only;
   * throws on any other pair.
   */
  void transitionImageLayout(vk::raii::CommandBuffer &commandBuffer, const vk::raii::Image &image,
                             vk::ImageLayout oldLayout, vk::ImageLayout newLayout, uint32_t baseMipLevel = 0,
                             uint32_t levelCount = 1);

  /** Record a copy of tightly packed pixels from `buffer` into mip 0 of `image` (in transfer dst layout). */
  void copyBufferToImage(vk::raii::CommandBuffer &commandBuffer, const vk::raii::Buffer &buffer, vk::raii::Image &image,
                         uint32_t width, uint32_t height);
#pragma endregion

#pragma region Buffer Setup
  /**
   * Create a buffer and bind it to newly allocated memory.
   *
   * @param size Size in bytes.
   * @param properties Required memory properties.
   * @return the buffer and its memory.
   */
  std::pair<vk::raii::Buffer, vk::raii::DeviceMemory> createBuffer(vk::DeviceSize size, vk::BufferUsageFlags usage,
                                                                   vk::MemoryPropertyFlags properties);

  /** Create a persistently mapped uniform buffer per frame in flight. */
  void createUniformBuffers();

  /**
   * Create the GPU clipmap's buffers: quads, offsets, heights, counts, the static quad index buffer, the work pool
   * and the per-frame host-visible lists and readbacks.
   */
  void createChunkBuffers();

  /**
   * Create every buffer sized by workPoolCapacity (compute bindings 5, 6, 13, 16, 17 and 18). Contents start
   * undefined: a full rebuild (clears + initWorkPool) always follows.
   */
  void createWorkPoolBuffers();

  /**
   * Grow the work slot pool after allocateWork ran dry (at least doubling, with headroom), rewrite the descriptors
   * and schedule a full remesh. Rare, so it simply waits for the GPU to go idle.
   *
   * @param demand Work slots the last remesh needed.
   */
  void growWorkPool(uint64_t demand);

  /** Create the CPU-meshed chunks' device buffers (cleared to no clusters) and per-frame staging buffers. */
  void createCpuChunkBuffers();

  /**
   * Tick fluids, break (left) / place (right) blocks on click or hold, then pick the block to outline (after editing,
   * so the outline moves on at once).
   *
   * @param eye Camera position, in world blocks.
   * @param frameDeltaSeconds Frame time, in seconds (drives the 20 Hz interaction ticks).
   */
  void updateBlockInteraction(const glm::vec3 &eye, float frameDeltaSeconds);

  /**
   * Pick block (middle click), like vanilla: select the block's hotbar slot if it has one; otherwise creative puts a
   * stack in an empty hotbar slot (or the selected one), survival swaps it in from main storage if it is there.
   */
  void pickBlock(uint16_t block, bool creative);

  /** Q: drop one item from the selected slot (Ctrl: the whole stack). */
  void dropSelected(bool wholeStack);

  /** Throw a stack from the player as an item entity (Q, or out of a screen), like vanilla Player.drop. */
  void dropItem(const ItemStack &stack);

  /** Density (kg/m^3) of a block's dropped item. */
  double itemDensity(uint16_t blockId) const;

  /** Random spin for a new drop, rad/s. */
  glm::dvec3 randomSpin(std::uint32_t seed) const;

  /** Survival break: the block's drop pops out of the cell (vanilla Block.popResource). */
  void dropBrokenBlock(const cpuworld::BlockXYZ &cell, uint16_t blockId);

  /**
   * Run the item entities' 20 Hz ticks for this frame (physics on itemPool, then merging and pickup), and drop the
   * inventory when the player has died since the last call.
   */
  void updateItems(float frameDeltaSeconds);

  /**
   * Survival destroy progress per tick on a block, by hand (Minecraft's getDestroyProgress): 1 / (hardness * 30),
   * or 1 / (hardness * 100) for blocks that need a tool; 5x slower with the eyes underwater or off the ground.
   *
   * @return progress per tick; >= 1 breaks instantly.
   */
  float destroyProgressPerTick(const cpuworld::BlockXYZ &cell) const;

  // world.dat payload version (inside save::kFormatVersion's envelope).
  static constexpr uint32_t WORLD_DATA_VERSION = 1;

  /** Player, look, inventory and saved hotbars as world.dat's payload. */
  std::vector<uint8_t> encodeWorldData() const;

  /** Restore world.dat's player and inventory, if the world has one. @return whether it did. */
  bool restoreWorldData();

  /**
   * Store everything that changed: loaded edited columns, items in loaded columns (items in unloaded columns are
   * moved into the store), player and inventory; the writer thread puts it on disk.
   */
  void saveWorld();

  /** Create the CPU world with the registry's terrain block IDs and spawn the player (ENGINE_SPAWN overrides the spot). */
  void createCpuWorld(const std::string &worldName);

  /**
   * Map key of a chunk column: cx in the high 32 bits, cz in the low.
   *
   * @param cx Chunk column x, in chunks.
   * @param cz Chunk column z, in chunks.
   * @return the packed key.
   */
  static uint64_t cpuColumnKey(int32_t cx, int32_t cz);

  /**
   * Copy a chunk's opaque and translucent clusters into this frame's staging buffer and queue their copies to its slot.
   *
   * @param frame Frame in flight whose staging buffer is used.
   */
  void stageCpuClusters(const CpuChunkAllocation &chunk, uint32_t frame);

  /**
   * Per frame, after updateVisibleClipmap: move the CPU square with the player, show exactly the columns of the
   * applied clipmap's square, turn finished / unloaded columns into this frame's transfers, and offer the ready square
   * to the clipmap once it is uploaded.
   *
   * @param eye Camera (or frozen) position, in world blocks.
   * @param frame Frame in flight whose staging buffer is used.
   */
  void updateCpuWorld(const glm::vec3 &eye, uint32_t frame);

  /** Record this frame's CPU geometry transfers (clears of hidden / freed clusters, then staging copies) before its draws. */
  void recordCpuUploads(vk::raii::CommandBuffer &commandBuffer);

  /**
   * Submit an async clipmap cull when the view leaves the last submitted one's cover, apply a finished result when
   * usable, and fall back to a synchronous build when the applied set is too stale.
   *
   * @param view This frame's (or the frozen) clipmap view.
   */
  void updateVisibleClipmap(const ClipmapView &view);

  struct ClipmapCoverTolerance {
    float maxPositionDelta;
    float minForwardDot;
    bool sameCpuRegion;
  };
  // Submit a new async cull past 2 chunks / 5 degrees (or on a new CPU square); keep the previous set while it runs,
  // up to 12 chunks / 7.5 degrees, then build synchronously. The position limit is loose (a lagging set is only
  // slightly coarser near the camera); the direction limit is tight (the frustum-culled set has nothing off-view).
  // minForwardDot values are cos(5 deg) and cos(7.5 deg).
  static constexpr ClipmapCoverTolerance kClipmapSubmitCover{static_cast<float>(CHUNK_SIZE) * 2.0f, 0.9961947f, true};
  static constexpr ClipmapCoverTolerance kClipmapStaleCover{static_cast<float>(CHUNK_SIZE) * 12.0f, 0.9914449f, false};

  /**
   * Whether a clipmap built for `builtView` can still stand in for `currentView`.
   *
   * @param tolerance Allowed camera movement and turn, and whether the CPU square must match.
   * @return true if the views match in everything but position / direction, and those are within `tolerance`.
   */
  static bool clipmapViewCanCover(const ClipmapView &builtView, const ClipmapView &currentView,
                                  const ClipmapCoverTolerance &tolerance = kClipmapSubmitCover);
#pragma endregion

#pragma region Descriptor Setup
  // Scene descriptor sets per frame: GPU clipmap, CPU chunks, and the translucent clusters of each.
  static constexpr uint32_t SCENE_SET_KINDS = 4u;

  /** Create the shared descriptor pool for the scene, TAA and chunk compute sets (update-after-bind for the textures). */
  void createDescriptorPool();

  /**
   * Allocate and write the per-frame scene sets (all four kinds) and chunk compute sets. Binding 7 (Hi-Z) is
   * written separately by createHzbResources.
   */
  void createDescriptorSets();

  /**
   * Write the TAA sets (one per history image read) and the translucent scene sets' resolved-depth binding. Done once
   * per swapchain (re)creation: the render targets are shared by all frames.
   */
  void createTaaDescriptorSets();

#pragma endregion
#pragma endregion

#pragma region Command Setup
#pragma region Single-Time Submit
  /** Allocate and begin a one-time-submit command buffer. */
  vk::raii::CommandBuffer beginSingleTimeCommands();

  /** End, submit and wait for a command buffer from beginSingleTimeCommands. */
  void endSingleTimeCommands(vk::raii::CommandBuffer &&commandBuffer);
#pragma endregion

#pragma region Buffer Helpers
  /** Copy `size` bytes between buffers and wait for it. */
  void copyBuffer(vk::raii::Buffer &srcBuffer, vk::raii::Buffer &dstBuffer, vk::DeviceSize size);

  /**
   * Find a memory type allowed by `typeFilter` with all of `properties`.
   *
   * @param typeFilter Bit mask of acceptable memory type indices (memoryTypeBits).
   * @return the memory type index; throws if none qualifies.
   */
  uint32_t findMemoryType(uint32_t typeFilter, vk::MemoryPropertyFlags properties);
#pragma endregion

#pragma region Command Allocation
  /** Allocate a command buffer per frame in flight. */
  void createCommandBuffers();
#pragma endregion

#pragma region Command Recording
  /**
   * Frustum-cull the CPU-meshed chunks (each whole 32^3 cube against 5 planes, no far plane) into runs of visible
   * slots, so the mesh path only launches task groups over those. Gaps of up to 2 slots are merged to keep the draw
   * count down; the task shader's per-cluster test drops what slips through.
   */
  /**
   * Smooth mode: write this frame's smooth LOD instances, one per live GPU column whose tile (over the whole terrain
   * height range) is in the culling frustum.
   *
   * @return instance count.
   */
  uint32_t buildSmoothLodInstances();

  void buildCpuVisibleSlotRuns();

  /**
   * Record the whole frame: CPU uploads, chunk compute, the opaque / cutout / water scene passes, Hi-Z build, TAA
   * resolve to the swapchain image and the overlay.
   *
   * @param imageIndex Acquired swapchain image.
   */
  void recordCommandBuffer(uint32_t imageIndex);

  /**
   * Record the GPU clipmap's chunk compute for this frame, if anything changed: full-rebuild clears, retiring and
   * allocating work slots, height generation, meshing, quad compaction and the readback of the quad counts.
   */
  void recordChunkCompute(vk::raii::CommandBuffer &commandBuffer);

  /** Record a synchronization2 layout transition of mip 0 / layer 0 of `image` into this frame's command buffer. */
  void transition_image_layout(vk::Image image, vk::ImageLayout old_layout, vk::ImageLayout new_layout,
                               vk::AccessFlags2 src_access_mask, vk::AccessFlags2 dst_access_mask,
                               vk::PipelineStageFlags2 src_stage_mask, vk::PipelineStageFlags2 dst_stage_mask,
                               vk::ImageAspectFlags image_aspect_flags);
#pragma endregion

#pragma region Frame Sync
  /** Create the per-frame acquire semaphores and fences (signaled), and the per-image render-finished semaphores. */
  void createSyncObjects();

  /** Create a render-finished semaphore per swapchain image. */
  void createRenderFinishedSemaphores();

#pragma endregion
#pragma endregion

#pragma region Frame Rendering
#pragma region Camera Update
  /**
   * Halton low-discrepancy sequence, for the TAA jitter.
   *
   * @return element `index` of the base-`base` sequence, in [0, 1).
   */
  static float halton(uint32_t index, uint32_t base) {
    float result = 0.0f;
    float fraction = 1.0f;
    while (index != 0u) {
      fraction /= static_cast<float>(base);
      result += fraction * static_cast<float>(index % base);
      index /= base;
    }
    return result;
  }
#pragma endregion

#pragma region Uniform Update
  /**
   * After a slot-table update: free the edited-voxel pages of retired tiles, build and upload those of new tiles that
   * hold edited chunk columns, and write this frame's index.
   */
  void updateOverridePages(uint32_t currentImage);

  /**
   * Per-frame CPU update: camera, player, block interaction, LOD distances, clipmap and CPU world, the remesh plan,
   * and this frame's uniform buffer (jittered reverse-Z projection, cull matrices, fog and Hi-Z parameters).
   *
   * @param currentImage Frame in flight (indexes the per-frame buffers, not the swapchain).
   */
  void updateUniformBuffer(uint32_t currentImage);
#pragma endregion

#pragma region Frame Submit
  /**
   * Draw one frame: wait for the frame's fence, act on its GPU readbacks (compaction, work pool growth), update,
   * record, submit and present; recreates the swapchain when it is out of date or resized.
   */
  void drawFrame();

  /** The world screen's frame: clear the swapchain image and draw the menu text (no world exists yet). */
  void drawMenuFrame();
#pragma endregion
#pragma endregion

#pragma region Vulkan Utilities
#pragma region Shader Module
  /** Create a shader module from SPIR-V bytes. */
  [[nodiscard]] vk::raii::ShaderModule createShaderModule(const std::vector<char> &code) const;
#pragma endregion

#pragma region Swapchain Configuration
  /** Swapchain image count: at least 3, capped at the surface maximum. */
  static uint32_t chooseSwapMinImageCount(vk::SurfaceCapabilitiesKHR const &surfaceCapabilities);

  /** Surface format: BGRA8 sRGB if offered, else the first one. */
  static vk::SurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<vk::SurfaceFormatKHR> &availableFormats);

  /** Present mode: mailbox, else immediate, else FIFO (vsync). */
  static vk::PresentModeKHR chooseSwapPresentMode(std::vector<vk::PresentModeKHR> const &availablePresentModes);

  /** Swapchain extent: the surface's current extent, or the framebuffer size clamped to the surface limits. */
  vk::Extent2D chooseSwapExtent(vk::SurfaceCapabilitiesKHR const &capabilities);
#pragma endregion

#pragma region Instance Extensions
  /** Instance extensions: GLFW's, plus debug utils with validation. */
  std::vector<const char *> getRequiredInstanceExtensions();
#pragma endregion

#pragma region Validation Callback
  /**
   * Validation layer callback: prints warnings and errors.
   *
   * @return VK_FALSE (never aborts the call).
   */
  static VKAPI_ATTR vk::Bool32 VKAPI_CALL debugCallback(vk::DebugUtilsMessageSeverityFlagBitsEXT severity,
                                                        vk::DebugUtilsMessageTypeFlagsEXT type,
                                                        const vk::DebugUtilsMessengerCallbackDataEXT *pCallbackData,
                                                        void *);
#pragma endregion

#pragma region GPU Timing and Debug Environment
  /** Create the GPU timing query pool, if the queue has timestamps; ENGINE_GPU_TIMING=1 starts with timing on. */
  void createTimestampQueryPool();

  /** Testing environment that needs no world (ENGINE_SCREENSHOT); read at startup. */
  void applyStartupEnvironment();

  /** Testing environment for the started world (game mode, inventory, drops, fills, screens, GPU timing). */
  void applyTestEnvironment();

  /**
   * Apply the testing environment variables: ENGINE_LOOK="yaw,pitch" (degrees), ENGINE_FORCE_LOD=n,
   * ENGINE_VIEW=n (terrain view, as X cycles: 3 = LOD debug colors), ENGINE_CONTOUR=1 (elevation view),
   * ENGINE_SMOOTH=1 (smooth terrain, as V).
   */
  void applyDebugEnvironment();

  /** Write timestamp `stamp` of this frame slot, while GPU timing is on. */
  void writeGpuTimestamp(vk::raii::CommandBuffer &commandBuffer, GpuTimestamp stamp);

  /** After this frame slot's fence: accumulate its GPU timestamps and print the averages once a second. */
  void collectGpuTimestamps();

  /** Create the pipeline cache, seeded from PIPELINE_CACHE_FILE when its header matches this GPU and driver. */
  void createPipelineCache();

  /** Write the pipeline cache to PIPELINE_CACHE_FILE (via a temporary file, so an interrupted save never truncates it). */
  void savePipelineCache();

  /**
   * Read a whole binary file.
   *
   * @return its bytes; throws if it can't be opened, is empty, or the read fails.
   */
  static std::vector<char> readFile(const std::string &filename);
#pragma endregion
#pragma endregion
};
