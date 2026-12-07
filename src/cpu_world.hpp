#pragma once

// CPU-side terrain for the columns within world::kCpuChunkRadius of the player: generated and meshed on worker
// threads (column_jobs.hpp), kept in RAM for collision and edits, handed to the renderer as packed quads. The GPU
// clipmap leaves them out.
//
// Hand-over without holes: the clipmap only learns a center once readyCenter() reports it, and columns stay loaded
// while in the desired, ready or applied square, so CPU and GPU coverage always overlap during a switch.

#include "column_jobs.hpp"
#include "cpu_chunk.hpp"
#include "ocean_flow.hpp"
#include "world_save.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace cpuworld {

/**
 * Block ids of chunk `chunkY` of a column: its stored voxels, or what generation fills an unstored chunk with.
 *
 * @param out Indexed like VoxelChunk::ids.
 */
void columnChunkIds(const Column &column, int32_t chunkY, const TerrainBlockIds &ids,
                    std::array<uint16_t, kVoxelsPerChunk> &out);

/**
 * Generate a column and apply saved voxels to it (as a load from the save would), for any thread.
 */
std::shared_ptr<Column> generateSavedColumn(int32_t cx, int32_t cz, const TerrainBlockIds &ids,
                                            const save::SavedColumn &saved);

/**
 * Generate a column: padded heights, dither, trees, and voxel chunks for every chunk that can hold a face.
 *
 * @param cx Chunk column x, in chunks.
 * @param cz Chunk column z, in chunks.
 * @param ids Resolved terrain block ids.
 * @return the new, unedited column.
 */
std::shared_ptr<Column> generateColumn(int32_t cx, int32_t cz, const TerrainBlockIds &ids);

// What happened to a column's meshes.
struct ColumnMeshEvent {
  enum class Kind {
    Loaded,   // the column arrived: `chunks` are all its meshes
    Remeshed, // an edit: `chunks` replace the chunks with the same cy, the rest stay
    Removed,  // the column unloaded
  };
  int32_t cx = 0;
  int32_t cz = 0;
  Kind kind = Kind::Loaded;
  std::vector<ChunkMesh> chunks;
};

struct BlockHit {
  BlockXYZ block{};  // the solid block hit
  BlockXYZ normal{}; // face entered through (unit axis vector; zero if the ray starts inside the block)
};

class CpuWorld {
public:
  explicit CpuWorld(const TerrainBlockIds &ids, unsigned workerCount = 0);
  CpuWorld(const CpuWorld &) = delete;
  CpuWorld &operator=(const CpuWorld &) = delete;

  /**
   * Queue generation, collect finished columns, unload columns no square retains, and advance readyCenter().
   * Main thread, once per frame.
   *
   * @param desiredCenter The player's chunk column.
   * @param pinnedCenters Centers the GPU still relies on (the clipmap in use, the one offered to the builder).
   */
  void update(ChunkXZ desiredCenter, const std::vector<ChunkXZ> &pinnedCenters);

  /** Latest center (desired, or on the way to it) whose whole square is meshed and in takeMeshEvents(). */
  std::optional<ChunkXZ> readyCenter() const { return readyCenter_; }
  /** Take the mesh events queued since the last call. Main thread. */
  std::vector<ColumnMeshEvent> takeMeshEvents();

  // Cell queries below: main thread only; unloaded columns count as air.

  /** Opaque block (id bit 9 clear): what meshing and AO see. */
  bool isSolid(int32_t x, int32_t y, int32_t z) const;
  /** Any block but air and ocean: what collision and targeting see. */
  bool isCollidable(int32_t x, int32_t y, int32_t z) const;
  /** Air or ocean: a block may be placed into it. */
  bool isReplaceable(uint16_t id) const { return id == kAir || id == ids_.ocean; }
  /** Whether the cell holds ocean (used for swimming / underwater checks). */
  bool isInfiniteSource(int32_t x, int32_t y, int32_t z) const;
  /** Skylight level 0..15 at a cell (as F3's client light), or nullopt if its column isn't loaded. Main thread. */
  std::optional<uint32_t> skyLightAt(int32_t x, int32_t y, int32_t z) const;
  /** Block id at a cell (kAir when unloaded, kBuriedTerrain for unstored cells below the surface). */
  uint16_t blockId(int32_t x, int32_t y, int32_t z) const;
  /**
   * First collidable block along a ray (voxel DDA).
   *
   * @param direction Need not be normalized.
   * @param maxDistance Ray length, in blocks.
   * @return the hit block and entry face, or nullopt.
   */
  std::optional<BlockHit> raycast(const std::array<float, 3> &origin, const std::array<float, 3> &direction,
                                  float maxDistance) const;
  /**
   * Turn a collidable block of a loaded column into air and remesh the touched chunks (partial events in
   * takeMeshEvents). Main thread.
   *
   * @return false if the cell isn't collidable or its column isn't loaded.
   */
  bool breakBlock(int32_t x, int32_t y, int32_t z);
  /**
   * Put block `id` into an air or ocean cell of a loaded column, like breakBlock. Main thread.
   *
   * @return false if the cell isn't replaceable, its column isn't loaded, `id` is air, or y is outside the terrain
   *         height envelope.
   */
  bool placeBlock(int32_t x, int32_t y, int32_t z, uint16_t id);
  /**
   * Set every cell of the box [min, max] (inclusive) to `id` (kAir digs) in one edit batch: one remesh per touched
   * chunk instead of one per cell. Cells in unloaded columns or outside the height envelope are skipped. Main thread.
   *
   * @return cells changed.
   */
  size_t fillBox(const BlockXYZ &min, const BlockXYZ &max, uint16_t id);
  /**
   * Every OceanFlow::kStepSeconds, flood ocean one block into adjacent air cells below sea level (ocean_flow.hpp),
   * remeshing once per step. Main thread, once per frame.
   *
   * @param now Current time, in seconds.
   */
  void tickFluids(double now);
  /**
   * Save edited columns through `store`: when they unload, and on saveLoaded(). Saved columns replace freshly
   * generated ones when they load again. Set before the first update(); null disables saving.
   */
  void setStore(std::shared_ptr<save::WorldStore> store) { store_ = std::move(store); }
  /** Called with each edited column as it unloads (e.g. to downsample it for the GPU LOD). Main thread. */
  void setUnloadHook(std::function<void(std::shared_ptr<const Column>)> hook) { unloadHook_ = std::move(hook); }
  /** Store every loaded edited column (autosave / exit). Main thread. */
  void saveLoaded();

  /** Whether chunk column (cx, cz) is loaded. Main thread. */
  bool columnLoaded(int32_t cx, int32_t cz) const;
  /** Loaded column, or null. Main thread. Edits replace the column, so don't keep the pointer across them. */
  std::shared_ptr<const Column> column(int32_t cx, int32_t cz) const {
    const auto it = columns_.find(columnKey(cx, cz));
    return it != columns_.end() ? it->second : nullptr;
  }
  /** Every column of the square around `center` is loaded (its meshes are queued in takeMeshEvents()). */
  bool squareLoaded(ChunkXZ center) const;
  /**
   * Exclusive top, in blocks, of the stored chunks of the loaded columns around `center`, at least sea level. Nothing
   * of the square is drawn above it.
   */
  int32_t squareTopY(ChunkXZ center) const;

  /** Whether chunk column (cx, cz) lies in the CPU square around `center`. */
  static bool inSquare(ChunkXZ center, int32_t cx, int32_t cz) {
    return std::abs(cx - center[0]) <= world::kCpuChunkRadius && std::abs(cz - center[1]) <= world::kCpuChunkRadius;
  }

private:
  /** Whether any desired, ready or pinned square contains chunk column (cx, cz). */
  bool retained(int32_t cx, int32_t cz) const;
  /** Worker side of column jobs: generate column `xz` and apply its saved edits. */
  SourcedColumn sourceColumn(ChunkXZ xz) const;

  // update() steps, in order.
  /** Install the columns the workers finished, then remesh what their arrival changed. */
  void installBuiltColumns();
  /** Columns that just arrived: remesh edited neighbors that meshed against them before they were loaded. */
  void refreshArrived(const std::vector<ChunkXZ> &arrived);
  /** Unload (and save, when edited) the columns no square retains. */
  void unloadUnretained();
  /** Queue the desired square's missing columns, nearest first. */
  void requeueMissing(ChunkXZ desiredCenter);
  /** Move readyCenter() to the desired square once loaded, or to the loaded square nearest it on the way. */
  void advanceReadyCenter(ChunkXZ desiredCenter);

  // One batch of main-thread edits. Loaded columns are const and shared with the workers, so a column is copied on
  // its first change and the copies replace the originals in publish().
  struct EditBatch {
    std::unordered_map<uint64_t, std::shared_ptr<Column>> copies;
    std::vector<ChunkXYZ> dirtyChunks; // may repeat; sorted in publish
  };
  /** Column (cx, cz) as the batch sees it (its copy if edited), or null if not loaded. */
  const Column *loadedColumn(int32_t cx, int32_t cz, const EditBatch &batch) const;
  /** The batch's copy of loaded column (cx, cz), made on first use. */
  Column &editableColumn(int32_t cx, int32_t cz, EditBatch &batch);
  /** One-cell edit batch: copy the column, set the cell, remesh what reads it. */
  void editCell(int32_t x, int32_t y, int32_t z, uint16_t id);
  /**
   * After cell (x, y, z) changed: give its six neighbors voxel storage (a face may now show on them) and mark every
   * chunk whose mesh reads the cell (meshes see one cell beyond their chunk).
   */
  void touchCell(int32_t x, int32_t y, int32_t z, EditBatch &batch);
  /**
   * After an opacity change in column (x, z): mark every chunk whose skylight may have changed, i.e. every chunk
   * within kMaxLight + 2 blocks of the column between world y `low` and `high` (the edited cell and the column's old
   * and new skyTop; everything between them switched between open sky and shadow).
   */
  void touchLight(int32_t x, int32_t z, int32_t low, int32_t high, EditBatch &batch);
  /** Mark every stored chunk of loaded column (cx, cz) dirty. */
  void touchStoredChunks(int32_t cx, int32_t cz, EditBatch &batch) const;
  /**
   * Column (cx, cz) just loaded unedited. Remesh edited loaded neighbors (meshed against its old voxels or border
   * heights) and give this column storage beside air they dug below its range.
   */
  void refreshEditedNeighbors(int32_t cx, int32_t cz, EditBatch &batch);
  /** Install the batch's copies and hand its dirty chunks to the workers for remeshing (scheduleRemesh). */
  void publish(EditBatch &batch);

  /** Queue the stored chunks among `dirty` (sorted, unique) for remeshing on the workers. */
  void scheduleRemesh(std::vector<ChunkXYZ> dirty);
  /** Turn finished remeshes into Remeshed events, dropping meshes a newer remesh or an unload made stale. */
  void deliverRemeshes();
  /** Forget pending remeshes of column (cx, cz) so they can't land on a reloaded copy of it. */
  void forgetRemeshes(int32_t cx, int32_t cz);

  TerrainBlockIds ids_;
  std::shared_ptr<save::WorldStore> store_; // set before workers see jobs; thread-safe itself
  std::function<void(std::shared_ptr<const Column>)> unloadHook_;
  ColumnMap columns_; // loaded, by columnKey()
  std::optional<ChunkXZ> desiredCenter_;
  std::optional<ChunkXZ> readyCenter_;
  std::vector<ChunkXZ> pinnedCenters_;
  std::vector<ColumnMeshEvent> events_;
  OceanFlow oceanFlow_;
  std::map<ChunkXYZ, uint64_t> newestRemesh_; // generation of each chunk's newest undelivered remesh
  uint64_t nextRemeshGeneration_ = 0;
  ColumnJobQueue jobs_; // last: its workers stop before the state they read goes away
};

// The world as collision sees it (collision::CellQuery): collidable blocks, ocean as water, loaded columns. Item
// physics calls it from several threads while the main thread waits, so no edit runs concurrently.
class WorldCells {
public:
  explicit WorldCells(const CpuWorld &world) : world_(&world) {}

  bool collidable(int32_t x, int32_t y, int32_t z) const { return world_->isCollidable(x, y, z); }
  bool water(int32_t x, int32_t y, int32_t z) const { return world_->isInfiniteSource(x, y, z); }
  bool loaded(int32_t x, int32_t z) const {
    return world_->columnLoaded(floorDiv(x, CHUNK_SIZE), floorDiv(z, CHUNK_SIZE));
  }

private:
  const CpuWorld *world_;
};

} // namespace cpuworld
