// MasterService's snapshot tree page table: see snapshot_table.h and the
// Snapshot* declarations in master_service.h.

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <algorithm>
#include <limits>

#include "master_service.h"

DEFINE_double(snapshot_lru_capacity_ratio, 0.0,
              "Snapshot LRU eviction also keeps the bytes referenced by "
              "snapshot nodes under this share of the mounted capacity; 0 "
              "(default) leaves only the memory-pressure trigger (usage past "
              "eviction_high_watermark_ratio, or a failed allocation).");

namespace mooncake {

double MasterService::SnapshotLruCapacityRatioFromFlags() {
    return FLAGS_snapshot_lru_capacity_ratio;
}

bool MasterService::AcquireSnapshotRefsLocked(
    const TenantId& tenant_id, const std::vector<std::string>& keys,
    std::vector<uint64_t>* sizes) {
    sizes->clear();
    sizes->reserve(keys.size());
    std::shared_lock<std::shared_mutex> shared_lock(master_state_mutex_);
    for (const auto& key : keys) {
        MetadataAccessorRW accessor(this, ObjectIdentity{tenant_id, key});
        if (!accessor.Exists() || !HasReadableReplica(accessor.Get())) {
            VLOG(1) << "snapshot key=" << key << ", error=object_not_found";
            break;
        }
        ++accessor.Get().snapshot_refs;
        sizes->push_back(accessor.Get().TotalLength());
    }
    if (sizes->size() == keys.size()) {
        return true;
    }
    // Give back the references taken so far; the objects stay.
    for (size_t i = 0; i < sizes->size(); ++i) {
        MetadataAccessorRW accessor(this, ObjectIdentity{tenant_id, keys[i]});
        if (accessor.IsPublished() && accessor.Get().snapshot_refs > 0) {
            --accessor.Get().snapshot_refs;
        }
    }
    sizes->clear();
    return false;
}

void MasterService::ApplySnapshotEffectsLocked(
    const SnapshotTable::Effects& effects, uint64_t* freed_bytes,
    const std::unordered_set<std::string>* lost) {
    if (effects.released.empty()) {
        return;
    }
    std::shared_lock<std::shared_mutex> shared_lock(master_state_mutex_);
    for (const auto& released : effects.released) {
        const bool was_lost =
            lost != nullptr &&
            lost->count(released.tenant_id.MakeScopedKey(released.key)) > 0;
        {
            MetadataAccessorRW accessor(
                this, ObjectIdentity{released.tenant_id, released.key});
            if (accessor.IsPublished() && accessor.Get().snapshot_refs > 0) {
                --accessor.Get().snapshot_refs;
            }
        }
        if (!released.unreferenced || was_lost) {
            continue;
        }
        if (freed_bytes != nullptr) {
            *freed_bytes += released.size;
        }
        ++snapshot_table_.Counters().objects_freed;
        if (!TryFreeSnapshotBlock(released.tenant_id, released.key)) {
            snapshot_pending_frees_.emplace_back(released.tenant_id,
                                                 released.key);
        }
    }
}

void MasterService::NoteSnapshotObjectLost(const TenantId& tenant_id,
                                           const std::string& key) {
    std::lock_guard<std::mutex> lock(snapshot_lost_mutex_);
    snapshot_lost_.insert(tenant_id.MakeScopedKey(key));
    snapshot_has_lost_.store(true, std::memory_order_release);
}

void MasterService::DrainLostSnapshotObjectsLocked() {
    if (!snapshot_has_lost_.load(std::memory_order_acquire)) {
        return;
    }
    std::unordered_set<std::string> lost;
    {
        std::lock_guard<std::mutex> lock(snapshot_lost_mutex_);
        lost.swap(snapshot_lost_);
        snapshot_has_lost_.store(false, std::memory_order_release);
    }
    SnapshotTable::Effects effects;
    snapshot_table_.ObjectsLost(lost, &effects);
    for (const auto& id : effects.state_dropped) {
        snapshot_table_.LogRemoved(id);
    }
    PersistSnapshotEffectsLocked(effects);
    ApplySnapshotEffectsLocked(effects, nullptr, &lost);
    if (!effects.state_dropped.empty() || !effects.freed.empty()) {
        LOG(WARNING) << "[SNAPSHOT] referenced objects lost=" << lost.size()
                     << " nodes_lost_state=" << effects.state_dropped.size()
                     << " nodes_freed=" << effects.freed.size();
    }
}

void MasterService::PersistSnapshotNodesLocked(
    const std::vector<std::string>& ids) {
    if (!enable_oplog_ || !ordered_oplog_writer_ || ids.empty()) {
        return;
    }
    std::unordered_set<std::string> seen;
    for (const auto& id : ids) {
        if (!seen.insert(id).second) {
            continue;
        }
        auto record = snapshot_table_.RecordOf(id);
        tl::expected<uint64_t, ErrorCode> appended;
        if (record) {
            auto bytes = struct_pack::serialize(*record);
            appended = AppendOpLogVisibleBeforeDurable(
                OpType::SNAPSHOT_NODE_UPSERT,
                std::string(TenantId::kDefaultValue), id,
                std::string(bytes.begin(), bytes.end()));
        } else {
            appended = AppendOpLogVisibleBeforeDurable(
                OpType::SNAPSHOT_NODE_ERASE,
                std::string(TenantId::kDefaultValue), id, std::string());
        }
        if (!appended) {
            LOG(WARNING) << "[SNAPSHOT] oplog append failed, id=" << id
                         << " error=" << toString(appended.error());
        }
    }
}

void MasterService::PersistSnapshotEffectsLocked(
    const SnapshotTable::Effects& effects) {
    std::vector<std::string> ids = effects.state_dropped;
    ids.insert(ids.end(), effects.freed.begin(), effects.freed.end());
    PersistSnapshotNodesLocked(ids);
}

void MasterService::RestoreSnapshotTable(const SnapshotTableImage& image) {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    {
        std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
        snapshot_lost_.clear();
        snapshot_has_lost_.store(false, std::memory_order_release);
    }
    snapshot_pending_frees_.clear();
    size_t invalidated = 0;
    {
        std::shared_lock<std::shared_mutex> shared_lock(master_state_mutex_);
        invalidated = snapshot_table_.Import(
            image,
            [&](const TenantId& tenant_id,
                const std::string& key) -> std::optional<uint64_t> {
                // Present, not necessarily readable yet: restored replicas
                // await their segment's remount. One that never comes back
                // is erased later, which drops what depends on it.
                MetadataAccessorRW accessor(this,
                                            ObjectIdentity{tenant_id, key});
                if (!accessor.Exists()) {
                    return std::nullopt;
                }
                return accessor.Get().TotalLength();
            });
        // Refcounts are not persisted: rebuild them from the table.
        snapshot_table_.ForEachObject([&](const TenantId& tenant_id,
                                          const std::string& key,
                                          uint32_t refs) {
            MetadataAccessorRW accessor(this, ObjectIdentity{tenant_id, key});
            if (accessor.IsPublished()) {
                accessor.Get().snapshot_refs = refs;
            }
        });
    }
    // Log what validation changed, so standbys of this master converge.
    std::vector<std::string> changed;
    for (const auto& record : image.nodes) {
        const auto* node = snapshot_table_.Find(record.id);
        if (node == nullptr || node->has_state != record.has_state) {
            changed.push_back(record.id);
        }
    }
    PersistSnapshotNodesLocked(changed);
    LOG(INFO) << "[SNAPSHOT] restored nodes=" << snapshot_table_.Size()
              << " nodes_with_state=" << snapshot_table_.NodesWithState()
              << " from_image=" << image.nodes.size()
              << " invalidated=" << invalidated
              << " changed=" << changed.size();
}

tl::expected<void, ErrorCode> MasterService::SnapshotCommit(
    const std::string& id, const std::string& parent,
    const std::vector<std::string>& keys,
    const std::vector<std::string>& state_keys, const std::string& meta,
    const TenantId& tenant_id) {
    if (id.empty() || id == parent ||
        meta.size() > SnapshotTable::kMaxMetaBytes) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    const TenantId& tenant = ResolveRequestTenantId(tenant_id);

    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    auto& counters = snapshot_table_.Counters();
    const auto unique_state = SnapshotTable::UniqueKeys(state_keys);

    if (const auto* node = snapshot_table_.Find(id)) {
        if (node->has_state) {
            snapshot_table_.Touch(id);
            return {};
        }
        std::vector<uint64_t> state_sizes;
        if (!AcquireSnapshotRefsLocked(node->tenant_id, unique_state,
                                       &state_sizes)) {
            ++counters.commit_rejects_key;
            return tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
        }
        snapshot_table_.AttachState(id, unique_state, state_sizes);
        ++counters.state_attaches;
        PersistSnapshotNodesLocked({id});
        return {};
    }

    if (!parent.empty() && snapshot_table_.Find(parent) == nullptr) {
        ++counters.commit_rejects_parent;
        return tl::make_unexpected(ErrorCode::SNAPSHOT_PARENT_NOT_FOUND);
    }
    auto unique_keys = SnapshotTable::UniqueKeys(keys);
    std::vector<uint64_t> key_sizes;
    std::vector<uint64_t> state_sizes;
    if (!AcquireSnapshotRefsLocked(tenant, unique_keys, &key_sizes)) {
        ++counters.commit_rejects_key;
        return tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
    }
    if (!AcquireSnapshotRefsLocked(tenant, unique_state, &state_sizes)) {
        // Give the delta KV references back; nothing else changed.
        SnapshotTable::Effects undo;
        for (size_t i = 0; i < unique_keys.size(); ++i) {
            undo.released.push_back(SnapshotTable::Released{
                .tenant_id = tenant, .key = unique_keys[i]});
        }
        ApplySnapshotEffectsLocked(undo, nullptr);
        ++counters.commit_rejects_key;
        return tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
    }
    snapshot_table_.Insert(id, tenant, parent, std::move(unique_keys),
                           key_sizes, unique_state, state_sizes, meta);
    ++counters.commits_ok;
    PersistSnapshotNodesLocked({id});
    return {};
}

tl::expected<SnapshotGetResponse, ErrorCode> MasterService::SnapshotGet(
    const std::string& id) {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    const auto* node = snapshot_table_.Find(id);
    if (node == nullptr) {
        return tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
    }
    snapshot_table_.Touch(id);
    return SnapshotGetResponse{.parent = node->parent,
                               .keys = node->keys,
                               .state_keys = node->state_keys,
                               .meta = node->meta,
                               .has_state = node->has_state};
}

std::vector<int> MasterService::SnapshotLookup(
    const std::vector<std::string>& ids) {
    std::vector<int> results(ids.size(), 0);
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    bool touched = false;
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto* node = snapshot_table_.Find(ids[i]);
        if (node == nullptr) {
            continue;
        }
        results[i] = node->has_state ? 2 : 1;
        if (node->has_state && !touched) {
            snapshot_table_.Touch(ids[i]);
            touched = true;
        }
    }
    auto& counters = snapshot_table_.Counters();
    ++counters.lookups;
    counters.lookup_ids += ids.size();
    return results;
}

std::vector<int> MasterService::SnapshotRemove(
    const std::vector<std::string>& ids) {
    std::vector<int> results(ids.size(), 0);
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    SnapshotTable::Effects effects;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!snapshot_table_.DropState(ids[i], &effects)) {
            results[i] = toInt(ErrorCode::OBJECT_NOT_FOUND);
        }
    }
    PersistSnapshotEffectsLocked(effects);
    ApplySnapshotEffectsLocked(effects, nullptr);
    return results;
}

SnapshotRemovedSinceResponse MasterService::SnapshotRemovedSince(
    uint64_t cursor) {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    return snapshot_table_.RemovedSince(cursor);
}

SnapshotStats MasterService::GetSnapshotStats() {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    return snapshot_table_.Stats();
}

SnapshotTableImage MasterService::ExportSnapshotTable() {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    return snapshot_table_.Export();
}

std::unordered_map<std::string, uint32_t>
MasterService::SnapshotObjectRefsForTest() {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    std::unordered_map<std::string, uint32_t> refs;
    std::shared_lock<std::shared_mutex> shared_lock(master_state_mutex_);
    snapshot_table_.ForEachObject(
        [&](const TenantId& tenant_id, const std::string& key, uint32_t) {
            MetadataAccessorRW accessor(this, ObjectIdentity{tenant_id, key});
            refs[tenant_id.MakeScopedKey(key)] =
                accessor.IsPublished() ? accessor.Get().snapshot_refs : 0;
        });
    return refs;
}

bool MasterService::TryFreeSnapshotBlock(const TenantId& tenant_id,
                                         const std::string& key) {
    MetadataAccessorRW accessor(this, ObjectIdentity{tenant_id, key});
    if (!accessor.IsPublished()) {
        return true;
    }
    auto& metadata = accessor.Get();
    // Referenced again, or pinned by its writer: not ours to delete.
    if (metadata.IsHardPinned()) {
        return true;
    }
    auto removable =
        CheckRemovable(metadata, accessor.GetState(),
                       /*force=*/false, std::chrono::system_clock::now());
    if (!removable) {
        return false;
    }
    if (enable_ha_ && enable_oplog_) {
        return MarkRemovedAndPersist(tenant_id, key, metadata).has_value();
    }
    accessor.Erase();
    return true;
}

void MasterService::RetrySnapshotBlockFrees() {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    if (snapshot_pending_frees_.empty()) {
        return;
    }
    std::shared_lock<std::shared_mutex> shared_lock(master_state_mutex_);
    for (size_t n = snapshot_pending_frees_.size(); n > 0; --n) {
        auto pending = std::move(snapshot_pending_frees_.front());
        snapshot_pending_frees_.pop_front();
        if (!TryFreeSnapshotBlock(pending.first, pending.second)) {
            snapshot_pending_frees_.push_back(std::move(pending));
        }
    }
}

void MasterService::SnapshotLruEvict() {
    const StorageUsage usage = segment_manager_.GetMemoryUsage();
    if (usage.capacity_bytes == 0) {
        return;
    }
    const double capacity = static_cast<double>(usage.capacity_bytes);
    const double used = static_cast<double>(usage.used_bytes);
    // Free down to the high watermark less eviction_ratio, as BatchEvict
    // aims; an allocation failure asks for eviction_ratio of the capacity.
    double to_free =
        used - std::max(0.0, eviction_high_watermark_ratio_ - eviction_ratio_) *
                   capacity;
    if (usage.used_ratio() <= eviction_high_watermark_ratio_) {
        to_free = 0.0;
    }
    if (need_mem_eviction_.load(std::memory_order_relaxed)) {
        to_free = std::max(to_free, std::max(eviction_ratio_ * capacity, 1.0));
    }
    const double referenced_limit =
        snapshot_lru_capacity_ratio_ > 0.0
            ? snapshot_lru_capacity_ratio_ * capacity
            : std::numeric_limits<double>::infinity();

    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    uint64_t freed = 0;
    size_t state_only = 0;
    size_t leaves = 0;
    auto& counters = snapshot_table_.Counters();
    while (snapshot_table_.NodesWithState() > 0 &&
           (static_cast<double>(freed) < to_free ||
            static_cast<double>(snapshot_table_.ReferencedBytes()) >
                referenced_limit)) {
        const std::string id = *snapshot_table_.LruVictim();
        const bool leaf = snapshot_table_.Find(id)->children.empty();
        SnapshotTable::Effects effects;
        snapshot_table_.DropState(id, &effects);
        snapshot_table_.LogRemoved(id);
        PersistSnapshotEffectsLocked(effects);
        ApplySnapshotEffectsLocked(effects, &freed);
        if (leaf) {
            ++leaves;
            ++counters.evict_leaf;
        } else {
            ++state_only;
            ++counters.evict_state_only;
        }
    }
    if (state_only + leaves > 0) {
        LOG(INFO) << "[SNAPSHOT-EVICT] leaves=" << leaves
                  << " state_only=" << state_only << " freed_bytes=" << freed
                  << " nodes=" << snapshot_table_.Size()
                  << " nodes_with_state=" << snapshot_table_.NodesWithState();
    }
}

}  // namespace mooncake
