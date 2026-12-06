// MasterService's snapshot page table: see snapshot_table.h and the
// Snapshot* declarations in master_service.h.

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <algorithm>
#include <limits>

#include "master_service.h"

DEFINE_double(snapshot_lru_capacity_ratio, 0.0,
              "Snapshot-level LRU eviction; 0 (default) disables it. When > 0, "
              "the master removes whole snapshots, least recently used first, "
              "while memory usage is past eviction_high_watermark_ratio (or an "
              "allocation failed) or the bytes snapshots reference exceed this "
              "share of the mounted capacity.");

namespace mooncake {

double MasterService::SnapshotLruCapacityRatioFromFlags() {
    return FLAGS_snapshot_lru_capacity_ratio;
}

tl::expected<void, ErrorCode> MasterService::SnapshotCommit(
    const std::string& id, const std::string& parent,
    const std::vector<std::string>& keys, const std::string& meta,
    const TenantId& tenant_id) {
    if (id.empty() || meta.size() > SnapshotTable::kMaxMetaBytes) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    const TenantId& tenant = ResolveRequestTenantId(tenant_id);

    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    if (const auto* record = snapshot_table_.Find(id)) {
        if (record->keys != keys || record->tenant_id != tenant) {
            return tl::make_unexpected(ErrorCode::OBJECT_ALREADY_EXISTS);
        }
        snapshot_table_.Touch(id);
        return {};
    }

    const auto unique_keys = SnapshotTable::UniqueKeys(keys);
    std::vector<uint64_t> sizes;
    sizes.reserve(unique_keys.size());
    {
        std::shared_lock<std::shared_mutex> shared_lock(master_state_mutex_);
        for (const auto& key : unique_keys) {
            MetadataAccessorRW accessor(this, ObjectIdentity{tenant, key});
            if (!accessor.Exists() || !HasReadableReplica(accessor.Get())) {
                VLOG(1) << "snapshot=" << id << ", key=" << key
                        << ", error=block_not_found";
                break;
            }
            ++accessor.Get().snapshot_refs;
            sizes.push_back(accessor.Get().TotalLength());
        }
        if (sizes.size() != unique_keys.size()) {
            // Give back the references taken so far; the blocks stay.
            for (size_t i = 0; i < sizes.size(); ++i) {
                MetadataAccessorRW accessor(
                    this, ObjectIdentity{tenant, unique_keys[i]});
                if (accessor.IsPublished() &&
                    accessor.Get().snapshot_refs > 0) {
                    --accessor.Get().snapshot_refs;
                }
            }
            return tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
        }
    }
    snapshot_table_.Insert(
        id,
        SnapshotTable::Record{
            .tenant_id = tenant, .parent = parent, .keys = keys, .meta = meta},
        unique_keys, sizes);
    return {};
}

tl::expected<SnapshotGetResponse, ErrorCode> MasterService::SnapshotGet(
    const std::string& id) {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    const auto* record = snapshot_table_.Find(id);
    if (record == nullptr) {
        return tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
    }
    snapshot_table_.Touch(id);
    return SnapshotGetResponse{.keys = record->keys, .meta = record->meta};
}

std::vector<int> MasterService::SnapshotLookup(
    const std::vector<std::string>& ids) {
    std::vector<int> results(ids.size(), 0);
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    for (size_t i = 0; i < ids.size(); ++i) {
        results[i] = snapshot_table_.Touch(ids[i]) ? 1 : 0;
    }
    return results;
}

std::vector<int> MasterService::SnapshotRemove(
    const std::vector<std::string>& ids) {
    std::vector<int> results(ids.size(), 0);
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!RemoveSnapshotLocked(ids[i], nullptr)) {
            results[i] = toInt(ErrorCode::OBJECT_NOT_FOUND);
        }
    }
    return results;
}

SnapshotRemovedSinceResponse MasterService::SnapshotRemovedSince(
    uint64_t cursor) {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    return snapshot_table_.RemovedSince(cursor);
}

SnapshotStats MasterService::GetSnapshotStats() {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    return snapshot_table_.Stats();
}

bool MasterService::RemoveSnapshotLocked(const std::string& id,
                                         uint64_t* freed_bytes) {
    SnapshotTable::Record record;
    if (snapshot_table_.Find(id) == nullptr) {
        return false;
    }
    const auto freed = snapshot_table_.Erase(id, &record);

    std::shared_lock<std::shared_mutex> shared_lock(master_state_mutex_);
    for (const auto& key : SnapshotTable::UniqueKeys(record.keys)) {
        MetadataAccessorRW accessor(this,
                                    ObjectIdentity{record.tenant_id, key});
        if (accessor.IsPublished() && accessor.Get().snapshot_refs > 0) {
            --accessor.Get().snapshot_refs;
        }
    }
    for (const auto& [key, size] : freed) {
        if (freed_bytes != nullptr) {
            *freed_bytes += size;
        }
        if (!TryFreeSnapshotBlock(record.tenant_id, key)) {
            snapshot_pending_frees_.emplace_back(record.tenant_id, key);
        }
    }
    return true;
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
    if (snapshot_lru_capacity_ratio_ <= 0.0) {
        return;
    }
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
    const double unique_limit = snapshot_lru_capacity_ratio_ * capacity;

    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    uint64_t freed = 0;
    size_t removed = 0;
    while (snapshot_table_.Size() > 0 &&
           (static_cast<double>(freed) < to_free ||
            static_cast<double>(snapshot_table_.Stats().bytes_unique) >
                unique_limit)) {
        const std::string id = *snapshot_table_.LeastRecentlyUsed();
        RemoveSnapshotLocked(id, &freed);
        snapshot_table_.LogRemoved(id);
        ++removed;
    }
    if (removed > 0) {
        LOG(INFO) << "[SNAPSHOT-EVICT] removed_snapshots=" << removed
                  << " freed_bytes=" << freed
                  << " remaining_snapshots=" << snapshot_table_.Size();
    }
}

}  // namespace mooncake
