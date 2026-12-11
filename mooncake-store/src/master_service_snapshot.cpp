// MasterService's snapshot tree: see snapshot_table.h.

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <thread>
#include <ylt/struct_pack.hpp>

#include "common/scoped_vlog_timer.h"
#include "master_service.h"

DEFINE_uint64(snapshot_pending_timeout_ms, 30000,
              "An object put under a registered snapshot key prefix is kept "
              "from memory eviction until a snapshot commit references it, "
              "or this long after its PutEnd. Must stay well above the "
              "engine's put-to-commit time.");
DEFINE_uint64(snapshot_tombstone_cap, 1000000,
              "Freed snapshot ids (id -> parent) kept for match hint walks; "
              "the oldest go first; 0: none.");
DEFINE_uint64(snapshot_evict_hold_us, 500,
              "Snapshot LRU eviction and batch commits release the snapshot "
              "lock after about this long (at least one node), so matches "
              "wait at most that.");
DEFINE_bool(snapshot_check_endpoint, false,
            "Test only: serve GET /snapshot/check on the metrics port, a "
            "consistency report of the snapshot table that holds off "
            "eviction and snapshot mutations while it runs.");

namespace mooncake {

namespace {

constexpr auto kSnapshotEvictYield = std::chrono::microseconds(50);
constexpr size_t kSnapshotFreeStep = 64;  // FreeSome budget per time check

std::vector<std::string> Unique(std::vector<std::string> keys) {
    std::unordered_set<std::string> seen;
    std::erase_if(keys,
                  [&](const auto& key) { return !seen.insert(key).second; });
    return keys;
}

int64_t SteadyMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// n/p50/p99/p999/max
std::string PendingAgeSummary(const LogHistogram& h) {
    return std::to_string(h.Count()) + "/" + std::to_string(h.Quantile(0.5)) +
           "/" + std::to_string(h.Quantile(0.99)) + "/" +
           std::to_string(h.Quantile(0.999)) + "/" + std::to_string(h.Max());
}

// code:count,...
std::string RejectSummary(const std::map<int32_t, uint64_t>& rejects) {
    std::string out;
    for (const auto& [code, n] : rejects) {
        if (!out.empty()) out += ",";
        out += std::to_string(code) + ":" + std::to_string(n);
    }
    return out.empty() ? "none" : out;
}

int64_t ToMs(std::chrono::system_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               t.time_since_epoch())
        .count();
}

}  // namespace

size_t MasterService::SnapshotTombstoneCap() {
    return FLAGS_snapshot_tombstone_cap;
}

bool MasterService::AcquireSnapshotRefsLocked(
    const TenantId& tenant_id, const std::vector<std::string>& keys,
    bool require_readable, uint64_t* bytes) {
    std::shared_lock<std::shared_mutex> state_lock(master_state_mutex_);
    size_t taken = 0;
    for (; taken < keys.size(); ++taken) {
        MetadataAccessorRW accessor(this,
                                    ObjectIdentity{tenant_id, keys[taken]});
        if (!accessor.Exists() ||
            (require_readable && !HasReadableReplica(accessor.Get()))) {
            break;
        }
        {
            // A re-put of a key whose loss is not drained yet: the table
            // tracks losses by key, so refuse rather than mix instances.
            std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
            if (snapshot_lost_.count(tenant_id.MakeScopedKey(keys[taken]))) {
                break;
            }
        }
        auto& metadata = accessor.Get();
        if (bytes != nullptr) *bytes += metadata.TotalLength();
        if (metadata.snapshot_refs++ == 0) {
            snapshot_referenced_bytes_ += metadata.TotalLength();
        }
        ClearSnapshotPending(metadata, require_readable);
        ClearSnapshotReleased(metadata);
    }
    if (taken == keys.size()) return true;
    state_lock.unlock();
    UnrefSnapshotObjectsLocked(tenant_id, keys, taken);
    return false;
}

void MasterService::UnrefSnapshotObjectsLocked(
    const TenantId& tenant_id, const std::vector<std::string>& keys,
    size_t count) {
    std::shared_lock<std::shared_mutex> state_lock(master_state_mutex_);
    for (size_t i = 0; i < count; ++i) {
        MetadataAccessorRW accessor(this, ObjectIdentity{tenant_id, keys[i]});
        if (accessor.IsPublished() && --accessor.Get().snapshot_refs == 0) {
            snapshot_referenced_bytes_ -= accessor.Get().TotalLength();
        }
    }
}

uint64_t MasterService::ApplySnapshotEffectsLocked(
    const SnapshotTable::Effects& effects,
    const std::unordered_set<std::string>& lost) {
    const uint64_t freed = ReleaseSnapshotRefs(effects.released, lost, false);
    PersistSnapshotNodesLocked(effects.changed);
    return freed;
}

uint64_t MasterService::ReleaseSnapshotRefs(
    const std::vector<std::pair<TenantId, std::string>>& released,
    const std::unordered_set<std::string>& lost, bool evicting) {
    if (released.empty()) return 0;
    uint64_t freed = 0;
    std::shared_lock<std::shared_mutex> state_lock(master_state_mutex_);
    const auto now = std::chrono::system_clock::now();
    for (const auto& [tenant_id, key] : released) {
        const std::string scoped = tenant_id.MakeScopedKey(key);
        // A lost key may hold an unrelated new object by now.
        if (lost.count(scoped) > 0) continue;
        MetadataAccessorRW accessor(this, ObjectIdentity{tenant_id, key});
        if (evicting) {
            std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
            if (snapshot_release_void_.count(scoped) > 0) continue;
        }
        if (!accessor.IsPublished() || accessor.Get().snapshot_refs == 0) {
            continue;
        }
        auto& metadata = accessor.Get();
        if (--metadata.snapshot_refs > 0) continue;
        snapshot_referenced_bytes_ -= metadata.TotalLength();
        freed += metadata.TotalLength();
        // An object still leased or pinned is left to ordinary eviction.
        if (metadata.IsHardPinned()) continue;
        // Not removable yet, or (HA) removed once the REMOVE is durable:
        // the bytes stay in use until the object is erased.
        if (!CheckRemovable(metadata, accessor.GetState(), false, now) ||
            (enable_ha_ && enable_oplog_ &&
             MarkRemovedAndPersist(tenant_id, key, metadata))) {
            if (!metadata.snapshot_released) {
                metadata.snapshot_released = true;
                snapshot_released_bytes_ += metadata.TotalLength();
            }
            continue;
        }
        if (!enable_ha_ || !enable_oplog_) accessor.Erase();
    }
    return freed;
}

void MasterService::PersistSnapshotNodesLocked(
    const std::vector<std::string>& ids) {
    if (!enable_oplog_ || !ordered_oplog_writer_) return;
    for (const auto& id : Unique(ids)) {
        auto record = snapshot_table_.RecordOf(id);
        std::string payload;
        if (record) struct_pack::serialize_to(payload, *record);
        auto appended = AppendOpLogVisibleBeforeDurable(
            record ? OpType::SNAPSHOT_NODE_UPSERT : OpType::SNAPSHOT_NODE_ERASE,
            std::string(TenantId::kDefaultValue), id, payload);
        LOG_IF(WARNING, !appended)
            << "[SNAPSHOT] oplog append failed, id=" << id;
    }
}

void MasterService::NoteSnapshotObjectErased(const TenantId& tenant_id,
                                             const std::string& key,
                                             ObjectMetadata& metadata) {
    ClearSnapshotPending(metadata);
    ClearSnapshotReleased(metadata);
    if (metadata.snapshot_refs == 0) return;
    // Lost underneath (segment or client loss): the table drops what
    // depended on it at its next mutation or eviction round.
    snapshot_referenced_bytes_ -= metadata.TotalLength();
    std::lock_guard<std::mutex> lock(snapshot_lost_mutex_);
    std::string scoped = tenant_id.MakeScopedKey(key);
    // An eviction batch's pending releases were on this (gone) object.
    if (snapshot_releasing_.count(scoped) > 0) {
        snapshot_release_void_.insert(scoped);
    }
    snapshot_lost_.insert(std::move(scoped));
}

void MasterService::DrainLostSnapshotObjectsLocked() {
    std::unordered_set<std::string> lost;
    {
        std::lock_guard<std::mutex> lock(snapshot_lost_mutex_);
        lost.swap(snapshot_lost_);
    }
    if (lost.empty()) return;
    SnapshotTable::Effects effects;
    snapshot_table_.ObjectsLost(lost, &effects);
    ApplySnapshotEffectsLocked(effects, lost);
    LOG(WARNING) << "[SNAPSHOT] referenced objects lost=" << lost.size()
                 << " nodes_changed=" << effects.changed.size();
}

bool MasterService::SnapshotObjectReadable(const TenantId& tenant_id,
                                           const std::string& key) {
    std::shared_lock<std::shared_mutex> state_lock(master_state_mutex_);
    MetadataAccessorRW accessor(this, ObjectIdentity{tenant_id, key},
                                MetadataAccessorRW::AsIs{});
    return accessor.Exists() && HasReadableReplica(accessor.Get());
}

tl::expected<void, ErrorCode> MasterService::SnapshotCommit(
    SnapshotCommitRequest request, const TenantId& tenant_id) {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    ++snapshot_commit_rpcs_;
    auto result = SnapshotCommitLocked(std::move(request),
                                       ResolveRequestTenantId(tenant_id));
    if (!result) ++snapshot_commit_rejects_[toInt(result.error())];
    return result;
}

std::vector<ErrorCode> MasterService::SnapshotCommitBatch(
    std::vector<SnapshotCommitRequest> requests, const TenantId& tenant_id) {
    const TenantId& tenant = ResolveRequestTenantId(tenant_id);
    std::vector<ErrorCode> results;
    const auto hold = std::chrono::microseconds(FLAGS_snapshot_evict_hold_us);
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    ++snapshot_commit_rpcs_;
    auto start = std::chrono::steady_clock::now();
    for (auto& request : requests) {
        // Let matches in between commits, as eviction does.
        if (std::chrono::steady_clock::now() - start >= hold) {
            lock.unlock();
            lock.lock();
            DrainLostSnapshotObjectsLocked();
            start = std::chrono::steady_clock::now();
        }
        auto result = SnapshotCommitLocked(std::move(request), tenant);
        if (!result) ++snapshot_commit_rejects_[toInt(result.error())];
        results.push_back(result ? ErrorCode::OK : result.error());
    }
    return results;
}

tl::expected<void, ErrorCode> MasterService::SnapshotCommitLocked(
    SnapshotCommitRequest request, const TenantId& tenant) {
    const std::string& id = request.id;
    if (id.empty() || id == request.parent) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    request.keys = Unique(std::move(request.keys));
    request.state_keys = Unique(std::move(request.state_keys));
    request.aliases = Unique(std::move(request.aliases));
    std::erase(request.aliases, id);
    // Every node must fit one OpLog entry to be replicable.
    auto fits = [](const SnapshotNodeRecord& record) {
        return record.id.size() <= kMaxOpLogObjectKeySize &&
               struct_pack::get_needed_size(record).size() <=
                   kMaxOpLogPayloadSize;
    };
    if (const auto* node = snapshot_table_.Find(id)) {
        if (node->tenant_id != tenant) {
            return tl::make_unexpected(ErrorCode::OBJECT_ALREADY_EXISTS);
        }
        if (node->has_state) {
            snapshot_table_.Touch(id);
            return {};
        }
        auto record = *snapshot_table_.RecordOf(id);
        record.state_keys = request.state_keys;
        if (!fits(record))
            return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
        uint64_t state_bytes = 0;
        if (!AcquireSnapshotRefsLocked(tenant, request.state_keys, true,
                                       &state_bytes)) {
            return tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
        }
        snapshot_table_.AttachState(id, request.state_keys, state_bytes);
        ++snapshot_nodes_committed_;
        PersistSnapshotNodesLocked({id});
        return {};
    }
    if (!request.parent.empty()) {
        // A kv_prefix parent may be named by an alias of its node.
        const std::string* parent_id = nullptr;
        if (snapshot_table_.Resolve(request.parent, &parent_id) == nullptr) {
            return tl::make_unexpected(ErrorCode::SNAPSHOT_PARENT_NOT_FOUND);
        }
        request.parent = *parent_id;
        if (request.parent == id) {
            return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
        }
    }
    if (!fits({.id = id,
               .tenant_id = std::string(tenant.value()),
               .parent = request.parent,
               .keys = request.keys,
               .state_keys = request.state_keys,
               .has_state = true,
               .aliases = request.aliases,
               .position = request.position})) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    if (!AcquireSnapshotRefsLocked(tenant, request.keys, true)) {
        return tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
    }
    uint64_t state_bytes = 0;
    if (!AcquireSnapshotRefsLocked(tenant, request.state_keys, true,
                                   &state_bytes)) {
        UnrefSnapshotObjectsLocked(tenant, request.keys, request.keys.size());
        return tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
    }
    snapshot_table_.Insert(request, tenant, state_bytes);
    ++snapshot_nodes_committed_;
    PersistSnapshotNodesLocked({id});
    return {};
}

tl::expected<bool, ErrorCode> MasterService::SnapshotRegister(
    const SnapshotNamespaceSpec& spec) {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    auto changed = snapshot_table_.Register(spec);
    if (!changed || !*changed) {
        LOG_IF(WARNING, !changed)
            << "[SNAPSHOT] register rejected model_key=" << spec.model_key
            << " ns=" << spec.ns << " error=" << toString(changed.error());
        return changed;
    }
    const auto& stored = *snapshot_table_.Registered(spec.model_key, spec.ns);
    LOG(INFO) << "[SNAPSHOT] registered model_key=" << spec.model_key
              << " ns=" << spec.ns << " granularity=" << spec.granularity
              << " resume=" << spec.resume;
    RefreshSnapshotKeyPrefixesLocked();
    if (enable_oplog_ && ordered_oplog_writer_) {
        std::string payload;
        struct_pack::serialize_to(payload, stored);
        auto appended = AppendOpLogVisibleBeforeDurable(
            OpType::SNAPSHOT_NAMESPACE_REGISTER,
            std::string(TenantId::kDefaultValue), spec.ns, payload);
        LOG_IF(WARNING, !appended)
            << "[SNAPSHOT] oplog append failed, ns=" << spec.ns;
    }
    return changed;
}

SnapshotMatchResponse MasterService::SnapshotMatch(
    const SnapshotMatchRequest& request) {
    ScopedVLogTimer timer(1, "SnapshotMatch");
    auto readable = [this](const TenantId& tenant_id, const std::string& key) {
        return SnapshotObjectReadable(tenant_id, key);
    };
    SnapshotMatchResponse response;
    if (!request.touch) {
        std::shared_lock<std::shared_mutex> lock(snapshot_mutex_);
        response = snapshot_table_.Match(request, readable);
    } else {
        // Engine path: the hit is leased for the load like a key found by
        // batch_is_exist; its ancestors' KV is pinned by refcounts.
        std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
        response = snapshot_table_.Match(request, readable);
        const std::string* node_id = nullptr;
        if (response.m_tokens > 0 &&
            snapshot_table_.Resolve(response.snapshot_id, &node_id) &&
            snapshot_table_.Lease(*node_id,
                                  SteadyMs() + default_kv_lease_ttl_)) {
            PersistSnapshotNodesLocked({*node_id});
        }
    }
    timer.LogResponse("error=", response.error,
                      ", m_tokens=", response.m_tokens);
    return response;
}

SnapshotTableImage MasterService::ExportSnapshotTable() {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    return snapshot_table_.Export();
}

SnapshotCheckReport MasterService::CheckSnapshotTable() {
    std::lock_guard<std::mutex> evict_lock(snapshot_evict_mutex_);
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    const SnapshotTableImage image = snapshot_table_.Export();
    SnapshotCheckReport report;
    report.nodes = image.nodes.size();
    report.nodes_with_state = snapshot_table_.NodesWithState();
    report.tombstones = snapshot_table_.Tombstones();
    // Tenant-scoped key -> listings.
    std::unordered_map<std::string, uint32_t> listed;
    std::unordered_set<std::string> ids;
    for (const auto& record : image.nodes) ids.insert(record.id);
    for (const auto& record : image.nodes) {
        if (!record.parent.empty() && ids.count(record.parent) == 0) {
            ++report.orphan_nodes;
        }
        const TenantId tenant(record.tenant_id);
        for (const auto& key : record.keys) {
            ++listed[tenant.MakeScopedKey(key)];
        }
        if (record.has_state) {
            for (const auto& key : record.state_keys) {
                ++listed[tenant.MakeScopedKey(key)];
            }
        }
    }
    report.referenced_objects = listed.size();
    report.referenced_bytes_counter = snapshot_referenced_bytes_;
    report.pending_bytes_counter = snapshot_pending_bytes_;
    report.released_bytes_counter = snapshot_released_bytes_;
    const auto now = std::chrono::system_clock::now();
    size_t found = 0;
    std::shared_lock<std::shared_mutex> state_lock(master_state_mutex_);
    namespaces_.Visit([&](const TenantId& tenant_id, metadata::Namespace& ns) {
        for (auto object : ns.objects.ReadCursor()) {
            const auto& metadata = object.metadata();
            ++report.objects;
            const std::string scoped = tenant_id.MakeScopedKey(
                metadata.user_key.empty() ? object.key() : metadata.user_key);
            auto it = listed.find(scoped);
            if (it == listed.end()) {
                if (metadata.snapshot_refs > 0) ++report.leaked_refs;
            } else {
                ++found;
                if (metadata.snapshot_refs != it->second) {
                    ++report.refcount_mismatches;
                }
                if (!HasReadableReplica(metadata)) {
                    ++report.unreadable_objects;
                }
                report.referenced_bytes += metadata.TotalLength();
            }
            if (metadata.snapshot_released) {
                ++report.released_objects;
                report.released_bytes += metadata.TotalLength();
            }
            if (metadata.snapshot_pending_since_ms != 0) {
                ++report.pending_objects;
                report.pending_bytes += metadata.TotalLength();
                if (!SnapshotPendingProtects(metadata, now)) {
                    ++report.stale_pending_objects;
                }
            }
        }
    });
    report.missing_objects = listed.size() - found;
    return report;
}

void MasterService::RestoreSnapshotTable(const SnapshotTableImage& image) {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    {
        std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
        snapshot_lost_.clear();
    }
    // Validate and pin each node's objects in one step per key lock, so a
    // concurrent eviction pass cannot take a validated object.
    SnapshotTable::Effects effects;
    auto dropped = snapshot_table_.Import(
        image,
        [this](const TenantId& tenant_id,
               const std::vector<std::string>& keys) {
            return AcquireSnapshotRefsLocked(tenant_id, keys, false);
        },
        &effects);
    ApplySnapshotEffectsLocked(effects);
    PersistSnapshotNodesLocked(dropped);  // so this master's standbys agree
    RefreshSnapshotKeyPrefixesLocked();
    LOG(INFO) << "[SNAPSHOT] restored nodes=" << snapshot_table_.Size()
              << " from_image=" << image.nodes.size()
              << " dropped_or_demoted=" << dropped.size()
              << " freed=" << effects.changed.size();
}

void MasterService::RefreshSnapshotKeyPrefixesLocked() {
    std::unique_lock<std::shared_mutex> lock(snapshot_prefix_mutex_);
    snapshot_key_prefixes_.clear();
    for (const auto& spec : snapshot_table_.Registry()) {
        snapshot_key_prefixes_.insert(snapshot_key_prefixes_.end(),
                                      spec.key_prefixes.begin(),
                                      spec.key_prefixes.end());
    }
}

void MasterService::MarkSnapshotPending(ObjectMetadata& metadata,
                                        const std::string& key) {
    if (metadata.snapshot_refs > 0) return;
    {
        std::shared_lock<std::shared_mutex> lock(snapshot_prefix_mutex_);
        if (std::none_of(snapshot_key_prefixes_.begin(),
                         snapshot_key_prefixes_.end(),
                         [&](const auto& p) { return key.starts_with(p); })) {
            return;
        }
    }
    if (metadata.snapshot_pending_since_ms == 0) {
        snapshot_pending_bytes_ += metadata.TotalLength();
    }
    metadata.snapshot_pending_since_ms =
        std::max<int64_t>(1, ToMs(std::chrono::system_clock::now()));
}

void MasterService::ClearSnapshotPending(ObjectMetadata& metadata,
                                         bool committed) {
    if (metadata.snapshot_pending_since_ms == 0) return;
    const uint64_t age = std::max<int64_t>(
        0, ToMs(std::chrono::system_clock::now()) -
               metadata.snapshot_pending_since_ms);
    if (committed) {
        snapshot_pending_age_ms_.Add(age);
        snapshot_pending_age_ms_window_.Add(age);
    }
    if (age >= FLAGS_snapshot_pending_timeout_ms) {
        ++snapshot_pending_expired_objects_;
        snapshot_pending_expired_bytes_ += metadata.TotalLength();
        if (committed) ++snapshot_late_commits_;
    }
    metadata.snapshot_pending_since_ms = 0;
    snapshot_pending_bytes_ -= metadata.TotalLength();
}

void MasterService::ClearSnapshotReleased(ObjectMetadata& metadata) {
    if (!metadata.snapshot_released) return;
    metadata.snapshot_released = false;
    snapshot_released_bytes_ -= metadata.TotalLength();
}

bool MasterService::SnapshotPendingProtects(
    const ObjectMetadata& metadata,
    std::chrono::system_clock::time_point now) const {
    return metadata.snapshot_pending_since_ms != 0 &&
           ToMs(now) - metadata.snapshot_pending_since_ms <
               static_cast<int64_t>(FLAGS_snapshot_pending_timeout_ms);
}

void MasterService::MaybeLogSnapshotStats() {
    const int64_t now_ms = SteadyMs();
    int64_t last = snapshot_stats_logged_ms_;
    if (now_ms - last < 10000 ||
        !snapshot_stats_logged_ms_.compare_exchange_strong(last, now_ms)) {
        return;
    }
    std::shared_lock<std::shared_mutex> lock(snapshot_mutex_);
    if (snapshot_table_.Registry().empty()) return;
    const auto& s = snapshot_table_.Stats();
    LOG(INFO) << "[SNAPSHOT-STATS] commit_rpcs=" << snapshot_commit_rpcs_
              << " nodes_committed=" << snapshot_nodes_committed_
              << " nodes=" << snapshot_table_.Size()
              << " nodes_with_state=" << snapshot_table_.NodesWithState()
              << " states_dropped=" << s.dropped
              << " states_dropped_never_read=" << s.dropped_never_read
              << " state_bytes_dropped=" << s.bytes_dropped
              << " state_byte_seconds_total=" << s.byte_seconds
              << " state_byte_seconds_never_read=" << s.byte_seconds_never_read
              << " waste_ratio="
              << (s.byte_seconds > 0
                      ? s.byte_seconds_never_read / s.byte_seconds
                      : 0.0)
              << " pending_age_ms_10s="
              << PendingAgeSummary(snapshot_pending_age_ms_window_)
              << " pending_age_ms_all="
              << PendingAgeSummary(snapshot_pending_age_ms_)
              << " pending_expired_objects="
              << snapshot_pending_expired_objects_
              << " pending_expired_bytes=" << snapshot_pending_expired_bytes_
              << " late_commits=" << snapshot_late_commits_
              << " commit_rejects=" << RejectSummary(snapshot_commit_rejects_);
    snapshot_pending_age_ms_window_.Reset();
}

uint64_t MasterService::SnapshotLruEvict(bool allocation_pressure,
                                         uint64_t object_released_bytes) {
    MaybeLogSnapshotStats();
    const StorageUsage usage = segment_manager_.GetMemoryUsage();
    const double capacity = static_cast<double>(usage.capacity_bytes);
    const double referenced = static_cast<double>(snapshot_referenced_bytes_);
    // Released by earlier rounds but still in use (leased, awaiting their
    // segment after a promotion, or an HA REMOVE not durable yet): they go
    // without the table's help, so they are not wanted from it again.
    const double released = static_cast<double>(snapshot_released_bytes_);
    const double target =
        std::max(0.0, eviction_high_watermark_ratio_ - eviction_ratio_) *
        capacity;
    // Usage is read after this round's object eviction. While that still
    // releases something, snapshots (and their pending puts) only come down
    // to the target themselves; otherwise they cover the whole excess.
    double wanted = 0.0;
    if (capacity > 0 && usage.used_ratio() > eviction_high_watermark_ratio_) {
        const double excess =
            static_cast<double>(usage.used_bytes) - target - released;
        wanted = object_released_bytes == 0
                     ? excess
                     : std::min(excess,
                                referenced + snapshot_pending_bytes_ - target);
    }
    if (allocation_pressure) {
        wanted =
            std::max(wanted, std::max(eviction_ratio_ * capacity, 1.0) -
                                 static_cast<double>(object_released_bytes) -
                                 released);
    }
    wanted = std::min(wanted, referenced);

    std::lock_guard<std::mutex> evict_lock(snapshot_evict_mutex_);
    bool lost_pending;
    {
        std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
        lost_pending = !snapshot_lost_.empty();
    }
    if (lost_pending && wanted <= 0) {
        std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
        DrainLostSnapshotObjectsLocked();
    }
    const auto hold = std::chrono::microseconds(FLAGS_snapshot_evict_hold_us);
    double freed = 0;
    size_t leaves = 0, interior = 0, victims = 0, batch = 1;
    bool freeing = false;
    while (freed < wanted || freeing) {
        SnapshotTable::Effects effects;
        size_t taken = 0;
        {
            std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
            const auto start = std::chrono::steady_clock::now();
            DrainLostSnapshotObjectsLocked();
            const int64_t now_ms = SteadyMs();
            // Victims, and the nodes their eviction frees, a step at a time
            // until the hold budget is spent (at least one step).
            for (bool first = true;
                 first || std::chrono::steady_clock::now() - start < hold;
                 first = false) {
                if (snapshot_table_.FreeSome(kSnapshotFreeStep, &effects)) {
                    continue;
                }
                if (freed >= wanted || taken >= batch) break;
                const std::string* victim = snapshot_table_.LruVictim(now_ms);
                if (victim == nullptr) break;  // none, or all leased
                const std::string id = *victim;
                ++(snapshot_table_.Find(id)->children.empty() ? leaves
                                                              : interior);
                snapshot_table_.EvictState(id, &effects);
                ++taken;
            }
            freeing = snapshot_table_.Freeing();
            PersistSnapshotNodesLocked(effects.changed);
            std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
            for (const auto& [tenant_id, key] : effects.released) {
                snapshot_releasing_.insert(tenant_id.MakeScopedKey(key));
            }
        }
        // Object releases wait on key locks that ordinary eviction holds:
        // without the snapshot lock, so matches never wait for them.
        freed += ReleaseSnapshotRefs(effects.released, {}, true);
        {
            std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
            snapshot_releasing_.clear();
            snapshot_release_void_.clear();
        }
        if (taken == 0 && !freeing && effects.changed.empty()) break;
        victims += taken;
        // Size the next chunk by the bytes a victim has released so far.
        const double rest = std::max(0.0, wanted - freed);
        batch = freed > 0 ? std::clamp<size_t>(
                                static_cast<size_t>(rest * victims / freed) + 1,
                                1, size_t{1} << 16)
                          : std::min(batch * 2, size_t{1} << 16);
        if (freed < wanted || freeing) {
            std::this_thread::sleep_for(kSnapshotEvictYield);
        }
    }
    if (leaves + interior > 0) {
        std::shared_lock<std::shared_mutex> lock(snapshot_mutex_);
        LOG(INFO) << "[SNAPSHOT-EVICT] leaves=" << leaves
                  << " interior=" << interior << " freed_bytes=" << freed
                  << " wanted=" << wanted << " nodes=" << snapshot_table_.Size()
                  << " nodes_with_state=" << snapshot_table_.NodesWithState()
                  << " pending_bytes=" << snapshot_pending_bytes_;
    }
    return static_cast<uint64_t>(freed);
}

}  // namespace mooncake
