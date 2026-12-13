// MasterService's snapshot tree: see snapshot_table.h.

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <cmath>
#include <thread>
#include <ylt/struct_pack.hpp>

#include "common/scoped_vlog_timer.h"
#include "master_service.h"

DEFINE_uint64(snapshot_pending_timeout_ms, 10000,
              "An object put under a registered snapshot key prefix is kept "
              "from memory eviction until a snapshot commit references it, "
              "or this long after its PutEnd. Must stay well above the "
              "engine's put-to-commit time.");
DEFINE_uint64(snapshot_tombstone_cap, 1000000,
              "Freed snapshot ids (id -> parent) kept for match hint walks; "
              "the oldest go first; 0: none. Each holds its id twice and "
              "its parent id, and the first registration reserves this "
              "many hash buckets.");
DEFINE_uint64(snapshot_evict_hold_us, 500,
              "Snapshot LRU eviction, lost-object drains and batch commits "
              "release the snapshot lock after about this long (at least one "
              "node), so matches wait at most that.");
DEFINE_string(snapshot_state_touch, "node",
              "How a use (engine match, commit) refreshes the states on the "
              "used node's chain: chain (every state on the chain, the node "
              "newest; an engine match moves them under the exclusive "
              "lock), deferred (the same victims and order; an engine match "
              "queues the states under the shared lock and the next "
              "mutation applies them), node (the used node alone).");
DEFINE_validator(snapshot_state_touch, [](const char*,
                                          const std::string& value) {
    return value == "chain" || value == "deferred" || value == "node";
});
DEFINE_string(snapshot_rank_mode, "read_deadline",
              "The order snapshot LRU eviction takes victims in, by the rank "
              "a use gives the nodes --snapshot_state_touch says: "
              "read_deadline (a commit ranks at its time; an engine match, or "
              "a re-commit of a node with state for that node alone, at its "
              "time + --default_kv_lease_ttl, so a fresh unread commit is "
              "evicted before a prefix read within the last lease ttl, as "
              "the KV lease index does) or clock (the latest use goes last, "
              "commit or match alike).");
DEFINE_validator(snapshot_rank_mode, [](const char*, const std::string& value) {
    return value == "read_deadline" || value == "clock";
});

namespace mooncake {

namespace {

constexpr auto kSnapshotEvictYield = std::chrono::microseconds(50);
// FreeSome and ObjectsLostSome budget per time check.
constexpr size_t kSnapshotFreeStep = 64;
// An eviction round drains lost objects for at most this long, so object
// eviction and the rest of the round still run during a long drain.
constexpr auto kSnapshotDrainSlice = std::chrono::milliseconds(100);
// TouchDeferred queue slots, one per state touched. Applying a full queue
// takes about half the default --snapshot_evict_hold_us; a match that finds
// it full touches under the exclusive lock.
constexpr size_t kSnapshotDeferredTouches = 4096;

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

int64_t ToMs(std::chrono::system_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               t.time_since_epoch())
        .count();
}

}  // namespace

size_t MasterService::SnapshotTombstoneCap() {
    return FLAGS_snapshot_tombstone_cap;
}

MasterService::SnapshotStateTouch MasterService::SnapshotStateTouchFlag() {
    return FLAGS_snapshot_state_touch == "deferred"
               ? SnapshotStateTouch::kDeferred
           : FLAGS_snapshot_state_touch == "node" ? SnapshotStateTouch::kNode
                                                  : SnapshotStateTouch::kChain;
}

size_t MasterService::SnapshotDeferredTouches() const {
    return snapshot_state_touch_ == SnapshotStateTouch::kDeferred
               ? kSnapshotDeferredTouches
               : 0;
}

SnapshotTable::RankMode MasterService::SnapshotRankModeFlag() {
    return FLAGS_snapshot_rank_mode == "clock"
               ? SnapshotTable::RankMode::kClock
               : SnapshotTable::RankMode::kReadDeadline;
}

void MasterService::TouchSnapshotLocked(const std::string& id, bool read) {
    if (snapshot_state_touch_ == SnapshotStateTouch::kNode) {
        snapshot_table_.TouchNode(id, read);
    } else {
        snapshot_table_.Touch(id, read);
    }
}

bool MasterService::TouchSnapshotShared(const std::string& id) const {
    switch (snapshot_state_touch_) {
        case SnapshotStateTouch::kChain:
            return snapshot_table_.TouchShared(id);
        case SnapshotStateTouch::kDeferred:
            return snapshot_table_.TouchDeferred(id);
        case SnapshotStateTouch::kNode:
            return snapshot_table_.TouchShared(id, /*node_only=*/true);
    }
    return false;
}

bool MasterService::AcquireSnapshotRefsLocked(
    const TenantId& tenant_id, const std::vector<std::string>& keys,
    bool require_readable) {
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
            const std::string scoped = tenant_id.MakeScopedKey(keys[taken]);
            if (snapshot_lost_.count(scoped) ||
                snapshot_draining_.count(scoped)) {
                break;
            }
        }
        auto& metadata = accessor.Get();
        if (metadata.snapshot_refs++ == 0) {
            snapshot_referenced_bytes_ += metadata.TotalLength();
        }
    }
    if (taken == keys.size()) {
        // Only now: a failed commit leaves its keys pending (or released),
        // so a retry still finds them.
        for (const auto& key : keys) {
            MetadataAccessorRW accessor(this, ObjectIdentity{tenant_id, key});
            ClearSnapshotPending(accessor.Get());
            ClearSnapshotReleased(accessor.Get());
        }
        return true;
    }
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
        if (accessor.IsPublished() && accessor.Get().snapshot_refs > 0 &&
            --accessor.Get().snapshot_refs == 0) {
            snapshot_referenced_bytes_ -= accessor.Get().TotalLength();
        }
    }
}

uint64_t MasterService::ApplySnapshotEffectsLocked(
    const SnapshotTable::Effects& effects,
    const std::unordered_set<std::string>& lost) {
    // Nodes before their objects, as eviction does: a standby never keeps a
    // node whose objects are gone.
    PersistSnapshotNodesLocked(effects.changed);
    return ReleaseSnapshotRefs(effects.released, lost, false);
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
    // A commit in flight pinned it: that commit must not reference it.
    auto [pin, end] = snapshot_pins_.equal_range(scoped);
    for (; pin != end; ++pin) pin->second->lost.insert(scoped);
    snapshot_lost_.insert(std::move(scoped));
}

void MasterService::BeginSnapshotReleasesLocked(
    const std::vector<std::pair<TenantId, std::string>>& released) {
    std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
    for (const auto& [tenant_id, key] : released) {
        std::string scoped = tenant_id.MakeScopedKey(key);
        // Erased since this hold's drain, or its drain is not done: the key
        // may hold a new object.
        if (snapshot_lost_.count(scoped) > 0 ||
            snapshot_draining_.count(scoped) > 0) {
            snapshot_release_void_.insert(scoped);
        }
        snapshot_releasing_.insert(std::move(scoped));
    }
}

bool MasterService::DrainLostSnapshotObjectsLocked(bool all) {
    for (size_t n = 0; n < kSnapshotFreeStep && !snapshot_drained_.empty();
         ++n) {
        auto& drained = snapshot_drained_.back();
        if (drained.empty()) {
            snapshot_drained_.pop_back();
        } else {
            drained.erase(drained.begin());
        }
    }
    const auto start = std::chrono::steady_clock::now();
    if (snapshot_draining_.empty()) {
        std::lock_guard<std::mutex> lock(snapshot_lost_mutex_);
        snapshot_draining_.swap(snapshot_lost_);
        if (snapshot_draining_.empty()) return false;
        snapshot_drain_start_ = start;
    }
    ++snapshot_drain_holds_;
    const auto hold = std::chrono::microseconds(FLAGS_snapshot_evict_hold_us);
    bool more;
    do {
        SnapshotTable::Effects effects;
        more = snapshot_table_.ObjectsLostSome(
            snapshot_draining_, all ? SIZE_MAX : kSnapshotFreeStep, &effects);
        ApplySnapshotEffectsLocked(effects, snapshot_draining_);
        snapshot_drain_changed_ += effects.changed.size();
    } while (more && (all || std::chrono::steady_clock::now() - start < hold));
    if (more) return true;
    LOG(WARNING) << "[SNAPSHOT] referenced objects lost="
                 << snapshot_draining_.size()
                 << " nodes_changed=" << snapshot_drain_changed_
                 << " holds=" << snapshot_drain_holds_ << " ms="
                 << std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() -
                        snapshot_drain_start_)
                        .count();
    snapshot_drain_changed_ = snapshot_drain_holds_ = 0;
    {
        std::lock_guard<std::mutex> lock(snapshot_lost_mutex_);
        snapshot_drained_.push_back(std::move(snapshot_draining_));
        snapshot_draining_.clear();
    }
    // All: also the losses noted while this drain was in progress.
    return all && DrainLostSnapshotObjectsLocked(true);
}

bool MasterService::SnapshotObjectReadable(const TenantId& tenant_id,
                                           const std::string& key) {
    std::shared_lock<std::shared_mutex> state_lock(master_state_mutex_);
    MetadataAccessorRW accessor(this, ObjectIdentity{tenant_id, key},
                                MetadataAccessorRW::AsIs{});
    return accessor.Exists() && HasReadableReplica(accessor.Get());
}

std::vector<ErrorCode> MasterService::SnapshotCommitBatch(
    std::vector<SnapshotCommitRequest> requests, const TenantId& tenant_id) {
    const TenantId& tenant = ResolveRequestTenantId(tenant_id);
    std::vector<SnapshotCommitPin> pins(requests.size());
    try {
        PinSnapshotCommits(requests, tenant, pins);
        return CommitPinnedSnapshots(requests, tenant, pins);
    } catch (...) {
        // snapshot_pins_ points into `pins`: a pin left registered would be
        // written to after `pins` is gone, so failing here terminates.
        [&]() noexcept { SettleSnapshotCommitPins(requests, tenant, pins); }();
        throw;
    }
}

void MasterService::PinSnapshotCommits(
    std::vector<SnapshotCommitRequest>& requests, const TenantId& tenant,
    std::vector<SnapshotCommitPin>& pins) {
    for (size_t i = 0; i < requests.size(); ++i) {
        auto& request = requests[i];
        auto& pin = pins[i];
        request.keys = Unique(std::move(request.keys));
        request.state_keys = Unique(std::move(request.state_keys));
        request.aliases = Unique(std::move(request.aliases));
        std::erase(request.aliases, request.id);
        if (request.id.empty() || request.id == request.parent) continue;
        // Both lists: only the table says which one the commit needs.
        std::shared_lock<std::shared_mutex> state_lock(master_state_mutex_);
        PinSnapshotObjects(tenant, request.keys, pin, pin.keys, pin.keys_bytes);
        pin.keys_ok = pin.keys == request.keys.size();
        PinSnapshotObjects(tenant, request.state_keys, pin, pin.state_keys,
                           pin.state_bytes);
        pin.state_ok = pin.state_keys == request.state_keys.size();
    }
}

void MasterService::PinSnapshotObjects(const TenantId& tenant_id,
                                       const std::vector<std::string>& keys,
                                       SnapshotCommitPin& pin, size_t& pinned,
                                       uint64_t& bytes) {
    for (; pinned < keys.size(); ++pinned) {
        if (snapshot_commit_fault_hook_) snapshot_commit_fault_hook_();
        MetadataAccessorRW accessor(this,
                                    ObjectIdentity{tenant_id, keys[pinned]});
        if (!accessor.Exists() || !HasReadableReplica(accessor.Get())) break;
        std::string scoped = tenant_id.MakeScopedKey(keys[pinned]);
        {
            // A re-put of a key whose loss is not drained yet: the table
            // tracks losses by key, so refuse rather than mix instances.
            // Registered under the key lock, so an erase marks the pin
            // exactly when it erases the pinned object.
            std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
            if (snapshot_lost_.count(scoped) ||
                snapshot_draining_.count(scoped)) {
                pin.lost_pending = true;
                break;
            }
            snapshot_pins_.emplace(std::move(scoped), &pin);
        }
        auto& metadata = accessor.Get();
        if (metadata.snapshot_refs++ == 0) {
            snapshot_referenced_bytes_ += metadata.TotalLength();
            snapshot_pinned_bytes_ += metadata.TotalLength();
            bytes += metadata.TotalLength();
        }
    }
}

std::vector<ErrorCode> MasterService::CommitPinnedSnapshots(
    std::vector<SnapshotCommitRequest>& requests, const TenantId& tenant,
    std::vector<SnapshotCommitPin>& pins) {
    std::vector<ErrorCode> results;
    results.reserve(requests.size());
    {
        const auto hold =
            std::chrono::microseconds(FLAGS_snapshot_evict_hold_us);
        std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
        DrainLostSnapshotObjectsLocked();
        auto start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < requests.size(); ++i) {
            // Let matches in between commits, as eviction does.
            if (std::chrono::steady_clock::now() - start >= hold) {
                lock.unlock();
                lock.lock();
                DrainLostSnapshotObjectsLocked();
                start = std::chrono::steady_clock::now();
            }
            auto result = SnapshotCommitLocked(requests[i], tenant, pins[i]);
            results.push_back(result ? ErrorCode::OK : result.error());
        }
    }
    SettleSnapshotCommitPins(requests, tenant, pins);
    return results;
}

bool MasterService::TakeSnapshotPinsLocked(const TenantId& tenant,
                                           const SnapshotCommitRequest& request,
                                           SnapshotCommitPin& pin,
                                           bool with_keys) {
    if (!pin.state_ok || (with_keys && !pin.keys_ok)) {
        // A loss drained by now: reference the lists under the lock (a key
        // still draining is refused). The pins, not taken, are dropped
        // after it.
        if (!pin.lost_pending) return false;
        if (with_keys &&
            !AcquireSnapshotRefsLocked(tenant, request.keys, true)) {
            return false;
        }
        if (!AcquireSnapshotRefsLocked(tenant, request.state_keys, true)) {
            if (with_keys) {
                UnrefSnapshotObjectsLocked(tenant, request.keys,
                                           request.keys.size());
            }
            return false;
        }
        return true;
    }
    std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
    // Erased after this point, an object is in snapshot_lost_ until a later
    // hold drains it and drops the node.
    auto lost = [&](const std::vector<std::string>& keys) {
        return std::any_of(keys.begin(), keys.end(), [&](const auto& key) {
            return pin.lost.count(tenant.MakeScopedKey(key)) > 0;
        });
    };
    if (!pin.lost.empty() &&
        (lost(request.state_keys) || (with_keys && lost(request.keys)))) {
        return false;
    }
    return true;
}

tl::expected<void, ErrorCode> MasterService::SnapshotCommitLocked(
    SnapshotCommitRequest& request, const TenantId& tenant,
    SnapshotCommitPin& pin) {
    const std::string& id = request.id;
    if (id.empty() || id == request.parent) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    if (snapshot_table_.NamespaceOf(id) == nullptr) {
        return tl::make_unexpected(ErrorCode::SNAPSHOT_MODEL_NOT_REGISTERED);
    }
    if (!request.state_keys.empty() && snapshot_table_.IsKvPrefix(id)) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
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
            // A re-commit is a read of `id` alone, as a put of a key the
            // store holds leases that key; the rest of the touch is a use.
            TouchSnapshotLocked(id);
            if (snapshot_table_.rank_mode() ==
                SnapshotTable::RankMode::kReadDeadline) {
                snapshot_table_.TouchNode(id, /*read=*/true);
            }
            return {};
        }
        auto record = *snapshot_table_.RecordOf(id);
        record.state_keys = request.state_keys;
        if (!fits(record))
            return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
        if (!TakeSnapshotPinsLocked(tenant, request, pin, false)) {
            return tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
        }
        if (snapshot_commit_fault_hook_) snapshot_commit_fault_hook_();
        snapshot_table_.AttachState(id, request.state_keys);
        pin.took_state_keys = pin.state_ok;
        if (pin.took_state_keys) {
            snapshot_pinned_bytes_ -= std::exchange(pin.state_bytes, 0);
        }
        TouchSnapshotLocked(id);
        PersistSnapshotNodesLocked({id});
        return {};
    }
    if (!request.parent.empty()) {
        // A kv_prefix parent may be named by an alias of its node. Another
        // tenant's node is not visible as a parent.
        const std::string* parent_id = nullptr;
        const auto* parent =
            snapshot_table_.Resolve(request.parent, &parent_id);
        // A doomed parent is as good as gone: nothing goes under it, so a
        // drain in progress frees no more than it found.
        if (parent == nullptr || parent->tenant_id != tenant ||
            snapshot_table_.Doomed(*parent_id)) {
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
    if (!TakeSnapshotPinsLocked(tenant, request, pin, true)) {
        return tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
    }
    if (snapshot_commit_fault_hook_) snapshot_commit_fault_hook_();
    snapshot_table_.Insert(request, tenant);
    // Not taken if the lists were referenced under the lock instead.
    pin.took_keys = pin.took_state_keys = pin.keys_ok && pin.state_ok;
    if (pin.took_keys) {
        snapshot_pinned_bytes_ -= std::exchange(pin.keys_bytes, 0) +
                                  std::exchange(pin.state_bytes, 0);
    }
    TouchSnapshotLocked(id);
    PersistSnapshotNodesLocked({id});
    return {};
}

void MasterService::SettleSnapshotCommitPins(
    const std::vector<SnapshotCommitRequest>& requests, const TenantId& tenant,
    std::vector<SnapshotCommitPin>& pins) {
    // Counts the pins down, so settling again after a throw (an allocation,
    // before the key's pin is touched) skips those settled.
    auto settle = [&](const std::vector<std::string>& keys, size_t& count,
                      uint64_t& bytes, bool taken, SnapshotCommitPin& pin) {
        for (; count > 0; --count) {
            if (snapshot_commit_fault_hook_) snapshot_commit_fault_hook_();
            const std::string& key = keys[count - 1];
            MetadataAccessorRW accessor(this, ObjectIdentity{tenant, key});
            const std::string scoped = tenant.MakeScopedKey(key);
            bool lost;
            {
                std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
                lost = pin.lost.count(scoped) > 0;
                auto [it, end] = snapshot_pins_.equal_range(scoped);
                while (it != end && it->second != &pin) ++it;
                if (it != end) snapshot_pins_.erase(it);
            }
            // An erased object took its reference with it; the key may hold
            // a new object by now.
            if (lost || !accessor.IsPublished()) continue;
            auto& metadata = accessor.Get();
            if (!taken) {
                if (metadata.snapshot_refs > 0 &&
                    --metadata.snapshot_refs == 0) {
                    snapshot_referenced_bytes_ -= metadata.TotalLength();
                }
                continue;
            }
            // Only for a commit that took them: a failed commit leaves its
            // keys pending (or released), so a retry still finds them. An
            // object with neither a reference nor a release since is a new
            // one under the key.
            if (metadata.snapshot_refs > 0 || metadata.snapshot_released) {
                ClearSnapshotPending(metadata);
            }
            if (metadata.snapshot_refs > 0) ClearSnapshotReleased(metadata);
        }
        snapshot_pinned_bytes_ -= std::exchange(bytes, 0);
    };
    std::shared_lock<std::shared_mutex> state_lock(master_state_mutex_);
    for (size_t i = 0; i < requests.size(); ++i) {
        auto& pin = pins[i];
        settle(requests[i].keys, pin.keys, pin.keys_bytes, pin.took_keys, pin);
        settle(requests[i].state_keys, pin.state_keys, pin.state_bytes,
               pin.took_state_keys, pin);
    }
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
    snapshot_registered_.store(true, std::memory_order_relaxed);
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

tl::expected<uint64_t, ErrorCode> MasterService::SnapshotClear(
    const std::string& ns, const TenantId& tenant_id) {
    if (ns.empty() || ns.find('/') != std::string::npos) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    const TenantId& tenant = ResolveRequestTenantId(tenant_id);
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked(/*all=*/true);
    SnapshotTable::Effects effects;
    const size_t cleared = snapshot_table_.Clear(ns, tenant, &effects);
    ApplySnapshotEffectsLocked(effects);
    LOG(INFO) << "[SNAPSHOT] cleared ns=" << ns << " nodes=" << cleared;
    return cleared;
}

SnapshotMatchResponse MasterService::SnapshotMatch(
    const SnapshotMatchRequest& request) {
    ScopedVLogTimer timer(1, "SnapshotMatch");
    auto readable = [this](const TenantId& tenant_id, const std::string& key) {
        return SnapshotObjectReadable(tenant_id, key);
    };
    // Under snapshot_mutex_, shared or exclusive.
    auto resume_point = [this](const std::string& id,
                               const std::string** node_id) {
        const auto* node = snapshot_table_.Resolve(id, node_id);
        return node != nullptr && (node->kv_prefix || node->has_state);
    };
    SnapshotMatchResponse response;
    int64_t until_ms = 0;
    const std::string* node_id = nullptr;
    {
        std::shared_lock<std::shared_mutex> lock(snapshot_mutex_);
        response = snapshot_table_.Match(request, readable);
        // Engine path: the hit is leased for the load like a key found by
        // batch_is_exist (its ancestors' KV is pinned by refcounts), in the
        // same shared hold as the search. LRU eviction runs under the
        // exclusive lock, so no victim is chosen between the two. A
        // kv_prefix hit without state above it (with
        // --snapshot_state_touch=deferred any hit the queue has room for;
        // with node any kv_prefix hit) is touched here too.
        if (request.touch && response.m_tokens > 0 &&
            resume_point(response.snapshot_id, &node_id)) {
            until_ms = SteadyMs() + default_kv_lease_ttl_;
            snapshot_table_.Lease(*node_id, until_ms);
            if (TouchSnapshotShared(*node_id)) until_ms = 0;
        }
    }
    if (until_ms > 0) {
        if (snapshot_match_gap_hook_) snapshot_match_gap_hook_();
        // Moving a state in the LRU list: exclusive. LRU eviction skips the
        // leased hit; a lost object, a clear or a restore may have freed or
        // replaced it since, so it is searched (and leased) again. The lease
        // runs from here: the wait for this lock may outlast the ttl.
        std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
        if (!resume_point(response.snapshot_id, &node_id)) {
            ++snapshot_match_researches_;
            response = snapshot_table_.Match(request, readable);
        }
        if (response.m_tokens > 0 &&
            resume_point(response.snapshot_id, &node_id)) {
            snapshot_table_.Lease(*node_id, SteadyMs() + default_kv_lease_ttl_);
            TouchSnapshotLocked(*node_id, /*read=*/true);
        }
    }
    timer.LogResponse("error=", response.error,
                      ", m_tokens=", response.m_tokens);
    return response;
}

SnapshotTableImage MasterService::ExportSnapshotTable() {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked(/*all=*/true);
    return snapshot_table_.Export();
}

void MasterService::RestoreSnapshotTable(const SnapshotTableImage& image) {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    if (image.nodes.empty() && image.registry.empty() &&
        !snapshot_registered_.load(std::memory_order_relaxed)) {
        return;
    }
    {
        std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
        snapshot_lost_.clear();
        snapshot_draining_.clear();
    }
    snapshot_drain_changed_ = snapshot_drain_holds_ = 0;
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
    snapshot_registered_.store(!snapshot_table_.Registry().empty(),
                               std::memory_order_relaxed);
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
    if (!snapshot_registered_.load(std::memory_order_relaxed) ||
        metadata.snapshot_refs > 0) {
        return;
    }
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

void MasterService::ClearSnapshotPending(ObjectMetadata& metadata) {
    if (metadata.snapshot_pending_since_ms == 0) return;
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

uint64_t MasterService::SnapshotLruEvict(bool allocation_pressure,
                                         uint64_t object_released_bytes) {
    if (!snapshot_registered_.load(std::memory_order_relaxed)) return 0;
    if (snapshot_evict_round_hook_) {
        snapshot_evict_round_hook_(allocation_pressure);
    }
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
        wanted = std::max(
            wanted, std::max(eviction_ratio_ * capacity, 1.0) -
                        static_cast<double>(object_released_bytes) - released);
    }
    // At most what the table holds: commits in flight pin objects before it
    // does, and a round that finds no victim still waits for the lock.
    wanted = std::min(wanted,
                      referenced - static_cast<double>(snapshot_pinned_bytes_));

    std::lock_guard<std::mutex> evict_lock(snapshot_evict_mutex_);
    bool lost_pending;
    {
        std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
        lost_pending = !snapshot_lost_.empty() || !snapshot_draining_.empty();
    }
    // In holds of about --snapshot_evict_hold_us, as eviction below, for
    // at most kSnapshotDrainSlice: later rounds go on with it.
    const auto drain_until =
        std::chrono::steady_clock::now() + kSnapshotDrainSlice;
    while (lost_pending) {
        {
            std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
            lost_pending = DrainLostSnapshotObjectsLocked();
        }
        if (!lost_pending || std::chrono::steady_clock::now() >= drain_until) {
            break;
        }
        std::this_thread::sleep_for(kSnapshotEvictYield);
    }
    const auto hold = std::chrono::microseconds(FLAGS_snapshot_evict_hold_us);
    double freed = 0;
    size_t leaves = 0, interior = 0, victims = 0, batch = 1;
    bool freeing = false;
    while (freed < wanted || freeing) {
        // The last chunk left nodes to free: their bytes are not counted
        // yet, so this chunk only frees them.
        const bool carried = freeing;
        SnapshotTable::Effects effects;
        size_t taken = 0;
        {
            std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
            const auto start = std::chrono::steady_clock::now();
            const int64_t now_ms = SteadyMs();
            // Victims, and the nodes their eviction frees, a step at a time
            // until the hold budget is spent (at least one step).
            for (bool first = true;
                 first || std::chrono::steady_clock::now() - start < hold;
                 first = false) {
                if (snapshot_table_.FreeSome(kSnapshotFreeStep, &effects)) {
                    continue;
                }
                if (freed >= wanted || taken >= batch || carried) break;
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
            BeginSnapshotReleasesLocked(effects.released);
        }
        // Object releases wait on key locks that ordinary eviction holds:
        // without the snapshot lock, so matches never wait for them.
        freed += ReleaseSnapshotRefs(effects.released, {}, true);
        {
            std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
            snapshot_releasing_.clear();
            snapshot_release_void_.clear();
        }
        if (taken == 0 && !carried && !freeing && effects.changed.empty()) {
            break;
        }
        victims += taken;
        // Size the next chunk by the bytes a victim has released so far.
        const double rest = std::max(0.0, wanted - freed);
        batch = freed > 0 ? std::clamp<size_t>(static_cast<size_t>(std::ceil(
                                                   rest * victims / freed)),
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
