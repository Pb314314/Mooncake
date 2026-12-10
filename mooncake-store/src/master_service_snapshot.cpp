// MasterService's snapshot tree page table: see snapshot_table.h and the
// Snapshot* declarations in master_service.h.

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <set>
#include <unordered_set>
#include <thread>
#include <ylt/struct_pack.hpp>

#include "master_service.h"

DEFINE_double(snapshot_lru_capacity_ratio, 0.0,
              "Snapshot LRU eviction also keeps the bytes referenced by "
              "snapshot nodes under this share of the mounted capacity; 0 "
              "(default) leaves only the memory-pressure trigger (usage past "
              "eviction_high_watermark_ratio, or a failed allocation).");

DEFINE_uint64(snapshot_evict_chunk, 32,
              "Snapshot LRU eviction drops at most this many nodes per hold "
              "of the snapshot lock, then lets waiting RPCs (matches, "
              "lookups, commits) in; 0: no count bound.");
DEFINE_uint64(snapshot_pending_timeout_ms, 30000,
              "An object written under a registered snapshot key prefix is "
              "kept from memory eviction until a snapshot commit references "
              "it, or this long after its PutEnd (then it is an ordinary "
              "unreferenced object). Provisional default: it must stay well "
              "above the engine's put-to-commit time.");
DEFINE_uint64(snapshot_tombstone_cap, 1000000,
              "Tombstones (freed snapshot id -> parent id) kept for match "
              "hint walks; the oldest are dropped past this count; 0: none. "
              "About 300 bytes each with 70-byte ids.");
DEFINE_uint64(snapshot_evict_hold_us, 500,
              "Snapshot LRU eviction holds the snapshot lock at most about "
              "this long (plus one node) per chunk; 0: no time bound. With "
              "both bounds 0 a round holds it throughout.");

namespace mooncake {

double MasterService::SnapshotLruCapacityRatioFromFlags() {
    return FLAGS_snapshot_lru_capacity_ratio;
}

size_t MasterService::SnapshotTombstoneCapFromFlags() {
    return FLAGS_snapshot_tombstone_cap;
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
        accessor.Get().snapshot_free_pending = false;
        ClearSnapshotPending(accessor.Get());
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
        MetadataAccessorRW accessor(
            this, ObjectIdentity{released.tenant_id, released.key});
        if (accessor.IsPublished() && accessor.Get().snapshot_refs > 0) {
            --accessor.Get().snapshot_refs;
        }
        // A lost key may hold an unrelated new object by now: not ours.
        if (!released.unreferenced || was_lost) {
            continue;
        }
        if (freed_bytes != nullptr) {
            *freed_bytes += released.size;
        }
        ++snapshot_table_.Counters().objects_freed;
        FreeUnreferencedSnapshotObject(accessor);
    }
}

void MasterService::FreeUnreferencedSnapshotObject(
    MetadataAccessorRW& accessor) {
    if (!accessor.IsPublished()) {
        return;
    }
    if (TryFreeSnapshotBlock(accessor)) {
        return;
    }
    // It must wait (a read lease, an unfinished replica). Remember this very
    // publication, and mark it: an Upsert that reuses the object in place
    // (same publication) clears the mark, a republish changes the ref.
    accessor.Get().snapshot_free_pending = true;
    snapshot_pending_frees_.push_back(
        PendingSnapshotFree{accessor.GetTenantId(), accessor.GetRef()});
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
            ++snapshot_table_.Counters().oplog_append_failures;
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
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    {
        std::lock_guard<std::mutex> lost_lock(snapshot_lost_mutex_);
        snapshot_lost_.clear();
        snapshot_has_lost_.store(false, std::memory_order_release);
    }
    snapshot_pending_frees_.clear();
    size_t invalidated = 0;
    {
        std::shared_lock<std::shared_mutex> shared_lock(master_state_mutex_);
        // Validate and pin each object under its key lock in one step, so an
        // eviction pass still running cannot take a validated object before
        // it is pinned. Pins of nodes validation drops are settled below.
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
                ++accessor.Get().snapshot_refs;
                return accessor.Get().TotalLength();
            });
        // Refcounts are not persisted: set each to what the table holds.
        // Objects listed in the image but referenced by no surviving node
        // (dropped or demoted by validation) are deleted, as any object a
        // node stops referencing.
        for (const auto& record : image.nodes) {
            const TenantId tenant(record.tenant_id);
            for (const auto* keys : {&record.keys, &record.state_keys}) {
                for (const auto& key : *keys) {
                    MetadataAccessorRW accessor(this,
                                                ObjectIdentity{tenant, key});
                    if (!accessor.IsPublished()) {
                        continue;
                    }
                    const uint32_t refs = snapshot_table_.ObjectRefs(tenant, key);
                    accessor.Get().snapshot_refs = refs;
                    // Listed in the image, so pinned on the old primary: the
                    // same object, now unreferenced.
                    if (refs == 0) {
                        ++snapshot_table_.Counters().objects_freed;
                        FreeUnreferencedSnapshotObject(accessor);
                    }
                }
            }
        }
    }
    // Log what validation changed, so standbys of this master converge, and
    // report lost states through removed_since.
    std::vector<std::string> changed;
    for (const auto& record : image.nodes) {
        const auto* node = snapshot_table_.Find(record.id);
        if (node == nullptr || node->has_state != record.has_state) {
            changed.push_back(record.id);
            if (record.has_state) {
                snapshot_table_.LogRemoved(record.id);
            }
        }
    }
    snapshot_table_.Counters().restore_invalidated = changed.size();
    // Pending marks are soft state and not restored: an object put but not
    // yet committed when the old primary failed can be evicted before its
    // commit, which then fails as it did before marks existed.
    RefreshSnapshotKeyPrefixesLocked();
    PersistSnapshotNodesLocked(changed);
    LOG(INFO) << "[SNAPSHOT] restored nodes=" << snapshot_table_.Size()
              << " nodes_with_state=" << snapshot_table_.NodesWithState()
              << " from_image=" << image.nodes.size()
              << " invalidated=" << invalidated
              << " changed=" << changed.size();
}

bool MasterService::FitsOpLogRecord(const std::string& id,
                                    const std::string& parent,
                                    const std::vector<std::string>& keys,
                                    const std::vector<std::string>& state_keys,
                                    const std::string& meta,
                                    const TenantId& tenant_id,
                                    const std::vector<std::string>& aliases,
                                    uint64_t position) {
    if (id.size() > kMaxOpLogObjectKeySize) {
        return false;
    }
    const SnapshotNodeRecord record{.id = id,
                                    .tenant_id = std::string(tenant_id.value()),
                                    .parent = parent,
                                    .keys = keys,
                                    .state_keys = state_keys,
                                    .meta = meta,
                                    .has_state = true,
                                    .aliases = aliases,
                                    .position = position};
    return struct_pack::serialize(record).size() <= kMaxOpLogPayloadSize;
}

tl::expected<void, ErrorCode> MasterService::SnapshotCommit(
    const std::string& id, const std::string& parent,
    const std::vector<std::string>& keys,
    const std::vector<std::string>& state_keys, const std::string& meta,
    const TenantId& tenant_id, const std::vector<std::string>& aliases,
    uint64_t position) {
    if (id.empty() || id == parent ||
        meta.size() > SnapshotTable::kMaxMetaBytes) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    const TenantId& tenant = ResolveRequestTenantId(tenant_id);

    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    auto& counters = snapshot_table_.Counters();
    const auto unique_state = SnapshotTable::UniqueKeys(state_keys);

    if (const auto* node = snapshot_table_.Find(id)) {
        // Ids are global; another tenant's node is not the caller's to
        // touch or complete.
        if (node->tenant_id != tenant) {
            ++counters.commit_rejects_tenant;
            return tl::make_unexpected(ErrorCode::OBJECT_ALREADY_EXISTS);
        }
        if (node->has_state) {
            snapshot_table_.Touch(id);
            return {};
        }
        if (!FitsOpLogRecord(id, node->parent, node->keys, unique_state,
                             node->meta, tenant, node->aliases)) {
            ++counters.commit_rejects_size;
            return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
        }
        std::vector<uint64_t> state_sizes;
        if (!AcquireSnapshotRefsLocked(tenant, unique_state, &state_sizes)) {
            ++counters.commit_rejects_key;
            return tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
        }
        snapshot_table_.AttachState(id, unique_state, state_sizes);
        ++counters.state_attaches;
        PersistSnapshotNodesLocked({id});
        return {};
    }

    // A kv_prefix parent may be named by an alias: its node's chain holds
    // the KV below the alias' position.
    std::string parent_id;
    if (!parent.empty()) {
        const std::string* resolved = nullptr;
        if (snapshot_table_.Resolve(parent, &resolved) == nullptr) {
            ++counters.commit_rejects_parent;
            return tl::make_unexpected(ErrorCode::SNAPSHOT_PARENT_NOT_FOUND);
        }
        parent_id = *resolved;
        if (parent_id == id) {
            return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
        }
    }
    auto unique_keys = SnapshotTable::UniqueKeys(keys);
    auto unique_aliases = SnapshotTable::UniqueKeys(aliases);
    std::erase(unique_aliases, id);
    if (!FitsOpLogRecord(id, parent_id, unique_keys, unique_state, meta,
                         tenant, unique_aliases, position)) {
        ++counters.commit_rejects_size;
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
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
    snapshot_table_.Insert(id, tenant, parent_id, std::move(unique_keys),
                           key_sizes, unique_state, state_sizes, meta,
                           std::move(unique_aliases), position);
    ++counters.commits_ok;
    PersistSnapshotNodesLocked({id});
    return {};
}

tl::expected<SnapshotGetResponse, ErrorCode> MasterService::SnapshotGet(
    const std::string& id) {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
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
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    bool touched = false;
    for (size_t i = 0; i < ids.size(); ++i) {
        const std::string* node_id = nullptr;
        const auto* node = snapshot_table_.Resolve(ids[i], &node_id);
        if (node == nullptr) {
            continue;
        }
        results[i] = node->has_state ? 2 : 1;
        if (node->has_state && !touched) {
            snapshot_table_.Touch(*node_id);
            touched = true;
        }
    }
    auto& counters = snapshot_table_.Counters();
    ++counters.lookups;
    counters.lookup_ids += ids.size();
    return results;
}

tl::expected<bool, ErrorCode> MasterService::SnapshotRegister(
    const SnapshotNamespaceSpec& spec) {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    auto changed = snapshot_table_.Register(spec);
    if (!changed) {
        LOG(WARNING) << "[SNAPSHOT] register rejected model_key="
                     << spec.model_key << " ns=" << spec.ns
                     << " error=" << toString(changed.error());
        return changed;
    }
    if (*changed) {
        // With the key prefixes of every registration of it so far.
        const SnapshotNamespaceSpec& stored =
            *snapshot_table_.Registered(spec.model_key, spec.ns);
        LOG(INFO) << "[SNAPSHOT] registered model_key=" << spec.model_key
                  << " ns=" << spec.ns << " granularity=" << spec.granularity
                  << " hash_block_size=" << spec.hash_block_size
                  << " lookahead=" << spec.lookahead
                  << " resume=" << spec.resume
                  << " key_prefixes=" << stored.key_prefixes.size();
        RefreshSnapshotKeyPrefixesLocked();
        if (enable_oplog_ && ordered_oplog_writer_) {
            auto bytes = struct_pack::serialize(stored);
            auto appended = AppendOpLogVisibleBeforeDurable(
                OpType::SNAPSHOT_NAMESPACE_REGISTER,
                std::string(TenantId::kDefaultValue), spec.ns,
                std::string(bytes.begin(), bytes.end()));
            if (!appended) {
                ++snapshot_table_.Counters().oplog_append_failures;
                LOG(WARNING) << "[SNAPSHOT] oplog append failed, ns="
                             << spec.ns
                             << " error=" << toString(appended.error());
            }
        }
    }
    return changed;
}

std::vector<SnapshotNamespaceSpec> MasterService::SnapshotRegistry(
    const std::string& model_key) {
    std::shared_lock<std::shared_mutex> lock(snapshot_mutex_);
    return snapshot_table_.Registry(model_key);
}

tl::expected<SnapshotMatchResponse, ErrorCode> MasterService::SnapshotMatch(
    const SnapshotMatchKey& key, const std::vector<std::string>& hashes,
    bool hashes_are_hex, uint64_t num_tokens,
    const SnapshotMatchHint& hint) {
    tl::expected<SnapshotMatchResponse, ErrorCode> result;
    {
        std::shared_lock<std::shared_mutex> lock(snapshot_mutex_);
        result = snapshot_table_.Match(key, hashes, hashes_are_hex,
                                       num_tokens, hint);
    }
    if (result && result->hint_used.has_value()) {
        const std::string& used = *result->hint_used;
        auto& counter = used == "resolved" ? snapshot_hint_resolved_
                        : used == "walked" ? snapshot_hint_walked_
                        : used == "deeper" ? snapshot_hint_deeper_
                                           : snapshot_hint_fallback_;
        counter.fetch_add(1, std::memory_order_relaxed);
        snapshot_hint_walk_steps_.fetch_add(result->walk_steps.value_or(0),
                                            std::memory_order_relaxed);
    }
    if (result && result->hash_mismatch) {
        snapshot_match_hash_mismatches_.fetch_add(1,
                                                  std::memory_order_relaxed);
    } else if (result) {
        snapshot_matches_.fetch_add(1, std::memory_order_relaxed);
        snapshot_match_ids_.fetch_add(result->checked,
                                      std::memory_order_relaxed);
        if (result->m_tokens > 0) {
            snapshot_match_hits_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return result;
}

std::vector<int> MasterService::SnapshotRemove(
    const std::vector<std::string>& ids) {
    std::vector<int> results(ids.size(), 0);
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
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
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    return snapshot_table_.RemovedSince(cursor);
}

SnapshotStats MasterService::GetSnapshotStats() {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    SnapshotStats stats = snapshot_table_.Stats();
    stats.object_evict_bytes =
        object_evict_bytes_.load(std::memory_order_relaxed);
    SnapshotStatsExt ext = stats.ext.value_or(SnapshotStatsExt{});
    ext.matches = snapshot_matches_.load(std::memory_order_relaxed);
    ext.match_ids = snapshot_match_ids_.load(std::memory_order_relaxed);
    ext.match_hits = snapshot_match_hits_.load(std::memory_order_relaxed);
    ext.match_hash_mismatches =
        snapshot_match_hash_mismatches_.load(std::memory_order_relaxed);
    ext.evict_chunks = snapshot_evict_chunks_;
    ext.evict_max_hold_us = snapshot_evict_max_hold_us_;
    ext.pending_objects = snapshot_pending_objects_.load();
    ext.pending_bytes = snapshot_pending_bytes_.load();
    ext.pending_skips = snapshot_pending_skips_.load();
    ext.orphan_expired = snapshot_orphan_expired_.load();
    stats.ext = ext;
    SnapshotStatsHint hint = stats.ext2.value_or(SnapshotStatsHint{});
    hint.hint_resolved = snapshot_hint_resolved_.load();
    hint.hint_walked = snapshot_hint_walked_.load();
    hint.hint_deeper = snapshot_hint_deeper_.load();
    hint.hint_fallback = snapshot_hint_fallback_.load();
    hint.hint_walk_steps = snapshot_hint_walk_steps_.load();
    stats.ext2 = hint;
    return stats;
}

void MasterService::RefreshSnapshotKeyPrefixesLocked() {
    std::unordered_set<std::string> prefixes;
    for (const auto& spec : snapshot_table_.Registry("")) {
        prefixes.insert(spec.key_prefixes.begin(), spec.key_prefixes.end());
    }
    std::set<size_t> lengths;
    for (const auto& prefix : prefixes) lengths.insert(prefix.size());
    std::unique_lock<std::shared_mutex> lock(snapshot_key_prefix_mutex_);
    snapshot_key_prefixes_ = std::move(prefixes);
    snapshot_key_prefix_lengths_.assign(lengths.begin(), lengths.end());
}

bool MasterService::IsSnapshotPendingKey(const std::string& key) const {
    std::shared_lock<std::shared_mutex> lock(snapshot_key_prefix_mutex_);
    for (size_t length : snapshot_key_prefix_lengths_) {
        if (length > key.size()) break;
        if (snapshot_key_prefixes_.count(key.substr(0, length)) > 0) {
            return true;
        }
    }
    return false;
}

void MasterService::MarkSnapshotPending(ObjectMetadata& metadata,
                                        const std::string& key) {
    if (metadata.snapshot_refs > 0 || !IsSnapshotPendingKey(key)) {
        return;
    }
    if (metadata.snapshot_pending_since_ms == 0) {
        snapshot_pending_objects_.fetch_add(1, std::memory_order_relaxed);
        snapshot_pending_bytes_.fetch_add(metadata.TotalLength(),
                                          std::memory_order_relaxed);
    }
    // A rewrite restarts the wait for its commit.
    metadata.snapshot_pending_since_ms = std::max<int64_t>(
        1, std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
               .count());
}

void MasterService::ClearSnapshotPending(ObjectMetadata& metadata) {
    if (metadata.snapshot_pending_since_ms == 0) {
        return;
    }
    metadata.snapshot_pending_since_ms = 0;
    snapshot_pending_objects_.fetch_sub(1, std::memory_order_relaxed);
    snapshot_pending_bytes_.fetch_sub(metadata.TotalLength(),
                                      std::memory_order_relaxed);
}

bool MasterService::SnapshotPendingProtects(
    const ObjectMetadata& metadata,
    std::chrono::system_clock::time_point now) const {
    if (metadata.snapshot_pending_since_ms == 0) {
        return false;
    }
    const int64_t now_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            now.time_since_epoch())
            .count();
    if (now_ms - metadata.snapshot_pending_since_ms <
        static_cast<int64_t>(FLAGS_snapshot_pending_timeout_ms)) {
        snapshot_pending_skips_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    // Never committed: an orphan, evicted like any unreferenced object.
    snapshot_orphan_expired_.fetch_add(1, std::memory_order_relaxed);
    return false;
}

SnapshotTableImage MasterService::ExportSnapshotTable() {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    return snapshot_table_.Export();
}

std::unordered_map<std::string, uint32_t>
MasterService::SnapshotObjectRefsForTest() {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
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

bool MasterService::TryFreeSnapshotBlock(MetadataAccessorRW& accessor) {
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
        return MarkRemovedAndPersist(accessor.GetTenantId(), accessor.GetKey(),
                                     metadata)
            .has_value();
    }
    accessor.Erase();
    return true;
}

void MasterService::RetrySnapshotBlockFrees() {
    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    if (snapshot_pending_frees_.empty()) {
        return;
    }
    std::shared_lock<std::shared_mutex> shared_lock(master_state_mutex_);
    for (size_t n = snapshot_pending_frees_.size(); n > 0; --n) {
        auto pending = std::move(snapshot_pending_frees_.front());
        snapshot_pending_frees_.pop_front();
        // Holds the key only while it still holds the same publication.
        MetadataAccessorRW accessor(this, pending.tenant_id, pending.ref);
        if (!accessor.IsPublished() ||
            !accessor.Get().snapshot_free_pending) {
            continue;  // gone, republished, or reused in place
        }
        if (TryFreeSnapshotBlock(accessor)) {
            continue;
        }
        snapshot_pending_frees_.push_back(std::move(pending));
    }
}

void MasterService::SnapshotLruEvict(bool allocation_pressure,
                                     uint64_t object_released_bytes) {
    const StorageUsage usage = segment_manager_.GetMemoryUsage();
    if (usage.capacity_bytes == 0) {
        return;
    }
    const double capacity = static_cast<double>(usage.capacity_bytes);
    const double target =
        std::max(0.0, eviction_high_watermark_ratio_ - eviction_ratio_) *
        capacity;
    const double referenced_limit =
        snapshot_lru_capacity_ratio_ > 0.0
            ? snapshot_lru_capacity_ratio_ * capacity
            : std::numeric_limits<double>::infinity();

    std::unique_lock<std::shared_mutex> lock(snapshot_mutex_);
    DrainLostSnapshotObjectsLocked();
    const double referenced =
        static_cast<double>(snapshot_table_.ReferencedBytes());
    // Pending objects are not ordinary eviction's to take either.
    const double pending = static_cast<double>(
        snapshot_pending_bytes_.load(std::memory_order_relaxed));
    // `usage` is read after this round's ordinary object eviction, which
    // goes first. While that still releases something, snapshots only come
    // down to the post-eviction target by themselves (waiting for it to
    // finish would starve them when writers keep leaving small orphans
    // behind); once it releases nothing, they cover the whole excess.
    double wanted = 0.0;
    if (usage.used_ratio() > eviction_high_watermark_ratio_) {
        const double excess = static_cast<double>(usage.used_bytes) - target;
        wanted = object_released_bytes == 0
                     ? excess
                     : std::min(excess, referenced + pending - target);
    }
    if (allocation_pressure) {
        const double round = std::max(eviction_ratio_ * capacity, 1.0);
        wanted = std::max(
            wanted, round - static_cast<double>(object_released_bytes));
    }
    // Bounded by what snapshots hold: the rest is not theirs to free.
    const double to_free = std::min(wanted, referenced);
    // Victims are taken in chunks, releasing snapshot_mutex_ in between, so
    // matches, lookups and commits are not held up for a whole round (a
    // round can drop thousands of nodes).
    const uint64_t chunk_flag = FLAGS_snapshot_evict_chunk;
    const size_t chunk = chunk_flag == 0 ? std::numeric_limits<size_t>::max()
                                         : static_cast<size_t>(chunk_flag);
    const auto hold_budget =
        std::chrono::microseconds(FLAGS_snapshot_evict_hold_us);
    uint64_t freed = 0;
    size_t state_only = 0;
    size_t leaves = 0;
    for (;;) {
        auto& counters = snapshot_table_.Counters();
        const auto chunk_start = std::chrono::steady_clock::now();
        size_t taken = 0;
        bool more = false;
        while (snapshot_table_.NodesWithState() > 0 &&
               (static_cast<double>(freed) < to_free ||
                static_cast<double>(snapshot_table_.ReferencedBytes()) >
                    referenced_limit)) {
            if (taken >= chunk ||
                (taken > 0 && hold_budget.count() > 0 &&
                 std::chrono::steady_clock::now() - chunk_start >=
                     hold_budget)) {
                more = true;
                break;
            }
            const std::string id = *snapshot_table_.LruVictim();
            const bool leaf = snapshot_table_.Find(id)->children.empty();
            SnapshotTable::Effects effects;
            snapshot_table_.DropState(id, &effects);
            snapshot_table_.LogRemoved(id);
            PersistSnapshotEffectsLocked(effects);
            uint64_t victim_freed = 0;
            ApplySnapshotEffectsLocked(effects, &victim_freed);
            freed += victim_freed;
            counters.snapshot_evict_bytes += victim_freed;
            ++taken;
            if (leaf) {
                ++leaves;
                ++counters.evict_leaf;
            } else {
                ++state_only;
                ++counters.evict_state_only;
            }
        }
        if (taken > 0) {
            const uint64_t hold_us =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - chunk_start)
                    .count();
            ++snapshot_evict_chunks_;
            snapshot_evict_max_hold_us_ =
                std::max(snapshot_evict_max_hold_us_, hold_us);
        }
        if (!more) break;
        // The lock is not fair: sleep (not just yield) so that waiting RPC
        // threads get it before the next chunk.
        lock.unlock();
        std::this_thread::sleep_for(
            std::chrono::microseconds(kSnapshotEvictYieldUs));
        lock.lock();
        DrainLostSnapshotObjectsLocked();
    }
    if (state_only + leaves > 0) {
        LOG(INFO) << "[SNAPSHOT-EVICT] leaves=" << leaves
                  << " state_only=" << state_only << " freed_bytes=" << freed
                  << " to_free=" << to_free
                  << " nodes=" << snapshot_table_.Size()
                  << " nodes_with_state=" << snapshot_table_.NodesWithState()
                  << " pending_objects=" << snapshot_pending_objects_.load()
                  << " pending_bytes=" << snapshot_pending_bytes_.load()
                  << " pending_skips=" << snapshot_pending_skips_.load()
                  << " orphan_expired=" << snapshot_orphan_expired_.load();
    }
}

}  // namespace mooncake
