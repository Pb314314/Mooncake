#pragma once

// Snapshot tree page table: master-side nodes over ordinary objects.
//
// A node is a resume point at some token position. It names its parent (the
// previous resume point on the same prefix), its own delta KV objects (the
// blocks added since the parent; siblings may share them) and the state
// objects at its position (SSM/SWA state; possibly none). A node "has state"
// while it is a usable resume point; it may lose its state (eviction,
// remove) and stay as KV only, because descendants still need its delta KV.
//
// Invariants:
// - A node exists only while its delta KV objects and all its ancestors'
//   delta KV objects are held; a node is freed once it has neither state nor
//   children, which cascades to its parent.
// - Every object listed by a node carries one reference per listing (a node's
//   delta keys and state keys each list an object at most once). MasterService
//   mirrors the count onto ObjectMetadata::snapshot_refs, which keeps a
//   referenced object out of eviction and removal.
//
// Aliases (kv_prefix namespaces): a node may list extra ids, one per resume
// position its delta KV covers below its own; each resolves to the node while
// it lives. Several nodes may list the same alias.
//
// SnapshotTable holds only the bookkeeping and takes no lock of its own:
// MasterService serializes mutations under its snapshot mutex (exclusive);
// the const methods are safe under the shared lock.

#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <ylt/struct_pack.hpp>

#include "tenant_id.h"
#include "types.h"

namespace mooncake {

struct SnapshotGetResponse {
    std::string parent;
    std::vector<std::string> keys;
    std::vector<std::string> state_keys;
    std::string meta;
    bool has_state{false};
};
YLT_REFL(SnapshotGetResponse, parent, keys, state_keys, meta, has_state);

struct SnapshotRemovedSinceResponse {
    uint64_t cursor{0};
    std::vector<std::string> removed;
    // Identifies this master's log; it changes when a master starts or is
    // promoted (the log is not persisted). A caller holding a cursor from
    // another epoch has missed drops.
    uint64_t epoch{0};
    // The log no longer holds every entry since `cursor` (truncated by its
    // size bounds), or `cursor` lies past its end (a reset): drops may have
    // been missed.
    bool truncated{false};
};
YLT_REFL(SnapshotRemovedSinceResponse, cursor, removed, epoch, truncated);

// Counters added with snapshot_match; a compatible field of SnapshotStats so
// that older clients still decode the stats.
struct SnapshotStatsExt {
    // snapshot_match calls (read-only), ids they probed, their hits, and
    // those refused for another hash identity.
    uint64_t matches{0};
    uint64_t match_ids{0};
    uint64_t match_hits{0};
    uint64_t match_hash_mismatches{0};
    uint64_t registered_namespaces{0};
    // Alias listings (kv_prefix nodes).
    uint64_t aliases{0};
    // Snapshot LRU eviction: exclusive lock holds (chunks) and the longest.
    uint64_t evict_chunks{0};
    uint64_t evict_max_hold_us{0};
    // Objects written under a registered key prefix and not committed yet
    // (see SnapshotNamespaceSpec::key_prefixes), memory eviction's skips of
    // them, and those it took after --snapshot_pending_timeout_ms.
    uint64_t pending_objects{0};
    uint64_t pending_bytes{0};
    uint64_t pending_skips{0};
    uint64_t orphan_expired{0};

    friend bool operator==(const SnapshotStatsExt&,
                           const SnapshotStatsExt&) = default;
};
YLT_REFL(SnapshotStatsExt, matches, match_ids, match_hits,
         match_hash_mismatches, registered_namespaces, aliases, evict_chunks,
         evict_max_hold_us, pending_objects, pending_bytes, pending_skips,
         orphan_expired);

// Hinted matches and tombstones (a separate compatible field of
// SnapshotStats, so that SnapshotStatsExt keeps its layout).
struct SnapshotStatsHint {
    // Matches with a hint, by SnapshotMatchResponse::hint_used.
    uint64_t hint_resolved{0};
    uint64_t hint_walked{0};
    uint64_t hint_deeper{0};
    uint64_t hint_fallback{0};
    uint64_t hint_walk_steps{0};
    uint64_t tombstones{0};
    uint64_t tombstone_bytes{0};
    uint64_t tombstones_evicted{0};

    friend bool operator==(const SnapshotStatsHint&,
                           const SnapshotStatsHint&) = default;
};
YLT_REFL(SnapshotStatsHint, hint_resolved, hint_walked, hint_deeper,
         hint_fallback, hint_walk_steps, tombstones, tombstone_bytes,
         tombstones_evicted);

struct SnapshotStats {
    uint64_t nodes{0};
    uint64_t nodes_with_state{0};
    // Distinct objects listed as state / as delta KV, and their bytes.
    uint64_t state_objects{0};
    uint64_t state_bytes{0};
    uint64_t kv_objects{0};
    uint64_t kv_bytes{0};
    // Distinct objects referenced at all, and their bytes.
    uint64_t referenced_objects{0};
    uint64_t referenced_bytes{0};
    uint64_t commits_ok{0};
    uint64_t commit_rejects_parent{0};
    uint64_t commit_rejects_key{0};
    uint64_t state_attaches{0};
    uint64_t lookups{0};
    uint64_t lookup_ids{0};
    uint64_t evict_state_only{0};
    uint64_t evict_leaf{0};
    uint64_t nodes_freed{0};
    uint64_t objects_freed{0};
    // Nodes that lost state or were freed because a referenced object
    // disappeared underneath (segment unmount, client loss, failover).
    uint64_t lost_object_drops{0};
    // Commits rejected because the tenant differs from the existing node's.
    uint64_t commit_rejects_tenant{0};
    // Commits rejected because the node would not fit an OpLog entry.
    uint64_t commit_rejects_size{0};
    // Memory-pressure eviction: bytes released by ordinary object eviction
    // (BatchEvict) and by snapshot LRU eviction (objects left unreferenced).
    uint64_t object_evict_bytes{0};
    uint64_t snapshot_evict_bytes{0};
    // Node changes the OpLog did not take (HA only).
    uint64_t oplog_append_failures{0};
    // Nodes dropped or demoted by the last restore's validation.
    uint64_t restore_invalidated{0};
    // removed_since log: current epoch and entries lost to its bounds.
    uint64_t removed_log_epoch{0};
    uint64_t removed_log_truncated{0};
    struct_pack::compatible<SnapshotStatsExt, 20261209> ext;
    struct_pack::compatible<SnapshotStatsHint, 20261210> ext2;
};
YLT_REFL(SnapshotStats, nodes, nodes_with_state, state_objects, state_bytes,
         kv_objects, kv_bytes, referenced_objects, referenced_bytes,
         commits_ok, commit_rejects_parent, commit_rejects_key,
         state_attaches, lookups, lookup_ids, evict_state_only, evict_leaf,
         nodes_freed, objects_freed, lost_object_drops, commit_rejects_tenant,
         commit_rejects_size, object_evict_bytes, snapshot_evict_bytes,
         oplog_append_failures, restore_invalidated, removed_log_epoch,
         removed_log_truncated, ext, ext2);

// A snapshot namespace registered under a model key, with what the master
// needs to turn a request's prompt block hashes into the ids the engine
// commits: id(m) = ns + "/" + hex(block_hashes[m / hash_block_size - 1]) for
// resume positions m (positive multiples of `granularity`).
//
// `resume`:
// - "state": only nodes with state are resume points (hybrid models: the
//   SSM/SWA state lives at the node's position);
// - "kv_prefix": every position covered by a live node's KV chain is a
//   resume point (full attention). The engine commits such nodes with the
//   ids of the positions their delta KV covers as aliases.
//
// The engine's hash identity (`hash_algo`, `hash_block_size`, `none_hash`)
// is one per model key; a router states its own in every match, so hashes
// computed another way are an explicit SNAPSHOT_HASH_MISMATCH, not a miss.
struct SnapshotNamespaceSpec {
    std::string model_key;
    std::string ns;
    uint32_t granularity{0};
    uint32_t hash_block_size{0};
    // vLLM's --prefix-caching-hash-algo, e.g. "sha256_cbor".
    std::string hash_algo;
    // The engine's NONE_HASH (the parent hash of the first block), lowercase
    // hex: it pins the hash seed (PYTHONHASHSEED) and the hash length.
    std::string none_hash;
    // vLLM's num_hash_lookahead_tokens: the last max(1, lookahead) tokens of
    // a request are always recomputed.
    uint32_t lookahead{0};
    std::string resume;
    // Prefixes of the object keys the engine writes for its snapshots. An
    // object put under one is kept from memory eviction until a commit
    // references it (or --snapshot_pending_timeout_ms passes): space the
    // snapshot table manages is reclaimed only through its LRU.
    std::vector<std::string> key_prefixes;

    friend bool operator==(const SnapshotNamespaceSpec&,
                           const SnapshotNamespaceSpec&) = default;
};
YLT_REFL(SnapshotNamespaceSpec, model_key, ns, granularity, hash_block_size,
         hash_algo, none_hash, lookahead, resume, key_prefixes);

// What a router states with snapshot_match: the model key and the hash
// identity its block hashes were computed with (see SnapshotNamespaceSpec).
struct SnapshotMatchKey {
    std::string model_key;
    std::string hash_algo;
    uint32_t hash_block_size{0};
    std::string none_hash;  // lowercase hex
};
YLT_REFL(SnapshotMatchKey, model_key, hash_algo, hash_block_size, none_hash);

// snapshot_match result. `m_tokens` 0 means no resume point.
struct SnapshotMatchResponse {
    uint64_t m_tokens{0};
    // The id the hit resolved through (a node id or a kv_prefix alias) and
    // its namespace; empty on a miss.
    std::string snapshot_id;
    std::string ns;
    // Identifies the master instance (see SnapshotRemovedSinceResponse).
    uint64_t epoch{0};
    // Ids probed.
    uint32_t checked{0};
    // The model key's registered hash identity. `hash_mismatch`: the
    // request's differs, nothing was probed (SNAPSHOT_HASH_MISMATCH).
    bool hash_mismatch{false};
    std::string hash_algo;
    uint32_t hash_block_size{0};
    std::string none_hash;
    // Requests with a hint (SnapshotTable::Match): how it was used, and the
    // parent / tombstone steps walked from it. Empty for no hint.
    struct_pack::compatible<std::string, 20261210> hint_used;
    struct_pack::compatible<uint32_t, 20261210> walk_steps;
};
YLT_REFL(SnapshotMatchResponse, m_tokens, snapshot_id, ns, epoch, checked,
         hash_mismatch, hash_algo, hash_block_size, none_hash, hint_used,
         walk_steps);

// The optional parts of a snapshot_match request.
struct SnapshotMatchHint {
    // A snapshot_id an earlier match of the same session returned.
    std::string hint_id;
    // Block index of the first hash sent: a request may send only the
    // hashes past the ones an earlier match already covered.
    uint64_t hash_offset{0};
};
YLT_REFL(SnapshotMatchHint, hint_id, hash_offset);

// A node as persisted (oplog, standby checkpoint): enough to rebuild the
// table, refcounts and children counts. Nodes are exported parents first.
struct SnapshotNodeRecord {
    std::string id;
    std::string tenant_id;
    std::string parent;
    std::vector<std::string> keys;
    std::vector<std::string> state_keys;
    std::string meta;
    bool has_state{false};
    // kv_prefix nodes: ids of the earlier resume positions the node's delta
    // KV covers. A compatible field: records without it still load.
    struct_pack::compatible<std::vector<std::string>, 20261209> aliases;
    // The node's token position (0: not given at commit).
    struct_pack::compatible<uint64_t, 20261210> position;

    friend bool operator==(const SnapshotNodeRecord&,
                           const SnapshotNodeRecord&) = default;
};
YLT_REFL(SnapshotNodeRecord, id, tenant_id, parent, keys, state_keys, meta,
         has_state, aliases, position);

// The whole table: nodes parents first, plus the ids with state from least
// to most recently used.
struct SnapshotTableImage {
    std::vector<SnapshotNodeRecord> nodes;
    std::vector<std::string> lru;
    // Namespace registrations, in registration order.
    struct_pack::compatible<std::vector<SnapshotNamespaceSpec>, 20261209>
        registry;

    friend bool operator==(const SnapshotTableImage&,
                           const SnapshotTableImage&) = default;
};
YLT_REFL(SnapshotTableImage, nodes, lru, registry);

class SnapshotTable {
   public:
    // Max opaque meta bytes per node.
    static constexpr size_t kMaxMetaBytes = 1 << 20;
    // Bounds of the removed_since log: entries and id bytes.
    static constexpr size_t kRemovedLogCapacity = 1 << 20;
    static constexpr size_t kRemovedLogMaxBytes = 64 << 20;

    explicit SnapshotTable(size_t tombstone_cap = 1000000);

    struct Node {
        TenantId tenant_id;
        std::string parent;
        std::vector<std::string> keys;        // distinct delta KV keys
        std::vector<std::string> state_keys;  // distinct state keys
        std::string meta;
        bool has_state{false};
        std::unordered_set<std::string> children;
        std::vector<std::string> aliases;  // distinct, never the node's id
        // Token position, 0 if the commit did not give it. kv_prefix
        // aliases are the positions position - (aliases.size() - i) * g.
        uint64_t position{0};
        // Position in lru_; valid only while has_state.
        std::list<std::string>::iterator lru_it;
    };

    // One reference dropped from an object.
    struct Released {
        TenantId tenant_id;
        std::string key;
        uint64_t size{0};
        // The object is referenced by no node any more.
        bool unreferenced{false};
    };

    // What a mutation did, for MasterService to act on.
    struct Effects {
        std::vector<Released> released;
        // Every node that lost its state, in order.
        std::vector<std::string> state_dropped;
        // Every node freed, in order.
        std::vector<std::string> freed;
    };

    // Distinct keys of `keys` in first-seen order.
    static std::vector<std::string> UniqueKeys(
        const std::vector<std::string>& keys);

    const Node* Find(const std::string& id) const;
    // The node `id` names: the node itself, else the first-inserted live
    // node listing `id` as an alias; nullptr if none. `node_id` gets the
    // node's id.
    const Node* Resolve(const std::string& id,
                        const std::string** node_id = nullptr) const;
    // `id` as persisted, or nullopt if absent.
    std::optional<SnapshotNodeRecord> RecordOf(const std::string& id) const;
    // Marks `id` most recently used if it has state; false otherwise.
    bool Touch(const std::string& id);

    // Inserts a new node with state. `keys` / `state_keys` must be distinct,
    // with sizes `key_sizes` / `state_sizes`; the parent, if any, must exist.
    void Insert(const std::string& id, const TenantId& tenant_id,
                const std::string& parent, std::vector<std::string> keys,
                const std::vector<uint64_t>& key_sizes,
                std::vector<std::string> state_keys,
                const std::vector<uint64_t>& state_sizes,
                const std::string& meta,
                std::vector<std::string> aliases = {},
                uint64_t position = 0);

    // Gives the existing state-less node `id` state `state_keys` (distinct).
    void AttachState(const std::string& id, std::vector<std::string> state_keys,
                     const std::vector<uint64_t>& state_sizes);

    // Drops `id`'s state, if any, then frees it if it has no children
    // (cascading to state-less ancestors). False if `id` is absent.
    bool DropState(const std::string& id, Effects* effects);

    // Objects that disappeared while referenced: a node listing one as state
    // loses its state; a node listing one as delta KV is freed with its whole
    // subtree. Keys are tenant-scoped (TenantId::MakeScopedKey).
    void ObjectsLost(const std::unordered_set<std::string>& scoped_keys,
                     Effects* effects);

    // Least recently used node with state, or nullptr if none.
    const std::string* LruVictim() const;

    // Records an id whose state the master dropped on its own.
    void LogRemoved(const std::string& id);
    SnapshotRemovedSinceResponse RemovedSince(uint64_t cursor) const;

    // Per-object reference count (0 if unreferenced).
    uint32_t ObjectRefs(const TenantId& tenant_id,
                        const std::string& key) const;
    // Every referenced object (tenant-scoped key) with its reference count.
    void ForEachObject(
        const std::function<void(const TenantId&, const std::string& key,
                                 uint32_t refs)>& fn) const;

    SnapshotTableImage Export() const;
    // An image from `records` in recency order (least recent first): parents
    // before children, ids with state in that order. Records whose parent is
    // missing are kept; Import drops them.
    static SnapshotTableImage ImageFromRecords(
        std::vector<SnapshotNodeRecord> records);
    // Replaces the table with `image` (from Export).
    // `object_size` answers whether an object is present and readable, and
    // its size. A node whose parent is absent or whose delta KV is missing
    // is dropped with its subtree; a node whose state objects are missing
    // loses state; state-less leaves are freed. Returns how many nodes were
    // dropped or lost state in validation. Counters and the removed log are
    // kept.
    size_t Import(const SnapshotTableImage& image,
                  const std::function<std::optional<uint64_t>(
                      const TenantId&, const std::string&)>& object_size);

    // Namespace registry (see SnapshotNamespaceSpec). Idempotent for an
    // identical spec. Errors: INVALID_PARAMS (bad spec, or past
    // kMaxNamespacesPerModel / kMaxNamespaces), SNAPSHOT_REGISTRY_CONFLICT
    // (`ns` registered with other parameters, under any model key, or a
    // hash identity other than the model key's other namespaces': the
    // router hashes a prompt once per model key). Key prefixes are not
    // parameters: a re-registration adds the new ones. Returns whether the
    // registry changed.
    static constexpr std::string_view kResumeState = "state";
    static constexpr std::string_view kResumeKvPrefix = "kv_prefix";
    static constexpr size_t kMaxNamespacesPerModel = 64;
    static constexpr size_t kMaxNamespaces = 4096;
    static constexpr size_t kMaxRegistryStringBytes = 1024;
    static constexpr size_t kMaxKeyPrefixes = 1024;
    tl::expected<bool, ErrorCode> Register(const SnapshotNamespaceSpec& spec);
    // The registration of `ns` under `model_key`, or null.
    const SnapshotNamespaceSpec* Registered(const std::string& model_key,
                                            const std::string& ns) const;
    // Registrations of `model_key`, or all if empty, in registration order.
    std::vector<SnapshotNamespaceSpec> Registry(
        const std::string& model_key) const;

    // The deepest resume position of a request of `num_tokens` tokens with
    // prompt block hashes `hashes` (raw bytes, or lowercase hex if
    // `hashes_are_hex`) over every namespace of `key.model_key`; ties go to
    // the earliest registration. Read-only. SNAPSHOT_MODEL_NOT_REGISTERED if
    // the model key has no namespace; INVALID_PARAMS for an incomplete key
    // or a hash whose length is not the none_hash's; a response with
    // `hash_mismatch` if the key's hash identity is not the registered one.
    //
    // `hint.hint_id` (a snapshot_id an earlier match returned for the same
    // session; trusted to be a prefix of this request) is resolved first:
    // a resume point there answers; otherwise its parent chain is walked
    // (through tombstones of freed nodes) to the nearest resume point no
    // deeper than this request allows, at most kMaxHintWalk steps. The
    // request's candidates deeper than that answer are still probed. A
    // hint that does not resolve (unknown, another model's namespace, no
    // position, walk bound) falls back to the candidates. `hashes[i]` is
    // block hash `hint.hash_offset + i`; `num_tokens` counts the whole
    // request.
    static constexpr uint32_t kMaxHintWalk = 256;
    tl::expected<SnapshotMatchResponse, ErrorCode> Match(
        const SnapshotMatchKey& key, const std::vector<std::string>& hashes,
        bool hashes_are_hex, uint64_t num_tokens,
        const SnapshotMatchHint& hint = {}) const;

    // Tombstones: a freed node's (or a kv_prefix alias whose last node was
    // freed) id -> its parent id, for hint walks. Soft state: not exported.
    // At most `cap` (0: none); the oldest go first; recommitting an id
    // removes its tombstone.
    void SetTombstoneCap(size_t cap);
    size_t Tombstones() const { return tombstones_.size(); }
    // Approximate heap bytes of the tombstones.
    uint64_t TombstoneBytes() const { return tombstone_bytes_; }
    // vLLM's snapshot_matcher.max_snapshot_position: the last
    // max(1, lookahead) tokens are recomputed and only hashed tokens match.
    static uint64_t MaxResumePosition(uint64_t num_tokens,
                                      uint64_t num_hashed_tokens,
                                      uint64_t granularity,
                                      uint64_t lookahead);

    SnapshotStats Stats() const;
    SnapshotStats& Counters() { return counters_; }
    size_t Size() const { return nodes_.size(); }
    size_t NodesWithState() const { return lru_.size(); }
    uint64_t ReferencedBytes() const { return referenced_bytes_; }

   private:
    struct Object {
        TenantId tenant_id;
        std::string key;
        uint64_t size{0};
        uint32_t kv_refs{0};
        uint32_t state_refs{0};
        // The nodes listing the object (one entry per listing), and whether
        // as state; for ObjectsLost.
        std::vector<std::pair<std::string, bool>> users;
    };

    static std::string ObjectId(const TenantId& tenant_id,
                                const std::string& key) {
        return tenant_id.MakeScopedKey(key);
    }

    void AddRef(const std::string& id, const TenantId& tenant_id,
                const std::string& key, uint64_t size, bool state);
    void DropRef(const std::string& id, const TenantId& tenant_id,
                 const std::string& key, bool state, Effects* effects);
    void DropStateOnly(const std::string& id, Node& node, Effects* effects);
    // Frees the state-less, childless `id`, then its ancestors that end up
    // state-less and childless.
    void FreeCascade(std::string id, Effects* effects);
    // Frees `id` and every descendant, dropping their state.
    void FreeSubtree(const std::string& id, Effects* effects);
    // Removes the state-less, childless `id` and unlinks it from its parent.
    void EraseNode(const std::string& id, Effects* effects);

    void DropAliases(const std::string& id, const Node& node);
    // Match's hint walk: the resume position the hint leads to (0 if none),
    // its namespace in `spec_out`, and the response's hint fields and
    // snapshot_id.
    uint64_t ResolveHint(const std::string& hint_id,
                         const std::vector<size_t>& namespaces,
                         uint64_t num_tokens, uint64_t num_hashes,
                         const SnapshotNamespaceSpec** spec_out,
                         SnapshotMatchResponse* response) const;
    void AddTombstone(const std::string& id, const std::string& parent);
    void EraseTombstone(const std::string& id);
    // The token position `id` names: the node `node_id` itself or one of
    // its kv_prefix aliases at granularity `g`; 0 if unknown.
    static uint64_t PositionOf(const std::string& id,
                               const std::string& node_id, const Node& node,
                               uint64_t g);

    struct Tombstone {
        std::string parent;
        int64_t freed_ms{0};
        std::list<std::string>::iterator fifo_it;
    };
    std::unordered_map<std::string, Tombstone> tombstones_;
    // Oldest first.
    std::list<std::string> tombstone_fifo_;
    size_t tombstone_cap_{1000000};
    uint64_t tombstone_bytes_{0};
    uint64_t tombstones_evicted_{0};

    std::unordered_map<std::string, Node> nodes_;
    std::unordered_map<std::string, Object> objects_;
    // alias id -> nodes listing it, in insertion order.
    std::unordered_map<std::string, std::vector<std::string>> aliases_;
    uint64_t alias_entries_{0};
    std::vector<SnapshotNamespaceSpec> registry_;
    // model key -> indices into registry_.
    std::unordered_map<std::string, std::vector<size_t>> registry_by_model_;
    // Nodes with state; front is most recently used.
    std::list<std::string> lru_;
    // removed_log_[i] has cursor removed_base_ + i.
    std::deque<std::string> removed_log_;
    uint64_t removed_base_{0};
    size_t removed_log_bytes_{0};

    uint64_t state_objects_{0};
    uint64_t state_bytes_{0};
    uint64_t kv_objects_{0};
    uint64_t kv_bytes_{0};
    uint64_t referenced_bytes_{0};
    SnapshotStats counters_;
};

}  // namespace mooncake
