#pragma once

// Snapshot tree on the master: resume-point nodes over ordinary objects.
//
// A node has a parent ("" for a root), its delta KV keys (blocks since the
// parent), state keys (may be empty) and a token position. Invariant: a node
// exists only while its own and all its ancestors' delta KV are referenced,
// and has state (is a resume point) only while its state keys are referenced
// too. A node with neither state nor children is freed, cascading upwards.
// A kv_prefix node always resumes: LRU eviction frees its leaves only, one
// at a time, and never cascades into the parent.
// MasterService keeps the per-object refcounts (ObjectMetadata) and
// serializes mutations; const methods may run under a shared lock.

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <ylt/struct_pack.hpp>

#include "tenant_id.h"
#include "types.h"

namespace mooncake {

// A namespace whose node ids a router can derive from prompt block hashes:
// id(m) = ns + "/" + hex(block_hashes[m / hash_block_size - 1]) at positive
// multiples m of `granularity`. `resume`: "state" (only nodes with state
// are resume points) or "kv_prefix" (any position a live node's KV chain
// covers; such nodes list the covered positions' ids as aliases).
struct SnapshotNamespaceSpec {
    std::string model_key;
    std::string ns;
    uint32_t granularity{0};
    uint32_t hash_block_size{0};
    std::string hash_algo;
    std::string none_hash;  // lowercase hex
    uint32_t lookahead{0};
    std::string resume;
    // Objects put under these prefixes are kept from memory eviction until a
    // commit references them or --snapshot_pending_timeout_ms passes.
    std::vector<std::string> key_prefixes;

    friend bool operator==(const SnapshotNamespaceSpec&,
                           const SnapshotNamespaceSpec&) = default;
};
YLT_REFL(SnapshotNamespaceSpec, model_key, ns, granularity, hash_block_size,
         hash_algo, none_hash, lookahead, resume, key_prefixes);

struct SnapshotCommitRequest {
    std::string id;
    std::string parent;
    std::vector<std::string> keys;
    std::vector<std::string> state_keys;
    // kv_prefix: ids of the earlier positions the delta KV covers, oldest
    // first, one granularity apart, ending just below `position`.
    std::vector<std::string> aliases;
    uint64_t position{0};  // 0: unknown (the node cannot answer a hint)
};
YLT_REFL(SnapshotCommitRequest, id, parent, keys, state_keys, aliases,
         position);

struct SnapshotMatchRequest {
    std::string model_key;
    std::string hash_algo;
    uint32_t hash_block_size{0};
    std::string none_hash;     // lowercase hex
    std::string block_hashes;  // raw hashes packed back to back
    uint64_t num_tokens{0};
    // The first hash sent is block hash_offset.
    uint64_t hash_offset{0};
    // Tokens an earlier match of the session returned (0: none). Its node
    // id comes from this request's hashes, so an edited prompt misses it.
    uint64_t hint_position{0};
    // Mark the hit recently used (engines; routers leave it off).
    bool touch{false};
};
YLT_REFL(SnapshotMatchRequest, model_key, hash_algo, hash_block_size, none_hash,
         block_hashes, num_tokens, hash_offset, hint_position, touch);

struct SnapshotMatchResponse {
    // 0, SNAPSHOT_MODEL_NOT_REGISTERED, SNAPSHOT_HASH_MISMATCH (the
    // registered identity below) or INVALID_PARAMS.
    int32_t error{0};
    uint64_t m_tokens{0};  // 0: no resume point
    std::string snapshot_id;
    std::string ns;
    uint64_t epoch{0};      // changes when a master starts or is promoted
    std::string hint_used;  // resolved | walked | deeper | fallback | ""
    std::string hash_algo;
    uint32_t hash_block_size{0};
    std::string none_hash;
};
YLT_REFL(SnapshotMatchResponse, error, m_tokens, snapshot_id, ns, epoch,
         hint_used, hash_algo, hash_block_size, none_hash);

struct SnapshotNodeRecord {
    std::string id;
    std::string tenant_id;
    std::string parent;
    std::vector<std::string> keys;
    std::vector<std::string> state_keys;
    bool has_state{false};
    std::vector<std::string> aliases;
    uint64_t position{0};

    friend bool operator==(const SnapshotNodeRecord&,
                           const SnapshotNodeRecord&) = default;
};
YLT_REFL(SnapshotNodeRecord, id, tenant_id, parent, keys, state_keys, has_state,
         aliases, position);

// Test-only consistency report (MasterService::CheckSnapshotTable).
struct SnapshotCheckReport {
    uint64_t nodes{0};
    uint64_t nodes_with_state{0};
    uint64_t tombstones{0};
    uint64_t orphan_nodes{0};        // parent not in the table
    uint64_t missing_objects{0};     // listed, no object
    uint64_t unreadable_objects{0};  // listed, no readable replica
    uint64_t referenced_objects{0};  // distinct listed objects
    uint64_t refcount_mismatches{0};  // snapshot_refs != listings
    uint64_t leaked_refs{0};          // snapshot_refs > 0, listed by none
    uint64_t referenced_bytes{0};
    uint64_t referenced_bytes_counter{0};
    uint64_t objects{0};
    uint64_t pending_objects{0};
    uint64_t stale_pending_objects{0};  // older than the pending timeout
    uint64_t pending_bytes{0};
    uint64_t pending_bytes_counter{0};
    uint64_t released_objects{0};  // released, awaiting ordinary eviction
    uint64_t released_bytes{0};
    uint64_t released_bytes_counter{0};
};
YLT_REFL(SnapshotCheckReport, nodes, nodes_with_state, tombstones, orphan_nodes,
         missing_objects, unreadable_objects, referenced_objects,
         refcount_mismatches, leaked_refs, referenced_bytes,
         referenced_bytes_counter, objects, pending_objects,
         stale_pending_objects, pending_bytes, pending_bytes_counter,
         released_objects, released_bytes, released_bytes_counter);

// lru: ids with state or kv_prefix, least recently used first.
struct SnapshotTableImage {
    std::vector<SnapshotNodeRecord> nodes;
    std::vector<std::string> lru;
    std::vector<SnapshotNamespaceSpec> registry;

    friend bool operator==(const SnapshotTableImage&,
                           const SnapshotTableImage&) = default;
};
YLT_REFL(SnapshotTableImage, nodes, lru, registry);

// Counts of non-negative values in fixed log buckets (4 per power of two,
// so a quantile is within 25%). Thread-safe; O(1) per value.
class LogHistogram {
   public:
    void Add(uint64_t v) {
        counts_[Bucket(v)].fetch_add(1, std::memory_order_relaxed);
        uint64_t max = max_.load(std::memory_order_relaxed);
        while (v > max && !max_.compare_exchange_weak(max, v)) {
        }
    }
    // The upper bound of the bucket holding quantile `q` (at most Max()).
    uint64_t Quantile(double q) const {
        uint64_t total = 0;
        for (const auto& c : counts_) total += c.load();
        if (total == 0) return 0;
        const auto rank = static_cast<uint64_t>(q * (total - 1));
        uint64_t seen = 0;
        for (size_t b = 0; b < kBuckets; ++b) {
            seen += counts_[b].load();
            if (seen > rank) return std::min(Upper(b), Max());
        }
        return Max();
    }
    uint64_t Count() const {
        uint64_t total = 0;
        for (const auto& c : counts_) total += c.load();
        return total;
    }
    uint64_t Max() const { return max_.load(); }
    void Reset() {
        for (auto& c : counts_) c.store(0);
        max_.store(0);
    }

   private:
    static constexpr size_t kBuckets = 4 * 63;
    static size_t Bucket(uint64_t v) {
        if (v < 4) return v;
        const int e = 63 - __builtin_clzll(v);
        return 4 * (e - 1) + ((v >> (e - 2)) & 3);
    }
    static uint64_t Upper(size_t b) {
        if (b < 4) return b;
        const size_t e = b / 4 + 1;
        return ((uint64_t{5} + b % 4) << (e - 2)) - 1;
    }
    std::array<std::atomic<uint64_t>, kBuckets> counts_{};
    std::atomic<uint64_t> max_{0};
};

class SnapshotTable {
   public:
    static constexpr size_t kMaxNamespaces = 4096;
    static constexpr size_t kMaxKeyPrefixes = 64;
    static constexpr size_t kMaxMatchHashes = 1 << 17;
    static constexpr uint32_t kMaxHintWalk = 256;

    struct Node {
        TenantId tenant_id;
        std::string parent;
        std::vector<std::string> keys;
        std::vector<std::string> state_keys;
        bool has_state{false};
        std::vector<std::string> aliases;
        uint64_t position{0};
        std::unordered_set<std::string> children;
        std::list<std::string>::iterator lru_it;  // state, while has_state
        bool kv_prefix{false};
        uint64_t last_used{0};  // LRU clock
        // kv_prefix, while it has no children.
        std::map<uint64_t, std::string>::iterator leaf_it;
        // Restored by a promotion and not yet seen readable.
        mutable std::atomic<bool> restored{false};
        // steady_clock ms until which LRU eviction skips it (an engine's
        // match leased it for the load). Not persisted.
        int64_t lease_until_ms{0};
        // Cost accounting of the state (not persisted).
        uint64_t state_bytes{0};
        int64_t state_since_ms{0};
        bool state_read{false};  // leased by an engine match
    };

    // States dropped so far (evicted, lost, or freed with their node).
    struct StateStats {
        uint64_t dropped{0};
        uint64_t dropped_never_read{0};
        uint64_t bytes_dropped{0};
        double byte_seconds{0};
        double byte_seconds_never_read{0};
    };

    // What a mutation did: object references to release, and the ids whose
    // record changed (state dropped or freed), for the OpLog.
    struct Effects {
        std::vector<std::pair<TenantId, std::string>> released;
        std::vector<std::string> changed;
    };

    // Whether an object of a restored node is readable yet.
    using Readable =
        std::function<bool(const TenantId&, const std::string& key)>;

    explicit SnapshotTable(size_t tombstone_cap);

    const Node* Find(const std::string& id) const;
    // The node `id` or, for an alias, the first live node listing it.
    const Node* Resolve(const std::string& id,
                        const std::string** node_id = nullptr) const;
    std::optional<SnapshotNodeRecord> RecordOf(const std::string& id) const;
    void Touch(const std::string& id);
    // `request` keys are distinct and referenced; the parent exists.
    void Insert(const SnapshotCommitRequest& request, const TenantId& tenant,
                uint64_t state_bytes = 0);
    void AttachState(const std::string& id, std::vector<std::string> state_keys,
                     uint64_t state_bytes = 0);
    // Drops `id`'s state, then frees it if it has no children (cascading).
    void DropState(const std::string& id, Effects* effects);
    // DropState for LRU eviction: the freeing is left to FreeSome, so a long
    // cascade can be split across lock holds.
    void EvictState(const std::string& id, Effects* effects);
    // Frees what EvictState left (cascading), a node costing 1 + its aliases
    // out of `budget`; returns whether some is left.
    bool FreeSome(size_t budget, Effects* effects);
    bool Freeing() const { return !to_free_.empty(); }
    // Referenced objects that were erased (tenant-scoped keys): a node
    // listing one as KV is freed with its subtree, as state loses state.
    void ObjectsLost(const std::unordered_set<std::string>& scoped_keys,
                     Effects* effects);
    // Least recently used unleased node with state or kv_prefix leaf.
    const std::string* LruVictim(int64_t now_ms) const;
    // Leases `id` until `until_ms`, giving a KV-only node back (empty) state
    // so it stays in the LRU. Returns whether it gained state.
    bool Lease(const std::string& id, int64_t until_ms);
    size_t Size() const { return nodes_.size(); }
    size_t NodesWithState() const { return lru_.size(); }
    size_t Tombstones() const { return tombstones_.size(); }
    const StateStats& Stats() const { return stats_; }

    SnapshotTableImage Export() const;
    // Replaces the table with `image`. `acquire` references a node's
    // objects all or none; a node whose parent or KV is missing is dropped,
    // one whose state is missing loses it. Restored nodes answer matches
    // only once their objects are readable. Returns the ids dropped or
    // demoted.
    std::vector<std::string> Import(
        const SnapshotTableImage& image,
        const std::function<bool(const TenantId&,
                                 const std::vector<std::string>&)>& acquire,
        Effects* effects);

    // Idempotent for the same parameters (key prefixes accumulate);
    // SNAPSHOT_REGISTRY_CONFLICT for other parameters, or a hash identity
    // other than the model key's. Returns whether the registry changed.
    tl::expected<bool, ErrorCode> Register(const SnapshotNamespaceSpec& spec);
    const SnapshotNamespaceSpec* Registered(const std::string& model_key,
                                            const std::string& ns) const;
    const std::vector<SnapshotNamespaceSpec>& Registry() const {
        return registry_;
    }
    // Deepest resume point over the model key's namespaces (ties: earliest
    // registration). A hint resolves first, walking parents and tombstones
    // to the nearest resume point the request allows; deeper candidates
    // still win. Read-only.
    SnapshotMatchResponse Match(const SnapshotMatchRequest& request,
                                const Readable& readable) const;
    uint64_t Epoch() const { return epoch_; }

   private:
    bool Ready(const Node& node, const Readable& readable) const;
    uint64_t ResolveHint(const std::string& anchor,
                         const SnapshotNamespaceSpec& spec, uint64_t top,
                         const Readable& readable,
                         SnapshotMatchResponse* response) const;
    void FreeCascade(std::string id, Effects* effects);
    void FreeSubtree(const std::string& id, Effects* effects);
    void DropStateOnly(const std::string& id, Node& node, Effects* effects);
    void EraseNode(const std::string& id, Effects* effects);
    void AddTombstone(const std::string& id, const std::string& parent);
    void EraseTombstone(const std::string& id);
    bool IsKvPrefix(const std::string& id) const;

    std::unordered_map<std::string, Node> nodes_;
    std::list<std::string> lru_;  // front: most recently used
    std::map<uint64_t, std::string> kv_leaves_;  // by last_used
    uint64_t clock_{0};
    StateStats stats_;
    // alias -> live nodes listing it, in insertion order.
    std::unordered_map<std::string, std::vector<std::string>> aliases_;
    // Freed id -> parent id, for hint walks. Soft state, oldest first out.
    std::unordered_map<std::string,
                       std::pair<std::string, std::list<std::string>::iterator>>
        tombstones_;
    std::list<std::string> tombstone_fifo_;
    std::vector<std::string> to_free_;  // EvictState'd ids not yet freed
    size_t tombstone_cap_;
    std::vector<SnapshotNamespaceSpec> registry_;
    uint64_t epoch_;
    mutable std::atomic<size_t> restored_{0};
};

}  // namespace mooncake
