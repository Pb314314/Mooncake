#pragma once

// Snapshot tree on the master: resume-point nodes over ordinary objects.
//
// A node has a parent ("" for a root), its delta KV keys (blocks since the
// parent), state keys (may be empty) and a token position. Invariant: a node
// exists only while its own and all its ancestors' delta KV are referenced,
// and has state (is a resume point) only while its state keys are referenced
// too. A node with neither state nor children is freed, cascading upwards.
// A kv_prefix node always resumes: LRU eviction frees its leaves only, one
// at a time, and never cascades into a kv_prefix parent. A use of a
// kv_prefix node moves only its own clock; a freed node passes its clock to
// its parent, so a kv_prefix node that becomes a leaf is ordered as if every
// use had touched its whole chain. TouchDeferred moves states the same way
// from the shared lock: it takes their clocks and queues them, and the next
// mutation applies the queue first.
// Clocks are ranks: the LRU victim is the unleased state or kv_prefix leaf of
// lowest rank. RankMode says what a use ranks at; every mode only ever raises
// a rank, so the max a freed node passes up and the lazily re-keyed leaves
// stay valid.
// MasterService keeps the per-object refcounts (ObjectMetadata) and
// serializes mutations; const methods may run under a shared lock.

#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <ylt/struct_pack.hpp>

#include "tenant_id.h"
#include "types.h"

namespace mooncake {

// Appends `bytes` as lowercase hex.
inline void AppendHex(std::string& out, std::string_view bytes) {
    static constexpr char kDigits[] = "0123456789abcdef";
    for (unsigned char c : bytes) {
        out.push_back(kDigits[c >> 4]);
        out.push_back(kDigits[c & 15]);
    }
}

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
    std::vector<std::string> state_keys;  // none for kv_prefix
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
    // The first hash sent is block hash_offset. Positions below the first
    // sent hash are reached only through the hint: m_tokens is the deepest
    // match if hint_used is "resolved" or "deeper", else possibly short
    // (resend with hash_offset 0).
    uint64_t hash_offset{0};
    // Tokens an earlier match of the session returned (0: none). Its node
    // id comes from this request's hashes, so an edited prompt misses it.
    uint64_t hint_position{0};
    // Lease the hit for the load (engines; ignored by POST /snapshot/match).
    bool touch{false};
};
YLT_REFL(SnapshotMatchRequest, model_key, hash_algo, hash_block_size, none_hash,
         block_hashes, num_tokens, hash_offset, hint_position, touch);

struct SnapshotMatchResponse {
    // 0, SNAPSHOT_MODEL_NOT_REGISTERED, SNAPSHOT_HASH_MISMATCH or
    // INVALID_PARAMS.
    int32_t error{0};
    uint64_t m_tokens{0};  // 0: no resume point
    std::string snapshot_id;
    std::string ns;
    uint64_t epoch{0};      // changes when a master starts or is promoted
    std::string hint_used;  // resolved | walked | deeper | fallback | ""
};
YLT_REFL(SnapshotMatchResponse, error, m_tokens, snapshot_id, ns, epoch,
         hint_used);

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

// lru: ids with state or kv_prefix, least recently used first.
struct SnapshotTableImage {
    std::vector<SnapshotNodeRecord> nodes;
    std::vector<std::string> lru;
    std::vector<SnapshotNamespaceSpec> registry;

    friend bool operator==(const SnapshotTableImage&,
                           const SnapshotTableImage&) = default;
};
YLT_REFL(SnapshotTableImage, nodes, lru, registry);

class SnapshotTable {
   public:
    // What a use ranks a node at (MasterService sets it from
    // --snapshot_rank_mode, default kReadDeadline):
    //   kReadDeadline: steady clock ms. A commit ranks at its time, a match
    //     (and a re-commit of a node with state, for that node alone: the
    //     store leases a key put again, not its prefix) at its time + ttl,
    //     the KV lease a read grants. As the KV lease index, which evicts
    //     never-read objects first: a fresh unread commit goes before a
    //     prefix read within the last ttl. Uses within one ms rank alike
    //     (states that tie go in last-use order); the ttl is capped at
    //     kMaxReadTtlMs.
    //   kClock: the next value of a logical clock, commit or match alike.
    // A restore ranks the image's nodes in its LRU order (1, 2, ... in
    // kReadDeadline), below any later use: no read credit survives it, as
    // leases are not persisted either.
    enum class RankMode { kClock, kReadDeadline };
    static constexpr uint64_t kMaxReadTtlMs = uint64_t{1} << 62;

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
        // State, while has_state.
        std::multimap<uint64_t, std::string>::iterator lru_it;
        bool kv_prefix{false};
        // Freed by the ObjectsLostSome in progress, with its subtree.
        bool doomed{false};
        // Its state is to be dropped by the ObjectsLostSome in progress.
        bool state_lost{false};
        uint64_t last_used{0};  // `state`: LRU clock (rank) of the state
        // Clock of the last use of this node or of a descendant freed since:
        // a kv_prefix node's LRU clock. Raised under the shared lock (see
        // TouchShared).
        mutable std::atomic<uint64_t> subtree_used{0};
        // kv_prefix, while it has no children.
        std::multimap<uint64_t, std::string>::iterator leaf_it;
        // Restored by a promotion and not yet seen readable.
        mutable std::atomic<bool> restored{false};
        // steady_clock ms until which LRU eviction skips it (an engine's
        // match leased it for the load). Not persisted. Raised under the
        // shared lock (see Lease), read under the exclusive one.
        mutable std::atomic<int64_t> lease_until_ms{0};
        size_t slot{0};  // in order_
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

    // `deferred_touches`: queue slots of TouchDeferred (0: none).
    explicit SnapshotTable(size_t tombstone_cap, size_t deferred_touches = 0);

    // Before any node exists (kClock until set). `now_ms`: the steady clock
    // (in ms) unless set.
    void SetRankMode(RankMode mode, uint64_t read_ttl_ms,
                     std::function<int64_t()> now_ms = nullptr);
    RankMode rank_mode() const { return rank_mode_; }

    const Node* Find(const std::string& id) const;
    // The node `id` or, for an alias, the first live node listing it.
    const Node* Resolve(const std::string& id,
                        const std::string** node_id = nullptr) const;
    std::optional<SnapshotNodeRecord> RecordOf(const std::string& id) const;
    // Marks `id` and its ancestors recently used, `id` newest. vLLM's HBM
    // snapshot cache touches the same nodes for a finished full-attention
    // request, but ranks them when the request's pin is released (block
    // mode's order); the master holds no pins, so a use ranks as it happens
    // (under kReadDeadline: a match at its time + the read lease ttl, which
    // is what protects it, a commit at its time).
    // `read`: the use is a match (see RankMode), not a commit.
    void Touch(const std::string& id, bool read = false);
    // Marks `id` alone recently used. vLLM's HBM snapshot cache touches the
    // same node for a hybrid state, ranked when its pin is released (see
    // Touch for the master's rank).
    void TouchNode(const std::string& id, bool read = false);
    // A match's Touch (TouchNode if `node_only`) of a kv_prefix `id` whose
    // ancestors hold no state (any kv_prefix `id` if `node_only`), under the
    // shared lock; returns false (touching nothing) for any other `id`.
    bool TouchShared(const std::string& id, bool node_only = false) const;
    // A match's Touch under the shared lock: the clocks are taken now, and
    // the states they move are queued until the next mutation or Export,
    // which applies them first, so victims and their order are Touch's.
    // Returns false (touching nothing) if the queue has no room for the
    // chain's states.
    bool TouchDeferred(const std::string& id) const;
    // `request` keys are distinct and referenced; the parent exists.
    void Insert(const SnapshotCommitRequest& request, const TenantId& tenant);
    void AttachState(const std::string& id,
                     std::vector<std::string> state_keys);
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
    // ObjectsLost a step at a time, a node scanned or freed costing 1 + its
    // keys out of `budget`; returns whether some is left. Call with the same
    // keys until it returns false. Other mutations may run between steps if
    // they reference no lost key and insert under no Doomed node. A drain
    // scans each node it started with once, then frees the nodes it found
    // losing KV with their subtrees: inserts add work only by going under
    // such a node before the scan reaches it.
    bool ObjectsLostSome(const std::unordered_set<std::string>& scoped_keys,
                         size_t budget, Effects* effects);
    // `id` or an ancestor is a node the ObjectsLostSome in progress has
    // found losing KV: it goes with that node's subtree. Matches skip it,
    // and the states it has found lost.
    bool Doomed(const std::string& id) const;
    // Frees every node of namespace `ns` that `tenant` committed, with its
    // subtree; returns how many nodes went.
    size_t Clear(const std::string& ns, const TenantId& tenant,
                 Effects* effects);
    // Least recently used unleased node with state or kv_prefix leaf.
    const std::string* LruVictim(int64_t now_ms);
    // Leases `id`, a match's hit (so it has state or is kv_prefix), until
    // at least `until_ms`. Safe under the shared lock.
    void Lease(const std::string& id, int64_t until_ms) const;
    size_t Size() const { return nodes_.size(); }
    size_t NodesWithState() const { return lru_.size(); }
    size_t Tombstones() const { return tombstones_.size(); }

    SnapshotTableImage Export();
    // Replaces the table with `image`. `acquire` references a node's
    // objects all or none; a node whose namespace, parent or KV is missing
    // is dropped, one whose state is missing loses it. Restored nodes answer
    // matches only once their objects are readable. Returns the ids dropped or
    // demoted.
    std::vector<std::string> Import(
        const SnapshotTableImage& image,
        const std::function<bool(const TenantId&,
                                 const std::vector<std::string>&)>& acquire,
        Effects* effects);

    // Idempotent for the same parameters; SNAPSHOT_REGISTRY_CONFLICT for
    // other parameters (key prefixes too: a namespace names one key
    // layout), or a hash identity other than the model key's. Returns
    // whether the registry changed.
    tl::expected<bool, ErrorCode> Register(const SnapshotNamespaceSpec& spec);
    const SnapshotNamespaceSpec* Registered(const std::string& model_key,
                                            const std::string& ns) const;
    // The registration of `id`'s namespace (`ns` + "/" + ...), or null.
    const SnapshotNamespaceSpec* NamespaceOf(const std::string& id) const;
    bool IsKvPrefix(const std::string& id) const;
    const std::vector<SnapshotNamespaceSpec>& Registry() const {
        return registry_;
    }
    // Deepest resume point over the model key's namespaces (ties: earliest
    // registration). A hint resolves first, walking parents and tombstones
    // to the nearest resume point the request allows; deeper candidates
    // still win. Read-only.
    SnapshotMatchResponse Match(const SnapshotMatchRequest& request,
                                const Readable& readable) const;

   private:
    // The rank of a use now (kClock: takes the next clock value).
    uint64_t UseRank(bool read) const;
    // Raises a state's rank to `rank` and refiles it in lru_ (kClock: sets
    // it, ranks only grow there).
    void RankState(Node& node, uint64_t rank);
    void InsertAt(const SnapshotCommitRequest& request, const TenantId& tenant,
                  uint64_t rank);
    bool Ready(const Node& node, const Readable& readable) const;
    bool Doomed(const Node& node) const;
    // `*missed`: the anchor itself is not a resume point. `hashes` start at
    // block `offset`.
    uint64_t ResolveHint(const std::string& anchor,
                         const SnapshotNamespaceSpec& spec,
                         std::string_view hashes, uint64_t offset, uint64_t top,
                         const Readable& readable,
                         SnapshotMatchResponse* response, bool* missed) const;
    // A use of `node` alone: a state's clock or a kv_prefix node's.
    void TouchOne(Node& node, bool read);
    // Applies TouchDeferred's queue, oldest clock first. Every mutation
    // calls it first, so a queued node is alive and has state.
    void ApplyDeferredTouches();
    void FreeCascade(std::string id, Effects* effects);
    void FreeSubtree(const std::string& id, Effects* effects);
    void DropStateOnly(const std::string& id, Node& node, Effects* effects);
    void EraseNode(const std::string& id, Effects* effects);
    void MoveSlot(size_t from, size_t to);
    void AddTombstone(const std::string& id, const std::string& parent);
    void EraseTombstone(const std::string& id);

    std::unordered_map<std::string, Node> nodes_;
    // States by last_used, least recently used first.
    std::multimap<uint64_t, std::string> lru_;
    // By subtree_used when entered: a use since makes the key stale (lower),
    // and LruVictim re-keys stale entries it reaches.
    std::multimap<uint64_t, std::string> kv_leaves_;
    mutable std::atomic<uint64_t> clock_{0};
    // alias -> live nodes listing it, in insertion order.
    std::unordered_map<std::string, std::vector<std::string>> aliases_;
    // Freed id -> parent id, for hint walks. Soft state, oldest first out.
    std::unordered_map<std::string,
                       std::pair<std::string, std::list<std::string>::iterator>>
        tombstones_;
    std::list<std::string> tombstone_fifo_;
    std::vector<std::string> to_free_;  // EvictState'd ids not yet freed
    // Every node's entry, in no order; EraseNode keeps the first
    // lost_unscanned_, the nodes the drain in progress has yet to scan, in
    // front, so inserts and erases never make it scan a node twice.
    std::vector<std::pair<const std::string, Node>*> order_;
    // ObjectsLostSome: whether a drain is in progress, the nodes it found
    // losing KV (doomed), then state, the next of them to free, and the
    // subtree being freed (post-order stack) with its root's parent.
    bool lost_active_{false};
    size_t lost_unscanned_{0}, lost_next_{0};
    std::vector<std::string> lost_kv_, lost_state_;
    std::vector<std::pair<std::string, bool>> lost_stack_;
    std::string lost_parent_;
    size_t tombstone_cap_;
    std::vector<SnapshotNamespaceSpec> registry_;
    uint64_t epoch_;
    mutable std::atomic<size_t> restored_{0};
    // TouchDeferred's queue: a state and the clock of its touch. Holders of
    // the shared lock claim slots through deferred_size_ and fill them;
    // ApplyDeferredTouches reads and empties them under the exclusive lock.
    // A slot claimed past the end, or by a chain that did not fit, stays
    // empty (null).
    struct DeferredTouch {
        const Node* node{nullptr};
        uint64_t clock{0};
        uint64_t rank{0};  // kClock: the clock
    };
    mutable std::vector<DeferredTouch> deferred_;
    mutable std::atomic<size_t> deferred_size_{0};
    RankMode rank_mode_{RankMode::kClock};
    uint64_t read_ttl_ms_{0};
    std::function<int64_t()> now_ms_;
};

}  // namespace mooncake
