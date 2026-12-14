#pragma once

// Prefix index: parent-linked reference nodes over ordinary objects, and a
// longest-prefix match over caller-chosen ids. Off unless the master runs
// with --enable_prefix_index. Model, invariant and eviction rules:
// docs/source/design/store/prefix-index.md.
//
// Locks: lock_ is a writer-preferring shared lock; matches take it shared,
// everything else exclusive. An exclusive hold runs steps until
// Options::hold_budget has passed, so it lasts at most the budget plus one
// step. A step commits one node, drops one tail, frees one child link or one
// reference of a node being freed, unlinks one node of a retired index,
// re-files one victim, or handles one lost object (which drops every node
// that uses it). Objects and EvictionRound callbacks run under lock_ and take
// object key locks: lock_ comes before MasterService's master_state_mutex_.
// lost_mutex_ and tenants_mutex_ are leaves.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <ylt/struct_pack.hpp>
#include <ylt/util/tl/expected.hpp>

#include "common/transparent_string_hash.h"
#include "mutex.h"
#include "tenant_id.h"
#include "types.h"

namespace mooncake {

// What makes a node resumable (a match answer). The candidates of one match
// are ids along one chain, shallow to deep.
enum class PrefixResume : uint8_t {
    // Any live node, or an alias of one. Each candidate must be a node or
    // an alias of one, the next below the one before it; liveness is then
    // monotone and a match binary-searches. Other candidate lists get a
    // live but possibly not the deepest answer.
    kNode = 0,
    // A node with a tail (its tail objects are referenced; an empty tail
    // counts). Candidates may also name positions that are not nodes: a
    // match scans down from the deepest, at most kMaxPrefixTailScan of them.
    kTail = 1,
};

// Per-index options, fixed at creation. Later fields must be trailing
// struct_pack::compatible<> fields, so older peers still read the struct.
struct PrefixIndexOptions {
    PrefixResume resume = PrefixResume::kNode;
};
YLT_REFL(PrefixIndexOptions, resume);

// Limits, in bytes or entries.
inline constexpr size_t kMaxPrefixIndexNameSize = 256;
inline constexpr size_t kMaxPrefixCompatTokenSize = 4096;
inline constexpr size_t kMaxPrefixIdSize = 4096;
inline constexpr size_t kMaxPrefixMatchBytes = size_t{8} << 20;
inline constexpr size_t kMaxPrefixTailScan = 4096;
inline constexpr size_t kMaxPrefixIndexesPerTenant = 64;
// Nodes of one tenant's indexes, freed ones excluded.
inline constexpr size_t kMaxPrefixNodesPerTenant = size_t{1} << 20;
// keys + tail_keys + aliases of one node.
inline constexpr size_t kMaxPrefixNodeEntries = 2048;
// All the strings of one commit call.
inline constexpr size_t kMaxPrefixCommitBytes = size_t{16} << 20;

// What a resumable node is to its chain. Sticky: once any commit names a
// node a checkpoint, it stays one while it lives.
enum class PrefixNodeKind : uint8_t {
    // A point other chains fork from: its tail is never superseded.
    kCheckpoint = 0,
    // The latest end of one chain: once it has exactly one child, the chain
    // has moved on and its tail is superseded.
    kTip = 1,
};

// Later fields must be trailing struct_pack::compatible<> fields.
struct PrefixNodeCommit {
    std::string id;
    std::string parent;  // "" for a root; may name an alias of its node
    std::vector<std::string> keys;
    std::vector<std::string> tail_keys;  // kTail only
    // kNode only: ids of earlier positions this node's keys cover, each as
    // long as `id`. A match on one resolves to this node.
    std::vector<std::string> aliases;
    // kTail only. False commits a segment of a step longer than
    // kMaxPrefixNodeEntries: a node without a tail (`tail_keys` empty) that
    // no match returns. A segment that ends the call without a committed
    // child is dropped then; otherwise it goes with the step's last node.
    bool resumable = true;
    // Unset (an older client): kCheckpoint.
    struct_pack::compatible<PrefixNodeKind, 1> kind;
};
YLT_REFL(PrefixNodeCommit, id, parent, keys, tail_keys, aliases, resumable,
         kind);

// Later fields must be trailing struct_pack::compatible<> fields.
struct PrefixMatchResult {
    // Index of the deepest resumable candidate, -1 if none.
    int32_t deepest_index{-1};
};
YLT_REFL(PrefixMatchResult, deepest_index);

class PrefixIndexManager {
   public:
    // The object store the index references objects in (MasterService).
    class Objects {
       public:
        virtual ~Objects() = default;
        // Marks the tenant's object `key` referenced if it exists with a
        // complete replica, and returns its size; nullopt otherwise. Called
        // only for a key no node references.
        virtual std::optional<uint64_t> Reference(const TenantId& tenant,
                                                  const std::string& key) = 0;
        enum class ReleaseMode : uint8_t {
            // A failed commit takes back its reference: a pending put stays
            // pending, so a retry still finds it.
            kUndo,
            // A node let go: the object is an ordinary one again.
            kRelease,
        };
        // The last node let go of `key`: clears the mark if the object under
        // the key still has it.
        virtual void Release(const TenantId& tenant, const std::string& key,
                             ReleaseMode mode) noexcept = 0;
    };

    // One eviction round on the object store's side.
    class EvictionRound {
       public:
        // As Release(kRelease), and the object's memory goes as ordinary
        // eviction would take it (pins, leases, offload and replica
        // references respected). Returns the memory the object held: freed,
        // queued for offload or kept, it is no longer the index's.
        virtual uint64_t Evict(const TenantId& tenant,
                               const std::string& key) noexcept = 0;

       protected:
        ~EvictionRound() = default;
    };

    struct Options {
        // How long a leasing match keeps its hit from eviction.
        std::chrono::milliseconds lease_ttl{5000};
        // Exclusive holds end after about this long (at least one step).
        std::chrono::microseconds hold_budget{500};
        // Nodes one tenant's indexes may hold; tests lower it.
        uint64_t max_tenant_nodes = kMaxPrefixNodesPerTenant;
        // Steady clock in ms; tests replace it.
        std::function<int64_t()> now_ms{};
    };

    struct Stats {
        uint64_t indexes = 0;
        uint64_t nodes = 0;
        uint64_t tails = 0;
        uint64_t referenced_objects = 0;
        uint64_t referenced_bytes = 0;
    };

    // What an eviction round let go of: victims, and the objects and
    // memory that went with them (EvictionRound::Evict).
    struct Evicted {
        uint64_t victims = 0;
        uint64_t superseded = 0;  // of the victims
        uint64_t objects = 0;
        uint64_t bytes = 0;
    };
    // Victims a round takes whose objects hold no memory (shared with other
    // nodes, on disk only, or lost) before it gives up.
    static constexpr uint64_t kMaxBarrenVictims = 64;

    PrefixIndexManager(Objects& objects, Options options);
    ~PrefixIndexManager();
    PrefixIndexManager(const PrefixIndexManager&) = delete;
    PrefixIndexManager& operator=(const PrefixIndexManager&) = delete;

    // Idempotent for the same options and token; PREFIX_INDEX_CONFLICT for
    // others, PREFIX_INDEX_LIMIT past kMaxPrefixIndexesPerTenant.
    ErrorCode Create(const TenantId& tenant, const std::string& name,
                     const std::string& compat_token,
                     const PrefixIndexOptions& options);
    // Drops every index of `tenant` (all with null) and returns once their
    // objects are released: for a forced remove-all.
    void DropTenant(const TenantId* tenant);
    // Whether `tenant` has an index. Leaf lock only: callable under object
    // key locks.
    bool HasIndex(const TenantId& tenant) const;

    // Commits in order; each node is atomic and fail-closed: every key must
    // be an object of the tenant with a complete replica (an unfinished put
    // does not count), else OBJECT_NOT_FOUND and nothing changes. A new node
    // past Options::max_tenant_nodes fails with PREFIX_INDEX_LIMIT. The parent
    // must live (else
    // PREFIX_INDEX_PARENT_NOT_FOUND), so a failure also fails the nodes
    // below it in the batch. A node that exists is touched (ranked as read,
    // not leased) if resumable, or gets `tail_keys` as its tail (kTail); its
    // other fields are ignored, but a kCheckpoint `kind` marks it a
    // checkpoint. INVALID_PARAMS for the whole call past
    // kMaxPrefixCommitBytes.
    tl::expected<std::vector<ErrorCode>, ErrorCode> CommitBatch(
        const TenantId& tenant, const std::string& name,
        const std::vector<PrefixNodeCommit>& nodes);
    // The deepest resumable one of `packed_ids`: candidates of `id_size`
    // bytes each, back to back, shallow to deep (none: only the index
    // check). `lease` keeps the hit from eviction for the lease TTL (a load
    // follows); without it nothing changes.
    tl::expected<PrefixMatchResult, ErrorCode> Match(
        const TenantId& tenant, const std::string& name,
        std::string_view packed_ids, size_t id_size, bool lease);

    // Evicts victims of `tenant`'s indexes (all with null), through `round`,
    // until their objects held `goal_bytes` of memory, no unleased victim is
    // left, or kMaxBarrenVictims victims held none. Waits for its own
    // victims' frees only.
    Evicted Evict(const TenantId* tenant, uint64_t goal_bytes,
                  EvictionRound& round);
    // One hold of pending work (lost objects, frees), then publishes the
    // gauges; for a periodic caller. True once nothing is pending.
    bool Maintain();
    // A referenced object was erased underneath. Leaf lock only: callable
    // under object key locks.
    void ObjectLost(const TenantId& tenant, const std::string& key);

    Stats GetStats() const;

   private:
    using Clock = std::chrono::steady_clock;
    struct Index;
    struct Node;
    struct RefEntry;
    struct Round;
    using RefMap = std::unordered_map<std::string, RefEntry,
                                      TransparentStringHash, std::equal_to<>>;
    using Ref = RefMap::value_type*;
    using NodeMap = std::unordered_map<std::string, Node, TransparentStringHash,
                                       std::equal_to<>>;
    using VictimMap = std::multimap<int64_t, Node*>;
    struct AliasOwner {
        Node* node;
        uint32_t pos;  // in node->aliases
    };
    using AliasMap = std::unordered_map<std::string, std::vector<AliasOwner>,
                                        TransparentStringHash, std::equal_to<>>;

    // A node's reference to an object, and its slot in the object's users.
    struct Hold {
        Ref ref;
        uint32_t slot;
    };
    struct User {
        Node* node;
        uint32_t pos;  // in node->keys, or node->tail
        bool tail;
    };
    struct RefEntry {
        std::vector<User> users;
        uint64_t bytes = 0;
        // Erased underneath: its users go, and nothing is released.
        bool lost = false;
    };

    enum class Filed : uint8_t { kNo, kVictim, kLeased };

    struct Node {
        Index* index = nullptr;
        const std::string* id = nullptr;  // the key in index->nodes
        Node* parent = nullptr;
        uint32_t child_slot = 0;      // in parent->children
        std::vector<Node*> children;  // live ones
        std::vector<Hold> keys;
        std::vector<Hold> tail;
        struct AliasSlot {
            AliasMap::value_type* entry;
            uint32_t slot;  // in entry->second
        };
        std::vector<AliasSlot> aliases;
        bool has_tail = false;
        bool tip = false;     // PrefixNodeKind::kTip
        bool doomed = false;  // in doomed_, out of index->nodes
        Filed filed = Filed::kNo;
        // Doomed by this eviction round: its objects go through it.
        Round* round = nullptr;
        VictimMap::iterator victim_it;  // in index->victims or ->leased
        // Steady ms, raised under the shared lock (only ever up).
        std::atomic<int64_t> rank{0};
        std::atomic<int64_t> lease_until{0};
    };

    struct Index {
        TenantId tenant;
        PrefixIndexOptions options;
        std::string compat_token;
        NodeMap nodes;
        // alias -> live nodes listing it, in no order.
        AliasMap aliases;
        // The victim order. kTail: nodes with a tail; kNode: leaves. Keyed by
        // VictimKey when filed: a key below it is stale, re-keyed when the
        // scan meets it. A node the scan finds leased waits in `leased`,
        // keyed by lease_until, until the lease runs out.
        VictimMap victims;
        VictimMap leased;
        // Dropped: unreachable by name, its nodes freed in steps.
        bool retired = false;
    };

    // An Evict call: its victims' frees go through `objects` and count here.
    struct Round {
        EvictionRound& objects;
        Evicted evicted;
        uint64_t doomed = 0;  // its nodes not freed yet
    };

    class ExclusiveHold;
    class SharedHold;

    int64_t NowMs() const { return options_.now_ms(); }
    Index* FindLocked(const TenantId& tenant, std::string_view name) const
        REQUIRES_SHARED(lock_);
    static Node* Resolve(const Index& index, std::string_view id);
    ErrorCode CommitLocked(Index& index, const PrefixNodeCommit& commit,
                           int64_t now) REQUIRES(lock_);
    // Dooms the segments of a commit call left without a child.
    void DropOpenSegments(const TenantId& tenant, const std::string& name,
                          const std::vector<PrefixNodeCommit>& nodes,
                          const std::vector<ErrorCode>& results);
    // References `keys` for `node`, all or none.
    bool Acquire(Node& node, const std::vector<std::string>& keys, bool tail)
        REQUIRES(lock_);
    // Lets go of `node`'s last key (or tail object): through `round` if
    // set, else with `mode`.
    void ReleaseLast(Node& node, bool tail, Objects::ReleaseMode mode,
                     Round* round = nullptr) REQUIRES(lock_);
    // Adds `delta` to the node count of `index`'s tenant.
    void CountNodes(const Index& index, int64_t delta) REQUIRES(lock_);
    // Below every rank, so superseded tails come first across indexes.
    static constexpr int64_t kSupersededKey =
        std::numeric_limits<int64_t>::min() / 2;
    static bool Superseded(const Node& node);
    // The node's key in index->victims: its rank, offset if superseded.
    static int64_t VictimKey(const Node& node);
    void File(Node& node) REQUIRES(lock_);
    // Re-keys a filed victim whose supersession may have changed.
    void Refile(Node& node) REQUIRES(lock_);
    void Unfile(Node& node) REQUIRES(lock_);
    void UnlinkAliases(Node& node) REQUIRES(lock_);
    void DropTail(Node& node, Round* round) REQUIRES(lock_);
    // Moves `node` out of its index into doomed_, and the ancestors that
    // leaves behind (kTail: no tail, no children).
    void Doom(Node& node, Round* round) REQUIRES(lock_);
    // The unleased victim of lowest rank in `index`, if any. Re-files the
    // stale and leased entries it meets until `deadline` (at least one);
    // sets `*late` if it stopped there.
    Node* VictimIn(Index& index, int64_t now, Clock::time_point deadline,
                   bool* late) REQUIRES(lock_);
    // The unleased victim of lowest key among `tenant`'s (all) indexes.
    Node* VictimLocked(const TenantId* tenant, int64_t now,
                       Clock::time_point deadline, bool* late) REQUIRES(lock_);
    // Lost objects, doomed nodes and retired indexes, a step at a time: at
    // least one, then until `deadline`. True once nothing is left.
    bool DrainLocked(Clock::time_point deadline) REQUIRES(lock_);
    // One step of the drain; false when there is nothing to do.
    bool DrainStep() REQUIRES(lock_);
    // One step freeing the doomed node on top; false when there is none.
    bool FreeStep() REQUIRES(lock_);
    // Unlinks `index`; its nodes are freed in drain steps. Its victim and
    // alias maps go to `husks` (reserved), destroyed after the hold.
    void Retire(std::unique_ptr<Index> index, std::vector<Index>& husks)
        REQUIRES(lock_);
    void PublishLocked() REQUIRES_SHARED(lock_);
    void CountIndex(const TenantId& tenant, int delta);
    // Holds the lock in turns until DrainLocked is done.
    void DrainAll();

    Objects& objects_;
    const Options options_;

    mutable WriterPreferringSharedMutex lock_;
    // By tenant-scoped name.
    std::unordered_map<std::string, std::unique_ptr<Index>> indexes_
        GUARDED_BY(lock_);
    RefMap refs_ GUARDED_BY(lock_);  // by tenant-scoped key
    std::vector<NodeMap::node_type> doomed_ GUARDED_BY(lock_);
    std::vector<std::unique_ptr<Index>> retired_ GUARDED_BY(lock_);
    uint64_t nodes_ GUARDED_BY(lock_) = 0;  // not freed yet
    uint64_t tails_ GUARDED_BY(lock_) = 0;
    uint64_t referenced_bytes_ GUARDED_BY(lock_) = 0;
    // Nodes not freed yet, by tenant.
    std::unordered_map<std::string, uint64_t> tenant_nodes_ GUARDED_BY(lock_);

    Mutex lost_mutex_;  // leaf
    std::unordered_set<std::string> lost_ GUARDED_BY(lost_mutex_);
    // Lost, doomed or retired work is waiting.
    std::atomic<bool> pending_work_{false};

    mutable SharedMutex tenants_mutex_;  // leaf
    // Indexes per tenant.
    std::unordered_map<std::string, uint32_t> tenant_indexes_
        GUARDED_BY(tenants_mutex_);
};

}  // namespace mooncake
