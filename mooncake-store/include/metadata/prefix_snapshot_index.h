#pragma once

// The tree of prefix snapshots of one namespace. A snapshot is a point a
// request can resume from: its state objects, and the KV objects added since
// its parent. It is usable while its states and the KV of its whole chain are
// readable.
//
// The index only knows names. It holds no object, so eviction needs nothing
// from it: the caller asks the object route what is still readable. Its locks
// are leaves. The one of the tree is never held for work per state.

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/incremental_node_map.h"
#include "common/transparent_string_hash.h"
#include "rpc_types.h"

namespace mooncake {
namespace metadata {

class PrefixSnapshotIndex {
   public:
    using Ref = std::shared_ptr<const PrefixSnapshot>;
    // One snapshot of a chain, and its place among the candidates asked for
    // (-1: not one of them).
    struct Step {
        Ref snapshot;
        int32_t candidate;
    };

    struct Committed {
        // Snapshots for whose states the caller has to ask Needed() again, the
        // committed one among them.
        std::vector<Ref> changed;
        // Snapshots without children, for the caller to check and erase if
        // they are dead. Over many commits every such snapshot has its turn.
        std::vector<Ref> leaves;
    };
    // Adds `snapshot`, or replaces the one with its id. Null, with nothing
    // changed, if the parent is unknown or below the snapshot.
    [[nodiscard]] std::optional<Committed> Commit(PrefixSnapshot snapshot);

    // The chain, root first, of the deepest known candidate before `limit`
    // that is not in `skip`; empty if there is none. `ids` packs candidates of
    // `id_size` bytes, shallow to deep.
    [[nodiscard]] std::vector<Step> Chain(
        std::string_view ids, size_t id_size, size_t limit,
        const std::unordered_set<Ref>& skip = {}) const;

    // Whether this state belongs to a snapshot that is not superseded. A tip is
    // superseded while it has exactly one child: the chain has moved on. With a
    // second child it is a fork point, which requests come back to.
    // Up to date for a state once the calls that changed its snapshots return.
    [[nodiscard]] bool Needed(std::string_view state_key) const;

    // Drops `leaf` unless it was replaced or got a child. Returns its parent
    // if it was dropped and had one.
    Ref EraseLeaf(const Ref& leaf);

    [[nodiscard]] size_t Size() const;

   private:
    struct Node {
        Ref snapshot;
        Node* parent = nullptr;
        uint32_t children = 0;
        bool counted = false;  // in needed_
        std::list<Node*>::iterator walk;
    };
    // Rehashes in steps, not in one pause, and keeps nodes in place.
    template <typename Value>
    using Map = IncrementalNodeMap<std::string, Value, TransparentStringHash>;
    // Snapshots to add to the counts of their states (1) or to take off (-1).
    using Changes = std::vector<std::pair<Ref, int32_t>>;
    struct NeededShard {
        std::mutex lock;
        Map<int32_t> counts;
    };

    const Node* Find(std::string_view id) const;
    static void Count(Node& node, bool needed, Changes& changes);
    static void Recount(Node& node, Changes& changes) {
        Count(node, !(node.snapshot->tip && node.children == 1), changes);
    }
    // Outside lock_. Sums do not depend on the order of racing calls; a count
    // may pass below zero on the way. Adds first, so a state that stays needed
    // never looks unneeded.
    void Apply(const Changes& changes);
    NeededShard& ShardOf(std::string_view state_key) const {
        return needed_[TransparentStringHash{}(state_key) % needed_.size()];
    }

    mutable std::shared_mutex lock_;
    Map<Node> nodes_;
    std::list<Node*> walk_;
    // How many snapshots that are not superseded have each state.
    mutable std::array<NeededShard, 64> needed_;
};

}  // namespace metadata
}  // namespace mooncake
