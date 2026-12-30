#pragma once

// The tree of prefix snapshots of one namespace. A snapshot is a point a
// request can resume from: its state objects, and the KV objects added since
// its parent. It is usable while its states and the KV of its whole chain are
// readable.
//
// The index only knows names. It holds no object, so eviction needs nothing
// from it: the caller asks the object route what is still readable. Its lock
// is a leaf, held for tree and hash map work only.

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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

    // Adds `snapshot`, or replaces the one with its id. False, changing
    // nothing, if the parent is unknown or below the snapshot.
    bool Commit(PrefixSnapshot snapshot);

    // The chain, root first, of the deepest known candidate before `limit`
    // that is not in `skip`; empty if there is none. `ids` packs candidates of
    // `id_size` bytes, shallow to deep.
    [[nodiscard]] std::vector<Step> Chain(
        std::string_view ids, size_t id_size, size_t limit,
        const std::unordered_set<Ref>& skip = {}) const;

    // Whether this state belongs to a snapshot that is not superseded. A tip is
    // superseded while it has exactly one child: the chain has moved on. With a
    // second child it is a fork point, which requests come back to.
    [[nodiscard]] bool Needed(std::string_view state_key) const;

    // The next snapshot of a walk over all of them that never ends, or null
    // if it has children.
    [[nodiscard]] Ref NextLeaf();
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

    const Node* Find(std::string_view id) const;
    void Count(Node& node, bool needed);
    void Recount(Node& node) {
        Count(node, !(node.snapshot->tip && node.children == 1));
    }

    mutable std::shared_mutex lock_;
    // References to nodes stay valid as others come and go.
    std::unordered_map<std::string, Node, TransparentStringHash,
                       std::equal_to<>>
        nodes_;
    std::list<Node*> walk_;
    // How many snapshots that are not superseded have each state.
    std::unordered_map<std::string, uint32_t, TransparentStringHash,
                       std::equal_to<>>
        needed_;
};

}  // namespace metadata
}  // namespace mooncake
