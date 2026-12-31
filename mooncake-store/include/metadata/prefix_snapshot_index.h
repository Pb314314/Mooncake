#pragma once

// The tree of prefix snapshots of one namespace. A snapshot is a point a
// request can resume from: its state objects, and the KV objects added since
// its parent. It is usable while its states and the KV of its whole chain are
// readable.
//
// The index only knows names. It holds no object, so eviction needs nothing
// from it: the caller asks the object route what is still readable. What the
// shape of the tree means for eviction is SnapshotEvictionPolicy's business.
// Its lock is a leaf.

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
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
    // How many children a snapshot had and has. Null: it is not in the tree.
    // Equal: it was committed again, perhaps with states stored anew.
    // The policy counts these, so each has to reach it once.
    struct Change {
        Ref snapshot;
        std::optional<uint32_t> before;
        std::optional<uint32_t> after;
    };
    struct Committed {
        std::vector<Change> changes;
        // Snapshots without children, for the caller to check and erase if
        // objects of them are gone. Over many commits each has its turn.
        std::vector<Ref> leaves;
    };
    // Adds `snapshot` below its parent, for good: a known id keeps its place
    // and is only reported again. Null if the parent is unknown.
    [[nodiscard]] std::optional<Committed> Commit(PrefixSnapshot snapshot);

    // The known ones of the candidates from `first` on, deepest first, each
    // with its place among them. `ids` packs candidates of `id_size` bytes,
    // shallow to deep.
    [[nodiscard]] std::vector<std::pair<Ref, size_t>> Known(
        std::string_view ids, size_t id_size, size_t first) const;

    // The snapshots from the root to `id`; empty if it is unknown.
    [[nodiscard]] std::vector<Ref> Chain(std::string_view id) const;

    // Drops `leaf` unless it is gone or got a child. Returns what changed:
    // first the leaf, then its parent if it had one.
    [[nodiscard]] std::vector<Change> EraseLeaf(const Ref& leaf);

   private:
    struct Node {
        Ref snapshot;
        Node* parent = nullptr;
        uint32_t children = 0;
        std::list<Node*>::iterator walk;
    };

    const Node* Find(std::string_view id) const;
    static Change SetChildren(Node& node, uint32_t children) {
        return {node.snapshot, std::exchange(node.children, children),
                children};
    }

    mutable std::shared_mutex lock_;
    // Rehashes in steps, not in one pause, and keeps nodes in place.
    IncrementalNodeMap<std::string, Node, TransparentStringHash> nodes_;
    std::list<Node*> walk_;
};

}  // namespace metadata
}  // namespace mooncake
