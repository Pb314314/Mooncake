#pragma once

// The tree of prefix snapshots of one namespace. A snapshot is a point a
// request can resume from: its state objects, and the KV objects added since
// its parent. It is usable while its states and the KV of its whole chain are
// readable.
//
// The index only knows names. It holds no object, so eviction needs nothing
// from it: the caller asks the object route what is still readable. It reports
// how its shape changes and gives that no meaning. Its lock is a leaf.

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
#include "metadata/prefix_snapshot_change.h"
#include "rpc_types.h"

namespace mooncake {
namespace metadata {

class PrefixSnapshotIndex {
   public:
    // What a call did to the tree.
    struct Update {
        std::vector<PrefixSnapshotChange> changes;
        // Snapshots without children, for the caller to check and erase if
        // objects of them are gone.
        std::vector<PrefixSnapshotRef> leaves;
    };
    // Adds `snapshot` below its parent. A known id keeps its place, that is its
    // parent and `keys`, and takes the new states and tip: the old snapshot
    // goes and a new one comes. Null if the parent is unknown.
    // Over many commits every leaf has its turn in the update.
    [[nodiscard]] std::optional<Update> Commit(PrefixSnapshot snapshot);

    // The known ones of the candidates from `first` on, deepest first, each
    // with its place in `ids`. `ids` packs candidates of `id_size` bytes,
    // shallow to deep.
    [[nodiscard]] std::vector<std::pair<PrefixSnapshotRef, size_t>> Known(
        std::string_view ids, size_t id_size, size_t first) const;

    // The snapshots from the root to `id`; empty if it is unknown.
    [[nodiscard]] std::vector<PrefixSnapshotRef> Chain(
        std::string_view id) const;

    // Drops `leaf` unless it was committed again or got a child. The update
    // names its parent if that is a leaf now.
    [[nodiscard]] Update EraseLeaf(const PrefixSnapshotRef& leaf);

   private:
    struct Node {
        PrefixSnapshotRef snapshot;
        Node* parent = nullptr;
        uint32_t children = 0;
        std::list<Node*>::iterator walk;
    };

    const Node* Find(std::string_view id) const;
    static PrefixSnapshotChange SetChildren(Node& node, uint32_t children) {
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
