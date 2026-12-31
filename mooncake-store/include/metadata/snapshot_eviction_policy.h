#pragma once

// Decides which states of prefix snapshots are evicted ahead of everything
// else. It learns the tree only from the changes PrefixSnapshotIndex reports
// and touches no object: the caller ranks the states
// (Namespace::SetEvictFirst).
//
// The rule: a tip is superseded while it has exactly one child, as the chain
// has moved on. With a second child it is a fork point, which requests come
// back to. A state goes first once all snapshots that have it are superseded.
//
// Its lock is a leaf; EvictFirst() is asked under the lock of the state's key.

#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "common/incremental_node_map.h"
#include "common/transparent_string_hash.h"
#include "metadata/prefix_snapshot_index.h"

namespace mooncake {
namespace metadata {

class SnapshotEvictionPolicy {
   public:
    // Takes in what one call changed in the tree. Racing calls may come in any
    // order. Returns the snapshots for whose states to ask EvictFirst() again.
    [[nodiscard]] std::vector<PrefixSnapshotIndex::Ref> Apply(
        const std::vector<PrefixSnapshotIndex::Change>& changes);

    // Up to date for a state once the changes to its snapshots are applied.
    [[nodiscard]] bool EvictFirst(std::string_view state_key) const;

   private:
    mutable std::mutex lock_;
    // How many snapshots that are not superseded have each state.
    IncrementalNodeMap<std::string, int32_t, TransparentStringHash> counts_;
};

}  // namespace metadata
}  // namespace mooncake
