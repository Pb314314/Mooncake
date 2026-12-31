#include "metadata/snapshot_eviction_policy.h"

#include <optional>

namespace mooncake {
namespace metadata {
namespace {

bool Needed(const PrefixSnapshot& snapshot, std::optional<uint32_t> children) {
    return children && !(snapshot.tip && *children == 1);
}

}  // namespace

std::vector<PrefixSnapshotIndex::Ref> SnapshotEvictionPolicy::Apply(
    const std::vector<PrefixSnapshotIndex::Change>& changes) {
    std::vector<PrefixSnapshotIndex::Ref> affected;
    // Sums do not depend on the order of racing calls; a count may pass below
    // zero on the way. Adds first, so one call never makes a state that stays
    // needed look unneeded; between racing calls it may for a moment.
    for (const int32_t sign : {1, -1}) {
        for (const auto& [snapshot, before, after] : changes) {
            const int32_t change =
                Needed(*snapshot, after) - Needed(*snapshot, before);
            // A new snapshot may bring states nobody has ranked yet.
            if (change == sign || (sign == 1 && change == 0 && !before)) {
                affected.push_back(snapshot);
            }
            if (change != sign) continue;
            for (const std::string& key : snapshot->state_keys) {
                Shard& shard = ShardOf(key);
                std::lock_guard lock(shard.lock);
                const auto it = shard.counts.try_emplace(key, 0).first;
                if ((it->second += change) == 0) shard.counts.erase(key);
            }
        }
    }
    return affected;
}

bool SnapshotEvictionPolicy::EvictFirst(std::string_view state_key) const {
    Shard& shard = ShardOf(state_key);
    std::lock_guard lock(shard.lock);
    const auto it = shard.counts.find(state_key);
    return it == shard.counts.end() || it->second <= 0;
}

}  // namespace metadata
}  // namespace mooncake
