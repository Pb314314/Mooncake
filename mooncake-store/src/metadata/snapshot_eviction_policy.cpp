#include "metadata/snapshot_eviction_policy.h"

#include <optional>

namespace mooncake {
namespace metadata {
namespace {

bool Needed(const PrefixSnapshot& snapshot, std::optional<uint32_t> children) {
    return children && !(snapshot.tip && *children == 1);
}

}  // namespace

std::vector<PrefixSnapshotRef> SnapshotEvictionPolicy::Apply(
    const std::vector<PrefixSnapshotChange>& changes) {
    std::vector<PrefixSnapshotRef> affected;
    std::lock_guard lock(lock_);
    for (const auto& [snapshot, before, after] : changes) {
        const int32_t change =
            Needed(*snapshot, after) - Needed(*snapshot, before);
        // A new snapshot may bring states nobody has ranked yet.
        if (change != 0 || !before) affected.push_back(snapshot);
        if (change == 0) continue;
        for (const std::string& key : snapshot->state_keys) {
            const auto it = counts_.try_emplace(key, 0).first;
            if ((it->second += change) == 0) counts_.erase(key);
        }
    }
    return affected;
}

bool SnapshotEvictionPolicy::EvictFirst(std::string_view state_key) const {
    std::lock_guard lock(lock_);
    const auto it = counts_.find(state_key);
    return it == counts_.end() || it->second <= 0;
}

}  // namespace metadata
}  // namespace mooncake
