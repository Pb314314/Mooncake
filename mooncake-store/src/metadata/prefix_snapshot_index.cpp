#include "metadata/prefix_snapshot_index.h"

#include <algorithm>
#include <mutex>
#include <utility>

namespace mooncake {
namespace metadata {

const PrefixSnapshotIndex::Node* PrefixSnapshotIndex::Find(
    std::string_view id) const {
    const auto it = nodes_.find(id);
    return it == nodes_.end() ? nullptr : &it->second;
}

void PrefixSnapshotIndex::Count(Node& node, bool needed, Changes& changes) {
    if (node.counted == needed) return;
    node.counted = needed;
    changes.emplace_back(node.snapshot, needed ? 1 : -1);
}

void PrefixSnapshotIndex::Apply(const Changes& changes) {
    for (const int32_t now : {1, -1}) {
        for (const auto& [snapshot, change] : changes) {
            if (change != now) continue;
            for (const std::string& key : snapshot->state_keys) {
                NeededShard& shard = ShardOf(key);
                std::lock_guard lock(shard.lock);
                const auto it = shard.counts.try_emplace(key, 0).first;
                if ((it->second += change) == 0) shard.counts.erase(key);
            }
        }
    }
}

std::optional<PrefixSnapshotIndex::Committed> PrefixSnapshotIndex::Commit(
    PrefixSnapshot value) {
    const auto snapshot =
        std::make_shared<const PrefixSnapshot>(std::move(value));
    Changes changes;
    changes.reserve(4);
    Committed result{.changed = {snapshot}, .leaves = {}};
    result.leaves.reserve(2);
    std::unique_lock lock(lock_);
    Node* parent = nullptr;
    if (!snapshot->parent.empty()) {
        const auto it = nodes_.find(snapshot->parent);
        if (it == nodes_.end()) return std::nullopt;
        parent = &it->second;
        const Node* const old = Find(snapshot->id);
        for (const Node* node = parent; old && node; node = node->parent) {
            if (node == old) return std::nullopt;
        }
    }
    const auto [it, added] = nodes_.try_emplace(snapshot->id);
    Node& node = it->second;
    if (added) node.walk = walk_.insert(walk_.end(), &node);
    Count(node, false, changes);
    Node* const old_parent = std::exchange(node.parent, parent);
    node.snapshot = snapshot;
    if (old_parent) --old_parent->children;
    if (parent) ++parent->children;
    Recount(node, changes);
    if (old_parent) Recount(*old_parent, changes);
    if (parent) Recount(*parent, changes);
    // Two steps of an endless walk over all snapshots. A commit adds one, so
    // the dead cannot outgrow the live.
    for (int i = 0; i < 2; ++i) {
        walk_.splice(walk_.end(), walk_, walk_.begin());
        const Node* const next = walk_.back();
        if (next->children == 0) result.leaves.push_back(next->snapshot);
    }
    lock.unlock();
    Apply(changes);
    for (auto& [changed, _] : changes) {
        if (changed != snapshot) result.changed.push_back(std::move(changed));
    }
    return result;
}

std::vector<PrefixSnapshotIndex::Step> PrefixSnapshotIndex::Chain(
    std::string_view ids, size_t id_size, size_t limit,
    const std::unordered_set<Ref>& skip) const {
    const auto candidate = [&](size_t i) {
        return ids.substr(i * id_size, id_size);
    };
    std::vector<Step> chain;
    std::shared_lock lock(lock_);
    const Node* node = nullptr;
    while (limit > 0) {
        node = Find(candidate(--limit));
        if (node && !skip.contains(node->snapshot)) break;
        node = nullptr;
    }
    for (; node; node = node->parent) chain.push_back({node->snapshot, -1});
    lock.unlock();
    // The candidates are positions of one prefix, so walking up the chain only
    // ever moves back in them.
    for (Step& step : chain) {
        size_t i = limit + 1;
        while (i > 0 && candidate(i - 1) != step.snapshot->id) --i;
        if (i > 0) limit = i - 1;
        step.candidate = static_cast<int32_t>(i) - 1;
    }
    std::reverse(chain.begin(), chain.end());
    return chain;
}

bool PrefixSnapshotIndex::Needed(std::string_view state_key) const {
    NeededShard& shard = ShardOf(state_key);
    std::lock_guard lock(shard.lock);
    const auto it = shard.counts.find(state_key);
    return it != shard.counts.end() && it->second > 0;
}

PrefixSnapshotIndex::Ref PrefixSnapshotIndex::EraseLeaf(const Ref& leaf) {
    Changes changes;
    changes.reserve(2);
    std::unique_lock lock(lock_);
    const auto it = nodes_.find(leaf->id);
    if (it == nodes_.end() || it->second.snapshot != leaf ||
        it->second.children != 0) {
        return nullptr;
    }
    Node* const parent = it->second.parent;
    Count(it->second, false, changes);
    walk_.erase(it->second.walk);
    nodes_.erase(leaf->id);
    if (parent) {
        --parent->children;
        Recount(*parent, changes);
    }
    const Ref left = parent ? parent->snapshot : nullptr;
    lock.unlock();
    Apply(changes);
    return left;
}

size_t PrefixSnapshotIndex::Size() const {
    std::shared_lock lock(lock_);
    return nodes_.size();
}

}  // namespace metadata
}  // namespace mooncake
