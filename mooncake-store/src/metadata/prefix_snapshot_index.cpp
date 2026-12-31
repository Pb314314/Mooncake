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

std::optional<PrefixSnapshotIndex::Committed> PrefixSnapshotIndex::Commit(
    PrefixSnapshot value) {
    const auto snapshot =
        std::make_shared<const PrefixSnapshot>(std::move(value));
    Committed result;
    result.changes.reserve(4);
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
    auto& changes = result.changes;
    if (added) {
        node.walk = walk_.insert(walk_.end(), &node);
    } else {
        changes.push_back({node.snapshot, node.children, std::nullopt});
    }
    changes.push_back({snapshot, std::nullopt, node.children});
    node.snapshot = snapshot;
    Node* const old_parent = std::exchange(node.parent, parent);
    if (old_parent != parent) {
        if (old_parent) {
            changes.push_back(
                SetChildren(*old_parent, old_parent->children - 1));
        }
        if (parent) {
            changes.push_back(SetChildren(*parent, parent->children + 1));
        }
    }
    // Two steps of an endless walk over all snapshots. A commit adds one, so
    // the dead cannot outgrow the live.
    for (int i = 0; i < 2; ++i) {
        walk_.splice(walk_.end(), walk_, walk_.begin());
        const Node* const next = walk_.back();
        if (next->children == 0) result.leaves.push_back(next->snapshot);
    }
    return result;
}

std::vector<std::pair<PrefixSnapshotIndex::Ref, size_t>>
PrefixSnapshotIndex::Known(std::string_view ids, size_t id_size,
                           size_t first) const {
    std::vector<std::pair<Ref, size_t>> known;
    std::shared_lock lock(lock_);
    for (size_t i = ids.size() / id_size; i-- > first;) {
        const Node* const node = Find(ids.substr(i * id_size, id_size));
        if (node) known.emplace_back(node->snapshot, i);
    }
    return known;
}

std::vector<PrefixSnapshotIndex::Ref> PrefixSnapshotIndex::Chain(
    std::string_view id) const {
    std::vector<Ref> chain;
    std::shared_lock lock(lock_);
    for (const Node* node = Find(id); node; node = node->parent) {
        chain.push_back(node->snapshot);
    }
    lock.unlock();
    std::reverse(chain.begin(), chain.end());
    return chain;
}

std::vector<PrefixSnapshotIndex::Change> PrefixSnapshotIndex::EraseLeaf(
    const Ref& leaf) {
    std::vector<Change> changes;
    changes.reserve(2);
    std::unique_lock lock(lock_);
    const auto it = nodes_.find(leaf->id);
    if (it == nodes_.end() || it->second.snapshot != leaf ||
        it->second.children != 0) {
        return changes;
    }
    Node* const parent = it->second.parent;
    changes.push_back({leaf, 0, std::nullopt});
    walk_.erase(it->second.walk);
    nodes_.erase(leaf->id);
    if (parent) changes.push_back(SetChildren(*parent, parent->children - 1));
    return changes;
}

}  // namespace metadata
}  // namespace mooncake
