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

void PrefixSnapshotIndex::Count(Node& node, bool needed) {
    if (node.counted == needed) return;
    node.counted = needed;
    for (const std::string& key : node.snapshot->state_keys) {
        if (needed) {
            ++needed_[key];
        } else if (const auto it = needed_.find(key); --it->second == 0) {
            needed_.erase(it);
        }
    }
}

bool PrefixSnapshotIndex::Commit(PrefixSnapshot snapshot) {
    std::unique_lock lock(lock_);
    Node* parent = nullptr;
    if (!snapshot.parent.empty()) {
        const auto it = nodes_.find(snapshot.parent);
        if (it == nodes_.end()) return false;
        parent = &it->second;
        const Node* const old = Find(snapshot.id);
        for (const Node* node = parent; old && node; node = node->parent) {
            if (node == old) return false;
        }
    }
    const auto [it, added] = nodes_.try_emplace(snapshot.id);
    Node& node = it->second;
    if (added) node.walk = walk_.insert(walk_.end(), &node);
    Count(node, false);
    Node* const old_parent = std::exchange(node.parent, parent);
    node.snapshot = std::make_shared<const PrefixSnapshot>(std::move(snapshot));
    if (old_parent) --old_parent->children;
    if (parent) ++parent->children;
    Recount(node);
    if (old_parent) Recount(*old_parent);
    if (parent) Recount(*parent);
    return true;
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
    std::shared_lock lock(lock_);
    return needed_.contains(state_key);
}

PrefixSnapshotIndex::Ref PrefixSnapshotIndex::NextLeaf() {
    std::unique_lock lock(lock_);
    if (walk_.empty()) return nullptr;
    walk_.splice(walk_.end(), walk_, walk_.begin());
    const Node* node = walk_.back();
    return node->children == 0 ? node->snapshot : nullptr;
}

PrefixSnapshotIndex::Ref PrefixSnapshotIndex::EraseLeaf(const Ref& leaf) {
    std::unique_lock lock(lock_);
    const auto it = nodes_.find(leaf->id);
    if (it == nodes_.end() || it->second.snapshot != leaf ||
        it->second.children != 0) {
        return nullptr;
    }
    Node* const parent = it->second.parent;
    Count(it->second, false);
    walk_.erase(it->second.walk);
    nodes_.erase(it);
    if (!parent) return nullptr;
    --parent->children;
    Recount(*parent);
    return parent->snapshot;
}

size_t PrefixSnapshotIndex::Size() const {
    std::shared_lock lock(lock_);
    return nodes_.size();
}

}  // namespace metadata
}  // namespace mooncake
