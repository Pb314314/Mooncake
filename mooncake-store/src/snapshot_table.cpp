#include "snapshot_table.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <tuple>

#include "ha/oplog/oplog_types.h"

namespace mooncake {

namespace {

constexpr std::string_view kResumeState = "state";
constexpr std::string_view kResumeKvPrefix = "kv_prefix";

bool IsLowerHex(const std::string& s) {
    return !s.empty() && s.size() % 2 == 0 &&
           std::all_of(s.begin(), s.end(), [](char c) {
               return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}

bool SameHashIdentity(const SnapshotNamespaceSpec& a,
                      const SnapshotNamespaceSpec& b) {
    return a.hash_algo == b.hash_algo &&
           a.hash_block_size == b.hash_block_size && a.none_hash == b.none_hash;
}

// vLLM's vllm.v1.core.prefix_snapshot.snapshot_top: the last
// max(1, lookahead) tokens are recomputed and only hashed tokens can match.
uint64_t MaxResumePosition(uint64_t num_tokens, uint64_t hashed_tokens,
                           const SnapshotNamespaceSpec& spec) {
    const uint64_t tail = std::max<uint64_t>(1, spec.lookahead);
    const uint64_t limit =
        std::min(num_tokens > tail ? num_tokens - tail : 0, hashed_tokens);
    return limit / spec.granularity * spec.granularity;
}

// The position `id` names: node `node_id` itself or one of its aliases.
uint64_t IdPosition(const std::string& id, const std::string& node_id,
                    const SnapshotTable::Node& node, uint64_t g) {
    if (node.position == 0 || id == node_id) return node.position;
    auto it = std::find(node.aliases.begin(), node.aliases.end(), id);
    const uint64_t below = (node.aliases.end() - it) * g;
    return it == node.aliases.end() || below >= node.position
               ? 0
               : node.position - below;
}

// Raises `value` to at least `to`; shared holders may race on it.
template <typename T>
void RaiseTo(std::atomic<T>& value, T to) {
    T current = value.load(std::memory_order_relaxed);
    while (current < to &&
           !value.compare_exchange_weak(current, to, std::memory_order_release,
                                        std::memory_order_relaxed)) {
    }
}

}  // namespace

SnapshotTable::SnapshotTable(size_t tombstone_cap, size_t deferred_touches)
    : tombstone_cap_(tombstone_cap),
      epoch_(std::chrono::system_clock::now().time_since_epoch().count()),
      deferred_(deferred_touches) {}

void SnapshotTable::SetRankMode(RankMode mode, uint64_t read_ttl_ms,
                                std::function<int64_t()> now_ms) {
    assert(nodes_.empty());
    rank_mode_ = mode;
    // Capped so a read rank does not wrap.
    read_ttl_ms_ = std::min(read_ttl_ms, kMaxReadTtlMs);
    now_ms_ = now_ms ? std::move(now_ms) : [] {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
}

uint64_t SnapshotTable::UseRank(bool read) const {
    if (rank_mode_ == RankMode::kClock) return ++clock_;
    const uint64_t now = static_cast<uint64_t>(std::max<int64_t>(0, now_ms_()));
    return read ? now + read_ttl_ms_ : now;
}

void SnapshotTable::RankState(Node& node, uint64_t rank) {
    RaiseTo(node.subtree_used, rank);
    // An equal rank refiles too: ties go in last-use order.
    if (rank_mode_ == RankMode::kReadDeadline && rank < node.last_used) {
        return;
    }
    node.last_used = rank;
    auto entry = lru_.extract(node.lru_it);
    entry.key() = rank;
    node.lru_it = lru_.insert(lru_.end(), std::move(entry));
}

const SnapshotTable::Node* SnapshotTable::Find(const std::string& id) const {
    auto it = nodes_.find(id);
    return it == nodes_.end() ? nullptr : &it->second;
}

const SnapshotTable::Node* SnapshotTable::Resolve(
    const std::string& id, const std::string** node_id) const {
    auto it = nodes_.find(id);
    if (it == nodes_.end()) {
        auto alias = aliases_.find(id);
        if (alias == aliases_.end()) return nullptr;
        it = nodes_.find(alias->second.front());
    }
    if (node_id != nullptr) *node_id = &it->first;
    return &it->second;
}

std::optional<SnapshotNodeRecord> SnapshotTable::RecordOf(
    const std::string& id) const {
    const Node* node = Find(id);
    if (node == nullptr) return std::nullopt;
    return SnapshotNodeRecord{.id = id,
                              .tenant_id = std::string(node->tenant_id.value()),
                              .parent = node->parent,
                              .keys = node->keys,
                              .state_keys = node->state_keys,
                              .has_state = node->has_state,
                              .aliases = node->aliases,
                              .position = node->position};
}

void SnapshotTable::Touch(const std::string& id, bool read) {
    ApplyDeferredTouches();
    std::vector<Node*> chain;
    for (auto it = nodes_.find(id); it != nodes_.end();
         it = nodes_.find(it->second.parent)) {
        chain.push_back(&it->second);
    }
    // A kv_prefix ancestor is no victim while it has children; it gets
    // their clocks as they are freed (EraseNode).
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        Node& node = **it;
        if (*it == chain.front() || (!node.kv_prefix && node.has_state)) {
            TouchOne(node, read);
        }
    }
}

void SnapshotTable::TouchNode(const std::string& id, bool read) {
    ApplyDeferredTouches();
    TouchOne(nodes_.at(id), read);
}

bool SnapshotTable::TouchShared(const std::string& id, bool node_only) const {
    const Node* node = Find(id);
    if (node == nullptr || !node->kv_prefix) return false;
    for (const Node* n = node_only ? nullptr : Find(node->parent); n != nullptr;
         n = Find(n->parent)) {
        if (!n->kv_prefix && n->has_state) return false;
    }
    // kv_leaves_ is re-sorted by LruVictim.
    RaiseTo(node->subtree_used, UseRank(/*read=*/true));
    return true;
}

bool SnapshotTable::TouchDeferred(const std::string& id) const {
    const Node* target = Find(id);
    if (target == nullptr) return false;
    std::vector<const Node*> states;  // the target first
    for (const Node* n = target; n != nullptr; n = Find(n->parent)) {
        if (!n->kv_prefix && n->has_state) states.push_back(n);
    }
    const size_t n = states.size();
    size_t slot = 0;
    if (n > 0) {
        slot = deferred_size_.fetch_add(n, std::memory_order_relaxed);
        if (slot + n > deferred_.size()) return false;
    }
    // Touch's clocks: root first, the target newest. They order the queue;
    // kReadDeadline ranks every node of the use alike.
    const uint64_t last =
        clock_.fetch_add(n + target->kv_prefix) + n + target->kv_prefix;
    const bool clock = rank_mode_ == RankMode::kClock;
    const uint64_t rank = clock ? 0 : UseRank(/*read=*/true);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t c = last - target->kv_prefix - i;
        deferred_[slot + i] = {states[i], c, clock ? c : rank};
    }
    if (target->kv_prefix) RaiseTo(target->subtree_used, clock ? last : rank);
    return true;
}

void SnapshotTable::ApplyDeferredTouches() {
    const size_t n = std::min(deferred_size_.load(std::memory_order_relaxed),
                              deferred_.size());
    if (n == 0) return;
    // Holders claim slots and clocks separately: apply in clock order, so
    // each state moved to the front is the newest in lru_.
    std::sort(deferred_.begin(), deferred_.begin() + n,
              [](const DeferredTouch& a, const DeferredTouch& b) {
                  return a.clock < b.clock;
              });
    for (auto it = deferred_.begin(); it != deferred_.begin() + n; ++it) {
        if (it->node != nullptr) {
            // Only this table's nodes are queued.
            RankState(const_cast<Node&>(*it->node), it->rank);
        }
        *it = {};
    }
    deferred_size_.store(0, std::memory_order_relaxed);
}

void SnapshotTable::TouchOne(Node& node, bool read) {
    if (node.kv_prefix) {
        RaiseTo(node.subtree_used, UseRank(read));
    } else if (node.has_state) {
        RankState(node, UseRank(read));
    }
}

const std::string* SnapshotTable::LruVictim(int64_t now_ms) {
    ApplyDeferredTouches();
    auto leased = [now_ms](const Node& node) {
        return node.lease_until_ms.load(std::memory_order_acquire) > now_ms;
    };
    const std::string* victim = nullptr;
    for (auto& entry : lru_) {
        if (!leased(nodes_.at(entry.second))) {
            victim = &entry.second;
            break;
        }
    }
    const uint64_t state_used =
        victim == nullptr ? UINT64_MAX : nodes_.at(*victim).last_used;
    // A key is at most its leaf's clock, so the first unleased leaf whose
    // key is current is the least recently used one.
    for (auto it = kv_leaves_.begin();
         it != kv_leaves_.end() && it->first < state_used;) {
        Node& node = nodes_.at(it->second);
        const uint64_t used = node.subtree_used.load(std::memory_order_acquire);
        if (it->first < used) {
            const uint64_t stale = it->first;
            auto entry = kv_leaves_.extract(it);
            entry.key() = used;
            node.leaf_it = kv_leaves_.insert(std::move(entry));
            it = kv_leaves_.lower_bound(stale);
        } else if (leased(node)) {
            ++it;
        } else {
            return &it->second;
        }
    }
    return victim;
}

void SnapshotTable::Lease(const std::string& id, int64_t until_ms) const {
    RaiseTo(nodes_.at(id).lease_until_ms, until_ms);
}

void SnapshotTable::Insert(const SnapshotCommitRequest& request,
                           const TenantId& tenant) {
    ApplyDeferredTouches();
    InsertAt(request, tenant, UseRank(/*read=*/false));
}

void SnapshotTable::InsertAt(const SnapshotCommitRequest& request,
                             const TenantId& tenant, uint64_t rank) {
    const std::string& id = request.id;
    EraseTombstone(id);
    if (!request.parent.empty()) {
        Node& parent = nodes_.at(request.parent);
        if (parent.kv_prefix && parent.children.empty()) {
            kv_leaves_.erase(parent.leaf_it);
        }
        parent.children.insert(id);
    }
    auto [entry, inserted] = nodes_.try_emplace(id);
    Node& node = entry->second;
    if (inserted) {
        node.slot = order_.size();
        order_.push_back(&*entry);
    }
    node.tenant_id = tenant;
    node.parent = request.parent;
    node.keys = request.keys;
    node.state_keys = request.state_keys;
    node.has_state = true;
    node.position = request.position;
    node.aliases = request.aliases;
    node.kv_prefix = IsKvPrefix(id);
    node.last_used = rank;
    node.subtree_used.store(rank, std::memory_order_relaxed);
    if (node.kv_prefix) {
        node.leaf_it = kv_leaves_.emplace(rank, id);
    } else {
        node.lru_it = lru_.emplace_hint(lru_.end(), rank, id);
    }
    for (const auto& alias : node.aliases) {
        aliases_[alias].push_back(id);
        EraseTombstone(alias);
    }
}

void SnapshotTable::AttachState(const std::string& id,
                                std::vector<std::string> state_keys) {
    ApplyDeferredTouches();
    Node& node = nodes_.at(id);
    node.state_keys = std::move(state_keys);
    node.has_state = true;
    node.state_lost = false;
    node.last_used = UseRank(/*read=*/false);
    node.lru_it = lru_.emplace_hint(lru_.end(), node.last_used, id);
}

void SnapshotTable::DropStateOnly(const std::string& id, Node& node,
                                  Effects* effects) {
    // A kv_prefix node has no state keys: it resumes on its KV.
    if (!node.has_state || node.kv_prefix) return;
    for (const auto& key : node.state_keys) {
        effects->released.emplace_back(node.tenant_id, key);
    }
    node.state_keys.clear();
    effects->changed.push_back(id);
    node.has_state = false;
    node.state_lost = false;
    lru_.erase(node.lru_it);
}

void SnapshotTable::EraseNode(const std::string& id, Effects* effects) {
    auto it = nodes_.find(id);
    Node& node = it->second;
    for (const auto& key : node.keys) {
        effects->released.emplace_back(node.tenant_id, key);
    }
    if (node.kv_prefix) kv_leaves_.erase(node.leaf_it);  // children go first
    if (auto parent = nodes_.find(node.parent); parent != nodes_.end()) {
        Node& p = parent->second;
        RaiseTo(p.subtree_used,
                node.subtree_used.load(std::memory_order_relaxed));
        p.children.erase(id);
        if (p.kv_prefix && p.children.empty()) {
            p.leaf_it = kv_leaves_.emplace(
                p.subtree_used.load(std::memory_order_relaxed), parent->first);
        }
    }
    for (const auto& alias : node.aliases) {
        auto owners = aliases_.find(alias);
        std::erase(owners->second, id);
        if (owners->second.empty()) {
            aliases_.erase(owners);
            AddTombstone(alias, node.parent);
        }
    }
    AddTombstone(id, node.parent);
    if (node.restored) --restored_;
    effects->changed.push_back(id);
    size_t hole = node.slot;
    if (hole < lost_unscanned_) {
        // The nodes left to scan stay first: the last of them fills the
        // hole, and the last node fills theirs.
        if (hole != --lost_unscanned_) MoveSlot(lost_unscanned_, hole);
        hole = lost_unscanned_;
    }
    if (hole != order_.size() - 1) MoveSlot(order_.size() - 1, hole);
    order_.pop_back();
    nodes_.erase(it);
}

void SnapshotTable::MoveSlot(size_t from, size_t to) {
    order_[to] = order_[from];
    order_[to]->second.slot = to;
}

void SnapshotTable::FreeCascade(std::string id, Effects* effects) {
    while (!id.empty()) {
        auto it = nodes_.find(id);
        if (it == nodes_.end() || it->second.has_state ||
            !it->second.children.empty()) {
            return;
        }
        std::string parent = it->second.parent;
        EraseNode(id, effects);
        id = std::move(parent);
    }
}

void SnapshotTable::DropState(const std::string& id, Effects* effects) {
    ApplyDeferredTouches();
    auto it = nodes_.find(id);
    if (it == nodes_.end()) return;
    DropStateOnly(id, it->second, effects);
    FreeCascade(id, effects);
}

void SnapshotTable::EvictState(const std::string& id, Effects* effects) {
    ApplyDeferredTouches();
    auto it = nodes_.find(id);
    if (it == nodes_.end()) return;
    DropStateOnly(id, it->second, effects);
    if (it->second.kv_prefix) {
        // A leaf (LruVictim). A parent from a `state` namespace may be left
        // with neither state nor children.
        std::string parent = it->second.parent;
        EraseNode(id, effects);
        if (const Node* p = Find(parent); p != nullptr && !p->kv_prefix) {
            to_free_.push_back(std::move(parent));
        }
    } else if (it->second.children.empty()) {
        to_free_.push_back(id);
    }
}

bool SnapshotTable::IsKvPrefix(const std::string& id) const {
    const SnapshotNamespaceSpec* spec = NamespaceOf(id);
    return spec != nullptr && spec->resume == kResumeKvPrefix;
}

bool SnapshotTable::FreeSome(size_t budget, Effects* effects) {
    ApplyDeferredTouches();
    while (!to_free_.empty() && budget > 0) {
        std::string id = std::move(to_free_.back());
        to_free_.pop_back();
        while (!id.empty()) {
            if (budget == 0) {
                to_free_.push_back(std::move(id));
                break;
            }
            auto it = nodes_.find(id);
            // Re-attached, re-parented or lost meanwhile: nothing to free.
            if (it == nodes_.end() || it->second.has_state ||
                !it->second.children.empty()) {
                break;
            }
            std::string parent = it->second.parent;
            budget -= std::min(budget, 1 + it->second.aliases.size());
            EraseNode(id, effects);
            id = std::move(parent);
        }
    }
    return !to_free_.empty();
}

void SnapshotTable::FreeSubtree(const std::string& root, Effects* effects) {
    // Post-order: a node goes after its children.
    std::vector<std::pair<std::string, bool>> stack{{root, false}};
    while (!stack.empty()) {
        auto [id, expanded] = std::move(stack.back());
        stack.pop_back();
        auto it = nodes_.find(id);
        if (it == nodes_.end()) continue;
        if (!expanded) {
            stack.emplace_back(id, true);
            for (const auto& child : it->second.children) {
                stack.emplace_back(child, false);
            }
            continue;
        }
        DropStateOnly(id, it->second, effects);
        EraseNode(id, effects);
    }
}

void SnapshotTable::ObjectsLost(
    const std::unordered_set<std::string>& scoped_keys, Effects* effects) {
    while (ObjectsLostSome(scoped_keys, SIZE_MAX, effects)) {
    }
}

bool SnapshotTable::ObjectsLostSome(
    const std::unordered_set<std::string>& scoped_keys, size_t budget,
    Effects* effects) {
    ApplyDeferredTouches();
    auto any_lost = [&](const TenantId& tenant,
                        const std::vector<std::string>& keys) {
        return std::any_of(keys.begin(), keys.end(), [&](const auto& key) {
            return scoped_keys.count(tenant.MakeScopedKey(key)) > 0;
        });
    };
    auto spend = [&](const Node& node) {
        budget -=
            std::min(budget, 1 + node.keys.size() + node.state_keys.size());
    };
    // A drain scans the nodes it starts with, from the back of order_;
    // nodes committed since list no lost key. Nothing is freed until the
    // scan is done.
    if (!lost_active_) {
        lost_active_ = true;
        lost_unscanned_ = order_.size();
    }
    while (lost_unscanned_ > 0 && budget > 0) {
        auto& [id, node] = *order_[--lost_unscanned_];
        if (any_lost(node.tenant_id, node.keys)) {
            node.doomed = true;
            lost_kv_.push_back(id);
        } else if (any_lost(node.tenant_id, node.state_keys)) {
            node.state_lost = true;
            lost_state_.push_back(id);
        }
        spend(node);
    }
    while (budget > 0 && lost_unscanned_ == 0) {
        if (!lost_stack_.empty()) {
            // FreeSubtree, then FreeCascade of the root's parent. Its nodes
            // are doomed as they are reached, so one freed meanwhile (by
            // eviction) and committed again is left alone.
            auto [id, expanded] = std::move(lost_stack_.back());
            lost_stack_.pop_back();
            auto it = nodes_.find(id);
            if (it != nodes_.end() && it->second.doomed) {
                Node& node = it->second;
                // Children inserted since the expansion (the contract
                // forbids it) would go first too.
                if (!expanded || !node.children.empty()) {
                    budget -= std::min(budget, 1 + node.children.size());
                    lost_stack_.emplace_back(std::move(id), true);
                    for (const auto& child : node.children) {
                        nodes_.at(child).doomed = true;
                        lost_stack_.emplace_back(child, false);
                    }
                    continue;
                }
                spend(node);
                DropStateOnly(id, node, effects);
                EraseNode(id, effects);
            }
            if (lost_stack_.empty()) FreeCascade(lost_parent_, effects);
        } else if (lost_next_ < lost_kv_.size()) {
            // Moved out, so the lists free as they go, not in one step.
            std::string id = std::move(lost_kv_[lost_next_++]);
            const Node* node = Find(id);
            --budget;
            if (node == nullptr) continue;  // in a subtree freed already
            lost_parent_ = node->parent;
            lost_stack_.emplace_back(std::move(id), false);
        } else if (lost_next_ < lost_kv_.size() + lost_state_.size()) {
            const std::string id =
                std::move(lost_state_[lost_next_++ - lost_kv_.size()]);
            const Node* node = Find(id);
            --budget;
            // Its state may have been dropped and attached again since.
            if (node == nullptr || !node->state_lost) continue;
            spend(*node);
            DropState(id, effects);
        } else {
            lost_active_ = false;
            lost_next_ = 0;
            lost_kv_.clear();
            lost_state_.clear();
            lost_parent_.clear();
            return false;
        }
    }
    return true;
}

bool SnapshotTable::Doomed(const std::string& id) const {
    const Node* node = Find(id);
    return node != nullptr && Doomed(*node);
}

bool SnapshotTable::Doomed(const Node& node) const {
    if (lost_kv_.empty()) return false;
    for (const Node* n = &node; n != nullptr; n = Find(n->parent)) {
        if (n->doomed) return true;
    }
    return false;
}

size_t SnapshotTable::Clear(const std::string& ns, const TenantId& tenant,
                            Effects* effects) {
    ApplyDeferredTouches();
    const std::string prefix = ns + "/";
    std::vector<std::string> ids;
    for (const auto& [id, node] : nodes_) {
        if (node.tenant_id == tenant && id.starts_with(prefix)) {
            ids.push_back(id);
        }
    }
    const size_t before = nodes_.size();
    for (const auto& id : ids) {
        const Node* node = Find(id);
        if (node == nullptr) continue;  // in a subtree freed already
        const std::string parent = node->parent;
        FreeSubtree(id, effects);
        FreeCascade(parent, effects);
    }
    return before - nodes_.size();
}

void SnapshotTable::AddTombstone(const std::string& id,
                                 const std::string& parent) {
    if (tombstone_cap_ == 0) return;
    EraseTombstone(id);
    while (tombstones_.size() >= tombstone_cap_) {
        EraseTombstone(tombstone_fifo_.front());
    }
    tombstone_fifo_.push_back(id);
    tombstones_[id] = {parent, std::prev(tombstone_fifo_.end())};
}

void SnapshotTable::EraseTombstone(const std::string& id) {
    auto it = tombstones_.find(id);
    if (it == tombstones_.end()) return;
    tombstone_fifo_.erase(it->second.second);
    tombstones_.erase(it);
}

SnapshotTableImage SnapshotTable::Export() {
    ApplyDeferredTouches();
    SnapshotTableImage image;
    // A kv_prefix node at its subtree's latest clock (its own once a leaf),
    // ancestors first: the order a whole-chain touch gives.
    std::vector<std::tuple<uint64_t, size_t, const std::string*>> lru;
    std::unordered_map<const Node*, uint64_t> subtree;
    std::vector<std::tuple<const std::string*, size_t, bool>> stack;
    for (const auto& [id, node] : nodes_) {
        image.nodes.push_back(*RecordOf(id));
        if (nodes_.count(node.parent) == 0) stack.emplace_back(&id, 0, false);
    }
    while (!stack.empty()) {
        auto [id, depth, expanded] = stack.back();
        stack.pop_back();
        const Node& node = nodes_.at(*id);
        if (!expanded) {
            stack.emplace_back(id, depth, true);
            for (const auto& child : node.children) {
                stack.emplace_back(&nodes_.find(child)->first, depth + 1,
                                   false);
            }
            continue;
        }
        uint64_t used = node.subtree_used.load(std::memory_order_relaxed);
        for (const auto& child : node.children) {
            used = std::max(used, subtree.at(&nodes_.at(child)));
        }
        subtree[&node] = used;
        if (node.kv_prefix) {
            lru.emplace_back(used, depth, id);
        } else if (node.has_state) {
            lru.emplace_back(node.last_used, depth, id);
        }
    }
    std::sort(lru.begin(), lru.end());
    for (const auto& [used, depth, id] : lru) image.lru.push_back(*id);
    image.registry = registry_;
    return image;
}

std::vector<std::string> SnapshotTable::Import(
    const SnapshotTableImage& image,
    const std::function<bool(const TenantId&, const std::vector<std::string>&)>&
        acquire,
    Effects* effects) {
    ApplyDeferredTouches();
    nodes_.clear();
    order_.clear();
    lru_.clear();
    kv_leaves_.clear();
    aliases_.clear();
    tombstones_.clear();
    tombstone_fifo_.clear();
    to_free_.clear();
    lost_active_ = false;
    lost_unscanned_ = lost_next_ = 0;
    lost_kv_.clear();
    lost_state_.clear();
    lost_stack_.clear();
    lost_parent_.clear();
    registry_.clear();
    restored_ = 0;
    for (const auto& spec : image.registry) (void)Register(spec);

    // Parents first; records under a missing parent are left out.
    std::unordered_map<std::string, std::vector<const SnapshotNodeRecord*>>
        children;
    std::vector<const SnapshotNodeRecord*> order;
    for (const auto& record : image.nodes) {
        if (record.parent.empty()) {
            order.push_back(&record);
        } else {
            children[record.parent].push_back(&record);
        }
    }
    for (size_t i = 0; i < order.size(); ++i) {
        auto it = children.find(order[i]->id);
        if (it != children.end()) {
            order.insert(order.end(), it->second.begin(), it->second.end());
        }
    }
    // kReadDeadline: the image's LRU order as ranks 1, 2, ... (below any use
    // from now on), given at insertion since ranks only grow.
    std::unordered_map<std::string_view, uint64_t> restored_rank;
    if (rank_mode_ == RankMode::kReadDeadline) {
        for (size_t i = 0; i < image.lru.size(); ++i) {
            restored_rank.emplace(image.lru[i], i + 1);
        }
    }
    std::vector<std::string> dropped;
    for (const auto* entry : order) {
        const SnapshotNodeRecord& record = *entry;
        if (record.id.empty() || nodes_.count(record.id) > 0) continue;
        const TenantId tenant(record.tenant_id);
        if (NamespaceOf(record.id) == nullptr ||
            (!record.parent.empty() && nodes_.count(record.parent) == 0) ||
            !acquire(tenant, record.keys)) {
            dropped.push_back(record.id);
            continue;
        }
        bool has_state = record.has_state;
        if (has_state && !acquire(tenant, record.state_keys)) {
            has_state = false;
            dropped.push_back(record.id);
        }
        uint64_t rank =
            rank_mode_ == RankMode::kClock ? UseRank(/*read=*/false) : 0;
        if (auto it = restored_rank.find(record.id);
            it != restored_rank.end()) {
            rank = it->second;
        }
        InsertAt({.id = record.id,
                  .parent = record.parent,
                  .keys = record.keys,
                  .state_keys = has_state ? record.state_keys
                                          : std::vector<std::string>{},
                  .aliases = record.aliases,
                  .position = record.position},
                 tenant, rank);
        Node& node = nodes_.at(record.id);
        node.restored = true;
        ++restored_;
        if (!has_state && !node.kv_prefix) {
            node.has_state = false;
            lru_.erase(node.lru_it);
        }
    }
    if (rank_mode_ == RankMode::kClock) {
        for (const auto& id : image.lru) {
            if (auto it = nodes_.find(id); it != nodes_.end()) {
                TouchOne(it->second, /*read=*/false);
            }
        }
    }
    std::vector<std::string> leaves;
    for (const auto& [id, node] : nodes_) {
        if (!node.has_state && node.children.empty()) leaves.push_back(id);
    }
    for (const auto& id : leaves) FreeCascade(id, effects);
    return dropped;
}

tl::expected<bool, ErrorCode> SnapshotTable::Register(
    const SnapshotNamespaceSpec& spec) {
    // Ids are "<ns>/<hex>" and NamespaceOf() splits at the first '/'.
    if (spec.model_key.empty() || spec.ns.empty() ||
        spec.ns.find('/') != std::string::npos || spec.hash_algo.empty() ||
        !IsLowerHex(spec.none_hash) || spec.hash_block_size == 0 ||
        spec.granularity == 0 || spec.granularity % spec.hash_block_size != 0 ||
        (spec.resume != kResumeState && spec.resume != kResumeKvPrefix) ||
        spec.key_prefixes.size() > kMaxKeyPrefixes ||
        std::any_of(spec.key_prefixes.begin(), spec.key_prefixes.end(),
                    [](const auto& p) { return p.empty(); })) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    // The stored spec must fit one OpLog entry to be replicable: bounded
    // strings keep it far below the payload limit.
    auto too_long = [](const std::string& s) {
        return s.size() > kMaxOpLogObjectKeySize;
    };
    if (too_long(spec.model_key) || too_long(spec.ns) ||
        too_long(spec.hash_algo) || too_long(spec.none_hash) ||
        std::any_of(spec.key_prefixes.begin(), spec.key_prefixes.end(),
                    too_long)) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    auto prefixes = [](std::vector<std::string> p) {
        std::sort(p.begin(), p.end());
        p.erase(std::unique(p.begin(), p.end()), p.end());
        return p;
    };
    const auto spec_prefixes = prefixes(spec.key_prefixes);
    for (auto& existing : registry_) {
        // Engines that store other keys (e.g. another store layout) under
        // one namespace would load each other's snapshots and fail.
        if (existing.ns == spec.ns &&
            (!SameHashIdentity(existing, spec) ||
             existing.granularity != spec.granularity ||
             existing.lookahead != spec.lookahead ||
             existing.resume != spec.resume ||
             prefixes(existing.key_prefixes) != spec_prefixes)) {
            return tl::make_unexpected(ErrorCode::SNAPSHOT_REGISTRY_CONFLICT);
        }
        if (existing.model_key == spec.model_key &&
            !SameHashIdentity(existing, spec)) {
            return tl::make_unexpected(ErrorCode::SNAPSHOT_REGISTRY_CONFLICT);
        }
    }
    if (Registered(spec.model_key, spec.ns) != nullptr) return false;
    if (registry_.size() >= kMaxNamespaces) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    // Sized at first use, so a master without snapshots does not pay for
    // it, and never rehashed under the lock.
    if (registry_.empty()) tombstones_.reserve(tombstone_cap_);
    registry_.push_back(spec);
    return true;
}

const SnapshotNamespaceSpec* SnapshotTable::Registered(
    const std::string& model_key, const std::string& ns) const {
    for (const auto& spec : registry_) {
        if (spec.model_key == model_key && spec.ns == ns) return &spec;
    }
    return nullptr;
}

const SnapshotNamespaceSpec* SnapshotTable::NamespaceOf(
    const std::string& id) const {
    const size_t slash = id.find('/');
    if (slash == std::string::npos) return nullptr;
    const std::string_view ns(id.data(), slash);
    for (const auto& spec : registry_) {
        if (spec.ns == ns) return &spec;
    }
    return nullptr;
}

bool SnapshotTable::Ready(const Node& node, const Readable& readable) const {
    if (restored_ == 0) return true;
    for (const Node* n = &node; n != nullptr; n = Find(n->parent)) {
        if (!n->restored) continue;
        for (const auto* keys : {&n->keys, &n->state_keys}) {
            for (const auto& key : *keys) {
                if (!readable(n->tenant_id, key)) return false;
            }
        }
        if (n->restored.exchange(false)) --restored_;
    }
    return true;
}

uint64_t SnapshotTable::ResolveHint(const std::string& anchor,
                                    const SnapshotNamespaceSpec& spec,
                                    std::string_view hashes, uint64_t offset,
                                    uint64_t top, const Readable& readable,
                                    SnapshotMatchResponse* response,
                                    bool* missed) const {
    const bool kv_prefix = spec.resume == kResumeKvPrefix;
    const size_t hash_size = spec.none_hash.size() / 2;
    std::string own_id;
    const std::string* cur = &anchor;
    for (uint32_t steps = 0; !cur->empty() && steps <= kMaxHintWalk; ++steps) {
        const std::string* node_id = cur;
        const Node* node = kv_prefix ? Resolve(*cur, &node_id) : Find(*cur);
        const bool usable =
            node != nullptr &&
            (kv_prefix || (node->has_state && !node->state_lost)) &&
            !Doomed(*node) && Ready(*node, readable);
        if (steps == 0) *missed = !usable;
        if (node == nullptr) {
            auto tomb = tombstones_.find(*cur);
            if (tomb == tombstones_.end()) break;
            cur = &tomb->second.first;
            continue;
        }
        if (usable) {
            const uint64_t position =
                IdPosition(*cur, *node_id, *node, spec.granularity);
            if (position == 0) break;
            if (position <= top) {
                // A parent named by an alias links to its node, which may
                // sit on another prompt: only this request's own id at
                // that position (so a sent hash) is an answer.
                const uint64_t block = position / spec.hash_block_size;
                if (block <= offset) break;
                own_id.assign(spec.ns).push_back('/');
                AppendHex(
                    own_id,
                    hashes.substr((block - 1 - offset) * hash_size, hash_size));
                if (*cur != own_id) break;
                response->hint_used = steps == 0 ? "resolved" : "walked";
                response->snapshot_id = *cur;
                return position;
            }
        }
        cur = &node->parent;
    }
    return 0;
}

SnapshotMatchResponse SnapshotTable::Match(const SnapshotMatchRequest& request,
                                           const Readable& readable) const {
    SnapshotMatchResponse response;
    response.epoch = epoch_;
    std::vector<const SnapshotNamespaceSpec*> specs;
    for (const auto& spec : registry_) {
        if (spec.model_key == request.model_key) specs.push_back(&spec);
    }
    if (specs.empty()) {
        response.error = toInt(ErrorCode::SNAPSHOT_MODEL_NOT_REGISTERED);
        return response;
    }
    const SnapshotNamespaceSpec& registered = *specs.front();
    if (request.hash_algo != registered.hash_algo ||
        request.hash_block_size != registered.hash_block_size ||
        request.none_hash != registered.none_hash) {
        response.error = toInt(ErrorCode::SNAPSHOT_HASH_MISMATCH);
        return response;
    }
    const std::string_view hashes = request.block_hashes;
    const size_t hash_size = registered.none_hash.size() / 2;
    if (hashes.size() % hash_size != 0 ||
        hashes.size() / hash_size > kMaxMatchHashes ||
        request.hash_offset > kMaxMatchHashes) {
        response.error = toInt(ErrorCode::INVALID_PARAMS);
        return response;
    }
    const uint64_t offset = request.hash_offset;
    const uint64_t hashed_blocks = offset + hashes.size() / hash_size;
    uint64_t best = 0;
    const SnapshotNamespaceSpec* best_spec = nullptr;
    const uint64_t hint_block =
        request.hint_position / registered.hash_block_size;
    // kv_prefix: resumable positions are downward closed, so a hint that
    // is not itself a resume point caps the search below it.
    std::vector<uint64_t> cap_k(specs.size(), UINT64_MAX);
    if (request.hint_position > 0) {
        response.hint_used = "fallback";
        // Usable only if its hash was sent: hash_offset < hint_block.
        if (request.hint_position % registered.hash_block_size == 0 &&
            hint_block > offset && hint_block <= hashed_blocks) {
            for (size_t i = 0; i < specs.size(); ++i) {
                const auto* spec = specs[i];
                if (request.hint_position % spec->granularity != 0) continue;
                std::string anchor = spec->ns + "/";
                AppendHex(anchor,
                          hashes.substr((hint_block - 1 - offset) * hash_size,
                                        hash_size));
                SnapshotMatchResponse hit;
                bool missed = false;
                const uint64_t position = ResolveHint(
                    anchor, *spec, hashes, offset,
                    MaxResumePosition(request.num_tokens,
                                      hashed_blocks * spec->hash_block_size,
                                      *spec),
                    readable, &hit, &missed);
                if (missed && spec->resume == kResumeKvPrefix) {
                    cap_k[i] = request.hint_position / spec->granularity;
                }
                if (position > best) {
                    best = position;
                    best_spec = spec;
                    response.hint_used = hit.hint_used;
                    response.snapshot_id = hit.snapshot_id;
                }
            }
        }
    }
    std::string id;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto* spec = specs[i];
        const uint64_t g = spec->granularity;
        const uint64_t blocks_per_g = g / spec->hash_block_size;
        const uint64_t top = MaxResumePosition(
            request.num_tokens, hashed_blocks * spec->hash_block_size, *spec);
        if (top <= best) continue;
        auto probe = [&](uint64_t k) {
            id.assign(spec->ns).push_back('/');
            AppendHex(id,
                      hashes.substr((k * blocks_per_g - 1 - offset) * hash_size,
                                    hash_size));
            const Node* node =
                spec->resume == kResumeKvPrefix ? Resolve(id) : Find(id);
            return node != nullptr &&
                   (spec->resume == kResumeKvPrefix ||
                    (node->has_state && !node->state_lost)) &&
                   !Doomed(*node) && Ready(*node, readable);
        };
        // Hashes before `offset` were not sent: k > lo_k only.
        const uint64_t lo_k = std::max(best / g, offset / blocks_per_g);
        uint64_t hit_k = 0;
        if (spec->resume == kResumeKvPrefix) {
            // Positions along one prefix are downward closed: binary search.
            uint64_t lo = lo_k, hi = std::min(top / g, cap_k[i] - 1);
            while (lo < hi) {
                const uint64_t mid = lo + (hi - lo + 1) / 2;
                if (probe(mid)) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            if (lo > lo_k) hit_k = lo;
        } else {
            for (uint64_t k = top / g; k > lo_k; --k) {
                if (probe(k)) {
                    hit_k = k;
                    break;
                }
            }
        }
        if (hit_k > 0) {
            probe(hit_k);
            best = hit_k * g;
            best_spec = spec;
            response.snapshot_id = id;
            if (response.hint_used == "resolved" ||
                response.hint_used == "walked") {
                response.hint_used = "deeper";
            }
        }
    }
    response.m_tokens = best;
    if (best_spec != nullptr) response.ns = best_spec->ns;
    return response;
}

}  // namespace mooncake
