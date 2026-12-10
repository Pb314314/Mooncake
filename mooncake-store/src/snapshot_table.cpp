#include "snapshot_table.h"

#include <algorithm>
#include <chrono>

namespace mooncake {

namespace {

constexpr std::string_view kResumeState = "state";
constexpr std::string_view kResumeKvPrefix = "kv_prefix";

int64_t NowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

bool IsLowerHex(const std::string& s) {
    return !s.empty() && s.size() % 2 == 0 &&
           std::all_of(s.begin(), s.end(), [](char c) {
               return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}

void AppendHex(std::string& out, std::string_view bytes) {
    static constexpr char kDigits[] = "0123456789abcdef";
    for (unsigned char c : bytes) {
        out.push_back(kDigits[c >> 4]);
        out.push_back(kDigits[c & 15]);
    }
}

bool SameHashIdentity(const SnapshotNamespaceSpec& a,
                      const SnapshotNamespaceSpec& b) {
    return a.hash_algo == b.hash_algo &&
           a.hash_block_size == b.hash_block_size && a.none_hash == b.none_hash;
}

// vLLM's snapshot_matcher.max_snapshot_position: the last max(1, lookahead)
// tokens are recomputed and only hashed tokens can match.
uint64_t MaxResumePosition(uint64_t num_tokens, uint64_t hashed_tokens,
                           const SnapshotNamespaceSpec& spec) {
    const uint64_t tail = std::max<uint64_t>(1, spec.lookahead);
    const uint64_t limit =
        std::min(num_tokens > tail ? num_tokens - tail : 0, hashed_tokens);
    return limit / spec.granularity * spec.granularity;
}

// The position `id` names: node `node_id` itself or one of its aliases.
uint64_t PositionOf(const std::string& id, const std::string& node_id,
                    const SnapshotTable::Node& node, uint64_t g) {
    if (node.position == 0 || id == node_id) return node.position;
    auto it = std::find(node.aliases.begin(), node.aliases.end(), id);
    const uint64_t below = (node.aliases.end() - it) * g;
    return it == node.aliases.end() || below >= node.position
               ? 0
               : node.position - below;
}

}  // namespace

SnapshotTable::SnapshotTable(size_t tombstone_cap)
    : tombstone_cap_(tombstone_cap),
      epoch_(std::chrono::system_clock::now().time_since_epoch().count()) {
    tombstones_.reserve(tombstone_cap_);  // no rehash under the lock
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

void SnapshotTable::Touch(const std::string& id) {
    auto it = nodes_.find(id);
    if (it == nodes_.end()) return;
    Node& node = it->second;
    if (node.kv_prefix) {
        const bool leaf = node.children.empty();
        if (leaf) kv_leaves_.erase(node.leaf_it);
        node.last_used = ++clock_;
        if (leaf) node.leaf_it = kv_leaves_.emplace(node.last_used, id).first;
    } else if (node.has_state) {
        node.last_used = ++clock_;
        lru_.splice(lru_.begin(), lru_, node.lru_it);
    }
}

const std::string* SnapshotTable::LruVictim(int64_t now_ms) const {
    const std::string* victim = nullptr;
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
        if (nodes_.at(*it).lease_until_ms <= now_ms) {
            victim = &*it;
            break;
        }
    }
    for (const auto& [last_used, id] : kv_leaves_) {
        if (nodes_.at(id).lease_until_ms > now_ms) continue;
        if (victim == nullptr || last_used < nodes_.at(*victim).last_used) {
            return &id;
        }
        break;
    }
    return victim;
}

bool SnapshotTable::Lease(const std::string& id, int64_t until_ms) {
    Node& node = nodes_.at(id);
    node.state_read = true;
    node.lease_until_ms = std::max(node.lease_until_ms, until_ms);
    if (node.has_state) {
        Touch(id);
        return false;
    }
    AttachState(id, {});
    return true;
}

void SnapshotTable::Insert(const SnapshotCommitRequest& request,
                           const TenantId& tenant, uint64_t state_bytes) {
    const std::string& id = request.id;
    EraseTombstone(id);
    if (!request.parent.empty()) {
        Node& parent = nodes_.at(request.parent);
        if (parent.kv_prefix && parent.children.empty()) {
            kv_leaves_.erase(parent.leaf_it);
        }
        parent.children.insert(id);
    }
    Node& node = nodes_[id];
    node.tenant_id = tenant;
    node.parent = request.parent;
    node.keys = request.keys;
    node.state_keys = request.state_keys;
    node.has_state = true;
    node.position = request.position;
    node.aliases = request.aliases;
    node.state_bytes = state_bytes;
    node.state_since_ms = NowMs();
    node.kv_prefix = IsKvPrefix(id);
    node.last_used = ++clock_;
    if (node.kv_prefix) {
        node.leaf_it = kv_leaves_.emplace(node.last_used, id).first;
    } else {
        lru_.push_front(id);
        node.lru_it = lru_.begin();
    }
    for (const auto& alias : node.aliases) {
        aliases_[alias].push_back(id);
        EraseTombstone(alias);
    }
}

void SnapshotTable::AttachState(const std::string& id,
                                std::vector<std::string> state_keys,
                                uint64_t state_bytes) {
    Node& node = nodes_.at(id);
    node.state_keys = std::move(state_keys);
    node.has_state = true;
    node.state_bytes = state_bytes;
    node.state_since_ms = NowMs();
    node.state_read = false;
    node.last_used = ++clock_;
    lru_.push_front(id);
    node.lru_it = lru_.begin();
}

void SnapshotTable::DropStateOnly(const std::string& id, Node& node,
                                  Effects* effects) {
    if (!node.has_state || (node.kv_prefix && node.state_keys.empty())) {
        return;
    }
    for (const auto& key : node.state_keys) {
        effects->released.emplace_back(node.tenant_id, key);
    }
    if (!node.state_keys.empty()) {
        const double byte_seconds = static_cast<double>(node.state_bytes) *
                                    (NowMs() - node.state_since_ms) / 1000.0;
        ++stats_.dropped;
        stats_.bytes_dropped += node.state_bytes;
        stats_.byte_seconds += byte_seconds;
        if (!node.state_read) {
            ++stats_.dropped_never_read;
            stats_.byte_seconds_never_read += byte_seconds;
        }
    }
    node.state_keys.clear();
    node.state_bytes = 0;
    effects->changed.push_back(id);
    if (node.kv_prefix) return;  // resumes without state
    node.has_state = false;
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
        p.children.erase(id);
        if (p.kv_prefix && p.children.empty()) {
            p.leaf_it = kv_leaves_.emplace(p.last_used, parent->first).first;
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
    nodes_.erase(it);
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
    auto it = nodes_.find(id);
    if (it == nodes_.end()) return;
    DropStateOnly(id, it->second, effects);
    FreeCascade(id, effects);
}

void SnapshotTable::EvictState(const std::string& id, Effects* effects) {
    auto it = nodes_.find(id);
    if (it == nodes_.end()) return;
    DropStateOnly(id, it->second, effects);
    if (it->second.kv_prefix) {
        EraseNode(id, effects);  // a leaf (LruVictim)
    } else if (it->second.children.empty()) {
        to_free_.push_back(id);
    }
}

bool SnapshotTable::IsKvPrefix(const std::string& id) const {
    const std::string_view ns(id.data(), std::min(id.find('/'), id.size()));
    return ns.size() < id.size() &&
           std::any_of(registry_.begin(), registry_.end(), [&](const auto& s) {
               return s.ns == ns && s.resume == kResumeKvPrefix;
           });
}

bool SnapshotTable::FreeSome(size_t budget, Effects* effects) {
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
    auto any_lost = [&](const TenantId& tenant,
                        const std::vector<std::string>& keys) {
        return std::any_of(keys.begin(), keys.end(), [&](const auto& key) {
            return scoped_keys.count(tenant.MakeScopedKey(key)) > 0;
        });
    };
    std::vector<std::string> lost_kv, lost_state;
    for (const auto& [id, node] : nodes_) {
        if (any_lost(node.tenant_id, node.keys)) {
            lost_kv.push_back(id);
        } else if (any_lost(node.tenant_id, node.state_keys)) {
            lost_state.push_back(id);
        }
    }
    for (const auto& id : lost_kv) {
        const Node* node = Find(id);
        if (node == nullptr) continue;  // in a subtree freed already
        const std::string parent = node->parent;
        FreeSubtree(id, effects);
        FreeCascade(parent, effects);
    }
    for (const auto& id : lost_state) DropState(id, effects);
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

SnapshotTableImage SnapshotTable::Export() const {
    SnapshotTableImage image;
    std::vector<std::pair<uint64_t, const std::string*>> lru;
    for (const auto& [id, node] : nodes_) {
        image.nodes.push_back(*RecordOf(id));
        if (node.has_state) lru.emplace_back(node.last_used, &id);
    }
    std::sort(lru.begin(), lru.end());
    for (const auto& [last_used, id] : lru) image.lru.push_back(*id);
    image.registry = registry_;
    return image;
}

std::vector<std::string> SnapshotTable::Import(
    const SnapshotTableImage& image,
    const std::function<bool(const TenantId&, const std::vector<std::string>&)>&
        acquire,
    Effects* effects) {
    nodes_.clear();
    lru_.clear();
    kv_leaves_.clear();
    aliases_.clear();
    tombstones_.clear();
    tombstone_fifo_.clear();
    to_free_.clear();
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
    std::vector<std::string> dropped;
    for (const auto* entry : order) {
        const SnapshotNodeRecord& record = *entry;
        if (record.id.empty() || nodes_.count(record.id) > 0) continue;
        const TenantId tenant(record.tenant_id);
        if ((!record.parent.empty() && nodes_.count(record.parent) == 0) ||
            !acquire(tenant, record.keys)) {
            dropped.push_back(record.id);
            continue;
        }
        bool has_state = record.has_state;
        if (has_state && !acquire(tenant, record.state_keys)) {
            has_state = false;
            dropped.push_back(record.id);
        }
        Insert({.id = record.id,
                .parent = record.parent,
                .keys = record.keys,
                .state_keys =
                    has_state ? record.state_keys : std::vector<std::string>{},
                .aliases = record.aliases,
                .position = record.position},
               tenant);
        Node& node = nodes_.at(record.id);
        node.restored = true;
        ++restored_;
        if (!has_state && !node.kv_prefix) {
            node.has_state = false;
            lru_.erase(node.lru_it);
        }
    }
    for (const auto& id : image.lru) Touch(id);
    std::vector<std::string> leaves;
    for (const auto& [id, node] : nodes_) {
        if (!node.has_state && node.children.empty()) leaves.push_back(id);
    }
    for (const auto& id : leaves) FreeCascade(id, effects);
    return dropped;
}

tl::expected<bool, ErrorCode> SnapshotTable::Register(
    const SnapshotNamespaceSpec& spec) {
    if (spec.model_key.empty() || spec.ns.empty() || spec.hash_algo.empty() ||
        !IsLowerHex(spec.none_hash) || spec.hash_block_size == 0 ||
        spec.granularity == 0 || spec.granularity % spec.hash_block_size != 0 ||
        (spec.resume != kResumeState && spec.resume != kResumeKvPrefix) ||
        spec.key_prefixes.size() > kMaxKeyPrefixes ||
        std::any_of(spec.key_prefixes.begin(), spec.key_prefixes.end(),
                    [](const auto& p) { return p.empty(); })) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    for (auto& existing : registry_) {
        if (existing.ns == spec.ns &&
            (!SameHashIdentity(existing, spec) ||
             existing.granularity != spec.granularity ||
             existing.lookahead != spec.lookahead ||
             existing.resume != spec.resume)) {
            return tl::make_unexpected(ErrorCode::SNAPSHOT_REGISTRY_CONFLICT);
        }
        if (existing.model_key == spec.model_key &&
            !SameHashIdentity(existing, spec)) {
            return tl::make_unexpected(ErrorCode::SNAPSHOT_REGISTRY_CONFLICT);
        }
    }
    if (auto* existing = const_cast<SnapshotNamespaceSpec*>(
            Registered(spec.model_key, spec.ns))) {
        bool added = false;
        for (const auto& prefix : spec.key_prefixes) {
            auto& prefixes = existing->key_prefixes;
            if (std::find(prefixes.begin(), prefixes.end(), prefix) !=
                prefixes.end()) {
                continue;
            }
            if (prefixes.size() >= kMaxKeyPrefixes) {
                return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
            }
            prefixes.push_back(prefix);
            added = true;
        }
        return added;
    }
    if (registry_.size() >= kMaxNamespaces) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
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
                                    uint64_t top, const Readable& readable,
                                    SnapshotMatchResponse* response) const {
    const bool kv_prefix = spec.resume == kResumeKvPrefix;
    const std::string* cur = &anchor;
    for (uint32_t steps = 0; !cur->empty() && steps <= kMaxHintWalk; ++steps) {
        const std::string* node_id = cur;
        const Node* node = kv_prefix ? Resolve(*cur, &node_id) : Find(*cur);
        if (node == nullptr) {
            auto tomb = tombstones_.find(*cur);
            if (tomb == tombstones_.end()) break;
            cur = &tomb->second.first;
            continue;
        }
        if ((kv_prefix || node->has_state) && Ready(*node, readable)) {
            const uint64_t position =
                PositionOf(*cur, *node_id, *node, spec.granularity);
            if (position == 0) break;
            if (position <= top) {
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
    response.hash_algo = registered.hash_algo;
    response.hash_block_size = registered.hash_block_size;
    response.none_hash = registered.none_hash;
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
    if (request.hint_position > 0) {
        response.hint_used = "fallback";
        // Usable only if its hash was sent: hash_offset < hint_block.
        if (request.hint_position % registered.hash_block_size == 0 &&
            hint_block > offset && hint_block <= hashed_blocks) {
            for (const auto* spec : specs) {
                if (request.hint_position % spec->granularity != 0) continue;
                std::string anchor = spec->ns + "/";
                AppendHex(anchor,
                          hashes.substr((hint_block - 1 - offset) * hash_size,
                                        hash_size));
                SnapshotMatchResponse hit;
                const uint64_t position = ResolveHint(
                    anchor, *spec,
                    MaxResumePosition(request.num_tokens,
                                      hashed_blocks * spec->hash_block_size,
                                      *spec),
                    readable, &hit);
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
    for (const auto* spec : specs) {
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
                   (spec->resume == kResumeKvPrefix || node->has_state) &&
                   Ready(*node, readable);
        };
        // Hashes before `offset` were not sent: k > lo_k only.
        const uint64_t lo_k = std::max(best / g, offset / blocks_per_g);
        uint64_t hit_k = 0;
        if (spec->resume == kResumeKvPrefix) {
            // Positions along one prefix are downward closed: binary search.
            uint64_t lo = lo_k, hi = top / g;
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
