#include "snapshot_table.h"

#include <algorithm>
#include <chrono>
#include <string_view>

namespace mooncake {

std::vector<std::string> SnapshotTable::UniqueKeys(
    const std::vector<std::string>& keys) {
    std::vector<std::string> unique;
    unique.reserve(keys.size());
    std::unordered_set<std::string_view> seen;
    seen.reserve(keys.size());
    for (const auto& key : keys) {
        if (seen.insert(key).second) {
            unique.push_back(key);
        }
    }
    return unique;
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
        if (alias == aliases_.end()) {
            return nullptr;
        }
        // Owners are erased from the list when freed: the first one lives.
        it = nodes_.find(alias->second.front());
    }
    if (node_id != nullptr) {
        *node_id = &it->first;
    }
    return &it->second;
}

void SnapshotTable::DropAliases(const std::string& id, const Node& node) {
    for (const auto& alias : node.aliases) {
        auto it = aliases_.find(alias);
        if (it == aliases_.end()) {
            continue;
        }
        auto& owners = it->second;
        owners.erase(std::find(owners.begin(), owners.end(), id));
        if (owners.empty()) {
            aliases_.erase(it);
            // The KV below the alias' position stays in the parent's chain.
            AddTombstone(alias, node.parent);
        }
        --alias_entries_;
    }
}

uint64_t SnapshotTable::MaxResumePosition(uint64_t num_tokens,
                                          uint64_t num_hashed_tokens,
                                          uint64_t granularity,
                                          uint64_t lookahead) {
    const uint64_t tail = std::max<uint64_t>(1, lookahead);
    uint64_t limit = num_tokens > tail ? num_tokens - tail : 0;
    limit = std::min(limit, num_hashed_tokens);
    return limit / granularity * granularity;
}

namespace {

constexpr char kHexDigits[] = "0123456789abcdef";

bool ValidSpecString(const std::string& s) {
    return !s.empty() && s.size() <= SnapshotTable::kMaxRegistryStringBytes;
}

bool ValidLowerHex(const std::string& s) {
    return !s.empty() && s.size() % 2 == 0 &&
           s.size() <= SnapshotTable::kMaxRegistryStringBytes &&
           std::all_of(s.begin(), s.end(), [](char c) {
               return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}

bool SameHashIdentity(const SnapshotNamespaceSpec& a,
                      const SnapshotNamespaceSpec& b) {
    return a.hash_block_size == b.hash_block_size &&
           a.hash_algo == b.hash_algo && a.none_hash == b.none_hash;
}

bool SameParams(const SnapshotNamespaceSpec& a,
                const SnapshotNamespaceSpec& b) {
    return a.granularity == b.granularity && SameHashIdentity(a, b) &&
           a.lookahead == b.lookahead && a.resume == b.resume;
}

}  // namespace

tl::expected<bool, ErrorCode> SnapshotTable::Register(
    const SnapshotNamespaceSpec& spec) {
    if (!ValidSpecString(spec.model_key) || !ValidSpecString(spec.ns) ||
        !ValidSpecString(spec.hash_algo) || !ValidLowerHex(spec.none_hash) ||
        spec.granularity == 0 || spec.hash_block_size == 0 ||
        spec.granularity % spec.hash_block_size != 0 ||
        (spec.resume != kResumeState && spec.resume != kResumeKvPrefix) ||
        spec.key_prefixes.size() > kMaxKeyPrefixes ||
        !std::all_of(spec.key_prefixes.begin(), spec.key_prefixes.end(),
                     ValidSpecString)) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    for (const auto& existing : registry_) {
        if (existing.ns == spec.ns && !SameParams(existing, spec)) {
            return tl::make_unexpected(ErrorCode::SNAPSHOT_REGISTRY_CONFLICT);
        }
    }
    for (auto& existing : registry_) {
        if (existing.ns != spec.ns || existing.model_key != spec.model_key) {
            continue;
        }
        // Key prefixes accumulate (an engine of another version or layout
        // may write under others); the rest is identical.
        bool added = false;
        for (const auto& prefix : spec.key_prefixes) {
            if (std::find(existing.key_prefixes.begin(),
                          existing.key_prefixes.end(),
                          prefix) == existing.key_prefixes.end()) {
                if (existing.key_prefixes.size() >= kMaxKeyPrefixes) {
                    return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
                }
                existing.key_prefixes.push_back(prefix);
                added = true;
            }
        }
        return added;
    }
    auto& indices = registry_by_model_[spec.model_key];
    for (size_t i : indices) {
        if (!SameHashIdentity(registry_[i], spec)) {
            return tl::make_unexpected(ErrorCode::SNAPSHOT_REGISTRY_CONFLICT);
        }
    }
    if (indices.size() >= kMaxNamespacesPerModel ||
        registry_.size() >= kMaxNamespaces) {
        if (indices.empty()) registry_by_model_.erase(spec.model_key);
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    indices.push_back(registry_.size());
    registry_.push_back(spec);
    return true;
}

const SnapshotNamespaceSpec* SnapshotTable::Registered(
    const std::string& model_key, const std::string& ns) const {
    auto it = registry_by_model_.find(model_key);
    if (it == registry_by_model_.end()) {
        return nullptr;
    }
    for (size_t i : it->second) {
        if (registry_[i].ns == ns) {
            return &registry_[i];
        }
    }
    return nullptr;
}

std::vector<SnapshotNamespaceSpec> SnapshotTable::Registry(
    const std::string& model_key) const {
    if (model_key.empty()) {
        return registry_;
    }
    std::vector<SnapshotNamespaceSpec> out;
    auto it = registry_by_model_.find(model_key);
    if (it != registry_by_model_.end()) {
        for (size_t i : it->second) out.push_back(registry_[i]);
    }
    return out;
}

tl::expected<SnapshotMatchResponse, ErrorCode> SnapshotTable::Match(
    const SnapshotMatchKey& key, const std::vector<std::string>& hashes,
    bool hashes_are_hex, uint64_t num_tokens,
    const SnapshotMatchHint& hint) const {
    auto it = registry_by_model_.find(key.model_key);
    if (it == registry_by_model_.end()) {
        return tl::make_unexpected(ErrorCode::SNAPSHOT_MODEL_NOT_REGISTERED);
    }
    if (key.hash_algo.empty() || key.hash_block_size == 0 ||
        key.none_hash.empty()) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    SnapshotMatchResponse response;
    response.epoch = counters_.removed_log_epoch;
    // One hash identity per model key (Register).
    const SnapshotNamespaceSpec& registered = registry_[it->second.front()];
    response.hash_algo = registered.hash_algo;
    response.hash_block_size = registered.hash_block_size;
    response.none_hash = registered.none_hash;
    if (key.hash_algo != registered.hash_algo ||
        key.hash_block_size != registered.hash_block_size ||
        key.none_hash != registered.none_hash) {
        response.hash_mismatch = true;
        return response;
    }
    // Block hashes are as long as NONE_HASH; ids carry them whole.
    const size_t hash_len = hashes_are_hex ? registered.none_hash.size()
                                           : registered.none_hash.size() / 2;
    for (const auto& hash : hashes) {
        if (hash.size() != hash_len) {
            return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
        }
    }
    const uint64_t offset = hint.hash_offset;
    const uint64_t num_hashes = offset + hashes.size();
    std::string id;
    uint64_t best = 0;
    const SnapshotNamespaceSpec* best_spec = nullptr;
    if (!hint.hint_id.empty()) {
        best = ResolveHint(hint.hint_id, it->second, num_tokens, num_hashes,
                           &best_spec, &response);
    }
    for (size_t index : it->second) {
        const SnapshotNamespaceSpec& spec = registry_[index];
        const uint64_t g = spec.granularity;
        const uint64_t top = MaxResumePosition(
            num_tokens, num_hashes * spec.hash_block_size, g, spec.lookahead);
        if (top <= best) {
            continue;
        }
        // id(k * g); positions are multiples of g, so of hash_block_size.
        // Hashes before `offset` were not sent: only k with
        // k * g / hash_block_size > offset can be probed.
        auto probe = [&](uint64_t k) {
            const std::string& hash =
                hashes[k * g / spec.hash_block_size - 1 - offset];
            id.assign(spec.ns);
            id.push_back('/');
            if (hashes_are_hex) {
                id.append(hash);
            } else {
                for (unsigned char c : hash) {
                    id.push_back(kHexDigits[c >> 4]);
                    id.push_back(kHexDigits[c & 0xf]);
                }
            }
            ++response.checked;
            // kv_prefix: any live node's chain holds the KV; state: only a
            // node itself (not an alias) with state.
            if (spec.resume == kResumeKvPrefix) {
                return Resolve(id) != nullptr;
            }
            const Node* node = Find(id);
            return node != nullptr && node->has_state;
        };
        const uint64_t first_k =
            (offset * spec.hash_block_size + g) / g;  // smallest probeable
        const uint64_t lo_k = std::max(best / g, first_k - 1);
        uint64_t hit_k = 0;
        if (spec.resume == kResumeKvPrefix) {
            // Resume positions along one prefix are downward closed (a
            // node's chain covers every position below it), so binary
            // search; every answer is still a probed, live position.
            uint64_t lo = lo_k;
            uint64_t hi = top / g;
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
            best = hit_k * g;
            best_spec = &spec;
            // Rebuild the hit's id (the last probe may have been another).
            probe(hit_k);
            --response.checked;
            response.snapshot_id = id;
            if (!hint.hint_id.empty() && response.hint_used != "fallback") {
                response.hint_used = "deeper";
            }
        }
    }
    response.m_tokens = best;
    if (best_spec != nullptr) {
        response.ns = best_spec->ns;
    }
    return response;
}

uint64_t SnapshotTable::ResolveHint(const std::string& hint_id,
                                    const std::vector<size_t>& namespaces,
                                    uint64_t num_tokens, uint64_t num_hashes,
                                    const SnapshotNamespaceSpec** spec_out,
                                    SnapshotMatchResponse* response) const {
    response->hint_used = "fallback";
    response->walk_steps = 0;
    // The hint must be an id of one of the model key's namespaces.
    const SnapshotNamespaceSpec* spec = nullptr;
    for (size_t index : namespaces) {
        const auto& candidate = registry_[index];
        if (hint_id.size() > candidate.ns.size() &&
            hint_id.compare(0, candidate.ns.size(), candidate.ns) == 0 &&
            hint_id[candidate.ns.size()] == '/') {
            spec = &candidate;
            break;
        }
    }
    if (spec == nullptr) {
        return 0;
    }
    const bool kv_prefix = spec->resume == kResumeKvPrefix;
    const uint64_t g = spec->granularity;
    const uint64_t top = MaxResumePosition(
        num_tokens, num_hashes * spec->hash_block_size, g, spec->lookahead);
    // Walk from the hint to the nearest resume point at most `top` deep:
    // live nodes by parent, freed ones (and dead aliases) by tombstone.
    const std::string* cur = &hint_id;
    uint32_t steps = 0;
    while (!cur->empty() && steps <= kMaxHintWalk) {
        const std::string* node_id = nullptr;
        const Node* node =
            kv_prefix ? Resolve(*cur, &node_id) : Find(*cur);
        if (node != nullptr) {
            if (node_id == nullptr) {
                node_id = cur;
            }
            // kv_prefix: every live node's chain holds its KV; state: only
            // a node with state. A position the commit did not give cannot
            // be answered.
            if (kv_prefix || node->has_state) {
                const uint64_t position = PositionOf(*cur, *node_id, *node, g);
                if (position == 0) {
                    return 0;
                }
                if (position <= top) {
                    response->hint_used = steps == 0 ? "resolved" : "walked";
                    response->walk_steps = steps;
                    response->snapshot_id = *cur;
                    *spec_out = spec;
                    return position;
                }
            }
            cur = &node->parent;
        } else {
            auto tomb = tombstones_.find(*cur);
            if (tomb == tombstones_.end()) {
                break;
            }
            cur = &tomb->second.parent;
        }
        ++steps;
    }
    response->walk_steps = steps;
    return 0;
}

std::optional<SnapshotNodeRecord> SnapshotTable::RecordOf(
    const std::string& id) const {
    auto it = nodes_.find(id);
    if (it == nodes_.end()) {
        return std::nullopt;
    }
    const Node& node = it->second;
    return SnapshotNodeRecord{
        .id = id,
        .tenant_id = std::string(node.tenant_id.value()),
        .parent = node.parent,
        .keys = node.keys,
        .state_keys = node.state_keys,
        .meta = node.meta,
        .has_state = node.has_state,
        .aliases = node.aliases.empty()
                       ? std::nullopt
                       : std::optional<std::vector<std::string>>(
                             node.aliases),
        .position = node.position == 0
                        ? std::nullopt
                        : std::optional<uint64_t>(node.position),
    };
}

bool SnapshotTable::Touch(const std::string& id) {
    auto it = nodes_.find(id);
    if (it == nodes_.end() || !it->second.has_state) {
        return false;
    }
    lru_.splice(lru_.begin(), lru_, it->second.lru_it);
    return true;
}

SnapshotTable::SnapshotTable(size_t tombstone_cap)
    : tombstone_cap_(tombstone_cap) {
    // Distinct per master instance: nanoseconds since the epoch.
    counters_.removed_log_epoch = static_cast<uint64_t>(
        std::chrono::system_clock::now().time_since_epoch().count());
}

void SnapshotTable::AddRef(const std::string& id, const TenantId& tenant_id,
                           const std::string& key, uint64_t size, bool state) {
    auto [it, inserted] = objects_.try_emplace(ObjectId(tenant_id, key));
    Object& object = it->second;
    if (inserted) {
        object.tenant_id = tenant_id;
        object.key = key;
        object.size = size;
        referenced_bytes_ += size;
    }
    object.users.emplace_back(id, state);
    if (state) {
        if (object.state_refs++ == 0) {
            ++state_objects_;
            state_bytes_ += object.size;
        }
    } else {
        if (object.kv_refs++ == 0) {
            ++kv_objects_;
            kv_bytes_ += object.size;
        }
    }
}

void SnapshotTable::DropRef(const std::string& id, const TenantId& tenant_id,
                            const std::string& key, bool state,
                            Effects* effects) {
    auto it = objects_.find(ObjectId(tenant_id, key));
    if (it == objects_.end()) {
        return;
    }
    Object& object = it->second;
    uint32_t& refs = state ? object.state_refs : object.kv_refs;
    if (refs == 0) {
        return;
    }
    auto user = std::find(object.users.begin(), object.users.end(),
                          std::pair<std::string, bool>(id, state));
    if (user != object.users.end()) {
        *user = std::move(object.users.back());
        object.users.pop_back();
    }
    if (--refs == 0) {
        if (state) {
            --state_objects_;
            state_bytes_ -= object.size;
        } else {
            --kv_objects_;
            kv_bytes_ -= object.size;
        }
    }
    const bool unreferenced = object.state_refs == 0 && object.kv_refs == 0;
    effects->released.push_back(Released{.tenant_id = tenant_id,
                                         .key = key,
                                         .size = object.size,
                                         .unreferenced = unreferenced});
    if (unreferenced) {
        referenced_bytes_ -= object.size;
        objects_.erase(it);
    }
}

void SnapshotTable::Insert(const std::string& id, const TenantId& tenant_id,
                           const std::string& parent,
                           std::vector<std::string> keys,
                           const std::vector<uint64_t>& key_sizes,
                           std::vector<std::string> state_keys,
                           const std::vector<uint64_t>& state_sizes,
                           const std::string& meta,
                           std::vector<std::string> aliases,
                           uint64_t position) {
    EraseTombstone(id);
    for (size_t i = 0; i < keys.size(); ++i) {
        AddRef(id, tenant_id, keys[i], key_sizes[i], /*state=*/false);
    }
    for (size_t i = 0; i < state_keys.size(); ++i) {
        AddRef(id, tenant_id, state_keys[i], state_sizes[i], /*state=*/true);
    }
    if (!parent.empty()) {
        nodes_.at(parent).children.insert(id);
    }
    Node& node = nodes_[id];
    node.tenant_id = tenant_id;
    node.parent = parent;
    node.keys = std::move(keys);
    node.state_keys = std::move(state_keys);
    node.meta = meta;
    node.has_state = true;
    node.position = position;
    lru_.push_front(id);
    node.lru_it = lru_.begin();
    std::erase(aliases, id);
    node.aliases = UniqueKeys(aliases);
    for (const auto& alias : node.aliases) {
        aliases_[alias].push_back(id);
        EraseTombstone(alias);
    }
    alias_entries_ += node.aliases.size();
}

void SnapshotTable::AttachState(const std::string& id,
                                std::vector<std::string> state_keys,
                                const std::vector<uint64_t>& state_sizes) {
    Node& node = nodes_.at(id);
    for (size_t i = 0; i < state_keys.size(); ++i) {
        AddRef(id, node.tenant_id, state_keys[i], state_sizes[i],
               /*state=*/true);
    }
    node.state_keys = std::move(state_keys);
    node.has_state = true;
    lru_.push_front(id);
    node.lru_it = lru_.begin();
}

void SnapshotTable::DropStateOnly(const std::string& id, Node& node,
                                  Effects* effects) {
    if (!node.has_state) {
        return;
    }
    effects->state_dropped.push_back(id);
    for (const auto& key : node.state_keys) {
        DropRef(id, node.tenant_id, key, /*state=*/true, effects);
    }
    node.state_keys.clear();
    node.has_state = false;
    lru_.erase(node.lru_it);
}

void SnapshotTable::EraseNode(const std::string& id, Effects* effects) {
    auto it = nodes_.find(id);
    Node& node = it->second;
    for (const auto& key : node.keys) {
        DropRef(id, node.tenant_id, key, /*state=*/false, effects);
    }
    if (!node.parent.empty()) {
        auto parent = nodes_.find(node.parent);
        if (parent != nodes_.end()) {
            parent->second.children.erase(id);
        }
    }
    DropAliases(id, node);
    AddTombstone(id, node.parent);
    effects->freed.push_back(id);
    ++counters_.nodes_freed;
    nodes_.erase(it);
}

void SnapshotTable::SetTombstoneCap(size_t cap) {
    tombstone_cap_ = cap;
    while (tombstones_.size() > tombstone_cap_) {
        EraseTombstone(tombstone_fifo_.front());
        ++tombstones_evicted_;
    }
}

namespace {
// Heap bytes of one tombstone beyond its strings: map node (key, parent,
// time, iterator, hash link), bucket, list node (key copy, links).
constexpr uint64_t kTombstoneOverheadBytes = 160;

uint64_t HeapBytes(const std::string& s) {
    // Short strings live inline (SSO).
    return s.size() > 15 ? s.capacity() + 1 : 0;
}
}  // namespace

void SnapshotTable::AddTombstone(const std::string& id,
                                 const std::string& parent) {
    if (tombstone_cap_ == 0) {
        return;
    }
    EraseTombstone(id);
    while (tombstones_.size() >= tombstone_cap_) {
        EraseTombstone(tombstone_fifo_.front());
        ++tombstones_evicted_;
    }
    tombstone_fifo_.push_back(id);
    auto& tomb = tombstones_[id];
    tomb.parent = parent;
    tomb.freed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    tomb.fifo_it = std::prev(tombstone_fifo_.end());
    tombstone_bytes_ += kTombstoneOverheadBytes + 2 * HeapBytes(id) +
                        HeapBytes(tomb.parent);
}

void SnapshotTable::EraseTombstone(const std::string& id) {
    auto it = tombstones_.find(id);
    if (it == tombstones_.end()) {
        return;
    }
    tombstone_bytes_ -= kTombstoneOverheadBytes + 2 * HeapBytes(it->first) +
                        HeapBytes(it->second.parent);
    tombstone_fifo_.erase(it->second.fifo_it);
    tombstones_.erase(it);
}

uint64_t SnapshotTable::PositionOf(const std::string& id,
                                   const std::string& node_id,
                                   const Node& node, uint64_t g) {
    if (node.position == 0 || id == node_id) {
        return node.position;
    }
    auto it = std::find(node.aliases.begin(), node.aliases.end(), id);
    const uint64_t below = (node.aliases.end() - it) * g;
    if (it == node.aliases.end() || below >= node.position) {
        return 0;
    }
    return node.position - below;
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

bool SnapshotTable::DropState(const std::string& id, Effects* effects) {
    auto it = nodes_.find(id);
    if (it == nodes_.end()) {
        return false;
    }
    DropStateOnly(id, it->second, effects);
    FreeCascade(id, effects);
    return true;
}

void SnapshotTable::FreeSubtree(const std::string& root, Effects* effects) {
    // Post-order without recursion: a node goes after all its children.
    std::vector<std::pair<std::string, bool>> stack{{root, false}};
    while (!stack.empty()) {
        auto [id, expanded] = std::move(stack.back());
        stack.pop_back();
        auto it = nodes_.find(id);
        if (it == nodes_.end()) {
            continue;
        }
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
    if (scoped_keys.empty()) {
        return;
    }
    std::vector<std::string> lost_state;
    std::vector<std::string> lost_kv;
    for (const auto& scoped : scoped_keys) {
        auto it = objects_.find(scoped);
        if (it == objects_.end()) continue;
        for (const auto& [id, state] : it->second.users) {
            (state ? lost_state : lost_kv).push_back(id);
        }
    }
    for (const auto& id : lost_kv) {
        auto it = nodes_.find(id);
        if (it == nodes_.end()) {
            continue;  // inside a subtree freed already
        }
        ++counters_.lost_object_drops;
        const std::string parent = it->second.parent;
        FreeSubtree(id, effects);
        FreeCascade(parent, effects);
    }
    for (const auto& id : lost_state) {
        auto it = nodes_.find(id);
        if (it == nodes_.end() || !it->second.has_state) {
            continue;
        }
        ++counters_.lost_object_drops;
        DropState(id, effects);
    }
}

const std::string* SnapshotTable::LruVictim() const {
    return lru_.empty() ? nullptr : &lru_.back();
}

void SnapshotTable::LogRemoved(const std::string& id) {
    removed_log_.push_back(id);
    removed_log_bytes_ += id.size();
    while (removed_log_.size() > kRemovedLogCapacity ||
           removed_log_bytes_ > kRemovedLogMaxBytes) {
        removed_log_bytes_ -= removed_log_.front().size();
        removed_log_.pop_front();
        ++removed_base_;
        ++counters_.removed_log_truncated;
    }
}

SnapshotRemovedSinceResponse SnapshotTable::RemovedSince(
    uint64_t cursor) const {
    SnapshotRemovedSinceResponse response;
    response.cursor = removed_base_ + removed_log_.size();
    response.epoch = counters_.removed_log_epoch;
    response.truncated = cursor < removed_base_ || cursor > response.cursor;
    const uint64_t begin = std::max(cursor, removed_base_);
    for (uint64_t c = begin; c < response.cursor; ++c) {
        response.removed.push_back(removed_log_[c - removed_base_]);
    }
    return response;
}

uint32_t SnapshotTable::ObjectRefs(const TenantId& tenant_id,
                                   const std::string& key) const {
    auto it = objects_.find(ObjectId(tenant_id, key));
    return it == objects_.end() ? 0
                                : it->second.kv_refs + it->second.state_refs;
}

void SnapshotTable::ForEachObject(
    const std::function<void(const TenantId&, const std::string&, uint32_t)>&
        fn) const {
    for (const auto& [_, object] : objects_) {
        fn(object.tenant_id, object.key, object.kv_refs + object.state_refs);
    }
}

SnapshotTableImage SnapshotTable::Export() const {
    SnapshotTableImage image;
    image.nodes.reserve(nodes_.size());
    // Roots first, then breadth-first: parents always precede children.
    std::vector<const std::string*> order;
    order.reserve(nodes_.size());
    for (const auto& [id, node] : nodes_) {
        if (node.parent.empty()) {
            order.push_back(&id);
        }
    }
    for (size_t i = 0; i < order.size(); ++i) {
        for (const auto& child : nodes_.at(*order[i]).children) {
            order.push_back(&nodes_.find(child)->first);
        }
    }
    for (const std::string* id : order) {
        image.nodes.push_back(*RecordOf(*id));
    }
    image.lru.assign(lru_.rbegin(), lru_.rend());
    if (!registry_.empty()) {
        image.registry = registry_;
    }
    return image;
}

SnapshotTableImage SnapshotTable::ImageFromRecords(
    std::vector<SnapshotNodeRecord> records) {
    SnapshotTableImage image;
    std::unordered_map<std::string_view, std::vector<size_t>> children;
    std::unordered_set<std::string_view> ids;
    for (const auto& record : records) ids.insert(record.id);
    std::vector<size_t> order;
    order.reserve(records.size());
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& record = records[i];
        if (record.has_state) image.lru.push_back(record.id);
        if (record.parent.empty() || ids.count(record.parent) == 0) {
            order.push_back(i);
        } else {
            children[record.parent].push_back(i);
        }
    }
    for (size_t i = 0; i < order.size(); ++i) {
        auto it = children.find(records[order[i]].id);
        if (it == children.end()) continue;
        order.insert(order.end(), it->second.begin(), it->second.end());
    }
    // A parent cycle never reaches a root: such records are left out.
    image.nodes.reserve(order.size());
    for (size_t i : order) image.nodes.push_back(std::move(records[i]));
    return image;
}

size_t SnapshotTable::Import(
    const SnapshotTableImage& image,
    const std::function<std::optional<uint64_t>(
        const TenantId&, const std::string&)>& object_size) {
    nodes_.clear();
    objects_.clear();
    lru_.clear();
    tombstones_.clear();
    tombstone_fifo_.clear();
    tombstone_bytes_ = 0;
    aliases_.clear();
    alias_entries_ = 0;
    registry_.clear();
    registry_by_model_.clear();
    for (const auto& spec : image.registry.value_or(
             std::vector<SnapshotNamespaceSpec>{})) {
        (void)Register(spec);
    }
    state_objects_ = state_bytes_ = kv_objects_ = kv_bytes_ = 0;
    referenced_bytes_ = 0;

    size_t invalidated = 0;
    for (const auto& record : image.nodes) {
        if (record.id.empty() || nodes_.count(record.id) > 0) {
            continue;
        }
        // A missing parent was dropped earlier (or never recorded).
        if (!record.parent.empty() && nodes_.count(record.parent) == 0) {
            ++invalidated;
            continue;
        }
        const TenantId tenant(record.tenant_id);
        auto sizes_of = [&](const std::vector<std::string>& keys,
                            std::vector<uint64_t>* sizes) {
            sizes->reserve(keys.size());
            for (const auto& key : keys) {
                auto size = object_size(tenant, key);
                if (!size) return false;
                sizes->push_back(*size);
            }
            return true;
        };
        const auto keys = UniqueKeys(record.keys);
        std::vector<uint64_t> key_sizes;
        if (!sizes_of(keys, &key_sizes)) {
            ++invalidated;
            continue;
        }
        auto state_keys = UniqueKeys(record.state_keys);
        std::vector<uint64_t> state_sizes;
        bool has_state = record.has_state;
        if (has_state && !sizes_of(state_keys, &state_sizes)) {
            has_state = false;
            ++invalidated;
        }
        if (!has_state) {
            state_keys.clear();
            state_sizes.clear();
        }
        Insert(record.id, tenant, record.parent, keys, key_sizes,
               std::move(state_keys), state_sizes, record.meta,
               record.aliases.value_or(std::vector<std::string>{}),
               record.position.value_or(0));
        if (!has_state) {
            Node& node = nodes_.at(record.id);
            node.has_state = false;
            lru_.erase(node.lru_it);
        }
    }
    // Recency: image.lru is least recent first; each Touch moves to front.
    for (const auto& id : image.lru) {
        Touch(id);
    }
    // A node without state or children cannot exist.
    Effects effects;
    std::vector<std::string> leaves;
    for (const auto& [id, node] : nodes_) {
        if (!node.has_state && node.children.empty()) leaves.push_back(id);
    }
    for (const auto& id : leaves) {
        FreeCascade(id, &effects);
    }
    return invalidated;
}

SnapshotStats SnapshotTable::Stats() const {
    SnapshotStats stats = counters_;
    stats.nodes = nodes_.size();
    stats.nodes_with_state = lru_.size();
    stats.state_objects = state_objects_;
    stats.state_bytes = state_bytes_;
    stats.kv_objects = kv_objects_;
    stats.kv_bytes = kv_bytes_;
    stats.referenced_objects = objects_.size();
    stats.referenced_bytes = referenced_bytes_;
    SnapshotStatsExt ext;
    ext.registered_namespaces = registry_.size();
    ext.aliases = alias_entries_;
    stats.ext = ext;
    SnapshotStatsHint hint;
    hint.tombstones = tombstones_.size();
    hint.tombstone_bytes = tombstone_bytes_;
    hint.tombstones_evicted = tombstones_evicted_;
    stats.ext2 = hint;
    return stats;
}

}  // namespace mooncake
