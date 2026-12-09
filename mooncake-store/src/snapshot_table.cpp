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

SnapshotTable::SnapshotTable() {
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
                           const std::string& meta) {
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
    lru_.push_front(id);
    node.lru_it = lru_.begin();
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
    effects->freed.push_back(id);
    ++counters_.nodes_freed;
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
               std::move(state_keys), state_sizes, record.meta);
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
    return stats;
}

}  // namespace mooncake
