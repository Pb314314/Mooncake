#include "snapshot_table.h"

#include <algorithm>
#include <unordered_set>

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

const SnapshotTable::Record* SnapshotTable::Find(const std::string& id) const {
    auto it = records_.find(id);
    return it == records_.end() ? nullptr : &it->second;
}

bool SnapshotTable::Touch(const std::string& id) {
    auto it = records_.find(id);
    if (it == records_.end()) {
        return false;
    }
    lru_.splice(lru_.begin(), lru_, it->second.lru_it);
    return true;
}

void SnapshotTable::Insert(const std::string& id, Record record,
                           const std::vector<std::string>& unique_keys,
                           const std::vector<uint64_t>& sizes) {
    for (size_t i = 0; i < unique_keys.size(); ++i) {
        Block& block = blocks_[BlockId(record.tenant_id, unique_keys[i])];
        if (block.refs == 0) {
            block.size = sizes[i];
            bytes_unique_ += block.size;
        } else {
            ++shared_refs_;
        }
        ++block.refs;
        bytes_referenced_ += block.size;
    }
    lru_.push_front(id);
    record.lru_it = lru_.begin();
    records_.emplace(id, std::move(record));
}

std::vector<std::pair<std::string, uint64_t>> SnapshotTable::Erase(
    const std::string& id, Record* erased) {
    std::vector<std::pair<std::string, uint64_t>> freed;
    auto it = records_.find(id);
    if (it == records_.end()) {
        return freed;
    }
    Record& record = it->second;
    for (const auto& key : UniqueKeys(record.keys)) {
        auto block_it = blocks_.find(BlockId(record.tenant_id, key));
        if (block_it == blocks_.end()) {
            continue;
        }
        Block& block = block_it->second;
        bytes_referenced_ -= block.size;
        if (--block.refs == 0) {
            bytes_unique_ -= block.size;
            freed.emplace_back(key, block.size);
            blocks_.erase(block_it);
        } else {
            --shared_refs_;
        }
    }
    lru_.erase(record.lru_it);
    if (erased != nullptr) {
        *erased = std::move(record);
    }
    records_.erase(it);
    return freed;
}

const std::string* SnapshotTable::LeastRecentlyUsed() const {
    return lru_.empty() ? nullptr : &lru_.back();
}

void SnapshotTable::LogRemoved(const std::string& id) {
    removed_log_.push_back(id);
    if (removed_log_.size() > kRemovedLogCapacity) {
        removed_log_.pop_front();
        ++removed_base_;
    }
}

SnapshotRemovedSinceResponse SnapshotTable::RemovedSince(
    uint64_t cursor) const {
    SnapshotRemovedSinceResponse response;
    response.cursor = removed_base_ + removed_log_.size();
    const uint64_t begin = std::max(cursor, removed_base_);
    for (uint64_t c = begin; c < response.cursor; ++c) {
        response.removed.push_back(removed_log_[c - removed_base_]);
    }
    return response;
}

SnapshotStats SnapshotTable::Stats() const {
    return SnapshotStats{.snapshots = records_.size(),
                         .referenced_blocks = blocks_.size(),
                         .shared_refs = shared_refs_,
                         .bytes_referenced = bytes_referenced_,
                         .bytes_unique = bytes_unique_};
}

}  // namespace mooncake
