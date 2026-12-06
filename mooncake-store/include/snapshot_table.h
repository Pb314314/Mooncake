#pragma once

// Snapshot page table: master-side records "snapshot L -> ordered block keys"
// over ordinary objects (the blocks). A snapshot shares its prefix blocks with
// its parent, so every block key carries a refcount, the number of committed
// snapshots listing it. MasterService mirrors that refcount onto the block's
// ObjectMetadata, which keeps a referenced block out of eviction and removal.
//
// SnapshotTable holds only the bookkeeping and takes no lock of its own:
// MasterService serializes every call under its snapshot mutex.

#include <cstdint>
#include <deque>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

#include "tenant_id.h"
#include "types.h"

namespace mooncake {

struct SnapshotGetResponse {
    std::vector<std::string> keys;
    std::string meta;
};
YLT_REFL(SnapshotGetResponse, keys, meta);

struct SnapshotRemovedSinceResponse {
    uint64_t cursor{0};
    std::vector<std::string> removed;
};
YLT_REFL(SnapshotRemovedSinceResponse, cursor, removed);

struct SnapshotStats {
    uint64_t snapshots{0};
    // Distinct block keys referenced by at least one snapshot.
    uint64_t referenced_blocks{0};
    // References saved by sharing: sum over blocks of (refcount - 1).
    uint64_t shared_refs{0};
    // Sum over snapshots of their blocks' sizes (shared blocks counted once
    // per snapshot), i.e. what independent per-snapshot storage would hold.
    uint64_t bytes_referenced{0};
    // Sum over distinct referenced blocks of their sizes.
    uint64_t bytes_unique{0};
};
YLT_REFL(SnapshotStats, snapshots, referenced_blocks, shared_refs,
         bytes_referenced, bytes_unique);

class SnapshotTable {
   public:
    // Max opaque meta bytes per snapshot.
    static constexpr size_t kMaxMetaBytes = 1 << 20;
    // How many removed L's the eviction log keeps for removed_since.
    static constexpr size_t kRemovedLogCapacity = 1 << 20;

    struct Record {
        TenantId tenant_id;
        std::string parent;
        std::vector<std::string> keys;
        std::string meta;
        std::list<std::string>::iterator lru_it;
    };

    struct Block {
        uint32_t refs{0};
        uint64_t size{0};
    };

    // Distinct keys of `keys` in first-seen order: a snapshot listing a key
    // twice references it once.
    static std::vector<std::string> UniqueKeys(
        const std::vector<std::string>& keys);

    const Record* Find(const std::string& id) const;
    // Marks `id` most recently used; false if absent.
    bool Touch(const std::string& id);

    // Inserts a new record whose distinct block keys are `unique_keys` with
    // sizes `sizes`, adding one reference to each.
    void Insert(const std::string& id, Record record,
                const std::vector<std::string>& unique_keys,
                const std::vector<uint64_t>& sizes);

    // Erases `id` and drops one reference from each of its distinct blocks.
    // Returns the blocks whose refcount reached 0, with their sizes.
    std::vector<std::pair<std::string, uint64_t>> Erase(const std::string& id,
                                                        Record* erased);

    // Least recently used snapshot, or nullptr if none.
    const std::string* LeastRecentlyUsed() const;

    // Records an L removed by the master's own eviction.
    void LogRemoved(const std::string& id);
    SnapshotRemovedSinceResponse RemovedSince(uint64_t cursor) const;

    SnapshotStats Stats() const;
    size_t Size() const { return records_.size(); }

   private:
    // Scoped by tenant so equal user keys of two tenants do not collide.
    static std::string BlockId(const TenantId& tenant_id,
                               const std::string& key) {
        return tenant_id.MakeScopedKey(key);
    }

    std::unordered_map<std::string, Record> records_;
    std::unordered_map<std::string, Block> blocks_;
    // Front is most recently used.
    std::list<std::string> lru_;
    // removed_log_[i] has cursor removed_base_ + i.
    std::deque<std::string> removed_log_;
    uint64_t removed_base_{0};

    uint64_t shared_refs_{0};
    uint64_t bytes_referenced_{0};
    uint64_t bytes_unique_{0};
};

}  // namespace mooncake
