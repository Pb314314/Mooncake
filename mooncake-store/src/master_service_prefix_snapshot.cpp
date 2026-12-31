// MasterService's side of prefix snapshots: it reads, leases and ranks the
// objects that metadata::PrefixSnapshotIndex names.

#include <algorithm>
#include <chrono>
#include <limits>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "master_service.h"

namespace mooncake {

bool MasterService::ReadAll(
    const metadata::Namespace& ns, const std::vector<std::string>& keys,
    std::optional<std::chrono::system_clock::time_point> lease_deadline) const {
    size_t readable = 0;
    ns.objects.BatchRead(keys, [&](size_t, const ObjectMetadata& metadata) {
        readable += ReadExistence(metadata, lease_deadline);
    });
    return readable == keys.size();
}

void MasterService::SyncSnapshotRank(metadata::Namespace& ns,
                                     const PrefixSnapshot& snapshot) {
    constexpr uint32_t kFirst = std::numeric_limits<uint32_t>::max();
    for (const std::string& key : snapshot.state_keys) {
        const auto guard = ns.objects.Write(key);
        if (!guard) continue;
        // Asked under the key's lock, so the last of several racing commits
        // files the state by the tree they all left.
        uint32_t& age = guard->owner_state().eviction_age_ms;
        if (!ns.snapshots.Needed(key)) {
            age = kFirst;
        } else if (age == kFirst) {
            age = 0;
        }
    }
}

void MasterService::EraseIfDead(metadata::Namespace& ns,
                                metadata::PrefixSnapshotIndex::Ref leaf) {
    while (leaf && !(ReadAll(ns, leaf->state_keys, std::nullopt) &&
                     ReadAll(ns, leaf->keys, std::nullopt))) {
        const auto dead = std::exchange(leaf, ns.snapshots.EraseLeaf(leaf));
        SyncSnapshotRank(ns, *dead);
        if (leaf) SyncSnapshotRank(ns, *leaf);
    }
}

tl::expected<void, ErrorCode> MasterService::CommitPrefixSnapshot(
    const PrefixSnapshot& snapshot, const TenantId& tenant_id) {
    if (snapshot.id.empty() ||
        (snapshot.keys.empty() && snapshot.state_keys.empty())) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    if (snapshots_lost_) {
        return tl::make_unexpected(ErrorCode::UNAVAILABLE_IN_CURRENT_STATUS);
    }
    const auto not_found = tl::make_unexpected(ErrorCode::OBJECT_NOT_FOUND);
    std::shared_lock<std::shared_mutex> shared_lock(master_state_mutex_);
    metadata::Namespace* ns =
        namespaces_.Lookup(ResolveRequestTenantId(tenant_id));
    if (ns == nullptr) return not_found;

    // A commit is a read of the whole chain, with the lease of one: a snapshot
    // ranked below its ancestors would be evicted first and strand their KV.
    const auto deadline = MakeReadLeaseDeadline(/*grant_lease=*/true);
    if (!ReadAll(*ns, snapshot.state_keys, deadline)) return not_found;
    if (!snapshot.parent.empty()) {
        const auto chain =
            ns->snapshots.Chain(snapshot.parent, snapshot.parent.size(), 1);
        if (chain.empty() || !std::ranges::all_of(chain, [&](const auto& step) {
                return ReadAll(*ns, step.snapshot->keys, deadline);
            })) {
            return not_found;
        }
    }
    if (!ReadAll(*ns, snapshot.keys, deadline)) return not_found;
    const auto committed = ns->snapshots.Commit(snapshot);
    if (!committed) return not_found;
    for (const auto& ref : committed->changed) SyncSnapshotRank(*ns, *ref);
    for (const auto& leaf : committed->leaves) EraseIfDead(*ns, leaf);
    return {};
}

tl::expected<int32_t, ErrorCode> MasterService::MatchPrefixSnapshot(
    std::string_view ids, size_t id_size, uint32_t held, bool lease,
    const TenantId& tenant_id) {
    if (id_size == 0 || ids.size() % id_size != 0 ||
        held > ids.size() / id_size) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    if (snapshots_lost_) {
        return tl::make_unexpected(ErrorCode::UNAVAILABLE_IN_CURRENT_STATUS);
    }
    std::shared_lock<std::shared_mutex> shared_lock(master_state_mutex_);
    const metadata::Namespace* ns =
        namespaces_.Lookup(ResolveRequestTenantId(tenant_id));
    int32_t best = static_cast<int32_t>(held);
    if (ns == nullptr) return best;

    const auto deadline = MakeReadLeaseDeadline(lease);
    size_t limit = ids.size() / id_size;
    std::unordered_set<metadata::PrefixSnapshotIndex::Ref> seen;
    while (true) {
        auto chain = ns->snapshots.Chain(ids, id_size, limit, seen);
        if (chain.empty() || chain.back().candidate < best) return best;
        limit = chain.back().candidate;
        for (const auto& step : chain) seen.insert(step.snapshot);

        // Snapshots without their states are only links of the chain.
        const auto resumable = [&](const auto& step) {
            return step.candidate >= best &&
                   ReadAll(*ns, step.snapshot->state_keys, std::nullopt);
        };
        while (!chain.empty() && !resumable(chain.back())) chain.pop_back();
        // The caller has the KV up to the deepest snapshot it holds.
        const auto held_end =
            std::find_if(chain.rbegin(), chain.rend(), [&](const auto& step) {
                return step.candidate >= 0 &&
                       static_cast<uint32_t>(step.candidate) < held;
            });
        size_t readable = chain.rend() - held_end;
        while (readable < chain.size() &&
               ReadAll(*ns, chain[readable].snapshot->keys, deadline)) {
            ++readable;
        }
        for (chain.resize(readable); !chain.empty(); chain.pop_back()) {
            if (resumable(chain.back()) &&
                ReadAll(*ns, chain.back().snapshot->state_keys, deadline)) {
                best = chain.back().candidate + 1;
                break;
            }
        }
    }
}

}  // namespace mooncake
