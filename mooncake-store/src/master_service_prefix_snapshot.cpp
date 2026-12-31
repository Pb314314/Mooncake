// MasterService's side of prefix snapshots: it reads, leases and ranks the
// objects that metadata::PrefixSnapshotIndex names, the last as
// metadata::SnapshotEvictionPolicy says.

#include <algorithm>
#include <chrono>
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

void MasterService::ApplySnapshotChanges(
    metadata::Namespace& ns,
    const std::vector<metadata::PrefixSnapshotIndex::Change>& changes) {
    for (const auto& snapshot : ns.snapshot_policy.Apply(changes)) {
        for (const std::string& key : snapshot->state_keys) {
            const auto guard = ns.objects.Write(key);
            if (!guard) continue;
            // Asked under the key's lock, so the last of several racing commits
            // files the state by the tree they all left.
            ns.SetEvictFirst(*guard, ns.snapshot_policy.EvictFirst(key));
        }
    }
}

void MasterService::EraseIfDead(metadata::Namespace& ns,
                                metadata::PrefixSnapshotIndex::Ref leaf) {
    while (leaf && !(ReadAll(ns, leaf->state_keys, std::nullopt) &&
                     ReadAll(ns, leaf->keys, std::nullopt))) {
        const auto changes = ns.snapshots.EraseLeaf(leaf);
        ApplySnapshotChanges(ns, changes);
        // The parent, if it had one.
        leaf = changes.size() > 1 ? changes.back().snapshot : nullptr;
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
        const auto chain = ns->snapshots.Chain(snapshot.parent);
        if (chain.empty() || !std::ranges::all_of(chain, [&](const auto& step) {
                return ReadAll(*ns, step->keys, deadline);
            })) {
            return not_found;
        }
    }
    if (!ReadAll(*ns, snapshot.keys, deadline)) return not_found;
    const auto committed = ns->snapshots.Commit(snapshot);
    if (!committed) return not_found;
    ApplySnapshotChanges(*ns, committed->changes);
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
    if (ns == nullptr) return static_cast<int32_t>(held);

    const auto deadline = MakeReadLeaseDeadline(lease);
    std::unordered_set<std::string_view> held_ids;
    held_ids.reserve(held);
    for (size_t i = 0; i < held; ++i) {
        held_ids.insert(ids.substr(i * id_size, id_size));
    }
    // Snapshots whose chain lacks KV that the caller does not hold.
    std::unordered_set<metadata::PrefixSnapshotIndex::Ref> broken;
    // The candidates need not be one chain: a parent is the deepest snapshot
    // usable at the time. After a long prompt has committed c on a, a request
    // that branches off in between commits b on a as well. Once the states of
    // c are gone, b is the one to resume from.
    for (const auto& [snapshot, i] : ns->snapshots.Known(ids, id_size, held)) {
        // Asked without a lease first: most candidates have lost a state, and
        // the rest of their states should not be kept.
        if (broken.contains(snapshot) ||
            !ReadAll(*ns, snapshot->state_keys, std::nullopt)) {
            continue;
        }
        const auto chain = ns->snapshots.Chain(snapshot->id);
        if (chain.empty()) continue;
        // The caller has the KV up to the deepest snapshot it holds.
        const auto first =
            std::find_if(chain.rbegin(), chain.rend(), [&](const auto& step) {
                return held_ids.contains(step->id);
            }).base();
        const auto gap =
            std::find_if(first, chain.end(), [&](const auto& step) {
                return !ReadAll(*ns, step->keys, deadline);
            });
        if (gap != chain.end()) {
            broken.insert(gap, chain.end());
        } else if (ReadAll(*ns, chain.back()->state_keys, deadline)) {
            return static_cast<int32_t>(i) + 1;
        }
    }
    return static_cast<int32_t>(held);
}

}  // namespace mooncake
