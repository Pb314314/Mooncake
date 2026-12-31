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
    const std::vector<metadata::PrefixSnapshotChange>& changes) {
    auto affected = ns.snapshot_policy.Apply(changes);
    for (const auto& [snapshot, before, after] : changes) {
        // The objects of a new snapshot may be new too, so without a rank.
        if (!before &&
            std::ranges::find(affected, snapshot) == affected.end()) {
            affected.push_back(snapshot);
        }
    }
    for (const auto& snapshot : affected) {
        for (const std::string& key : snapshot->state_keys) {
            const auto guard = ns.objects.Write(key);
            if (!guard) continue;
            ns.SetEvictFirst(*guard, ns.snapshot_policy.EvictFirst(key));
        }
    }
}

void MasterService::EraseDeadSnapshots(
    metadata::Namespace& ns, std::vector<metadata::PrefixSnapshotRef> leaves) {
    while (!leaves.empty()) {
        const auto leaf = std::move(leaves.back());
        leaves.pop_back();
        if (ReadAll(ns, leaf->state_keys) && ReadAll(ns, leaf->keys)) continue;
        const auto erased = ns.snapshots.EraseLeaf(leaf);
        ApplySnapshotChanges(ns, erased.changes);
        leaves.insert(leaves.end(), erased.leaves.begin(), erased.leaves.end());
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

    // No lease: it would cover the whole chain, and with a long lease a small
    // store would have too little left to evict.
    if (!ReadAll(*ns, snapshot.state_keys)) return not_found;
    if (!snapshot.parent.empty()) {
        const auto chain = ns->snapshots.Chain(snapshot.parent);
        if (chain.empty() || !std::ranges::all_of(chain, [&](const auto& step) {
                return ReadAll(*ns, step->keys);
            })) {
            return not_found;
        }
    }
    if (!ReadAll(*ns, snapshot.keys)) return not_found;
    auto committed = ns->snapshots.Commit(snapshot);
    if (!committed) return not_found;
    ApplySnapshotChanges(*ns, committed->changes);
    EraseDeadSnapshots(*ns, std::move(committed->leaves));
    return {};
}

tl::expected<int32_t, ErrorCode> MasterService::MatchPrefixSnapshot(
    std::string_view ids, size_t id_size, bool lease,
    const TenantId& tenant_id) {
    if (id_size == 0 || ids.size() % id_size != 0) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    if (snapshots_lost_) {
        return tl::make_unexpected(ErrorCode::UNAVAILABLE_IN_CURRENT_STATUS);
    }
    std::shared_lock<std::shared_mutex> shared_lock(master_state_mutex_);
    const metadata::Namespace* ns =
        namespaces_.Lookup(ResolveRequestTenantId(tenant_id));
    if (ns == nullptr) return 0;

    const auto deadline = MakeReadLeaseDeadline(lease);
    // Snapshots whose chain lacks KV. Reading those chains again would take
    // time quadratic in the prompt.
    std::unordered_set<metadata::PrefixSnapshotRef> broken;
    // The candidates need not be one chain: a parent is the deepest snapshot
    // usable at the time. After a long prompt has committed c on a, a request
    // that branches off in between commits b on a as well. Once the states of
    // c are gone, b is the one to resume from.
    for (const auto& [snapshot, i] : ns->snapshots.Known(ids, id_size)) {
        // Asked without a lease first: most candidates have lost a state, and
        // the rest of their states should not be kept.
        if (broken.contains(snapshot) || !ReadAll(*ns, snapshot->state_keys)) {
            continue;
        }
        const auto chain = ns->snapshots.Chain(snapshot->id);
        const auto gap = std::ranges::find_if(chain, [&](const auto& step) {
            return !ReadAll(*ns, step->keys, deadline);
        });
        if (gap != chain.end()) {
            broken.insert(gap, chain.end());
        } else if (!chain.empty() &&
                   ReadAll(*ns, chain.back()->state_keys, deadline)) {
            return static_cast<int32_t>(i) + 1;
        }
    }
    return 0;
}

}  // namespace mooncake
