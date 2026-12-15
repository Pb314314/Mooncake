// MasterService's side of the prefix index (prefix_index.h): the objects it
// references, and the entry points.

#include "master_service.h"

namespace mooncake {

// The prefix index's view of the objects. Called under the index's lock,
// which comes before master_state_mutex_ and the key locks taken here.
struct MasterService::PrefixIndexObjects final
    : public PrefixIndexManager::Objects {
    explicit PrefixIndexObjects(MasterService& service) : service_(service) {}

    std::optional<uint64_t> Reference(const TenantId& tenant,
                                      const std::string& key) override {
        std::shared_lock<std::shared_mutex> lock(service_.master_state_mutex_);
        MetadataAccessorRW accessor(&service_, ObjectIdentity{tenant, key});
        if (!accessor.Exists() ||
            !service_.HasReadableReplica(accessor.Get())) {
            return std::nullopt;
        }
        // Set under the key lock: letting it go takes the object out of
        // the eviction index.
        // A pending put stays pending until its node is in: a failed commit
        // takes the mark back (kUndo) and leaves it for a retry.
        ObjectMetadata& metadata = accessor.Get();
        metadata.prefix_index_referenced = true;
        service_.ClearPrefixIndexKept(metadata);
        return metadata.TotalLength();
    }

    void Release(const TenantId& tenant, const std::string& key,
                 ReleaseMode mode) noexcept override {
        service_.ReleasePrefixIndexReference(tenant, key, mode);
    }

    MasterService& service_;
};

void MasterService::InitPrefixIndex(const MasterServiceConfig& config) {
    // The index is soft state a standby does not have (yet).
    if (enable_oplog_) {
        throw std::invalid_argument(
            "enable_prefix_index does not support OpLog HA");
    }
    if (config.prefix_index_pending_ttl_ms > MAX_PREFIX_INDEX_PENDING_TTL_MS) {
        throw std::invalid_argument(
            "prefix_index_pending_ttl_ms is above " +
            std::to_string(MAX_PREFIX_INDEX_PENDING_TTL_MS));
    }
    prefix_index_pending_ttl_ =
        std::chrono::milliseconds(config.prefix_index_pending_ttl_ms);
    prefix_index_objects_ = std::make_unique<PrefixIndexObjects>(*this);
    prefix_index_ = std::make_unique<PrefixIndexManager>(
        *prefix_index_objects_,
        PrefixIndexManager::Options{
            .lease_ttl = std::chrono::milliseconds(default_kv_lease_ttl_)});
}

bool MasterService::PrefixIndexPending(const ReplicateConfig& config,
                                       const TenantId& tenant_id) const {
    // Only a tenant with an index commits: elsewhere the flag would only
    // keep objects from eviction.
    return prefix_index_ != nullptr &&
           config.prefix_index_pending.value_or(false) &&
           prefix_index_->HasIndex(tenant_id);
}

ErrorCode MasterService::CreatePrefixIndex(const std::string& name,
                                           const TenantId& tenant_id,
                                           const std::string& compat_token,
                                           const PrefixIndexOptions& options) {
    if (prefix_index_ == nullptr) return ErrorCode::PREFIX_INDEX_DISABLED;
    return prefix_index_->Create(ResolveRequestTenantId(tenant_id), name,
                                 compat_token, options);
}

tl::expected<std::vector<ErrorCode>, ErrorCode>
MasterService::PrefixCommitBatch(const std::string& name,
                                 const TenantId& tenant_id,
                                 const std::vector<PrefixNodeCommit>& nodes) {
    if (prefix_index_ == nullptr) {
        return tl::make_unexpected(ErrorCode::PREFIX_INDEX_DISABLED);
    }
    return prefix_index_->CommitBatch(ResolveRequestTenantId(tenant_id), name,
                                      nodes);
}

tl::expected<PrefixMatchResult, ErrorCode> MasterService::PrefixMatch(
    const std::string& name, const TenantId& tenant_id,
    const std::string& packed_ids, uint64_t id_size, bool lease) {
    if (prefix_index_ == nullptr) {
        return tl::make_unexpected(ErrorCode::PREFIX_INDEX_DISABLED);
    }
    return prefix_index_->Match(ResolveRequestTenantId(tenant_id), name,
                                packed_ids, id_size, lease);
}

}  // namespace mooncake
