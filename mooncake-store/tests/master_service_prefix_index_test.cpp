// The prefix index through MasterService: objects it references, eviction,
// remove and upsert, pending puts, losses, tenants, drain and groups.

#include <gtest/gtest.h>

#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "master_service.h"
#include "master_service/master_service_test_peer.h"
#include "master_service_test_fixture.h"
#include "rpc_service.h"

namespace mooncake::test {
namespace {

using Codes = std::vector<ErrorCode>;
constexpr uint64_t kSize = 1024;

class PrefixIndexServiceTest : public MasterServiceTest {
   protected:
    static MasterServiceConfig IndexConfig() {
        return MasterServiceConfig::builder()
            .set_enable_prefix_index(true)
            .set_default_kv_lease_ttl(0)
            .build();
    }

    void Start(const MasterServiceConfig& config = IndexConfig()) {
        service_ = std::make_unique<MasterService>(config);
        segment_ = PrepareSimpleSegment(*service_);
    }

    void Put(const std::string& key, const TenantId& tenant = TenantId(),
             ReplicateConfig config = {}, uint64_t size = kSize) {
        PutCompletedObject(*service_, segment_.client_id, key, tenant, config,
                           size);
    }

    bool Exists(const std::string& key, const TenantId& tenant = TenantId()) {
        auto exists = service_->ExistKey(key, tenant);
        return exists.has_value() && *exists;
    }

    void Create(const TenantId& tenant = TenantId(),
                const std::string& name = "i") {
        EXPECT_EQ(service_->CreatePrefixIndex(name, tenant, "", {}),
                  ErrorCode::OK);
    }

    Codes Commit(const std::vector<PrefixNodeCommit>& nodes,
                 const TenantId& tenant = TenantId(),
                 const std::string& name = "i") {
        auto codes = service_->PrefixCommitBatch(name, tenant, nodes);
        EXPECT_TRUE(codes.has_value());
        return codes.value_or(Codes{});
    }

    int32_t Match(const std::vector<std::string>& ids,
                  const TenantId& tenant = TenantId(),
                  const std::string& name = "i") {
        std::string packed;
        for (const auto& id : ids) packed += id;
        auto result = service_->PrefixMatch(name, tenant, packed,
                                            ids.front().size(), true);
        EXPECT_TRUE(result.has_value());
        return result ? result->deepest_index : -2;
    }

    void Evict(double ratio) {
        MasterServiceTestPeer(*service_).RunBatchEvictForTesting(ratio, ratio);
    }

    // What the eviction thread does between rounds: frees what losses left.
    void Maintain() { MasterServiceTestPeer(*service_).MaintainPrefixIndex(); }

    // A chain n0 <- n1 <- ... over objects k0, k1, ... of `size` bytes.
    void PutChain(int n, const TenantId& tenant = TenantId(),
                  uint64_t size = kSize, ReplicateConfig config = {}) {
        std::vector<PrefixNodeCommit> chain;
        for (int i = 0; i < n; ++i) {
            const std::string key = "k" + std::to_string(i);
            Put(key, tenant, config, size);
            chain.push_back(
                {.id = "n" + std::to_string(i),
                 .parent = i == 0 ? "" : "n" + std::to_string(i - 1),
                 .keys = {key}});
        }
        ASSERT_EQ(Commit(chain, tenant), Codes(n, ErrorCode::OK));
    }

    // A round over a chain of four 1 MiB nodes that wants 0.8 MiB takes
    // one node, whatever comes of its object: n3.
    void EvictOneNodeOfFour() {
        Evict(0.2);
        EXPECT_EQ(Match({"n0", "n1", "n2", "n3"}), 2);
        EXPECT_EQ(service_->Remove("k2", TenantId(), true).error(),
                  ErrorCode::OBJECT_REFERENCED);
    }

    static constexpr uint64_t kMiB = 1024 * 1024;

    std::unique_ptr<MasterService> service_;
    MountedSegmentContext segment_;
};

TEST_F(PrefixIndexServiceTest, DisabledByDefault) {
    Start(MasterServiceConfig::builder().set_default_kv_lease_ttl(0).build());
    const TenantId tenant;
    EXPECT_EQ(service_->CreatePrefixIndex("i", tenant, "", {}),
              ErrorCode::PREFIX_INDEX_DISABLED);
    EXPECT_EQ(service_->PrefixCommitBatch("i", tenant, {}).error(),
              ErrorCode::PREFIX_INDEX_DISABLED);
    EXPECT_EQ(service_->PrefixMatch("i", tenant, "a", 1, true).error(),
              ErrorCode::PREFIX_INDEX_DISABLED);
    // The per-put option is ignored: the object is evicted as any other.
    ReplicateConfig pending;
    pending.prefix_index_pending = true;
    Put("k", tenant, pending);
    Evict(1.0);
    EXPECT_FALSE(Exists("k"));
}

TEST_F(PrefixIndexServiceTest, RefusesOpLogHA) {
    auto config = IndexConfig();
    config.enable_ha = true;
    config.enable_oplog = true;
    config.ha_backend_type = "etcd";
    EXPECT_THROW(MasterService{config}, std::invalid_argument);
}

TEST_F(PrefixIndexServiceTest, ReferencedObjectsAreKeptAndEvictedByNode) {
    Start();
    ASSERT_EQ(service_->CreatePrefixIndex("i", TenantId(), "t", {}),
              ErrorCode::OK);
    for (const char* key : {"k0", "k1", "free"}) Put(key);
    EXPECT_EQ(Commit({{.id = "n0", .keys = {"k0"}},
                      {.id = "n1", .parent = "n0", .keys = {"k1"}}}),
              (Codes{ErrorCode::OK, ErrorCode::OK}));
    // Remove and upsert refuse them, even forced.
    EXPECT_EQ(service_->Remove("k1", TenantId(), true).error(),
              ErrorCode::OBJECT_REFERENCED);
    EXPECT_EQ(service_
                  ->UpsertStart(segment_.client_id, "k1", TenantId(), kSize,
                                ReplicateConfig{})
                  .error(),
              ErrorCode::OBJECT_REFERENCED);
    EXPECT_EQ(service_->RemoveAll(TenantId(), false), 1);  // "free" only
    Put("free");
    // Ordinary eviction takes the free object; the index then frees its
    // share of the round's bytes leaf first: n1, not n0.
    Evict(0.5);
    EXPECT_FALSE(Exists("free"));
    EXPECT_FALSE(Exists("k1"));
    EXPECT_TRUE(Exists("k0"));
    EXPECT_EQ(Match({"n0", "n1"}), 0);
    // A failed commit leaves its keys free to go.
    Put("k2");
    EXPECT_EQ(Commit({{.id = "n2", .parent = "n0", .keys = {"k2", "absent"}}}),
              Codes{ErrorCode::OBJECT_NOT_FOUND});
    EXPECT_EQ(service_->Remove("k2", TenantId()).has_value(), true);
    // A forced remove-all drops the index first, then removes the rest.
    EXPECT_EQ(service_->RemoveAll(TenantId(), true), 1);
    EXPECT_FALSE(Exists("k0"));
}

TEST_F(PrefixIndexServiceTest, PendingPutWaitsForItsCommit) {
    Start();
    Create();
    ReplicateConfig pending;
    pending.prefix_index_pending = true;
    Put("p", TenantId(), pending);
    Put("plain");
    Evict(1.0);
    EXPECT_TRUE(Exists("p"));
    EXPECT_FALSE(Exists("plain"));
    EXPECT_EQ(Commit({{.id = "n", .keys = {"p"}}}), Codes{ErrorCode::OK});
    // Committed once, no longer pending: once its node goes, so does it.
    Evict(1.0);
    EXPECT_FALSE(Exists("p"));
}

TEST_F(PrefixIndexServiceTest, PendingProtectionExpires) {
    Start(MasterServiceConfig::builder()
              .set_enable_prefix_index(true)
              .set_prefix_index_pending_ttl_ms(0)
              .set_default_kv_lease_ttl(0)
              .build());
    Create();
    ReplicateConfig pending;
    pending.prefix_index_pending = true;
    Put("p", TenantId(), pending);
    Evict(1.0);
    EXPECT_FALSE(Exists("p"));
}

TEST_F(PrefixIndexServiceTest, FailedCommitLeavesItsPutsPending) {
    Start();
    Create();
    ReplicateConfig pending;
    pending.prefix_index_pending = true;
    Put("a", TenantId(), pending);
    Put("b", TenantId(), pending);
    EXPECT_EQ(Commit({{.id = "n", .keys = {"a", "b", "missing"}}}),
              Codes{ErrorCode::OBJECT_NOT_FOUND});
    // Still waiting for a commit: a retry finds them.
    Evict(1.0);
    EXPECT_TRUE(Exists("a"));
    EXPECT_TRUE(Exists("b"));
    EXPECT_EQ(Commit({{.id = "n", .keys = {"a", "b"}}}), Codes{ErrorCode::OK});
}

TEST_F(PrefixIndexServiceTest, PendingIsIgnoredWithoutAnIndex) {
    Start();
    ReplicateConfig pending;
    pending.prefix_index_pending = true;
    Put("p", TenantId(), pending);
    Evict(1.0);
    EXPECT_FALSE(Exists("p"));
}

TEST_F(PrefixIndexServiceTest, LostObjectDropsTheNodesThatNeedIt) {
    Start();
    Create();
    Put("k0");
    Put("k1");
    ASSERT_EQ(Commit({{.id = "n0", .keys = {"k0"}},
                      {.id = "n1", .parent = "n0", .keys = {"k1"}}}),
              (Codes{ErrorCode::OK, ErrorCode::OK}));
    ASSERT_TRUE(
        service_->UnmountSegment(segment_.segment_id, segment_.client_id)
            .has_value());
    // The cleanup sweep erases the objects that lost their replicas; the
    // eviction thread then drops the nodes (a commit's hold would too).
    MasterServiceTestPeer(*service_).ClearInvalidHandles();
    Maintain();
    EXPECT_EQ(Match({"n0", "n1"}), -1);
    segment_ = PrepareSimpleSegment(*service_, "segment_2", 0x500000000);
    Put("k0");
    EXPECT_EQ(Commit({{.id = "n0", .keys = {"k0"}}}), Codes{ErrorCode::OK});
    EXPECT_EQ(Match({"n0", "n1"}), 0);
}

TEST_F(PrefixIndexServiceTest, TenantsWithTheSameIdsAreApart) {
    const TenantId a("tenant_a"), b("tenant_b");
    auto config = MakeStrictTenantConfig({a.value(), b.value()});
    config.enable_prefix_index = true;
    config.default_kv_lease_ttl = 0;
    Start(config);
    for (const auto& tenant : {a, b}) {
        Create(tenant);
        Put("k0", tenant);
        Put("k1", tenant);
    }
    EXPECT_EQ(Commit({{.id = "n0", .keys = {"k0"}},
                      {.id = "n1", .parent = "n0", .keys = {"k1"}}},
                     a),
              (Codes{ErrorCode::OK, ErrorCode::OK}));
    EXPECT_EQ(Commit({{.id = "n0", .keys = {"k0"}}}, b), Codes{ErrorCode::OK});
    EXPECT_EQ(Match({"n0", "n1"}, a), 1);
    EXPECT_EQ(Match({"n0", "n1"}, b), 0);
    // b's object is b's own: removable once b's index lets go.
    EXPECT_EQ(service_->Remove("k1", b).has_value(), true);
    // A forced remove-all of a takes a's indexes, and only a's.
    EXPECT_EQ(service_->RemoveAll(a, true), 2);
    EXPECT_EQ(service_->PrefixMatch("i", a, "n0", 2, false).error(),
              ErrorCode::PREFIX_INDEX_NOT_FOUND);
    EXPECT_EQ(Match({"n0", "n1"}, b), 0);
}

TEST_F(PrefixIndexServiceTest, TenantAtQuotaReclaimsIndexBytes) {
    const TenantId tenant("tenant_q");
    auto config = MakeStrictTenantConfig({tenant.value()});
    config.enable_prefix_index = true;
    config.default_kv_lease_ttl = 0;
    Start(config);
    Create(tenant);
    std::vector<PrefixNodeCommit> chain;
    for (int i = 0; i < 4; ++i) {
        const std::string key = "k" + std::to_string(i);
        Put(key, tenant, {}, kMiB);
        chain.push_back({.id = "n" + std::to_string(i),
                         .parent = i == 0 ? "" : "n" + std::to_string(i - 1),
                         .keys = {key}});
    }
    ASSERT_EQ(Commit(chain, tenant), Codes(4, ErrorCode::OK));
    auto full = service_->PutStart(segment_.client_id, "more", tenant, kMiB,
                                   ReplicateConfig{});
    ASSERT_FALSE(full.has_value());
    EXPECT_EQ(full.error(), ErrorCode::TENANT_QUOTA_EXCEEDED);
    // Every byte is referenced: only the index can give some back.
    auto result =
        MasterServiceTestPeer(*service_).EvictNamespaceMemory(tenant, kMiB);
    EXPECT_EQ(result.freed_bytes, kMiB);
    EXPECT_FALSE(Exists("k3", tenant));
    EXPECT_EQ(Match({"n0", "n1", "n2", "n3"}, tenant), 2);
    Put("more", tenant, {}, kMiB);
}

TEST_F(PrefixIndexServiceTest, DrainMovesReferencedObjects) {
    auto service_config = IndexConfig();
    service_ = std::make_unique<MasterService>(service_config);
    const auto ctx0 = PrepareSimpleSegment(*service_, "segment_0", 0x300000000,
                                           kDefaultSegmentSize);
    [[maybe_unused]] const auto ctx1 = PrepareSimpleSegment(
        *service_, "segment_1", 0x400000000, kDefaultSegmentSize);
    Create();
    const std::string key =
        PutObjectOnSegment(*service_, generate_uuid(), "segment_0");
    ASSERT_EQ(Commit({{.id = "n0", .keys = {key}}}), Codes{ErrorCode::OK});

    CreateDrainJobRequest request;
    request.segments = {"segment_0"};
    request.target_segments = {"segment_1"};
    request.max_concurrency = 1;
    auto job_id = service_->CreateDrainJob(request);
    ASSERT_TRUE(job_id.has_value());
    WaitUntil([&] {
        (void)ExecutePendingMoveTasks(*service_, ctx0.client_id);
        auto query = service_->QueryDrainJob(job_id.value());
        return query.has_value() && query->status == JobStatus::SUCCEEDED;
    });
    auto replicas = service_->GetReplicaList(key, TenantId());
    ASSERT_TRUE(replicas.has_value());
    ASSERT_EQ(replicas->replicas.size(), 1u);
    EXPECT_EQ(replicas->replicas[0]
                  .get_memory_descriptor()
                  .buffer_descriptor.transport_endpoint_,
              "segment_1");
    // Still the node's object.
    EXPECT_EQ(Match({"n0"}), 0);
    EXPECT_EQ(service_->Remove(key, TenantId(), true).error(),
              ErrorCode::OBJECT_REFERENCED);
}

TEST_F(PrefixIndexServiceTest, GroupMemberStaysWhileReferenced) {
    Start();
    Create();
    ReplicateConfig grouped;
    grouped.group_ids = std::vector<std::string>{"g"};
    Put("g0", TenantId(), grouped);
    Put("g1", TenantId(), grouped);
    ASSERT_EQ(Commit({{.id = "n0", .keys = {"g0"}}}), Codes{ErrorCode::OK});
    // As a hard-pinned member: the rest of the group goes as a unit, the
    // referenced member stays for its node.
    Evict(0.5);
    EXPECT_FALSE(Exists("g1"));
    EXPECT_TRUE(Exists("g0"));
    EXPECT_EQ(Match({"n0"}), 0);
}

TEST_F(PrefixIndexServiceTest, IndexEvictionKeepsWhatEvictionKeeps) {
    auto config = IndexConfig();
    config.default_kv_soft_pin_ttl = 60 * 60 * 1000;
    Start(config);
    const auto target = PrepareSimpleSegment(*service_, "segment_2",
                                             0x500000000, kDefaultSegmentSize);
    Create();
    ReplicateConfig soft;
    soft.soft_pin_action = SoftPinAction::ENABLE;
    ReplicateConfig hard;
    hard.with_hard_pin = true;
    ReplicateConfig on_source;
    on_source.preferred_segment = "test_segment";
    Put("soft", TenantId(), soft);
    Put("hard", TenantId(), hard);
    Put("moving", TenantId(), on_source);
    Put("plain");
    ASSERT_EQ(Commit({{.id = "a", .keys = {"soft"}},
                      {.id = "b", .keys = {"hard"}},
                      {.id = "c", .keys = {"moving"}},
                      {.id = "d", .keys = {"plain"}}}),
              Codes(4, ErrorCode::OK));
    // A copy in flight holds a reference on its source replica.
    ASSERT_TRUE(service_
                    ->MoveStart(segment_.client_id, "moving", TenantId(),
                                "test_segment", "segment_2")
                    .has_value());
    Evict(1.0);
    // Every node goes; each object keeps what ordinary eviction would keep.
    EXPECT_EQ(Match({"a"}), -1);
    EXPECT_EQ(Match({"b"}), -1);
    EXPECT_EQ(Match({"c"}), -1);
    EXPECT_EQ(Match({"d"}), -1);
    EXPECT_TRUE(Exists("soft"));
    EXPECT_TRUE(Exists("hard"));
    EXPECT_TRUE(Exists("moving"));
    EXPECT_FALSE(Exists("plain"));
    // They are ordinary objects again: removable.
    EXPECT_TRUE(service_->Remove("soft", TenantId()).has_value());
    (void)target;
}

TEST_F(PrefixIndexServiceTest, RoundGoalIsTheRatioOfMemoryInUse) {
    Start();
    Create();
    PutChain(8, TenantId(), kMiB);
    Put("free0", TenantId(), {}, kMiB);
    Put("free1", TenantId(), {}, kMiB);
    // About 10 MiB in use: the round wants about 2 MiB. Objects give
    // ceil(2 * 0.2) = 1 object (1 MiB); the index gives the rest from the
    // deepest leaves: n7, and n6 if the segment's own use tips it over.
    Evict(0.2);
    EXPECT_NE(Exists("free0"), Exists("free1"));
    EXPECT_FALSE(Exists("k7"));
    EXPECT_TRUE(Exists("k5"));
    EXPECT_GE(Match({"n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7"}), 5);
}

// What keeps a victim's object (a queued offload, a soft pin, a lease) keeps
// it, and its memory counts toward the round's goal all the same.
TEST_F(PrefixIndexServiceTest, KeptVictimsCountTowardTheGoal) {
    for (const std::string keeper : {"offload", "soft pin", "lease"}) {
        SCOPED_TRACE(keeper);
        auto config = IndexConfig();
        ReplicateConfig put;
        if (keeper == "offload") {
            config.enable_offload = true;
            config.offload_on_evict = true;
        } else if (keeper == "soft pin") {
            config.default_kv_soft_pin_ttl = 60 * 60 * 1000;
            put.soft_pin_action = SoftPinAction::ENABLE;
        } else {
            config.default_kv_lease_ttl = 60 * 1000;
        }
        Start(config);
        if (keeper == "offload") {
            ASSERT_TRUE(
                service_->MountLocalDiskSegment(segment_.client_id, true));
        }
        Create();
        PutChain(4, TenantId(), kMiB, put);
        if (keeper == "lease") {
            for (const char* key : {"k0", "k1", "k2", "k3"}) {
                ASSERT_TRUE(
                    service_->GetReplicaList(key, TenantId()).has_value());
            }
        }
        EvictOneNodeOfFour();
        EXPECT_TRUE(Exists("k3"));
        if (keeper == "offload") {
            // Queued for the disk, as ordinary eviction queues it.
            auto tasks =
                service_->OffloadObjectHeartbeat(segment_.client_id, true);
            ASSERT_TRUE(tasks.has_value());
            ASSERT_EQ(tasks->size(), 1u);
            EXPECT_EQ((*tasks)[0].key, "k3");
        }
    }
}

// Memory a round let go of that a lease still holds counts in later rounds
// too, until it is free: they do not take more victims for it.
TEST_F(PrefixIndexServiceTest, KeptMemoryCountsUntilItIsFree) {
    auto config = IndexConfig();
    config.default_kv_lease_ttl = 60 * 1000;
    Start(config);
    Create();
    PutChain(4, TenantId(), kMiB);
    for (const char* key : {"k0", "k1", "k2", "k3"}) {
        ASSERT_TRUE(service_->GetReplicaList(key, TenantId()).has_value());
    }
    // Probes only: a leasing match would keep the next victim.
    auto deepest = [&] {
        auto result = service_->PrefixMatch("i", TenantId(), "n0n1n2n3", 2,
                                            /*lease=*/false);
        return result ? result->deepest_index : -2;
    };
    Evict(0.2);
    ASSERT_EQ(deepest(), 2);
    ASSERT_TRUE(Exists("k3"));
    Evict(0.2);  // k3's 1 MiB is still to come: nothing more goes
    EXPECT_EQ(deepest(), 2);
    // Once k3 is gone, the next round takes the next victim.
    ASSERT_TRUE(service_->Remove("k3", TenantId(), true).has_value());
    Evict(0.2);
    EXPECT_EQ(deepest(), 1);
}

TEST_F(PrefixIndexServiceTest, DiskOnlyVictimsCountNothing) {
    auto config = IndexConfig();
    config.enable_offload = true;
    Start(config);
    ASSERT_TRUE(service_->MountLocalDiskSegment(segment_.client_id, true));
    Create();
    StorageObjectMetadata stored;
    stored.key_size = 4;
    stored.data_size = static_cast<int64_t>(kMiB);
    stored.transport_endpoint = "127.0.0.1:9999";
    ASSERT_TRUE(service_
                    ->NotifyOffloadSuccess(
                        segment_.client_id,
                        {{.tenant_id = "default", .key = "disk", .size = kMiB}},
                        {stored})
                    .has_value());
    Put("mem", TenantId(), {}, kMiB);
    ASSERT_EQ(Commit({{.id = "d", .keys = {"disk"}}}), Codes{ErrorCode::OK});
    ASSERT_EQ(Commit({{.id = "m", .keys = {"mem"}}}), Codes{ErrorCode::OK});
    // The oldest node holds no memory: it counts nothing toward the goal
    // (half of the 1 MiB in memory), so the round goes on to the next.
    Evict(0.5);
    EXPECT_EQ(Match({"d"}), -1);
    EXPECT_EQ(Match({"m"}), -1);
    EXPECT_TRUE(Exists("disk"));
}

TEST_F(PrefixIndexServiceTest, RoundRanksAllTenantsTogether) {
    const TenantId a("tenant_a"), b("tenant_b");
    auto config = MakeStrictTenantConfig({a.value(), b.value()});
    config.enable_prefix_index = true;
    config.default_kv_lease_ttl = 0;
    Start(config);
    Create(a);
    Create(b);
    PutChain(2, a, kMiB);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    for (const char* key : {"x0", "x1"}) Put(key, b, {}, kMiB);
    ASSERT_EQ(
        Commit({{.id = "m0", .keys = {"x0"}}, {.id = "m1", .keys = {"x1"}}}, b),
        Codes(2, ErrorCode::OK));
    // One goal for the pool (half of 4 MiB), met by the oldest nodes
    // whichever tenant holds them: both of a's.
    Evict(0.5);
    EXPECT_FALSE(Exists("k0", a));
    EXPECT_FALSE(Exists("k1", a));
    EXPECT_TRUE(Exists("x0", b));
    EXPECT_TRUE(Exists("x1", b));
}

TEST_F(PrefixIndexServiceTest, UnfinishedPutIsNotCommitted) {
    Start();
    Create();
    ASSERT_TRUE(service_
                    ->PutStart(segment_.client_id, "open", TenantId(), kSize,
                               ReplicateConfig{})
                    .has_value());
    EXPECT_EQ(Commit({{.id = "n", .keys = {"open"}}}),
              Codes{ErrorCode::OBJECT_NOT_FOUND});
}

// The tenant a client sends scopes its indexes only with multi-tenancy on;
// without it every client is the default tenant.
TEST_F(PrefixIndexServiceTest, RpcTenantScopesIndexesWithMultiTenancy) {
    for (const bool tenants : {false, true}) {
        WrappedMasterServiceConfig config =
            tenants ? MakeStrictWrappedConfig({"a", "b"})
                    : WrappedMasterServiceConfig{};
        config.enable_prefix_index = true;
        config.enable_metric_reporting = false;
        config.default_kv_lease_ttl = 100;
        WrappedMasterService rpc(config);
        ASSERT_TRUE(rpc.CreatePrefixIndex("i", "", {}, "a").has_value());
        auto other = rpc.PrefixMatch("i", "", 0, false, "b");
        EXPECT_EQ(other.has_value(), !tenants) << tenants;
        if (tenants) {
            EXPECT_EQ(other.error(), ErrorCode::PREFIX_INDEX_NOT_FOUND);
        }
        EXPECT_TRUE(rpc.PrefixMatch("i", "", 0, false, "a").has_value());
    }
}

// The index's object flags fit in ObjectMetadata's padding: objects cost
// no more memory with them (base layout: 344 bytes on LP64 libstdc++).
TEST(PrefixIndexObjectMetadataTest, FlagsTakeNoSpace) {
#if defined(__GLIBCXX__) && defined(__LP64__) && !defined(_GLIBCXX_DEBUG)
    EXPECT_EQ(sizeof(ObjectMetadata), 344u);
#else
    GTEST_SKIP() << "base layout measured on LP64 libstdc++ only";
#endif
}

}  // namespace
}  // namespace mooncake::test
