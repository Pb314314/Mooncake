// Snapshot tree on MasterService: see snapshot_table.h.

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <set>
#include <thread>

#include "master_service.h"
#include "master_service_test_fixture.h"
#include "random.h"
#include "tenant/quota_policy_store.h"

DECLARE_uint64(snapshot_pending_timeout_ms);
DECLARE_uint64(snapshot_evict_hold_us);
DECLARE_string(snapshot_state_touch);
DECLARE_string(snapshot_rank_mode);

namespace mooncake::test {

namespace {

constexpr uint64_t kBlock = 1024 * 1024;
const std::string kNoneHash(64, '0');

// Block hash i as 64 hex digits.
std::string H(int i) {
    char buf[9];
    snprintf(buf, sizeof(buf), "%08x", i);
    return std::string(56, 'a') + buf;
}

// Raw block hashes first .. first + n - 1, packed back to back.
std::string Packed(int first, int n) {
    std::string packed;
    for (int i = first; i < first + n; ++i) {
        packed.append(28, '\xaa');
        for (int shift = 24; shift >= 0; shift -= 8) {
            packed.push_back(static_cast<char>((i >> shift) & 0xff));
        }
    }
    return packed;
}

SnapshotNamespaceSpec Spec(const std::string& model, const std::string& ns,
                           uint32_t granularity, const std::string& resume) {
    return {.model_key = model,
            .ns = ns,
            .granularity = granularity,
            .hash_block_size = 16,
            .hash_algo = "sha256_cbor",
            .none_hash = kNoneHash,
            .resume = resume,
            .key_prefixes = {"eng@"}};
}

SnapshotMatchRequest MatchRequest(const std::string& model, int num_hashes,
                                  uint64_t num_tokens) {
    return {.model_key = model,
            .hash_algo = "sha256_cbor",
            .hash_block_size = 16,
            .none_hash = kNoneHash,
            .block_hashes = Packed(0, num_hashes),
            .num_tokens = num_tokens};
}

}  // namespace

class MasterServiceSnapshotTest : public MasterServiceTest {
   protected:
    void TearDown() override {
        FLAGS_snapshot_pending_timeout_ms = 10000;
        FLAGS_snapshot_evict_hold_us = 500;
        FLAGS_snapshot_state_touch = "node";
        FLAGS_snapshot_rank_mode = "read_deadline";
        if (!tenant_policy_.empty()) std::filesystem::remove(tenant_policy_);
        MasterServiceTest::TearDown();
    }

    std::unique_ptr<MasterService> MakeService(double high_watermark = 0.95,
                                               double eviction_ratio = 1.0 / 16,
                                               size_t segment_size = 16 *
                                                                     kBlock,
                                               uint64_t lease_ttl_ms = 0) {
        auto builder = MasterServiceConfig::builder();
        builder.set_default_kv_lease_ttl(lease_ttl_ms)
            .set_eviction_high_watermark_ratio(high_watermark)
            .set_eviction_ratio(eviction_ratio)
            .set_client_live_ttl_sec(3600);
        if (!tenant_policy_.empty()) {
            builder.set_enable_multi_tenants(true)
                .set_tenant_quota_connector_type("file")
                .set_tenant_quota_connector_uri(tenant_policy_.string());
        }
        auto service = std::make_unique<MasterService>(builder.build());
        client_id_ = PrepareSimpleSegment(*service, "snap", kDefaultSegmentBase,
                                          segment_size)
                         .client_id;
        if (register_test_ns_) {
            // Namespace "t" for ids no match derives; no key prefixes.
            auto spec = Spec("t", "t", 16, "state");
            spec.key_prefixes.clear();
            EXPECT_TRUE(service->SnapshotRegister(spec));
        }
        return service;
    }

    bool Put(MasterService& service, const std::string& key,
             uint64_t size = kBlock, const std::string& segment = "") {
        ReplicateConfig config;
        config.replica_num = 1;
        if (!segment.empty()) config.preferred_segment = segment;
        return service
                   .PutStart(client_id_, key, TenantId::Default(), size, config)
                   .has_value() &&
               service
                   .PutEnd(client_id_, key, TenantId::Default(),
                           ReplicaType::MEMORY)
                   .has_value();
    }

    static bool Exists(MasterService& service, const std::string& key) {
        auto result = service.ProbeKey(key, TenantId::Default());
        return result.has_value() && *result;
    }

    static tl::expected<void, ErrorCode> Commit(
        MasterService& service, const std::string& id,
        const std::string& parent, std::vector<std::string> keys,
        std::vector<std::string> state_keys = {}, uint64_t position = 0,
        std::vector<std::string> aliases = {}) {
        const ErrorCode rc =
            service
                .SnapshotCommitBatch({{.id = id,
                                       .parent = parent,
                                       .keys = std::move(keys),
                                       .state_keys = std::move(state_keys),
                                       .aliases = std::move(aliases),
                                       .position = position}},
                                     TenantId::Default())
                .front();
        if (rc != ErrorCode::OK) return tl::make_unexpected(rc);
        return {};
    }

    // One eviction round under allocation pressure: eviction_ratio of
    // capacity (1 MiB by default).
    static void Evict(MasterService& service) {
        MasterServiceTestPeer::SnapshotLruEvict(service, true, 0);
    }

    // One eviction round that wants `wanted` bytes, on a service with a
    // 32 MiB segment and eviction_ratio 1/2: the bytes it frees.
    static uint64_t EvictBytes(MasterService& service, uint64_t wanted) {
        return MasterServiceTestPeer::SnapshotLruEvict(service, true,
                                                       16 * kBlock - wanted);
    }

    // A `t` node with 2 MiB of KV and a 1 MiB state.
    bool CommitHybrid(MasterService& service, const std::string& id,
                      const std::string& parent) {
        return Put(service, "k" + id, 2 * kBlock) && Put(service, "s" + id) &&
               Commit(service, id, parent, {"k" + id}, {"s" + id});
    }

    // id -> has_state.
    static std::map<std::string, bool> Nodes(MasterService& service) {
        std::map<std::string, bool> nodes;
        for (const auto& r : service.ExportSnapshotTable().nodes) {
            nodes[r.id] = r.has_state;
        }
        return nodes;
    }

    // Every node's parent and KV present, and its state if it has state.
    // No eviction round between the export and the probes: the eviction
    // thread's would free nodes of the image and erase their objects. No
    // commit in flight: no bytes pinned.
    static void ExpectInvariant(MasterService& service) {
        EXPECT_EQ(MasterServiceTestPeer::SnapshotPinnedBytes(service), 0u);
        std::lock_guard<std::mutex> evict_lock(
            MasterServiceTestPeer::SnapshotEvictMutex(service));
        const auto image = service.ExportSnapshotTable();
        std::set<std::string> ids;
        for (const auto& record : image.nodes) ids.insert(record.id);
        for (const auto& record : image.nodes) {
            EXPECT_TRUE(record.parent.empty() || ids.count(record.parent))
                << record.id;
            if (!record.has_state) EXPECT_TRUE(record.state_keys.empty());
            for (const auto* keys : {&record.keys, &record.state_keys}) {
                for (const auto& key : *keys) {
                    EXPECT_TRUE(Exists(service, key))
                        << record.id << " " << key;
                }
            }
        }
    }

    // `requests` committed as SnapshotCommitBatch commits them, with
    // `between` run after their objects are pinned and before the snapshot
    // lock is taken.
    static std::vector<ErrorCode> CommitAround(
        MasterService& service, std::vector<SnapshotCommitRequest> requests,
        const std::function<void()>& between) {
        auto pinned = MasterServiceTestPeer::PinSnapshotCommits(
            service, std::move(requests));
        between();
        return MasterServiceTestPeer::CommitPinnedSnapshots(service, *pinned);
    }

    // Erases objects of an unmounted segment now, as the replica cleanup
    // worker does later: the first access to an object does it.
    static void Erase(MasterService& service,
                      const std::vector<std::string>& keys) {
        for (const auto& key : keys) {
            (void)service.Remove(key, TenantId::Default());
            ASSERT_EQ(MasterServiceTestPeer::SnapshotRefs(service, key), -1)
                << key;
        }
    }

    // No pin left over, and the referenced bytes are those of `keys`.
    static void ExpectReferenced(MasterService& service,
                                 const std::vector<std::string>& keys) {
        EXPECT_EQ(MasterServiceTestPeer::SnapshotPinsInFlight(service), 0u);
        for (const auto& key : keys) {
            EXPECT_GT(MasterServiceTestPeer::SnapshotRefs(service, key), 0)
                << key;
        }
        EXPECT_EQ(MasterServiceTestPeer::SnapshotBytes(service)[0],
                  keys.size() * kBlock);
        EXPECT_EQ(MasterServiceTestPeer::SnapshotPinnedBytes(service), 0u);
    }

    template <typename Pred>
    static bool WaitFor(Pred pred) {
        for (int i = 0; i < 500 && !pred(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return pred();
    }

    UUID client_id_;
    bool register_test_ns_{true};
    std::filesystem::path tenant_policy_;  // multi-tenant if set
};

TEST_F(MasterServiceSnapshotTest, CommitIsAtomicAndPins) {
    auto service = MakeService();
    for (const char* key : {"a", "b", "s", "t"})
        ASSERT_TRUE(Put(*service, key));

    EXPECT_EQ(Commit(*service, "t/n", "nope", {"a"}).error(),
              ErrorCode::SNAPSHOT_PARENT_NOT_FOUND);
    EXPECT_EQ(Commit(*service, "t/n", "", {"a", "missing"}).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    // KV present, a state key missing: the KV references are rolled back.
    EXPECT_EQ(Commit(*service, "t/n", "", {"a", "b"}, {"s", "missing"}).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_EQ(Commit(*service, "", "", {"a"}).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(Commit(*service, "t/x", "t/x", {"a"}).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(
        Commit(*service, "t/" + std::string(5000, 'x'), "", {"a"}).error(),
        ErrorCode::INVALID_PARAMS);
    EXPECT_TRUE(Nodes(*service).empty());
    ASSERT_TRUE(service->Remove("b", TenantId::Default()).has_value());

    ASSERT_TRUE(Commit(*service, "t/n", "", {"a", "a"}, {"s"}));
    // Referenced objects refuse removal, even forced.
    EXPECT_EQ(service->Remove("a", TenantId::Default(), true).error(),
              ErrorCode::OBJECT_HAS_LEASE);
    EXPECT_EQ(service->Remove("s", TenantId::Default()).error(),
              ErrorCode::OBJECT_HAS_LEASE);
    // An existing id with state is only touched; its keys never change.
    ASSERT_TRUE(Commit(*service, "t/n", "", {"t"}, {"t"}));
    EXPECT_TRUE(service->Remove("t", TenantId::Default()).has_value());
    EXPECT_EQ(service->ExportSnapshotTable().nodes[0].keys,
              std::vector<std::string>({"a"}));
}

TEST_F(MasterServiceSnapshotTest, CommitParentIsTheTenantsOwn) {
    const TenantId other("other");
    TenantQuotaPolicySnapshot quotas;
    for (const auto* tenant : {&TenantId::Default(), &other}) {
        quotas.tenant_quotas.emplace(tenant->value(), 1ULL << 30);
    }
    tenant_policy_ =
        std::filesystem::temp_directory_path() /
        ("mooncake_snapshot_test_" + std::to_string(::getpid()) + ".yaml");
    std::ofstream(tenant_policy_) << FormatTenantQuotaPolicyYaml(quotas);
    auto service = MakeService();
    ASSERT_TRUE(Put(*service, "a"));
    ReplicateConfig config;
    config.replica_num = 1;
    ASSERT_TRUE(service->PutStart(client_id_, "b", other, kBlock, config));
    ASSERT_TRUE(service->PutEnd(client_id_, "b", other, ReplicaType::MEMORY));
    ASSERT_TRUE(Commit(*service, "t/n", "", {"a"}));
    auto commit = [&](const std::string& id, const std::string& parent) {
        return service
            ->SnapshotCommitBatch({{.id = id, .parent = parent, .keys = {"b"}}},
                                  other)
            .front();
    };
    EXPECT_EQ(commit("t/m", "t/n"), ErrorCode::SNAPSHOT_PARENT_NOT_FOUND);
    EXPECT_EQ(commit("t/m", ""), ErrorCode::OK);
    EXPECT_EQ(Nodes(*service).size(), 2u);
    // A clear drops only the caller's snapshots.
    EXPECT_EQ(service->SnapshotClear("t", other), 1u);
    EXPECT_EQ(Nodes(*service), (std::map<std::string, bool>{{"t/n", true}}));
}

TEST_F(MasterServiceSnapshotTest, CommitNeedsARegisteredNamespace) {
    register_test_ns_ = false;
    auto service = MakeService();
    ASSERT_TRUE(Put(*service, "a"));
    EXPECT_EQ(Commit(*service, "t/n", "", {"a"}).error(),
              ErrorCode::SNAPSHOT_MODEL_NOT_REGISTERED);
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    for (const char* id : {"t/n", "n", "st"}) {
        EXPECT_EQ(Commit(*service, id, "", {"a"}).error(),
                  ErrorCode::SNAPSHOT_MODEL_NOT_REGISTERED)
            << id;
    }
    EXPECT_TRUE(Nodes(*service).empty());
    EXPECT_TRUE(Commit(*service, "st/n", "", {"a"}));
}

TEST_F(MasterServiceSnapshotTest, NoNamespaceLeavesPutsToEviction) {
    // Unregistered, keys under what would be snapshot key prefixes are
    // ordinary objects: memory eviction takes them as without snapshots.
    register_test_ns_ = false;
    auto service = MakeService(/*high_watermark=*/0.5, /*eviction_ratio=*/0.1);
    for (int i = 0; i < 10; ++i) {
        ASSERT_TRUE(Put(*service, "eng@" + std::to_string(i)));
    }
    EXPECT_TRUE(WaitFor([&] {
        return MasterServiceTestPeer::SegmentManager(*service)
                   .GetMemoryUsage()
                   .used_ratio() <= 0.5;
    }));
}

TEST_F(MasterServiceSnapshotTest, EvictionDropsInteriorStateThenFreesLeaves) {
    auto service = MakeService();
    for (const char* key : {"k0", "s0", "k1", "s1"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    ASSERT_TRUE(Commit(*service, "t/n0", "", {"k0"}, {"s0"}));
    ASSERT_TRUE(Commit(*service, "t/n1", "t/n0", {"k1"}, {"s1"}));

    // LRU victim n0 is interior: it loses only its state.
    Evict(*service);
    EXPECT_EQ(Nodes(*service),
              (std::map<std::string, bool>{{"t/n0", false}, {"t/n1", true}}));
    EXPECT_FALSE(Exists(*service, "s0"));
    EXPECT_TRUE(Exists(*service, "k0"));
    ExpectInvariant(*service);

    // The leaf n1 is freed, and the state-less n0 with it.
    Evict(*service);
    EXPECT_TRUE(Nodes(*service).empty());
    for (const char* key : {"k0", "k1", "s1"}) {
        EXPECT_FALSE(Exists(*service, key)) << key;
    }
}

TEST_F(MasterServiceSnapshotTest, KvOnlyNodeGetsStateBackByCommit) {
    auto service = MakeService();
    for (const char* key : {"k0", "s0", "k1", "s1"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    ASSERT_TRUE(Commit(*service, "t/n0", "", {"k0"}, {"s0"}));
    ASSERT_TRUE(Commit(*service, "t/n1", "t/n0", {"k1"}, {"s1"}));
    Evict(*service);  // n0 -> KV only
    ASSERT_TRUE(Put(*service, "s0"));
    ASSERT_TRUE(Commit(*service, "t/n0", "", {}, {"s0"}));
    EXPECT_EQ(Nodes(*service)["t/n0"], true);
    Evict(*service);  // n1, now the oldest leaf; n0 keeps its state
    EXPECT_EQ(Nodes(*service), (std::map<std::string, bool>{{"t/n0", true}}));
    ExpectInvariant(*service);
}

TEST_F(MasterServiceSnapshotTest, LostObjectsDropDependents) {
    auto service = MakeService();
    auto lost = PrepareSimpleSegment(
        *service, "lost", kDefaultSegmentBase + 64 * kBlock, 16 * kBlock);
    for (const char* key : {"k0", "s0", "s1"}) {
        ASSERT_TRUE(Put(*service, key, kBlock, "snap"));
    }
    ASSERT_TRUE(Put(*service, "k1", kBlock, "lost"));
    ASSERT_TRUE(Commit(*service, "t/n0", "", {"k0"}, {"s0"}));
    ASSERT_TRUE(Commit(*service, "t/n1", "t/n0", {"k1"}, {"s1"}));
    ASSERT_TRUE(service->UnmountSegment(lost.segment_id, lost.client_id));
    EXPECT_TRUE(WaitFor([&] { return Nodes(*service).size() == 1; }));
    EXPECT_FALSE(Exists(*service, "s1"));
    ExpectInvariant(*service);
}

TEST_F(MasterServiceSnapshotTest, ReputOfLostKeyWaitsForTheLossToDrain) {
    auto service = MakeService();
    auto lost = PrepareSimpleSegment(
        *service, "lost", kDefaultSegmentBase + 64 * kBlock, 16 * kBlock);
    ASSERT_TRUE(Put(*service, "K", kBlock, "lost"));
    ASSERT_TRUE(Commit(*service, "t/n0", "", {"K"}));
    std::unique_ptr<MasterServiceTestPeer::PinnedSnapshotCommits> pinned;
    {
        // K is lost and put again while nothing drains the loss (the test
        // holds the snapshot lock): a commit does not pin the new K.
        std::unique_lock lock(MasterServiceTestPeer::SnapshotMutex(*service));
        ASSERT_TRUE(service->UnmountSegment(lost.segment_id, lost.client_id));
        ASSERT_TRUE(Put(*service, "K", kBlock, "snap"));
        pinned = MasterServiceTestPeer::PinSnapshotCommits(
            *service, {{.id = "t/n1", .keys = {"K"}}});
        EXPECT_FALSE(pinned->pins[0].keys_ok);
    }
    // Its hold drains the loss (n0 goes) and then references the new K.
    EXPECT_EQ(MasterServiceTestPeer::CommitPinnedSnapshots(*service, *pinned),
              std::vector<ErrorCode>{ErrorCode::OK});
    EXPECT_EQ(Nodes(*service), (std::map<std::string, bool>{{"t/n1", true}}));
    EXPECT_EQ(MasterServiceTestPeer::SnapshotRefs(*service, "K"), 1);
    Evict(*service);  // the last reference goes: the new K is deleted
    EXPECT_TRUE(Nodes(*service).empty());
    EXPECT_FALSE(Exists(*service, "K"));
}

TEST_F(MasterServiceSnapshotTest, EvictionReleaseSkipsKeyLostInItsChunk) {
    auto service = MakeService();
    auto lost = PrepareSimpleSegment(
        *service, "lost", kDefaultSegmentBase + 64 * kBlock, 16 * kBlock);
    ASSERT_TRUE(Put(*service, "K", kBlock, "lost"));
    ASSERT_TRUE(Commit(*service, "t/n0", "", {"K"}));
    std::vector<std::pair<TenantId, std::string>> released;
    {
        // An eviction chunk frees n0; K is lost, erased and put again before
        // the chunk records its releases.
        std::unique_lock lock(MasterServiceTestPeer::SnapshotMutex(*service));
        released = MasterServiceTestPeer::EvictSnapshotNode(*service, "t/n0");
        ASSERT_TRUE(service->UnmountSegment(lost.segment_id, lost.client_id));
        ASSERT_TRUE(Put(*service, "K", kBlock, "snap"));
        MasterServiceTestPeer::BeginSnapshotReleases(*service, released);
    }
    // The new K is committed before the chunk's releases run: they must
    // not release it.
    ASSERT_TRUE(Commit(*service, "t/n1", "", {"K"}));
    MasterServiceTestPeer::FinishSnapshotReleases(*service, released);
    EXPECT_TRUE(Exists(*service, "K"));
    ExpectInvariant(*service);
}

// With --snapshot_evict_hold_us 0 a drain hold is one step, so the drain of
// lost objects spans many holds; commits, matches and eviction run between
// them.
TEST_F(MasterServiceSnapshotTest, LostObjectDrainSpansHolds) {
    using Peer = MasterServiceTestPeer;
    FLAGS_snapshot_evict_hold_us = 0;
    auto service = MakeService();
    Peer::EvictionRunning(*service).store(false);  // the test drains
    Peer::EvictionThread(*service).join();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    auto lost = PrepareSimpleSegment(
        *service, "lost", kDefaultSegmentBase + 64 * kBlock, 16 * kBlock);
    // 20 shared keys: a node listing them is 21 of a step's 64 units.
    std::vector<std::string> shared;
    for (int i = 0; i < 20; ++i) shared.push_back("f" + std::to_string(i));
    std::vector<std::string> kept = shared;
    kept.insert(kept.end(), {"k1", "s1", "s2", "k3", "s3", "s9", "k7"});
    for (const auto& key : kept) {
        ASSERT_TRUE(Put(*service, key, 4096, "snap"));
    }
    std::vector<std::string> lost_keys = {"K"};
    for (int i = 0; i < 100; ++i) lost_keys.push_back("L" + std::to_string(i));
    lost_keys.push_back("S");
    for (const auto& key : lost_keys) {
        ASSERT_TRUE(Put(*service, key, 4096, "lost"));
    }
    // t/early (KV L0); st/H(1) (state S) -> st/H(3) (KV K) -> st/H(5) -> 60
    // nodes; a leaf with K, one with the L keys, and 30 roots that keep
    // their objects.
    ASSERT_TRUE(Commit(*service, "t/early", "", {"L0"}));
    ASSERT_TRUE(Commit(*service, "st/" + H(1), "", {"k1"}, {"S"}, 32));
    ASSERT_TRUE(
        Commit(*service, "st/" + H(3), "st/" + H(1), {"K"}, {"s2"}, 64));
    ASSERT_TRUE(
        Commit(*service, "st/" + H(5), "st/" + H(3), {"k3"}, {"s3"}, 96));
    for (int i = 0; i < 60; ++i) {
        ASSERT_TRUE(
            Commit(*service, "t/d" + std::to_string(i), "st/" + H(5), shared));
    }
    ASSERT_TRUE(Commit(*service, "t/kleaf", "", {"K"}, {"s9"}));
    ASSERT_TRUE(Commit(
        *service, "t/lmany", "",
        std::vector<std::string>(lost_keys.begin() + 2, lost_keys.end() - 1)));
    for (int i = 0; i < 30; ++i) {
        ASSERT_TRUE(Commit(*service, "t/f" + std::to_string(i), "", shared));
    }
    EXPECT_EQ(service->SnapshotMatch(MatchRequest("m", 8, 129)).m_tokens, 96u);
    ASSERT_TRUE(service->UnmountSegment(lost.segment_id, lost.client_id));
    Erase(*service, lost_keys);
    auto doomed = [&](const std::string& id) {
        return Peer::SnapshotNodeDoomed(*service, id).second;
    };
    auto rc = [](const tl::expected<void, ErrorCode>& result) {
        return result ? ErrorCode::OK : result.error();
    };

    // The first hold takes the losses; the scan frees nothing.
    ASSERT_TRUE(Peer::DrainLostSnapshotObjects(*service));
    EXPECT_EQ(Peer::SnapshotDrainKeys(*service).first, lost_keys.size());
    // An eviction chunk frees t/kleaf; its release of K runs only after the
    // drain, when K holds a new object that a commit references.
    std::vector<std::pair<TenantId, std::string>> released;
    {
        std::unique_lock lock(Peer::SnapshotMutex(*service));
        released = Peer::EvictSnapshotNode(*service, "t/kleaf");
        Peer::BeginSnapshotReleases(*service, released);
    }
    // K put again: commits refuse it while its loss drains.
    ASSERT_TRUE(Put(*service, "K", 4096, "snap"));
    EXPECT_EQ(rc(Commit(*service, "t/x", "", {"K"})),
              ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_EQ(Peer::SnapshotRefs(*service, "K"), 0);

    // The scan reaches st/H(3) after several holds; from then on its
    // subtree is doomed and the drain frees it, a step per hold.
    int holds = 1;
    for (; !doomed("st/" + H(5)); ++holds) {
        ASSERT_TRUE(Peer::DrainLostSnapshotObjects(*service));
    }
    EXPECT_GT(holds, 2);
    EXPECT_TRUE(doomed("t/d59"));
    EXPECT_FALSE(doomed("st/" + H(1)));
    // Matches skip doomed nodes, and st/H(1), whose state the drain found
    // lost and drops last.
    EXPECT_EQ(service->SnapshotMatch(MatchRequest("m", 8, 129)).m_tokens, 0u);
    // Nothing goes under a doomed node; elsewhere commits go on.
    EXPECT_EQ(rc(Commit(*service, "st/" + H(7), "st/" + H(5), {"k7"}, {}, 128)),
              ErrorCode::SNAPSHOT_PARENT_NOT_FOUND);
    EXPECT_EQ(rc(Commit(*service, "t/d60", "t/d0", {"k7"})),
              ErrorCode::SNAPSHOT_PARENT_NOT_FOUND);
    ASSERT_TRUE(Commit(*service, "t/new", "t/f0", {"k7"}));
    EXPECT_EQ(rc(Commit(*service, "t/x", "", {"K"})),
              ErrorCode::OBJECT_NOT_FOUND);
    // t/early, the last node scanned, is freed last: evicted before that
    // and committed again with objects of its own, it stays.
    while (!doomed("t/early")) {
        ASSERT_TRUE(Peer::DrainLostSnapshotObjects(*service));
    }
    {
        // Its one object, L0, is gone: nothing to release.
        std::unique_lock lock(Peer::SnapshotMutex(*service));
        Peer::EvictSnapshotNode(*service, "t/early");
    }
    ASSERT_TRUE(Commit(*service, "t/early", "", {"k7"}));
    ASSERT_GT(Peer::SnapshotDrainKeys(*service).first, 0u);  // still going

    while (Peer::DrainLostSnapshotObjects(*service)) {
    }
    // The drained keys go 64 per drain call.
    EXPECT_EQ(Peer::SnapshotDrainKeys(*service),
              std::make_pair(size_t{0}, lost_keys.size()));
    EXPECT_FALSE(Peer::DrainLostSnapshotObjects(*service));
    EXPECT_EQ(Peer::SnapshotDrainKeys(*service).second, lost_keys.size() - 64);
    EXPECT_FALSE(Peer::DrainLostSnapshotObjects(*service));
    EXPECT_EQ(Peer::SnapshotDrainKeys(*service).second, 0u);
    ASSERT_TRUE(Commit(*service, "t/x", "", {"K"}));
    EXPECT_EQ(Peer::SnapshotRefs(*service, "K"), 1);
    Peer::FinishSnapshotReleases(*service, released);
    EXPECT_EQ(Peer::SnapshotRefs(*service, "K"), 1);  // voided

    // What one hold's drain leaves, plus the commits since.
    std::map<std::string, bool> expected{
        {"t/new", true}, {"t/x", true}, {"t/early", true}};
    for (int i = 0; i < 30; ++i) expected["t/f" + std::to_string(i)] = true;
    EXPECT_EQ(Nodes(*service), expected);
    ExpectInvariant(*service);
}

// An eviction round drains for at most 100 ms before it evicts: during a
// long drain a put that needs eviction is answered by the next round.
TEST_F(MasterServiceSnapshotTest, EvictionRoundsRunDuringALongDrain) {
    using Peer = MasterServiceTestPeer;
    FLAGS_snapshot_evict_hold_us = 0;
    auto service = MakeService();  // eviction_ratio 1/16: 1 MiB a round
    Peer::EvictionRunning(*service).store(false);
    Peer::EvictionThread(*service).join();
    auto lost = PrepareSimpleSegment(
        *service, "lost", kDefaultSegmentBase + 64 * kBlock, 16 * kBlock);
    std::vector<std::string> shared;
    for (int i = 0; i < 20; ++i) {
        shared.push_back("f" + std::to_string(i));
        ASSERT_TRUE(Put(*service, shared.back(), 4096, "snap"));
    }
    ASSERT_TRUE(Put(*service, "K", 4096, "lost"));
    // The oldest nodes: a 1 MiB state each.
    for (int i = 0; i < 2; ++i) {
        const std::string key = "v" + std::to_string(i);
        ASSERT_TRUE(Put(*service, key, kBlock, "snap"));
        ASSERT_TRUE(Commit(*service, "t/" + key, "", {}, {key}));
    }
    // 20000 nodes: half under a root that loses K.
    ASSERT_TRUE(Commit(*service, "t/r", "", {"K"}));
    ASSERT_TRUE(Commit(*service, "t/s", "", {"f0"}));
    for (int batch = 0; batch < 20; ++batch) {
        std::vector<SnapshotCommitRequest> requests;
        for (int i = batch * 1000; i < (batch + 1) * 1000; ++i) {
            requests.push_back({.id = "t/n" + std::to_string(i),
                                .parent = i % 2 ? "t/r" : "t/s",
                                .keys = shared});
        }
        for (ErrorCode rc :
             service->SnapshotCommitBatch(requests, TenantId::Default())) {
            ASSERT_EQ(rc, ErrorCode::OK);
        }
    }
    ASSERT_TRUE(service->UnmountSegment(lost.segment_id, lost.client_id));
    Erase(*service, {"K"});
    ASSERT_TRUE(Peer::DrainLostSnapshotObjects(*service));
    // Full: a put needs eviction.
    std::vector<std::string> filler;
    while (Put(*service, "o" + std::to_string(filler.size()))) {
        filler.push_back("o" + std::to_string(filler.size()));
    }
    ASSERT_FALSE(Put(*service, "late"));

    Evict(*service);
    EXPECT_GT(Peer::SnapshotDrainKeys(*service).first, 0u);  // drain goes on
    EXPECT_FALSE(Peer::SnapshotNodeDoomed(*service, "t/v0").first);
    EXPECT_TRUE(Put(*service, "late"));
    for (const auto& key : filler) {
        ASSERT_TRUE(service->Remove(key, TenantId::Default()).has_value());
    }
    // Later rounds (no pressure) finish the drain.
    int rounds = 1;
    for (; Peer::SnapshotDrainKeys(*service).first > 0; ++rounds) {
        Peer::SnapshotLruEvict(*service, false, 0);
    }
    EXPECT_GT(rounds, 2);
    const auto nodes = Nodes(*service);
    EXPECT_EQ(nodes.count("t/r"), 0u);
    EXPECT_EQ(nodes.count("t/s"), 1u);
    for (int i = 0; i < 20000; ++i) {
        ASSERT_EQ(nodes.count("t/n" + std::to_string(i)), i % 2 ? 0u : 1u) << i;
    }
    ExpectInvariant(*service);
}

// A commit pins its objects before it takes the snapshot lock and inserts
// under it. Each test below runs one thing that can remove, evict or mark an
// object between the two.

// Object eviction and removal skip a pinned object, as a referenced one.
TEST_F(MasterServiceSnapshotTest, PinnedObjectsOutliveEvictionAndRemove) {
    FLAGS_snapshot_pending_timeout_ms = 0;  // pending protects nothing
    auto service = MakeService(/*high_watermark=*/0.5, /*eviction_ratio=*/0.1);
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    for (const char* key : {"eng@k", "eng@s", "eng@x"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    EXPECT_EQ(
        CommitAround(
            *service,
            {{.id = "t/n", .keys = {"eng@k"}, .state_keys = {"eng@s"}},
             {.id = "t/x", .parent = "t/none", .keys = {"eng@x"}}},
            [&] {
                for (const char* key : {"eng@k", "eng@s", "eng@x"}) {
                    EXPECT_EQ(
                        service->Remove(key, TenantId::Default(), true).error(),
                        ErrorCode::OBJECT_HAS_LEASE);
                }
                service->RemoveAll(true);
                // Past the watermark: object eviction runs.
                for (int i = 0; i < 12; ++i) {
                    Put(*service, "o" + std::to_string(i));
                }
                ASSERT_TRUE(WaitFor([&] {
                    return MasterServiceTestPeer::SegmentManager(*service)
                               .GetMemoryUsage()
                               .used_ratio() <= 0.5;
                }));
                for (const char* key : {"eng@k", "eng@s", "eng@x"}) {
                    EXPECT_TRUE(Exists(*service, key)) << key;
                }
            }),
        (std::vector<ErrorCode>{ErrorCode::OK,
                                ErrorCode::SNAPSHOT_PARENT_NOT_FOUND}));
    EXPECT_EQ(Nodes(*service), (std::map<std::string, bool>{{"t/n", true}}));
    // The failed commit's pin is gone: its object is an ordinary one.
    EXPECT_EQ(MasterServiceTestPeer::SnapshotRefs(*service, "eng@x"), 0);
    EXPECT_TRUE(service->Remove("eng@x", TenantId::Default()).has_value());
    ExpectReferenced(*service, {"eng@k", "eng@s"});
    ExpectInvariant(*service);
}

// An object lost (its segment unmounted and the object erased) after the
// pin fails the commit, also when another hold drains the loss or the key
// is put again before the insert. Objects of a list the commit turns out
// not to need may be lost.
TEST_F(MasterServiceSnapshotTest, ObjectLostAfterItsPinFailsTheCommit) {
    for (const std::string then : {"nothing", "drained", "put again"}) {
        SCOPED_TRACE(then);
        // Two 16 MiB segments: an eviction round takes 1 MiB.
        auto service = MakeService(0.95, 1.0 / 32);
        auto lost = PrepareSimpleSegment(
            *service, "lost", kDefaultSegmentBase + 64 * kBlock, 16 * kBlock);
        for (const char* key : {"k0", "s0", "k1", "s1", "k2", "s2", "s0b"}) {
            ASSERT_TRUE(Put(*service, key, kBlock, "snap"));
        }
        for (const char* key : {"K", "S", "L"}) {
            ASSERT_TRUE(Put(*service, key, kBlock, "lost"));
        }
        ASSERT_TRUE(Commit(*service, "t/n0", "", {"k0"}, {"s0"}));
        ASSERT_TRUE(Commit(*service, "t/n1", "t/n0", {"k1"}, {"s1"}));
        Evict(*service);  // n0 -> KV only
        EXPECT_EQ(CommitAround(
                      *service,
                      {{.id = "t/n2",
                        .parent = "t/n1",
                        .keys = {"k2", "K"},
                        .state_keys = {"s2", "S"}},
                       // KV-only: needs only its state keys.
                       {.id = "t/n0", .keys = {"L"}, .state_keys = {"s0b"}},
                       // With state: needs no key.
                       {.id = "t/n1", .keys = {"L"}}},
                      [&] {
                          ASSERT_TRUE(service->UnmountSegment(lost.segment_id,
                                                              lost.client_id));
                          Erase(*service, {"K", "S", "L"});
                          if (then == "nothing") return;
                          // Another commit's hold drains the loss.
                          ASSERT_TRUE(Commit(*service, "t/n1", "", {}));
                          if (then == "drained") return;
                          for (const char* key : {"K", "S"}) {
                              ASSERT_TRUE(Put(*service, key, kBlock, "snap"));
                          }
                      }),
                  (std::vector<ErrorCode>{ErrorCode::OBJECT_NOT_FOUND,
                                          ErrorCode::OK, ErrorCode::OK}));
        EXPECT_EQ(Nodes(*service), (std::map<std::string, bool>{
                                       {"t/n0", true}, {"t/n1", true}}));
        // The pins of k2 and s2 are dropped; a new K or S is not referenced.
        for (const char* key : {"k2", "s2", "K", "S"}) {
            EXPECT_EQ(
                MasterServiceTestPeer::SnapshotRefs(*service, key),
                then == "put again" || key[0] != 'K' && key[0] != 'S' ? 0 : -1)
                << key;
        }
        ExpectReferenced(*service, {"k0", "s0b", "k1", "s1"});
        ExpectInvariant(*service);
    }
}

// A commit batch that throws (an allocation) at any point after it pinned
// an object leaves no pin registered, since the pins live in the batch, and
// no reference the table does not hold.
TEST_F(MasterServiceSnapshotTest, CommitThrowLeavesNoPinOrReference) {
    struct Fault {};
    const std::vector<std::string> keys = {"k0",  "s0", "k1",  "s1", "k2",
                                           "k2b", "s2", "s0b", "k3", "s3"};
    for (int fail_at = 1;; ++fail_at) {
        SCOPED_TRACE(fail_at);
        // Two 16 MiB segments: an eviction round takes 1 MiB.
        auto service = MakeService(0.95, 1.0 / 32);
        auto lost = PrepareSimpleSegment(
            *service, "lost", kDefaultSegmentBase + 64 * kBlock, 16 * kBlock);
        for (int i = 0; i < 4; ++i) {
            ASSERT_TRUE(Put(*service, keys[i], kBlock, "snap"));
        }
        for (size_t i = 4; i < keys.size(); ++i) {
            ASSERT_TRUE(Put(*service, keys[i], kBlock, "lost"));
        }
        ASSERT_TRUE(Commit(*service, "t/n0", "", {"k0"}, {"s0"}));
        ASSERT_TRUE(Commit(*service, "t/n1", "t/n0", {"k1"}, {"s1"}));
        Evict(*service);  // n0 -> KV only
        // Fault points in order: before each of the 7 pins, before each
        // commit's insert (n2, n0's state, n3), before each of the 7
        // settles. n0 pins k0 again, which it holds: a settle run twice
        // would drop the table's reference.
        int calls = 0;
        uint64_t pinned_before_n3 = 0;
        MasterServiceTestPeer::SetSnapshotCommitFaultHook(*service, [&] {
            if (++calls == 10) {
                pinned_before_n3 =
                    MasterServiceTestPeer::SnapshotPinnedBytes(*service);
            }
            if (calls == fail_at) throw Fault{};
        });
        bool threw = false;
        try {
            EXPECT_EQ(
                service->SnapshotCommitBatch(
                    {{.id = "t/n2",
                      .parent = "t/n1",
                      .keys = {"k2", "k2b"},
                      .state_keys = {"s2"}},
                     {.id = "t/n0", .keys = {"k0"}, .state_keys = {"s0b"}},
                     {.id = "t/n3",
                      .parent = "t/n2",
                      .keys = {"k3"},
                      .state_keys = {"s3"}}},
                    TenantId::Default()),
                std::vector<ErrorCode>(3, ErrorCode::OK));
        } catch (const Fault&) {
            threw = true;
        }
        MasterServiceTestPeer::SetSnapshotCommitFaultHook(*service, nullptr);
        // The table took n2's and n0's pins: only n3's (k3, s3) are left.
        if (fail_at >= 10) EXPECT_EQ(pinned_before_n3, 2 * kBlock);
        EXPECT_EQ(MasterServiceTestPeer::SnapshotPinsInFlight(*service), 0u);
        // Each object is referenced once per record naming it.
        std::map<std::string, int64_t> named;
        for (const auto& record : service->ExportSnapshotTable().nodes) {
            for (const auto& key : record.keys) ++named[key];
            for (const auto& key : record.state_keys) ++named[key];
        }
        uint64_t referenced = 0;
        for (const auto& key : keys) {
            // -1: no object (s0, released by the eviction).
            EXPECT_EQ(
                std::max<int64_t>(
                    MasterServiceTestPeer::SnapshotRefs(*service, key), 0),
                named[key])
                << key;
            if (named[key] > 0) referenced += kBlock;
        }
        EXPECT_EQ(MasterServiceTestPeer::SnapshotBytes(*service)[0],
                  referenced);
        EXPECT_EQ(MasterServiceTestPeer::SnapshotPinnedBytes(*service), 0u);
        // Erasing the batch's objects marks no pin of the finished batch.
        ASSERT_TRUE(service->UnmountSegment(lost.segment_id, lost.client_id));
        Erase(*service, std::vector<std::string>(keys.begin() + 4, keys.end()));
        ExpectInvariant(*service);
        if (!threw) {
            EXPECT_EQ(fail_at, 18);
            break;
        }
    }
}

// A snapshot eviction or clear between the pin and the insert: the parent
// is gone, so the commit fails and drops its pins; a node evicted meanwhile
// is inserted again with the objects its commit pinned.
TEST_F(MasterServiceSnapshotTest, PinnedCommitAfterEvictionOrClear) {
    auto service = MakeService();
    for (const char* key : {"p", "c", "n", "ns"})
        ASSERT_TRUE(Put(*service, key));
    ASSERT_TRUE(Commit(*service, "t/p", "", {"p"}));
    ASSERT_TRUE(Commit(*service, "t/n", "", {"n"}, {"ns"}));
    // n is the newer node: p goes first.
    EXPECT_EQ(
        CommitAround(*service, {{.id = "t/c", .parent = "t/p", .keys = {"c"}}},
                     [&] { Evict(*service); }),
        std::vector<ErrorCode>{ErrorCode::SNAPSHOT_PARENT_NOT_FOUND});
    EXPECT_EQ(MasterServiceTestPeer::SnapshotRefs(*service, "c"), 0);
    EXPECT_FALSE(Exists(*service, "p"));
    // The eviction releases n's references, but the commit's pins keep its
    // objects: the commit inserts n again.
    EXPECT_EQ(CommitAround(*service,
                           {{.id = "t/n", .keys = {"n"}, .state_keys = {"ns"}}},
                           [&] {
                               Evict(*service);
                               EXPECT_TRUE(Nodes(*service).empty());
                           }),
              std::vector<ErrorCode>{ErrorCode::OK});
    EXPECT_EQ(Nodes(*service), (std::map<std::string, bool>{{"t/n", true}}));
    ExpectReferenced(*service, {"n", "ns"});

    ASSERT_TRUE(Put(*service, "p"));
    ASSERT_TRUE(Commit(*service, "t/p", "", {"p"}));
    EXPECT_EQ(CommitAround(*service,
                           {{.id = "t/c", .parent = "t/p", .keys = {"c"}},
                            {.id = "t/n", .keys = {"n"}, .state_keys = {"ns"}}},
                           [&] {
                               EXPECT_EQ(service->SnapshotClear(
                                             "t", TenantId::Default()),
                                         2u);
                           }),
              (std::vector<ErrorCode>{ErrorCode::SNAPSHOT_PARENT_NOT_FOUND,
                                      ErrorCode::OK}));
    EXPECT_EQ(Nodes(*service), (std::map<std::string, bool>{{"t/n", true}}));
    EXPECT_FALSE(Exists(*service, "p"));
    EXPECT_TRUE(service->Remove("c", TenantId::Default()).has_value());
    ExpectReferenced(*service, {"n", "ns"});
    ExpectInvariant(*service);
}

// A restore (HA promotion) between the pin and the insert: the commit goes
// into the restored table, under a restored parent. The restore forgets
// the lost keys of the table it replaces, but an object lost after its pin
// still fails its commit.
TEST_F(MasterServiceSnapshotTest, PinnedCommitAfterRestore) {
    SnapshotTableImage image;
    {
        auto source = MakeService();
        ASSERT_TRUE(Put(*source, "p"));
        ASSERT_TRUE(Commit(*source, "t/p", "", {"p"}));
        image = source->ExportSnapshotTable();
    }
    auto service = MakeService();
    auto lost = PrepareSimpleSegment(
        *service, "lost", kDefaultSegmentBase + 64 * kBlock, 16 * kBlock);
    for (const char* key : {"p", "c"}) {
        ASSERT_TRUE(Put(*service, key, kBlock, "snap"));
    }
    ASSERT_TRUE(Put(*service, "K", kBlock, "lost"));
    EXPECT_EQ(
        CommitAround(*service,
                     {{.id = "t/c", .parent = "t/p", .keys = {"c"}},
                      {.id = "t/k", .keys = {"K"}}},
                     [&] {
                         ASSERT_TRUE(service->UnmountSegment(lost.segment_id,
                                                             lost.client_id));
                         Erase(*service, {"K"});
                         MasterServiceTestPeer::RestoreSnapshotTable(*service,
                                                                     image);
                     }),
        (std::vector<ErrorCode>{ErrorCode::OK, ErrorCode::OBJECT_NOT_FOUND}));
    EXPECT_EQ(Nodes(*service),
              (std::map<std::string, bool>{{"t/c", true}, {"t/p", true}}));
    ExpectReferenced(*service, {"p", "c"});
    ExpectInvariant(*service);
    while (!Nodes(*service).empty()) Evict(*service);
    ExpectReferenced(*service, {});
    EXPECT_FALSE(Exists(*service, "c"));
}

// Objects only commits in flight reference are not the table's to free: a
// round under pressure wants none of them, so it does not wait for the
// snapshot lock to find no victim.
TEST_F(MasterServiceSnapshotTest, EvictionDoesNotWantObjectsOnlyPinned) {
    auto service = MakeService();
    for (const char* key : {"k", "s"}) ASSERT_TRUE(Put(*service, key));
    EXPECT_EQ(
        CommitAround(
            *service,
            {{.id = "t/n", .keys = {"k"}, .state_keys = {"s"}},
             {.id = "t/m", .keys = {"k"}}},
            [&] {
                // Each object counted once, by its first pin.
                EXPECT_EQ(MasterServiceTestPeer::SnapshotBytes(*service)[0],
                          2 * kBlock);
                EXPECT_EQ(MasterServiceTestPeer::SnapshotPinnedBytes(*service),
                          2 * kBlock);
                std::unique_lock<std::shared_mutex> lock(
                    MasterServiceTestPeer::SnapshotMutex(*service));
                auto round = std::async(std::launch::async, [&] {
                    return MasterServiceTestPeer::SnapshotLruEvict(*service,
                                                                   true, 0);
                });
                const bool done = round.wait_for(std::chrono::seconds(5)) ==
                                  std::future_status::ready;
                lock.unlock();
                EXPECT_TRUE(done);
                EXPECT_EQ(round.get(), 0u);
            }),
        std::vector<ErrorCode>(2, ErrorCode::OK));
    ExpectReferenced(*service, {"k", "s"});
    // Now the table's: wanted.
    EXPECT_GT(MasterServiceTestPeer::SnapshotLruEvict(*service, true, 0), 0u);
    ExpectInvariant(*service);
}

// Pending puts whose timeout passed are ordinary objects to object
// eviction, but not while a commit pins them; the commit clears their
// pending mark, a failed one leaves it.
TEST_F(MasterServiceSnapshotTest, PinnedPendingObjectsOutliveTheirTimeout) {
    FLAGS_snapshot_pending_timeout_ms = 50;
    auto service = MakeService(/*high_watermark=*/0.5, /*eviction_ratio=*/0.1);
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    for (const char* key : {"eng@k", "eng@f"}) ASSERT_TRUE(Put(*service, key));
    EXPECT_EQ(MasterServiceTestPeer::SnapshotBytes(*service)[1], 2 * kBlock);
    EXPECT_EQ(
        CommitAround(
            *service,
            {{.id = "t/n", .keys = {"eng@k"}},
             {.id = "t/f", .parent = "t/none", .keys = {"eng@f"}}},
            [&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                for (int i = 0; i < 12; ++i) {
                    Put(*service, "o" + std::to_string(i));
                }
                ASSERT_TRUE(WaitFor([&] {
                    return MasterServiceTestPeer::SegmentManager(*service)
                               .GetMemoryUsage()
                               .used_ratio() <= 0.5;
                }));
                EXPECT_TRUE(Exists(*service, "eng@k"));
                EXPECT_TRUE(Exists(*service, "eng@f"));
            }),
        (std::vector<ErrorCode>{ErrorCode::OK,
                                ErrorCode::SNAPSHOT_PARENT_NOT_FOUND}));
    EXPECT_EQ(MasterServiceTestPeer::SnapshotBytes(*service)[1], kBlock);
    ExpectReferenced(*service, {"eng@k"});
    EXPECT_EQ(Nodes(*service), (std::map<std::string, bool>{{"t/n", true}}));
}

TEST_F(MasterServiceSnapshotTest, TouchedMatchIsNotEvictedFirst) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    const std::string a = "st/" + H(1);
    for (int i = 0; i < 1000; ++i) {
        for (const char* key : {"a", "sa", "b"}) {
            ASSERT_TRUE(Put(*service, key));
        }
        ASSERT_TRUE(Commit(*service, a, "", {"a"}, {"sa"}, 32));
        ASSERT_TRUE(Commit(*service, "t/b", "", {"b"}));  // a is the LRU tail
        auto request = MatchRequest("m", 2, 65);
        request.touch = true;
        SnapshotMatchResponse response;
        std::thread match([&] { response = service->SnapshotMatch(request); });
        Evict(*service);  // one node
        match.join();
        if (response.m_tokens > 0) {
            ASSERT_EQ(response.snapshot_id, a);
            ASSERT_TRUE(Nodes(*service).count(a)) << "iteration " << i;
        }
        while (!Nodes(*service).empty()) Evict(*service);
    }
}

TEST_F(MasterServiceSnapshotTest, EngineMatchLeasesTheHitForTheLoad) {
    auto service = MakeService(0.95, 1.0 / 16, 16 * kBlock, 500);
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "kv", 16, "kv_prefix")));
    for (const char* key : {"a", "sa", "p", "c"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    const std::string a = "st/" + H(1), p = "kv/" + H(0), c = "kv/" + H(1);
    ASSERT_TRUE(Commit(*service, a, "", {"a"}, {"sa"}, 32));
    auto request = MatchRequest("m", 2, 65);
    EXPECT_EQ(service->SnapshotMatch(request).snapshot_id, a);  // router
    Evict(*service);  // no lease: evicted
    EXPECT_FALSE(Nodes(*service).count(a));

    // kv_prefix: the engine's match leases p, a leaf once c goes.
    ASSERT_TRUE(Commit(*service, p, "", {"p"}, {}, 16));
    ASSERT_TRUE(Commit(*service, c, p, {"c"}, {}, 32));
    request = MatchRequest("m", 1, 33);
    request.touch = true;
    EXPECT_EQ(service->SnapshotMatch(request).snapshot_id, p);
    for (int i = 0; i < 3; ++i) Evict(*service);  // c goes, p stays
    EXPECT_EQ(Nodes(*service), (std::map<std::string, bool>{{p, true}}));
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    Evict(*service);  // lease expired
    EXPECT_TRUE(Nodes(*service).empty());
    ExpectInvariant(*service);
}

// Engine matches race an eviction that takes every unleased node: a hit
// returned is still a resume point afterwards (leased before any victim
// could be chosen), in both kinds of namespace.
TEST_F(MasterServiceSnapshotTest, EngineMatchHitIsNeverEvictedBeforeItsLease) {
    auto service = MakeService(0.95, 1.0, 256 * kBlock, 600000);
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 16, "state")));
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "kv", 16, "kv_prefix")));
    constexpr int kNodes = 2000;
    int hits = 0, misses = 0;
    for (int round = 0; round < 3; ++round) {
        const int base = round * kNodes;
        for (int i = base; i < base + kNodes; ++i) {
            const std::string k = "k" + std::to_string(i), s = k + "s";
            ASSERT_TRUE(Put(*service, k, 4096));
            if (i % 2 == 0) {
                ASSERT_TRUE(Put(*service, s, 4096));
                ASSERT_TRUE(Commit(*service, "st/" + H(i), "", {k}, {s}, 16));
            } else {
                ASSERT_TRUE(Commit(*service, "kv/" + H(i), "", {k}, {}, 16));
            }
        }
        std::atomic<int> next{base}, round_hits{0}, lost{0};
        std::atomic<bool> done{false};
        std::vector<std::thread> matchers;
        for (int t = 0; t < 4; ++t) {
            matchers.emplace_back([&] {
                for (int i; (i = next++) < base + kNodes;) {
                    auto request = MatchRequest("m", 1, 17);
                    request.block_hashes = Packed(i, 1);
                    request.touch = true;
                    const auto response = service->SnapshotMatch(request);
                    if (response.m_tokens == 0) continue;
                    ++round_hits;
                    std::shared_lock<std::shared_mutex> lock(
                        MasterServiceTestPeer::SnapshotMutex(*service));
                    lost += !MasterServiceTestPeer::SnapshotResumePoint(
                        *service, response.snapshot_id);
                }
            });
        }
        std::thread evictor([&] {
            while (!done) Evict(*service);
        });
        for (auto& matcher : matchers) matcher.join();
        done = true;
        evictor.join();
        EXPECT_EQ(lost, 0) << "round " << round;
        hits += round_hits;
        misses += kNodes - round_hits;
        // Only the leased hits are left.
        std::shared_lock<std::shared_mutex> lock(
            MasterServiceTestPeer::SnapshotMutex(*service));
        EXPECT_LE(MasterServiceTestPeer::SnapshotTableSize(*service).first,
                  static_cast<size_t>(hits));
        // No loss, clear or restore: no hit is gone by the exclusive section.
        EXPECT_EQ(MasterServiceTestPeer::SnapshotMatchResearches(*service), 0u);
    }
    EXPECT_GT(hits, 0);
    EXPECT_GT(misses, 0);  // the eviction did race the matches
    ExpectInvariant(*service);
}

// An engine hit's lease runs a full ttl from the exclusive section, however
// long the match waited for that lock: for the hit it found, and for the
// hit it searched again when the first was evicted meanwhile.
TEST_F(MasterServiceSnapshotTest, EngineMatchLeaseRunsFromTheExclusiveLock) {
    constexpr int64_t kTtlMs = 100;
    const auto steady_ms = [] {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    for (const bool evict_hit : {false, true}) {
        auto service = MakeService(0.95, 1.0 / 16, 16 * kBlock, kTtlMs);
        ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 16, "state")));
        for (const char* key : {"p", "ps", "c", "cs"}) {
            ASSERT_TRUE(Put(*service, key));
        }
        const std::string p = "st/" + H(0), c = "st/" + H(1);
        ASSERT_TRUE(Commit(*service, p, "", {"p"}, {"ps"}, 16));
        ASSERT_TRUE(Commit(*service, c, p, {"c"}, {"cs"}, 32));
        int64_t acquire_ms = 0;
        MasterServiceTestPeer::SetSnapshotMatchGapHook(*service, [&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(2 * kTtlMs));
            if (evict_hit) {
                std::unique_lock lock(
                    MasterServiceTestPeer::SnapshotMutex(*service));
                MasterServiceTestPeer::EvictSnapshotNode(*service, c);
            }
            acquire_ms = steady_ms();
        });
        auto request = MatchRequest("m", 2, 33);
        request.touch = true;
        const auto response = service->SnapshotMatch(request);
        ASSERT_EQ(response.snapshot_id, evict_hit ? p : c);
        std::shared_lock<std::shared_mutex> lock(
            MasterServiceTestPeer::SnapshotMutex(*service));
        EXPECT_GE(MasterServiceTestPeer::SnapshotLeaseUntilMs(
                      *service, response.snapshot_id),
                  acquire_ms + kTtlMs)
            << "evict_hit " << evict_hit;
        EXPECT_EQ(MasterServiceTestPeer::SnapshotMatchResearches(*service),
                  evict_hit ? 1u : 0u);
    }
}

// The victim-order vector of vLLM's
// test_shared_prefix_state_is_touched_by_every_session: a use (engine match,
// commit) touches the node's whole chain, so a system prompt state that
// sessions pass through outlives older sessions' snapshots. Deferred touches
// keep that order; with --snapshot_state_touch=node (the default) the system
// prompt state is as old as its last own hit.
TEST_F(MasterServiceSnapshotTest, UseTouchesTheChain) {
    const std::string by_default =
        gflags::GetCommandLineFlagInfoOrDie("snapshot_state_touch")
            .default_value;
    for (const auto& [touch, expected] :
         std::vector<std::pair<std::string, std::vector<std::string>>>{
             {by_default, {"s", "a1", "a2", "b1", "b2", "c1", "c2"}},
             {"chain", {"a1", "a2", "b1", "b2", "s", "c1", "c2"}},
             {"deferred", {"a1", "a2", "b1", "b2", "s", "c1", "c2"}},
             {"node", {"s", "a1", "a2", "b1", "b2", "c1", "c2"}}}) {
        FLAGS_snapshot_state_touch = touch;
        auto service = MakeService();
        ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 16, "state")));
        const std::string s = "st/" + H(1);
        for (const char* key : {"eng@k", "eng@s"}) {
            ASSERT_TRUE(Put(*service, key));
        }
        ASSERT_TRUE(Commit(*service, s, "", {"eng@k"}, {"eng@s"}, 32));
        std::map<std::string, std::string> labels{{s, "s"}};
        for (int turn = 1; turn <= 2; ++turn) {
            for (const auto& [name, base] :
                 std::vector<std::pair<std::string, int>>{
                     {"a", 100}, {"b", 200}, {"c", 300}}) {
                // Block hashes 0, 1 (system prompt), then the session's own.
                auto request = MatchRequest("m", 2, 16 * (turn + 2) + 1);
                request.block_hashes += Packed(base, turn);
                request.touch = true;
                const std::string parent =
                    turn == 1 ? s : "st/" + H(base + turn - 2);
                ASSERT_EQ(service->SnapshotMatch(request).snapshot_id, parent);
                const std::string id = "st/" + H(base + turn - 1);
                const std::string k = "eng@k" + id, st = "eng@s" + id;
                ASSERT_TRUE(Put(*service, k));
                ASSERT_TRUE(Put(*service, st));
                ASSERT_TRUE(
                    Commit(*service, id, parent, {k}, {st}, 16 * (turn + 2)));
                labels[id] = name + std::to_string(turn);
            }
        }
        std::vector<std::string> order;
        auto stateful = Nodes(*service);
        while (!stateful.empty()) {
            Evict(*service);
            const auto now = Nodes(*service);
            std::vector<std::string> step;
            for (const auto& [id, has_state] : stateful) {
                auto it = now.find(id);
                if (has_state && (it == now.end() || !it->second)) {
                    step.push_back(labels[id]);
                }
            }
            ASSERT_FALSE(step.empty());
            std::sort(step.begin(), step.end());
            order.insert(order.end(), step.begin(), step.end());
            stateful = now;
        }
        EXPECT_EQ(order, expected) << touch;
    }
}

// Which engine matches take the exclusive lock, by --snapshot_state_touch:
// a match that ends while another thread holds the lock shared did not.
// A deferred touch is applied before the next victim is chosen.
TEST_F(MasterServiceSnapshotTest, StateTouchDecidesTheEngineMatchLock) {
    for (const std::string touch : {"chain", "deferred", "node"}) {
        FLAGS_snapshot_state_touch = touch;
        auto service = MakeService();
        ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 16, "state")));
        ASSERT_TRUE(
            service->SnapshotRegister(Spec("m", "kv", 16, "kv_prefix")));
        for (const char* key : {"p", "ps", "c", "cs", "q", "qs", "x"}) {
            ASSERT_TRUE(Put(*service, key));
        }
        // p -> c (state) -> x (kv_prefix), then q (a newer root).
        const std::string p = "st/" + H(0), c = "st/" + H(1), q = "t/q";
        const std::string x = "kv/" + H(2);
        ASSERT_TRUE(Commit(*service, p, "", {"p"}, {"ps"}, 16));
        ASSERT_TRUE(Commit(*service, c, p, {"c"}, {"cs"}, 32));
        ASSERT_TRUE(Commit(*service, x, c, {"x"}, {}, 48));
        ASSERT_TRUE(Commit(*service, q, "", {"q"}, {"qs"}));
        auto shared_only = [&](SnapshotMatchRequest request) {
            request.touch = true;
            std::shared_lock<std::shared_mutex> lock(
                MasterServiceTestPeer::SnapshotMutex(*service));
            auto match = std::async(std::launch::async, [&] {
                return service->SnapshotMatch(request);
            });
            const bool done = match.wait_for(std::chrono::milliseconds(200)) ==
                              std::future_status::ready;
            lock.unlock();
            EXPECT_GT(match.get().m_tokens, 0u) << touch;
            return done;
        };
        EXPECT_EQ(shared_only(MatchRequest("m", 2, 33)), touch == "deferred")
            << touch;
        EXPECT_EQ(shared_only(MatchRequest("m", 3, 49)), touch != "chain")
            << touch;
        // The matches made p newer than q (node: c alone): q goes first,
        // so the deferred touches were applied before the victim was
        // chosen.
        Evict(*service);
        const auto nodes = Nodes(*service);
        EXPECT_EQ(nodes.at(p), touch != "node") << touch;
        EXPECT_EQ(nodes.count(q), touch == "node" ? 1u : 0u) << touch;
    }
}

// With --snapshot_state_touch=chain, an engine match of a kv_prefix hit takes
// the shared lock only (it ends while another thread holds the lock shared)
// and still orders the chain as a whole-chain touch does; one with state
// above the hit takes the exclusive lock to move that state.
TEST_F(MasterServiceSnapshotTest, KvPrefixEngineMatchTakesTheSharedLockOnly) {
    FLAGS_snapshot_state_touch = "chain";
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "kv", 16, "kv_prefix")));
    for (const char* key : {"p", "a", "b", "s0", "ss", "c"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    const std::string p = "kv/" + H(0), a = "kv/" + H(1), b = "kv/" + H(101);
    ASSERT_TRUE(Commit(*service, p, "", {"p"}, {}, 16));
    ASSERT_TRUE(Commit(*service, a, p, {"a"}, {}, 32));
    ASSERT_TRUE(Commit(*service, b, p, {"b"}, {}, 32));  // a: oldest leaf
    // read_deadline ranks uses within one ms alike: match a ms later.
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    auto match_holding_shared = [&](SnapshotMatchRequest request,
                                    std::chrono::milliseconds wait) {
        request.touch = true;
        std::shared_lock<std::shared_mutex> lock(
            MasterServiceTestPeer::SnapshotMutex(*service));
        auto match = std::async(std::launch::async, [&] {
            return service->SnapshotMatch(request);
        });
        const bool done = match.wait_for(wait) == std::future_status::ready;
        lock.unlock();
        return std::pair{done, match.get().snapshot_id};
    };
    EXPECT_EQ(match_holding_shared(MatchRequest("m", 2, 33),
                                   std::chrono::seconds(30)),
              std::pair(true, a));
    Evict(*service);  // b, now the oldest leaf
    EXPECT_EQ(Nodes(*service),
              (std::map<std::string, bool>{{p, true}, {a, true}}));
    Evict(*service);
    Evict(*service);
    EXPECT_TRUE(Nodes(*service).empty());

    const std::string c = "kv/" + H(201);
    ASSERT_TRUE(Commit(*service, "t/s", "", {"s0"}, {"ss"}, 16));
    ASSERT_TRUE(Commit(*service, c, "t/s", {"c"}, {}, 32, {"kv/" + H(200)}));
    auto request = MatchRequest("m", 2, 33);
    request.block_hashes = Packed(200, 2);
    EXPECT_EQ(match_holding_shared(request, std::chrono::milliseconds(200)),
              std::pair(false, c));
}

TEST_F(MasterServiceSnapshotTest, PutFailureEvictsOneRoundNotTheTable) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    // Uncommitted puts (skipped by object eviction) and snapshot-referenced
    // objects until a put fails: only the snapshot LRU can free anything.
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(Put(*service, "eng@p" + std::to_string(i)));
    }
    int committed = 0;
    for (; committed < 32; ++committed) {
        const std::string key = "k" + std::to_string(committed);
        if (!Put(*service, key)) break;
        ASSERT_TRUE(
            Commit(*service, "t/n" + std::to_string(committed), "", {key}));
    }
    ASSERT_GT(committed, 8);
    ASSERT_LT(committed, 32);
    EXPECT_TRUE(WaitFor(
        [&] { return static_cast<int>(Nodes(*service).size()) < committed; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    // About eviction_ratio (1 MiB of 16) plus the excess over the target.
    EXPECT_GE(static_cast<int>(Nodes(*service).size()), committed - 3);
}

// A put that fails while a round runs may not be answered by it: snapshot
// eviction answering the round's pressure keeps the signal for the next
// round, and clears it once no failure is new.
TEST_F(MasterServiceSnapshotTest, PutFailureDuringARoundKeepsTheSignal) {
    auto service = MakeService();
    MasterServiceTestPeer::EvictionRunning(*service).store(false);
    MasterServiceTestPeer::EvictionThread(*service).join();
    int committed = 0;
    for (; committed < 32; ++committed) {
        const std::string key = "k" + std::to_string(committed);
        if (!Put(*service, key)) break;
        ASSERT_TRUE(
            Commit(*service, "t/n" + std::to_string(committed), "", {key}));
    }
    ASSERT_LT(committed, 32);
    ASSERT_TRUE(MasterServiceTestPeer::NeedMemEviction(*service).load());
    // The eviction thread's rounds by allocation pressure; a put fails as
    // the first one starts.
    std::mutex mutex;
    std::vector<bool> pressure;
    bool late_put = true;
    MasterServiceTestPeer::SetSnapshotEvictRoundHook(
        *service, [&](bool allocation_pressure) {
            std::lock_guard<std::mutex> lock(mutex);
            if (pressure.empty()) late_put = Put(*service, "late");
            pressure.push_back(allocation_pressure);
        });
    MasterServiceTestPeer::StartEvictionThread(*service);
    EXPECT_TRUE(WaitFor([&] {
        std::lock_guard<std::mutex> lock(mutex);
        return pressure.size() >= 2 && !pressure.back();
    }));
    MasterServiceTestPeer::EvictionRunning(*service).store(false);
    MasterServiceTestPeer::EvictionThread(*service).join();
    EXPECT_FALSE(late_put);
    ASSERT_GE(pressure.size(), 2u);
    EXPECT_TRUE(pressure[0]);
    EXPECT_TRUE(pressure[1]);
    EXPECT_FALSE(pressure.back());
}

TEST_F(MasterServiceSnapshotTest, UnremovableReleasesAreNotEvictedAgain) {
    // Leased objects (or, after a promotion, replicas awaiting their
    // segment) stay after the snapshot releases them: usage does not drop
    // until ordinary eviction can take them, and later rounds must not
    // evict more nodes for the same excess.
    auto service = MakeService(/*high_watermark=*/0.5, /*eviction_ratio=*/0.1,
                               16 * kBlock, /*lease_ttl_ms=*/5000);
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    constexpr int kNodes = 12;
    for (int i = 0; i < kNodes; ++i) {
        const std::string key = "eng@" + std::to_string(i);
        ASSERT_TRUE(Put(*service, key));  // pending: kept from eviction
        ASSERT_TRUE(
            service->ExistKey(key, TenantId::Default()).value_or(false));
    }
    for (int i = 0; i < kNodes; ++i) {
        ASSERT_TRUE(Commit(*service, "t/n" + std::to_string(i), "",
                           {"eng@" + std::to_string(i)}));
    }
    // 12 of 16 MiB against a 0.4 target: about 6 nodes, then nothing until
    // the leases expire.
    EXPECT_TRUE(WaitFor([&] { return Nodes(*service).size() < kNodes; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    EXPECT_GE(Nodes(*service).size(), 4u);
    ExpectInvariant(*service);
}

// A chunk whose hold ends before its victim's KV is freed leaves that KV
// to the next chunk, which counts it before it takes another victim.
TEST_F(MasterServiceSnapshotTest, EvictionCountsKvFreedByTheNextChunk) {
    FLAGS_snapshot_evict_hold_us = 0;  // a chunk is one step
    auto service = MakeService(0.95, 0.5, 32 * kBlock);
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(CommitHybrid(*service, "t/n" + std::to_string(i), ""));
    }
    EXPECT_EQ(EvictBytes(*service, 3 * kBlock), 3 * kBlock);
    EXPECT_EQ(Nodes(*service).size(), 3u);
}

// A chunk takes the victims the bytes per victim so far say the rest
// needs, not one more.
TEST_F(MasterServiceSnapshotTest, EvictionChunkTakesTheVictimsItNeeds) {
    FLAGS_snapshot_evict_hold_us = 10'000'000;  // chunks end by their size
    auto service = MakeService(0.95, 0.5, 32 * kBlock);
    for (int i = 0; i < 5; ++i) {
        ASSERT_TRUE(CommitHybrid(*service, "t/n" + std::to_string(i), ""));
    }
    EXPECT_EQ(EvictBytes(*service, 9 * kBlock), 9 * kBlock);
    EXPECT_EQ(Nodes(*service).size(), 2u);
}

// A use touches the chain, its root oldest: a chain's interior states go
// first, alone, and its leaf then frees the KV of the whole chain.
TEST_F(MasterServiceSnapshotTest, EvictionOfAChainsLeafFreesTheChainsKv) {
    FLAGS_snapshot_evict_hold_us = 10'000'000;
    auto service = MakeService(0.95, 0.5, 32 * kBlock);
    for (const std::string chain : {"t/a", "t/b"}) {
        for (int i = 0; i < 3; ++i) {
            ASSERT_TRUE(
                CommitHybrid(*service, chain + std::to_string(i),
                             i == 0 ? "" : chain + std::to_string(i - 1)));
        }
    }
    // a0 and a1: their states, a state per victim.
    EXPECT_EQ(EvictBytes(*service, 3 * kBlock / 2), 2 * kBlock);
    EXPECT_EQ(Nodes(*service).size(), 6u);
    // a2: its state and the chain's KV.
    EXPECT_EQ(EvictBytes(*service, kBlock), 7 * kBlock);
    EXPECT_EQ(Nodes(*service).size(), 3u);
    // b0 and b1, not the leaf b2 too.
    EXPECT_EQ(EvictBytes(*service, 2 * kBlock), 2 * kBlock);
    EXPECT_EQ(Nodes(*service),
              (std::map<std::string, bool>{
                  {"t/b0", false}, {"t/b1", false}, {"t/b2", true}}));
}

TEST_F(MasterServiceSnapshotTest, MatchDoesNotWaitForEvictionReleases) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    for (const char* key : {"k1", "s1", "k2"}) ASSERT_TRUE(Put(*service, key));
    ASSERT_TRUE(Commit(*service, "st/" + H(1), "", {"k1"}, {"s1"}, 32));
    ASSERT_TRUE(Commit(*service, "t/x", "", {"k2"}));
    // Object releases need the metadata locks: hold them.
    std::unique_lock state(MasterServiceTestPeer::MasterStateMutex(*service));
    std::thread evict([&] { Evict(*service); });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    auto match = std::async(std::launch::async, [&] {
        return service->SnapshotMatch(MatchRequest("m", 2, 65));
    });
    const bool answered =
        match.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    state.unlock();
    evict.join();
    EXPECT_TRUE(answered);
    EXPECT_EQ(match.get().error, 0);
    EXPECT_EQ(Nodes(*service).size(), 1u);
    ExpectInvariant(*service);
}

TEST_F(MasterServiceSnapshotTest, PendingPutsSurviveObjectEvictionUntilCommit) {
    FLAGS_snapshot_pending_timeout_ms = 2000;
    auto service = MakeService(/*high_watermark=*/0.5, /*eviction_ratio=*/0.1);
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    std::vector<std::string> keys;
    for (int i = 0; i < 10; ++i) keys.push_back("eng@" + std::to_string(i));
    for (const auto& key : keys) ASSERT_TRUE(Put(*service, key));
    // 10 of 16 MiB, past the 50% watermark: object eviction skips them.
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    for (const auto& key : keys) EXPECT_TRUE(Exists(*service, key)) << key;
    // Objects outside the key prefixes evict as before.
    ASSERT_TRUE(Put(*service, "other"));
    EXPECT_TRUE(WaitFor([&] { return !Exists(*service, "other"); }));

    // A failed commit leaves its keys pending for the retry.
    auto with_missing = keys;
    with_missing.push_back("eng@missing");
    EXPECT_EQ(Commit(*service, "t/n", "", with_missing).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    for (const auto& key : keys) EXPECT_TRUE(Exists(*service, key)) << key;

    // Committed, the snapshot LRU reclaims the space.
    ASSERT_TRUE(Commit(*service, "t/n", "", keys));
    EXPECT_TRUE(WaitFor([&] { return Nodes(*service).empty(); }));

    // Never committed: ordinary objects once the timeout passes.
    for (const auto& key : keys) ASSERT_TRUE(Put(*service, key));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    EXPECT_TRUE(Exists(*service, keys[0]));
    EXPECT_TRUE(WaitFor([&] {
        return MasterServiceTestPeer::SegmentManager(*service)
                   .GetMemoryUsage()
                   .used_ratio() <= 0.5;
    }));
}

TEST_F(MasterServiceSnapshotTest, RegisterIsIdempotentAndRejectsConflicts) {
    auto service = MakeService();
    ASSERT_EQ(service->SnapshotRegister(Spec("m", "st", 32, "state")), true);
    EXPECT_EQ(service->SnapshotRegister(Spec("m", "st", 32, "state")), false);
    EXPECT_EQ(service->SnapshotRegister(Spec("m", "st", 64, "state")).error(),
              ErrorCode::SNAPSHOT_REGISTRY_CONFLICT);
    auto other_hash = Spec("m", "st2", 32, "state");
    other_hash.hash_algo = "sha256";
    EXPECT_EQ(service->SnapshotRegister(other_hash).error(),
              ErrorCode::SNAPSHOT_REGISTRY_CONFLICT);
    EXPECT_EQ(service->SnapshotRegister(Spec("m", "st3", 24, "state")).error(),
              ErrorCode::INVALID_PARAMS);  // not a multiple of the block
    // The stored spec must fit one OpLog entry.
    EXPECT_EQ(
        service
            ->SnapshotRegister(Spec("m", std::string(5000, 'n'), 32, "state"))
            .error(),
        ErrorCode::INVALID_PARAMS);
    auto long_prefix = Spec("m", "st", 32, "state");
    long_prefix.key_prefixes = {std::string(5000, 'p')};
    EXPECT_EQ(service->SnapshotRegister(long_prefix).error(),
              ErrorCode::INVALID_PARAMS);
    // An id's namespace ends at its first '/'.
    EXPECT_EQ(service->SnapshotRegister(Spec("m", "st/x", 32, "state")).error(),
              ErrorCode::INVALID_PARAMS);
    // A namespace names one key layout, under any model key.
    auto same_keys = Spec("st", "st", 32, "state");
    same_keys.key_prefixes = {"eng@", "eng@"};
    EXPECT_EQ(service->SnapshotRegister(same_keys), true);
    for (const char* model : {"m", "st", "m2"}) {
        auto other_keys = Spec(model, "st", 32, "state");
        other_keys.key_prefixes = {"eng@", "other-layout@"};
        EXPECT_EQ(service->SnapshotRegister(other_keys).error(),
                  ErrorCode::SNAPSHOT_REGISTRY_CONFLICT)
            << model;
    }
}

// An engine's cache reset: remove_all keeps referenced objects, so the
// engine first drops its namespace's snapshots, descendants in other
// namespaces included; other namespaces keep theirs.
TEST_F(MasterServiceSnapshotTest, ClearDropsTheNamespacesSnapshots) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    for (const char* key : {"eng@k1", "eng@s1", "eng@k2", "eng@s2", "a", "c"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    const std::string n1 = "st/" + H(1), n2 = "st/" + H(3);
    ASSERT_TRUE(Commit(*service, n1, "", {"eng@k1"}, {"eng@s1"}, 32));
    ASSERT_TRUE(Commit(*service, n2, n1, {"eng@k2"}, {"eng@s2"}, 64));
    ASSERT_TRUE(Commit(*service, "t/c", n1, {"c"}));
    ASSERT_TRUE(Commit(*service, "t/n", "", {"a"}));
    EXPECT_EQ(service->Remove("eng@k1", TenantId::Default(), true).error(),
              ErrorCode::OBJECT_HAS_LEASE);
    EXPECT_EQ(service->SnapshotMatch(MatchRequest("m", 4, 65)).m_tokens, 64u);

    EXPECT_EQ(service->SnapshotClear("st", TenantId::Default()), 3u);
    EXPECT_EQ(Nodes(*service), (std::map<std::string, bool>{{"t/n", true}}));
    EXPECT_EQ(service->SnapshotMatch(MatchRequest("m", 4, 65)).m_tokens, 0u);
    for (const char* key : {"eng@k1", "eng@s1", "eng@k2", "eng@s2", "c"}) {
        EXPECT_FALSE(Exists(*service, key)) << key;
    }
    EXPECT_EQ(service->SnapshotClear("st", TenantId::Default()), 0u);
    EXPECT_EQ(service->SnapshotClear("", TenantId::Default()).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(service->SnapshotClear("st/x", TenantId::Default()).error(),
              ErrorCode::INVALID_PARAMS);
    ExpectInvariant(*service);
}

TEST_F(MasterServiceSnapshotTest, MatchErrorsAreExplicit) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    auto request = MatchRequest("unknown", 4, 65);
    EXPECT_EQ(service->SnapshotMatch(request).error,
              toInt(ErrorCode::SNAPSHOT_MODEL_NOT_REGISTERED));
    request = MatchRequest("m", 4, 65);
    request.hash_algo = "sha256";
    EXPECT_EQ(service->SnapshotMatch(request).error,
              toInt(ErrorCode::SNAPSHOT_HASH_MISMATCH));
    request = MatchRequest("m", 4, 65);
    request.block_hashes.pop_back();  // not a multiple of 32 bytes
    EXPECT_EQ(service->SnapshotMatch(request).error,
              toInt(ErrorCode::INVALID_PARAMS));
    request.block_hashes = Packed(0, SnapshotTable::kMaxMatchHashes + 1);
    EXPECT_EQ(service->SnapshotMatch(request).error,
              toInt(ErrorCode::INVALID_PARAMS));
}

TEST_F(MasterServiceSnapshotTest, MatchStateFindsDeepestNodeWithState) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    for (const char* key : {"k1", "s1", "k2", "s2", "k3", "s3"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    // Positions 32, 64, 96 end at blocks 1, 3, 5.
    ASSERT_TRUE(Commit(*service, "st/" + H(1), "", {"k1"}, {"s1"}, 32));
    ASSERT_TRUE(
        Commit(*service, "st/" + H(3), "st/" + H(1), {"k2"}, {"s2"}, 64));
    ASSERT_TRUE(
        Commit(*service, "st/" + H(5), "st/" + H(3), {"k3"}, {"s3"}, 96));
    auto response = service->SnapshotMatch(MatchRequest("m", 8, 129));
    EXPECT_EQ(response.error, 0);
    EXPECT_EQ(response.m_tokens, 96u);
    EXPECT_EQ(response.snapshot_id, "st/" + H(5));
    EXPECT_EQ(response.ns, "st");
    // The last token is always recomputed.
    EXPECT_EQ(service->SnapshotMatch(MatchRequest("m", 8, 96)).m_tokens, 64u);

    // Touch the root; then the interior node at 64 loses its state.
    ASSERT_TRUE(Commit(*service, "st/" + H(1), "", {}));
    Evict(*service);
    EXPECT_EQ(service->SnapshotMatch(MatchRequest("m", 8, 80)).m_tokens, 32u);
    EXPECT_EQ(service->SnapshotMatch(MatchRequest("m", 8, 129)).m_tokens, 96u);
}

TEST_F(MasterServiceSnapshotTest, MatchKvPrefixResolvesAliases) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "kv", 16, "kv_prefix")));
    for (const char* key : {"a", "b"}) ASSERT_TRUE(Put(*service, key));
    // A kv_prefix node resumes on its KV alone: no state keys.
    EXPECT_EQ(Commit(*service, "kv/" + H(3), "", {"a"}, {"b"}, 64).error(),
              ErrorCode::INVALID_PARAMS);
    // A node at 64 covering 16, 32, 48, and a child named by an alias parent.
    ASSERT_TRUE(Commit(*service, "kv/" + H(3), "", {"a"}, {}, 64,
                       {"kv/" + H(0), "kv/" + H(1), "kv/" + H(2)}));
    ASSERT_TRUE(Commit(*service, "kv/" + H(5), "kv/" + H(2), {"b"}, {}, 96,
                       {"kv/" + H(4)}));
    EXPECT_EQ(service->SnapshotMatch(MatchRequest("m", 8, 129)).m_tokens, 96u);
    auto response = service->SnapshotMatch(MatchRequest("m", 8, 40));
    EXPECT_EQ(response.m_tokens, 32u);
    EXPECT_EQ(response.snapshot_id, "kv/" + H(1));
    auto request = MatchRequest("m", 8, 129);
    request.block_hashes = Packed(100, 8);
    EXPECT_EQ(service->SnapshotMatch(request).m_tokens, 0u);  // other prefix
}

TEST_F(MasterServiceSnapshotTest, KvPrefixEvictionTrimsLeavesOneUnitAtATime) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "kv", 16, "kv_prefix")));
    for (const char* key : {"p", "a1", "a2", "b1"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    auto unit = [&](int last, const std::string& parent,
                    const std::string& key) {
        std::vector<std::string> aliases;
        for (int i = last - 3; i < last; ++i) aliases.push_back("kv/" + H(i));
        return Commit(*service, "kv/" + H(last), parent, {key}, {},
                      16 * (last % 100 + 1), aliases);
    };
    // Shared prefix p, session a's tail a1 -> a2, then session b's b1.
    ASSERT_TRUE(unit(3, "", "p"));
    ASSERT_TRUE(unit(7, "kv/" + H(3), "a1"));
    ASSERT_TRUE(unit(11, "kv/" + H(7), "a2"));
    // read_deadline ranks uses within one ms alike: b1 a ms later.
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    ASSERT_TRUE(unit(107, "kv/" + H(3), "b1"));
    auto a_tokens = [&] {
        return service->SnapshotMatch(MatchRequest("m", 12, 1000)).m_tokens;
    };
    ASSERT_EQ(a_tokens(), 192u);

    // a's unused tail goes first, a unit per victim; each parent stays.
    Evict(*service);
    EXPECT_EQ(a_tokens(), 128u);
    Evict(*service);
    EXPECT_EQ(a_tokens(), 64u);
    EXPECT_EQ(Nodes(*service),
              (std::map<std::string, bool>{{"kv/" + H(3), true},
                                           {"kv/" + H(107), true}}));
    // p is interior while b1 lives, then the last leaf.
    Evict(*service);
    EXPECT_EQ(Nodes(*service).count("kv/" + H(3)), 1u);
    EXPECT_EQ(a_tokens(), 64u);
    Evict(*service);
    EXPECT_TRUE(Nodes(*service).empty());
    EXPECT_FALSE(Exists(*service, "p"));
}

TEST_F(MasterServiceSnapshotTest, KvPrefixLeafFreesItsStateLessParent) {
    // A kv_prefix leaf under a `state` namespace node: freeing the leaf
    // frees the parent once it has lost its state.
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "kv", 16, "kv_prefix")));
    for (const char* key : {"k0", "s0", "k1"}) ASSERT_TRUE(Put(*service, key));
    ASSERT_TRUE(Commit(*service, "t/n0", "", {"k0"}, {"s0"}, 16));
    ASSERT_TRUE(Commit(*service, "kv/" + H(1), "t/n0", {"k1"}, {}, 32));
    Evict(*service);  // n0 is interior: only its state goes
    EXPECT_EQ(Nodes(*service), (std::map<std::string, bool>{
                                   {"t/n0", false}, {"kv/" + H(1), true}}));
    Evict(*service);
    EXPECT_TRUE(Nodes(*service).empty());
    for (const char* key : {"k0", "k1"}) {
        EXPECT_FALSE(Exists(*service, key)) << key;
    }
}

TEST_F(MasterServiceSnapshotTest, BatchCommitStopsBelowAFailure) {
    auto service = MakeService();
    for (const char* key : {"u0", "u1", "u3"}) ASSERT_TRUE(Put(*service, key));
    std::vector<SnapshotCommitRequest> chain;
    for (int i = 0; i < 4; ++i) {
        chain.push_back({.id = "t/n" + std::to_string(i),
                         .parent = i == 0 ? "" : "t/n" + std::to_string(i - 1),
                         .keys = {"u" + std::to_string(i)}});
    }
    EXPECT_EQ(service->SnapshotCommitBatch(chain, TenantId::Default()),
              (std::vector<ErrorCode>{ErrorCode::OK, ErrorCode::OK,
                                      ErrorCode::OBJECT_NOT_FOUND,
                                      ErrorCode::SNAPSHOT_PARENT_NOT_FOUND}));
    EXPECT_EQ(Nodes(*service),
              (std::map<std::string, bool>{{"t/n0", true}, {"t/n1", true}}));
    EXPECT_TRUE(service->Remove("u3", TenantId::Default()).has_value());
    ExpectInvariant(*service);
}

TEST_F(MasterServiceSnapshotTest, HintWalksThroughTombstones) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    for (const char* key : {"k1", "s1", "k2", "s2", "k3", "s3", "k4", "s4"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    const std::string c1 = "st/" + H(1), c2 = "st/" + H(3), c3 = "st/" + H(5);
    ASSERT_TRUE(Commit(*service, c1, "", {"k1"}, {"s1"}, 32));
    ASSERT_TRUE(Commit(*service, c2, c1, {"k2"}, {"s2"}, 64));
    ASSERT_TRUE(Commit(*service, c3, c2, {"k3"}, {"s3"}, 96));

    // Only the hashes from the hint's block on (5..7) are sent.
    auto request = MatchRequest("m", 8, 129);
    request.block_hashes = Packed(5, 3);
    request.hash_offset = 5;
    request.hint_position = 96;
    auto response = service->SnapshotMatch(request);
    EXPECT_EQ(response.m_tokens, 96u);
    EXPECT_EQ(response.snapshot_id, c3);
    EXPECT_EQ(response.hint_used, "resolved");

    // Prompt edited before the hint: the hint misses, as with no hint.
    auto edited = MatchRequest("m", 8, 129);
    edited.block_hashes = Packed(0, 4) + Packed(104, 4);
    const auto plain = service->SnapshotMatch(edited);
    edited.hint_position = 96;
    response = service->SnapshotMatch(edited);
    EXPECT_EQ(response.hint_used, "fallback");
    EXPECT_EQ(response.m_tokens, 64u);
    EXPECT_EQ(response.m_tokens, plain.m_tokens);
    EXPECT_EQ(response.snapshot_id, plain.snapshot_id);

    // Not a multiple of the granularity, or its hash not sent: ignored.
    for (uint64_t position : {80u, 32u}) {
        request.hint_position = position;
        response = service->SnapshotMatch(request);
        EXPECT_EQ(response.hint_used, "fallback") << position;
        EXPECT_EQ(response.m_tokens, 96u) << position;  // found without it
    }

    ASSERT_TRUE(Commit(*service, c1, "", {}));  // touch
    Evict(*service);                            // c2 -> KV only
    Evict(*service);  // c3 freed, c2 with it: tombstones c3 -> c2 -> c1
    ASSERT_EQ(Nodes(*service).size(), 1u);
    // The walk ends only at an id whose hash was sent.
    request.hint_position = 96;
    response = service->SnapshotMatch(request);
    EXPECT_EQ(response.hint_used, "fallback");
    EXPECT_EQ(response.m_tokens, 0u);
    request.block_hashes = Packed(0, 8);
    request.hash_offset = 0;
    response = service->SnapshotMatch(request);
    EXPECT_EQ(response.m_tokens, 32u);
    EXPECT_EQ(response.snapshot_id, c1);
    EXPECT_EQ(response.hint_used, "walked");

    // A candidate deeper than the hint's answer wins.
    ASSERT_TRUE(Commit(*service, "st/" + H(7), c1, {"k4"}, {"s4"}, 128));
    response = service->SnapshotMatch(request);
    EXPECT_EQ(response.m_tokens, 128u);
    EXPECT_EQ(response.hint_used, "deeper");
}

// kv_prefix positions are downward closed, so a hint that misses is an
// upper bound: the search runs below it, not up to the top.
TEST_F(MasterServiceSnapshotTest, KvPrefixMissedHintCapsTheSearch) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "kv", 16, "kv_prefix")));
    for (const char* key : {"a", "b"}) ASSERT_TRUE(Put(*service, key));
    // A node at 64 committed without aliases: 16..48 do not resume, so the
    // hint at 32 misses and 64 is above the cap.
    ASSERT_TRUE(Commit(*service, "kv/" + H(3), "", {"a"}, {}, 64));
    auto request = MatchRequest("m", 8, 129);
    EXPECT_EQ(service->SnapshotMatch(request).m_tokens, 64u);
    request.hint_position = 32;
    auto response = service->SnapshotMatch(request);
    EXPECT_EQ(response.hint_used, "fallback");
    EXPECT_EQ(response.m_tokens, 0u);

    // A hint naming a node of unknown position (0) is not a miss.
    ASSERT_TRUE(
        Commit(*service, "kv/" + H(101), "", {"b"}, {}, 0, {"kv/" + H(100)}));
    request.block_hashes = Packed(100, 8);
    response = service->SnapshotMatch(request);
    EXPECT_EQ(response.hint_used, "fallback");
    EXPECT_EQ(response.m_tokens, 32u);
}

// A missed kv_prefix hint walks back to P, then searches (P, hint): nodes
// committed there since are found. A broken chain searches (0, hint).
TEST_F(MasterServiceSnapshotTest, KvPrefixMissedHintSearchesBelowIt) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "kv", 16, "kv_prefix")));
    for (const char* key : {"a", "b", "c", "d"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    ASSERT_TRUE(
        Commit(*service, "kv/" + H(1), "", {"a"}, {}, 32, {"kv/" + H(0)}));
    ASSERT_TRUE(Commit(*service, "kv/" + H(3), "kv/" + H(1), {"b"}, {}, 64,
                       {"kv/" + H(2)}));
    ASSERT_TRUE(Commit(*service, "kv/" + H(5), "kv/" + H(3), {"c"}, {}, 96,
                       {"kv/" + H(4)}));
    Evict(*service);  // 96: tombstones 80, 96 -> 64
    Evict(*service);  // 64: tombstones 48, 64 -> 32
    ASSERT_EQ(Nodes(*service).size(), 1u);
    ASSERT_TRUE(Commit(*service, "kv/" + H(2), "kv/" + H(1), {"d"}, {}, 48));

    auto request = MatchRequest("m", 8, 129);
    request.hint_position = 96;
    auto response = service->SnapshotMatch(request);
    EXPECT_EQ(response.hint_used, "deeper");
    EXPECT_EQ(response.m_tokens, 48u);
    EXPECT_EQ(response.snapshot_id, "kv/" + H(2));

    request.hint_position = 112;  // never committed: no tombstone
    response = service->SnapshotMatch(request);
    EXPECT_EQ(response.hint_used, "fallback");
    EXPECT_EQ(response.m_tokens, 48u);
}

// A child names its parent by an alias; the parent link leads to the alias's
// node, deeper and on another prompt. A walk across it must not answer that
// node's position for this prompt.
TEST_F(MasterServiceSnapshotTest, HintWalkStopsAtAnotherPromptsNode) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "kv", 16, "kv_prefix")));
    for (const char* key : {"a", "b"}) ASSERT_TRUE(Put(*service, key));
    // Prompt A: hashes 0..3. Prompt B: 0, 1, 12..15.
    ASSERT_TRUE(Commit(*service, "kv/" + H(3), "", {"a"}, {}, 64,
                       {"kv/" + H(0), "kv/" + H(1), "kv/" + H(2)}));
    ASSERT_TRUE(Commit(*service, "kv/" + H(14), "kv/" + H(1), {"b"}, {}, 80,
                       {"kv/" + H(12), "kv/" + H(13)}));
    Evict(*service);  // B's leaf: tombstone kv/H(14) -> kv/H(3)
    ASSERT_EQ(Nodes(*service).size(), 1u);

    auto request = MatchRequest("m", 6, 97);
    request.block_hashes = Packed(0, 2) + Packed(12, 4);
    auto response = service->SnapshotMatch(request);
    EXPECT_EQ(response.m_tokens, 32u);
    EXPECT_EQ(response.snapshot_id, "kv/" + H(1));
    request.hint_position = 80;
    response = service->SnapshotMatch(request);
    EXPECT_EQ(response.hint_used, "fallback");
    EXPECT_EQ(response.m_tokens, 32u);
    EXPECT_EQ(response.snapshot_id, "kv/" + H(1));
}

// With hash_offset, positions below the first sent hash are not searched.
// If the hint neither resolves nor leads deeper, the answer may be short and
// the client resends every hash.
TEST_F(MasterServiceSnapshotTest, HashOffsetNeedsTheHint) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "kv", 16, "kv_prefix")));
    for (const char* key : {"a", "b"}) ASSERT_TRUE(Put(*service, key));
    ASSERT_TRUE(
        Commit(*service, "kv/" + H(1), "", {"a"}, {}, 32, {"kv/" + H(0)}));
    ASSERT_TRUE(Commit(*service, "kv/" + H(2), "kv/" + H(1), {"b"}, {}, 48));

    auto request = MatchRequest("m", 8, 129);
    request.block_hashes = Packed(5, 3);
    request.hash_offset = 5;
    request.hint_position = 96;  // never committed: no tombstone
    auto response = service->SnapshotMatch(request);
    EXPECT_EQ(response.hint_used, "fallback");
    EXPECT_EQ(response.m_tokens, 0u);

    request.block_hashes = Packed(0, 8);
    request.hash_offset = 0;
    response = service->SnapshotMatch(request);
    EXPECT_EQ(response.hint_used, "fallback");
    EXPECT_EQ(response.m_tokens, 48u);

    request.block_hashes = Packed(2, 6);
    request.hash_offset = 2;
    request.hint_position = 48;
    response = service->SnapshotMatch(request);
    EXPECT_EQ(response.hint_used, "resolved");
    EXPECT_EQ(response.m_tokens, 48u);
}

TEST_F(MasterServiceSnapshotTest, ConcurrentCommitMatchEvictKeepInvariant) {
    auto service = MakeService(0.95, 0.05);
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 16, "state")));
    std::atomic<bool> stop{false};
    std::atomic<int> commits{0}, match_errors{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (int i = 0; !stop; ++i) {
                std::string parent;
                for (int j = 0; j < 4; ++j) {
                    const int h = t * 1000 + (i % 50) * 4 + j;
                    const std::string k =
                        "k" + std::to_string(h) + "_" + std::to_string(i);
                    if (!Put(*service, k, 64 * 1024) ||
                        !Put(*service, k + "s", 64 * 1024)) {
                        break;
                    }
                    const std::string id = "st/" + H(h);
                    if (!Commit(*service, id, parent, {k}, {k + "s"},
                                16 * (j + 1))) {
                        break;
                    }
                    ++commits;
                    parent = id;
                }
            }
        });
    }
    for (int t = 0; t < 2; ++t) {
        threads.emplace_back([&] {
            while (!stop) {
                match_errors +=
                    service->SnapshotMatch(MatchRequest("m", 4000, 64001))
                        .error != 0;
            }
        });
    }
    threads.emplace_back([&] {
        while (!stop) Evict(*service);
    });
    // At least 2 s of the mix and kCommits commits, however long those take
    // (the deadline only stops a hang): throughput is not under test. Puts
    // wait for eviction rounds here, and TSAN or a loaded host commits up to
    // 50x less than Release.
    constexpr int kCommits = 200;
    const auto start = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::steady_clock::now() - start; };
    while (elapsed() < std::chrono::seconds(2) ||
           (commits < kCommits && elapsed() < std::chrono::seconds(120))) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    stop = true;
    for (auto& thread : threads) thread.join();
    EXPECT_GE(commits, kCommits);
    EXPECT_EQ(match_errors, 0);
    ExpectInvariant(*service);
}

TEST_F(MasterServiceSnapshotTest, EvictionChunksDoNotBlockMatches) {
    FLAGS_snapshot_evict_hold_us = 200;
    auto service = MakeService(0.95, 1.0, 256 * kBlock);
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 16, "state")));
    for (int i = 0; i < 20000; ++i) {
        const std::string key = "s" + std::to_string(i);
        ASSERT_TRUE(Put(*service, key, 4096));
        ASSERT_TRUE(Commit(*service, "t/n" + std::to_string(i), "", {}, {key}));
    }
    std::atomic<bool> done{false};
    std::chrono::steady_clock::duration max_wait{0};
    std::thread matcher([&] {
        while (!done) {
            const auto start = std::chrono::steady_clock::now();
            service->SnapshotMatch(MatchRequest("m", 4, 65));
            max_wait =
                std::max(max_wait, std::chrono::steady_clock::now() - start);
        }
    });
    const auto start = std::chrono::steady_clock::now();
    Evict(*service);  // every node: eviction_ratio 1
    const auto round = std::chrono::steady_clock::now() - start;
    done = true;
    matcher.join();
    EXPECT_TRUE(Nodes(*service).empty());
    if (round < std::chrono::milliseconds(20)) {
        GTEST_SKIP() << "eviction round too short to measure";
    }
    EXPECT_LT(max_wait, round / 4);
}

namespace {

// The HA checkpoint types as they were before the snapshot tree.
struct BaseWeightMetadataSnapshot {
    uint32_t schema_version{1};
    std::vector<WeightRevisionMetadata> metadata;
    std::vector<WeightRevisionLease> leases;
    std::vector<WeightResidencyOperation> operations;
    uint64_t next_lease_id{1};
    uint64_t next_operation_id{1};
};
YLT_REFL(BaseWeightMetadataSnapshot, schema_version, metadata, leases,
         operations, next_lease_id, next_operation_id);

struct BaseStandbySnapshot {
    uint64_t oplog_sequence_id{0};
    std::vector<StandbySegmentInfo> segments;
    std::vector<StandbyObjectEntry> objects;
    struct_pack::compatible<BaseWeightMetadataSnapshot, 1> weight_metadata;
};
YLT_REFL(BaseStandbySnapshot, oplog_sequence_id, segments, objects,
         weight_metadata);

}  // namespace

// The recency rule of whole-chain touches, kept as the reference for
// SnapshotTable's lazy kv_prefix touches: a use ticks every kv_prefix node
// and every node with state on its chain, root first; the victim is the
// unleased node with the oldest tick among nodes with state (`state`) and
// kv_prefix leaves.
class ChainTouchModel {
   public:
    struct Node {
        std::string parent;
        bool kv{false};
        bool has_state{true};
        std::set<std::string> children;
        uint64_t used{0};
        int64_t lease{0};
    };

    void Insert(const std::string& id, const std::string& parent, bool kv) {
        if (!parent.empty()) nodes_.at(parent).children.insert(id);
        nodes_[id] = {.parent = parent, .kv = kv, .used = ++clock_};
    }
    void Touch(const std::string& id) {
        std::vector<std::string> chain;
        for (std::string cur = id; !cur.empty(); cur = nodes_.at(cur).parent) {
            chain.push_back(cur);
        }
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            Node& node = nodes_.at(*it);
            if (node.kv || node.has_state) node.used = ++clock_;
        }
    }
    void AttachState(const std::string& id) {
        nodes_.at(id).has_state = true;
        nodes_.at(id).used = ++clock_;
    }
    void Lease(const std::string& id, int64_t until) {
        nodes_.at(id).lease = std::max(nodes_.at(id).lease, until);
    }
    std::string Victim(int64_t now) const {
        const std::pair<const std::string, Node>* best = nullptr;
        for (const auto& entry : nodes_) {
            const Node& node = entry.second;
            if ((node.kv ? node.children.empty() : node.has_state) &&
                node.lease <= now &&
                (best == nullptr || node.used < best->second.used)) {
                best = &entry;
            }
        }
        return best == nullptr ? "" : best->first;
    }
    void Evict(const std::string& id) {
        Node& node = nodes_.at(id);
        if (node.kv) {
            const std::string parent = node.parent;
            Erase(id);
            if (nodes_.count(parent) && !nodes_.at(parent).kv) Cascade(parent);
        } else {
            node.has_state = false;
            Cascade(id);
        }
    }
    void LoseKv(const std::string& id) {
        const std::string parent = nodes_.at(id).parent;
        FreeSubtree(id);
        Cascade(parent);
    }
    void LoseState(const std::string& id) {
        nodes_.at(id).has_state = false;
        Cascade(id);
    }
    void Clear(const std::string& ns) {
        std::vector<std::string> ids;
        for (const auto& [id, node] : nodes_) {
            if (id.starts_with(ns + "/")) ids.push_back(id);
        }
        for (const auto& id : ids) {
            if (nodes_.count(id) == 0) continue;
            const std::string parent = nodes_.at(id).parent;
            FreeSubtree(id);
            Cascade(parent);
        }
    }
    // Export's LRU order; a restore ticks the nodes in it again.
    std::vector<std::string> Lru() const {
        std::vector<std::pair<uint64_t, std::string>> lru;
        for (const auto& [id, node] : nodes_) {
            if (node.kv || node.has_state) lru.emplace_back(node.used, id);
        }
        std::sort(lru.begin(), lru.end());
        std::vector<std::string> ids;
        for (const auto& [used, id] : lru) ids.push_back(id);
        return ids;
    }
    void Restore() {
        for (auto& [id, node] : nodes_) node.lease = 0;
        for (const auto& id : Lru()) nodes_.at(id).used = ++clock_;
    }
    const std::map<std::string, Node>& Nodes() const { return nodes_; }

   private:
    void Erase(const std::string& id) {
        const std::string parent = nodes_.at(id).parent;
        if (nodes_.count(parent)) nodes_.at(parent).children.erase(id);
        nodes_.erase(id);
    }
    void Cascade(std::string id) {
        while (nodes_.count(id) && !nodes_.at(id).kv &&
               !nodes_.at(id).has_state && nodes_.at(id).children.empty()) {
            std::string parent = nodes_.at(id).parent;
            Erase(id);
            id = std::move(parent);
        }
    }
    void FreeSubtree(const std::string& id) {
        const auto children = nodes_.at(id).children;
        for (const auto& child : children) FreeSubtree(child);
        Erase(id);
    }

    std::map<std::string, Node> nodes_;
    uint64_t clock_{0};
};

// One random op sequence on a SnapshotTable and the reference: commits
// (roots, chains, forks; with `mixed`, parents in the other namespace too),
// re-commits, engine hits (leased or not, touched as SnapshotMatch does),
// eviction, lost objects, clears and export/restore. With `deferred` queue
// slots, hits use TouchDeferred (Touch when it is full; counted in
// `*fallbacks`). Returns the victims; fails on the first difference.
std::vector<std::string> RunChainTouchDiff(uint64_t seed, bool mixed, int ops,
                                           size_t deferred = 0,
                                           size_t* fallbacks = nullptr) {
    RandomEngine rng(seed);
    auto pick = [&](size_t n) { return randomIndex(n, rng); };
    const TenantId& tenant = TenantId::Default();
    SnapshotTable table(1000, deferred);
    for (const auto& [ns, resume] :
         {std::pair{"kv", "kv_prefix"}, std::pair{"st", "state"}}) {
        EXPECT_TRUE(table.Register(Spec("m", ns, 16, resume)));
    }
    ChainTouchModel model;
    std::vector<std::string> victims;
    int next = 0;
    std::string last;
    auto ids = [&](auto pred) {
        std::vector<std::string> out;
        for (const auto& [id, node] : model.Nodes()) {
            if (pred(id, node)) out.push_back(id);
        }
        return out;
    };
    auto resume_points = [&] {
        return ids([](const auto&, const auto& node) {
            return node.kv || node.has_state;
        });
    };
    for (int op = 0, now = 1; op < ops; ++op, ++now) {
        const size_t r = pick(100);
        if (r < 35) {
            const bool kv = pick(2) == 0;
            const std::string ns = kv ? "kv" : "st";
            const auto parents = ids([&](const auto& id, const auto&) {
                return mixed || id.starts_with(ns + "/");
            });
            // Roots, chains (the last commit) and forks.
            std::string parent;
            if (const size_t p = pick(20); !parents.empty() && p >= 3) {
                parent = p < 12 && model.Nodes().count(last) &&
                                 (mixed || last.starts_with(ns + "/"))
                             ? last
                             : parents[pick(parents.size())];
            }
            const std::string id = ns + "/" + std::to_string(next++);
            last = id;
            SnapshotCommitRequest request{
                .id = id, .parent = parent, .keys = {"k" + id}};
            if (!kv) request.state_keys = {"s" + id};
            table.Insert(request, tenant);
            table.Touch(id);
            model.Insert(id, parent, kv);
            model.Touch(id);
        } else if (r < 43) {
            const auto all = ids([](const auto&, const auto&) { return true; });
            if (all.empty()) continue;
            const std::string& id = all[pick(all.size())];
            if (!model.Nodes().at(id).kv && !model.Nodes().at(id).has_state) {
                table.AttachState(id, {"s" + id});
                model.AttachState(id);
            }
            table.Touch(id);
            model.Touch(id);
        } else if (r < 75) {
            const auto hits = resume_points();
            if (hits.empty()) continue;
            const std::string& id = hits[pick(hits.size())];
            if (pick(4) == 0) {
                const int64_t until = now + static_cast<int64_t>(pick(20));
                table.Lease(id, until);
                model.Lease(id, until);
            }
            if (deferred > 0 ? !table.TouchDeferred(id)
                             : !table.TouchShared(id)) {
                table.Touch(id);
                if (fallbacks != nullptr && deferred > 0) ++*fallbacks;
            }
            model.Touch(id);
        } else if (r < 92) {
            for (size_t n = 1 + pick(2); n > 0; --n) {
                const std::string* victim = table.LruVictim(now);
                const std::string expected = model.Victim(now);
                EXPECT_EQ(victim == nullptr ? "" : *victim, expected)
                    << "seed " << seed << " op " << op;
                if ((victim == nullptr ? "" : *victim) != expected) {
                    return victims;
                }
                if (victim == nullptr) break;  // none, or all leased
                victims.push_back(expected);
                SnapshotTable::Effects effects;
                table.EvictState(expected, &effects);
                while (table.FreeSome(64, &effects)) {
                }
                model.Evict(expected);
            }
        } else if (r < 96) {
            const auto all = ids([](const auto&, const auto&) { return true; });
            if (all.empty()) continue;
            const std::string& id = all[pick(all.size())];
            const auto& node = model.Nodes().at(id);
            SnapshotTable::Effects effects;
            if (node.kv || !node.has_state || pick(2) == 0) {
                table.ObjectsLost({tenant.MakeScopedKey("k" + id)}, &effects);
                model.LoseKv(id);
            } else {
                table.ObjectsLost({tenant.MakeScopedKey("s" + id)}, &effects);
                model.LoseState(id);
            }
        } else if (r < 97) {
            const std::string ns = pick(2) == 0 ? "kv" : "st";
            SnapshotTable::Effects effects;
            table.Clear(ns, tenant, &effects);
            model.Clear(ns);
        } else {
            const auto image = table.Export();
            // Without cross-namespace parents the image's order is the
            // reference's too.
            if (!mixed) {
                EXPECT_EQ(image.lru, model.Lru()) << "seed " << seed;
            }
            SnapshotTable::Effects effects;
            table.Import(
                image, [](const TenantId&, const auto&) { return true; },
                &effects);
            model.Restore();
        }
        // Read-only, so deferred touches pile up across ops.
        std::map<std::string, bool> nodes, expected;
        for (const auto& [id, node] : model.Nodes()) {
            expected[id] = node.has_state;
            if (const auto* n = table.Find(id)) nodes[id] = n->has_state;
        }
        EXPECT_EQ(table.Size(), model.Nodes().size()) << "seed " << seed;
        EXPECT_EQ(nodes, expected) << "seed " << seed << " op " << op;
        if (nodes != expected) return victims;
    }
    // Then everything goes, leases expired.
    for (const std::string* victim; (victim = table.LruVictim(INT64_MAX));) {
        const std::string expected = model.Victim(INT64_MAX);
        EXPECT_EQ(*victim, expected) << "seed " << seed << " drain";
        if (*victim != expected) break;
        victims.push_back(expected);
        SnapshotTable::Effects effects;
        table.EvictState(expected, &effects);
        while (table.FreeSome(64, &effects)) {
        }
        model.Evict(expected);
    }
    EXPECT_EQ(table.Size(), model.Nodes().size()) << "seed " << seed;
    return victims;
}

// A kv_prefix use moves only its node's clock and a freed node passes its
// clock to its parent; eviction picks the same victims, in the same order,
// as when every use touched its whole chain.
TEST(SnapshotTableTest, KvPrefixTouchKeepsTheChainTouchVictimOrder) {
    size_t victims = 0;
    for (const bool mixed : {false, true}) {
        for (uint64_t seed = 0; seed < 300; ++seed) {
            victims += RunChainTouchDiff(seed, mixed, 1000).size();
            if (::testing::Test::HasFailure()) return;
        }
    }
    EXPECT_GT(victims, 50000u);
}

// --snapshot_state_touch=deferred: a hit takes its clocks at the use and
// its states move at the next mutation, so the victims, their order and the
// exported LRU order are Touch's; a full queue (1-64 slots here) falls back
// to Touch.
TEST(SnapshotTableTest, DeferredTouchKeepsTheChainTouchVictimOrder) {
    size_t victims = 0, fallbacks = 0;
    for (const bool mixed : {false, true}) {
        for (uint64_t seed = 0; seed < 300; ++seed) {
            victims +=
                RunChainTouchDiff(seed, mixed, 1000, 1 + seed % 64, &fallbacks)
                    .size();
            if (::testing::Test::HasFailure()) return;
        }
    }
    EXPECT_GT(victims, 50000u);
    EXPECT_GT(fallbacks, 1000u);
}

// A drain scans the nodes it started with, each once, then frees what the
// scan found: inserts between its steps (which outpace it here, and rehash
// the table) extend it only by the nodes they put under a node it frees
// before the scan reaches that node; after that MasterService refuses them.
TEST(SnapshotTableTest, LostDrainEndsWithinItsStartBound) {
    SnapshotTable table(0);
    ASSERT_TRUE(table.Register(Spec("m", "st", 32, "state")));
    auto id = [](size_t chain, size_t depth) {
        return "st/c" + std::to_string(chain) + "_" + std::to_string(depth);
    };
    // 50 chains of 10; the third node of every fifth chain lists the lost
    // key.
    for (size_t c = 0; c < 50; ++c) {
        for (size_t d = 0; d < 10; ++d) {
            table.Insert({.id = id(c, d),
                          .parent = d == 0 ? "" : id(c, d - 1),
                          .keys = {d == 2 && c % 5 == 0 ? "lost" : "k"},
                          .state_keys = {"s"}},
                         TenantId::Default());
        }
    }
    const std::unordered_set<std::string> lost{
        TenantId::Default().MakeScopedKey("lost")};
    const size_t start = table.Size();
    // Each node scanned once; each doomed node (80, and those inserted
    // under them) expanded and freed once; each of the 10 found once; the
    // last step.
    size_t bound = start + 2 * 80 + 10 + 1;
    size_t steps = 1, inserted = 0;
    SnapshotTable::Effects effects;
    for (; table.ObjectsLostSome(lost, 1, &effects); ++steps) {
        ASSERT_LE(steps, bound);
        // Four commits a step under old nodes (as roots instead of under a
        // doomed one), and an eviction.
        for (int i = 0; i < 4; ++i) {
            const size_t c = inserted % 50, d = inserted * 7 % 10;
            std::string parent = id(c, d);
            if (table.Find(parent) == nullptr || table.Doomed(parent)) {
                parent.clear();
            } else if (c % 5 == 0 && d >= 2) {
                bound += 2;
            }
            table.Insert({.id = "st/n" + std::to_string(inserted++),
                          .parent = parent,
                          .keys = {"k"},
                          .state_keys = {"s"}},
                         TenantId::Default());
        }
        if (const std::string* victim = table.LruVictim(INT64_MAX)) {
            table.EvictState(std::string(*victim), &effects);
            while (table.FreeSome(64, &effects)) {
            }
        }
    }
    EXPECT_LE(steps, bound);
    EXPECT_GT(table.Size(), 2 * start);  // rehashed meanwhile
    for (size_t c = 0; c < 50; c += 5) {
        for (size_t d = 2; d < 10; ++d) {
            EXPECT_EQ(table.Find(id(c, d)), nullptr);
        }
    }
    for (size_t i = 0; i < inserted; ++i) {
        const std::string node = "st/n" + std::to_string(i);
        const auto* n = table.Find(node);
        EXPECT_TRUE(n == nullptr || !table.Doomed(node)) << node;
    }
}

// Between a drain's scan and its frees, a hint walk skips the nodes the
// scan doomed (or whose ancestor it doomed) and the states it found lost,
// as the search does.
TEST(SnapshotTableTest, HintSkipsNodesTheDrainFoundLost) {
    SnapshotTable table(0);
    ASSERT_TRUE(table.Register(Spec("m", "st", 32, "state")));
    // H(1) -> H(3) (state S) -> H(5) (KV K) -> H(7).
    const std::vector<std::array<std::string, 3>> chain{
        {"st/" + H(1), "k1", "s1"},
        {"st/" + H(3), "k3", "S"},
        {"st/" + H(5), "K", "s5"},
        {"st/" + H(7), "k7", "s7"}};
    for (size_t i = 0; i < chain.size(); ++i) {
        table.Insert({.id = chain[i][0],
                      .parent = i == 0 ? "" : chain[i - 1][0],
                      .keys = {chain[i][1]},
                      .state_keys = {chain[i][2]},
                      .position = 32 * (i + 1)},
                     TenantId::Default());
    }
    const auto readable = [](const TenantId&, const std::string&) {
        return true;
    };
    auto request = MatchRequest("m", 8, 129);
    request.hint_position = 128;
    auto response = table.Match(request, readable);
    EXPECT_EQ(response.hint_used, "resolved");
    EXPECT_EQ(response.m_tokens, 128u);

    const std::unordered_set<std::string> lost{
        TenantId::Default().MakeScopedKey("K"),
        TenantId::Default().MakeScopedKey("S")};
    SnapshotTable::Effects effects;
    // The scan's budget: a unit per node and per key.
    ASSERT_TRUE(table.ObjectsLostSome(lost, 3 * chain.size(), &effects));
    ASSERT_TRUE(effects.changed.empty());
    ASSERT_TRUE(table.Doomed(chain[3][0]));
    response = table.Match(request, readable);
    EXPECT_EQ(response.hint_used, "walked");
    EXPECT_EQ(response.m_tokens, 32u);
    EXPECT_EQ(response.snapshot_id, chain[0][0]);
}

// Holders of the shared lock take their clocks and queue slots in either
// order; the queue is applied in clock order, so eviction follows the
// clocks.
TEST(SnapshotTableTest, DeferredTouchesApplyInClockOrder) {
    SnapshotTable table(0, 1 << 17);
    ASSERT_TRUE(table.Register(Spec("m", "st", 16, "state")));
    constexpr int kThreads = 16, kTouches = 4000, kNodes = kThreads * kTouches;
    std::vector<std::string> ids;
    for (int i = 0; i < kNodes; ++i) {
        ids.push_back("st/" + std::to_string(i));
        table.Insert({.id = ids.back(),
                      .keys = {"k" + ids.back()},
                      .state_keys = {"s" + ids.back()}},
                     TenantId::Default());
    }
    std::shared_mutex mutex;
    std::vector<std::thread> threads;
    std::atomic<int> ready{0};
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            std::shared_lock<std::shared_mutex> lock(mutex);
            for (++ready; ready < kThreads;) {
            }
            for (int i = 0; i < kTouches; ++i) {
                ASSERT_TRUE(table.TouchDeferred(ids[i * kThreads + t]));
            }
        });
    }
    for (auto& thread : threads) thread.join();
    std::unique_lock<std::shared_mutex> lock(mutex);
    uint64_t previous = 0;
    size_t out_of_order = 0;
    for (const std::string* victim; (victim = table.LruVictim(0));) {
        const std::string id = *victim;
        const uint64_t used = table.Find(id)->last_used;
        out_of_order += used < previous;
        previous = used;
        SnapshotTable::Effects effects;
        table.EvictState(id, &effects);
        while (table.FreeSome(64, &effects)) {
        }
    }
    EXPECT_EQ(out_of_order, 0u);
    EXPECT_EQ(table.Size(), 0u);
}

// --snapshot_rank_mode on the table, with a manual clock (ms) and a read
// TTL of 10 s. Every victim, drained with leases ignored.
namespace {

using RankMode = SnapshotTable::RankMode;

std::vector<std::string> DrainVictims(SnapshotTable& table) {
    std::vector<std::string> order;
    for (const std::string* victim; (victim = table.LruVictim(INT64_MAX));) {
        order.push_back(*victim);
        SnapshotTable::Effects effects;
        table.EvictState(order.back(), &effects);
        while (table.FreeSome(64, &effects)) {
        }
    }
    return order;
}

// Inserts as SnapshotCommitLocked does: Insert, then a commit's touch.
void CommitTo(SnapshotTable& table, const std::string& id,
              const std::string& parent, bool node_touch = true) {
    SnapshotCommitRequest request{
        .id = id, .parent = parent, .keys = {"k" + id}};
    if (id.starts_with("st/")) request.state_keys = {"s" + id};
    table.Insert(request, TenantId::Default());
    node_touch ? table.TouchNode(id) : table.Touch(id);
}

// kv_prefix chain a0 -> a1 committed at 1 s and matched (node touch) at
// 2 s, root b committed at 3 s, root c at 20 s (after a1's read deadline
// of 12 s).
std::vector<std::string> KvPrefixScenario(RankMode mode, bool restore = false) {
    SnapshotTable table(0);
    int64_t now = 0;
    table.SetRankMode(mode, 10000, [&now] { return now; });
    EXPECT_TRUE(table.Register(Spec("m", "kv", 16, "kv_prefix")));
    now = 1000;
    CommitTo(table, "kv/a0", "");
    CommitTo(table, "kv/a1", "kv/a0");
    now = 2000;
    EXPECT_TRUE(table.TouchShared("kv/a1", /*node_only=*/true));
    now = 3000;
    CommitTo(table, "kv/b", "");
    now = 20000;
    CommitTo(table, "kv/c", "");
    if (restore) {
        SnapshotTable copy(0);
        copy.SetRankMode(mode, 10000, [&now] { return now; });
        SnapshotTable::Effects effects;
        copy.Import(
            table.Export(), [](const TenantId&, const auto&) { return true; },
            &effects);
        return DrainVictims(copy);
    }
    return DrainVictims(table);
}

}  // namespace

// clock: the latest use goes last, so fresh b and c outlive a's chain, read
// at 2 s. read_deadline: a1 ranks at its read deadline (12 s), above b
// (3 s) but below c (20 s); a0 inherits it once a1 goes.
TEST(SnapshotTableTest, RankModeOrdersReadsAgainstFreshCommits) {
    using V = std::vector<std::string>;
    EXPECT_EQ(KvPrefixScenario(RankMode::kClock),
              (V{"kv/a1", "kv/a0", "kv/b", "kv/c"}));
    EXPECT_EQ(KvPrefixScenario(RankMode::kReadDeadline),
              (V{"kv/b", "kv/a1", "kv/a0", "kv/c"}));
}

// A restore keeps the exported order: ranks 1, 2, ... in its LRU order.
TEST(SnapshotTableTest, RankModeRestoreKeepsTheOrder) {
    for (const auto mode : {RankMode::kClock, RankMode::kReadDeadline}) {
        EXPECT_EQ(KvPrefixScenario(mode, /*restore=*/true),
                  KvPrefixScenario(mode))
            << static_cast<int>(mode);
    }
}

// The touch mode still decides which nodes a match ranks: chain (Touch,
// or deferred) raises state s above x's, node (TouchNode) x alone. State
// chain s -> x committed at 1 s and 2 s, root y at 3 s, x matched at 4 s.
TEST(SnapshotTableTest, RankModeKeepsTheTouchScope) {
    using V = std::vector<std::string>;
    for (const std::string touch : {"chain", "deferred", "node"}) {
        SnapshotTable table(0, touch == "deferred" ? 16 : 0);
        int64_t now = 1000;
        table.SetRankMode(RankMode::kReadDeadline, 10000,
                          [&now] { return now; });
        ASSERT_TRUE(table.Register(Spec("m", "st", 16, "state")));
        CommitTo(table, "st/s", "", touch == "node");
        now = 2000;
        CommitTo(table, "st/x", "st/s", touch == "node");
        now = 3000;
        CommitTo(table, "st/y", "", touch == "node");
        now = 4000;
        if (touch == "chain") {
            table.Touch("st/x", /*read=*/true);
        } else if (touch == "deferred") {
            ASSERT_TRUE(table.TouchDeferred("st/x"));
        } else {
            table.TouchNode("st/x", /*read=*/true);
        }
        // chain: s and x both read at 4 s, s (touched first) older.
        EXPECT_EQ(DrainVictims(table), touch == "node"
                                           ? (V{"st/s", "st/y", "st/x"})
                                           : (V{"st/y", "st/s", "st/x"}))
            << touch;
    }
}

// A commit's touch never lowers a read rank: x read at 1 s (deadline 11 s)
// and re-touched by a child's commit at 2 s still outlives y (3 s).
TEST(SnapshotTableTest, RankModeCommitTouchKeepsAReadRank) {
    SnapshotTable table(0);
    int64_t now = 1000;
    table.SetRankMode(RankMode::kReadDeadline, 10000, [&now] { return now; });
    ASSERT_TRUE(table.Register(Spec("m", "st", 16, "state")));
    CommitTo(table, "st/x", "", /*node_touch=*/false);
    table.Touch("st/x", /*read=*/true);
    now = 2000;
    CommitTo(table, "st/c", "st/x", /*node_touch=*/false);  // touches x too
    now = 3000;
    CommitTo(table, "st/y", "", /*node_touch=*/false);
    EXPECT_EQ(DrainVictims(table),
              (std::vector<std::string>{"st/c", "st/y", "st/x"}));
}

// Uses within one ms rank alike and states that tie go in last-use order:
// a, b, a read at the same time leave b the victim.
TEST(SnapshotTableTest, RankModeTiesGoInLastUseOrder) {
    SnapshotTable table(0);
    int64_t now = 1000;
    table.SetRankMode(RankMode::kReadDeadline, 10000, [&now] { return now; });
    ASSERT_TRUE(table.Register(Spec("m", "st", 16, "state")));
    CommitTo(table, "st/a", "");
    CommitTo(table, "st/b", "");
    for (const char* id : {"st/a", "st/b", "st/a"}) {
        table.TouchNode(id, /*read=*/true);
    }
    EXPECT_EQ(DrainVictims(table), (std::vector<std::string>{"st/b", "st/a"}));
}

// A huge ttl is capped: a read's rank does not wrap below a later commit.
TEST(SnapshotTableTest, RankModeCapsTheTtl) {
    SnapshotTable table(0);
    int64_t now = 1000;
    table.SetRankMode(RankMode::kReadDeadline, UINT64_MAX,
                      [&now] { return now; });
    ASSERT_TRUE(table.Register(Spec("m", "st", 16, "state")));
    CommitTo(table, "st/a", "");
    table.TouchNode("st/a", /*read=*/true);
    now = 2000;
    CommitTo(table, "st/b", "");
    EXPECT_EQ(DrainVictims(table), (std::vector<std::string>{"st/b", "st/a"}));
}

// Random commits, matches (every touch path), commit touches, leases,
// evictions and restores with a clock that jumps 0-3 s: under read_deadline
// every victim still has the lowest rank of the unleased candidates (states
// by last_used, kv_prefix leaves by subtree_used).
TEST(SnapshotTableTest, RankModeVictimIsTheLowestRank) {
    size_t victims = 0;
    for (uint64_t seed = 0; seed < 200; ++seed) {
        RandomEngine rng(seed);
        auto pick = [&](size_t n) { return randomIndex(n, rng); };
        int64_t now = 1;
        SnapshotTable table(1000, seed % 2 ? 64 : 0);
        table.SetRankMode(RankMode::kReadDeadline, 10000,
                          [&now] { return now; });
        for (const auto& [ns, resume] :
             {std::pair{"kv", "kv_prefix"}, std::pair{"st", "state"}}) {
            ASSERT_TRUE(table.Register(Spec("m", ns, 16, resume)));
        }
        auto live = [&] {
            std::vector<std::string> ids;
            for (const auto& r : table.Export().nodes) ids.push_back(r.id);
            std::sort(ids.begin(), ids.end());
            return ids;
        };
        int next = 0;
        for (int op = 0; op < 600; ++op) {
            now += static_cast<int64_t>(pick(3000));
            const auto ids = live();
            const size_t r = pick(100);
            if (r < 30 || ids.empty()) {
                const std::string id =
                    (pick(2) ? "kv/" : "st/") + std::to_string(next++);
                const std::string parent =
                    ids.empty() || pick(4) == 0 ? "" : ids[pick(ids.size())];
                CommitTo(table, id, parent, pick(2) == 0);
            } else if (r < 60) {
                const std::string& id = ids[pick(ids.size())];
                const auto* node = table.Find(id);
                if (!node->kv_prefix && !node->has_state) continue;
                if (pick(4) == 0) table.Lease(id, now + pick(5000));
                switch (pick(4)) {
                    case 0:
                        if (table.TouchShared(id, pick(2) == 0)) break;
                        [[fallthrough]];
                    case 1:
                        table.Touch(id, /*read=*/true);
                        break;
                    case 2:
                        table.TouchNode(id, /*read=*/true);
                        break;
                    default:
                        if (!table.TouchDeferred(id)) {
                            table.Touch(id, /*read=*/true);
                        }
                }
            } else if (r < 70) {
                table.Touch(ids[pick(ids.size())]);  // a re-commit
            } else if (r < 97) {
                const std::string* victim = table.LruVictim(now);
                uint64_t lowest = UINT64_MAX;
                for (const auto& id : live()) {
                    const auto* node = table.Find(id);
                    if (node->lease_until_ms > now) continue;
                    if (node->kv_prefix && node->children.empty()) {
                        lowest = std::min(lowest, node->subtree_used.load());
                    } else if (!node->kv_prefix && node->has_state) {
                        lowest = std::min(lowest, node->last_used);
                    }
                }
                if (victim == nullptr) {
                    ASSERT_EQ(lowest, UINT64_MAX) << seed << " " << op;
                    continue;
                }
                const auto* node = table.Find(*victim);
                ASSERT_EQ(node->kv_prefix ? node->subtree_used.load()
                                          : node->last_used,
                          lowest)
                    << seed << " " << op;
                ++victims;
                SnapshotTable::Effects effects;
                table.EvictState(std::string(*victim), &effects);
                while (table.FreeSome(64, &effects)) {
                }
            } else {
                SnapshotTable::Effects effects;
                table.Import(
                    table.Export(),
                    [](const TenantId&, const auto&) { return true; },
                    &effects);
            }
        }
    }
    EXPECT_GT(victims, 10000u);
}

// The flag end to end, --snapshot_state_touch=node, KV lease 300 ms: chain
// p -> a whose a an engine matched, then a fresh root b; once a's lease ran
// out, read_deadline (the default) evicts b first (a's read outranks a
// commit within the lease ttl), clock a (b is newer).
TEST_F(MasterServiceSnapshotTest, RankModeFlagOrdersEviction) {
    FLAGS_snapshot_state_touch = "node";
    const std::string by_default =
        gflags::GetCommandLineFlagInfoOrDie("snapshot_rank_mode").default_value;
    EXPECT_EQ(by_default, "read_deadline");
    for (const std::string mode : {by_default, std::string("clock")}) {
        FLAGS_snapshot_rank_mode = mode;
        auto service = MakeService(0.95, 1.0 / 16, 16 * kBlock, 300);
        ASSERT_TRUE(
            service->SnapshotRegister(Spec("m", "kv", 16, "kv_prefix")));
        for (const char* key : {"p", "a", "b"}) ASSERT_TRUE(Put(*service, key));
        const std::string p = "kv/" + H(0), a = "kv/" + H(1),
                          b = "kv/" + H(100);
        ASSERT_TRUE(Commit(*service, p, "", {"p"}, {}, 16));
        ASSERT_TRUE(Commit(*service, a, p, {"a"}, {}, 32));
        auto request = MatchRequest("m", 2, 33);
        request.touch = true;
        ASSERT_EQ(service->SnapshotMatch(request).snapshot_id, a);
        ASSERT_TRUE(Commit(*service, b, "", {"b"}, {}, 16));
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        Evict(*service);
        const auto nodes = Nodes(*service);
        EXPECT_EQ(nodes.count(a), mode == "clock" ? 0u : 1u) << mode;
        EXPECT_EQ(nodes.count(b), mode == "clock" ? 1u : 0u) << mode;
        EXPECT_EQ(nodes.count(p), 1u) << mode;
        ExpectInvariant(*service);
    }
}

// A re-commit of a node with state reads that node alone, also under chain
// touch: state chain s -> x and root y committed, x re-committed, then root
// z. clock: the re-commit's chain touch makes s and x newer than y.
// read_deadline: s gets a commit's rank (below z), x a read's (above z).
TEST_F(MasterServiceSnapshotTest, RankModeReCommitReadsTheNodeAlone) {
    FLAGS_snapshot_state_touch = "chain";
    for (const std::string mode : {"clock", "read_deadline"}) {
        FLAGS_snapshot_rank_mode = mode;
        auto service = MakeService(0.95, 1.0 / 16, 16 * kBlock, 300);
        ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 16, "state")));
        std::map<std::string, std::string> labels;
        auto commit = [&](const std::string& name, int hash,
                          const std::string& parent) {
            const std::string id = "st/" + H(hash);
            const std::string k = "eng@k" + id, st = "eng@s" + id;
            if (!labels.count(id)) {
                EXPECT_TRUE(Put(*service, k));
                EXPECT_TRUE(Put(*service, st));
            }
            labels[id] = name;
            EXPECT_TRUE(Commit(*service, id, parent, {k}, {st}, 16));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            return id;
        };
        const std::string s = commit("s", 1, "");
        commit("x", 2, s);
        commit("y", 3, "");
        commit("x", 2, s);
        commit("z", 4, "");
        std::vector<std::string> order;
        auto stateful = Nodes(*service);
        while (!stateful.empty()) {
            Evict(*service);
            const auto now = Nodes(*service);
            std::vector<std::string> step;
            for (const auto& [id, has_state] : stateful) {
                auto it = now.find(id);
                if (has_state && (it == now.end() || !it->second)) {
                    step.push_back(labels[id]);
                }
            }
            ASSERT_FALSE(step.empty()) << mode;
            std::sort(step.begin(), step.end());
            order.insert(order.end(), step.begin(), step.end());
            stateful = now;
        }
        EXPECT_EQ(order, mode == "clock"
                             ? (std::vector<std::string>{"y", "s", "x", "z"})
                             : (std::vector<std::string>{"y", "s", "z", "x"}))
            << mode;
        ExpectInvariant(*service);
    }
}

// Checkpoints stay readable by a master without the snapshot tree (the
// field is skipped), and its checkpoints by this one. The bytes are not
// identical: a compatible field adds struct_pack metadata even when empty.
TEST(SnapshotCheckpointCompatTest, CheckpointsReadAcrossVersions) {
    WeightMetadataSnapshot weights;
    weights.next_lease_id = 7;
    weights.next_operation_id = 9;
    BaseWeightMetadataSnapshot base_weights;
    base_weights.next_lease_id = 7;
    base_weights.next_operation_id = 9;

    const auto bytes = struct_pack::serialize<std::string>(weights);
    const auto base_bytes = struct_pack::serialize<std::string>(base_weights);
    auto as_base = struct_pack::deserialize<BaseWeightMetadataSnapshot>(bytes);
    ASSERT_TRUE(as_base.has_value());
    EXPECT_EQ(as_base->next_operation_id, 9u);
    auto as_new = struct_pack::deserialize<WeightMetadataSnapshot>(base_bytes);
    ASSERT_TRUE(as_new.has_value());
    EXPECT_EQ(*as_new, weights);
    weights.snapshot_table = SnapshotTableImage{.lru = {"x"}};
    as_base = struct_pack::deserialize<BaseWeightMetadataSnapshot>(
        struct_pack::serialize<std::string>(weights));
    ASSERT_TRUE(as_base.has_value());
    EXPECT_EQ(as_base->next_operation_id, 9u);
    weights.snapshot_table = {};

    StandbySnapshot standby;
    standby.oplog_sequence_id = 5;
    standby.weight_metadata = weights;
    BaseStandbySnapshot base_standby;
    base_standby.oplog_sequence_id = 5;
    base_standby.weight_metadata = base_weights;
    const auto standby_bytes = struct_pack::serialize<std::string>(standby);
    const auto base_standby_bytes =
        struct_pack::serialize<std::string>(base_standby);
    auto standby_as_base =
        struct_pack::deserialize<BaseStandbySnapshot>(standby_bytes);
    ASSERT_TRUE(standby_as_base.has_value());
    EXPECT_EQ(standby_as_base->weight_metadata.value().next_lease_id, 7u);
    auto standby_as_new =
        struct_pack::deserialize<StandbySnapshot>(base_standby_bytes);
    ASSERT_TRUE(standby_as_new.has_value());
    EXPECT_EQ(standby_as_new->weight_metadata.value(), weights);
}

}  // namespace mooncake::test
