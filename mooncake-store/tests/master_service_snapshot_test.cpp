// Snapshot tree on MasterService: see snapshot_table.h.

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <future>
#include <map>
#include <set>
#include <thread>

#include "master_service.h"
#include "master_service_test_fixture.h"

DECLARE_uint64(snapshot_pending_timeout_ms);
DECLARE_uint64(snapshot_evict_hold_us);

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
        FLAGS_snapshot_pending_timeout_ms = 30000;
        FLAGS_snapshot_evict_hold_us = 500;
        MasterServiceTest::TearDown();
    }

    std::unique_ptr<MasterService> MakeService(double high_watermark = 0.95,
                                               double eviction_ratio = 1.0 / 16,
                                               size_t segment_size = 16 *
                                                                     kBlock,
                                               uint64_t lease_ttl_ms = 0) {
        auto service = std::make_unique<MasterService>(
            MasterServiceConfig::builder()
                .set_default_kv_lease_ttl(lease_ttl_ms)
                .set_eviction_high_watermark_ratio(high_watermark)
                .set_eviction_ratio(eviction_ratio)
                .set_client_live_ttl_sec(3600)
                .build());
        client_id_ = PrepareSimpleSegment(*service, "snap", kDefaultSegmentBase,
                                          segment_size)
                         .client_id;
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
        return service.SnapshotCommit({.id = id,
                                       .parent = parent,
                                       .keys = std::move(keys),
                                       .state_keys = std::move(state_keys),
                                       .aliases = std::move(aliases),
                                       .position = position},
                                      TenantId::Default());
    }

    // One eviction round under allocation pressure: eviction_ratio of
    // capacity (1 MiB by default).
    static void Evict(MasterService& service) {
        MasterServiceTestPeer::SnapshotLruEvict(service, true, 0);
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
    static void ExpectInvariant(MasterService& service) {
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

    template <typename Pred>
    static bool WaitFor(Pred pred) {
        for (int i = 0; i < 500 && !pred(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return pred();
    }

    UUID client_id_;
};

TEST_F(MasterServiceSnapshotTest, CommitIsAtomicAndPins) {
    auto service = MakeService();
    for (const char* key : {"a", "b", "s", "t"})
        ASSERT_TRUE(Put(*service, key));

    EXPECT_EQ(Commit(*service, "n", "nope", {"a"}).error(),
              ErrorCode::SNAPSHOT_PARENT_NOT_FOUND);
    EXPECT_EQ(Commit(*service, "n", "", {"a", "missing"}).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    // KV present, a state key missing: the KV references are rolled back.
    EXPECT_EQ(Commit(*service, "n", "", {"a", "b"}, {"s", "missing"}).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_EQ(Commit(*service, "", "", {"a"}).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(Commit(*service, "x", "x", {"a"}).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(Commit(*service, std::string(5000, 'x'), "", {"a"}).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_TRUE(Nodes(*service).empty());
    ASSERT_TRUE(service->Remove("b", TenantId::Default()).has_value());

    ASSERT_TRUE(Commit(*service, "n", "", {"a", "a"}, {"s"}));
    // Referenced objects refuse removal, even forced.
    EXPECT_EQ(service->Remove("a", TenantId::Default(), true).error(),
              ErrorCode::OBJECT_HAS_LEASE);
    EXPECT_EQ(service->Remove("s", TenantId::Default()).error(),
              ErrorCode::OBJECT_HAS_LEASE);
    // An existing id with state is only touched; its keys never change.
    ASSERT_TRUE(Commit(*service, "n", "", {"t"}, {"t"}));
    EXPECT_TRUE(service->Remove("t", TenantId::Default()).has_value());
    EXPECT_EQ(service->ExportSnapshotTable().nodes[0].keys,
              std::vector<std::string>({"a"}));
}

TEST_F(MasterServiceSnapshotTest, EvictionDropsInteriorStateThenFreesLeaves) {
    auto service = MakeService();
    for (const char* key : {"k0", "s0", "k1", "s1"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    ASSERT_TRUE(Commit(*service, "n0", "", {"k0"}, {"s0"}));
    ASSERT_TRUE(Commit(*service, "n1", "n0", {"k1"}, {"s1"}));

    // LRU victim n0 is interior: it loses only its state.
    Evict(*service);
    EXPECT_EQ(Nodes(*service),
              (std::map<std::string, bool>{{"n0", false}, {"n1", true}}));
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
    ASSERT_TRUE(Commit(*service, "n0", "", {"k0"}, {"s0"}));
    ASSERT_TRUE(Commit(*service, "n1", "n0", {"k1"}, {"s1"}));
    Evict(*service);  // n0 -> KV only
    ASSERT_TRUE(Put(*service, "s0"));
    ASSERT_TRUE(Commit(*service, "n0", "", {}, {"s0"}));
    EXPECT_EQ(Nodes(*service)["n0"], true);
    Evict(*service);  // n1, now the oldest leaf; n0 keeps its state
    EXPECT_EQ(Nodes(*service), (std::map<std::string, bool>{{"n0", true}}));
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
    ASSERT_TRUE(Commit(*service, "n0", "", {"k0"}, {"s0"}));
    ASSERT_TRUE(Commit(*service, "n1", "n0", {"k1"}, {"s1"}));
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
    ASSERT_TRUE(Commit(*service, "n0", "", {"K"}));
    {
        // A commit between its drain and its acquire: K is lost and put
        // again; the new K must not be referenced while the loss is pending.
        std::unique_lock lock(MasterServiceTestPeer::SnapshotMutex(*service));
        ASSERT_TRUE(service->UnmountSegment(lost.segment_id, lost.client_id));
        ASSERT_TRUE(Put(*service, "K", kBlock, "snap"));
        EXPECT_FALSE(MasterServiceTestPeer::AcquireSnapshotRefs(*service, "K"));
    }
    ASSERT_TRUE(WaitFor([&] { return Nodes(*service).empty(); }));
    ASSERT_TRUE(Commit(*service, "n1", "", {"K"}));
    Evict(*service);  // the last reference goes: the new K is deleted
    EXPECT_TRUE(Nodes(*service).empty());
    EXPECT_FALSE(Exists(*service, "K"));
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
        ASSERT_TRUE(Commit(*service, "b", "", {"b"}));  // a is the LRU tail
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

TEST_F(MasterServiceSnapshotTest, DroppedStatesAreAccounted) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    for (const char* key : {"a", "sa", "b", "sb"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    const std::string a = "st/" + H(1);
    ASSERT_TRUE(Commit(*service, a, "", {"a"}, {"sa"}, 32));
    ASSERT_TRUE(Commit(*service, "b", "", {"b"}, {"sb"}));
    auto request = MatchRequest("m", 2, 65);
    request.touch = true;  // engine: a is read
    ASSERT_EQ(service->SnapshotMatch(request).snapshot_id, a);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    Evict(*service);
    Evict(*service);
    ASSERT_TRUE(Nodes(*service).empty());
    const auto stats = MasterServiceTestPeer::SnapshotStats(*service);
    EXPECT_EQ(stats.dropped, 2u);
    EXPECT_EQ(stats.dropped_never_read, 1u);
    EXPECT_EQ(stats.bytes_dropped, 2 * kBlock);
    EXPECT_GE(stats.byte_seconds, 2 * kBlock * 0.1);
    EXPECT_GE(stats.byte_seconds_never_read, kBlock * 0.1);
    EXPECT_LT(stats.byte_seconds_never_read, stats.byte_seconds);
}

TEST(LogHistogramTest, QuantilesWithinABucket) {
    LogHistogram h;
    EXPECT_EQ(h.Quantile(0.5), 0u);
    for (uint64_t v = 1; v <= 1000; ++v) h.Add(v);
    EXPECT_EQ(h.Count(), 1000u);
    EXPECT_EQ(h.Max(), 1000u);
    for (double q : {0.5, 0.99, 0.999}) {
        const double exact = 1 + q * 999;
        EXPECT_GE(h.Quantile(q), exact) << q;
        EXPECT_LE(h.Quantile(q), exact * 1.25) << q;
    }
    EXPECT_EQ(h.Quantile(1.0), 1000u);
    LogHistogram small;
    for (uint64_t v : {0, 1, 2, 3}) small.Add(v);
    EXPECT_EQ(small.Quantile(0.0), 0u);
    EXPECT_EQ(small.Quantile(1.0), 3u);
    h.Reset();
    EXPECT_EQ(h.Count(), 0u);
    EXPECT_EQ(h.Max(), 0u);
}

TEST_F(MasterServiceSnapshotTest, PendingAgesExpiriesAndRejectsAreCounted) {
    FLAGS_snapshot_pending_timeout_ms = 200;
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 16, "state")));
    for (const char* key : {"eng@a", "eng@b", "eng@c", "other"}) {
        ASSERT_TRUE(Put(*service, key));
    }
    ASSERT_TRUE(Commit(*service, "a", "", {"eng@a", "other"}));  // in time
    auto counters = MasterServiceTestPeer::PendingCounters(*service);
    EXPECT_EQ(counters.aged, 1u);  // "other" was never pending
    EXPECT_EQ(counters.expired, 0u);

    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    ASSERT_TRUE(Commit(*service, "b", "", {"eng@b"}));  // late
    ASSERT_TRUE(service->Remove("eng@c", TenantId::Default()));  // expired
    EXPECT_EQ(Commit(*service, "x", "", {"missing"}).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_EQ(Commit(*service, "y", "nope", {"eng@a"}).error(),
              ErrorCode::SNAPSHOT_PARENT_NOT_FOUND);
    counters = MasterServiceTestPeer::PendingCounters(*service);
    EXPECT_EQ(counters.aged, 2u);
    EXPECT_EQ(counters.expired, 2u);
    EXPECT_EQ(counters.expired_bytes, 2 * kBlock);
    EXPECT_EQ(counters.late, 1u);
    EXPECT_EQ(counters.rejects,
              (std::map<int32_t, uint64_t>{
                  {toInt(ErrorCode::OBJECT_NOT_FOUND), 1},
                  {toInt(ErrorCode::SNAPSHOT_PARENT_NOT_FOUND), 1}}));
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
            Commit(*service, "n" + std::to_string(committed), "", {key}));
    }
    ASSERT_GT(committed, 8);
    ASSERT_LT(committed, 32);
    EXPECT_TRUE(WaitFor(
        [&] { return static_cast<int>(Nodes(*service).size()) < committed; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    // About eviction_ratio (1 MiB of 16) plus the excess over the target.
    EXPECT_GE(static_cast<int>(Nodes(*service).size()), committed - 3);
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
        ASSERT_TRUE(service->ExistKey(key, TenantId::Default()).value_or(false));
    }
    for (int i = 0; i < kNodes; ++i) {
        ASSERT_TRUE(Commit(*service, "n" + std::to_string(i), "",
                           {"eng@" + std::to_string(i)}));
    }
    // 12 of 16 MiB against a 0.4 target: about 6 nodes, then nothing until
    // the leases expire.
    EXPECT_TRUE(WaitFor([&] { return Nodes(*service).size() < kNodes; }));
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    EXPECT_GE(Nodes(*service).size(), 4u);
    ExpectInvariant(*service);
}

TEST_F(MasterServiceSnapshotTest, MatchDoesNotWaitForEvictionReleases) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    for (const char* key : {"k1", "s1", "k2"}) ASSERT_TRUE(Put(*service, key));
    ASSERT_TRUE(Commit(*service, "st/" + H(1), "", {"k1"}, {"s1"}, 32));
    ASSERT_TRUE(Commit(*service, "x", "", {"k2"}));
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

    // Committed, the snapshot LRU reclaims the space.
    ASSERT_TRUE(Commit(*service, "n", "", keys));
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
}

TEST_F(MasterServiceSnapshotTest, MatchErrorsAreExplicit) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "st", 32, "state")));
    auto request = MatchRequest("unknown", 4, 65);
    EXPECT_EQ(service->SnapshotMatch(request).error,
              toInt(ErrorCode::SNAPSHOT_MODEL_NOT_REGISTERED));
    request = MatchRequest("m", 4, 65);
    request.hash_algo = "sha256";
    auto response = service->SnapshotMatch(request);
    EXPECT_EQ(response.error, toInt(ErrorCode::SNAPSHOT_HASH_MISMATCH));
    EXPECT_EQ(response.hash_algo, "sha256_cbor");  // the registered one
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

TEST_F(MasterServiceSnapshotTest, BatchCommitStopsBelowAFailure) {
    auto service = MakeService();
    for (const char* key : {"u0", "u1", "u3"}) ASSERT_TRUE(Put(*service, key));
    std::vector<SnapshotCommitRequest> chain;
    for (int i = 0; i < 4; ++i) {
        chain.push_back({.id = "n" + std::to_string(i),
                         .parent = i == 0 ? "" : "n" + std::to_string(i - 1),
                         .keys = {"u" + std::to_string(i)}});
    }
    EXPECT_EQ(service->SnapshotCommitBatch(chain, TenantId::Default()),
              (std::vector<ErrorCode>{ErrorCode::OK, ErrorCode::OK,
                                      ErrorCode::OBJECT_NOT_FOUND,
                                      ErrorCode::SNAPSHOT_PARENT_NOT_FOUND}));
    EXPECT_EQ(Nodes(*service),
              (std::map<std::string, bool>{{"n0", true}, {"n1", true}}));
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
    request.hint_position = 96;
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
    std::this_thread::sleep_for(std::chrono::seconds(2));
    stop = true;
    for (auto& thread : threads) thread.join();
    EXPECT_GT(commits, 100);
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
        ASSERT_TRUE(Commit(*service, "n" + std::to_string(i), "", {}, {key}));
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

}  // namespace mooncake::test
