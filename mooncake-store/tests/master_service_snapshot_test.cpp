// Snapshot page table on MasterService: see snapshot_table.h.

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "master_service.h"
#include "master_service_test_fixture.h"
#include "types.h"

DECLARE_double(snapshot_lru_capacity_ratio);
DECLARE_uint64(snapshot_evict_chunk);
DECLARE_uint64(snapshot_evict_hold_us);
DECLARE_uint64(snapshot_pending_timeout_ms);
DECLARE_uint64(snapshot_tombstone_cap);

namespace mooncake::test {

class MasterServiceSnapshotTest : public MasterServiceTest {
   protected:
    static constexpr size_t kSegmentSize = 16 * 1024 * 1024;
    static constexpr uint64_t kBlock = 1024 * 1024;
    static constexpr uint64_t kSmall = 4096;

    void TearDown() override {
        FLAGS_snapshot_lru_capacity_ratio = 0.0;
        FLAGS_snapshot_evict_chunk = 32;
        FLAGS_snapshot_evict_hold_us = 500;
        FLAGS_snapshot_pending_timeout_ms = 30000;
        FLAGS_snapshot_tombstone_cap = 1000000;
        MasterServiceTest::TearDown();
    }

    std::unique_ptr<MasterService> MakeService(uint64_t lease_ttl_ms = 0,
                                               double high_watermark = 0.95,
                                               double eviction_ratio = 0.05) {
        auto config = MasterServiceConfig::builder()
                          .set_default_kv_lease_ttl(lease_ttl_ms)
                          .set_eviction_high_watermark_ratio(high_watermark)
                          .set_eviction_ratio(eviction_ratio)
                          .set_client_live_ttl_sec(3600)
                          .build();
        auto service = std::make_unique<MasterService>(config);
        client_id_ = PrepareSimpleSegment(*service, "snap_segment",
                                          kDefaultSegmentBase, kSegmentSize)
                         .client_id;
        return service;
    }

    bool Put(MasterService& service, const std::string& key,
             uint64_t size = kBlock, const std::string& segment = "") {
        ReplicateConfig config;
        config.replica_num = 1;
        if (!segment.empty()) config.preferred_segment = segment;
        auto start = service.PutStart(client_id_, key, TenantId::Default(),
                                      size, config);
        if (!start) return false;
        return service
            .PutEnd(client_id_, key, TenantId::Default(), ReplicaType::MEMORY)
            .has_value();
    }

    static bool Exists(MasterService& service, const std::string& key) {
        auto result = service.ProbeKey(key, TenantId::Default());
        return result.has_value() && *result;
    }

    static tl::expected<void, ErrorCode> Commit(
        MasterService& service, const std::string& id,
        const std::string& parent, const std::vector<std::string>& keys,
        const std::vector<std::string>& state_keys = {},
        const std::string& meta = "") {
        return service.SnapshotCommit(id, parent, keys, state_keys, meta,
                                      TenantId::Default());
    }

    static uint32_t Refs(MasterService& service, const std::string& key) {
        auto refs = service.SnapshotObjectRefsForTest();
        auto it = refs.find(TenantId::Default().MakeScopedKey(key));
        return it == refs.end() ? 0 : it->second;
    }

    void PutAll(MasterService& service, const std::vector<std::string>& keys,
                uint64_t size = kBlock, const std::string& segment = "") {
        for (const auto& key : keys) {
            ASSERT_TRUE(Put(service, key, size, segment));
        }
    }

    // Commits the chain root -> mid -> leaf used by several tests:
    //   root: KV {a, b}, state {s_root}
    //   mid:  KV {c},    state {s_mid}
    //   leaf: KV {d},    state {s_leaf}
    void CommitChain(MasterService& service) {
        PutAll(service, {"a", "b", "c", "d", "s_root", "s_mid", "s_leaf"},
               kSmall);
        ASSERT_TRUE(Commit(service, "root", "", {"a", "b"}, {"s_root"}));
        ASSERT_TRUE(Commit(service, "mid", "root", {"c"}, {"s_mid"}));
        ASSERT_TRUE(Commit(service, "leaf", "mid", {"d"}, {"s_leaf"}));
    }

    template <typename Pred>
    static bool WaitFor(Pred pred, std::chrono::milliseconds timeout =
                                       std::chrono::seconds(5)) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            if (pred()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return pred();
    }

    std::pair<double, double> EvictionRoundWaits(uint64_t chunk,
                                                 uint64_t hold_us);

    UUID client_id_;
};

TEST_F(MasterServiceSnapshotTest, CommitChainAndSiblingsShareObjects) {
    auto service = MakeService();
    CommitChain(*service);
    // A sibling of "leaf" shares its delta object "d" and has its own state.
    PutAll(*service, {"s_sib"}, kSmall);
    ASSERT_TRUE(Commit(*service, "sib", "mid", {"d"}, {"s_sib"}, "m"));

    EXPECT_EQ(service->SnapshotLookup({"leaf", "sib", "mid", "root", "x"}),
              std::vector<int>({2, 2, 2, 2, 0}));
    auto got = service->SnapshotGet("sib");
    ASSERT_TRUE(got.has_value());
    EXPECT_EQ(got->parent, "mid");
    EXPECT_EQ(got->keys, std::vector<std::string>({"d"}));
    EXPECT_EQ(got->state_keys, std::vector<std::string>({"s_sib"}));
    EXPECT_EQ(got->meta, "m");
    EXPECT_TRUE(got->has_state);

    EXPECT_EQ(Refs(*service, "a"), 1u);
    EXPECT_EQ(Refs(*service, "d"), 2u);
    EXPECT_EQ(Refs(*service, "s_sib"), 1u);
    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.nodes, 4u);
    EXPECT_EQ(stats.nodes_with_state, 4u);
    EXPECT_EQ(stats.kv_objects, 4u);
    EXPECT_EQ(stats.kv_bytes, 4 * kSmall);
    EXPECT_EQ(stats.state_objects, 4u);
    EXPECT_EQ(stats.state_bytes, 4 * kSmall);
    EXPECT_EQ(stats.commits_ok, 4u);

    // Removing "leaf" keeps the shared "d" for "sib".
    EXPECT_EQ(service->SnapshotRemove({"leaf"}), std::vector<int>({0}));
    EXPECT_TRUE(Exists(*service, "d"));
    EXPECT_FALSE(Exists(*service, "s_leaf"));
    EXPECT_EQ(Refs(*service, "d"), 1u);

    // Empty id, id == parent and oversized meta are rejected.
    EXPECT_EQ(Commit(*service, "", "", {"a"}).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(Commit(*service, "x", "x", {"a"}).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(Commit(*service, "x", "", {"a"}, {},
                     std::string(SnapshotTable::kMaxMetaBytes + 1, 'x'))
                  .error(),
              ErrorCode::INVALID_PARAMS);
}

TEST_F(MasterServiceSnapshotTest, RejectedCommitsLeaveNoRefs) {
    auto service = MakeService();
    PutAll(*service, {"a", "b", "s"}, kSmall);

    EXPECT_EQ(Commit(*service, "n", "no_parent", {"a"}, {"s"}).error(),
              ErrorCode::SNAPSHOT_PARENT_NOT_FOUND);
    EXPECT_EQ(Commit(*service, "n", "", {"a", "missing", "b"}, {"s"}).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    // All KV present, a state key missing: the KV refs are given back too.
    EXPECT_EQ(Commit(*service, "n", "", {"a", "b"}, {"s", "missing"}).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    // An unfinished put is not a readable object either.
    ReplicateConfig config;
    config.replica_num = 1;
    ASSERT_TRUE(service->PutStart(client_id_, "pending", TenantId::Default(),
                                  kSmall, config));
    EXPECT_EQ(Commit(*service, "n", "", {"a"}, {"pending"}).error(),
              ErrorCode::OBJECT_NOT_FOUND);

    EXPECT_EQ(service->SnapshotLookup({"n"}), std::vector<int>({0}));
    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.nodes, 0u);
    EXPECT_EQ(stats.referenced_objects, 0u);
    EXPECT_EQ(stats.commit_rejects_parent, 1u);
    EXPECT_EQ(stats.commit_rejects_key, 3u);
    EXPECT_TRUE(service->SnapshotObjectRefsForTest().empty());
    // Unreferenced: an ordinary remove takes them.
    for (const char* key : {"a", "b", "s"}) {
        EXPECT_TRUE(service->Remove(key, TenantId::Default()).has_value())
            << key;
    }
}

TEST_F(MasterServiceSnapshotTest, IdempotentCommitAndStateReattach) {
    auto service = MakeService();
    CommitChain(*service);
    PutAll(*service, {"other", "s_new"}, kSmall);

    // Recommitting an existing node with state changes nothing, whatever the
    // arguments.
    EXPECT_TRUE(Commit(*service, "mid", "", {"other"}, {"s_new"}).has_value());
    auto mid = service->SnapshotGet("mid");
    EXPECT_EQ(mid->parent, "root");
    EXPECT_EQ(mid->keys, std::vector<std::string>({"c"}));
    EXPECT_EQ(mid->state_keys, std::vector<std::string>({"s_mid"}));
    EXPECT_EQ(Refs(*service, "other"), 0u);
    EXPECT_EQ(Refs(*service, "s_new"), 0u);

    // Drop mid's state (it keeps its child), then re-attach a new one.
    EXPECT_EQ(service->SnapshotRemove({"mid"}), std::vector<int>({0}));
    EXPECT_EQ(service->SnapshotLookup({"mid"}), std::vector<int>({1}));
    EXPECT_FALSE(Exists(*service, "s_mid"));
    EXPECT_EQ(Commit(*service, "mid", "", {}, {"missing"}).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_EQ(service->SnapshotLookup({"mid"}), std::vector<int>({1}));
    EXPECT_TRUE(Commit(*service, "mid", "ignored", {"other"}, {"s_new"}));
    EXPECT_EQ(service->SnapshotLookup({"mid"}), std::vector<int>({2}));
    mid = service->SnapshotGet("mid");
    EXPECT_EQ(mid->parent, "root");
    EXPECT_EQ(mid->keys, std::vector<std::string>({"c"}));
    EXPECT_EQ(mid->state_keys, std::vector<std::string>({"s_new"}));
    EXPECT_EQ(Refs(*service, "s_new"), 1u);
    EXPECT_EQ(Refs(*service, "other"), 0u);
    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.state_attaches, 1u);
    EXPECT_EQ(stats.commits_ok, 3u);
}

TEST_F(MasterServiceSnapshotTest, RemoveSemantics) {
    auto service = MakeService();
    CommitChain(*service);

    // Interior: loses state only; its KV stays for the child.
    EXPECT_EQ(service->SnapshotRemove({"root", "nope"}),
              std::vector<int>({0, toInt(ErrorCode::OBJECT_NOT_FOUND)}));
    EXPECT_EQ(service->SnapshotLookup({"leaf", "mid", "root"}),
              std::vector<int>({2, 2, 1}));
    EXPECT_TRUE(Exists(*service, "a"));
    EXPECT_FALSE(Exists(*service, "s_root"));
    // Removing a state-less interior again is fine and changes nothing.
    EXPECT_EQ(service->SnapshotRemove({"root"}), std::vector<int>({0}));
    EXPECT_EQ(service->SnapshotLookup({"root"}), std::vector<int>({1}));

    // Remove mid's state, then the leaf: the leaf goes, then mid and root
    // (state-less, childless) cascade away.
    EXPECT_EQ(service->SnapshotRemove({"mid"}), std::vector<int>({0}));
    EXPECT_EQ(service->SnapshotRemove({"leaf"}), std::vector<int>({0}));
    EXPECT_EQ(service->SnapshotLookup({"leaf", "mid", "root"}),
              std::vector<int>({0, 0, 0}));
    for (const char* key : {"a", "b", "c", "d", "s_root", "s_mid", "s_leaf"}) {
        EXPECT_FALSE(Exists(*service, key)) << key;
    }
    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.nodes, 0u);
    EXPECT_EQ(stats.nodes_freed, 3u);
    EXPECT_EQ(stats.objects_freed, 7u);
    EXPECT_EQ(stats.referenced_bytes, 0u);
    EXPECT_EQ(MasterServiceTestPeer::SegmentManager(*service)
                  .GetMemoryUsage()
                  .used_bytes,
              0u);
    // A client remove is not reported through the cursor.
    EXPECT_EQ(service->SnapshotRemovedSince(0).cursor, 0u);
}

TEST_F(MasterServiceSnapshotTest, LookupTouchesOnlyFirstNodeWithState) {
    auto service = MakeService();
    PutAll(*service, {"k0", "k1", "k2", "s0", "s1", "s2"});
    ASSERT_TRUE(Commit(*service, "n0", "", {"k0"}, {"s0"}));
    ASSERT_TRUE(Commit(*service, "n1", "n0", {"k1"}, {"s1"}));
    ASSERT_TRUE(Commit(*service, "n2", "n1", {"k2"}, {"s2"}));
    // LRU (oldest first): n0, n1, n2. Drop n2's state, then look up deepest
    // first: n2 is 1 (no touch), n1 is the first 2 and is touched, n0 is not.
    EXPECT_EQ(service->SnapshotRemove({"n2"}), std::vector<int>({0}));
    EXPECT_EQ(service->SnapshotLookup({"n2", "n1", "n0"}),
              std::vector<int>({0, 2, 2}));
    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.lookups, 1u);
    EXPECT_EQ(stats.lookup_ids, 3u);
    // LRU order, least recent first: n1 moved ahead of n0.
    auto image = service->ExportSnapshotTable();
    EXPECT_EQ(image.lru, std::vector<std::string>({"n0", "n1"}));
}

TEST_F(MasterServiceSnapshotTest, InteriorEvictionKeepsChildrenLoadable) {
    // Referenced bytes capped at 5 MiB of the 16 MiB segment.
    FLAGS_snapshot_lru_capacity_ratio = 5.0 / 16.0;
    auto service = MakeService();
    PutAll(*service, {"k0", "k1", "k2", "s0", "s1", "s2"});
    ASSERT_TRUE(Commit(*service, "n0", "", {"k0"}, {"s0"}));
    ASSERT_TRUE(Commit(*service, "n1", "n0", {"k1"}, {"s1"}));
    ASSERT_TRUE(Commit(*service, "n2", "n1", {"k2"}, {"s2"}));
    // 6 MiB referenced; LRU victim is n0 (interior): it loses only s0.
    ASSERT_TRUE(WaitFor([&] {
        return service->GetSnapshotStats().referenced_bytes <= 5 * kBlock;
    }));
    EXPECT_EQ(service->SnapshotLookup({"n2", "n1", "n0"}),
              std::vector<int>({2, 2, 1}));
    EXPECT_TRUE(Exists(*service, "k0"));
    EXPECT_FALSE(Exists(*service, "s0"));
    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.evict_state_only, 1u);
    EXPECT_EQ(stats.evict_leaf, 0u);
    EXPECT_EQ(stats.nodes, 3u);
    auto removed = service->SnapshotRemovedSince(0);
    EXPECT_EQ(removed.removed, std::vector<std::string>({"n0"}));
    auto n0 = service->SnapshotGet("n0");
    EXPECT_FALSE(n0->has_state);
    EXPECT_TRUE(n0->state_keys.empty());
}

TEST_F(MasterServiceSnapshotTest, LeafEvictionCascades) {
    FLAGS_snapshot_lru_capacity_ratio = 4.0 / 16.0;
    auto service = MakeService();
    PutAll(*service, {"k0", "k1", "s0", "s1", "k2", "s2"});
    ASSERT_TRUE(Commit(*service, "n0", "", {"k0"}, {"s0"}));
    ASSERT_TRUE(Commit(*service, "n1", "n0", {"k1"}, {"s1"}));
    // Under the cap (4 MiB). Drop n0's state by hand: KV-only interior.
    EXPECT_EQ(service->SnapshotRemove({"n0"}), std::vector<int>({0}));
    // Touch n1, then add an unrelated root n2: 5 MiB > 4 MiB. The LRU victim
    // is the leaf n1; freeing it cascades to the state-less n0.
    EXPECT_EQ(service->SnapshotLookup({"n1"}), std::vector<int>({2}));
    ASSERT_TRUE(Commit(*service, "n2", "", {"k2"}, {"s2"}));
    ASSERT_TRUE(WaitFor(
        [&] { return service->GetSnapshotStats().evict_leaf == 1u; }));
    EXPECT_EQ(service->SnapshotLookup({"n1", "n0", "n2"}),
              std::vector<int>({0, 0, 2}));
    for (const char* key : {"k0", "k1", "s0", "s1"}) {
        EXPECT_FALSE(Exists(*service, key)) << key;
    }
    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.nodes, 1u);
    EXPECT_EQ(stats.nodes_freed, 2u);
    EXPECT_EQ(service->SnapshotRemovedSince(0).removed,
              std::vector<std::string>({"n1"}));
}

TEST_F(MasterServiceSnapshotTest, LeasedObjectIsFreedOnceLeaseRunsOut) {
    auto service = MakeService(/*lease_ttl_ms=*/300);
    ASSERT_TRUE(Put(*service, "a"));
    ASSERT_TRUE(Commit(*service, "n", "", {"a"}));
    // A reader takes a read lease on the object.
    ASSERT_TRUE(service->ExistKey("a", TenantId::Default()).value());
    EXPECT_EQ(service->SnapshotRemove({"n"}), std::vector<int>({0}));
    EXPECT_TRUE(Exists(*service, "a"));
    EXPECT_TRUE(WaitFor([&] { return !Exists(*service, "a"); }));
}

TEST_F(MasterServiceSnapshotTest, ReferencedObjectsSurviveRemoveAndEviction) {
    // Lease 0: every object is evictable unless referenced.
    auto service = MakeService(/*lease_ttl_ms=*/0, /*high_watermark=*/0.5,
                               /*eviction_ratio=*/0.2);
    PutAll(*service, {"k0", "k1", "s1"});
    ASSERT_TRUE(Commit(*service, "n0", "", {"k0"}));
    ASSERT_TRUE(Commit(*service, "n1", "n0", {"k1"}, {"s1"}));

    // Referenced objects refuse an ordinary remove, even a forced one.
    EXPECT_EQ(service->Remove("k0", TenantId::Default()).error(),
              ErrorCode::OBJECT_HAS_LEASE);
    EXPECT_EQ(service->Remove("s1", TenantId::Default(), true).error(),
              ErrorCode::OBJECT_HAS_LEASE);
    EXPECT_EQ(service->RemoveAll(true), 0);

    // Fill well past the watermark with unreferenced objects, touching n1 so
    // it stays the most recent node with state.
    for (int i = 0; i < 64; ++i) {
        if (!Put(*service, "filler_" + std::to_string(i))) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        service->SnapshotLookup({"n1"});
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    int fillers_left = 0;
    for (int i = 0; i < 64; ++i) {
        fillers_left += Exists(*service, "filler_" + std::to_string(i));
    }
    EXPECT_LT(fillers_left, 64 - 16);  // object eviction did run
    // Whatever snapshot eviction did, the invariant holds: a node that
    // exists has its KV and its ancestors' KV, and state => state objects.
    auto lookup = service->SnapshotLookup({"n1", "n0"});
    if (lookup[0] == 2) EXPECT_TRUE(Exists(*service, "s1"));
    if (lookup[0] >= 1) {
        EXPECT_TRUE(Exists(*service, "k1"));
        EXPECT_TRUE(Exists(*service, "k0"));
    }
    if (lookup[1] >= 1) EXPECT_TRUE(Exists(*service, "k0"));
    LOG(INFO) << "lookup=" << lookup[0] << "," << lookup[1]
              << " fillers_left=" << fillers_left;
}

TEST_F(MasterServiceSnapshotTest, MemoryPressureEvictsSnapshotsByDefault) {
    // No capacity ratio: only the high watermark (50%) drives eviction.
    auto service = MakeService(/*lease_ttl_ms=*/0, /*high_watermark=*/0.5,
                               /*eviction_ratio=*/0.1);
    for (int i = 0; i < 12; ++i) {
        const std::string key = "k" + std::to_string(i);
        ASSERT_TRUE(Put(*service, key));
        const std::string id = "n" + std::to_string(i);
        ASSERT_TRUE(Commit(*service, id, "", {key}));
    }
    ASSERT_TRUE(WaitFor([&] {
        return MasterServiceTestPeer::SegmentManager(*service)
                   .GetMemoryUsage()
                   .used_ratio() <= 0.5;
    }));
    auto stats = service->GetSnapshotStats();
    EXPECT_GT(stats.evict_leaf, 0u);
    EXPECT_LT(stats.nodes, 12u);
    // Oldest first.
    auto removed = service->SnapshotRemovedSince(0).removed;
    ASSERT_FALSE(removed.empty());
    EXPECT_EQ(removed.front(), "n0");
}

TEST_F(MasterServiceSnapshotTest, LostObjectsInvalidateDependents) {
    auto service = MakeService();
    // A second segment whose loss takes some objects with it.
    auto lost_segment = PrepareSimpleSegment(
        *service, "lost_segment", kDefaultSegmentBase + kSegmentSize * 2,
        kSegmentSize);
    PutAll(*service, {"a", "s_root", "c", "s_mid", "d", "s_leaf", "e"}, kSmall,
           "snap_segment");
    ASSERT_TRUE(Put(*service, "b_lost", kSmall, "lost_segment"));
    ASSERT_TRUE(Put(*service, "s_sib_lost", kSmall, "lost_segment"));
    //   root {a} -> mid {c} -> leaf {d}
    //                        -> sib  {e}, state on the lost segment
    //   other {b_lost} (root)
    ASSERT_TRUE(Commit(*service, "root", "", {"a"}, {"s_root"}));
    ASSERT_TRUE(Commit(*service, "mid", "root", {"c"}, {"s_mid"}));
    ASSERT_TRUE(Commit(*service, "leaf", "mid", {"d"}, {"s_leaf"}));
    ASSERT_TRUE(Commit(*service, "sib", "mid", {"e"}, {"s_sib_lost"}));
    ASSERT_TRUE(Commit(*service, "other", "", {"b_lost"}, {}));
    ASSERT_TRUE(Exists(*service, "b_lost"));

    ASSERT_TRUE(service->UnmountSegment(lost_segment.segment_id,
                                        lost_segment.client_id));
    // "sib" lost its state (a leaf: freed); "other" lost its KV (freed).
    // The unmount sweep that erases the objects may run asynchronously.
    EXPECT_TRUE(WaitFor([&] {
        return service->SnapshotLookup(
                   {"leaf", "sib", "mid", "root", "other"}) ==
               std::vector<int>({2, 0, 2, 2, 0});
    }));
    EXPECT_FALSE(Exists(*service, "e"));  // freed with "sib"
    EXPECT_EQ(service->SnapshotRemovedSince(0).removed.size(), 2u);
    EXPECT_EQ(service->GetSnapshotStats().lost_object_drops, 2u);
    // The surviving refcounts match the table.
    for (const char* key : {"a", "c", "d", "s_root", "s_mid", "s_leaf"}) {
        EXPECT_EQ(Refs(*service, key), 1u) << key;
    }
}

TEST_F(MasterServiceSnapshotTest, ConcurrentCommitsAndRemoves) {
    auto service = MakeService();
    constexpr int kThreads = 8;
    constexpr int kRounds = 50;
    const std::vector<std::string> prefix = {"p0", "p1", "p2", "p3"};
    for (const auto& key : prefix) ASSERT_TRUE(Put(*service, key, kSmall));
    for (int t = 0; t < kThreads; ++t) {
        for (int r = 0; r < kRounds; ++r) {
            const std::string own =
                "t" + std::to_string(t) + "_" + std::to_string(r);
            ASSERT_TRUE(Put(*service, own, kSmall));
            ASSERT_TRUE(Put(*service, "s" + own, kSmall));
        }
    }
    // An anchor node holds the shared prefix throughout.
    ASSERT_TRUE(Commit(*service, "anchor", "", prefix));

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            // Each thread grows a chain under the anchor, dropping the
            // previous node's state as it goes (KV-only interior nodes).
            std::string previous = "anchor";
            std::vector<std::string> chain;
            for (int r = 0; r < kRounds; ++r) {
                const std::string own =
                    "t" + std::to_string(t) + "_" + std::to_string(r);
                const std::string id = "S" + own;
                if (!Commit(*service, id, previous, {own}, {"s" + own})) {
                    ++failures;
                }
                if (service->SnapshotLookup({id}) != std::vector<int>{2}) {
                    ++failures;
                }
                if (previous != "anchor" &&
                    service->SnapshotRemove({previous}) !=
                        std::vector<int>{0}) {
                    ++failures;
                }
                previous = id;
            }
            // Removing the leaf cascades the whole state-less chain away.
            if (service->SnapshotRemove({previous}) != std::vector<int>{0}) {
                ++failures;
            }
        });
    }
    for (auto& thread : threads) thread.join();
    EXPECT_EQ(failures.load(), 0);

    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.nodes, 1u);
    EXPECT_EQ(stats.referenced_objects, prefix.size());
    for (int t = 0; t < kThreads; ++t) {
        for (int r = 0; r < kRounds; ++r) {
            const std::string own =
                "t" + std::to_string(t) + "_" + std::to_string(r);
            EXPECT_FALSE(Exists(*service, own));
            EXPECT_FALSE(Exists(*service, "s" + own));
        }
    }
    for (const auto& key : prefix) EXPECT_TRUE(Exists(*service, key));
    EXPECT_EQ(service->SnapshotRemove({"anchor"}), std::vector<int>({0}));
    for (const auto& key : prefix) EXPECT_FALSE(Exists(*service, key));
}

TEST_F(MasterServiceSnapshotTest, UnreferencedObjectsAreEvictedBeforeStates) {
    // Watermark 50% of 16 MiB, eviction ratio 10%.
    auto service = MakeService(/*lease_ttl_ms=*/0, /*high_watermark=*/0.5,
                               /*eviction_ratio=*/0.1);
    // 6 MiB held by three nodes with state.
    for (int i = 0; i < 3; ++i) {
        const std::string n = std::to_string(i);
        PutAll(*service, {"k" + n, "s" + n});
        ASSERT_TRUE(Commit(*service, "n" + n, "", {"k" + n}, {"s" + n}));
    }
    // Unreferenced fillers push usage past the watermark; evicting them
    // relieves it, so no node loses its state.
    for (int i = 0; i < 6; ++i) {
        ASSERT_TRUE(Put(*service, "filler_" + std::to_string(i)));
    }
    ASSERT_TRUE(WaitFor([&] {
        return MasterServiceTestPeer::SegmentManager(*service)
                   .GetMemoryUsage()
                   .used_ratio() <= 0.5;
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    EXPECT_EQ(service->SnapshotLookup({"n0", "n1", "n2"}),
              std::vector<int>({2, 2, 2}));
    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.evict_leaf + stats.evict_state_only, 0u);
    EXPECT_EQ(stats.snapshot_evict_bytes, 0u);
    EXPECT_GT(stats.object_evict_bytes, 0u);

    // Once object eviction frees nothing more, states go, oldest first.
    for (int i = 3; i < 6; ++i) {
        const std::string n = std::to_string(i);
        Put(*service, "k" + n);
        Put(*service, "s" + n);
        Commit(*service, "n" + n, "", {"k" + n}, {"s" + n});
    }
    ASSERT_TRUE(WaitFor([&] {
        return service->GetSnapshotStats().snapshot_evict_bytes > 0;
    }));
    stats = service->GetSnapshotStats();
    EXPECT_GT(stats.nodes_with_state, 0u);
    // n0 was touched by the lookup above: n1 is the oldest.
    EXPECT_EQ(service->SnapshotRemovedSince(0).removed.front(), "n1");
}

namespace {

// A namespace whose engine writes its snapshot objects under "eng@".
SnapshotNamespaceSpec PendingSpec() {
    return SnapshotNamespaceSpec{.model_key = "m",
                                 .ns = "ns",
                                 .granularity = 16,
                                 .hash_block_size = 16,
                                 .hash_algo = "sha256_cbor",
                                 .none_hash = "0a0b0c0d",
                                 .lookahead = 0,
                                 .resume = "state",
                                 .key_prefixes = {"eng@"}};
}

}  // namespace

TEST_F(MasterServiceSnapshotTest, PendingObjectsSurviveObjectEvictionUntilCommit) {
    // The race: a connector put its blocks (PutEnd grants no lease) and has
    // not committed yet when an eviction round runs under pressure.
    auto service = MakeService(/*lease_ttl_ms=*/0, /*high_watermark=*/0.5,
                               /*eviction_ratio=*/0.1);
    ASSERT_TRUE(service->SnapshotRegister(PendingSpec()));
    std::vector<std::string> keys;
    for (int i = 0; i < 10; ++i) keys.push_back("eng@k" + std::to_string(i));
    PutAll(*service, keys);  // 10 of 16 MiB: past the 50% watermark
    ASSERT_TRUE(WaitFor([&] {
        return service->GetSnapshotStats().ext->pending_skips > 0;
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    auto ext = *service->GetSnapshotStats().ext;
    EXPECT_EQ(ext.pending_objects, 10u);
    EXPECT_EQ(ext.pending_bytes, 10 * kBlock);
    EXPECT_EQ(service->GetSnapshotStats().object_evict_bytes, 0u);
    // Every block is still there: the commit succeeds.
    ASSERT_TRUE(Commit(*service, "n", "",
                       std::vector<std::string>(keys.begin(), keys.end() - 1),
                       {keys.back()}));
    ext = *service->GetSnapshotStats().ext;
    EXPECT_EQ(ext.pending_objects, 0u);
    EXPECT_EQ(ext.pending_bytes, 0u);
    EXPECT_EQ(ext.orphan_expired, 0u);
    // Managed space is then reclaimed through the snapshot LRU.
    ASSERT_TRUE(WaitFor([&] {
        return service->GetSnapshotStats().snapshot_evict_bytes > 0;
    }));
    EXPECT_EQ(service->SnapshotLookup({"n"}), std::vector<int>({0}));
}

TEST_F(MasterServiceSnapshotTest, ObjectsOutsideKeyPrefixesEvictAsBefore) {
    auto service = MakeService(/*lease_ttl_ms=*/0, /*high_watermark=*/0.5,
                               /*eviction_ratio=*/0.1);
    ASSERT_TRUE(service->SnapshotRegister(PendingSpec()));
    for (int i = 0; i < 10; ++i) {
        ASSERT_TRUE(Put(*service, "other@k" + std::to_string(i)));
    }
    ASSERT_TRUE(WaitFor([&] {
        return MasterServiceTestPeer::SegmentManager(*service)
                   .GetMemoryUsage()
                   .used_ratio() <= 0.5;
    }));
    const auto stats = service->GetSnapshotStats();
    EXPECT_GT(stats.object_evict_bytes, 0u);
    EXPECT_EQ(stats.ext->pending_objects, 0u);
    EXPECT_EQ(stats.ext->pending_skips, 0u);
}

TEST_F(MasterServiceSnapshotTest, UncommittedPendingObjectsExpire) {
    FLAGS_snapshot_pending_timeout_ms = 300;
    auto service = MakeService(/*lease_ttl_ms=*/0, /*high_watermark=*/0.5,
                               /*eviction_ratio=*/0.1);
    ASSERT_TRUE(service->SnapshotRegister(PendingSpec()));
    for (int i = 0; i < 10; ++i) {
        ASSERT_TRUE(Put(*service, "eng@orphan" + std::to_string(i)));
    }
    // Kept at first, then ordinary unreferenced objects.
    ASSERT_TRUE(WaitFor([&] {
        return service->GetSnapshotStats().ext->pending_skips > 0;
    }));
    ASSERT_TRUE(WaitFor([&] {
        return MasterServiceTestPeer::SegmentManager(*service)
                   .GetMemoryUsage()
                   .used_ratio() <= 0.5;
    }));
    const auto ext = *service->GetSnapshotStats().ext;
    EXPECT_GT(ext.orphan_expired, 0u);
    EXPECT_LT(ext.pending_objects, 10u);
    EXPECT_GT(service->GetSnapshotStats().object_evict_bytes, 0u);
}

TEST_F(MasterServiceSnapshotTest, KeyPrefixesAccumulateAcrossRegistrations) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(PendingSpec()));
    auto more = PendingSpec();
    more.key_prefixes = {"eng@", "eng2@"};
    EXPECT_EQ(service->SnapshotRegister(more), true);
    EXPECT_EQ(service->SnapshotRegister(more), false);
    EXPECT_EQ(service->SnapshotRegistry("m")[0].key_prefixes,
              std::vector<std::string>({"eng@", "eng2@"}));
    ASSERT_TRUE(Put(*service, "eng2@x", kSmall));
    ASSERT_TRUE(Put(*service, "eng3@x", kSmall));
    EXPECT_EQ(service->GetSnapshotStats().ext->pending_objects, 1u);
    // Erasing a pending object drops its mark.
    ASSERT_TRUE(service->Remove("eng2@x", TenantId::Default()).has_value());
    EXPECT_EQ(service->GetSnapshotStats().ext->pending_objects, 0u);
}

TEST_F(MasterServiceSnapshotTest, OrphanChurnDoesNotStallSnapshotEviction) {
    // Snapshots hold usage past the watermark while writers keep leaving
    // small unreferenced objects behind (partial batch puts that fail on
    // allocation). Evicting those every round must not starve snapshot
    // eviction: usage has to come back under the watermark.
    auto service = MakeService(/*lease_ttl_ms=*/0, /*high_watermark=*/0.5,
                               /*eviction_ratio=*/0.1);
    std::atomic<bool> stop{false};
    std::thread orphans([&] {
        for (int i = 0; !stop.load(); ++i) {
            Put(*service, "orphan_" + std::to_string(i), kSmall);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    // 12 MiB of 16 referenced: 75% > 50% watermark.
    for (int i = 0; i < 12; ++i) {
        const std::string n = std::to_string(i);
        ASSERT_TRUE(Put(*service, "k" + n));
        ASSERT_TRUE(Commit(*service, "n" + n, "", {"k" + n}));
    }
    const bool relieved = WaitFor([&] {
        return MasterServiceTestPeer::SegmentManager(*service)
                   .GetMemoryUsage()
                   .used_ratio() <= 0.5;
    });
    stop = true;
    orphans.join();
    EXPECT_TRUE(relieved);
    EXPECT_GT(service->GetSnapshotStats().evict_leaf, 0u);
}

TEST_F(MasterServiceSnapshotTest, CommitOnAnotherTenantsNodeIsRejected) {
    MasterService service(MakeStrictTenantConfig({"tenant-a", "tenant-b"}));
    client_id_ = PrepareSimpleSegment(service, "snap_segment",
                                      kDefaultSegmentBase, kSegmentSize)
                     .client_id;
    const TenantId a("tenant-a");
    const TenantId b("tenant-b");
    auto put = [&](const TenantId& tenant, const std::string& key) {
        ReplicateConfig rc;
        rc.replica_num = 1;
        ASSERT_TRUE(service.PutStart(client_id_, key, tenant, kSmall, rc));
        ASSERT_TRUE(
            service.PutEnd(client_id_, key, tenant, ReplicaType::MEMORY));
    };
    put(a, "k");
    put(a, "k2");
    put(a, "s");
    put(b, "k");
    put(b, "s");
    auto refs = [&](const TenantId& tenant, const std::string& key) {
        auto all = service.SnapshotObjectRefsForTest();
        auto it = all.find(tenant.MakeScopedKey(key));
        return it == all.end() ? 0u : it->second;
    };
    // A KV-only node of tenant a (its state removed, kept for its child):
    // b may neither touch nor complete it.
    ASSERT_TRUE(service.SnapshotCommit("n", "", {"k"}, {}, "", a));
    ASSERT_TRUE(service.SnapshotCommit("child", "n", {"k2"}, {}, "", a));
    ASSERT_EQ(service.SnapshotRemove({"n"}), std::vector<int>({0}));
    auto attach = service.SnapshotCommit("n", "", {"k"}, {"s"}, "", b);
    ASSERT_FALSE(attach.has_value());
    EXPECT_EQ(attach.error(), ErrorCode::OBJECT_ALREADY_EXISTS);
    EXPECT_EQ(refs(b, "s"), 0u);
    EXPECT_EQ(service.SnapshotLookup({"n"}), std::vector<int>({1}));
    // a attaches its own state; b's touch is rejected too.
    ASSERT_TRUE(service.SnapshotCommit("n", "", {"k"}, {"s"}, "", a));
    EXPECT_EQ(refs(a, "s"), 1u);
    EXPECT_FALSE(service.SnapshotCommit("n", "", {"k"}, {}, "", b));
    EXPECT_EQ(service.GetSnapshotStats().commit_rejects_tenant, 2u);
    EXPECT_EQ(service.SnapshotLookup({"n"}), std::vector<int>({2}));
}

TEST_F(MasterServiceSnapshotTest, PendingFreeSparesAnObjectThatReusedTheKey) {
    auto service = MakeService(/*lease_ttl_ms=*/300);
    ASSERT_TRUE(Put(*service, "a", kSmall));
    ASSERT_TRUE(Commit(*service, "n", "", {"a"}));
    // A read lease makes the free wait.
    ASSERT_TRUE(service->ExistKey("a", TenantId::Default()).value());
    EXPECT_EQ(service->SnapshotRemove({"n"}), std::vector<int>({0}));
    ASSERT_TRUE(Exists(*service, "a"));
    // Upsert writes a new value under the same key before the lease ends.
    ReplicateConfig rc;
    rc.replica_num = 1;
    ASSERT_TRUE(service->UpsertStart(client_id_, "a", TenantId::Default(),
                                     kSmall, rc));
    ASSERT_TRUE(service->UpsertEnd(client_id_, "a", TenantId::Default(),
                                   ReplicaType::MEMORY));
    // The delayed free must not delete the new value.
    std::this_thread::sleep_for(std::chrono::milliseconds(900));
    EXPECT_TRUE(Exists(*service, "a"));
}

TEST_F(MasterServiceSnapshotTest, OversizedNodesAreRejected) {
    auto service = MakeService();
    PutAll(*service, {"a"}, kSmall);
    // Ids are OpLog object keys: at most 4096 bytes.
    auto too_long = Commit(*service, std::string(4097, 'x'), "", {"a"});
    ASSERT_FALSE(too_long.has_value());
    EXPECT_EQ(too_long.error(), ErrorCode::INVALID_PARAMS);
    // A node record over the 10 MiB OpLog entry, checked before any key.
    std::vector<std::string> keys;
    for (int i = 0; i < 3000; ++i) {
        keys.push_back(std::to_string(i) + std::string(4000, 'k'));
    }
    auto too_big = Commit(*service, "big", "", keys);
    ASSERT_FALSE(too_big.has_value());
    EXPECT_EQ(too_big.error(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(service->GetSnapshotStats().commit_rejects_size, 2u);
    EXPECT_EQ(service->GetSnapshotStats().nodes, 0u);
    EXPECT_EQ(Refs(*service, "a"), 0u);
    EXPECT_TRUE(Commit(*service, std::string(4096, 'x'), "", {"a"}));
}

TEST_F(MasterServiceSnapshotTest, RemovedSinceReportsEpochAndGaps) {
    FLAGS_snapshot_lru_capacity_ratio = 2.0 / 16.0;
    auto service = MakeService();
    PutAll(*service, {"k0", "s0", "k1", "s1"});
    ASSERT_TRUE(Commit(*service, "n0", "", {"k0"}, {"s0"}));
    ASSERT_TRUE(Commit(*service, "n1", "", {"k1"}, {"s1"}));
    ASSERT_TRUE(WaitFor(
        [&] { return service->GetSnapshotStats().evict_leaf == 1u; }));
    auto all = service->SnapshotRemovedSince(0);
    EXPECT_EQ(all.removed, std::vector<std::string>({"n0"}));
    EXPECT_EQ(all.cursor, 1u);
    EXPECT_FALSE(all.truncated);
    EXPECT_NE(all.epoch, 0u);
    EXPECT_EQ(all.epoch, service->GetSnapshotStats().removed_log_epoch);
    // Caught up: nothing new, no gap.
    auto next = service->SnapshotRemovedSince(all.cursor);
    EXPECT_TRUE(next.removed.empty());
    EXPECT_FALSE(next.truncated);
    // A cursor from another log (e.g. before a failover) is a gap.
    auto stale = service->SnapshotRemovedSince(1000);
    EXPECT_TRUE(stale.truncated);
    EXPECT_EQ(stale.cursor, 1u);
    // Another master has another epoch.
    auto other = MakeService();
    EXPECT_NE(other->SnapshotRemovedSince(0).epoch, all.epoch);
}


// ---------------------------------------------------------------------------
// Router queries: namespace registry and snapshot_match.
// ---------------------------------------------------------------------------

namespace {

std::string Hex(const std::string& raw) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string out;
    for (unsigned char c : raw) {
        out.push_back(kDigits[c >> 4]);
        out.push_back(kDigits[c & 0xf]);
    }
    return out;
}

// `n` raw block hashes; prefixes with the same `tag` up to `diverge_at`
// share them (hash i of tag t: bytes {t, i}).
std::vector<std::string> Hashes(int n, char tag = 'a', int diverge_at = -1,
                                char other = 'z') {
    std::vector<std::string> out;
    for (int i = 0; i < n; ++i) {
        const char t = diverge_at >= 0 && i >= diverge_at ? other : tag;
        out.push_back(std::string{t, static_cast<char>(i), '\x00', '\xff'});
    }
    return out;
}

// The connector's id: ns + "/" + hex(block_hashes[pos / hbs - 1]).
std::string SnapId(const std::string& ns, const std::vector<std::string>& h,
                   uint64_t pos, uint64_t hbs) {
    return ns + "/" + Hex(h[pos / hbs - 1]);
}

// Test hashes are 4 bytes (Hashes()), so is the engine's NONE_HASH here.
constexpr const char* kAlgo = "sha256_cbor";
constexpr const char* kNoneHash = "0a0b0c0d";

SnapshotNamespaceSpec Spec(const std::string& model, const std::string& ns,
                           uint32_t granularity, uint32_t hbs,
                           uint32_t lookahead = 0,
                           const std::string& resume = "state") {
    return SnapshotNamespaceSpec{.model_key = model,
                                 .ns = ns,
                                 .granularity = granularity,
                                 .hash_block_size = hbs,
                                 .hash_algo = kAlgo,
                                 .none_hash = kNoneHash,
                                 .lookahead = lookahead,
                                 .resume = resume};
}

// A router's match key with the registered hash identity.
SnapshotMatchKey Key(const std::string& model, uint32_t hbs = 16) {
    return SnapshotMatchKey{.model_key = model,
                            .hash_algo = kAlgo,
                            .hash_block_size = hbs,
                            .none_hash = kNoneHash};
}

}  // namespace

TEST_F(MasterServiceSnapshotTest, RegisterIsIdempotentAndRejectsConflicts) {
    auto service = MakeService();
    EXPECT_EQ(service->SnapshotRegister(Spec("m", "nsA", 32, 16)), true);
    EXPECT_EQ(service->SnapshotRegister(Spec("m", "nsA", 32, 16)), false);
    // Same namespace, other parameters (under any model key).
    EXPECT_EQ(service->SnapshotRegister(Spec("m", "nsA", 16, 16)).error(),
              ErrorCode::SNAPSHOT_REGISTRY_CONFLICT);
    EXPECT_EQ(
        service->SnapshotRegister(Spec("m2", "nsA", 32, 16, 1)).error(),
        ErrorCode::SNAPSHOT_REGISTRY_CONFLICT);
    // A model key hashes prompts once: one hash block size.
    EXPECT_EQ(service->SnapshotRegister(Spec("m", "nsB", 32, 32)).error(),
              ErrorCode::SNAPSHOT_REGISTRY_CONFLICT);
    // Another pool of the same model (e.g. another TP) and an alias key.
    EXPECT_EQ(service->SnapshotRegister(Spec("m", "nsC", 16, 16)), true);
    EXPECT_EQ(service->SnapshotRegister(Spec("m2", "nsA", 32, 16)), true);
    for (const auto& bad :
         {Spec("m", "nsD", 24, 16), Spec("m", "nsD", 0, 16),
          Spec("m", "nsD", 16, 0), Spec("", "nsD", 16, 16),
          Spec("m", "", 16, 16), Spec("m", "nsD", 16, 16, 0, "foo")}) {
        EXPECT_EQ(service->SnapshotRegister(bad).error(),
                  ErrorCode::INVALID_PARAMS);
    }
    const auto registry = service->SnapshotRegistry("m");
    ASSERT_EQ(registry.size(), 2u);
    EXPECT_EQ(registry[0], Spec("m", "nsA", 32, 16));
    EXPECT_EQ(registry[1], Spec("m", "nsC", 16, 16));
    EXPECT_EQ(service->SnapshotRegistry("").size(), 3u);
    EXPECT_TRUE(service->SnapshotRegistry("nope").empty());
    EXPECT_EQ(service->GetSnapshotStats().ext->registered_namespaces, 3u);
}

TEST_F(MasterServiceSnapshotTest, MatchBlockAlignedFindsDeepestWithState) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "ns", 16, 16)));
    const auto h = Hashes(8);  // 128 tokens
    PutAll(*service, {"k16", "k32", "k48", "s16", "s48"}, kSmall);
    ASSERT_TRUE(Commit(*service, SnapId("ns", h, 16, 16), "", {"k16"},
                       {"s16"}));
    ASSERT_TRUE(Commit(*service, SnapId("ns", h, 48, 16),
                       SnapId("ns", h, 16, 16), {"k32", "k48"}, {"s48"}));

    auto r = service->SnapshotMatch(Key("m"), h, false, 129);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->m_tokens, 48u);
    EXPECT_EQ(r->snapshot_id, SnapId("ns", h, 48, 16));
    EXPECT_EQ(r->ns, "ns");
    EXPECT_EQ(r->checked, 6u);  // 128, 112, 96, 80, 64, 48
    EXPECT_EQ(r->epoch, service->SnapshotRemovedSince(0).epoch);
    // The last token is always recomputed: 48 tokens resume at most at 32.
    r = service->SnapshotMatch(Key("m"), h, false, 48);
    EXPECT_EQ(r->m_tokens, 16u);
    EXPECT_EQ(r->checked, 2u);
    // Hex hashes (HTTP) give the same answer.
    std::vector<std::string> hex;
    for (const auto& x : h) hex.push_back(Hex(x));
    auto rh = service->SnapshotMatch(Key("m"), hex, true, 129);
    EXPECT_EQ(rh->m_tokens, 48u);
    EXPECT_EQ(rh->snapshot_id, SnapId("ns", h, 48, 16));
    // Nothing hashed, nothing matched.
    r = service->SnapshotMatch(Key("m"), {}, false, 100);
    EXPECT_EQ(r->m_tokens, 0u);
    EXPECT_EQ(r->checked, 0u);
    EXPECT_TRUE(r->snapshot_id.empty());
    // An unknown model key is an error, not a miss.
    EXPECT_EQ(service->SnapshotMatch(Key("other"), h, false, 129).error(),
              ErrorCode::SNAPSHOT_MODEL_NOT_REGISTERED);
    const auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.ext->matches, 4u);
    EXPECT_EQ(stats.ext->match_hits, 3u);
    EXPECT_EQ(stats.ext->match_ids, 6u + 2u + 6u);
}

TEST_F(MasterServiceSnapshotTest, RegisterPinsOneHashIdentityPerModelKey) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "nsA", 32, 16)));
    auto other_algo = Spec("m", "nsB", 32, 16);
    other_algo.hash_algo = "sha256";
    auto other_seed = Spec("m", "nsB", 32, 16);
    other_seed.none_hash = "0a0b0c0e";
    for (const auto& spec : {other_algo, other_seed}) {
        EXPECT_EQ(service->SnapshotRegister(spec).error(),
                  ErrorCode::SNAPSHOT_REGISTRY_CONFLICT);
    }
    // Another model key may use another identity.
    other_algo.model_key = "m2";
    EXPECT_TRUE(service->SnapshotRegister(other_algo));
    for (const char* none_hash : {"", "0A0B", "abc", "zz"}) {
        auto bad = Spec("m3", "nsC", 16, 16);
        bad.none_hash = none_hash;
        EXPECT_EQ(service->SnapshotRegister(bad).error(),
                  ErrorCode::INVALID_PARAMS)
            << none_hash;
    }
    auto no_algo = Spec("m3", "nsC", 16, 16);
    no_algo.hash_algo = "";
    EXPECT_EQ(service->SnapshotRegister(no_algo).error(),
              ErrorCode::INVALID_PARAMS);
}

TEST_F(MasterServiceSnapshotTest, MatchWithAnotherHashIdentityIsExplicit) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "ns", 16, 16)));
    const auto h = Hashes(4);
    PutAll(*service, {"k", "s"}, kSmall);
    ASSERT_TRUE(Commit(*service, SnapId("ns", h, 32, 16), "", {"k"}, {"s"}));
    ASSERT_EQ(service->SnapshotMatch(Key("m"), h, false, 100)->m_tokens, 32u);

    auto algo = Key("m");
    algo.hash_algo = "sha256";
    auto block = Key("m", 32);
    auto seed = Key("m");
    seed.none_hash = "0a0b0c0e";
    for (const auto& key : {algo, block, seed}) {
        auto r = service->SnapshotMatch(key, h, false, 100);
        ASSERT_TRUE(r);
        EXPECT_TRUE(r->hash_mismatch);
        EXPECT_EQ(r->m_tokens, 0u);
        EXPECT_EQ(r->checked, 0u);
        // The registered identity, to debug the router.
        EXPECT_EQ(r->hash_algo, kAlgo);
        EXPECT_EQ(r->hash_block_size, 16u);
        EXPECT_EQ(r->none_hash, kNoneHash);
    }
    auto ok = service->SnapshotMatch(Key("m"), h, false, 100);
    EXPECT_FALSE(ok->hash_mismatch);
    EXPECT_EQ(ok->hash_algo, kAlgo);
    // Hashes are as long as NONE_HASH (truncated or hex-as-bytes: error).
    auto short_h = h;
    short_h[1].pop_back();
    EXPECT_EQ(service->SnapshotMatch(Key("m"), short_h, false, 100).error(),
              ErrorCode::INVALID_PARAMS);
    std::vector<std::string> hex;
    for (const auto& x : h) hex.push_back(Hex(x));
    EXPECT_EQ(service->SnapshotMatch(Key("m"), hex, false, 100).error(),
              ErrorCode::INVALID_PARAMS);
    // An incomplete key is an error too.
    auto incomplete = Key("m");
    incomplete.none_hash.clear();
    EXPECT_EQ(service->SnapshotMatch(incomplete, h, false, 100).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(service->GetSnapshotStats().ext->match_hash_mismatches, 3u);
}

TEST_F(MasterServiceSnapshotTest, MatchBuildsIdsFromWholeSha256Hashes) {
    // 32-byte hashes (sha256 / sha256_cbor): the id carries all 64 hex
    // digits, as the connector's.
    auto service = MakeService();
    auto spec = Spec("m", "ns", 16, 16);
    spec.none_hash.clear();
    std::vector<std::string> h;
    for (int i = 0; i < 3; ++i) {
        std::string x;
        for (int b = 0; b < 32; ++b) x.push_back(static_cast<char>(i * 32 + b));
        h.push_back(x);
    }
    for (int b = 0; b < 32; ++b) spec.none_hash += "ee";
    ASSERT_TRUE(service->SnapshotRegister(spec));
    PutAll(*service, {"k", "s"}, kSmall);
    const std::string id = "ns/" + Hex(h[1]);
    ASSERT_EQ(id.size(), 3u + 64u);
    ASSERT_TRUE(Commit(*service, id, "", {"k"}, {"s"}));
    auto key = Key("m");
    key.none_hash = spec.none_hash;
    auto r = service->SnapshotMatch(key, h, false, 49);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->m_tokens, 32u);
    EXPECT_EQ(r->snapshot_id, id);
}

TEST_F(MasterServiceSnapshotTest, MatchPmuGranularityAndLookahead) {
    // Hash blocks of 4 tokens, checkpoints every 8, 3 lookahead tokens.
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "pmu", 8, 4, 3)));
    const auto h = Hashes(10);  // 40 tokens
    PutAll(*service, {"k8", "k24", "k32", "s8", "s24", "s32"}, kSmall);
    ASSERT_TRUE(Commit(*service, SnapId("pmu", h, 8, 4), "", {"k8"}, {"s8"}));
    ASSERT_TRUE(Commit(*service, SnapId("pmu", h, 24, 4),
                       SnapId("pmu", h, 8, 4), {"k24"}, {"s24"}));
    ASSERT_TRUE(Commit(*service, SnapId("pmu", h, 32, 4),
                       SnapId("pmu", h, 24, 4), {"k32"}, {"s32"}));
    // limit = num_tokens - max(1, lookahead), floored to 8.
    for (auto [num_tokens, expected] :
         std::vector<std::pair<uint64_t, uint64_t>>{
             {36, 32}, {35, 32}, {34, 24}, {27, 24}, {26, 8}, {11, 8},
             {10, 0}, {1000, 32}}) {
        auto r = service->SnapshotMatch(Key("m", 4), h, false, num_tokens);
        ASSERT_TRUE(r);
        EXPECT_EQ(r->m_tokens, expected) << num_tokens;
        if (expected > 0) {
            EXPECT_EQ(r->snapshot_id, SnapId("pmu", h, expected, 4));
        }
    }
    // 1000 tokens: hashes cover 40, so the deepest probe is 40.
    EXPECT_EQ(service->SnapshotMatch(Key("m", 4), h, false, 1000)->checked, 2u);
    EXPECT_EQ(SnapshotTable::MaxResumePosition(36, 40, 8, 3), 32u);
    EXPECT_EQ(SnapshotTable::MaxResumePosition(36, 40, 8, 0), 32u);
    EXPECT_EQ(SnapshotTable::MaxResumePosition(33, 40, 8, 0), 32u);
    EXPECT_EQ(SnapshotTable::MaxResumePosition(32, 40, 8, 0), 24u);
}

TEST_F(MasterServiceSnapshotTest, MatchFallsBackPastInteriorWithoutState) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "ns", 16, 16)));
    const auto h = Hashes(8);
    // Same first 32 tokens, then another continuation.
    const auto other = Hashes(8, 'a', /*diverge_at=*/2);
    PutAll(*service, {"k16", "k32", "k48", "s16", "s32", "s48"}, kSmall);
    ASSERT_TRUE(Commit(*service, SnapId("ns", h, 16, 16), "", {"k16"},
                       {"s16"}));
    ASSERT_TRUE(Commit(*service, SnapId("ns", h, 32, 16),
                       SnapId("ns", h, 16, 16), {"k32"}, {"s32"}));
    ASSERT_TRUE(Commit(*service, SnapId("ns", h, 48, 16),
                       SnapId("ns", h, 32, 16), {"k48"}, {"s48"}));
    // The interior node at 32 loses its state, stays as KV for 48.
    EXPECT_EQ(service->SnapshotRemove({SnapId("ns", h, 32, 16)}),
              std::vector<int>({0}));
    EXPECT_EQ(service->SnapshotMatch(Key("m"), h, false, 100)->m_tokens, 48u);
    auto r = service->SnapshotMatch(Key("m"), other, false, 100);
    EXPECT_EQ(r->m_tokens, 16u);
    EXPECT_EQ(r->snapshot_id, SnapId("ns", h, 16, 16));
    EXPECT_EQ(r->checked, 6u);  // 96 .. 16
}

TEST_F(MasterServiceSnapshotTest, MatchIsReadOnly) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "ns", 16, 16)));
    const auto a = Hashes(2, 'a');
    const auto b = Hashes(2, 'b');
    PutAll(*service, {"ka", "kb", "sa", "sb"}, kSmall);
    const std::string id_a = SnapId("ns", a, 16, 16);
    const std::string id_b = SnapId("ns", b, 16, 16);
    ASSERT_TRUE(Commit(*service, id_a, "", {"ka"}, {"sa"}));
    ASSERT_TRUE(Commit(*service, id_b, "", {"kb"}, {"sb"}));
    const std::vector<std::string> lru_before{id_a, id_b};  // LRU first
    ASSERT_EQ(service->ExportSnapshotTable().lru, lru_before);
    const auto lookups = service->GetSnapshotStats().lookups;
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(service->SnapshotMatch(Key("m"), a, false, 17)->m_tokens, 16u);
    }
    EXPECT_EQ(service->ExportSnapshotTable().lru, lru_before);
    EXPECT_EQ(service->GetSnapshotStats().lookups, lookups);
    // A lookup does touch.
    EXPECT_EQ(service->SnapshotLookup({id_a}), std::vector<int>({2}));
    EXPECT_EQ(service->ExportSnapshotTable().lru,
              std::vector<std::string>({id_b, id_a}));
}

TEST_F(MasterServiceSnapshotTest, MatchTakesDeepestAcrossNamespaces) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "tp2", 32, 16)));
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "tp4", 16, 16)));
    const auto h = Hashes(8);
    PutAll(*service, {"a32", "b48", "a64", "b64", "sa32", "sb48", "sa64",
                      "sb64"},
           kSmall);
    ASSERT_TRUE(Commit(*service, SnapId("tp2", h, 32, 16), "", {"a32"},
                       {"sa32"}));
    ASSERT_TRUE(Commit(*service, SnapId("tp4", h, 48, 16), "", {"b48"},
                       {"sb48"}));
    auto r = service->SnapshotMatch(Key("m"), h, false, 100);
    EXPECT_EQ(r->m_tokens, 48u);
    EXPECT_EQ(r->ns, "tp4");
    EXPECT_EQ(r->snapshot_id, SnapId("tp4", h, 48, 16));
    ASSERT_TRUE(Commit(*service, SnapId("tp2", h, 64, 16),
                       SnapId("tp2", h, 32, 16), {"a64"}, {"sa64"}));
    ASSERT_TRUE(Commit(*service, SnapId("tp4", h, 64, 16),
                       SnapId("tp4", h, 48, 16), {"b64"}, {"sb64"}));
    // A tie goes to the earlier registration.
    r = service->SnapshotMatch(Key("m"), h, false, 100);
    EXPECT_EQ(r->m_tokens, 64u);
    EXPECT_EQ(r->ns, "tp2");
    // tp2 probes 96, 64; tp4 only what could beat 64: 96, 80.
    EXPECT_EQ(r->checked, 4u);
}

TEST_F(MasterServiceSnapshotTest, KvPrefixResolvesThroughAliases) {
    auto service = MakeService();
    ASSERT_TRUE(
        service->SnapshotRegister(Spec("m", "kv", 16, 16, 0, "kv_prefix")));
    const auto h = Hashes(10);
    const auto other = Hashes(10, 'a', /*diverge_at=*/2);  // shares 32
    auto id = [](const std::vector<std::string>& hs, uint64_t pos) {
        return SnapId("kv", hs, pos, 16);
    };
    PutAll(*service, {"k16", "k32", "k48", "k64", "o48", "o64", "o80",
                      "k80", "k96"},
           kSmall);
    // A covers [0, 64): resume points 16, 32, 48 (aliases) and 64 (id).
    const std::string a = id(h, 64);
    ASSERT_TRUE(service->SnapshotCommit(a, "", {"k16", "k32", "k48", "k64"},
                                        {}, "", TenantId::Default(),
                                        {id(h, 16), id(h, 32), id(h, 48)}));
    EXPECT_EQ(service->GetSnapshotStats().ext->aliases, 3u);
    auto r = service->SnapshotMatch(Key("m"), h, false, 1000);
    EXPECT_EQ(r->m_tokens, 64u);
    EXPECT_EQ(r->snapshot_id, a);
    EXPECT_LE(r->checked, 4u);  // binary search over 10 positions
    r = service->SnapshotMatch(Key("m"), other, false, 1000);
    EXPECT_EQ(r->m_tokens, 32u);
    EXPECT_EQ(r->snapshot_id, id(h, 32));
    // A short request: everything below 40 - 1.
    EXPECT_EQ(service->SnapshotMatch(Key("m"), h, false, 40)->m_tokens, 32u);
    // The old lookup sees an alias as its node.
    EXPECT_EQ(service->SnapshotLookup({id(other, 48), id(h, 32)}),
              std::vector<int>({0, 2}));

    // B continues the other prefix from the alias at 32: the parent is A.
    const std::string b = id(other, 80);
    ASSERT_TRUE(service->SnapshotCommit(b, id(h, 32), {"o48", "o64", "o80"},
                                        {}, "", TenantId::Default(),
                                        {id(other, 48), id(other, 64)}));
    EXPECT_EQ(service->SnapshotGet(b)->parent, a);
    EXPECT_EQ(service->SnapshotMatch(Key("m"), other, false, 1000)->m_tokens, 80u);
    // C extends A; A then loses its "state" (it has none): still a resume
    // point, its KV is held for C.
    ASSERT_TRUE(service->SnapshotCommit(id(h, 96), a, {"k80", "k96"}, {}, "",
                                        TenantId::Default(), {id(h, 80)}));
    EXPECT_EQ(service->SnapshotRemove({a}), std::vector<int>({0}));
    EXPECT_FALSE(service->SnapshotGet(a)->has_state);
    EXPECT_EQ(service->SnapshotMatch(Key("m"), h, false, 1000)->m_tokens, 96u);
    EXPECT_EQ(service->SnapshotMatch(Key("m"), h, false, 70)->m_tokens, 64u);
    // Freeing B drops its aliases; the shared part still resolves to A.
    EXPECT_EQ(service->SnapshotRemove({b}), std::vector<int>({0}));
    r = service->SnapshotMatch(Key("m"), other, false, 1000);
    EXPECT_EQ(r->m_tokens, 32u);
    // Freeing C cascades to the state-less A: nothing left.
    EXPECT_EQ(service->SnapshotRemove({id(h, 96)}), std::vector<int>({0}));
    EXPECT_EQ(service->SnapshotMatch(Key("m"), h, false, 1000)->m_tokens, 0u);
    EXPECT_EQ(service->GetSnapshotStats().ext->aliases, 0u);
    EXPECT_EQ(service->GetSnapshotStats().nodes, 0u);
}

TEST_F(MasterServiceSnapshotTest, StateNamespacesIgnoreAliases) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "ns", 16, 16)));
    const auto h = Hashes(4);
    PutAll(*service, {"k", "s"}, kSmall);
    ASSERT_TRUE(service->SnapshotCommit(SnapId("ns", h, 48, 16), "", {"k"},
                                        {"s"}, "", TenantId::Default(),
                                        {SnapId("ns", h, 32, 16)}));
    EXPECT_EQ(service->SnapshotMatch(Key("m"), h, false, 40)->m_tokens, 0u);
    EXPECT_EQ(service->SnapshotMatch(Key("m"), h, false, 49)->m_tokens, 48u);
}

// One eviction round over 6000 nodes under `chunk`; returns the round's
// duration and the longest match a concurrent reader saw during it.
std::pair<double, double> MasterServiceSnapshotTest::EvictionRoundWaits(
    uint64_t chunk, uint64_t hold_us) {
    FLAGS_snapshot_evict_chunk = chunk;
    FLAGS_snapshot_evict_hold_us = hold_us;
    auto service = MakeService(/*lease_ttl_ms=*/0, /*high_watermark=*/0.95,
                               /*eviction_ratio=*/0.9);
    EXPECT_TRUE(service->SnapshotRegister(Spec("m", "ns", 16, 16)));
    constexpr int kNodes = 6000;
    constexpr uint64_t kObject = 1024;
    std::vector<std::vector<std::string>> hashes;
    for (int i = 0; i < kNodes; ++i) {
        hashes.push_back({std::string{'n', static_cast<char>(i & 0xff),
                                      static_cast<char>(i >> 8), '\x00'}});
        const std::string k = "k" + std::to_string(i);
        const std::string s = "s" + std::to_string(i);
        if (!Put(*service, k, kObject) || !Put(*service, s, kObject) ||
            !Commit(*service, SnapId("ns", hashes[i], 16, 16), "", {k}, {s})) {
            ADD_FAILURE() << "setup failed at node " << i;
            return {0.0, 0.0};
        }
    }
    // A query for the most recently committed node (evicted last).
    const auto& probe = hashes.back();
    std::atomic<bool> evicting{false};
    std::atomic<bool> done{false};
    std::vector<double> waits_ms;
    std::thread reader([&] {
        while (!done.load()) {
            // Counted if it started during the round (it may end after).
            const bool during = evicting.load();
            const auto start = std::chrono::steady_clock::now();
            auto r = service->SnapshotMatch(Key("m"), probe, false, 17);
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - start)
                                  .count();
            EXPECT_TRUE(r);
            if (during) waits_ms.push_back(ms);
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    evicting = true;
    const auto start = std::chrono::steady_clock::now();
    MasterServiceTestPeer::SnapshotLruEvict(*service,
                                            /*allocation_pressure=*/true, 0);
    const double round_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();
    evicting = false;
    done = true;
    reader.join();
    const auto stats = service->GetSnapshotStats();
    // 90% of the segment: almost every node.
    EXPECT_GT(stats.evict_leaf, static_cast<uint64_t>(kNodes) / 2);
    EXPECT_FALSE(waits_ms.empty());
    if (waits_ms.empty()) return {round_ms, 0.0};
    const double max_wait = *std::max_element(waits_ms.begin(), waits_ms.end());
    const auto ext = *stats.ext;
    if (chunk != 0 || hold_us != 0) {
        EXPECT_GT(ext.evict_chunks, 1u);
    } else {
        EXPECT_EQ(ext.evict_chunks, 1u);
    }
    LOG(INFO) << "eviction chunk=" << chunk << " hold_us=" << hold_us
              << " chunks=" << ext.evict_chunks
              << " max_hold_us=" << ext.evict_max_hold_us
              << " round_ms=" << round_ms
              << " evicted=" << stats.evict_leaf
              << " matches_during_round=" << waits_ms.size()
              << " max_match_ms=" << max_wait;
    return {round_ms, max_wait};
}

TEST_F(MasterServiceSnapshotTest, EvictionRoundDoesNotBlockMatches) {
    // In chunks, a match waits for at most a chunk, not the round.
    auto [round_ms, max_wait] = EvictionRoundWaits(/*chunk=*/32, 500);
    EXPECT_LT(max_wait, round_ms / 4) << "round_ms=" << round_ms;
    EXPECT_GT(round_ms, 5.0);
}

TEST_F(MasterServiceSnapshotTest, EvictionHoldIsBoundedByTime) {
    // Without a count bound the time bound alone splits the round.
    auto [round_ms, max_wait] = EvictionRoundWaits(/*chunk=*/0, 200);
    EXPECT_LT(max_wait, round_ms / 4) << "round_ms=" << round_ms;
}

TEST_F(MasterServiceSnapshotTest, UnchunkedEvictionRoundBlocksMatches) {
    // Control: one lock hold for the whole round makes a match wait it out.
    auto [round_ms, max_wait] = EvictionRoundWaits(/*chunk=*/0, 0);
    EXPECT_GT(max_wait, round_ms / 2) << "round_ms=" << round_ms;
}

// ---------------------------------------------------------------------------
// Session hints (SnapshotMatchHint) and tombstones.

namespace {

tl::expected<void, ErrorCode> CommitAt(
    MasterService& service, const std::string& id, const std::string& parent,
    const std::vector<std::string>& keys,
    const std::vector<std::string>& state_keys, uint64_t position,
    const std::vector<std::string>& aliases = {}) {
    return service.SnapshotCommit(id, parent, keys, state_keys, "",
                                  TenantId::Default(), aliases, position);
}

SnapshotMatchHint Hint(const std::string& id, uint64_t offset = 0) {
    return SnapshotMatchHint{.hint_id = id, .hash_offset = offset};
}

// Only the hashes from block `offset` on (a session's new turn).
std::vector<std::string> Tail(const std::vector<std::string>& h,
                              size_t offset) {
    return {h.begin() + offset, h.end()};
}

}  // namespace

TEST_F(MasterServiceSnapshotTest, HintAnswersAndDeeperCandidatesWin) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "ns", 16, 16)));
    const auto h = Hashes(8);  // 128 tokens
    auto id = [&](uint64_t pos) { return SnapId("ns", h, pos, 16); };
    PutAll(*service, {"k16", "k48", "k80", "s16", "s48", "s80"}, kSmall);
    ASSERT_TRUE(CommitAt(*service, id(16), "", {"k16"}, {"s16"}, 16));
    ASSERT_TRUE(CommitAt(*service, id(48), id(16), {"k48"}, {"s48"}, 48));
    const auto lru_before = service->ExportSnapshotTable().lru;

    // The previous turn's answer, and only this turn's new hashes.
    auto r = service->SnapshotMatch(Key("m"), Tail(h, 3), false, 129,
                                    Hint(id(48), 3));
    ASSERT_TRUE(r);
    EXPECT_EQ(r->m_tokens, 48u);
    EXPECT_EQ(r->snapshot_id, id(48));
    EXPECT_EQ(r->ns, "ns");
    EXPECT_EQ(*r->hint_used, "resolved");
    EXPECT_EQ(*r->walk_steps, 0u);
    EXPECT_EQ(r->checked, 5u);  // 128 .. 64: only deeper than the hint
    // The whole hash list with the hint gives the same.
    r = service->SnapshotMatch(Key("m"), h, false, 129, Hint(id(48)));
    EXPECT_EQ(r->m_tokens, 48u);
    EXPECT_EQ(r->checked, 5u);
    // A deeper candidate wins over the hint.
    ASSERT_TRUE(CommitAt(*service, id(80), id(48), {"k80"}, {"s80"}, 80));
    r = service->SnapshotMatch(Key("m"), Tail(h, 3), false, 129,
                               Hint(id(48), 3));
    EXPECT_EQ(r->m_tokens, 80u);
    EXPECT_EQ(r->snapshot_id, id(80));
    EXPECT_EQ(*r->hint_used, "deeper");
    // No hint: no hint fields.
    r = service->SnapshotMatch(Key("m"), h, false, 129);
    EXPECT_EQ(r->m_tokens, 80u);
    EXPECT_FALSE(r->hint_used.has_value());
    // Read-only: hinted matches leave the LRU order alone.
    auto lru = service->ExportSnapshotTable().lru;
    EXPECT_EQ(std::vector<std::string>(lru.begin(), lru.begin() + 2),
              lru_before);
    // The position is part of the persisted record (HA).
    for (const auto& record : service->ExportSnapshotTable().nodes) {
        EXPECT_EQ(record.position.value_or(0),
                  record.id == id(16) ? 16u : record.id == id(48) ? 48u : 80u);
    }
    const auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.ext2->hint_resolved, 2u);
    EXPECT_EQ(stats.ext2->hint_deeper, 1u);
}

TEST_F(MasterServiceSnapshotTest, HintWalksToAncestorWithState) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "ns", 16, 16)));
    const auto h = Hashes(8);
    auto id = [&](uint64_t pos) { return SnapId("ns", h, pos, 16); };
    PutAll(*service, {"k16", "k32", "k48", "s16", "s32", "s48"}, kSmall);
    ASSERT_TRUE(CommitAt(*service, id(16), "", {"k16"}, {"s16"}, 16));
    ASSERT_TRUE(CommitAt(*service, id(32), id(16), {"k32"}, {"s32"}, 32));
    ASSERT_TRUE(CommitAt(*service, id(48), id(32), {"k48"}, {"s48"}, 48));
    // Interior state dropped: the live node without state is passed by.
    ASSERT_EQ(service->SnapshotRemove({id(32)}), std::vector<int>({0}));
    auto r = service->SnapshotMatch(Key("m"), {}, false, 129, Hint(id(32), 8));
    EXPECT_EQ(r->m_tokens, 16u);
    EXPECT_EQ(r->snapshot_id, id(16));
    EXPECT_EQ(*r->hint_used, "walked");
    EXPECT_EQ(*r->walk_steps, 1u);
    EXPECT_EQ(r->checked, 0u);
    // The leaf freed: it cascades to the state-less 32; both leave
    // tombstones and the walk goes through them.
    ASSERT_EQ(service->SnapshotRemove({id(48)}), std::vector<int>({0}));
    EXPECT_EQ(service->SnapshotGet(id(32)).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    r = service->SnapshotMatch(Key("m"), {}, false, 129, Hint(id(48), 8));
    EXPECT_EQ(r->m_tokens, 16u);
    EXPECT_EQ(r->snapshot_id, id(16));
    EXPECT_EQ(*r->hint_used, "walked");
    EXPECT_EQ(*r->walk_steps, 2u);
    EXPECT_EQ(service->GetSnapshotStats().ext2->tombstones, 2u);
    // A request too short for the hint's node: the walk goes up to the
    // deepest resume point it allows (the last token is recomputed).
    PutAll(*service, {"k32b", "s32b"}, kSmall);
    ASSERT_TRUE(CommitAt(*service, id(32), id(16), {"k32b"}, {"s32b"}, 32));
    EXPECT_EQ(service->GetSnapshotStats().ext2->tombstones, 1u);
    r = service->SnapshotMatch(Key("m"), {}, false, 32, Hint(id(32), 2));
    EXPECT_EQ(r->m_tokens, 16u);
    EXPECT_EQ(*r->hint_used, "walked");
    // Every node gone: nothing to walk to, no candidates: a miss.
    ASSERT_EQ(service->SnapshotRemove({id(32), id(16)}),
              std::vector<int>({0, 0}));
    r = service->SnapshotMatch(Key("m"), {}, false, 129, Hint(id(48), 8));
    EXPECT_EQ(r->m_tokens, 0u);
    EXPECT_EQ(*r->hint_used, "fallback");
    EXPECT_EQ(*r->walk_steps, 3u);  // 48 -> 32 -> 16 -> root
}

TEST_F(MasterServiceSnapshotTest, HintFallsBackToCandidates) {
    FLAGS_snapshot_tombstone_cap = 2;
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "ns", 16, 16)));
    ASSERT_TRUE(service->SnapshotRegister(Spec("m2", "ns2", 16, 16)));
    const auto a = Hashes(4, 'a', 1, 'x');  // share block 0 (the root)
    const auto b = Hashes(4, 'a', 1, 'y');
    const auto c = Hashes(4, 'a', 1, 'z');
    const std::string root = SnapId("ns", a, 16, 16);
    PutAll(*service, {"k", "ka", "kb", "kc", "s", "sa", "sb", "sc"}, kSmall);
    ASSERT_TRUE(CommitAt(*service, root, "", {"k"}, {"s"}, 16));
    const std::string la = SnapId("ns", a, 32, 16);
    const std::string lb = SnapId("ns", b, 32, 16);
    const std::string lc = SnapId("ns", c, 32, 16);
    ASSERT_TRUE(CommitAt(*service, la, root, {"ka"}, {"sa"}, 32));
    ASSERT_TRUE(CommitAt(*service, lb, root, {"kb"}, {"sb"}, 32));
    ASSERT_TRUE(CommitAt(*service, lc, root, {"kc"}, {"sc"}, 32));
    ASSERT_EQ(service->SnapshotRemove({la, lb, lc}),
              std::vector<int>({0, 0, 0}));
    // Cap 2: the oldest tombstone (la) is gone.
    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.ext2->tombstones, 2u);
    EXPECT_EQ(stats.ext2->tombstones_evicted, 1u);
    EXPECT_GT(stats.ext2->tombstone_bytes, 0u);
    auto r = service->SnapshotMatch(Key("m"), a, false, 65, Hint(la));
    EXPECT_EQ(*r->hint_used, "fallback");
    EXPECT_EQ(r->m_tokens, 16u);  // from the candidates
    EXPECT_EQ(r->snapshot_id, root);
    EXPECT_GT(r->checked, 0u);
    r = service->SnapshotMatch(Key("m"), {}, false, 65, Hint(lb, 4));
    EXPECT_EQ(*r->hint_used, "walked");
    EXPECT_EQ(r->m_tokens, 16u);
    // Recommitting an id removes its tombstone.
    PutAll(*service, {"kb2", "sb2"}, kSmall);
    ASSERT_TRUE(CommitAt(*service, lb, root, {"kb2"}, {"sb2"}, 32));
    EXPECT_EQ(service->GetSnapshotStats().ext2->tombstones, 1u);
    r = service->SnapshotMatch(Key("m"), {}, false, 65, Hint(lb, 4));
    EXPECT_EQ(*r->hint_used, "resolved");
    EXPECT_EQ(r->m_tokens, 32u);
    // An id of another model key's namespace, or an unknown one.
    for (const auto& bad : {std::string("ns2/") + Hex(b[1]),
                            std::string("ns/ffff"), std::string("lb")}) {
        r = service->SnapshotMatch(Key("m"), {}, false, 65, Hint(bad, 4));
        EXPECT_EQ(*r->hint_used, "fallback") << bad;
        EXPECT_EQ(r->m_tokens, 0u) << bad;
    }
    // A node committed without a position cannot answer a hint.
    PutAll(*service, {"kd", "sd"}, kSmall);
    const std::string ld = SnapId("ns", Hashes(4, 'd'), 16, 16);
    ASSERT_TRUE(Commit(*service, ld, "", {"kd"}, {"sd"}));
    r = service->SnapshotMatch(Key("m"), {}, false, 65, Hint(ld, 4));
    EXPECT_EQ(*r->hint_used, "fallback");
    EXPECT_EQ(r->m_tokens, 0u);
    stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.ext2->hint_fallback, 5u);
    EXPECT_EQ(stats.ext2->hint_walked, 1u);
    EXPECT_EQ(stats.ext2->hint_resolved, 1u);
}

TEST_F(MasterServiceSnapshotTest, HintWalkIsBounded) {
    auto service = MakeService();
    ASSERT_TRUE(service->SnapshotRegister(Spec("m", "ns", 16, 16)));
    constexpr int kDepth = 300;
    auto id = [](int i) { return "ns/n" + std::to_string(i); };
    for (int i = 1; i <= kDepth; ++i) {
        const std::string k = "k" + std::to_string(i);
        const std::string st = "s" + std::to_string(i);
        PutAll(*service, {k, st}, kSmall);
        ASSERT_TRUE(CommitAt(*service, id(i), i == 1 ? "" : id(i - 1), {k},
                             {st}, 16 * i));
    }
    // State only at the root, then the leaf goes: the whole state-less
    // chain above the root is freed into tombstones.
    std::vector<std::string> interior;
    for (int i = 2; i <= kDepth; ++i) interior.push_back(id(i));
    service->SnapshotRemove(interior);
    EXPECT_EQ(service->GetSnapshotStats().nodes, 1u);
    EXPECT_EQ(service->GetSnapshotStats().ext2->tombstones, kDepth - 1u);
    auto r = service->SnapshotMatch(Key("m"), {}, false, 100000,
                                    Hint(id(257), 1000));
    EXPECT_EQ(*r->hint_used, "walked");
    EXPECT_EQ(*r->walk_steps, SnapshotTable::kMaxHintWalk);
    EXPECT_EQ(r->m_tokens, 16u);
    r = service->SnapshotMatch(Key("m"), {}, false, 100000,
                               Hint(id(258), 1000));
    EXPECT_EQ(*r->hint_used, "fallback");
    EXPECT_EQ(r->m_tokens, 0u);
}

TEST_F(MasterServiceSnapshotTest, KvPrefixHintLandsOnLiveChains) {
    auto service = MakeService();
    ASSERT_TRUE(
        service->SnapshotRegister(Spec("m", "kv", 16, 16, 0, "kv_prefix")));
    const auto h = Hashes(10);
    auto id = [&](uint64_t pos) { return SnapId("kv", h, pos, 16); };
    PutAll(*service, {"k16", "k32", "k48", "k64", "k80", "k96"}, kSmall);
    // A covers [0, 64) (aliases 16, 32, 48); B extends it to 96 (alias 80).
    ASSERT_TRUE(CommitAt(*service, id(64), "", {"k16", "k32", "k48", "k64"},
                         {}, 64, {id(16), id(32), id(48)}));
    ASSERT_TRUE(CommitAt(*service, id(96), id(64), {"k80", "k96"}, {}, 96,
                         {id(80)}));
    // An alias hint answers at the alias' position.
    auto r = service->SnapshotMatch(Key("m"), {}, false, 1000, Hint(id(80), 10));
    EXPECT_EQ(*r->hint_used, "resolved");
    EXPECT_EQ(r->m_tokens, 80u);
    EXPECT_EQ(r->snapshot_id, id(80));
    r = service->SnapshotMatch(Key("m"), {}, false, 1000, Hint(id(32), 10));
    EXPECT_EQ(r->m_tokens, 32u);
    // A state-less interior node is a resume point under kv_prefix.
    ASSERT_EQ(service->SnapshotRemove({id(64)}), std::vector<int>({0}));
    r = service->SnapshotMatch(Key("m"), {}, false, 1000, Hint(id(64), 10));
    EXPECT_EQ(*r->hint_used, "resolved");
    EXPECT_EQ(r->m_tokens, 64u);
    // Too short for the hint's position: up to the live parent.
    r = service->SnapshotMatch(Key("m"), {}, false, 70, Hint(id(96), 10));
    EXPECT_EQ(*r->hint_used, "walked");
    EXPECT_EQ(r->m_tokens, 64u);
    // B freed (cascading to A, which has no state): its id and dead alias
    // walk to... nothing live: a miss rather than a broken chain.
    ASSERT_EQ(service->SnapshotRemove({id(96)}), std::vector<int>({0}));
    EXPECT_EQ(service->GetSnapshotStats().nodes, 0u);
    for (uint64_t pos : {16, 48, 64, 80, 96}) {
        r = service->SnapshotMatch(Key("m"), {}, false, 1000,
                                   Hint(id(pos), 10));
        EXPECT_EQ(r->m_tokens, 0u) << pos;
        EXPECT_EQ(*r->hint_used, "fallback") << pos;
    }
    // Recommit A only: B's dead alias 80 and id 96 walk to A.
    PutAll(*service, {"j16", "j32", "j48", "j64"}, kSmall);
    ASSERT_TRUE(CommitAt(*service, id(64), "", {"j16", "j32", "j48", "j64"},
                         {}, 64, {id(16), id(32), id(48)}));
    for (uint64_t pos : {80, 96}) {
        r = service->SnapshotMatch(Key("m"), {}, false, 1000,
                                   Hint(id(pos), 10));
        EXPECT_EQ(*r->hint_used, "walked") << pos;
        EXPECT_EQ(r->m_tokens, 64u) << pos;
        EXPECT_EQ(r->snapshot_id, id(64)) << pos;
    }
}

}  // namespace mooncake::test
