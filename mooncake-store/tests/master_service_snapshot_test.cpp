// Snapshot page table on MasterService: see snapshot_table.h.

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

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

namespace mooncake::test {

class MasterServiceSnapshotTest : public MasterServiceTest {
   protected:
    static constexpr size_t kSegmentSize = 16 * 1024 * 1024;
    static constexpr uint64_t kBlock = 1024 * 1024;
    static constexpr uint64_t kSmall = 4096;

    void TearDown() override {
        FLAGS_snapshot_lru_capacity_ratio = 0.0;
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

}  // namespace mooncake::test
