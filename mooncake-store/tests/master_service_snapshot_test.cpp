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
             uint64_t size = kBlock) {
        ReplicateConfig config;
        config.replica_num = 1;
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
        const std::vector<std::string>& keys, const std::string& parent = "",
        const std::string& meta = "") {
        return service.SnapshotCommit(id, parent, keys, meta,
                                      TenantId::Default());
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

TEST_F(MasterServiceSnapshotTest, CommitMakesSnapshotVisible) {
    auto service = MakeService();
    ASSERT_TRUE(Put(*service, "a"));
    ASSERT_TRUE(Put(*service, "b"));

    EXPECT_EQ(service->SnapshotLookup({"L1"}), std::vector<int>({0}));
    EXPECT_EQ(service->SnapshotGet("L1").error(), ErrorCode::OBJECT_NOT_FOUND);

    ASSERT_TRUE(Commit(*service, "L1", {"a", "b"}, "", "meta-1"));
    EXPECT_EQ(service->SnapshotLookup({"L1", "L2", "L1"}),
              std::vector<int>({1, 0, 1}));
    auto got = service->SnapshotGet("L1");
    ASSERT_TRUE(got.has_value());
    EXPECT_EQ(got->keys, std::vector<std::string>({"a", "b"}));
    EXPECT_EQ(got->meta, "meta-1");

    // Empty id and oversized meta are rejected.
    EXPECT_EQ(Commit(*service, "", {"a"}).error(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(Commit(*service, "L2", {"a"}, "",
                     std::string(SnapshotTable::kMaxMetaBytes + 1, 'x'))
                  .error(),
              ErrorCode::INVALID_PARAMS);
}

TEST_F(MasterServiceSnapshotTest, MissingBlockFailsCommitAndTakesNoRefs) {
    auto service = MakeService();
    ASSERT_TRUE(Put(*service, "a"));
    ASSERT_TRUE(Put(*service, "b"));

    EXPECT_EQ(Commit(*service, "L1", {"a", "missing", "b"}).error(),
              ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_EQ(service->SnapshotLookup({"L1"}), std::vector<int>({0}));
    EXPECT_EQ(service->GetSnapshotStats().referenced_blocks, 0u);

    // An unfinished put is not a complete block either.
    ReplicateConfig config;
    config.replica_num = 1;
    ASSERT_TRUE(service->PutStart(client_id_, "pending", TenantId::Default(),
                                  kBlock, config));
    EXPECT_EQ(Commit(*service, "L1", {"a", "pending"}).error(),
              ErrorCode::OBJECT_NOT_FOUND);

    // The rollback left "a" unreferenced: an ordinary remove takes it.
    EXPECT_TRUE(service->Remove("a", TenantId::Default()).has_value());
}

TEST_F(MasterServiceSnapshotTest, SharedPrefixRefcounts) {
    auto service = MakeService();
    for (const char* key : {"a", "b", "c"}) ASSERT_TRUE(Put(*service, key));

    ASSERT_TRUE(Commit(*service, "L1", {"a", "b"}));
    ASSERT_TRUE(Commit(*service, "L2", {"a", "b", "c"}, "L1"));
    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.snapshots, 2u);
    EXPECT_EQ(stats.referenced_blocks, 3u);
    EXPECT_EQ(stats.shared_refs, 2u);
    EXPECT_EQ(stats.bytes_referenced, 5 * kBlock);
    EXPECT_EQ(stats.bytes_unique, 3 * kBlock);

    // A key listed twice in one snapshot is one reference.
    ASSERT_TRUE(Put(*service, "d"));
    ASSERT_TRUE(Commit(*service, "L3", {"d", "d"}));
    stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.referenced_blocks, 4u);
    EXPECT_EQ(stats.shared_refs, 2u);
}

TEST_F(MasterServiceSnapshotTest, RemoveFreesOnlyUnsharedBlocks) {
    auto service = MakeService();
    for (const char* key : {"a", "b", "c"}) ASSERT_TRUE(Put(*service, key));
    ASSERT_TRUE(Commit(*service, "L1", {"a", "b"}));
    ASSERT_TRUE(Commit(*service, "L2", {"a", "b", "c"}, "L1"));

    // Referenced blocks refuse an ordinary remove, even a forced one.
    EXPECT_EQ(service->Remove("a", TenantId::Default()).error(),
              ErrorCode::OBJECT_HAS_LEASE);
    EXPECT_EQ(service->Remove("c", TenantId::Default(), true).error(),
              ErrorCode::OBJECT_HAS_LEASE);
    EXPECT_EQ(service->RemoveAll(true), 0);

    EXPECT_EQ(service->SnapshotRemove({"L2", "nope"}),
              std::vector<int>({0, toInt(ErrorCode::OBJECT_NOT_FOUND)}));
    EXPECT_FALSE(Exists(*service, "c"));
    EXPECT_TRUE(Exists(*service, "a"));
    EXPECT_TRUE(Exists(*service, "b"));
    EXPECT_EQ(service->SnapshotLookup({"L1", "L2"}), std::vector<int>({1, 0}));

    EXPECT_EQ(service->SnapshotRemove({"L1"}), std::vector<int>({0}));
    EXPECT_FALSE(Exists(*service, "a"));
    EXPECT_FALSE(Exists(*service, "b"));
    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.snapshots, 0u);
    EXPECT_EQ(stats.referenced_blocks, 0u);
    EXPECT_EQ(stats.bytes_unique, 0u);
    // All the memory is back.
    EXPECT_EQ(MasterServiceTestPeer::SegmentManager(*service)
                  .GetMemoryUsage()
                  .used_bytes,
              0u);
}

TEST_F(MasterServiceSnapshotTest, LeasedBlockIsFreedOnceLeaseRunsOut) {
    auto service = MakeService(/*lease_ttl_ms=*/300);
    ASSERT_TRUE(Put(*service, "a"));
    ASSERT_TRUE(Commit(*service, "L1", {"a"}));
    // A reader takes a read lease on the block.
    ASSERT_TRUE(service->ExistKey("a", TenantId::Default()).value());
    EXPECT_EQ(service->SnapshotRemove({"L1"}), std::vector<int>({0}));
    EXPECT_TRUE(Exists(*service, "a"));
    EXPECT_TRUE(WaitFor([&] { return !Exists(*service, "a"); }));
}

TEST_F(MasterServiceSnapshotTest, RecommitIsIdempotentOrConflicts) {
    auto service = MakeService();
    for (const char* key : {"a", "b"}) ASSERT_TRUE(Put(*service, key));
    ASSERT_TRUE(Commit(*service, "L1", {"a"}));
    const auto before = service->GetSnapshotStats();

    EXPECT_TRUE(Commit(*service, "L1", {"a"}).has_value());
    const auto after = service->GetSnapshotStats();
    EXPECT_EQ(after.snapshots, before.snapshots);
    EXPECT_EQ(after.bytes_referenced, before.bytes_referenced);

    EXPECT_EQ(Commit(*service, "L1", {"a", "b"}).error(),
              ErrorCode::OBJECT_ALREADY_EXISTS);
    EXPECT_EQ(service->SnapshotGet("L1")->keys,
              std::vector<std::string>({"a"}));
    // "b" took no reference from the failed recommit.
    EXPECT_TRUE(service->Remove("b", TenantId::Default()).has_value());
}

TEST_F(MasterServiceSnapshotTest, ReferencedBlocksSurviveEvictionPressure) {
    // Lease 0: every object is evictable unless referenced.
    auto service = MakeService(/*lease_ttl_ms=*/0, /*high_watermark=*/0.5,
                               /*eviction_ratio=*/0.2);
    std::vector<std::string> blocks;
    for (int i = 0; i < 4; ++i) {
        blocks.push_back("ref_" + std::to_string(i));
        ASSERT_TRUE(Put(*service, blocks.back()));
    }
    ASSERT_TRUE(Commit(*service, "L1", blocks));

    // Write 4x the segment's capacity of unreferenced objects.
    int failed_puts = 0;
    for (int i = 0; i < 64; ++i) {
        if (!Put(*service, "filler_" + std::to_string(i))) {
            ++failed_puts;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    int fillers_left = 0;
    for (int i = 0; i < 64; ++i) {
        fillers_left += Exists(*service, "filler_" + std::to_string(i));
    }
    EXPECT_LT(fillers_left, 64 - 16);  // eviction did run
    for (const auto& key : blocks) {
        EXPECT_TRUE(Exists(*service, key)) << key;
    }
    EXPECT_EQ(service->SnapshotLookup({"L1"}), std::vector<int>({1}));
    LOG(INFO) << "failed_puts=" << failed_puts
              << " fillers_left=" << fillers_left;
}

TEST_F(MasterServiceSnapshotTest, SnapshotLruEvictionAndRemovedSinceCursor) {
    // Snapshots may reference at most half of the 16 MiB segment.
    FLAGS_snapshot_lru_capacity_ratio = 0.5;
    auto service = MakeService();
    auto id = [](int i) { return "L" + std::to_string(i); };
    auto key = [](int i) { return "blk_" + std::to_string(i); };
    for (int i = 0; i < 8; ++i) {
        ASSERT_TRUE(Put(*service, key(i)));
        ASSERT_TRUE(Commit(*service, id(i), {key(i)}));
    }
    // 8 MiB referenced: at the limit, nothing goes.
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    EXPECT_EQ(service->GetSnapshotStats().snapshots, 8u);
    auto none = service->SnapshotRemovedSince(0);
    EXPECT_EQ(none.cursor, 0u);
    EXPECT_TRUE(none.removed.empty());

    // Touch L0 (lookup) and L1 (get): L2 and L3 are now least recently used.
    EXPECT_EQ(service->SnapshotLookup({id(0)}), std::vector<int>({1}));
    EXPECT_TRUE(service->SnapshotGet(id(1)).has_value());
    for (int i = 8; i < 10; ++i) {
        ASSERT_TRUE(Put(*service, key(i)));
        ASSERT_TRUE(Commit(*service, id(i), {key(i)}));
    }
    ASSERT_TRUE(WaitFor([&] {
        return service->GetSnapshotStats().bytes_unique <= 8 * kBlock;
    }));
    auto removed = service->SnapshotRemovedSince(0);
    EXPECT_EQ(removed.cursor, 2u);
    EXPECT_EQ(removed.removed, std::vector<std::string>({id(2), id(3)}));
    EXPECT_EQ(
        service->SnapshotLookup({id(0), id(1), id(2), id(3), id(4), id(9)}),
        std::vector<int>({1, 1, 0, 0, 1, 1}));
    EXPECT_FALSE(Exists(*service, key(2)));
    EXPECT_FALSE(Exists(*service, key(3)));
    EXPECT_TRUE(Exists(*service, key(0)));

    // The cursor moves on: nothing new since.
    auto again = service->SnapshotRemovedSince(removed.cursor);
    EXPECT_EQ(again.cursor, 2u);
    EXPECT_TRUE(again.removed.empty());
    // A client remove is not reported through the cursor.
    EXPECT_EQ(service->SnapshotRemove({id(4)}), std::vector<int>({0}));
    EXPECT_EQ(service->SnapshotRemovedSince(removed.cursor).cursor, 2u);
}

TEST_F(MasterServiceSnapshotTest, SnapshotLruEvictionIsOffByDefault) {
    auto service = MakeService(/*lease_ttl_ms=*/0, /*high_watermark=*/0.5);
    for (int i = 0; i < 12; ++i) {
        const std::string key = "blk_" + std::to_string(i);
        ASSERT_TRUE(Put(*service, key));
        ASSERT_TRUE(Commit(*service, "L" + std::to_string(i), {key}));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(service->GetSnapshotStats().snapshots, 12u);
    EXPECT_EQ(service->SnapshotRemovedSince(0).cursor, 0u);
}

TEST_F(MasterServiceSnapshotTest, ConcurrentCommitsAndRemoves) {
    auto service = MakeService();
    constexpr int kThreads = 8;
    constexpr int kRounds = 50;
    constexpr uint64_t kSmall = 4096;
    const std::vector<std::string> prefix = {"p0", "p1", "p2", "p3"};
    for (const auto& key : prefix) ASSERT_TRUE(Put(*service, key, kSmall));
    for (int t = 0; t < kThreads; ++t) {
        for (int r = 0; r < kRounds; ++r) {
            ASSERT_TRUE(Put(*service,
                            "t" + std::to_string(t) + "_" + std::to_string(r),
                            kSmall));
        }
    }
    // An anchor snapshot holds the shared prefix throughout.
    ASSERT_TRUE(Commit(*service, "anchor", prefix));

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            std::string previous;
            for (int r = 0; r < kRounds; ++r) {
                const std::string own =
                    "t" + std::to_string(t) + "_" + std::to_string(r);
                auto keys = prefix;
                keys.push_back(own);
                const std::string id = "S" + own;
                if (!Commit(*service, id, keys, previous)) ++failures;
                if (service->SnapshotLookup({id}) != std::vector<int>{1}) {
                    ++failures;
                }
                if (!previous.empty() && service->SnapshotRemove({previous}) !=
                                             std::vector<int>{0}) {
                    ++failures;
                }
                previous = id;
            }
            if (service->SnapshotRemove({previous}) != std::vector<int>{0}) {
                ++failures;
            }
        });
    }
    for (auto& thread : threads) thread.join();
    EXPECT_EQ(failures.load(), 0);

    auto stats = service->GetSnapshotStats();
    EXPECT_EQ(stats.snapshots, 1u);
    EXPECT_EQ(stats.referenced_blocks, prefix.size());
    EXPECT_EQ(stats.shared_refs, 0u);
    for (int t = 0; t < kThreads; ++t) {
        for (int r = 0; r < kRounds; ++r) {
            EXPECT_FALSE(Exists(
                *service, "t" + std::to_string(t) + "_" + std::to_string(r)));
        }
    }
    for (const auto& key : prefix) EXPECT_TRUE(Exists(*service, key));
    EXPECT_EQ(service->SnapshotRemove({"anchor"}), std::vector<int>({0}));
    for (const auto& key : prefix) EXPECT_FALSE(Exists(*service, key));
}

}  // namespace mooncake::test
