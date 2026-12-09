// Snapshot tree page table across failover: the primary logs node changes to
// the OpLog, a standby replays them, and a promoted master restores the
// table, rebuilds refcounts and validates nodes against the objects it has.

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "ha/kv/ha_kv_backend.h"
#include "ha/oplog/oplog_applier.h"
#include "ha/oplog/oplog_batch_standby_reader.h"
#include "ha/oplog/oplog_batch_storage.h"
#include "ha/snapshot/batch_oplog/promotion.h"
#include "ha/standby_metadata_store.h"
#include "master_service.h"
#include "master_service_test_fixture.h"
#include "types.h"

DECLARE_double(snapshot_lru_capacity_ratio);

namespace mooncake::test {
namespace {

class FakeKvBackend : public HaKvBackend {
   public:
    ErrorCode DeleteRange(std::string_view, std::string_view) override {
        return ErrorCode::INVALID_PARAMS;
    }
    ErrorCode Get(std::string_view key, std::string& value) override {
        auto it = kvs_.find(std::string(key));
        if (it == kvs_.end()) return ErrorCode::ETCD_KEY_NOT_EXIST;
        value = it->second;
        return ErrorCode::OK;
    }
    ErrorCode Put(std::string_view key, std::string_view value) override {
        kvs_[std::string(key)] = std::string(value);
        return ErrorCode::OK;
    }
    ErrorCode Range(std::string_view begin_key, std::string_view end_key,
                    size_t limit, std::vector<KvPair>& kvs) override {
        kvs.clear();
        for (auto it = kvs_.lower_bound(std::string(begin_key));
             it != kvs_.end() && it->first < end_key; ++it) {
            kvs.push_back({.key = it->first, .value = it->second});
            if (limit != 0 && kvs.size() >= limit) break;
        }
        return ErrorCode::OK;
    }
    bool SupportsTxn() const override { return true; }
    ErrorCode Txn(const KvTxn& txn) override {
        for (const auto& compare : txn.compares) {
            auto it = kvs_.find(compare.key);
            if (compare.kind == KvCompareKind::kKeyNotExists) {
                if (it != kvs_.end()) return ErrorCode::ETCD_TRANSACTION_FAIL;
            } else if (it == kvs_.end() ||
                       it->second != compare.expected_value) {
                return ErrorCode::ETCD_TRANSACTION_FAIL;
            }
        }
        for (const auto& put : txn.puts) kvs_[put.key] = put.value;
        return ErrorCode::OK;
    }

   private:
    std::map<std::string, std::string> kvs_;
};

// Nodes keyed by id, for comparisons that ignore export order.
std::map<std::string, SnapshotNodeRecord> ById(const SnapshotTableImage& image) {
    std::map<std::string, SnapshotNodeRecord> nodes;
    for (const auto& record : image.nodes) nodes[record.id] = record;
    return nodes;
}

}  // namespace

class MasterServiceSnapshotHATest : public MasterServiceTest {
   protected:
    static constexpr uint64_t kSmall = 4096;
    const std::string kSegment = "snap_ha_segment";

    void TearDown() override {
        FLAGS_snapshot_lru_capacity_ratio = 0.0;
        MasterServiceTest::TearDown();
    }

    std::unique_ptr<MasterService> MakePrimary(const std::string& cluster_id) {
        auto config = MasterServiceConfig::builder()
                          .set_default_kv_lease_ttl(0)
                          .set_enable_ha(true)
                          .set_enable_oplog(true)
                          .set_cluster_id(cluster_id)
                          .set_client_live_ttl_sec(3600)
                          .build();
        auto service = std::make_unique<MasterService>(config);
        EXPECT_EQ(ErrorCode::OK,
                  MasterServiceTestPeer(*service)
                      .SetBatchOpLogBackendForTesting(backend_));
        client_id_ = PrepareSimpleSegment(*service, kSegment,
                                          kDefaultSegmentBase,
                                          kDefaultSegmentSize)
                         .client_id;
        return service;
    }

    void Put(MasterService& service, const std::vector<std::string>& keys) {
        for (const auto& key : keys) {
            ReplicateConfig config;
            config.replica_num = 1;
            ASSERT_TRUE(service.PutStart(client_id_, key, TenantId::Default(),
                                         kSmall, config))
                << key;
            ASSERT_TRUE(service.PutEnd(client_id_, key, TenantId::Default(),
                                       ReplicaType::MEMORY))
                << key;
        }
    }

    static tl::expected<void, ErrorCode> Commit(
        MasterService& service, const std::string& id,
        const std::string& parent, const std::vector<std::string>& keys,
        const std::vector<std::string>& state_keys) {
        return service.SnapshotCommit(id, parent, keys, state_keys, "meta-" + id,
                                      TenantId::Default());
    }

    // Replays everything the primary made durable into a fresh standby store.
    std::unique_ptr<StandbyMetadataStore> Replay(const std::string& cluster_id,
                                                 MasterService& primary) {
        primary.StopBatchOpLogWriter();
        auto standby = std::make_unique<StandbyMetadataStore>();
        OpLogApplier applier(standby.get(), cluster_id);
        OpLogBatchStandbyReader reader(cluster_id, *backend_, applier);
        OpLogBatchStorage storage(cluster_id, *backend_);
        DurablePrefix prefix;
        EXPECT_EQ(ErrorCode::OK, storage.ReadDurablePrefix(prefix));
        size_t applied = 0;
        for (int i = 0; i < 100 && applied < prefix.last_seq; ++i) {
            auto poll = reader.PollOnce();
            EXPECT_EQ(ErrorCode::OK, poll.error);
            applied += poll.applied_entries;
            if (applied < prefix.last_seq) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        EXPECT_EQ(prefix.last_seq, applied);
        last_seq_ = prefix.last_seq;
        return standby;
    }

    // Promotes a new master from `standby` the batch-OpLog way.
    std::unique_ptr<MasterService> Promote(
        std::unique_ptr<StandbyMetadataStore> standby) {
        auto service = std::make_unique<MasterService>(
            MasterServiceConfig::builder().set_enable_ha(false).build());
        ReplicaID max_replica_id = 0;
        EXPECT_TRUE(standby->ValidateReplicaIds(max_replica_id));
        BatchOpLogPromotionHandoff handoff;
        handoff.metadata_store = std::move(standby);
        StandbySegmentInfo segment;
        segment.segment_name = kSegment;
        segment.transport_endpoint = kSegment;
        segment.capacity = kDefaultSegmentSize;
        segment.is_memory_segment = true;
        handoff.segments = {segment};
        handoff.applied_cursor = {.batch_id = last_seq_, .last_seq = last_seq_};
        handoff.max_replica_id = max_replica_id;
        EXPECT_TRUE(service->RestoreFromBatchOpLogPromotion(handoff, 1));
        return service;
    }

    static bool Exists(MasterService& service, const std::string& key) {
        auto result = service.ProbeKey(key, TenantId::Default());
        return result.has_value() && *result;
    }

    std::shared_ptr<FakeKvBackend> backend_ =
        std::make_shared<FakeKvBackend>();
    UUID client_id_;
    uint64_t last_seq_{0};
};

TEST_F(MasterServiceSnapshotHATest, ReplayAndRestoreAreEquivalent) {
    const std::string cluster = "snap_ha_replay";
    auto primary = MakePrimary(cluster);
    Put(*primary, {"a", "b", "c", "d", "e", "s_root", "s_mid", "s_leaf",
                   "s_sib", "s_new", "x", "s_x"});
    ASSERT_TRUE(Commit(*primary, "root", "", {"a", "b"}, {"s_root"}));
    ASSERT_TRUE(Commit(*primary, "mid", "root", {"c"}, {"s_mid"}));
    ASSERT_TRUE(Commit(*primary, "leaf", "mid", {"d"}, {"s_leaf"}));
    ASSERT_TRUE(Commit(*primary, "sib", "mid", {"d", "e"}, {"s_sib"}));
    ASSERT_TRUE(Commit(*primary, "gone", "", {"x"}, {"s_x"}));
    // State drop on an interior node, re-attach elsewhere, a cascading free.
    EXPECT_EQ(primary->SnapshotRemove({"root", "mid"}),
              std::vector<int>({0, 0}));
    ASSERT_TRUE(Commit(*primary, "mid", "", {}, {"s_new"}));
    EXPECT_EQ(primary->SnapshotRemove({"gone"}), std::vector<int>({0}));
    const auto expected = primary->ExportSnapshotTable();
    const auto expected_refs = primary->SnapshotObjectRefsForTest();
    const auto expected_stats = primary->GetSnapshotStats();
    ASSERT_EQ(expected.nodes.size(), 4u);

    auto standby = Replay(cluster, *primary);
    EXPECT_EQ(ById(standby->SnapshotNodes()), ById(expected));

    // The legacy (whole-snapshot) promotion path carries the table too.
    {
        std::vector<StandbyObjectEntry> objects;
        standby->Snapshot(objects);
        StandbySegmentInfo segment;
        segment.segment_name = kSegment;
        segment.transport_endpoint = kSegment;
        segment.capacity = kDefaultSegmentSize;
        segment.is_memory_segment = true;
        MasterService legacy(
            MasterServiceConfig::builder().set_enable_ha(false).build());
        ASSERT_TRUE(legacy.RestoreFromStandbySnapshot(
            objects, last_seq_, {segment}, standby->SnapshotWeightMetadata()));
        EXPECT_EQ(ById(legacy.ExportSnapshotTable()), ById(expected));
        EXPECT_EQ(legacy.SnapshotObjectRefsForTest(), expected_refs);
    }

    auto promoted = Promote(std::move(standby));
    EXPECT_EQ(ById(promoted->ExportSnapshotTable()), ById(expected));
    EXPECT_EQ(promoted->SnapshotObjectRefsForTest(), expected_refs);
    const auto stats = promoted->GetSnapshotStats();
    EXPECT_EQ(stats.nodes, expected_stats.nodes);
    EXPECT_EQ(stats.nodes_with_state, expected_stats.nodes_with_state);
    EXPECT_EQ(stats.kv_bytes, expected_stats.kv_bytes);
    EXPECT_EQ(stats.state_bytes, expected_stats.state_bytes);
    EXPECT_EQ(promoted->SnapshotLookup({"leaf", "sib", "mid", "root"}),
              std::vector<int>({2, 2, 2, 1}));
    // The restored refcounts pin: removal is refused; removing through the
    // table releases as before. (Restored replicas are not readable until
    // their segment is remounted, so check references, not reads.)
    EXPECT_FALSE(promoted->Remove("d", TenantId::Default()).has_value());
    EXPECT_EQ(promoted->SnapshotRemove({"leaf", "sib"}),
              std::vector<int>({0, 0}));
    auto refs = promoted->SnapshotObjectRefsForTest();
    EXPECT_EQ(refs.count(TenantId::Default().MakeScopedKey("d")), 0u);
    EXPECT_EQ(refs.at(TenantId::Default().MakeScopedKey("c")), 1u);
    EXPECT_EQ(promoted->SnapshotLookup({"mid"}), std::vector<int>({2}));
}

TEST_F(MasterServiceSnapshotHATest, FailoverWithMissingObjectsKeepsInvariant) {
    const std::string cluster = "snap_ha_missing";
    auto primary = MakePrimary(cluster);
    Put(*primary, {"a", "c", "d", "e", "s_root", "s_mid", "s_leaf", "s_sib"});
    ASSERT_TRUE(Commit(*primary, "root", "", {"a"}, {"s_root"}));
    ASSERT_TRUE(Commit(*primary, "mid", "root", {"c"}, {"s_mid"}));
    ASSERT_TRUE(Commit(*primary, "leaf", "mid", {"d"}, {"s_leaf"}));
    ASSERT_TRUE(Commit(*primary, "sib", "root", {"e"}, {"s_sib"}));

    auto standby = Replay(cluster, *primary);
    // The standby misses objects (e.g. their PUT_END never became durable):
    // mid's delta KV and sib's state.
    ASSERT_TRUE(standby->Remove("default", "c"));
    ASSERT_TRUE(standby->Remove("default", "s_sib"));

    auto promoted = Promote(std::move(standby));
    // mid and its subtree go; sib loses its state and, being a leaf, goes.
    EXPECT_EQ(promoted->SnapshotLookup({"leaf", "mid", "sib", "root"}),
              std::vector<int>({0, 0, 0, 2}));
    auto refs = promoted->SnapshotObjectRefsForTest();
    std::map<std::string, uint32_t> sorted(refs.begin(), refs.end());
    EXPECT_EQ(sorted, (std::map<std::string, uint32_t>{
                          {TenantId::Default().MakeScopedKey("a"), 1},
                          {TenantId::Default().MakeScopedKey("s_root"), 1}}));
    // Objects the dropped nodes referenced are deleted, as any object a
    // node stops referencing.
    for (const char* key : {"d", "e", "s_mid", "s_leaf"}) {
        EXPECT_EQ(promoted->Remove(key, TenantId::Default()).error(),
                  ErrorCode::OBJECT_NOT_FOUND)
            << key;
    }
    auto stats = promoted->GetSnapshotStats();
    EXPECT_EQ(stats.nodes, 1u);
    EXPECT_EQ(stats.restore_invalidated, 3u);
    // The states validation dropped are reported through removed_since.
    auto removed = promoted->SnapshotRemovedSince(0).removed;
    std::sort(removed.begin(), removed.end());
    EXPECT_EQ(removed, std::vector<std::string>({"leaf", "mid", "sib"}));
}

TEST_F(MasterServiceSnapshotHATest, EvictionIsReplayed) {
    // Referenced bytes capped at 5 small objects' worth of the segment.
    FLAGS_snapshot_lru_capacity_ratio =
        5.0 * kSmall / static_cast<double>(kDefaultSegmentSize);
    const std::string cluster = "snap_ha_evict";
    auto primary = MakePrimary(cluster);
    Put(*primary, {"k0", "k1", "k2", "s0", "s1", "s2"});
    ASSERT_TRUE(Commit(*primary, "n0", "", {"k0"}, {"s0"}));
    ASSERT_TRUE(Commit(*primary, "n1", "n0", {"k1"}, {"s1"}));
    // 4 objects; a third node (6 objects) evicts n0's state (interior) and
    // then the leaf n1 if still over.
    ASSERT_TRUE(Commit(*primary, "n2", "n1", {"k2"}, {"s2"}));
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(5);
    while (primary->GetSnapshotStats().referenced_bytes > 5 * kSmall &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const auto stats = primary->GetSnapshotStats();
    ASSERT_EQ(stats.evict_state_only, 1u);
    const auto expected = primary->ExportSnapshotTable();
    const auto expected_refs = primary->SnapshotObjectRefsForTest();
    EXPECT_EQ(primary->SnapshotLookup({"n2", "n1", "n0"}),
              std::vector<int>({2, 2, 1}));

    auto standby = Replay(cluster, *primary);
    EXPECT_EQ(ById(standby->SnapshotNodes()), ById(expected));
    auto promoted = Promote(std::move(standby));
    EXPECT_EQ(ById(promoted->ExportSnapshotTable()), ById(expected));
    EXPECT_EQ(promoted->SnapshotObjectRefsForTest(), expected_refs);
    EXPECT_EQ(promoted->SnapshotLookup({"n2", "n1", "n0"}),
              std::vector<int>({2, 2, 1}));
    EXPECT_FALSE(Exists(*promoted, "s0"));
}

}  // namespace mooncake::test
