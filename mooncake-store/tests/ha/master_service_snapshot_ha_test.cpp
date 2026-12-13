// Snapshot tree across failover: the primary logs node changes to the
// OpLog, a standby replays them, and a promoted master restores the table,
// rebuilds refcounts and validates nodes against the objects it has.

#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <atomic>
#include <map>
#include <mutex>
#include <thread>

#include "ha/kv/ha_kv_backend.h"
#include "ha/oplog/oplog_applier.h"
#include "ha/oplog/oplog_batch_standby_reader.h"
#include "ha/oplog/oplog_batch_storage.h"
#include "ha/snapshot/batch_oplog/promotion.h"
#include "ha/standby_metadata_store.h"
#include "master_service.h"
#include "master_service_test_fixture.h"

DECLARE_string(snapshot_state_touch);
DECLARE_string(snapshot_rank_mode);

namespace mooncake::test {
namespace {

class FakeKvBackend : public HaKvBackend {
   public:
    ErrorCode DeleteRange(std::string_view, std::string_view) override {
        return ErrorCode::INVALID_PARAMS;
    }
    ErrorCode Get(std::string_view key, std::string& value) override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = kvs_.find(std::string(key));
        if (it == kvs_.end()) return ErrorCode::ETCD_KEY_NOT_EXIST;
        value = it->second;
        return ErrorCode::OK;
    }
    ErrorCode Put(std::string_view key, std::string_view value) override {
        std::lock_guard<std::mutex> lock(mu_);
        kvs_[std::string(key)] = std::string(value);
        return ErrorCode::OK;
    }
    ErrorCode Range(std::string_view begin_key, std::string_view end_key,
                    size_t limit, std::vector<KvPair>& kvs) override {
        std::lock_guard<std::mutex> lock(mu_);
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
        while (hold.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        std::lock_guard<std::mutex> lock(mu_);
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

    // While set, OpLog batches do not become durable.
    std::atomic<bool> hold{false};

   private:
    std::mutex mu_;
    std::map<std::string, std::string> kvs_;
};

std::map<std::string, SnapshotNodeRecord> ById(
    const SnapshotTableImage& image) {
    std::map<std::string, SnapshotNodeRecord> nodes;
    for (const auto& record : image.nodes) nodes[record.id] = record;
    return nodes;
}

const std::string kNoneHash(64, '0');

std::string H(int i) { return std::string(63, 'a') + char('0' + i); }

ErrorCode Commit(MasterService& service, SnapshotCommitRequest request) {
    return service
        .SnapshotCommitBatch({std::move(request)}, TenantId::Default())
        .front();
}

}  // namespace

class MasterServiceSnapshotHATest : public MasterServiceTest {
   protected:
    static constexpr uint64_t kSmall = 4096;
    const std::string kSegment = "snap_ha_segment";

    void TearDown() override {
        FLAGS_snapshot_state_touch = "node";
        FLAGS_snapshot_rank_mode = "read_deadline";
        MasterServiceTest::TearDown();
    }

    // Eviction rounds under allocation pressure take one victim.
    std::unique_ptr<MasterService> MakePrimary(
        const std::string& cluster_id, double eviction_ratio = 1e-9,
        double high_watermark = DEFAULT_EVICTION_HIGH_WATERMARK_RATIO) {
        auto service = std::make_unique<MasterService>(
            MasterServiceConfig::builder()
                .set_default_kv_lease_ttl(0)
                .set_eviction_ratio(eviction_ratio)
                .set_eviction_high_watermark_ratio(high_watermark)
                .set_enable_ha(true)
                .set_enable_oplog(true)
                .set_cluster_id(cluster_id)
                .set_client_live_ttl_sec(3600)
                .build());
        EXPECT_EQ(ErrorCode::OK, MasterServiceTestPeer(*service)
                                     .SetBatchOpLogBackendForTesting(backend_));
        client_id_ = PrepareSimpleSegment(*service, kSegment).client_id;
        return service;
    }

    // root (32) -> mid (64) -> leaf (96), root -> sib; mid lost its state.
    // The service must be built with --snapshot_state_touch=chain.
    void Populate(MasterService& service) {
        ASSERT_TRUE(service.SnapshotRegister({.model_key = "m",
                                              .ns = "st",
                                              .granularity = 32,
                                              .hash_block_size = 16,
                                              .hash_algo = "sha256_cbor",
                                              .none_hash = kNoneHash,
                                              .resume = "state",
                                              .key_prefixes = {"eng@"}}));
        for (const char* key : {"a", "b", "c", "d", "s0", "s1", "s2", "s3"}) {
            ReplicateConfig config;
            config.replica_num = 1;
            ASSERT_TRUE(service.PutStart(client_id_, key, TenantId::Default(),
                                         kSmall, config));
            ASSERT_TRUE(service.PutEnd(client_id_, key, TenantId::Default(),
                                       ReplicaType::MEMORY));
        }
        auto commit = [&](const std::string& id, const std::string& parent,
                          const std::string& key, const std::string& state,
                          uint64_t position) {
            ASSERT_EQ(Commit(service, {.id = id,
                                       .parent = parent,
                                       .keys = {key},
                                       .state_keys = {state},
                                       .position = position}),
                      ErrorCode::OK);
        };
        commit("st/" + H(1), "", "a", "s0", 32);
        commit("st/" + H(3), "st/" + H(1), "b", "s1", 64);
        commit("st/" + H(5), "st/" + H(3), "c", "s2", 96);
        // A commit touches its chain: mid is the oldest after this one.
        commit("st/sib", "st/" + H(1), "d", "s3", 0);
        MasterServiceTestPeer::SnapshotLruEvict(service, true, 0);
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

    StandbySegmentInfo SegmentInfo() const {
        StandbySegmentInfo segment;
        segment.segment_name = kSegment;
        segment.transport_endpoint = kSegment;
        segment.capacity = kDefaultSegmentSize;
        segment.is_memory_segment = true;
        return segment;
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
        handoff.segments = {SegmentInfo()};
        handoff.applied_cursor = {.batch_id = last_seq_, .last_seq = last_seq_};
        handoff.max_replica_id = max_replica_id;
        EXPECT_TRUE(service->RestoreFromBatchOpLogPromotion(handoff, 1));
        return service;
    }

    static uint64_t MatchTokens(MasterService& service) {
        std::string hashes;  // raw form of H(0) .. H(7)
        for (int i = 0; i < 8; ++i) {
            hashes += std::string(31, '\xaa') + static_cast<char>(0xa0 + i);
        }
        return service
            .SnapshotMatch({.model_key = "m",
                            .hash_algo = "sha256_cbor",
                            .hash_block_size = 16,
                            .none_hash = kNoneHash,
                            .block_hashes = hashes,
                            .num_tokens = 129})
            .m_tokens;
    }

    std::shared_ptr<FakeKvBackend> backend_ = std::make_shared<FakeKvBackend>();
    UUID client_id_;
    uint64_t last_seq_{0};
};

TEST_F(MasterServiceSnapshotHATest, FailoverKeepsTableRefsAndRegistry) {
    FLAGS_snapshot_state_touch = "chain";
    const std::string cluster = "snap_ha_replay";
    auto primary = MakePrimary(cluster);
    Populate(*primary);
    const auto expected = primary->ExportSnapshotTable();
    ASSERT_EQ(expected.nodes.size(), 4u);
    ASSERT_EQ(expected.registry.size(), 1u);
    EXPECT_EQ(ById(expected).at("st/" + H(3)).has_state, false);

    auto standby = Replay(cluster, *primary);
    EXPECT_EQ(ById(standby->SnapshotNodes()), ById(expected));

    // The checkpoint (whole-snapshot) promotion path carries the table too.
    {
        std::vector<StandbyObjectEntry> objects;
        standby->Snapshot(objects);
        MasterService legacy(
            MasterServiceConfig::builder().set_enable_ha(false).build());
        ASSERT_TRUE(legacy.RestoreFromStandbySnapshot(
            objects, last_seq_, {SegmentInfo()},
            standby->SnapshotWeightMetadata()));
        EXPECT_EQ(ById(legacy.ExportSnapshotTable()), ById(expected));
        EXPECT_EQ(legacy.ExportSnapshotTable().registry, expected.registry);
    }

    auto promoted = Promote(std::move(standby));
    const auto restored = promoted->ExportSnapshotTable();
    EXPECT_EQ(ById(restored), ById(expected));
    EXPECT_EQ(restored.registry, expected.registry);
    // Restored refcounts pin the objects.
    EXPECT_EQ(promoted->Remove("c", TenantId::Default(), true).error(),
              ErrorCode::OBJECT_HAS_LEASE);
    // Not matchable before the segment is remounted (replicas unreadable).
    EXPECT_EQ(MatchTokens(*promoted), 0u);
    ASSERT_TRUE(
        promoted->ReMountSegment({MakeSegment(kSegment)}, generate_uuid()));
    EXPECT_EQ(MatchTokens(*promoted), 96u);
}

// Ranks are not replicated: a promoted master ranks the restored nodes in
// the replayed image's LRU order, below any use after the failover, under
// either rank mode.
TEST_F(MasterServiceSnapshotHATest, FailoverRanksRestoredNodesInImageOrder) {
    FLAGS_snapshot_state_touch = "chain";
    for (const std::string mode : {"read_deadline", "clock"}) {
        FLAGS_snapshot_rank_mode = mode;
        const std::string cluster = "snap_ha_rank_" + mode;
        auto primary = MakePrimary(cluster);
        Populate(*primary);
        auto standby = Replay(cluster, *primary);
        const auto image = standby->SnapshotNodes();
        const std::string root = "st/" + H(1), leaf = "st/" + H(5);
        ASSERT_EQ(image.lru, (std::vector<std::string>{root, leaf, "st/sib"}))
            << mode;
        auto promoted = Promote(std::move(standby));
        EXPECT_EQ(promoted->ExportSnapshotTable().lru, image.lru) << mode;
        // A re-commit of the root after the failover ranks it above them.
        ASSERT_EQ(Commit(*promoted, {.id = root,
                                     .keys = {"a"},
                                     .state_keys = {"s0"},
                                     .position = 32}),
                  ErrorCode::OK)
            << mode;
        EXPECT_EQ(promoted->ExportSnapshotTable().lru,
                  (std::vector<std::string>{leaf, "st/sib", root}))
            << mode;
    }
}

TEST_F(MasterServiceSnapshotHATest, BatchCommitReplays) {
    const std::string cluster = "snap_ha_batch";
    auto primary = MakePrimary(cluster);
    ASSERT_TRUE(primary->SnapshotRegister({.model_key = "m",
                                           .ns = "kv",
                                           .granularity = 16,
                                           .hash_block_size = 16,
                                           .hash_algo = "sha256_cbor",
                                           .none_hash = kNoneHash,
                                           .resume = "kv_prefix",
                                           .key_prefixes = {"eng@"}}));
    std::vector<SnapshotCommitRequest> units;
    for (int i = 0; i < 3; ++i) {
        const std::string key = "u" + std::to_string(i);
        ReplicateConfig config;
        config.replica_num = 1;
        ASSERT_TRUE(primary->PutStart(client_id_, key, TenantId::Default(),
                                      kSmall, config));
        ASSERT_TRUE(primary->PutEnd(client_id_, key, TenantId::Default(),
                                    ReplicaType::MEMORY));
        units.push_back({.id = "kv/" + H(2 * i + 1),
                         .parent = i == 0 ? "" : "kv/" + H(2 * i - 1),
                         .keys = {key},
                         .aliases = {"kv/" + H(2 * i)},
                         .position = 32 * (i + 1u)});
    }
    EXPECT_EQ(primary->SnapshotCommitBatch(units, TenantId::Default()),
              std::vector<ErrorCode>(3, ErrorCode::OK));
    MasterServiceTestPeer::SnapshotLruEvict(*primary, true, 0);  // the leaf
    const auto expected = primary->ExportSnapshotTable();
    ASSERT_EQ(expected.nodes.size(), 2u);

    auto standby = Replay(cluster, *primary);
    EXPECT_EQ(ById(standby->SnapshotNodes()), ById(expected));
    auto promoted = Promote(std::move(standby));
    EXPECT_EQ(ById(promoted->ExportSnapshotTable()), ById(expected));
    ASSERT_TRUE(
        promoted->ReMountSegment({MakeSegment(kSegment)}, generate_uuid()));
    EXPECT_EQ(MatchTokens(*promoted), 64u);
}

TEST_F(MasterServiceSnapshotHATest, FailoverDropsNodesWithMissingObjects) {
    FLAGS_snapshot_state_touch = "chain";
    const std::string cluster = "snap_ha_missing";
    auto primary = MakePrimary(cluster);
    Populate(*primary);
    auto standby = Replay(cluster, *primary);
    // The standby misses mid's KV (its PUT_END never became durable).
    ASSERT_TRUE(standby->Remove("default", "b"));
    auto promoted = Promote(std::move(standby));
    // mid goes with its subtree; root and its other child keep their state.
    const auto nodes = ById(promoted->ExportSnapshotTable());
    ASSERT_EQ(nodes.size(), 2u);
    EXPECT_TRUE(nodes.at("st/" + H(1)).has_state);
    EXPECT_TRUE(nodes.at("st/sib").has_state);
    EXPECT_EQ(promoted->Remove("a", TenantId::Default(), true).error(),
              ErrorCode::OBJECT_HAS_LEASE);
    // Objects of dropped nodes are ordinary objects again.
    EXPECT_TRUE(promoted->Remove("c", TenantId::Default(), true).has_value());
}

TEST_F(MasterServiceSnapshotHATest, EvictionWaitsForDurableRemoves) {
    // An HA release frees memory only once its REMOVE is durable; rounds
    // before that must not evict more nodes for the same excess.
    const std::string cluster = "snap_ha_inflight";
    auto primary = MakePrimary(cluster, /*eviction_ratio=*/0.1,
                               /*high_watermark=*/0.5);
    ASSERT_TRUE(primary->SnapshotRegister({.model_key = "m",
                                           .ns = "st",
                                           .granularity = 32,
                                           .hash_block_size = 16,
                                           .hash_algo = "sha256_cbor",
                                           .none_hash = kNoneHash,
                                           .resume = "state",
                                           .key_prefixes = {"eng@"}}));
    constexpr int kNodes = 12;
    for (int i = 0; i < kNodes; ++i) {  // pending: kept from eviction
        ReplicateConfig config;
        config.replica_num = 1;
        const std::string key = "eng@" + std::to_string(i);
        ASSERT_TRUE(primary->PutStart(client_id_, key, TenantId::Default(),
                                      kDefaultSegmentSize / 16, config));
        ASSERT_TRUE(primary->PutEnd(client_id_, key, TenantId::Default(),
                                    ReplicaType::MEMORY));
    }
    backend_->hold = true;
    for (int i = 0; i < kNodes; ++i) {
        ASSERT_EQ(Commit(*primary, {.id = "st/n" + std::to_string(i),
                                    .keys = {"eng@" + std::to_string(i)}}),
                  ErrorCode::OK);
    }
    // 12 of 16 against a 0.4 target: about 6 nodes.
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const size_t left = primary->ExportSnapshotTable().nodes.size();
    backend_->hold = false;
    EXPECT_GE(left, 4u);
    EXPECT_LT(left, size_t{kNodes});
}

}  // namespace mooncake::test
