// Snapshot tree page table across failover: the primary logs node changes to
// the OpLog, a standby replays them, and a promoted master restores the
// table, rebuilds refcounts and validates nodes against the objects it has.

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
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

   private:
    std::mutex mu_;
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
                                          segment_size_)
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
        segment.capacity = segment_size_;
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
    size_t segment_size_{kDefaultSegmentSize};

    // Churn on the primary, then fail over: `cut_mid_load` stops the OpLog
    // while writers still run (a crash); otherwise writers stop first and
    // the promoted table must equal the primary's.
    void RunChurnFailover(bool cut_mid_load);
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

// Writers extend chains, fork, look up and remove while LRU eviction runs
// (referenced bytes capped at a quarter of the segment). The promoted
// standby must hold a consistent subset of what was committed.
void MasterServiceSnapshotHATest::RunChurnFailover(bool cut_mid_load) {
    segment_size_ = 64 * 1024 * 1024;
    FLAGS_snapshot_lru_capacity_ratio = 0.25;
    const std::string cluster =
        cut_mid_load ? "snap_ha_churn_cut" : "snap_ha_churn_quiesced";
    auto primary = MakePrimary(cluster);

    struct Rec {
        std::string parent;
        std::vector<std::string> keys, state_keys;
    };
    std::mutex mu;
    std::map<std::string, Rec> committed;
    std::atomic<bool> stop{false};
    auto put = [&](const std::string& key) {
        ReplicateConfig config;
        config.replica_num = 1;
        return primary->PutStart(client_id_, key, TenantId::Default(), kSmall,
                                 config) &&
               primary->PutEnd(client_id_, key, TenantId::Default(),
                               ReplicaType::MEMORY);
    };
    auto writer = [&](int tid) {
        std::mt19937 rng(tid);
        std::vector<std::string> chain;
        for (int i = 0; !stop.load(); ++i) {
            const std::string id = "t" + std::to_string(tid) + "_" +
                                   std::to_string(i);
            if (rng() % 20 == 0 && chain.size() > 2) {
                chain.resize(rng() % chain.size());  // fork
            }
            std::vector<std::string> lookup(chain.rbegin(), chain.rend());
            auto status = primary->SnapshotLookup(lookup);
            std::string parent;
            for (size_t j = 0; j < status.size(); ++j) {
                if (status[j] >= 1) {
                    parent = lookup[j];
                    chain.resize(chain.size() - j);
                    break;
                }
            }
            if (parent.empty()) chain.clear();
            Rec rec{parent, {id + "/k0", id + "/k1"}, {id + "/s0", id + "/s1"}};
            bool ok = true;
            for (const auto& k : rec.keys) ok = ok && put(k);
            for (const auto& k : rec.state_keys) ok = ok && put(k);
            if (!ok) continue;
            {
                std::lock_guard<std::mutex> lock(mu);
                committed[id] = rec;
            }
            if (Commit(*primary, id, parent, rec.keys, rec.state_keys)) {
                chain.push_back(id);
            }
            if (rng() % 50 == 0 && !chain.empty()) {
                primary->SnapshotRemove({chain[rng() % chain.size()]});
            }
            if (!cut_mid_load) {
                // Stay inside the OpLog writer's admission window, so no
                // append is dropped and the replica must be exact.
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    };
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) threads.emplace_back(writer, t);
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    if (cut_mid_load) {
        primary->StopBatchOpLogWriter();  // the primary dies here
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    stop = true;
    for (auto& t : threads) t.join();
    const auto primary_stats = primary->GetSnapshotStats();
    ASSERT_GT(primary_stats.evict_leaf + primary_stats.evict_state_only, 0u);
    const auto primary_image = primary->ExportSnapshotTable();

    // The promoted master runs without the cap: no eviction under the checks.
    FLAGS_snapshot_lru_capacity_ratio = 0.0;
    auto standby = Replay(cluster, *primary);
    const auto standby_nodes = ById(standby->SnapshotNodes());
    const auto t0 = std::chrono::steady_clock::now();
    auto promoted = Promote(std::move(standby));
    const auto promote_ms = std::chrono::duration_cast<
        std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
                                .count();
    const auto image = promoted->ExportSnapshotTable();
    const auto stats = promoted->GetSnapshotStats();
    LOG(INFO) << "churn: commits=" << committed.size()
              << " primary_nodes=" << primary_stats.nodes
              << " promoted_nodes=" << image.nodes.size()
              << " restore_invalidated=" << stats.restore_invalidated
              << " oplog_append_failures="
              << primary_stats.oplog_append_failures
              << " promote_ms=" << promote_ms;
    ASSERT_GT(image.nodes.size(), 0u);
    if (!cut_mid_load) {
        // Diff primary vs replayed standby (before validation) vs promoted.
        const auto want = ById(primary_image);
        auto diff = [&](const std::map<std::string, SnapshotNodeRecord>& got,
                        const char* name) {
            size_t extra = 0, missing = 0, state = 0, other = 0;
            std::string example;
            for (const auto& [id, n] : got) {
                auto it = want.find(id);
                if (it == want.end()) {
                    if (example.empty()) example = "extra " + id;
                    ++extra;
                } else if (it->second.has_state != n.has_state) {
                    if (example.empty()) example = "state " + id;
                    ++state;
                } else if (!(it->second == n)) {
                    ++other;
                }
            }
            for (const auto& [id, n] : want) missing += got.count(id) == 0;
            LOG(INFO) << name << ": nodes=" << got.size() << " extra=" << extra
                      << " missing=" << missing << " has_state_diff=" << state
                      << " other_diff=" << other << " e.g. " << example;
            return extra + missing + state + other;
        };
        EXPECT_EQ(diff(standby_nodes, "standby"), 0u);
        EXPECT_EQ(diff(ById(image), "promoted"), 0u);
        EXPECT_EQ(stats.restore_invalidated, 0u);
        EXPECT_EQ(primary_stats.oplog_append_failures, 0u);
    }
    // The segment's client comes back: restored replicas become readable.
    ASSERT_TRUE(promoted
                    ->ReMountSegment({MakeSegment(kSegment, kDefaultSegmentBase,
                                                  segment_size_)},
                                     generate_uuid())
                    .has_value());

    // Every restored node is a committed record, its parent is restored,
    // its objects exist, and the refcounts equal the listings.
    const auto nodes = ById(image);
    std::unordered_map<std::string, uint32_t> want_refs;
    std::vector<std::string> ids;
    for (const auto& [id, node] : nodes) {
        ids.push_back(id);
        auto it = committed.find(id);
        ASSERT_NE(it, committed.end()) << id;
        EXPECT_EQ(node.parent, it->second.parent) << id;
        EXPECT_EQ(node.keys, it->second.keys) << id;
        if (node.has_state) {
            EXPECT_EQ(node.state_keys, it->second.state_keys) << id;
        }
        if (!node.parent.empty()) {
            EXPECT_EQ(nodes.count(node.parent), 1u) << id;
        }
        for (const auto& k : node.keys) {
            ++want_refs[TenantId::Default().MakeScopedKey(k)];
            EXPECT_TRUE(Exists(*promoted, k)) << k;
        }
        for (const auto& k : node.state_keys) {
            ++want_refs[TenantId::Default().MakeScopedKey(k)];
            EXPECT_TRUE(Exists(*promoted, k)) << k;
        }
        EXPECT_EQ(promoted->SnapshotLookup({id}),
                  std::vector<int>({node.has_state ? 2 : 1}))
            << id;
    }
    EXPECT_EQ(promoted->SnapshotObjectRefsForTest(), want_refs);
    // Objects the promoted master lists that the old primary no longer
    // holds: their memory may have been reused there.
    size_t gone_on_primary = 0;
    for (const auto& [scoped, n] : want_refs) {
        (void)n;
        const auto key = TenantId::ParseScopedKey(scoped).second;
        gone_on_primary += primary->GetReplicaList(key, TenantId::Default())
                                   .has_value()
                               ? 0
                               : 1;
    }
    LOG(INFO) << "churn: listed_objects=" << want_refs.size()
              << " gone_on_primary=" << gone_on_primary;

    // No stuck pins: dropping every node releases every reference.
    for (int round = 0; round < 3; ++round) promoted->SnapshotRemove(ids);
    EXPECT_EQ(promoted->GetSnapshotStats().nodes, 0u);
    EXPECT_TRUE(promoted->SnapshotObjectRefsForTest().empty());
}

TEST_F(MasterServiceSnapshotHATest, FailoverUnderChurnKeepsInvariants) {
    RunChurnFailover(/*cut_mid_load=*/true);
}

TEST_F(MasterServiceSnapshotHATest, QuiescedFailoverUnderChurnIsExact) {
    RunChurnFailover(/*cut_mid_load=*/false);
}


TEST_F(MasterServiceSnapshotHATest, RegistryAndAliasesSurviveFailover) {
    const std::string cluster = "snap_ha_registry";
    auto primary = MakePrimary(cluster);
    const SnapshotNamespaceSpec hybrid{.model_key = "m",
                                       .ns = "hy",
                                       .granularity = 32,
                                       .hash_block_size = 16,
                                       .hash_algo = "sha256_cbor",
                                       .none_hash = "abcd",
                                       .lookahead = 0,
                                       .resume = "state"};
    const SnapshotNamespaceSpec dense{.model_key = "m",
                                      .ns = "kv",
                                      .granularity = 16,
                                      .hash_block_size = 16,
                                      .hash_algo = "sha256_cbor",
                                      .none_hash = "abcd",
                                      .lookahead = 2,
                                      .resume = "kv_prefix"};
    ASSERT_EQ(primary->SnapshotRegister(hybrid), true);
    ASSERT_EQ(primary->SnapshotRegister(dense), true);
    ASSERT_EQ(primary->SnapshotRegister(dense), false);  // not logged again
    Put(*primary, {"a", "b", "c", "s"});
    const std::vector<std::string> h{"h0", "h1", "h2", "h3"};
    const SnapshotMatchKey key{.model_key = "m",
                               .hash_algo = "sha256_cbor",
                               .hash_block_size = 16,
                               .none_hash = "abcd"};
    auto id = [&](const std::string& ns, int pos) {
        std::string hex;
        for (unsigned char c : h[pos / 16 - 1]) {
            static constexpr char kDigits[] = "0123456789abcdef";
            hex.push_back(kDigits[c >> 4]);
            hex.push_back(kDigits[c & 0xf]);
        }
        return ns + "/" + hex;
    };
    ASSERT_TRUE(primary->SnapshotCommit(id("kv", 48), "", {"a", "b", "c"}, {},
                                        "", TenantId::Default(),
                                        {id("kv", 16), id("kv", 32)}));
    ASSERT_TRUE(Commit(*primary, id("hy", 32), "", {"a", "b"}, {"s"}));
    const auto expected_match = primary->SnapshotMatch(key, h, false, 100);
    ASSERT_TRUE(expected_match);
    EXPECT_EQ(expected_match->m_tokens, 48u);
    const auto expected = primary->ExportSnapshotTable();

    auto standby = Replay(cluster, *primary);
    const auto replayed = standby->SnapshotNodes();
    EXPECT_EQ(ById(replayed), ById(expected));
    EXPECT_EQ(replayed.registry, expected.registry);

    // The checkpoint (whole-snapshot) path carries the registry too.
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
        EXPECT_EQ(legacy.SnapshotRegistry("m"),
                  std::vector<SnapshotNamespaceSpec>({hybrid, dense}));
    }

    auto promoted = Promote(std::move(standby));
    EXPECT_EQ(promoted->SnapshotRegistry("m"),
              std::vector<SnapshotNamespaceSpec>({hybrid, dense}));
    auto match = promoted->SnapshotMatch(key, h, false, 100);
    ASSERT_TRUE(match);
    EXPECT_EQ(match->m_tokens, 48u);
    EXPECT_EQ(match->snapshot_id, expected_match->snapshot_id);
    // A new master instance: another epoch.
    EXPECT_NE(match->epoch, expected_match->epoch);
    EXPECT_EQ(promoted->SnapshotMatch(key, h, false, 35)->snapshot_id,
              id("hy", 32));
    EXPECT_EQ(promoted->SnapshotLookup({id("kv", 16)}), std::vector<int>({2}));
}

}  // namespace mooncake::test
