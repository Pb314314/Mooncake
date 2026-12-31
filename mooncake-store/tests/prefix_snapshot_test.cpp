#include "master_service_test_fixture.h"

#include <random>
#include <set>
#include <thread>

namespace mooncake::test {

class PrefixSnapshotTest : public MasterServiceTest {
   protected:
    void SetUp() override {
        MasterServiceTest::SetUp();
        // Without a lease every object is evictable, in the order of its last
        // read, as soon as it is stored.
        service_ = std::make_unique<MasterService>(
            MasterServiceConfig::builder().set_default_kv_lease_ttl(0).build());
        client_ = PrepareSimpleSegment(*service_).client_id;
    }

    void Put(const std::vector<std::string>& keys) {
        for (const auto& key : keys) {
            if (!Exists(key)) PutCompletedObject(*service_, client_, key, {});
        }
    }
    // Snapshot "a" owns KV "k:a" and state "s:a"; ids are one byte.
    static PrefixSnapshot Make(const std::string& id, const std::string& parent,
                               bool tip = true) {
        return {id, parent, {"k:" + id}, {"s:" + id}, tip};
    }
    ErrorCode Commit(const PrefixSnapshot& snapshot) {
        const auto result = service_->CommitPrefixSnapshot(snapshot, tenant_);
        return result ? ErrorCode::OK : result.error();
    }
    void PutAndCommit(const std::string& id, const std::string& parent,
                      bool tip = true) {
        Put({"k:" + id, "s:" + id});
        ASSERT_EQ(Commit(Make(id, parent, tip)), ErrorCode::OK);
    }
    // How many of `ids` end with the snapshot found.
    int Match(const std::string& ids, bool lease = true, uint32_t held = 0) {
        return service_->MatchPrefixSnapshot(ids, 1, held, lease, tenant_)
            .value();
    }
    bool Exists(const std::string& key) {
        return service_->ProbeKey(key, tenant_).value();
    }
    void Remove(const std::string& key) {
        ASSERT_TRUE(service_->Remove(key, tenant_, /*force=*/true));
    }
    void Evict(double ratio) {
        MasterServiceTestPeer(*service_).RunBatchEvictForTesting(ratio, ratio);
    }
    // Eviction ranks reads in buckets of 100 ms.
    static void NextRank() {
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
    }

    const TenantId tenant_ = TenantId::Default();
    std::unique_ptr<MasterService> service_;
    UUID client_;
};

TEST_F(PrefixSnapshotTest, MatchReturnsTheDeepestUsableCandidate) {
    PutAndCommit("a", "");
    PutAndCommit("b", "a");
    PutAndCommit("c", "b");
    EXPECT_EQ(Match("abcx"), 3);
    EXPECT_EQ(Match("ab"), 2);
    EXPECT_EQ(Match("xy"), 0);
    Remove("s:c");  // cannot resume at c, but at b
    EXPECT_EQ(Match("abcx"), 2);
    Remove("k:b");  // breaks the chain of b and c
    EXPECT_EQ(Match("abcx"), 1);
}

TEST_F(PrefixSnapshotTest, MatchSkipsTheKvTheCallerHolds) {
    PutAndCommit("a", "");
    PutAndCommit("b", "a");
    PutAndCommit("c", "b");
    Remove("k:a");
    EXPECT_EQ(Match("abc"), 0);
    EXPECT_EQ(Match("abc", true, 1), 3);
    EXPECT_EQ(Match("abc", true, 3), 3);  // nothing deeper than the caller has
    EXPECT_EQ(service_->MatchPrefixSnapshot("abc", 1, 4, true, tenant_).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(Match("axbc", true, 2), 4);  // x is no snapshot
    Remove("k:c");
    EXPECT_EQ(Match("abc", true, 1), 2);
    Remove("k:b");
    EXPECT_EQ(Match("abc", true, 1), 1);
}

TEST_F(PrefixSnapshotTest, HeldInsideASnapshotStillNeedsAllItsKv) {
    // A repaired chain: "b" holds the KV of the candidate before it too.
    Put({"k:a", "k:b", "s:b"});
    ASSERT_EQ(Commit({"b", "", {"k:a", "k:b"}, {"s:b"}, true}), ErrorCode::OK);
    PutAndCommit("c", "b");
    EXPECT_EQ(Match("abc", true, 1), 3);
    Remove("k:a");
    EXPECT_EQ(Match("abc", true, 1), 1);
    EXPECT_EQ(Match("abc", true, 2), 3);
}

TEST_F(PrefixSnapshotTest, MatchFallsBackToASnapshotOfAnotherChain) {
    PutAndCommit("a", "");
    PutAndCommit("c", "a");  // a long prompt
    PutAndCommit("b", "a");  // one that branches off before c
    Remove("s:c");
    EXPECT_EQ(Match("abc"), 2);
}

TEST_F(PrefixSnapshotTest, MatchLeasesOnlyWhatItFound) {
    PutAndCommit("a", "");
    PutAndCommit("b", "a");
    PutAndCommit("d", "a");
    Put({"w"});
    ASSERT_EQ(Commit({"c", "b", {"k:b"}, {"s:b", "w"}, true}), ErrorCode::OK);
    Remove("w");  // c lost one state and keeps the other.
    auto& ns = MasterServiceTestPeer(*service_).GetOrCreateNamespace(tenant_);
    const auto lease = [&](const std::string& key) {
        return ns.objects.Write(key)->metadata().EvictionDeadline();
    };
    const auto kv_a = lease("k:a"), kv_d = lease("k:d");
    const auto state_a = lease("s:a"), state_b = lease("s:b");
    const auto state_d = lease("s:d");
    NextRank();
    EXPECT_EQ(Match("adc", /*lease=*/false), 2);
    EXPECT_EQ(lease("k:a"), kv_a);
    EXPECT_EQ(lease("s:d"), state_d);
    EXPECT_EQ(Match("adc", /*lease=*/true), 2);
    EXPECT_GT(lease("k:a"), kv_a);
    EXPECT_GT(lease("k:d"), kv_d);
    EXPECT_GT(lease("s:d"), state_d);
    EXPECT_EQ(lease("s:a"), state_a);
    EXPECT_EQ(lease("s:b"), state_b);
}

TEST_F(PrefixSnapshotTest, CommitIsAllOrNothing) {
    Put({"k:a"});
    EXPECT_EQ(Commit(Make("a", "")), ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_EQ(Match("a"), 0);
    PutAndCommit("a", "");
    Put({"k:b", "s:b"});
    EXPECT_EQ(Commit(Make("b", "x")), ErrorCode::OBJECT_NOT_FOUND);
    Remove("k:a");
    EXPECT_EQ(Commit(Make("b", "a")), ErrorCode::OBJECT_NOT_FOUND);
    EXPECT_EQ(Match("ab"), 0);
}

TEST_F(PrefixSnapshotTest, AnEmptySnapshotIsRejected) {
    PutAndCommit("x", "");
    EXPECT_EQ(Commit({"a", "", {}, {}, true}), ErrorCode::INVALID_PARAMS);
}

TEST_F(PrefixSnapshotTest, CommitReplacesASnapshotWhoseChainBroke) {
    PutAndCommit("a", "");
    PutAndCommit("b", "a");
    Remove("k:a");
    ASSERT_EQ(Match("ab"), 0);
    EXPECT_EQ(Commit(Make("b", "")), ErrorCode::OK);
    EXPECT_EQ(Match("ab"), 2);
}

TEST_F(PrefixSnapshotTest, SupersededStateIsEvictedFirst) {
    PutAndCommit("x", "");
    NextRank();
    PutAndCommit("a", "");
    PutAndCommit("b", "a");
    // x is older, but a chain has moved on from a.
    Evict(1.0 / 6);
    EXPECT_FALSE(Exists("s:a"));
    EXPECT_EQ(Match("x", false), 1);
    EXPECT_EQ(Match("ab", false), 2);
}

TEST_F(PrefixSnapshotTest, ForkPointsAndCheckpointsAreNotSuperseded) {
    PutAndCommit("x", "");
    NextRank();
    PutAndCommit("a", "");
    PutAndCommit("b", "a");
    PutAndCommit("c", "a");
    PutAndCommit("p", "", /*tip=*/false);
    PutAndCommit("q", "p");
    Evict(2.0 / 12);
    EXPECT_EQ(Match("x", false), 0);
    EXPECT_EQ(Match("a", false), 1);
    EXPECT_EQ(Match("p", false), 1);
}

TEST_F(PrefixSnapshotTest, AStateNeededAgainKeepsItsPrefixAge) {
    PutAndCommit("x", "");
    NextRank();
    ReplicateConfig config;
    config.prefix_positions = std::vector<uint64_t>{100000};
    PutCompletedObject(*service_, client_, "s:a", config);
    PutAndCommit("a", "");
    PutAndCommit("b", "a");
    PutAndCommit("c", "a");
    // x is older, but s:a is far into its prefix.
    Evict(1.0 / 8);
    EXPECT_FALSE(Exists("s:a"));
    EXPECT_EQ(Match("x", false), 1);
}

TEST_F(PrefixSnapshotTest, AStateOfAnotherSizeIsAnOrdinaryObject) {
    PutAndCommit("x", "");
    NextRank();
    PutAndCommit("a", "");
    PutAndCommit("b", "a");
    // Drops the object and publishes a new one under the same lock.
    ASSERT_TRUE(service_->UpsertStart(client_, "s:a", tenant_, 4096, {}));
    ASSERT_TRUE(
        service_->UpsertEnd(client_, "s:a", tenant_, ReplicaType::MEMORY));
    Evict(1.0 / 6);
    EXPECT_TRUE(Exists("s:a"));
    EXPECT_EQ(Match("x", false), 0);
}

TEST_F(PrefixSnapshotTest, SupersededRanksAsTheLargestPrefixAge) {
    ReplicateConfig config;
    config.prefix_positions = std::vector<uint64_t>{uint64_t{1} << 40};
    for (const bool aged_is_older : {true, false}) {
        if (aged_is_older) {
            PutCompletedObject(*service_, client_, "aged", config);
            NextRank();
        }
        PutAndCommit("a", "");
        PutAndCommit("b", "a");
        if (!aged_is_older) {
            NextRank();
            PutCompletedObject(*service_, client_, "aged", config);
        }
        Evict(1.0 / 5);
        EXPECT_EQ(Exists("aged"), !aged_is_older);
        EXPECT_EQ(Exists("s:a"), aged_is_older);
        (void)service_->RemoveAll(tenant_, /*force=*/true);
    }
}

TEST_F(PrefixSnapshotTest, SupersededStatesKeepTheirLease) {
    service_ = std::make_unique<MasterService>(
        MasterServiceConfig::builder().set_default_kv_lease_ttl(2000).build());
    client_ = PrepareSimpleSegment(*service_).client_id;
    PutAndCommit("x", "");
    NextRank();
    PutAndCommit("a", "");
    PutAndCommit("b", "a");
    Evict(1.0);
    EXPECT_TRUE(Exists("s:a"));
    std::this_thread::sleep_for(std::chrono::milliseconds(2200));
    Evict(1.0 / 6);
    EXPECT_FALSE(Exists("s:a"));
    EXPECT_EQ(Match("x", false), 1);
}

TEST_F(PrefixSnapshotTest, SoftPinsAndGroupsOutrankSuperseded) {
    ReplicateConfig pinned, grouped;
    pinned.soft_pin_action = SoftPinAction::ENABLE;
    grouped.group_ids = std::vector<std::string>{"g"};
    for (const auto& config : {pinned, grouped}) {
        PutAndCommit("x", "");
        NextRank();
        PutCompletedObject(*service_, client_, "s:a", config);
        PutAndCommit("a", "");
        PutAndCommit("b", "a");
        Evict(1.0 / 6);
        EXPECT_TRUE(Exists("s:a"));
        EXPECT_EQ(Match("x", false), 0);
        (void)service_->RemoveAll(tenant_, /*force=*/true);
    }
}

// Overlapping windows: w2 is a state of both a and b.
TEST_F(PrefixSnapshotTest, AStateTheChildSharesIsNotSuperseded) {
    PutAndCommit("x", "");
    NextRank();
    Put({"k:a", "k:b", "w1", "w2", "w3"});
    const PrefixSnapshot a{"a", "", {"k:a"}, {"w1", "w2"}, true};
    ASSERT_EQ(Commit(a), ErrorCode::OK);
    ASSERT_EQ(Commit({"b", "a", {"k:b"}, {"w2", "w3"}, true}), ErrorCode::OK);
    ASSERT_EQ(Commit(a), ErrorCode::OK);  // another request, up to a only
    Evict(2.0 / 7);
    EXPECT_FALSE(Exists("w1"));
    EXPECT_EQ(Match("ab", false), 2);
}

TEST_F(PrefixSnapshotTest, AStateAForkPointSharesIsNotSuperseded) {
    PutAndCommit("x", "");
    NextRank();
    Put({"k:a", "k:b", "k:c", "v", "w"});
    ASSERT_EQ(Commit({"a", "", {"k:a"}, {"v", "w"}, true}), ErrorCode::OK);
    ASSERT_EQ(Commit({"b", "a", {"k:b"}, {"v", "w"}, true}), ErrorCode::OK);
    ASSERT_EQ(Commit({"c", "a", {"k:c"}, {"v", "w"}, true}), ErrorCode::OK);
    PutAndCommit("d", "b");  // supersedes b, but a still needs both
    Evict(1.0 / 9);
    EXPECT_EQ(Match("a", false), 1);
}

// Two prompts that part where there is no snapshot.
TEST_F(PrefixSnapshotTest, AStateAnotherChainSharesIsNotSuperseded) {
    PutAndCommit("x", "");
    NextRank();
    Put({"k:a", "k:b", "w"});
    ASSERT_EQ(Commit({"a", "", {"k:a"}, {"w"}, true}), ErrorCode::OK);
    ASSERT_EQ(Commit({"b", "", {"k:b"}, {"w"}, true}), ErrorCode::OK);
    PutAndCommit("c", "a");
    Evict(1.0 / 7);
    EXPECT_EQ(Match("b", false), 1);
}

TEST_F(PrefixSnapshotTest, ASharedStateIsEvictedFirstOnceAllAreSuperseded) {
    PutAndCommit("x", "");
    NextRank();
    Put({"k:a", "k:b", "w"});
    ASSERT_EQ(Commit({"a", "", {"k:a"}, {"w"}, true}), ErrorCode::OK);
    ASSERT_EQ(Commit({"b", "a", {"k:b"}, {"w"}, true}), ErrorCode::OK);
    PutAndCommit("c", "b");
    Evict(1.0 / 7);
    EXPECT_FALSE(Exists("w"));
    EXPECT_EQ(Match("abc", false), 3);
}

TEST_F(PrefixSnapshotTest, ACommitReplacesTheStatesAndTheTip) {
    PutAndCommit("a", "");
    Remove("s:a");
    Put({"t:a"});
    ASSERT_EQ(Commit({"a", "", {"k:a"}, {"t:a"}, true}), ErrorCode::OK);
    EXPECT_EQ(Match("a"), 1);
    PutAndCommit("x", "");
    NextRank();
    ASSERT_EQ(Commit({"a", "", {"k:a"}, {"t:a"}, false}), ErrorCode::OK);
    PutAndCommit("b", "a");
    Evict(1.0 / 6);
    EXPECT_TRUE(Exists("t:a"));
}

TEST_F(PrefixSnapshotTest, AParentLeftByItsOnlyChildIsNotSuperseded) {
    PutAndCommit("p", "");
    PutAndCommit("a", "p");
    PutAndCommit("b", "a");
    Remove("k:p");
    ASSERT_EQ(Commit(Make("b", "")), ErrorCode::OK);
    NextRank();
    PutAndCommit("x", "");
    Put({"k:p"});
    // a is a leaf again: the read by its chain's repair is newer than x.
    NextRank();
    ASSERT_EQ(Match("pa"), 2);
    Evict(1.0 / 8);
    EXPECT_TRUE(Exists("s:a"));
}

TEST_F(PrefixSnapshotTest, ACommitKeepsTheChainAsRecentAsItsEnd) {
    PutAndCommit("a", "", /*tip=*/false);
    NextRank();
    PutAndCommit("x", "");
    NextRank();
    PutAndCommit("b", "a");
    // Oldest first: the state of a, which no request came back to, then x.
    Evict(3.0 / 6);
    EXPECT_EQ(Match("x", false), 0);
    EXPECT_EQ(Match("ab", false), 2);
}

// A match leases the chain past the commit that follows it. A snapshot ranked
// by the time of its commit would go before the KV that only it uses.
TEST_F(PrefixSnapshotTest, ACommitRanksASnapshotNoLowerThanItsChain) {
    service_ = std::make_unique<MasterService>(
        MasterServiceConfig::builder().set_default_kv_lease_ttl(60000).build());
    client_ = PrepareSimpleSegment(*service_).client_id;
    PutAndCommit("a", "");
    ASSERT_EQ(Match("a"), 1);
    PutAndCommit("b", "a");
    const auto rank = [&](const std::string& key) {
        const auto object = MasterServiceTestPeer::ReadObject(
            *service_,
            MasterServiceTestPeer(*service_).MakeObjectIdentityForRequest(
                key, tenant_));
        return object->metadata().EvictionDeadline();
    };
    EXPECT_GE(rank("k:b"), rank("k:a"));
    EXPECT_GE(rank("s:b"), rank("k:a"));
}

TEST_F(PrefixSnapshotTest, DeadChainsDoNotAccumulate) {
    const auto id = [](int chain, int depth) {
        return std::to_string(chain) + "-" + std::to_string(depth);
    };
    const auto& index = MasterServiceTestPeer(*service_)
                            .GetOrCreateNamespace(tenant_)
                            .snapshots;
    for (int i = 0; i < 100; ++i) {
        for (int d = 0; d < 20; ++d) {
            PutAndCommit(id(i, d), d ? id(i, d - 1) : "");
        }
        if (i < 98) (void)service_->RemoveAll(tenant_, /*force=*/true);
    }
    int left = 0;
    for (int i = 0; i < 100; ++i) {
        for (int d = 0; d < 20; ++d) left += !index.Chain(id(i, d)).empty();
    }
    EXPECT_GE(left, 40);
    EXPECT_LE(left, 100);
}

TEST_F(PrefixSnapshotTest, ACommitNamesTheParentItLeft) {
    metadata::PrefixSnapshotIndex index;
    const auto commit = [&](const std::string& id, const std::string& parent) {
        std::set<std::string> ids;
        const auto committed = index.Commit(Make(id, parent));
        if (!committed) return ids;
        for (const auto& ref : committed->changed) ids.insert(ref->id);
        return ids;
    };
    using Ids = std::set<std::string>;
    EXPECT_EQ(commit("p", ""), Ids{"p"});
    EXPECT_EQ(commit("q", ""), Ids{"q"});
    EXPECT_EQ(commit("x", "p"), (Ids{"p", "x"}));
    EXPECT_FALSE(index.Needed("s:p"));
    EXPECT_EQ(commit("x", "q"), (Ids{"p", "q", "x"}));
    EXPECT_TRUE(index.Needed("s:p"));
    EXPECT_FALSE(index.Needed("s:q"));
    EXPECT_TRUE(index.Needed("s:x"));
    EXPECT_EQ(commit("p", "x"), (Ids{"p", "x"}));
    EXPECT_EQ(commit("q", "p"), Ids{});  // below q
}

TEST_F(PrefixSnapshotTest, RacingCommitsLeaveEveryStateRankedByItsNeed) {
    // Snapshots move between parents and share states with their neighbours.
    const auto name = [](int i) { return std::string(1, 'a' + i % 20); };
    for (int i = 0; i < 20; ++i) PutAndCommit(name(i), "");
    auto& ns = MasterServiceTestPeer(*service_).GetOrCreateNamespace(tenant_);
    for (int round = 0; round < 100; ++round) {
        std::vector<std::thread> workers;
        for (int w = 0; w < 8; ++w) {
            workers.emplace_back([&, w] {
                std::minstd_rand random(round * 8 + w + 1);
                for (int i = 0; i < 4; ++i) {
                    const int id = random() % 20;
                    auto snapshot = Make(name(id), name(random() % 20));
                    if (random() % 4 == 0) snapshot.parent.clear();
                    snapshot.state_keys.push_back("s:" + name(id + 1));
                    (void)Commit(snapshot);
                }
            });
        }
        for (auto& worker : workers) worker.join();
        for (int i = 0; i < 20; ++i) {
            const std::string key = "s:" + name(i);
            const bool first = ns.objects.Write(key)->owner_state().evict_first;
            EXPECT_NE(first, ns.snapshots.Needed(key)) << key;
        }
    }
}

TEST_F(PrefixSnapshotTest, CommitsMatchesAndEvictionRunTogether) {
    std::atomic<bool> stop{false};
    std::thread evictor([&] {
        while (!stop) Evict(0.2);
    });
    std::vector<std::thread> workers;
    for (int w = 0; w < 8; ++w) {
        workers.emplace_back([&, w] {
            const std::string root = "r" + std::to_string(w % 2);
            for (int i = 0; i < 300; ++i) {
                const std::string id =
                    std::to_string(w) + "-" + std::to_string(i % 20);
                for (const auto& name : {root, id}) {
                    for (const auto& key : {"k:" + name, "s:" + name}) {
                        if (service_->PutStart(client_, key, tenant_, 1024,
                                               {})) {
                            (void)service_->PutEnd(client_, key, tenant_,
                                                   ReplicaType::MEMORY);
                        }
                    }
                }
                (void)Commit(Make(root, ""));
                (void)Commit(Make(id, root));
                (void)service_->MatchPrefixSnapshot(id, id.size(), 0, true,
                                                    tenant_);
            }
        });
    }
    for (auto& worker : workers) worker.join();
    stop = true;
    evictor.join();
    for (int i = 0; i < 2; ++i) PutAndCommit(i ? "b" : "a", i ? "a" : "");
    EXPECT_EQ(Match("ab"), 2);
}

}  // namespace mooncake::test
