#include "prefix_index.h"

#include <gtest/gtest.h>

#include <atomic>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mooncake {
namespace {

using Commit = PrefixNodeCommit;
using Codes = std::vector<ErrorCode>;

const TenantId kTenant("tenant-a");
const TenantId kOther("tenant-b");

// An object store: objects by scoped key, and which ones are referenced.
// Evictions go through it too.
class FakeObjects : public PrefixIndexManager::Objects,
                    public PrefixIndexManager::EvictionRound {
   public:
    struct Object {
        uint64_t size = 1;
        bool complete = true;
        bool marked = false;
        bool held = false;  // pinned or leased: Evict keeps it
    };

    void Put(const TenantId& tenant, const std::string& key, uint64_t size = 1,
             bool complete = true) {
        objects[tenant.MakeScopedKey(key)] = {.size = size,
                                              .complete = complete};
    }
    bool Has(const TenantId& tenant, const std::string& key) const {
        return objects.count(tenant.MakeScopedKey(key)) > 0;
    }
    bool Marked(const TenantId& tenant, const std::string& key) const {
        auto it = objects.find(tenant.MakeScopedKey(key));
        return it != objects.end() && it->second.marked;
    }
    size_t MarkedCount() const {
        size_t n = 0;
        for (const auto& [k, o] : objects) n += o.marked;
        return n;
    }

    std::optional<uint64_t> Reference(const TenantId& tenant,
                                      const std::string& key) override {
        ++references;
        if (throw_at != 0 && references == throw_at) {
            throw std::runtime_error("injected");
        }
        auto it = objects.find(tenant.MakeScopedKey(key));
        if (it == objects.end() || !it->second.complete) return std::nullopt;
        EXPECT_FALSE(it->second.marked) << key;
        it->second.marked = true;
        return it->second.size;
    }

    void Release(const TenantId& tenant, const std::string& key,
                 ReleaseMode mode) noexcept override {
        if (mode == ReleaseMode::kUndo) ++undone;
        auto it = objects.find(tenant.MakeScopedKey(key));
        if (it != objects.end()) it->second.marked = false;
    }

    // A held object stays, and counts as an evicted one does.
    uint64_t Evict(const TenantId& tenant,
                   const std::string& key) noexcept override {
        auto it = objects.find(tenant.MakeScopedKey(key));
        if (it == objects.end() || !it->second.marked) return 0;
        it->second.marked = false;
        const uint64_t size = it->second.size;
        if (!it->second.held) {
            evicted.push_back(key);
            objects.erase(it);
        }
        return size;
    }

    std::map<std::string, Object> objects;
    std::vector<std::string> evicted;
    size_t references = 0;
    size_t undone = 0;
    size_t throw_at = 0;
};

class PrefixIndexTest : public ::testing::Test {
   protected:
    void SetUp() override { Reset(std::chrono::microseconds(500)); }

    void Reset(std::chrono::microseconds hold_budget) {
        index_.reset();
        index_ = std::make_unique<PrefixIndexManager>(
            objects_, PrefixIndexManager::Options{
                          .lease_ttl = std::chrono::milliseconds(kTtl),
                          .hold_budget = hold_budget,
                          .now_ms = [this] { return now_; }});
    }

    ErrorCode Create(const std::string& name, PrefixResume resume,
                     const TenantId& tenant = kTenant,
                     const std::string& token = "t") {
        return index_->Create(tenant, name, token, {.resume = resume});
    }

    Codes CommitB(const TenantId& tenant, const std::string& name,
                  const std::vector<Commit>& nodes) {
        auto codes = index_->CommitBatch(tenant, name, nodes);
        EXPECT_TRUE(codes.has_value());
        return codes ? *codes : Codes{};
    }

    uint64_t EvictB(const TenantId* tenant, uint64_t goal) {
        return index_->Evict(tenant, goal, objects_).bytes;
    }

    void Drain() {
        while (!index_->Maintain()) {
        }
    }

    // A node with keys "k:<id>" and tail "t:<id>", put unless they exist.
    Commit Node(const std::string& id, const std::string& parent,
                bool tail = false, const TenantId& tenant = kTenant) {
        Commit c{.id = id, .parent = parent, .keys = {"k:" + id}};
        if (tail) c.tail_keys = {"t:" + id};
        for (const auto& key : c.keys) {
            if (!objects_.Has(tenant, key)) objects_.Put(tenant, key);
        }
        for (const auto& key : c.tail_keys) {
            if (!objects_.Has(tenant, key)) objects_.Put(tenant, key);
        }
        return c;
    }

    // Node with a tail and `kind`.
    Commit Tail(const std::string& id, const std::string& parent,
                PrefixNodeKind kind) {
        Commit c = Node(id, parent, true);
        c.kind = kind;
        return c;
    }

    // The first object a round wanting one byte evicts: its victim's tail.
    std::string EvictOne() {
        objects_.evicted.clear();
        EvictB(nullptr, 1);
        return objects_.evicted.empty() ? "" : objects_.evicted.front();
    }

    int32_t Match(const std::string& name, const std::vector<std::string>& ids,
                  bool lease = true, const TenantId& tenant = kTenant) {
        std::string packed;
        for (const auto& id : ids) {
            EXPECT_EQ(id.size(), ids[0].size());
            packed += id;
        }
        auto result = index_->Match(tenant, name, packed, ids[0].size(), lease);
        EXPECT_TRUE(result.has_value());
        return result ? result->deepest_index : -2;
    }

    void ExpectConsistent() {
        Drain();
        EXPECT_EQ(index_->GetStats().referenced_objects,
                  objects_.MarkedCount());
    }

    static constexpr int64_t kTtl = 100;
    std::mt19937 rng_;
    FakeObjects objects_;
    int64_t now_ = 1000;
    std::unique_ptr<PrefixIndexManager> index_;
};

TEST_F(PrefixIndexTest, CreateIsIdempotentAndRefusesAnotherToken) {
    EXPECT_EQ(Create("a", PrefixResume::kNode), ErrorCode::OK);
    EXPECT_EQ(Create("a", PrefixResume::kNode), ErrorCode::OK);
    EXPECT_EQ(Create("a", PrefixResume::kNode, kTenant, "other"),
              ErrorCode::PREFIX_INDEX_CONFLICT);
    EXPECT_EQ(Create("a", PrefixResume::kTail),
              ErrorCode::PREFIX_INDEX_CONFLICT);
    EXPECT_EQ(Create("", PrefixResume::kNode), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(Create(std::string(kMaxPrefixIndexNameSize + 1, 'n'),
                     PrefixResume::kNode),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(Create("b", PrefixResume::kNode, kTenant,
                     std::string(kMaxPrefixCompatTokenSize + 1, 't')),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(CommitB(kTenant, "missing", {Node("x", "")}),
              Codes{ErrorCode::PREFIX_INDEX_NOT_FOUND});
    auto missing = index_->Match(kTenant, "missing", "x", 1, true);
    ASSERT_FALSE(missing.has_value());
    EXPECT_EQ(missing.error(), ErrorCode::PREFIX_INDEX_NOT_FOUND);
    // No candidates: only the index check.
    auto probe = index_->Match(kTenant, "a", "", 0, true);
    ASSERT_TRUE(probe.has_value());
    EXPECT_EQ(probe->deepest_index, -1);
}

TEST_F(PrefixIndexTest, IndexLimitIsPerTenant) {
    for (size_t i = 0; i < kMaxPrefixIndexesPerTenant; ++i) {
        ASSERT_EQ(Create(std::to_string(i), PrefixResume::kNode),
                  ErrorCode::OK);
    }
    EXPECT_EQ(Create("one-more", PrefixResume::kNode),
              ErrorCode::PREFIX_INDEX_LIMIT);
    EXPECT_TRUE(index_->HasIndex(kTenant));
    EXPECT_FALSE(index_->HasIndex(kOther));
    EXPECT_EQ(Create("x", PrefixResume::kNode, kOther), ErrorCode::OK);
    index_->DropTenant(&kTenant);
    EXPECT_FALSE(index_->HasIndex(kTenant));
    EXPECT_EQ(Create("one-more", PrefixResume::kNode), ErrorCode::OK);
}

TEST_F(PrefixIndexTest, SizesAreBounded) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    Commit short_alias = Node("ab", "");
    short_alias.aliases = {"a"};
    Commit empty_alias = Node("ab", "");
    empty_alias.aliases = {""};
    Commit wide = Node("cd", "");
    wide.keys.resize(kMaxPrefixNodeEntries + 1, "k:cd");
    EXPECT_EQ(CommitB(kTenant, "i", {short_alias, empty_alias, wide}),
              Codes(3, ErrorCode::INVALID_PARAMS));
    Commit big = Node("ef", "");
    big.keys = {std::string(kMaxPrefixCommitBytes, 'k')};
    EXPECT_EQ(index_->CommitBatch(kTenant, "i", {big}).error(),
              ErrorCode::INVALID_PARAMS);
    const std::string too_big(kMaxPrefixMatchBytes + 64, 'x');
    EXPECT_EQ(index_->Match(kTenant, "i", too_big, 64, false).error(),
              ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(index_->Match(kTenant, "i", "abc", 2, false).error(),
              ErrorCode::INVALID_PARAMS);
    ExpectConsistent();
}

TEST_F(PrefixIndexTest, WideNodeIsFreedInSteps) {
    Reset(std::chrono::microseconds(0));  // one step per hold
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    Commit wide{.id = "w"};
    for (size_t i = 0; i < kMaxPrefixNodeEntries; ++i) {
        wide.keys.push_back("k" + std::to_string(i));
        objects_.Put(kTenant, wide.keys.back());
    }
    ASSERT_EQ(CommitB(kTenant, "i", {wide}), Codes{ErrorCode::OK});
    // A wide fan-out below it: children leave in O(1) each.
    std::vector<Commit> children;
    for (int i = 0; i < 2000; ++i) {
        char id[8];
        snprintf(id, sizeof(id), "c%04d", i);
        children.push_back(Node(id, "w"));
    }
    ASSERT_EQ(CommitB(kTenant, "i", children), Codes(2000, ErrorCode::OK));
    EXPECT_EQ(EvictB(nullptr, 1000), 1000u);
    EXPECT_EQ(index_->GetStats().nodes, 1001u);
    // Losing one of its objects drops it with its subtree, a hold per call.
    objects_.objects.erase(kTenant.MakeScopedKey("k0"));
    index_->ObjectLost(kTenant, "k0");
    EXPECT_FALSE(index_->Maintain());
    EXPECT_EQ(Match("i", {"w"}, false), -1);
    EXPECT_GT(objects_.MarkedCount(), 0u);
    Drain();
    EXPECT_EQ(objects_.MarkedCount(), 0u);
    EXPECT_EQ(index_->GetStats().referenced_objects, 0u);
}

TEST_F(PrefixIndexTest, DropTenantReleasesBeforeItReturns) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    ASSERT_EQ(Create("i", PrefixResume::kNode, kOther), ErrorCode::OK);
    ASSERT_EQ(CommitB(kTenant, "i", {Node("a", "")}), Codes{ErrorCode::OK});
    ASSERT_EQ(CommitB(kOther, "i", {Node("a", "", false, kOther)}),
              Codes{ErrorCode::OK});
    index_->DropTenant(&kTenant);
    // Released, not evicted: the object is an ordinary one again.
    EXPECT_TRUE(objects_.Has(kTenant, "k:a"));
    EXPECT_FALSE(objects_.Marked(kTenant, "k:a"));
    EXPECT_TRUE(objects_.Marked(kOther, "k:a"));
    EXPECT_FALSE(index_->HasIndex(kTenant));
    EXPECT_EQ(Match("i", {"a"}, false, kOther), 0);
    index_->DropTenant(nullptr);
    EXPECT_EQ(objects_.MarkedCount(), 0u);
    EXPECT_EQ(index_->GetStats().indexes, 0u);
}

TEST_F(PrefixIndexTest, LeasedNodesWaitApartUntilTheirLeaseEnds) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    std::vector<Commit> nodes;
    for (int i = 0; i < 100; ++i) {
        char id[8];
        snprintf(id, sizeof(id), "n%03d", i);
        nodes.push_back(Node(id, ""));
    }
    ASSERT_EQ(CommitB(kTenant, "i", nodes), Codes(100, ErrorCode::OK));
    for (int i = 0; i < 99; ++i) {
        ASSERT_EQ(Match("i", {nodes[i].id}), 0);
    }
    // Every victim but the unleased one is skipped, each once.
    EXPECT_EQ(EvictB(nullptr, 1), 1u);
    EXPECT_FALSE(objects_.Has(kTenant, "k:n099"));
    EXPECT_EQ(EvictB(nullptr, 1), 0u);
    now_ += kTtl;  // the leases end: oldest commit first again
    EXPECT_EQ(EvictB(nullptr, 1), 1u);
    EXPECT_FALSE(objects_.Has(kTenant, "k:n000"));
    ExpectConsistent();
}

TEST_F(PrefixIndexTest, NodeChainMatchesDeepestAndAliases) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    Commit c = Node("c", "b");
    c.aliases = {"x", "x", "c"};  // a repeat or its own id is harmless
    EXPECT_EQ(CommitB(kTenant, "i", {Node("a", ""), Node("b", "a"), c}),
              (Codes{ErrorCode::OK, ErrorCode::OK, ErrorCode::OK}));
    EXPECT_EQ(Match("i", {"a", "b", "c", "d"}), 2);
    EXPECT_EQ(Match("i", {"a", "b", "x", "d"}), 2);
    EXPECT_EQ(Match("i", {"a"}), 0);
    EXPECT_EQ(Match("i", {"z"}), -1);
    // A parent named by an alias is its node.
    EXPECT_EQ(CommitB(kTenant, "i", {Node("d", "x")}), Codes{ErrorCode::OK});
    EXPECT_EQ(Match("i", {"a", "b", "x", "d"}), 3);
    EXPECT_EQ(index_->GetStats().nodes, 4u);
    EXPECT_EQ(objects_.MarkedCount(), 4u);
}

TEST_F(PrefixIndexTest, CommitIsFailClosed) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    Commit missing = Node("b", "a");
    missing.keys.push_back("absent");
    objects_.Put(kTenant, "unfinished", 1, /*complete=*/false);
    Commit unfinished = Node("u", "");
    unfinished.keys.push_back("unfinished");
    EXPECT_EQ(CommitB(kTenant, "i",
                      {Node("a", ""), missing, Node("c", "b"), unfinished}),
              (Codes{ErrorCode::OK, ErrorCode::OBJECT_NOT_FOUND,
                     ErrorCode::PREFIX_INDEX_PARENT_NOT_FOUND,
                     ErrorCode::OBJECT_NOT_FOUND}));
    // Only a's object is referenced: the failed nodes took nothing.
    EXPECT_EQ(objects_.MarkedCount(), 1u);
    EXPECT_FALSE(objects_.Marked(kTenant, "k:b"));
    EXPECT_EQ(Match("i", {"a", "b"}), 0);
    // Another tenant's objects are not this tenant's keys.
    objects_.Put(kOther, "theirs");
    Commit foreign = Node("f", "a");
    foreign.keys = {"theirs"};
    EXPECT_EQ(CommitB(kTenant, "i", {foreign}),
              Codes{ErrorCode::OBJECT_NOT_FOUND});
    EXPECT_EQ(CommitB(kTenant, "i",
                      {Commit{.id = ""}, Commit{.id = "p", .parent = "p"},
                       Commit{.id = std::string(kMaxPrefixIdSize + 1, 'i')}}),
              (Codes{ErrorCode::INVALID_PARAMS, ErrorCode::INVALID_PARAMS,
                     ErrorCode::INVALID_PARAMS}));
}

TEST_F(PrefixIndexTest, ResumeRulesCheckTheirFields) {
    ASSERT_EQ(Create("n", PrefixResume::kNode), ErrorCode::OK);
    ASSERT_EQ(Create("t", PrefixResume::kTail), ErrorCode::OK);
    EXPECT_EQ(CommitB(kTenant, "n", {Node("a", "", true)}),
              Codes{ErrorCode::INVALID_PARAMS});
    Commit aliased = Node("a", "", true);
    aliased.aliases = {"x"};
    EXPECT_EQ(CommitB(kTenant, "t", {aliased}),
              Codes{ErrorCode::INVALID_PARAMS});
}

TEST_F(PrefixIndexTest, TailMatchFindsTheDeepestNodeWithATail) {
    ASSERT_EQ(Create("t", PrefixResume::kTail), ErrorCode::OK);
    EXPECT_EQ(CommitB(kTenant, "t",
                      {Node("a", "", true), Node("b", "a", true),
                       Node("c", "b", true)}),
              (Codes{ErrorCode::OK, ErrorCode::OK, ErrorCode::OK}));
    EXPECT_EQ(Match("t", {"a", "b", "c"}, /*lease=*/false), 2);
    // Lease a and b: c's tail is the victim.
    now_ += 1;
    EXPECT_EQ(Match("t", {"a"}), 0);
    EXPECT_EQ(Match("t", {"a", "b"}), 1);
    // c loses its tail; without children it resumes nothing: freed too.
    EXPECT_EQ(EvictB(nullptr, 1), 2u);
    EXPECT_EQ(objects_.evicted, (std::vector<std::string>{"t:c", "k:c"}));
    EXPECT_EQ(Match("t", {"a", "b", "c"}), 1);
    // A re-commit without a tail gives it back.
    EXPECT_EQ(CommitB(kTenant, "t", {Node("c", "b", true)}),
              Codes{ErrorCode::OK});
    EXPECT_EQ(Match("t", {"a", "b", "c"}), 2);
    ExpectConsistent();
}

TEST_F(PrefixIndexTest, TailMatchScansPastPositionsWithoutNodes) {
    ASSERT_EQ(Create("t", PrefixResume::kTail), ErrorCode::OK);
    // One node covers positions 1-4; 2 is never a node.
    EXPECT_EQ(CommitB(kTenant, "t", {Node("4", "", true)}),
              Codes{ErrorCode::OK});
    EXPECT_EQ(Match("t", {"2", "4", "6", "8"}, false), 1);
    EXPECT_EQ(Match("t", {"2"}, false), -1);
    // Every candidate is looked at, from the deepest.
    std::vector<std::string> ids;
    for (size_t i = 0; i < 10000; ++i) {
        ids.push_back(std::to_string(1000000 + i));
    }
    EXPECT_EQ(Match("t", ids, false), -1);
    EXPECT_EQ(CommitB(kTenant, "t", {Node(ids[0], "", true)}),
              Codes{ErrorCode::OK});
    EXPECT_EQ(Match("t", ids, false), 0);
}

TEST_F(PrefixIndexTest, NodeMatchTakesEveryBlockId) {
    ASSERT_EQ(Create("n", PrefixResume::kNode), ErrorCode::OK);
    // Nodes at blocks 4 and 8 aliasing 2 and 6, as a client on a 2-block
    // grid commits them; the caller sends the id of every block 1..10.
    auto n4 = Node("04", "", false);
    n4.aliases = {"02"};
    auto n8 = Node("08", "04", false);
    n8.aliases = {"06"};
    EXPECT_EQ(CommitB(kTenant, "n", {n4, n8}),
              (Codes{ErrorCode::OK, ErrorCode::OK}));
    std::vector<std::string> all;
    for (int i = 1; i <= 10; ++i) {
        all.push_back((i < 10 ? "0" : "") + std::to_string(i));
    }
    EXPECT_EQ(Match("n", all, false), 7);  // "08"
    all.resize(7);
    EXPECT_EQ(Match("n", all, false), 5);  // "06", an alias of "08"
    all.resize(3);
    EXPECT_EQ(Match("n", all, false), 1);  // "02"
    all.resize(1);
    EXPECT_EQ(Match("n", all, false), -1);
}

TEST_F(PrefixIndexTest, TailEvictionKeepsNodesWithChildren) {
    ASSERT_EQ(Create("t", PrefixResume::kTail), ErrorCode::OK);
    ASSERT_EQ(
        CommitB(kTenant, "t", {Node("a", "", true), Node("b", "a", true)}),
        (Codes{ErrorCode::OK, ErrorCode::OK}));
    now_ += 1;
    ASSERT_EQ(Match("t", {"a", "b"}), 1);  // b leased; a is the victim
    EXPECT_EQ(EvictB(nullptr, 1), 1u);
    EXPECT_EQ(objects_.evicted, std::vector<std::string>{"t:a"});
    // a stays for b: its KV keys are b's prefix.
    EXPECT_TRUE(objects_.Marked(kTenant, "k:a"));
    EXPECT_EQ(Match("t", {"a", "b"}), 1);
    EXPECT_EQ(Match("t", {"a"}), -1);
    // b's tail goes past its lease, and a with it.
    now_ += kTtl + 1;
    EXPECT_EQ(EvictB(nullptr, 1), 3u);
    EXPECT_EQ(index_->GetStats().nodes, 0u);
    EXPECT_EQ(objects_.MarkedCount(), 0u);
}

TEST_F(PrefixIndexTest, LongStepCommitsAsSegments) {
    ASSERT_EQ(Create("t", PrefixResume::kTail), ErrorCode::OK);
    auto segment = [&](const std::string& id, const std::string& parent) {
        Commit c = Node(id, parent);
        c.resumable = false;
        return c;
    };
    ASSERT_EQ(CommitB(kTenant, "t",
                      {segment("s1", ""), segment("s2", "s1"),
                       Node("s3", "s2", true)}),
              Codes(3, ErrorCode::OK));
    EXPECT_EQ(Match("t", {"s1", "s2", "s3"}), 2);
    EXPECT_EQ(Match("t", {"s1", "s2"}, false), -1);
    EXPECT_EQ(index_->GetStats().tails, 1u);
    // The step goes as one: s3's tail, then s3 and its segments.
    now_ += kTtl + 1;
    EXPECT_EQ(EvictB(nullptr, 1), 4u);
    EXPECT_EQ(index_->GetStats().nodes, 0u);
    EXPECT_EQ(objects_.MarkedCount(), 0u);

    // A segment whose step fails is dropped with the call.
    Commit missing{.id = "y", .parent = "x", .keys = {"absent"}};
    EXPECT_EQ(CommitB(kTenant, "t", {segment("x", ""), missing}),
              (Codes{ErrorCode::OK, ErrorCode::OBJECT_NOT_FOUND}));
    ExpectConsistent();
    EXPECT_EQ(index_->GetStats().nodes, 0u);

    Commit with_tail = segment("z", "");
    with_tail.tail_keys = {"k:x"};
    EXPECT_EQ(CommitB(kTenant, "t", {with_tail}),
              Codes{ErrorCode::INVALID_PARAMS});
    ASSERT_EQ(Create("n", PrefixResume::kNode), ErrorCode::OK);
    EXPECT_EQ(CommitB(kTenant, "n", {segment("z", "")}),
              Codes{ErrorCode::INVALID_PARAMS});
}

TEST_F(PrefixIndexTest, NodeEvictionIsLeafFirstByRank) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    ASSERT_EQ(CommitB(kTenant, "i", {Node("a", "")}), Codes{ErrorCode::OK});
    now_ += 1;
    ASSERT_EQ(CommitB(kTenant, "i", {Node("b", "a")}), Codes{ErrorCode::OK});
    now_ += 1;
    ASSERT_EQ(CommitB(kTenant, "i", {Node("c", "a")}), Codes{ErrorCode::OK});
    // a is oldest but has children: b, then c, then a.
    EXPECT_EQ(EvictB(nullptr, 1), 1u);
    EXPECT_EQ(EvictB(nullptr, 1), 1u);
    EXPECT_EQ(EvictB(nullptr, 1), 1u);
    EXPECT_EQ(objects_.evicted,
              (std::vector<std::string>{"k:b", "k:c", "k:a"}));
    EXPECT_EQ(EvictB(nullptr, 1), 0u);
    EXPECT_EQ(objects_.objects.size(), 0u);
}

TEST_F(PrefixIndexTest, NewLeafRanksByItsSubtreesLatestUse) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    ASSERT_EQ(
        CommitB(kTenant, "i", {Node("a", ""), Node("b", "a"), Node("x", "")}),
        (Codes{ErrorCode::OK, ErrorCode::OK, ErrorCode::OK}));
    now_ += 1;
    ASSERT_EQ(Match("i", {"a", "b"}, /*lease=*/true), 1);
    now_ += kTtl + 1;  // b's lease ends; its rank stays later than x's
    EXPECT_EQ(EvictB(nullptr, 2), 2u);
    EXPECT_EQ(objects_.evicted, (std::vector<std::string>{"k:x", "k:b"}));
    // a became a leaf ranked as b, and is the only victim left.
    EXPECT_EQ(EvictB(nullptr, 1), 1u);
    EXPECT_EQ(objects_.evicted.back(), "k:a");
}

TEST_F(PrefixIndexTest, LeaseKeepsAHitAndAProbeChangesNothing) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    ASSERT_EQ(CommitB(kTenant, "i", {Node("a", ""), Node("b", "")}),
              (Codes{ErrorCode::OK, ErrorCode::OK}));
    now_ += 1;
    EXPECT_EQ(Match("i", {"a"}, /*lease=*/false), 0);
    EXPECT_EQ(Match("i", {"b"}, /*lease=*/true), 0);
    // a is older (the probe did not touch it): it goes; b is leased.
    EXPECT_EQ(EvictB(nullptr, 10), 1u);
    EXPECT_EQ(objects_.evicted, std::vector<std::string>{"k:a"});
    now_ += kTtl + 1;
    EXPECT_EQ(EvictB(nullptr, 10), 1u);
}

TEST_F(PrefixIndexTest, LeaseReachesAHitPastTheFirstScanChunk) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    // Two roots; b is the shallowest of more candidates than one hold scans.
    std::vector<std::string> ids{"b0000000"};
    for (int64_t i = 1; i < 2 * kPrefixMatchScanChunk + 1; ++i) {
        ids.push_back(std::to_string(10000000 + i));
    }
    ASSERT_EQ(CommitB(kTenant, "i", {Node("a0000000", ""), Node(ids[0], "")}),
              (Codes{ErrorCode::OK, ErrorCode::OK}));
    now_ += 1;
    EXPECT_EQ(Match("i", ids, /*lease=*/true), 0);
    // b is leased although the scan found it in its third chunk.
    EXPECT_EQ(EvictB(nullptr, 10), 1u);
    EXPECT_EQ(objects_.evicted, std::vector<std::string>{"k:a0000000"});
}

TEST_F(PrefixIndexTest, RecommitRanksButDoesNotLease) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    ASSERT_EQ(CommitB(kTenant, "i", {Node("a", ""), Node("b", "")}),
              (Codes{ErrorCode::OK, ErrorCode::OK}));
    now_ += 1;
    ASSERT_EQ(CommitB(kTenant, "i", {Node("a", "")}), Codes{ErrorCode::OK});
    EXPECT_EQ(EvictB(nullptr, 1), 1u);
    EXPECT_EQ(objects_.evicted.back(), "k:b");
    // The re-committed node is not leased: the only victim goes.
    EXPECT_EQ(EvictB(nullptr, 1), 1u);
    EXPECT_EQ(objects_.evicted.back(), "k:a");
}

TEST_F(PrefixIndexTest, SharedObjectIsReleasedByItsLastNode) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    objects_.Put(kTenant, "shared");
    Commit a = Node("a", "");
    Commit b = Node("b", "");
    a.keys.push_back("shared");
    b.keys.push_back("shared");
    b.keys.push_back("shared");
    ASSERT_EQ(CommitB(kTenant, "i", {a, b}),
              (Codes{ErrorCode::OK, ErrorCode::OK}));
    EXPECT_EQ(index_->GetStats().referenced_objects, 3u);
    EXPECT_EQ(EvictB(nullptr, 1), 1u);
    EXPECT_TRUE(objects_.Marked(kTenant, "shared"));
    EXPECT_EQ(EvictB(nullptr, 1), 2u);
    EXPECT_FALSE(objects_.Has(kTenant, "shared"));
}

TEST_F(PrefixIndexTest, LostObjectDropsTheNodesThatNeedIt) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    ASSERT_EQ(
        CommitB(kTenant, "i",
                {Node("a", ""), Node("b", "a"), Node("c", "b"), Node("x", "")}),
        (Codes(4, ErrorCode::OK)));
    objects_.objects.erase(kTenant.MakeScopedKey("k:b"));
    index_->ObjectLost(kTenant, "k:b");
    // A new object under the key is not the lost one: left alone.
    objects_.Put(kTenant, "k:b");
    Drain();
    EXPECT_EQ(Match("i", {"a", "b", "c"}), 0);
    EXPECT_EQ(index_->GetStats().nodes, 2u);
    EXPECT_FALSE(objects_.Marked(kTenant, "k:c"));
    EXPECT_TRUE(objects_.Has(kTenant, "k:c"));  // released, not evicted
    EXPECT_TRUE(objects_.evicted.empty());
    ASSERT_EQ(CommitB(kTenant, "i", {Node("b", "a")}), Codes{ErrorCode::OK});
    EXPECT_EQ(Match("i", {"a", "b", "c"}), 1);
    ExpectConsistent();
}

TEST_F(PrefixIndexTest, LostTailOnlyDropsTheTail) {
    ASSERT_EQ(Create("t", PrefixResume::kTail), ErrorCode::OK);
    ASSERT_EQ(
        CommitB(kTenant, "t", {Node("a", "", true), Node("b", "a", true)}),
        (Codes{ErrorCode::OK, ErrorCode::OK}));
    objects_.objects.erase(kTenant.MakeScopedKey("t:a"));
    index_->ObjectLost(kTenant, "t:a");
    EXPECT_EQ(CommitB(kTenant, "t", {Node("c", "b", true)}),
              Codes{ErrorCode::OK});
    EXPECT_EQ(Match("t", {"a", "b", "c"}), 2);
    EXPECT_EQ(Match("t", {"a"}), -1);
    EXPECT_EQ(index_->GetStats().tails, 2u);
    ExpectConsistent();
}

TEST_F(PrefixIndexTest, TenantsWithTheSameNamesAndIdsAreApart) {
    ASSERT_EQ(Create("i", PrefixResume::kNode, kTenant, "t1"), ErrorCode::OK);
    ASSERT_EQ(Create("i", PrefixResume::kNode, kOther, "t2"), ErrorCode::OK);
    ASSERT_EQ(CommitB(kTenant, "i", {Node("a", "")}), Codes{ErrorCode::OK});
    now_ += 1;
    ASSERT_EQ(
        CommitB(kOther, "i",
                {Node("a", "", false, kOther), Node("b", "a", false, kOther)}),
        (Codes{ErrorCode::OK, ErrorCode::OK}));
    EXPECT_EQ(Match("i", {"a", "b"}, true, kTenant), 0);
    EXPECT_EQ(Match("i", {"a", "b"}, false, kOther), 1);
    // A tenant's reclaim takes only its own nodes, oldest or not.
    EXPECT_EQ(EvictB(&kOther, 1), 1u);
    EXPECT_FALSE(objects_.Has(kOther, "k:b"));
    EXPECT_TRUE(objects_.Marked(kTenant, "k:a"));
    index_->DropTenant(&kTenant);
    EXPECT_EQ(Match("i", {"a", "b"}, false, kOther), 0);
}

TEST_F(PrefixIndexTest, EvictionStopsAtTheGoal) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    for (int i = 0; i < 10; ++i) {
        Commit c = Node("n" + std::to_string(i), "");
        objects_.Put(kTenant, c.keys[0], 100);
        ASSERT_EQ(CommitB(kTenant, "i", {c}), Codes{ErrorCode::OK});
        now_ += 1;
    }
    EXPECT_EQ(EvictB(nullptr, 250), 300u);
    EXPECT_EQ(index_->GetStats().nodes, 7u);
    EXPECT_EQ(objects_.evicted,
              (std::vector<std::string>{"k:n0", "k:n1", "k:n2"}));
    // A held object (pinned, leased, queued for offload) is let go and
    // counts: ordinary eviction takes it later. The next victim stays.
    objects_.objects[kTenant.MakeScopedKey("k:n3")].held = true;
    EXPECT_EQ(EvictB(nullptr, 1), 100u);
    EXPECT_TRUE(objects_.Has(kTenant, "k:n3"));
    EXPECT_FALSE(objects_.Marked(kTenant, "k:n3"));
    EXPECT_TRUE(objects_.Marked(kTenant, "k:n4"));
}

TEST_F(PrefixIndexTest, VictimsWithoutMemoryEndTheRound) {
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    objects_.Put(kTenant, "shared");
    std::vector<Commit> nodes;
    for (int i = 0; i < 100; ++i) {
        nodes.push_back(
            {.id = "n" + std::to_string(1000 + i), .keys = {"shared"}});
    }
    ASSERT_EQ(CommitB(kTenant, "i", nodes), Codes(100, ErrorCode::OK));
    // Every victim but the last leaves the object to the others.
    EXPECT_EQ(EvictB(nullptr, 1), 0u);
    EXPECT_EQ(index_->GetStats().nodes,
              100 - PrefixIndexManager::kMaxBarrenVictims);
    EXPECT_EQ(EvictB(nullptr, 1), 1u);
    EXPECT_EQ(index_->GetStats().nodes, 0u);
}

TEST_F(PrefixIndexTest, EvictionDoesNotWaitForBackgroundFrees) {
    Reset(std::chrono::microseconds(0));  // one step per hold
    ASSERT_EQ(Create("big", PrefixResume::kNode), ErrorCode::OK);
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    ASSERT_EQ(CommitB(kTenant, "i", {Node("x", "")}), Codes{ErrorCode::OK});
    now_ += 1;
    std::vector<Commit> nodes{Node("b0000", "")};
    for (int i = 1; i < 200; ++i) {
        nodes.push_back(Node("b" + std::to_string(1000 + i), "b0000"));
    }
    ASSERT_EQ(CommitB(kTenant, "big", nodes), Codes(200, ErrorCode::OK));
    // The lost root's subtree is freed in the background.
    objects_.objects.erase(kTenant.MakeScopedKey("k:b0000"));
    index_->ObjectLost(kTenant, "k:b0000");
    EXPECT_FALSE(index_->Maintain());
    EXPECT_EQ(EvictB(nullptr, 1), 1u);
    EXPECT_FALSE(objects_.Has(kTenant, "k:x"));
    EXPECT_GT(index_->GetStats().nodes, 100u);  // the frees are still going
    ExpectConsistent();
}

TEST_F(PrefixIndexTest, TenantNodesAreCapped) {
    index_ = std::make_unique<PrefixIndexManager>(
        objects_,
        PrefixIndexManager::Options{.max_tenant_nodes = 3,
                                    .now_ms = [this] { return now_; }});
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    ASSERT_EQ(Create("j", PrefixResume::kNode), ErrorCode::OK);
    ASSERT_EQ(Create("i", PrefixResume::kNode, kOther), ErrorCode::OK);
    EXPECT_EQ(
        CommitB(kTenant, "i", {Node("a", ""), Node("b", "a"), Node("c", "b")}),
        Codes(3, ErrorCode::OK));
    // All the tenant's indexes count; a re-commit adds no node.
    EXPECT_EQ(CommitB(kTenant, "j", {Node("d", "")}),
              Codes{ErrorCode::PREFIX_INDEX_LIMIT});
    EXPECT_FALSE(objects_.Marked(kTenant, "k:d"));
    EXPECT_EQ(CommitB(kTenant, "i", {Node("c", "b")}), Codes{ErrorCode::OK});
    // Each tenant has its own cap.
    EXPECT_EQ(CommitB(kOther, "i", {Node("a", "", false, kOther)}),
              Codes{ErrorCode::OK});
    // A freed node gives its place back.
    EXPECT_EQ(EvictB(&kTenant, 1), 1u);
    EXPECT_EQ(CommitB(kTenant, "j", {Node("d", "")}), Codes{ErrorCode::OK});
    index_->DropTenant(&kTenant);
    EXPECT_EQ(
        CommitB(kTenant, "i", {Node("a", ""), Node("b", "a"), Node("c", "b")}),
        Codes(3, ErrorCode::PREFIX_INDEX_NOT_FOUND));
    ASSERT_EQ(Create("i", PrefixResume::kNode), ErrorCode::OK);
    EXPECT_EQ(
        CommitB(kTenant, "i", {Node("a", ""), Node("b", "a"), Node("c", "b")}),
        Codes(3, ErrorCode::OK));
}

// Every Reference may throw (an allocation, an RPC to a lock): the node being
// committed leaves nothing behind, and earlier nodes stay.
TEST_F(PrefixIndexTest, ThrowDuringCommitLeavesNoReference) {
    for (size_t fail_at = 1;; ++fail_at) {
        objects_ = FakeObjects();
        Reset(std::chrono::microseconds(500));
        ASSERT_EQ(Create("t", PrefixResume::kTail), ErrorCode::OK);
        ASSERT_EQ(CommitB(kTenant, "t", {Node("a", "")}),
                  Codes{ErrorCode::OK});  // a without a tail is resumable
        Commit b = Node("b", "a", true);
        b.keys.push_back("k:a");  // shared with a: no Reference
        objects_.Put(kTenant, "k:b2");
        b.keys.push_back("k:b2");
        Commit c = Node("c", "b", true);
        objects_.references = 0;
        objects_.throw_at = fail_at;
        bool threw = false;
        try {
            EXPECT_EQ(CommitB(kTenant, "t", {b, c}), Codes(2, ErrorCode::OK));
        } catch (const std::runtime_error&) {
            threw = true;
        }
        objects_.throw_at = 0;
        ExpectConsistent();
        const auto stats = index_->GetStats();
        if (!threw) {
            EXPECT_EQ(fail_at, 6u);  // 5 References: k:b, k:b2, t:b, k:c, t:c
            EXPECT_EQ(stats.nodes, 3u);
            break;
        }
        EXPECT_EQ(stats.nodes, fail_at <= 3 ? 1u : 2u) << fail_at;
        EXPECT_EQ(objects_.MarkedCount(), fail_at <= 3 ? 1u : 4u) << fail_at;
        // The batch can be committed again.
        EXPECT_EQ(CommitB(kTenant, "t", {b, c}), Codes(2, ErrorCode::OK));
        ExpectConsistent();
    }
}

constexpr auto kTip = PrefixNodeKind::kTip;
constexpr auto kCheckpoint = PrefixNodeKind::kCheckpoint;

// An agentic chain: each turn commits a tip below the last one. Turn N's tail
// goes once turn N+1 is in, before older tails that nothing moved past.
TEST_F(PrefixIndexTest, SupersededTailGoesBeforeOlderTails) {
    ASSERT_EQ(Create("t", PrefixResume::kTail), ErrorCode::OK);
    ASSERT_EQ(CommitB(kTenant, "t", {Tail("old", "", kTip)}),
              Codes{ErrorCode::OK});
    now_ += 1;
    ASSERT_EQ(CommitB(kTenant, "t", {Tail("a1", "", kTip)}),
              Codes{ErrorCode::OK});
    now_ += 1;
    // a1 is the oldest-but-one tail and nothing moved past it yet.
    ASSERT_EQ(CommitB(kTenant, "t", {Tail("a2", "a1", kTip)}),
              Codes{ErrorCode::OK});
    now_ += 1;
    EXPECT_EQ(EvictOne(), "t:a1");
    // The rest in rank order; a1 stays for a2 (its keys are a2's prefix).
    EXPECT_EQ(EvictOne(), "t:old");
    EXPECT_EQ(Match("t", {"a1", "a2"}), 1);
    ExpectConsistent();
}

// A shared document: a checkpoint junction with one reader below it. The
// junction is never superseded; the reader's own chain is.
TEST_F(PrefixIndexTest, CheckpointJunctionIsNeverSuperseded) {
    ASSERT_EQ(Create("t", PrefixResume::kTail), ErrorCode::OK);
    for (const auto& c : {Tail("doc", "", kCheckpoint), Tail("r1", "doc", kTip),
                          Tail("r2", "r1", kTip)}) {
        ASSERT_EQ(CommitB(kTenant, "t", {c}), Codes{ErrorCode::OK});
        now_ += 1;
    }
    EXPECT_EQ(EvictOne(), "t:r1");
    // Nothing superseded is left: rank order, the junction first.
    EXPECT_EQ(EvictOne(), "t:doc");
    EXPECT_EQ(EvictOne(), "t:r2");
    ExpectConsistent();
}

// A fork point (two children) is not superseded; it becomes so when one
// branch goes, and stops being so when the last one goes.
TEST_F(PrefixIndexTest, SupersessionFollowsTheChildren) {
    ASSERT_EQ(Create("t", PrefixResume::kTail), ErrorCode::OK);
    ASSERT_EQ(CommitB(kTenant, "t", {Tail("old", "", kTip)}),
              Codes{ErrorCode::OK});
    now_ += 1;
    ASSERT_EQ(CommitB(kTenant, "t",
                      {Tail("f", "", kTip), Tail("x", "f", kTip),
                       Tail("y", "f", kTip)}),
              Codes(3, ErrorCode::OK));
    now_ += 1;
    ASSERT_EQ(Match("t", {"y"}), 0);  // y leased
    // A re-commit reads f: x goes before it.
    ASSERT_EQ(CommitB(kTenant, "t", {Tail("f", "", kTip)}),
              Codes{ErrorCode::OK});
    EXPECT_EQ(EvictOne(), "t:old");
    EXPECT_EQ(EvictOne(), "t:x");
    // f now has one child: superseded. y still leased.
    EXPECT_EQ(Match("t", {"f"}), 0);  // a leased superseded tail waits too
    EXPECT_EQ(EvictOne(), "");
    now_ += kTtl + 1;
    EXPECT_EQ(EvictOne(), "t:f");
    EXPECT_EQ(EvictOne(), "t:y");
    EXPECT_EQ(index_->GetStats().nodes, 0u);
    ExpectConsistent();
}

// A node without a kind is a checkpoint: an older client gets rank order.
// A checkpoint stays one: a later tip commit of it changes nothing, and a
// checkpoint commit of a tip makes it one.
TEST_F(PrefixIndexTest, CheckpointIsTheDefaultAndSticky) {
    ASSERT_EQ(Create("t", PrefixResume::kTail), ErrorCode::OK);
    ASSERT_EQ(
        CommitB(kTenant, "t", {Node("a", "", true), Node("b", "a", true)}),
        Codes(2, ErrorCode::OK));
    now_ += 1;
    ASSERT_EQ(
        CommitB(kTenant, "t", {Tail("c", "", kTip), Tail("d", "c", kTip)}),
        Codes(2, ErrorCode::OK));
    // A tip commit of the checkpoint a keeps it a checkpoint; a checkpoint
    // commit of the tip c makes it one.
    ASSERT_EQ(CommitB(kTenant, "t",
                      {Tail("a", "", kTip), Tail("c", "", kCheckpoint)}),
              Codes(2, ErrorCode::OK));
    now_ += kTtl + 1;
    // Rank order: b, d (committed), then a and c (re-committed: read).
    EXPECT_EQ(EvictOne(), "t:b");
    EXPECT_EQ(EvictOne(), "t:d");
    ExpectConsistent();
}

// Superseded tails come first across indexes and tenants alike.
TEST_F(PrefixIndexTest, SupersededTailsGoFirstAcrossIndexes) {
    ASSERT_EQ(Create("t", PrefixResume::kTail), ErrorCode::OK);
    ASSERT_EQ(Create("t", PrefixResume::kTail, kOther), ErrorCode::OK);
    ASSERT_EQ(CommitB(kTenant, "t", {Tail("a", "", kTip)}),
              Codes{ErrorCode::OK});
    now_ += 1;
    Commit b = Tail("b", "", kTip);
    Commit c = Tail("c", "b", kTip);
    for (const auto& key : {"k:b", "t:b", "k:c", "t:c"}) {
        objects_.Put(kOther, key);
    }
    ASSERT_EQ(CommitB(kOther, "t", {b, c}), Codes(2, ErrorCode::OK));
    EXPECT_EQ(EvictOne(), "t:b");
    EXPECT_FALSE(objects_.Has(kOther, "t:b"));
    EXPECT_TRUE(objects_.Has(kTenant, "t:a"));
}

// The commit struct's kind is a trailing compatible field: an older peer
// reads the struct without it, and an older peer's struct reads as unset.
struct OldCommit {
    std::string id;
    std::string parent;
    std::vector<std::string> keys;
    std::vector<std::string> tail_keys;
    std::vector<std::string> aliases;
    bool resumable = true;
};
YLT_REFL(OldCommit, id, parent, keys, tail_keys, aliases, resumable);

TEST(PrefixIndexWireTest, KindReadsAcrossVersions) {
    Commit tip{.id = "a", .parent = "p", .keys = {"k"}, .tail_keys = {"t"}};
    tip.kind = PrefixNodeKind::kTip;
    const auto args =
        std::make_tuple(std::string("i"), std::vector<Commit>{tip, tip});
    auto old_args = struct_pack::deserialize<
        std::tuple<std::string, std::vector<OldCommit>>>(
        struct_pack::serialize<std::string>(args));
    ASSERT_TRUE(old_args.has_value());
    ASSERT_EQ(std::get<1>(*old_args).size(), 2u);
    EXPECT_EQ(std::get<1>(*old_args)[1].tail_keys,
              std::vector<std::string>{"t"});

    auto new_args =
        struct_pack::deserialize<std::tuple<std::string, std::vector<Commit>>>(
            struct_pack::serialize<std::string>(*old_args));
    ASSERT_TRUE(new_args.has_value());
    EXPECT_FALSE(std::get<1>(*new_args)[0].kind.has_value());
    auto same =
        struct_pack::deserialize<std::tuple<std::string, std::vector<Commit>>>(
            struct_pack::serialize<std::string>(args));
    ASSERT_TRUE(same.has_value());
    EXPECT_EQ(std::get<1>(*same)[1].kind, PrefixNodeKind::kTip);
}

// The victim is always the unleased node of lowest rank: checked against a
// model over random commits, matches, re-commits, losses and evictions.
// With kinds, a superseded tail (a tip with a tail and one child) comes
// before any other.
struct VictimOrderCase {
    PrefixResume resume;
    bool kinds;  // commits carry random kinds
};

class VictimOrderTest : public PrefixIndexTest,
                        public ::testing::WithParamInterface<VictimOrderCase> {
};

TEST_P(VictimOrderTest, MatchesTheModel) {
    const PrefixResume resume = GetParam().resume;
    const bool kinds = GetParam().kinds;
    const bool tail_mode = resume == PrefixResume::kTail;
    struct M {
        std::string parent;
        bool tail = false;
        bool tip = false;
        int64_t rank = 0;
        int64_t lease = 0;
        std::set<std::string> children;
    };
    std::map<std::string, M> model;
    auto key = [&](const M& m) {
        const bool superseded = m.tip && m.tail && m.children.size() == 1;
        return std::pair<bool, int64_t>{!superseded, m.rank};
    };
    auto victim_ok = [&](const std::string& id) {
        const M& v = model.at(id);
        const bool eligible = tail_mode ? v.tail : v.children.empty();
        if (!eligible || v.lease > now_) return false;
        for (const auto& [other, m] : model) {
            const bool e = tail_mode ? m.tail : m.children.empty();
            if (e && m.lease <= now_ && key(m) < key(v)) return false;
        }
        return true;
    };
    auto kind = [&](Commit c, bool* tip) {
        *tip = false;
        if (kinds) {
            *tip = rng_() % 2;
            c.kind = *tip ? PrefixNodeKind::kTip : PrefixNodeKind::kCheckpoint;
        }
        return c;
    };
    std::function<void(const std::string&)> remove_subtree =
        [&](const std::string& id) {
            for (const auto& child : model.at(id).children) {
                remove_subtree(child);
            }
            model.erase(id);
        };
    std::function<void(const std::string&)> erase = [&](const std::string& id) {
        const M m = model.at(id);
        remove_subtree(id);
        if (m.parent.empty()) return;
        M& p = model.at(m.parent);
        p.children.erase(id);
        if (!p.children.empty()) return;
        if (!tail_mode) {
            p.rank = std::max(p.rank, m.rank);
        } else if (!p.tail) {
            erase(m.parent);
        }
    };
    auto chain = [&](std::string id) {
        std::vector<std::string> ids;
        for (; !id.empty(); id = model.at(id).parent) ids.push_back(id);
        std::reverse(ids.begin(), ids.end());
        return ids;
    };

    Reset(std::chrono::microseconds(0));
    ASSERT_EQ(Create("i", resume), ErrorCode::OK);
    std::mt19937& rng = rng_;
    rng.seed(7 + static_cast<int>(resume) + 2 * kinds);
    int next_id = 0;
    auto pick = [&]() -> std::string {
        if (model.empty()) return "";
        auto it = model.begin();
        std::advance(it, rng() % model.size());
        return it->first;
    };
    for (int step = 0; step < 4000; ++step) {
        now_ += rng() % 3;
        const int op = rng() % 10;
        if (op < 4 || model.empty()) {
            std::string parent = rng() % 4 == 0 ? "" : pick();
            char id[16];
            snprintf(id, sizeof(id), "%06d", next_id++);
            bool tip;
            ASSERT_EQ(CommitB(kTenant, "i",
                              {kind(Node(id, parent, tail_mode), &tip)}),
                      Codes{ErrorCode::OK});
            model[id] = {
                .parent = parent, .tail = tail_mode, .tip = tip, .rank = now_};
            if (!parent.empty()) model.at(parent).children.insert(id);
        } else if (op < 6) {
            const std::string id = pick();
            const bool lease = rng() % 2;
            auto ids = chain(id);
            ids.push_back("zzzzzz");
            int32_t want = -1;
            for (int32_t i = 0; i < static_cast<int32_t>(ids.size()); ++i) {
                if (model.count(ids[i]) &&
                    (!tail_mode || model.at(ids[i]).tail)) {
                    want = i;
                }
            }
            ASSERT_EQ(Match("i", ids, lease), want) << step;
            if (lease && want >= 0) {
                M& m = model.at(ids[want]);
                m.rank = std::max(m.rank, now_ + kTtl);
                m.lease = std::max(m.lease, now_ + kTtl);
            }
        } else if (op < 7) {
            const std::string id = pick();
            M& m = model.at(id);
            bool tip;
            ASSERT_EQ(CommitB(kTenant, "i",
                              {kind(Node(id, m.parent, tail_mode), &tip)}),
                      Codes{ErrorCode::OK});
            m.tip = m.tip && tip;  // a checkpoint stays one
            if (!tail_mode || m.tail) {
                m.rank = std::max(m.rank, now_ + kTtl);
            } else {
                m.tail = true;
                m.rank = std::max(m.rank, now_);
            }
        } else if (op < 8 && rng() % 4 == 0) {
            const std::string id = pick();
            const std::string key =
                (tail_mode && model.at(id).tail && rng() % 2) ? "t:" + id
                                                              : "k:" + id;
            objects_.objects.erase(kTenant.MakeScopedKey(key));
            index_->ObjectLost(kTenant, key);
            Drain();
            if (key[0] == 't') {
                model.at(id).tail = false;
                if (model.at(id).children.empty()) erase(id);
            } else {
                erase(id);
            }
        } else {
            objects_.evicted.clear();
            const uint64_t freed = EvictB(nullptr, 1);
            if (freed == 0) {
                for (const auto& [id, m] : model) {
                    ASSERT_FALSE(victim_ok(id)) << step << " " << id;
                }
                continue;
            }
            ASSERT_FALSE(objects_.evicted.empty());
            const std::string first = objects_.evicted.front();
            const std::string id = first.substr(2);
            ASSERT_TRUE(victim_ok(id)) << step << " " << id;
            if (tail_mode) {
                model.at(id).tail = false;
                if (model.at(id).children.empty()) erase(id);
            } else {
                erase(id);
            }
        }
        const auto stats = index_->GetStats();
        ASSERT_EQ(stats.nodes, model.size()) << step;
        if (tail_mode) {
            size_t tails = 0;
            for (const auto& [id, m] : model) tails += m.tail;
            ASSERT_EQ(stats.tails, tails) << step;
        }
        ASSERT_EQ(stats.referenced_objects, objects_.MarkedCount()) << step;
    }
}

INSTANTIATE_TEST_SUITE_P(
    Resume, VictimOrderTest,
    ::testing::Values(VictimOrderCase{PrefixResume::kNode, false},
                      VictimOrderCase{PrefixResume::kTail, false},
                      VictimOrderCase{PrefixResume::kNode, true},
                      VictimOrderCase{PrefixResume::kTail, true}));

// Matches, commits, evictions and losses at once (run under TSAN too).
TEST(PrefixIndexConcurrencyTest, ConcurrentUseKeepsTheReferencesExact) {
    struct LockedObjects : FakeObjects {
        std::optional<uint64_t> Reference(const TenantId& t,
                                          const std::string& k) override {
            std::lock_guard<std::mutex> lock(mutex);
            return FakeObjects::Reference(t, k);
        }
        void Release(const TenantId& t, const std::string& k,
                     ReleaseMode mode) noexcept override {
            std::lock_guard<std::mutex> lock(mutex);
            FakeObjects::Release(t, k, mode);
        }
        uint64_t Evict(const TenantId& t,
                       const std::string& k) noexcept override {
            std::lock_guard<std::mutex> lock(mutex);
            return FakeObjects::Evict(t, k);
        }
        void Put(const std::string& key) {
            std::lock_guard<std::mutex> lock(mutex);
            FakeObjects::Put(kTenant, key);
        }
        // As the master: only an erase of a referenced object reports it.
        void Lose(PrefixIndexManager& index, const std::string& key) {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = objects.find(kTenant.MakeScopedKey(key));
            if (it == objects.end() || !it->second.marked) return;
            objects.erase(it);
            index.ObjectLost(kTenant, key);
        }
        std::mutex mutex;
    } objects;
    PrefixIndexManager index(objects,
                             {.lease_ttl = std::chrono::milliseconds(1),
                              .hold_budget = std::chrono::microseconds(50)});
    auto create = [&](const std::string& name) {
        return index.Create(kTenant, name, "",
                            {.resume = name == "n" ? PrefixResume::kNode
                                                   : PrefixResume::kTail});
    };
    ASSERT_EQ(create("n"), ErrorCode::OK);
    ASSERT_EQ(create("t"), ErrorCode::OK);
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    for (int w = 0; w < 2; ++w) {
        threads.emplace_back([&, w] {
            const std::string name = w == 0 ? "n" : "t";
            auto id_of = [&](int i) {
                char id[8];
                snprintf(id, sizeof(id), "%s%05d", name.c_str(), i);
                return std::string(id);
            };
            for (int i = 0; i < 3000; ++i) {
                const std::string id = id_of(i);
                const std::string parent =
                    i < 3 || i % 7 == 0 ? "" : id_of(i - 1 - i % 3);
                objects.Put("k:" + id);
                Commit c{.id = id, .parent = parent, .keys = {"k:" + id}};
                if (w == 1) {
                    objects.Put("t:" + id);
                    c.tail_keys = {"t:" + id};
                }
                auto codes = index.CommitBatch(kTenant, name, {c});
                if (codes &&
                    codes->front() == ErrorCode::PREFIX_INDEX_NOT_FOUND) {
                    (void)create(name);
                }
                // A forced remove-all, while the other writer commits.
                if (w == 0 && i % 500 == 0) index.DropTenant(&kTenant);
            }
        });
    }
    threads.emplace_back([&] {
        while (!stop) index.Evict(nullptr, 5, objects);
    });
    for (int r = 0; r < 2; ++r) {
        threads.emplace_back([&, r] {
            std::mt19937 rng(r);
            while (!stop) {
                const std::string name = rng() % 2 ? "n" : "t";
                std::string packed;
                for (int i = 0; i < 4; ++i) {
                    char id[8];
                    snprintf(id, sizeof(id), "%s%05d", name.c_str(),
                             static_cast<int>(rng() % 3000));
                    packed += id;
                }
                (void)index.Match(kTenant, name, packed, 6, rng() % 2);
            }
        });
    }
    threads.emplace_back([&] {
        std::mt19937 rng(3);
        while (!stop) {
            char key[16];
            snprintf(key, sizeof(key), "%s:%c%05d", rng() % 2 ? "k" : "t",
                     rng() % 2 ? 'n' : 't', static_cast<int>(rng() % 3000));
            objects.Lose(index, key);
            std::this_thread::yield();
        }
    });
    threads[0].join();
    threads[1].join();
    stop = true;
    for (size_t i = 2; i < threads.size(); ++i) threads[i].join();
    while (!index.Maintain()) {
    }
    const auto stats = index.GetStats();
    {
        std::lock_guard<std::mutex> lock(objects.mutex);
        EXPECT_EQ(stats.referenced_objects, objects.MarkedCount());
    }
    index.DropTenant(&kTenant);
    EXPECT_EQ(index.GetStats().nodes, 0u);
    std::lock_guard<std::mutex> lock(objects.mutex);
    EXPECT_EQ(objects.MarkedCount(), 0u);
}

}  // namespace
}  // namespace mooncake
