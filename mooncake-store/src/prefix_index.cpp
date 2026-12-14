#include "prefix_index.h"

#include <algorithm>
#include <map>
#include <thread>

#include "master_metric_manager.h"

namespace mooncake {

namespace {

void RaiseTo(std::atomic<int64_t>& value, int64_t to) {
    int64_t cur = value.load(std::memory_order_relaxed);
    while (cur < to &&
           !value.compare_exchange_weak(cur, to, std::memory_order_relaxed)) {
    }
}

// Removes v[slot] by moving the last element into it, and tells `moved` the
// new slot of the element that moved.
template <typename T, typename F>
void SwapRemove(std::vector<T>& v, uint32_t slot, F&& moved) {
    if (slot + 1 != v.size()) {
        v[slot] = std::move(v.back());
        moved(v[slot], slot);
    }
    v.pop_back();
}

size_t CommitBytes(const std::vector<PrefixNodeCommit>& nodes) {
    size_t bytes = 0;
    auto add = [&bytes](const std::vector<std::string>& strings) {
        for (const auto& s : strings) bytes += s.size();
    };
    for (const auto& node : nodes) {
        bytes += node.id.size() + node.parent.size();
        add(node.keys);
        add(node.tail_keys);
        add(node.aliases);
    }
    return bytes;
}

constexpr auto kRelease = PrefixIndexManager::Objects::ReleaseMode::kRelease;
constexpr auto kUndo = PrefixIndexManager::Objects::ReleaseMode::kUndo;

}  // namespace

class SCOPED_CAPABILITY PrefixIndexManager::ExclusiveHold {
   public:
    explicit ExclusiveHold(PrefixIndexManager* m) ACQUIRE(m->lock_) : m_(m) {
        m_->lock_.lock();
        start_ = Clock::now();
    }
    ~ExclusiveHold() RELEASE() {
        m_->lock_.unlock();
        MasterMetricManager::instance().observe_prefix_index_hold_us(
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() -
                                                                  start_)
                .count());
    }
    Clock::time_point deadline() const {
        return start_ + m_->options_.hold_budget;
    }

   private:
    PrefixIndexManager* m_;
    Clock::time_point start_;
};

class SCOPED_CAPABILITY PrefixIndexManager::SharedHold {
   public:
    explicit SharedHold(const PrefixIndexManager* m) ACQUIRE_SHARED(m->lock_)
        : m_(m) {
        m_->lock_.lock_shared();
    }
    ~SharedHold() RELEASE() { m_->lock_.unlock_shared(); }

   private:
    const PrefixIndexManager* m_;
};

PrefixIndexManager::PrefixIndexManager(Objects& objects, Options options)
    : objects_(objects), options_([&] {
          if (!options.now_ms) {
              options.now_ms = [] {
                  return std::chrono::duration_cast<std::chrono::milliseconds>(
                             Clock::now().time_since_epoch())
                      .count();
              };
          }
          return std::move(options);
      }()) {}

PrefixIndexManager::~PrefixIndexManager() = default;

PrefixIndexManager::Index* PrefixIndexManager::FindLocked(
    const TenantId& tenant, std::string_view name) const {
    auto it = indexes_.find(tenant.MakeScopedKey(name));
    return it == indexes_.end() ? nullptr : it->second.get();
}

PrefixIndexManager::Node* PrefixIndexManager::Resolve(const Index& index,
                                                      std::string_view id) {
    if (auto it = index.nodes.find(id); it != index.nodes.end()) {
        return const_cast<Node*>(&it->second);
    }
    if (auto it = index.aliases.find(id); it != index.aliases.end()) {
        return it->second.front().node;
    }
    return nullptr;
}

void PrefixIndexManager::CountIndex(const TenantId& tenant, int delta) {
    SharedMutexLocker lock(&tenants_mutex_);
    auto& count = tenant_indexes_[tenant.value()];
    count += delta;
    if (count == 0) tenant_indexes_.erase(tenant.value());
}

bool PrefixIndexManager::HasIndex(const TenantId& tenant) const {
    SharedMutexLocker lock(&tenants_mutex_, shared_lock);
    return tenant_indexes_.contains(tenant.value());
}

ErrorCode PrefixIndexManager::Create(const TenantId& tenant,
                                     const std::string& name,
                                     const std::string& compat_token,
                                     const PrefixIndexOptions& options) {
    if (name.empty() || name.size() > kMaxPrefixIndexNameSize ||
        compat_token.size() > kMaxPrefixCompatTokenSize ||
        (options.resume != PrefixResume::kNode &&
         options.resume != PrefixResume::kTail)) {
        return ErrorCode::INVALID_PARAMS;
    }
    std::string scoped = tenant.MakeScopedKey(name);
    ExclusiveHold hold(this);
    if (auto it = indexes_.find(scoped); it != indexes_.end()) {
        const Index& index = *it->second;
        if (index.options.resume != options.resume ||
            index.compat_token != compat_token) {
            return ErrorCode::PREFIX_INDEX_CONFLICT;
        }
        return ErrorCode::OK;
    }
    {
        SharedMutexLocker lock(&tenants_mutex_, shared_lock);
        auto it = tenant_indexes_.find(tenant.value());
        if (it != tenant_indexes_.end() &&
            it->second >= kMaxPrefixIndexesPerTenant) {
            return ErrorCode::PREFIX_INDEX_LIMIT;
        }
    }
    auto index = std::make_unique<Index>();
    index->tenant = tenant;
    index->options = options;
    index->compat_token = compat_token;
    indexes_.emplace(std::move(scoped), std::move(index));
    CountIndex(tenant, 1);
    return ErrorCode::OK;
}

void PrefixIndexManager::DropTenant(const TenantId* tenant) {
    {
        std::vector<Index> husks;  // destroyed after the hold
        ExclusiveHold hold(this);
        for (auto it = indexes_.begin(); it != indexes_.end();) {
            if (tenant != nullptr && it->second->tenant != *tenant) {
                ++it;
                continue;
            }
            retired_.reserve(retired_.size() + 1);
            husks.reserve(husks.size() + 1);
            CountIndex(it->second->tenant, -1);
            Retire(std::move(it->second), husks);
            it = indexes_.erase(it);
        }
    }
    DrainAll();
}

void PrefixIndexManager::Retire(std::unique_ptr<Index> index,
                                std::vector<Index>& husks) {
    // The nodes are freed in drain steps, which no longer touch these.
    Index& husk = husks.emplace_back();
    husk.victims.swap(index->victims);
    husk.leased.swap(index->leased);
    husk.aliases.swap(index->aliases);
    index->retired = true;
    retired_.push_back(std::move(index));
    pending_work_.store(true);
}

tl::expected<std::vector<ErrorCode>, ErrorCode> PrefixIndexManager::CommitBatch(
    const TenantId& tenant, const std::string& name,
    const std::vector<PrefixNodeCommit>& nodes) {
    if (CommitBytes(nodes) > kMaxPrefixCommitBytes) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    std::vector<ErrorCode> results;
    results.reserve(nodes.size());
    // Exclusive holds of about the hold budget, so matches interleave.
    while (results.size() < nodes.size()) {
        ExclusiveHold hold(this);
        const auto deadline = hold.deadline();
        DrainLocked(deadline);
        Index* index = FindLocked(tenant, name);
        const int64_t now = NowMs();
        do {
            results.push_back(
                index == nullptr
                    ? ErrorCode::PREFIX_INDEX_NOT_FOUND
                    : CommitLocked(*index, nodes[results.size()], now));
        } while (results.size() < nodes.size() && Clock::now() < deadline);
    }
    DropOpenSegments(tenant, name, nodes, results);
    std::map<ErrorCode, int64_t> outcomes;
    for (ErrorCode code : results) ++outcomes[code];
    for (const auto& [code, count] : outcomes) {
        MasterMetricManager::instance().inc_prefix_index_commit_nodes(
            toString(code), count);
    }
    return results;
}

ErrorCode PrefixIndexManager::CommitLocked(Index& index,
                                           const PrefixNodeCommit& c,
                                           int64_t now) {
    const bool tail_mode = index.options.resume == PrefixResume::kTail;
    if (c.id.empty() || c.id.size() > kMaxPrefixIdSize ||
        c.parent.size() > kMaxPrefixIdSize || c.id == c.parent ||
        c.keys.size() + c.tail_keys.size() + c.aliases.size() >
            kMaxPrefixNodeEntries ||
        (tail_mode ? !c.aliases.empty() : !c.tail_keys.empty()) ||
        (!c.resumable && (!tail_mode || !c.tail_keys.empty())) ||
        std::any_of(c.aliases.begin(), c.aliases.end(),
                    [&](const std::string& alias) {
                        return alias.size() != c.id.size();
                    })) {
        return ErrorCode::INVALID_PARAMS;
    }
    const bool tip =
        c.kind.value_or(PrefixNodeKind::kCheckpoint) == PrefixNodeKind::kTip;
    if (auto it = index.nodes.find(c.id); it != index.nodes.end()) {
        Node& node = it->second;
        if (!c.resumable) return ErrorCode::OK;
        if (node.tip && !tip) {
            // A checkpoint stays one: a tip commit of it changes nothing.
            node.tip = false;
            Refile(node);
        }
        if (!tail_mode || node.has_tail) {
            // A re-commit reads the node, as a put of a held key touches it,
            // but leases nothing.
            RaiseTo(node.rank, now + options_.lease_ttl.count());
            return ErrorCode::OK;
        }
        if (!Acquire(node, c.tail_keys, true)) {
            return ErrorCode::OBJECT_NOT_FOUND;
        }
        node.has_tail = true;
        ++tails_;
        RaiseTo(node.rank, now);
        try {
            File(node);
        } catch (...) {
            DropTail(node, nullptr);
            throw;
        }
        return ErrorCode::OK;
    }
    Node* parent = nullptr;
    if (!c.parent.empty()) {
        parent = Resolve(index, c.parent);
        if (parent == nullptr) return ErrorCode::PREFIX_INDEX_PARENT_NOT_FOUND;
    }
    if (auto count = tenant_nodes_.find(index.tenant.value());
        count != tenant_nodes_.end() &&
        count->second >= options_.max_tenant_nodes) {
        return ErrorCode::PREFIX_INDEX_LIMIT;
    }

    auto it = index.nodes.try_emplace(c.id).first;
    Node& node = it->second;
    node.index = &index;
    node.id = &it->first;
    node.tip = tip && c.resumable;
    node.rank.store(now, std::memory_order_relaxed);
    bool counted = false;
    auto undo = [&]() REQUIRES(lock_) {
        Unfile(node);
        UnlinkAliases(node);
        while (!node.keys.empty()) ReleaseLast(node, false, kUndo);
        while (!node.tail.empty()) ReleaseLast(node, true, kUndo);
        if (counted) CountNodes(index, -1);
        index.nodes.erase(it);
    };
    try {
        CountNodes(index, 1);
        counted = true;
        if (!Acquire(node, c.keys, false) ||
            (tail_mode && !Acquire(node, c.tail_keys, true))) {
            undo();
            return ErrorCode::OBJECT_NOT_FOUND;
        }
        node.aliases.reserve(c.aliases.size());
        for (const auto& alias : c.aliases) {
            auto owners = index.aliases.try_emplace(alias).first;
            try {
                owners->second.push_back(
                    {&node, static_cast<uint32_t>(node.aliases.size())});
            } catch (...) {
                if (owners->second.empty()) index.aliases.erase(owners);
                throw;
            }
            node.aliases.push_back(
                {&*owners, static_cast<uint32_t>(owners->second.size() - 1)});
        }
        if (parent != nullptr) {
            parent->children.reserve(parent->children.size() + 1);
        }
        node.has_tail = tail_mode && c.resumable;
        if (!tail_mode || node.has_tail) File(node);
    } catch (...) {
        undo();
        throw;
    }
    // Nothing below throws.
    if (parent != nullptr) {
        if (!tail_mode && parent->children.empty()) Unfile(*parent);
        node.child_slot = static_cast<uint32_t>(parent->children.size());
        parent->children.push_back(&node);
        node.parent = parent;
        Refile(*parent);
    }
    tails_ += node.has_tail;
    ++nodes_;
    return ErrorCode::OK;
}

void PrefixIndexManager::DropOpenSegments(
    const TenantId& tenant, const std::string& name,
    const std::vector<PrefixNodeCommit>& nodes,
    const std::vector<ErrorCode>& results) {
    auto open = [&](size_t i) {
        return !nodes[i].resumable && results[i] == ErrorCode::OK;
    };
    size_t i = 0;
    while (i < nodes.size() && !open(i)) ++i;
    if (i == nodes.size()) return;
    ExclusiveHold hold(this);
    Index* index = FindLocked(tenant, name);
    if (index == nullptr) return;
    for (; i < nodes.size(); ++i) {
        if (!open(i)) continue;
        auto it = index->nodes.find(nodes[i].id);
        if (it == index->nodes.end()) continue;
        Node& node = it->second;
        if (!node.has_tail && node.children.empty()) Doom(node, nullptr);
    }
}

void PrefixIndexManager::CountNodes(const Index& index, int64_t delta) {
    // Throws, if at all, before it changes anything.
    auto it = tenant_nodes_.try_emplace(index.tenant.value()).first;
    it->second += delta;
    if (it->second == 0) tenant_nodes_.erase(it);
}

bool PrefixIndexManager::Acquire(Node& node,
                                 const std::vector<std::string>& keys,
                                 bool tail) {
    const TenantId& tenant = node.index->tenant;
    std::vector<Hold>& out = tail ? node.tail : node.keys;
    const size_t first = out.size();
    out.reserve(first + keys.size());
    auto rollback = [&]() REQUIRES(lock_) {
        while (out.size() > first) {
            ReleaseLast(node, tail, kUndo);
        }
    };
    try {
        for (const auto& key : keys) {
            std::string scoped = tenant.MakeScopedKey(key);
            auto it = refs_.find(scoped);
            const bool fresh = it == refs_.end();
            if (fresh) {
                it = refs_.try_emplace(std::move(scoped)).first;
            } else if (it->second.lost) {
                // Erased, and its nodes not dropped yet: a new object under
                // the key is not this one.
                rollback();
                return false;
            }
            RefEntry& entry = it->second;
            try {
                entry.users.reserve(entry.users.size() + 1);
                if (fresh) {
                    auto bytes = objects_.Reference(tenant, key);
                    if (!bytes) {
                        refs_.erase(it);
                        rollback();
                        return false;
                    }
                    entry.bytes = *bytes;
                    referenced_bytes_ += *bytes;
                }
            } catch (...) {
                if (fresh) refs_.erase(it);
                throw;
            }
            out.push_back({&*it, static_cast<uint32_t>(entry.users.size())});
            entry.users.push_back(
                {&node, static_cast<uint32_t>(out.size() - 1), tail});
        }
    } catch (...) {
        rollback();
        throw;
    }
    return true;
}

void PrefixIndexManager::ReleaseLast(Node& node, bool tail,
                                     Objects::ReleaseMode mode, Round* round) {
    std::vector<Hold>& holds = tail ? node.tail : node.keys;
    const Hold hold = holds.back();
    holds.pop_back();
    RefEntry& entry = hold.ref->second;
    SwapRemove(entry.users, hold.slot, [](User& user, uint32_t slot) {
        (user.tail ? user.node->tail : user.node->keys)[user.pos].slot = slot;
    });
    if (!entry.users.empty()) return;
    if (!entry.lost) {
        const TenantId& tenant = node.index->tenant;
        const std::string key =
            hold.ref->first.substr(tenant.value().size() + 1);
        if (round != nullptr) {
            const uint64_t bytes = round->objects.Evict(tenant, key);
            round->evicted.objects += bytes > 0;
            round->evicted.bytes += bytes;
        } else {
            objects_.Release(tenant, key, mode);
        }
        if (pending_work_.load()) {
            // An erase reported since the last drain: moot now.
            MutexLocker lock(&lost_mutex_);
            lost_.erase(hold.ref->first);
        }
    }
    referenced_bytes_ -= entry.bytes;
    refs_.erase(refs_.find(hold.ref->first));
}

bool PrefixIndexManager::Superseded(const Node& node) {
    return node.tip && !node.tail.empty() && node.children.size() == 1;
}

int64_t PrefixIndexManager::VictimKey(const Node& node) {
    const int64_t rank = node.rank.load(std::memory_order_relaxed);
    return Superseded(node) ? kSupersededKey + rank : rank;
}

void PrefixIndexManager::File(Node& node) {
    if (node.filed != Filed::kNo || node.index->retired) return;
    node.victim_it = node.index->victims.emplace(VictimKey(node), &node);
    node.filed = Filed::kVictim;
}

void PrefixIndexManager::Refile(Node& node) {
    if (node.filed != Filed::kVictim || node.index->retired) return;
    const int64_t key = VictimKey(node);
    if (node.victim_it->first == key) return;
    auto& victims = node.index->victims;
    auto entry = victims.extract(node.victim_it);
    entry.key() = key;
    node.victim_it = victims.insert(std::move(entry));
}

void PrefixIndexManager::Unfile(Node& node) {
    if (node.filed == Filed::kNo) return;
    if (!node.index->retired) {
        (node.filed == Filed::kVictim ? node.index->victims
                                      : node.index->leased)
            .erase(node.victim_it);
    }
    node.filed = Filed::kNo;
}

void PrefixIndexManager::UnlinkAliases(Node& node) {
    Index& index = *node.index;
    if (!index.retired) {
        for (const auto& alias : node.aliases) {
            auto& owners = alias.entry->second;
            SwapRemove(owners, alias.slot,
                       [](AliasOwner& owner, uint32_t slot) {
                           owner.node->aliases[owner.pos].slot = slot;
                       });
            if (owners.empty()) {
                index.aliases.erase(index.aliases.find(alias.entry->first));
            }
        }
    }
    node.aliases.clear();
}

void PrefixIndexManager::DropTail(Node& node, Round* round) {
    if (!node.has_tail) return;
    node.has_tail = false;
    --tails_;
    Unfile(node);
    while (!node.tail.empty()) ReleaseLast(node, true, kRelease, round);
    if (node.children.empty() && !node.doomed) Doom(node, round);
}

void PrefixIndexManager::Doom(Node& start, Round* round) {
    for (Node* node = &start; node != nullptr;) {
        Index& index = *node->index;
        doomed_.reserve(doomed_.size() + 1);
        Unfile(*node);
        UnlinkAliases(*node);
        Node* parent = std::exchange(node->parent, nullptr);
        if (parent != nullptr) {
            SwapRemove(
                parent->children, node->child_slot,
                [](Node*& child, uint32_t slot) { child->child_slot = slot; });
            if (!parent->doomed) Refile(*parent);
        }
        node->doomed = true;
        node->round = round;
        if (round != nullptr) ++round->doomed;
        doomed_.push_back(index.nodes.extract(*node->id));
        pending_work_.store(true);
        // A doomed parent is freed whole: it is no victim.
        if (parent == nullptr || parent->doomed || index.retired ||
            !parent->children.empty()) {
            break;
        }
        if (index.options.resume == PrefixResume::kNode) {
            // A new leaf: ranked by its latest use, its subtree's included.
            RaiseTo(parent->rank, node->rank.load(std::memory_order_relaxed));
            File(*parent);
            break;
        }
        // kTail: a node with neither a tail nor children resumes nothing.
        node = parent->has_tail ? nullptr : parent;
    }
}

PrefixIndexManager::Node* PrefixIndexManager::VictimIn(
    Index& index, int64_t now, Clock::time_point deadline, bool* late) {
    VictimMap& victims = index.victims;
    // Each entry re-filed is a step.
    bool first = true;
    auto step = [&] {
        if (std::exchange(first, false) || Clock::now() < deadline) {
            return true;
        }
        *late = true;
        return false;
    };
    // Leases that ran out: back in the victim order.
    while (!index.leased.empty() && index.leased.begin()->first <= now) {
        if (!step()) return nullptr;
        auto entry = index.leased.extract(index.leased.begin());
        Node& node = *entry.mapped();
        entry.key() = VictimKey(node);
        node.victim_it = victims.insert(std::move(entry));
        node.filed = Filed::kVictim;
    }
    for (auto it = victims.begin(); it != victims.end();) {
        Node& node = *it->second;
        const int64_t key = VictimKey(node);
        const int64_t lease_until =
            node.lease_until.load(std::memory_order_relaxed);
        if (lease_until > now) {
            if (!step()) return nullptr;
            auto entry = victims.extract(it++);
            entry.key() = lease_until;
            node.victim_it = index.leased.insert(std::move(entry));
            node.filed = Filed::kLeased;
        } else if (it->first < key) {
            if (!step()) return nullptr;
            const int64_t stale = it->first;
            auto entry = victims.extract(it);
            entry.key() = key;
            node.victim_it = victims.insert(std::move(entry));
            it = victims.lower_bound(stale);
        } else {
            return &node;
        }
    }
    return nullptr;
}

PrefixIndexManager::Node* PrefixIndexManager::VictimLocked(
    const TenantId* tenant, int64_t now, Clock::time_point deadline,
    bool* late) {
    Node* best = nullptr;
    for (auto& [scoped, index] : indexes_) {
        if (tenant != nullptr && index->tenant != *tenant) continue;
        Node* node = VictimIn(*index, now, deadline, late);
        if (*late) return nullptr;
        if (node != nullptr &&
            (best == nullptr ||
             node->victim_it->first < best->victim_it->first)) {
            best = node;
        }
    }
    return best;
}

bool PrefixIndexManager::DrainStep() {
    // Lost objects first: their nodes must not be matched.
    std::optional<std::string> lost;
    {
        MutexLocker lock(&lost_mutex_);
        if (!lost_.empty())
            lost = std::move(lost_.extract(lost_.begin()).value());
    }
    if (lost) {
        auto it = refs_.find(*lost);
        if (it == refs_.end()) return true;
        it->second.lost = true;
        // Dropping its users may release the entry: iterate a copy.
        const auto users = it->second.users;
        for (const User& user : users) {
            if (user.node->doomed) continue;
            if (user.tail) {
                DropTail(*user.node, nullptr);
            } else {
                Doom(*user.node, nullptr);
            }
        }
        return true;
    }
    if (FreeStep()) return true;
    while (!retired_.empty()) {
        // No doomed node is left, so none points at an empty retired index.
        Index& index = *retired_.back();
        if (index.nodes.empty()) {
            retired_.pop_back();
            continue;
        }
        Doom(index.nodes.begin()->second, nullptr);
        return true;
    }
    return false;
}

bool PrefixIndexManager::FreeStep() {
    if (doomed_.empty()) return false;
    // One child link or one reference at a time, the node last.
    Node& node = doomed_.back().mapped();
    if (!node.children.empty()) {
        Node* child = node.children.back();
        node.children.pop_back();
        child->parent = nullptr;
        Doom(*child, node.round);
    } else if (!node.keys.empty()) {
        ReleaseLast(node, false, kRelease, node.round);
    } else if (!node.tail.empty()) {
        ReleaseLast(node, true, kRelease, node.round);
    } else {
        if (node.has_tail) --tails_;
        --nodes_;
        if (node.round != nullptr) --node.round->doomed;
        CountNodes(*node.index, -1);
        doomed_.pop_back();
    }
    return true;
}

bool PrefixIndexManager::DrainLocked(Clock::time_point deadline) {
    if (!pending_work_.load()) return true;
    bool first = true;
    while (std::exchange(first, false) || Clock::now() < deadline) {
        if (DrainStep()) continue;
        MutexLocker lock(&lost_mutex_);
        if (!lost_.empty()) continue;  // reported meanwhile
        pending_work_.store(false);
        return true;
    }
    return false;
}

void PrefixIndexManager::DrainAll() {
    while (true) {
        {
            ExclusiveHold hold(this);
            if (DrainLocked(hold.deadline())) return;
        }
        std::this_thread::yield();
    }
}

void PrefixIndexManager::PublishLocked() {
    uint64_t backlog = doomed_.size();
    for (const auto& index : retired_) backlog += index->nodes.size();
    {
        MutexLocker lock(&lost_mutex_);
        backlog += lost_.size();
    }
    MasterMetricManager::instance().set_prefix_index_state(
        indexes_.size(), nodes_, referenced_bytes_, backlog);
}

bool PrefixIndexManager::Maintain() {
    if (pending_work_.load()) {
        ExclusiveHold hold(this);
        const bool done = DrainLocked(hold.deadline());
        PublishLocked();
        return done;
    }
    SharedHold hold(this);
    PublishLocked();
    return true;
}

void PrefixIndexManager::ObjectLost(const TenantId& tenant,
                                    const std::string& key) {
    MutexLocker lock(&lost_mutex_);
    lost_.insert(tenant.MakeScopedKey(key));
    pending_work_.store(true);
}

PrefixIndexManager::Evicted PrefixIndexManager::Evict(const TenantId* tenant,
                                                      uint64_t goal_bytes,
                                                      EvictionRound& objects) {
    Round round{objects, {}, 0};
    uint64_t barren = 0;
    // The bytes before the latest victim, until its frees are counted.
    std::optional<uint64_t> judging;
    bool done = false;
    while (!done) {
        {
            ExclusiveHold hold(this);
            const auto deadline = hold.deadline();
            const int64_t now = NowMs();
            // One victim at a time: what it held counts once its nodes are
            // freed, which are on top of doomed_ unless work came since.
            bool first = true;
            while (std::exchange(first, false) || Clock::now() < deadline) {
                if (round.doomed > 0) {
                    FreeStep();
                    continue;
                }
                if (judging) {
                    barren += round.evicted.bytes == *judging;
                    judging.reset();
                }
                if (round.evicted.bytes >= goal_bytes ||
                    barren >= kMaxBarrenVictims) {
                    done = true;
                    break;
                }
                bool late = false;
                Node* victim = VictimLocked(tenant, now, deadline, &late);
                if (victim == nullptr) {
                    done = !late;
                    break;
                }
                ++round.evicted.victims;
                round.evicted.superseded += Superseded(*victim);
                judging = round.evicted.bytes;
                if (victim->index->options.resume == PrefixResume::kTail) {
                    DropTail(*victim, &round);
                } else {
                    Doom(*victim, &round);
                }
            }
        }
        if (!done) std::this_thread::yield();
    }
    return round.evicted;
}

tl::expected<PrefixMatchResult, ErrorCode> PrefixIndexManager::Match(
    const TenantId& tenant, const std::string& name,
    std::string_view packed_ids, size_t id_size, bool lease) {
    if (packed_ids.size() > kMaxPrefixMatchBytes ||
        (!packed_ids.empty() && (id_size == 0 || id_size > kMaxPrefixIdSize ||
                                 packed_ids.size() % id_size != 0))) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    const int64_t count = packed_ids.empty() ? 0 : packed_ids.size() / id_size;
    auto candidate = [&](int64_t i) {
        return packed_ids.substr(i * id_size, id_size);
    };
    PrefixMatchResult result;
    Node* hit = nullptr;
    {
        SharedHold hold(this);
        const Index* index = FindLocked(tenant, name);
        if (index == nullptr) {
            return tl::make_unexpected(ErrorCode::PREFIX_INDEX_NOT_FOUND);
        }
        if (index->options.resume == PrefixResume::kNode) {
            // Live candidates form a prefix: binary-search its end.
            int64_t i = -1, end = count;
            while (end - i > 1) {
                const int64_t mid = i + (end - i) / 2;
                (Resolve(*index, candidate(mid)) ? i : end) = mid;
            }
            if (i >= 0) {
                result.deepest_index = i;
                hit = Resolve(*index, candidate(i));
            }
        } else {
            // Nodes need not sit at every candidate: scan down.
            const int64_t stop =
                count - 1 - static_cast<int64_t>(kMaxPrefixTailScan);
            for (int64_t i = count - 1; i >= 0 && i > stop; --i) {
                auto it = index->nodes.find(candidate(i));
                if (it != index->nodes.end() && it->second.has_tail) {
                    result.deepest_index = i;
                    hit = const_cast<Node*>(&it->second);
                    break;
                }
            }
        }
        if (hit != nullptr && lease) {
            const int64_t until = NowMs() + options_.lease_ttl.count();
            RaiseTo(hit->rank, until);
            RaiseTo(hit->lease_until, until);
        }
    }
    MasterMetricManager::instance().inc_prefix_index_matches(hit != nullptr);
    return result;
}

PrefixIndexManager::Stats PrefixIndexManager::GetStats() const {
    SharedHold hold(this);
    return {.indexes = indexes_.size(),
            .nodes = nodes_,
            .tails = tails_,
            .referenced_objects = refs_.size(),
            .referenced_bytes = referenced_bytes_};
}

}  // namespace mooncake
