// Snapshot tree lock microbench.
//
// --mode=mixed: N router matches (touch=false), M engine matches (touch=true)
// and K committers run against one MasterService while its eviction thread
// works under memory pressure. The tree: --sessions per namespace (one
// kv_prefix, one state namespace, each under its own model key), each
// --min_turns..--max_turns turns, sessions of a group sharing their first
// turn (a system prompt) and --fork_frac of them forking from another
// session's turn. A session that has committed all its turns starts over
// with new content, so the tree keeps growing and eviction keeps freeing.
// Reports match latency per kind, commit throughput and the wait and hold
// times of snapshot_mutex_ per caller.
// --mode=starve: R router matchers in a closed loop against a few writers
// (commits or engine matches of existing nodes): writer wait as R grows.
// --mode=rwlock: the same with bare locks (std::shared_mutex and pthread
// rwlocks of each kind), to attribute what --mode=starve shows.
// --mode=hitsim: hit rate and pool composition of a `state` namespace under
// each --snapshot_state_touch rule, replaying one conversation trace on
// SnapshotTable alone (no locks, no MasterService).
//
// Lock times are measured by interposing pthread_rwlock_* in this binary
// only (mooncake_store is linked statically, so its calls bind here): the
// production code is unchanged and pays nothing. Under TSAN the interposer
// is compiled out (it would hide the locks from TSAN's own interceptors).

#include <dlfcn.h>
#include <pthread.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <fstream>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"
#include "master_service.h"
#include "master_service/master_service_test_peer.h"
#include "types.h"

#if defined(__SANITIZE_THREAD__)
#define SNAPSHOT_BENCH_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define SNAPSHOT_BENCH_TSAN 1
#endif
#endif
#ifndef SNAPSHOT_BENCH_TSAN
#define SNAPSHOT_BENCH_TSAN 0
#endif

DEFINE_string(mode, "mixed", "mixed | starve | rwlock | hitsim");
DEFINE_uint64(seed, 1, "RNG seed");
// Tree.
DEFINE_uint32(sessions, 300, "Sessions per namespace");
DEFINE_uint32(min_turns, 10, "Turns per session, at least");
DEFINE_uint32(max_turns, 50, "Turns per session, at most");
DEFINE_uint32(turn_min_tokens, 128, "Tokens a turn adds, at least");
DEFINE_uint32(turn_max_tokens, 1024, "Tokens a turn adds, at most");
DEFINE_uint32(kv_granularity, 64, "kv_prefix namespace granularity");
DEFINE_uint32(state_granularity, 256, "state namespace granularity");
DEFINE_uint32(prefix_groups, 20, "Sessions of a group share their first turn");
DEFINE_double(fork_frac, 0.2,
              "Fraction of sessions forking from another session's turn");
DEFINE_double(init_frac, 0.5,
              "Before the run each session commits up to this fraction of "
              "its turns (uniform)");
DEFINE_bool(prefill_to_pressure, true,
            "Then keep committing until memory use reaches the high "
            "watermark, so eviction runs from the start");
// Memory.
DEFINE_uint32(object_kb, 64, "Size of every KV / state object");
DEFINE_double(capacity_ratio, 0.5,
              "Segment capacity / the first generation's objects' bytes");
DEFINE_double(high_watermark, mooncake::DEFAULT_EVICTION_HIGH_WATERMARK_RATIO,
              "Eviction high watermark");
DEFINE_double(eviction_ratio, mooncake::DEFAULT_EVICTION_RATIO,
              "Eviction ratio");
DEFINE_uint64(lease_ttl_ms, 20,
              "default_kv_lease_ttl, also the lease of a touch=true hit. "
              "Engine match rate x this must stay well below the evictable "
              "nodes, else every victim candidate is leased and eviction "
              "frees nothing (the master's default, 10000, does that here)");
// Load.
DEFINE_uint32(router_threads, 8, "N: router matchers (touch=false)");
DEFINE_uint32(engine_threads, 8, "M: engine matchers (touch=true)");
DEFINE_uint32(commit_threads, 4, "K: committers");
DEFINE_uint32(router_think_us, 0, "Pause after each router match");
DEFINE_uint32(engine_think_us, 0, "Pause after each engine match");
DEFINE_uint32(commit_think_us, 0, "Pause after each commit");
DEFINE_double(kv_frac, 0.5, "Fraction of matches on the kv_prefix model");
DEFINE_double(hint_frac, 0.5, "Fraction of matches sending a hint");
DEFINE_double(warmup_s, 2, "Unmeasured seconds before the run");
DEFINE_double(duration_s, 10, "Measured seconds");
// Starvation.
DEFINE_string(reader_counts, "0,1,2,4,8,16,32",
              "starve/rwlock: reader thread counts to sweep");
DEFINE_uint32(starve_writers, 1, "starve/rwlock: writer threads");
DEFINE_string(starve_writer, "commit",
              "starve: writer kind, commit (re-commit of an existing node) "
              "or engine (touch=true match of a hit)");
DEFINE_double(starve_s, 3, "starve/rwlock: seconds per reader count");
DEFINE_uint32(writer_period_us, 1000,
              "starve/rwlock: a writer's pause between operations");
DEFINE_uint32(reader_hold_ns, 2000, "rwlock: reader hold time");
DEFINE_uint32(reader_gap_ns, 200, "rwlock: reader pause between holds");
DEFINE_uint32(sim_conversations, 128, "hitsim: conversations in flight");
DEFINE_double(sim_hours, 4, "hitsim: simulated hours");
DEFINE_uint32(sim_min_turns, 5, "hitsim: turns per conversation, at least");
DEFINE_uint32(sim_max_turns, 30, "hitsim: turns per conversation, at most");
DEFINE_uint32(sim_system_blocks, 2, "hitsim: blocks of a system prompt");
DEFINE_uint32(sim_first_blocks_max, 6,
              "hitsim: blocks a first turn adds to the system prompt, 1..");
DEFINE_uint32(sim_turn_blocks_max, 3, "hitsim: blocks a later turn adds, 1..");
DEFINE_uint32(sim_groups, 8, "hitsim: system prompts");
DEFINE_bool(sim_junction, false,
            "hitsim: the system prompt's end is a save point (a node with "
            "state that its conversations share)");
DEFINE_double(sim_fork_frac, 0,
              "hitsim: share of new conversations branching off a turn of "
              "a recent one");
DEFINE_double(sim_fork_window_s, 600,
              "hitsim: a branch's source started at most this long ago");
DEFINE_double(sim_commit_delay_s, 5,
              "hitsim: a turn's commit follows its match after this long; "
              "the next turn comes this long plus a pause later");
DEFINE_double(sim_gap_s, 20, "hitsim: mean pause between turns (exponential)");
DEFINE_double(sim_long_gap_frac, 0.1, "hitsim: share of long pauses");
DEFINE_double(sim_long_gap_s, 120, "hitsim: mean long pause");
DEFINE_double(sim_kv_mb, 15, "hitsim: MB of KV per block");
DEFINE_double(sim_state_mb, 150, "hitsim: MB of a state");
DEFINE_double(sim_capacity_gb, 200, "hitsim: pool size");
DECLARE_uint64(snapshot_evict_hold_us);
DECLARE_string(snapshot_state_touch);

namespace {

using Clock = std::chrono::steady_clock;

uint64_t NowNs() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + ts.tv_nsec;
}

// Log-linear histogram of nanoseconds: 64 sub-buckets per power of two
// (< 1.6% error).
class Hist {
   public:
    static constexpr int kSub = 6;
    static constexpr int kBuckets = (64 - kSub + 1) << kSub;

    void Add(uint64_t v) {
        ++counts_[Index(v)];
        ++n_;
        sum_ += v;
        max_ = std::max(max_, v);
    }
    void Merge(const Hist& o) {
        for (int i = 0; i < kBuckets; ++i) counts_[i] += o.counts_[i];
        n_ += o.n_;
        sum_ += o.sum_;
        max_ = std::max(max_, o.max_);
    }
    uint64_t Count() const { return n_; }
    uint64_t Sum() const { return sum_; }
    uint64_t Max() const { return max_; }
    double Mean() const { return n_ == 0 ? 0 : double(sum_) / n_; }
    // Value at quantile q (bucket midpoint; max for the top sample).
    double Quantile(double q) const {
        if (n_ == 0) return 0;
        const uint64_t rank =
            std::min<uint64_t>(n_, static_cast<uint64_t>(q * n_) + 1);
        uint64_t seen = 0;
        for (int i = 0; i < kBuckets; ++i) {
            seen += counts_[i];
            if (seen >= rank) {
                const auto [lo, hi] = Range(i);
                return std::min<double>((lo + hi) / 2.0, max_);
            }
        }
        return max_;
    }

   private:
    static int Index(uint64_t v) {
        if (v < (1u << kSub)) return static_cast<int>(v);
        const int msb = 63 - __builtin_clzll(v);
        const int shift = msb - kSub;
        return ((shift + 1) << kSub) + static_cast<int>((v >> shift) & 63);
    }
    static std::pair<double, double> Range(int i) {
        const int block = i >> kSub;
        const uint64_t sub = i & 63;
        if (block == 0) return {double(sub), double(sub) + 1};
        const int shift = block - 1;
        const double lo = double((64 + sub) << shift);
        return {lo, lo + double(uint64_t{1} << shift)};
    }

    std::array<uint64_t, kBuckets> counts_{};
    uint64_t n_{0}, sum_{0}, max_{0};
};

// Who takes the lock: bench threads tag themselves; untagged threads are
// the master's own (here only its eviction thread takes snapshot_mutex_).
enum Role { kMaster, kRouter, kEngine, kCommit, kSetup, kRoles };
const char* const kRoleNames[kRoles] = {"evict", "router", "engine", "commit",
                                        "setup"};
thread_local Role tls_role = kMaster;

struct LockStats {
    Hist excl_wait[kRoles], excl_hold[kRoles], shared_wait[kRoles];
};

std::atomic<pthread_rwlock_t*> g_watched{nullptr};
std::atomic<bool> g_recording{false};
std::mutex g_stats_mutex;
std::vector<LockStats*> g_all_stats;  // one per thread, never freed

LockStats& ThreadStats() {
    thread_local LockStats* stats = [] {
        auto* s = new LockStats;
        std::lock_guard<std::mutex> lock(g_stats_mutex);
        g_all_stats.push_back(s);
        return s;
    }();
    return *stats;
}

LockStats CollectLockStats() {
    LockStats total;
    std::lock_guard<std::mutex> lock(g_stats_mutex);
    for (const auto* s : g_all_stats) {
        for (int r = 0; r < kRoles; ++r) {
            total.excl_wait[r].Merge(s->excl_wait[r]);
            total.excl_hold[r].Merge(s->excl_hold[r]);
            total.shared_wait[r].Merge(s->shared_wait[r]);
        }
    }
    return total;
}

void ResetLockStats() {
    std::lock_guard<std::mutex> lock(g_stats_mutex);
    for (auto* s : g_all_stats) *s = LockStats{};
}

}  // namespace

#if !SNAPSHOT_BENCH_TSAN
namespace {
thread_local uint64_t tls_write_since = 0;  // 0: not write-holding
template <typename Fn>
Fn Real(const char* name) {
    return reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
}
}  // namespace

extern "C" {
int pthread_rwlock_wrlock(pthread_rwlock_t* lock) {
    using Fn = int (*)(pthread_rwlock_t*);
    static const Fn real = Real<Fn>("pthread_rwlock_wrlock");
    if (lock != g_watched.load(std::memory_order_relaxed)) return real(lock);
    const uint64_t t0 = NowNs();
    const int rc = real(lock);
    const uint64_t t1 = NowNs();
    if (g_recording.load(std::memory_order_relaxed)) {
        ThreadStats().excl_wait[tls_role].Add(t1 - t0);
    }
    tls_write_since = t1;
    return rc;
}

int pthread_rwlock_rdlock(pthread_rwlock_t* lock) {
    using Fn = int (*)(pthread_rwlock_t*);
    static const Fn real = Real<Fn>("pthread_rwlock_rdlock");
    if (lock != g_watched.load(std::memory_order_relaxed)) return real(lock);
    const uint64_t t0 = NowNs();
    const int rc = real(lock);
    if (g_recording.load(std::memory_order_relaxed)) {
        ThreadStats().shared_wait[tls_role].Add(NowNs() - t0);
    }
    return rc;
}

int pthread_rwlock_unlock(pthread_rwlock_t* lock) {
    using Fn = int (*)(pthread_rwlock_t*);
    static const Fn real = Real<Fn>("pthread_rwlock_unlock");
    if (lock == g_watched.load(std::memory_order_relaxed) &&
        tls_write_since != 0) {
        if (g_recording.load(std::memory_order_relaxed)) {
            ThreadStats().excl_hold[tls_role].Add(NowNs() - tls_write_since);
        }
        tls_write_since = 0;
    }
    return real(lock);
}
}  // extern "C"
#endif

namespace mooncake::bench {
namespace {

using test::MasterServiceTestPeer;

constexpr uint32_t kHashBlock = 16;
constexpr size_t kHashBytes = 32;
const std::string kNoneHash(2 * kHashBytes, '0');
const char* const kNsName[2] = {"kv", "st"};
const char* const kModel[2] = {"m-kv", "m-st"};

uint64_t SplitMix(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

std::atomic<uint64_t> g_content{1};  // unique content seeds

// `blocks` fresh block hashes appended to `out`.
void AppendFreshHashes(std::string& out, size_t blocks) {
    uint64_t x = g_content.fetch_add(1) * 0x632be59bd9b4e019ull;
    for (size_t b = 0; b < blocks; ++b) {
        for (size_t w = 0; w < kHashBytes / 8; ++w) {
            const uint64_t v = SplitMix(x);
            out.append(reinterpret_cast<const char*>(&v), 8);
        }
    }
}

uint32_t Granularity(int ns) {
    return ns == 0 ? FLAGS_kv_granularity : FLAGS_state_granularity;
}

struct Session {
    int ns{0};
    std::string hashes;          // raw block hashes, back to back
    std::vector<uint64_t> ends;  // turn end positions (tokens)
    std::atomic<uint32_t> committed{0};

    std::string Id(uint64_t position) const {
        std::string id = std::string(kNsName[ns]) + "/";
        AppendHex(id,
                  std::string_view(hashes).substr(
                      (position / kHashBlock - 1) * kHashBytes, kHashBytes));
        return id;
    }
};
using SessionPtr = std::shared_ptr<Session>;

struct Workload {
    // Per namespace: the group's first turn (shared prompt) and the slots.
    std::vector<std::pair<std::string, uint64_t>> group_prompt[2];
    std::vector<std::atomic<SessionPtr>> slots[2];
    explicit Workload(size_t n) {
        for (auto& s : slots) s = std::vector<std::atomic<SessionPtr>>(n);
    }
};

uint64_t TurnTokens(std::mt19937_64& rng, uint32_t g) {
    std::uniform_int_distribution<uint64_t> d(FLAGS_turn_min_tokens,
                                              FLAGS_turn_max_tokens);
    return std::max<uint64_t>(g, d(rng) / g * g);
}

SessionPtr NewSession(Workload& w, int ns, size_t slot, std::mt19937_64& rng) {
    const uint32_t g = Granularity(ns);
    auto s = std::make_shared<Session>();
    s->ns = ns;
    std::uniform_int_distribution<uint32_t> turns_d(FLAGS_min_turns,
                                                    FLAGS_max_turns);
    const uint32_t turns = std::max<uint32_t>(2, turns_d(rng));
    std::uniform_real_distribution<double> u(0, 1);
    SessionPtr from;
    if (u(rng) < FLAGS_fork_frac) {
        std::uniform_int_distribution<size_t> slot_d(0, w.slots[ns].size() - 1);
        from = w.slots[ns][slot_d(rng)].load();
    }
    if (from != nullptr && from->ends.size() >= 2) {
        std::uniform_int_distribution<size_t> turn_d(
            1, std::min<size_t>(from->ends.size() - 1, turns - 1));
        const size_t keep = turn_d(rng);
        s->ends.assign(from->ends.begin(), from->ends.begin() + keep);
        s->hashes =
            from->hashes.substr(0, s->ends.back() / kHashBlock * kHashBytes);
    } else {
        const auto& [prompt, end] =
            w.group_prompt[ns][slot % w.group_prompt[ns].size()];
        s->hashes = prompt;
        s->ends.push_back(end);
    }
    while (s->ends.size() < turns) {
        const uint64_t add = TurnTokens(rng, g);
        AppendFreshHashes(s->hashes, add / kHashBlock);
        s->ends.push_back(s->ends.back() + add);
    }
    return s;
}

struct Service {
    std::unique_ptr<MasterService> master;
    UUID client;
};

std::string KvKey(const Session& s, uint64_t position) {
    return "eng@" + s.Id(position);
}
std::string StateKey(const Session& s, uint64_t position) {
    return "eng@" + s.Id(position) + "#s";
}

struct CommitStats {
    Hist commit_ns;  // SnapshotCommitBatch call
    uint64_t nodes{0}, recovered{0}, failed{0}, put_full{0}, cycles{0};
};

// Puts `key` unless it exists. Retries while the segment is full.
bool PutKey(Service& svc, const std::string& key, CommitStats* stats,
            const std::atomic<bool>& stop) {
    ReplicateConfig config;
    config.replica_num = 1;
    for (int tries = 0; !stop.load(std::memory_order_relaxed); ++tries) {
        auto started =
            svc.master->PutStart(svc.client, key, TenantId::Default(),
                                 uint64_t{FLAGS_object_kb} * 1024, config);
        if (started) {
            return svc.master
                ->PutEnd(svc.client, key, TenantId::Default(),
                         ReplicaType::MEMORY)
                .has_value();
        }
        if (started.error() == ErrorCode::OBJECT_ALREADY_EXISTS) return true;
        if (started.error() != ErrorCode::NO_AVAILABLE_HANDLE || tries > 2000) {
            return false;
        }
        ++stats->put_full;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return false;
}

SnapshotMatchRequest MatchRequestFor(const Session& s, uint64_t top,
                                     uint64_t hint, bool touch) {
    return {.model_key = kModel[s.ns],
            .hash_algo = "sha256_cbor",
            .hash_block_size = kHashBlock,
            .none_hash = kNoneHash,
            .block_hashes = s.hashes.substr(0, top / kHashBlock * kHashBytes),
            .num_tokens = top + 1,
            .hint_position = hint,
            .touch = touch};
}

// Commits session `s`'s next turn as an engine would after its prefill:
// the node at the turn's end under the previous turn's node; if that one
// is gone, under the deepest resume point a match finds.
void CommitTurn(Service& svc, Session& s, CommitStats* stats,
                const std::atomic<bool>& stop) {
    const uint32_t t = s.committed.load();
    const uint32_t g = Granularity(s.ns);
    const uint64_t hi = s.ends[t];
    uint64_t lo = t == 0 ? 0 : s.ends[t - 1];
    for (int attempt = 0; attempt < 3; ++attempt) {
        SnapshotCommitRequest request{
            .id = s.Id(hi), .parent = lo == 0 ? "" : s.Id(lo), .position = hi};
        for (uint64_t p = lo + g; p <= hi; p += g) {
            request.keys.push_back(KvKey(s, p));
            if (s.ns == 0 && p < hi) request.aliases.push_back(s.Id(p));
        }
        if (s.ns == 1) request.state_keys.push_back(StateKey(s, hi));
        for (const auto* keys : {&request.keys, &request.state_keys}) {
            for (const auto& key : *keys) {
                if (!PutKey(svc, key, stats, stop)) {
                    ++stats->failed;
                    return;
                }
            }
        }
        const uint64_t t0 = NowNs();
        const ErrorCode rc =
            svc.master
                ->SnapshotCommitBatch({std::move(request)}, TenantId::Default())
                .front();
        stats->commit_ns.Add(NowNs() - t0);
        if (rc == ErrorCode::OK) {
            ++stats->nodes;
            stats->recovered += attempt > 0;
            s.committed.store(t + 1);
            return;
        }
        if (rc != ErrorCode::SNAPSHOT_PARENT_NOT_FOUND &&
            rc != ErrorCode::OBJECT_NOT_FOUND) {
            break;
        }
        // The parent (or a key) went meanwhile: resume where a match says.
        const auto hit = svc.master->SnapshotMatch(
            MatchRequestFor(s, hi, 0, /*touch=*/false));
        if (hit.m_tokens >= hi) {
            ++stats->nodes;
            s.committed.store(t + 1);
            return;
        }
        lo = hit.m_tokens / g * g;
    }
    ++stats->failed;
    s.committed.store(t + 1);  // move on, as an engine would
}

struct MatchStats {
    Hist latency;
    uint64_t hits{0};
    double depth{0};  // sum of m_tokens / top: the token hit rate
    // The same per namespace (0 kv_prefix, 1 state).
    Hist ns_latency[2];
    double ns_depth[2]{0, 0};

    void Merge(const MatchStats& o) {
        latency.Merge(o.latency);
        hits += o.hits;
        depth += o.depth;
        for (int ns = 0; ns < 2; ++ns) {
            ns_latency[ns].Merge(o.ns_latency[ns]);
            ns_depth[ns] += o.ns_depth[ns];
        }
    }
};

void MatchOnce(Service& svc, Workload& w, std::mt19937_64& rng, bool touch,
               MatchStats* stats) {
    std::uniform_real_distribution<double> u(0, 1);
    const int ns = u(rng) < FLAGS_kv_frac ? 0 : 1;
    std::uniform_int_distribution<size_t> slot_d(0, w.slots[ns].size() - 1);
    const SessionPtr s = w.slots[ns][slot_d(rng)].load();
    const uint32_t c =
        std::min<uint32_t>(s->committed.load(), s->ends.size() - 1);
    std::uniform_int_distribution<uint32_t> turn_d(0, c);
    const uint32_t t = turn_d(rng);
    const uint64_t top = s->ends[t];
    const uint64_t hint =
        t > 0 && u(rng) < FLAGS_hint_frac ? s->ends[t - 1] : 0;
    const auto request = MatchRequestFor(*s, top, hint, touch);
    const uint64_t t0 = NowNs();
    const auto response = svc.master->SnapshotMatch(request);
    const uint64_t elapsed = NowNs() - t0;
    stats->latency.Add(elapsed);
    stats->ns_latency[ns].Add(elapsed);
    stats->ns_depth[ns] += double(response.m_tokens) / double(top);
    CHECK_EQ(response.error, 0);
    stats->hits += response.m_tokens > 0;
    stats->depth += double(response.m_tokens) / double(top);
}

Service MakeService(uint64_t capacity) {
    auto builder = MasterServiceConfig::builder();
    builder.set_default_kv_lease_ttl(FLAGS_lease_ttl_ms)
        .set_eviction_high_watermark_ratio(FLAGS_high_watermark)
        .set_eviction_ratio(FLAGS_eviction_ratio)
        .set_client_live_ttl_sec(24 * 3600);
    Service svc{std::make_unique<MasterService>(builder.build()),
                generate_uuid()};
    Segment segment;
    segment.id = generate_uuid();
    segment.name = "bench";
    segment.base = 0x300000000ull;
    segment.size = capacity;
    segment.te_endpoint = segment.name;
    CHECK(svc.master->MountSegment(segment, svc.client).has_value());
    for (int ns = 0; ns < 2; ++ns) {
        SnapshotNamespaceSpec spec{.model_key = kModel[ns],
                                   .ns = kNsName[ns],
                                   .granularity = Granularity(ns),
                                   .hash_block_size = kHashBlock,
                                   .hash_algo = "sha256_cbor",
                                   .none_hash = kNoneHash,
                                   .resume = ns == 0 ? "kv_prefix" : "state",
                                   .key_prefixes = {"eng@"}};
        CHECK(svc.master->SnapshotRegister(spec).has_value());
    }
    g_watched.store(static_cast<pthread_rwlock_t*>(
        MasterServiceTestPeer::SnapshotMutex(*svc.master).native_handle()));
    return svc;
}

// The objects a session's turns reference, all of them.
uint64_t SessionObjects(const Session& s) {
    const uint32_t g = Granularity(s.ns);
    return s.ends.back() / g + (s.ns == 1 ? s.ends.size() : 0);
}

std::string LoadAvg() {
    std::ifstream f("/proc/loadavg");
    std::string a, b, c;
    f >> a >> b >> c;
    return a + " " + b + " " + c;
}

void PrintHistUs(const char* name, const Hist& h, double seconds) {
    printf("  %-26s n=%-9" PRIu64
           " rate=%-9.0f p50=%-8.1f p99=%-8.1f p999=%-9.1f max=%-9.1f "
           "mean=%.1f (us)\n",
           name, h.Count(), seconds > 0 ? h.Count() / seconds : 0,
           h.Quantile(0.5) / 1e3, h.Quantile(0.99) / 1e3,
           h.Quantile(0.999) / 1e3, h.Max() / 1e3, h.Mean() / 1e3);
}

void JsonHist(std::ostringstream& o, const char* name, const Hist& h) {
    o << "\"" << name << "\":{\"n\":" << h.Count()
      << ",\"p50_us\":" << h.Quantile(0.5) / 1e3
      << ",\"p99_us\":" << h.Quantile(0.99) / 1e3
      << ",\"p999_us\":" << h.Quantile(0.999) / 1e3
      << ",\"max_us\":" << h.Max() / 1e3 << ",\"sum_ms\":" << h.Sum() / 1e6
      << "},";
}

std::pair<size_t, size_t> TableSize(Service& svc) {
    std::shared_lock<std::shared_mutex> lock(
        MasterServiceTestPeer::SnapshotMutex(*svc.master));
    return MasterServiceTestPeer::SnapshotTableSize(*svc.master);
}

int RunMixed() {
    std::mt19937_64 rng(FLAGS_seed);
    Workload w(FLAGS_sessions);
    for (int ns = 0; ns < 2; ++ns) {
        const uint32_t groups = std::max<uint32_t>(1, FLAGS_prefix_groups);
        for (uint32_t i = 0; i < groups; ++i) {
            std::string prompt;
            const uint64_t end = TurnTokens(rng, Granularity(ns));
            AppendFreshHashes(prompt, end / kHashBlock);
            w.group_prompt[ns].emplace_back(std::move(prompt), end);
        }
    }
    uint64_t objects = 0;
    for (int ns = 0; ns < 2; ++ns) {
        for (size_t i = 0; i < FLAGS_sessions; ++i) {
            auto s = NewSession(w, ns, i, rng);
            objects += SessionObjects(*s);
            w.slots[ns][i].store(std::move(s));
        }
    }
    const uint64_t object_bytes = uint64_t{FLAGS_object_kb} * 1024;
    const uint64_t capacity = std::max<uint64_t>(
        64 << 20, static_cast<uint64_t>(FLAGS_capacity_ratio *
                                        double(objects * object_bytes)) >>
                      20 << 20);
    tls_role = kSetup;
    Service svc = MakeService(capacity);
    printf("mode=mixed loadavg_start=%s objects_gen1=%" PRIu64
           " capacity_mb=%" PRIu64
           " sessions=%u/ns turns=%u..%u N=%u M=%u "
           "K=%u think_us=%u/%u/%u evict_hold_us=%" PRIu64
           " state_touch=%s lock_stats=%s\n",
           LoadAvg().c_str(), objects, capacity >> 20, FLAGS_sessions,
           FLAGS_min_turns, FLAGS_max_turns, FLAGS_router_threads,
           FLAGS_engine_threads, FLAGS_commit_threads, FLAGS_router_think_us,
           FLAGS_engine_think_us, FLAGS_commit_think_us,
           static_cast<uint64_t>(FLAGS_snapshot_evict_hold_us),
           FLAGS_snapshot_state_touch.c_str(),
           SNAPSHOT_BENCH_TSAN ? "off(tsan)" : "on");

    // Committer k owns the slots i with i % K == k of both namespaces and
    // commits their turns round robin; a finished session starts over.
    const uint32_t K = std::max<uint32_t>(1, FLAGS_commit_threads);
    std::atomic<bool> stop{false};
    auto commit_loop = [&](uint32_t k, std::mt19937_64& r, auto&& stats,
                           auto&& done) {
        std::vector<std::pair<int, size_t>> owned;
        for (size_t i = k; i < FLAGS_sessions; i += K) {
            owned.emplace_back(0, i);
            owned.emplace_back(1, i);
        }
        for (size_t next = 0; !owned.empty() && !done();
             next = (next + 1) % owned.size()) {
            CommitStats* st = stats();
            const auto [ns, i] = owned[next];
            SessionPtr s = w.slots[ns][i].load();
            if (s->committed.load() >= s->ends.size()) {
                w.slots[ns][i].store(NewSession(w, ns, i, r));
                continue;
            }
            CommitTurn(svc, *s, st, stop);
            ++st->cycles;
            if (FLAGS_commit_think_us > 0) {
                std::this_thread::sleep_for(
                    std::chrono::microseconds(FLAGS_commit_think_us));
            }
        }
    };
    auto used_ratio = [&] {
        return MasterServiceTestPeer::SegmentManager(*svc.master)
            .GetMemoryUsage()
            .used_ratio();
    };
    const auto prefill_start = Clock::now();
    {
        // Prefill: each session up to init_frac of its turns, then (with
        // --prefill_to_pressure) on until eviction has to run.
        std::vector<std::thread> threads;
        for (uint32_t k = 0; k < K; ++k) {
            threads.emplace_back([&, k] {
                tls_role = kSetup;
                std::mt19937_64 r(FLAGS_seed * 7919 + k);
                std::uniform_real_distribution<double> u(0, FLAGS_init_frac);
                CommitStats unused;
                for (int ns = 0; ns < 2; ++ns) {
                    for (size_t i = k; i < FLAGS_sessions; i += K) {
                        SessionPtr s = w.slots[ns][i].load();
                        const uint32_t target =
                            static_cast<uint32_t>(u(r) * s->ends.size());
                        while (s->committed.load() < target) {
                            CommitTurn(svc, *s, &unused, stop);
                        }
                    }
                }
                if (!FLAGS_prefill_to_pressure) return;
                commit_loop(
                    k, r, [&] { return &unused; },
                    [&] {
                        return used_ratio() >= FLAGS_high_watermark ||
                               Clock::now() - prefill_start >
                                   std::chrono::seconds(300);
                    });
            });
        }
        for (auto& t : threads) t.join();
    }
    const auto [nodes0, with_state0] = TableSize(svc);
    printf(
        "after prefill (%.1f s): nodes=%zu state_nodes_with_state=%zu "
        "used_ratio=%.3f\n",
        std::chrono::duration<double>(Clock::now() - prefill_start).count(),
        nodes0, with_state0, used_ratio());

    std::vector<std::unique_ptr<MatchStats>> router_stats, engine_stats;
    std::vector<std::unique_ptr<CommitStats>> commit_stats;
    std::atomic<bool> measuring{false};
    std::vector<std::thread> threads;
    auto matcher = [&](bool touch, MatchStats* stats, uint64_t seed) {
        tls_role = touch ? kEngine : kRouter;
        std::mt19937_64 r(seed);
        MatchStats warm;
        while (!stop.load(std::memory_order_relaxed)) {
            MatchOnce(
                svc, w, r, touch,
                measuring.load(std::memory_order_relaxed) ? stats : &warm);
            const uint32_t think =
                touch ? FLAGS_engine_think_us : FLAGS_router_think_us;
            if (think > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(think));
            }
        }
    };
    for (uint32_t i = 0; i < FLAGS_router_threads; ++i) {
        router_stats.push_back(std::make_unique<MatchStats>());
        threads.emplace_back(matcher, false, router_stats.back().get(),
                             FLAGS_seed * 1000003 + i);
    }
    for (uint32_t i = 0; i < FLAGS_engine_threads; ++i) {
        engine_stats.push_back(std::make_unique<MatchStats>());
        threads.emplace_back(matcher, true, engine_stats.back().get(),
                             FLAGS_seed * 2000003 + i);
    }
    for (uint32_t k = 0; k < FLAGS_commit_threads; ++k) {
        commit_stats.push_back(std::make_unique<CommitStats>());
        threads.emplace_back([&, k, stats = commit_stats.back().get()] {
            tls_role = kCommit;
            std::mt19937_64 r(FLAGS_seed * 3000017 + k);
            CommitStats warm;
            commit_loop(
                k, r,
                [&] {
                    return measuring.load(std::memory_order_relaxed) ? stats
                                                                     : &warm;
                },
                [&] { return stop.load(std::memory_order_relaxed); });
        });
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(FLAGS_warmup_s));
    ResetLockStats();
    const auto [nodes1, with_state1] = TableSize(svc);
    measuring = true;
    g_recording = true;
    const auto start = Clock::now();
    std::this_thread::sleep_for(
        std::chrono::duration<double>(FLAGS_duration_s));
    g_recording = false;
    measuring = false;
    const double seconds =
        std::chrono::duration<double>(Clock::now() - start).count();
    stop = true;
    for (auto& t : threads) t.join();
    const auto [nodes2, with_state2] = TableSize(svc);

    MatchStats router, engine;
    for (auto* group : {&router_stats, &engine_stats}) {
        for (const auto& s : *group) {
            (group == &router_stats ? router : engine).Merge(*s);
        }
    }
    CommitStats commit;
    for (const auto& s : commit_stats) {
        commit.commit_ns.Merge(s->commit_ns);
        commit.nodes += s->nodes;
        commit.recovered += s->recovered;
        commit.failed += s->failed;
        commit.put_full += s->put_full;
        commit.cycles += s->cycles;
    }
    const LockStats locks = CollectLockStats();
    printf(
        "measured %.2f s, loadavg_end=%s, nodes %zu -> %zu, used_ratio=%.3f\n",
        seconds, LoadAvg().c_str(), nodes1, nodes2, used_ratio());
    printf("matches:\n");
    auto ratio = [](double a, uint64_t b) { return b == 0 ? 0.0 : a / b; };
    for (const auto* m : {&router, &engine}) {
        const char* kind = m == &router ? "router" : "engine";
        PrintHistUs((std::string(kind) +
                     (m == &router ? " (touch=false)" : " (touch=true)"))
                        .c_str(),
                    m->latency, seconds);
        for (int ns = 0; ns < 2; ++ns) {
            PrintHistUs((std::string("  ") + kind + " " + kNsName[ns]).c_str(),
                        m->ns_latency[ns], seconds);
        }
    }
    printf(
        "  any hit router=%.3f engine=%.3f; token hit (m/top) router=%.3f "
        "(kv %.3f, st %.3f) engine=%.3f (kv %.3f, st %.3f)\n",
        ratio(router.hits, router.latency.Count()),
        ratio(engine.hits, engine.latency.Count()),
        ratio(router.depth, router.latency.Count()),
        ratio(router.ns_depth[0], router.ns_latency[0].Count()),
        ratio(router.ns_depth[1], router.ns_latency[1].Count()),
        ratio(engine.depth, engine.latency.Count()),
        ratio(engine.ns_depth[0], engine.ns_latency[0].Count()),
        ratio(engine.ns_depth[1], engine.ns_latency[1].Count()));
    printf("commits: nodes=%" PRIu64 " (%.0f/s) recovered=%" PRIu64
           " failed=%" PRIu64 " put_full_retries=%" PRIu64 "\n",
           commit.nodes, commit.nodes / seconds, commit.recovered,
           commit.failed, commit.put_full);
    PrintHistUs("commit call", commit.commit_ns, seconds);
    printf("snapshot_mutex_ (exclusive wait / hold, shared wait):\n");
    for (int r = 0; r < kRoles; ++r) {
        if (locks.excl_wait[r].Count() + locks.shared_wait[r].Count() == 0) {
            continue;
        }
        std::string n = std::string(kRoleNames[r]);
        PrintHistUs((n + " excl wait").c_str(), locks.excl_wait[r], seconds);
        PrintHistUs((n + " excl hold").c_str(), locks.excl_hold[r], seconds);
        if (locks.shared_wait[r].Count() > 0) {
            PrintHistUs((n + " shared wait").c_str(), locks.shared_wait[r],
                        seconds);
        }
    }
    Hist excl_hold_all;
    for (int r = 0; r < kRoles; ++r) excl_hold_all.Merge(locks.excl_hold[r]);
    printf("  exclusive held %.1f%% of the time\n",
           100.0 * excl_hold_all.Sum() / 1e9 / seconds);

    std::ostringstream o;
    o << "RESULT {\"seconds\":" << seconds << ",\"loadavg_end\":\"" << LoadAvg()
      << "\",";
    JsonHist(o, "router", router.latency);
    JsonHist(o, "engine", engine.latency);
    for (int ns = 0; ns < 2; ++ns) {
        JsonHist(o, (std::string("router_") + kNsName[ns]).c_str(),
                 router.ns_latency[ns]);
        JsonHist(o, (std::string("engine_") + kNsName[ns]).c_str(),
                 engine.ns_latency[ns]);
    }
    JsonHist(o, "commit", commit.commit_ns);
    o << "\"router_hit\":" << ratio(router.hits, router.latency.Count())
      << ",\"engine_hit\":" << ratio(engine.hits, engine.latency.Count())
      << ",\"router_token_hit\":" << ratio(router.depth, router.latency.Count())
      << ",\"engine_token_hit\":" << ratio(engine.depth, engine.latency.Count())
      << ",\"commit_nodes_per_s\":" << commit.nodes / seconds
      << ",\"commit_failed\":" << commit.failed << ",";
    for (int r = 0; r < kRoles; ++r) {
        const std::string n = kRoleNames[r];
        JsonHist(o, (n + "_excl_wait").c_str(), locks.excl_wait[r]);
        JsonHist(o, (n + "_excl_hold").c_str(), locks.excl_hold[r]);
        JsonHist(o, (n + "_shared_wait").c_str(), locks.shared_wait[r]);
    }
    o << "\"excl_held_frac\":" << excl_hold_all.Sum() / 1e9 / seconds << "}";
    printf("%s\n", o.str().c_str());
    fflush(stdout);
    // Leave without tearing the master down: its threads may be mid-round.
    _exit(0);
}

std::vector<uint32_t> ReaderCounts() {
    std::vector<uint32_t> counts;
    std::stringstream ss(FLAGS_reader_counts);
    for (std::string item; std::getline(ss, item, ',');) {
        counts.push_back(static_cast<uint32_t>(std::stoul(item)));
    }
    return counts;
}

void SpinNs(uint64_t ns) {
    const uint64_t until = NowNs() + ns;
    while (NowNs() < until) {
    }
}

// Writers against R readers: a writer's wait per acquisition.
template <typename Read, typename Write>
void Sweep(const char* label, Read read, Write write) {
    for (const uint32_t readers : ReaderCounts()) {
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> reads{0};
        std::vector<Hist> waits(FLAGS_starve_writers);
        std::vector<std::thread> threads;
        for (uint32_t i = 0; i < readers; ++i) {
            threads.emplace_back([&, i] {
                tls_role = kRouter;
                std::mt19937_64 r(FLAGS_seed * 7 + i);
                uint64_t n = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    read(r);
                    ++n;
                }
                reads += n;
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const auto start = Clock::now();
        for (uint32_t i = 0; i < FLAGS_starve_writers; ++i) {
            threads.emplace_back([&, i] {
                tls_role = kCommit;
                std::mt19937_64 r(FLAGS_seed * 11 + i);
                const auto until =
                    start + std::chrono::duration<double>(FLAGS_starve_s);
                while (Clock::now() < until) {
                    const uint64_t t0 = NowNs();
                    write(r);
                    waits[i].Add(NowNs() - t0);
                    std::this_thread::sleep_for(
                        std::chrono::microseconds(FLAGS_writer_period_us));
                }
            });
        }
        // Readers stop at the window's end, so a starved writer gets in
        // then and its wait shows how long it was locked out.
        std::this_thread::sleep_until(
            start + std::chrono::duration<double>(FLAGS_starve_s));
        stop = true;
        const double seconds =
            std::chrono::duration<double>(Clock::now() - start).count();
        for (auto& t : threads) t.join();
        Hist all;
        for (const auto& h : waits) all.Merge(h);
        // Writes an unhindered writer completes (sleep overshoot ~60 us).
        const double ideal = FLAGS_starve_writers * FLAGS_starve_s /
                             (FLAGS_writer_period_us * 1e-6 + 60e-6);
        printf("%-28s readers=%-3u loadavg=%s reads/s=%-10.0f writes=%-6" PRIu64
               " (unhindered ~%.0f) write p50=%-9.1f p99=%-9.1f max=%-10.1f "
               "mean=%.1f (us)\n",
               label, readers, LoadAvg().c_str(), reads / seconds, all.Count(),
               ideal, all.Quantile(0.5) / 1e3, all.Quantile(0.99) / 1e3,
               all.Max() / 1e3, all.Mean() / 1e3);
        printf(
            "RESULT {\"label\":\"%s\",\"readers\":%u,\"reads_per_s\":%.0f,"
            "\"writes\":%" PRIu64
            ",\"write_p50_us\":%.1f,\"write_p99_us\":%.1f,"
            "\"write_max_us\":%.1f,\"write_mean_us\":%.1f}\n",
            label, readers, reads / seconds, all.Count(),
            all.Quantile(0.5) / 1e3, all.Quantile(0.99) / 1e3, all.Max() / 1e3,
            all.Mean() / 1e3);
        fflush(stdout);
    }
}

int RunStarve() {
    // A tree without memory pressure; readers are router matches.
    FLAGS_capacity_ratio = std::max(FLAGS_capacity_ratio, 4.0);
    std::mt19937_64 rng(FLAGS_seed);
    Workload w(FLAGS_sessions);
    for (int ns = 0; ns < 2; ++ns) {
        for (uint32_t i = 0; i < std::max<uint32_t>(1, FLAGS_prefix_groups);
             ++i) {
            std::string prompt;
            const uint64_t end = TurnTokens(rng, Granularity(ns));
            AppendFreshHashes(prompt, end / kHashBlock);
            w.group_prompt[ns].emplace_back(std::move(prompt), end);
        }
    }
    uint64_t objects = 0;
    for (int ns = 0; ns < 2; ++ns) {
        for (size_t i = 0; i < FLAGS_sessions; ++i) {
            auto s = NewSession(w, ns, i, rng);
            objects += SessionObjects(*s);
            w.slots[ns][i].store(std::move(s));
        }
    }
    tls_role = kSetup;
    Service svc = MakeService(static_cast<uint64_t>(
        FLAGS_capacity_ratio * double(objects) * FLAGS_object_kb * 1024));
    std::atomic<bool> stop{false};
    CommitStats unused;
    std::vector<SessionPtr> committed;
    for (int ns = 0; ns < 2; ++ns) {
        for (size_t i = 0; i < FLAGS_sessions; ++i) {
            SessionPtr s = w.slots[ns][i].load();
            const uint32_t target = std::max<uint32_t>(
                1, static_cast<uint32_t>(FLAGS_init_frac * s->ends.size()));
            while (s->committed.load() < target) {
                CommitTurn(svc, *s, &unused, stop);
            }
            committed.push_back(s);
        }
    }
    printf("mode=starve writer=%s nodes=%zu loadavg=%s lock_stats=%s\n",
           FLAGS_starve_writer.c_str(), TableSize(svc).first, LoadAvg().c_str(),
           SNAPSHOT_BENCH_TSAN ? "off(tsan)" : "on");
    const bool engine_writer = FLAGS_starve_writer == "engine";
    auto pick = [&](std::mt19937_64& r) -> const Session& {
        std::uniform_int_distribution<size_t> d(0, committed.size() - 1);
        return *committed[d(r)];
    };
    Sweep(
        engine_writer ? "starve engine-writer" : "starve commit-writer",
        [&](std::mt19937_64& r) {
            thread_local MatchStats unused_stats;
            MatchOnce(svc, w, r, false, &unused_stats);
        },
        [&](std::mt19937_64& r) {
            const Session& s = pick(r);
            const uint64_t end = s.ends[0];
            if (engine_writer) {
                svc.master->SnapshotMatch(MatchRequestFor(s, end, 0, true));
            } else {
                // Re-commit of an existing node with state: a touch under
                // the exclusive lock.
                SnapshotCommitRequest request{.id = s.Id(end), .position = end};
                svc.master->SnapshotCommitBatch({std::move(request)},
                                                TenantId::Default());
            }
        });
    _exit(0);
}

int RunRwlock() {
    pthread_rwlockattr_t attr;
    pthread_rwlockattr_init(&attr);
    int kind = -1;
    pthread_rwlockattr_getkind_np(&attr, &kind);
    std::shared_mutex probe;
    const int std_kind =
        static_cast<pthread_rwlock_t*>(probe.native_handle())->__data.__flags;
    printf(
        "mode=rwlock glibc default attr kind=%d, std::shared_mutex "
        "rwlock __flags=%d (PREFER_READER_NP=%d PREFER_WRITER_NP=%d "
        "PREFER_WRITER_NONRECURSIVE_NP=%d)\n",
        kind, std_kind, PTHREAD_RWLOCK_PREFER_READER_NP,
        PTHREAD_RWLOCK_PREFER_WRITER_NP,
        PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
    auto read_hold = [] { SpinNs(FLAGS_reader_hold_ns); };
    {
        std::shared_mutex m;
        Sweep(
            "std::shared_mutex",
            [&](std::mt19937_64&) {
                {
                    std::shared_lock<std::shared_mutex> lock(m);
                    read_hold();
                }
                SpinNs(FLAGS_reader_gap_ns);
            },
            [&](std::mt19937_64&) {
                std::unique_lock<std::shared_mutex> l(m);
            });
    }
    for (const int k : {PTHREAD_RWLOCK_PREFER_READER_NP,
                        PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP}) {
        pthread_rwlockattr_t a;
        pthread_rwlockattr_init(&a);
        pthread_rwlockattr_setkind_np(&a, k);
        pthread_rwlock_t lock;
        pthread_rwlock_init(&lock, &a);
        Sweep(
            k == PTHREAD_RWLOCK_PREFER_READER_NP
                ? "pthread PREFER_READER"
                : "pthread PREFER_WRITER_NONREC",
            [&](std::mt19937_64&) {
                pthread_rwlock_rdlock(&lock);
                read_hold();
                pthread_rwlock_unlock(&lock);
                SpinNs(FLAGS_reader_gap_ns);
            },
            [&](std::mt19937_64&) {
                pthread_rwlock_wrlock(&lock);
                pthread_rwlock_unlock(&lock);
            });
        pthread_rwlock_destroy(&lock);
    }
    return 0;
}

// --mode=hitsim: a trace-driven, single-threaded simulation of a `state`
// namespace's hit rate under each touch rule, on SnapshotTable alone.
// --sim_conversations slots each run conversations back to back; a turn
// matches its prompt (the deepest node with state among the earlier turns'
// ends, and the system prompt's end with --sim_junction), then commits a node
// with state at its prompt end under the deepest node left on its path.
// --sim_fork_frac of the new conversations branch off a recent conversation
// after one of its turns. The pool evicts LRU victims while its bytes exceed
// --sim_capacity_gb. Every rule replays the same trace.
struct SimConversation {
    std::vector<uint64_t> blocks;  // block contents
    std::vector<uint32_t> ends;    // turn ends, in blocks
    std::vector<double> times;     // turn arrivals
    uint32_t first_turn{0};        // earlier turns are its source's
    uint32_t group{0};
};

struct SimTrace {
    std::vector<SimConversation> conversations;
    // (conversation, turn, commit): a turn's match, then its commit.
    std::vector<std::tuple<uint32_t, uint32_t, bool>> events;
    std::vector<std::vector<uint64_t>> system_prompts;
};

SimTrace MakeSimTrace() {
    std::mt19937_64 rng(FLAGS_seed);
    std::uniform_real_distribution<double> u(0, 1);
    auto gap = [&] {
        const double mean = u(rng) < FLAGS_sim_long_gap_frac
                                ? FLAGS_sim_long_gap_s
                                : FLAGS_sim_gap_s;
        return FLAGS_sim_commit_delay_s +
               std::exponential_distribution<double>(1 / mean)(rng);
    };
    auto between = [&](uint32_t lo, uint32_t hi) {
        return std::uniform_int_distribution<uint32_t>(lo,
                                                       std::max(lo, hi))(rng);
    };
    uint64_t next_block = 1;
    SimTrace trace;
    for (uint32_t g = 0; g < std::max<uint32_t>(1, FLAGS_sim_groups); ++g) {
        std::vector<uint64_t> prompt;
        for (uint32_t b = 0; b < FLAGS_sim_system_blocks; ++b) {
            prompt.push_back(next_block++);
        }
        trace.system_prompts.push_back(std::move(prompt));
    }
    const double end = FLAGS_sim_hours * 3600;
    std::vector<std::tuple<double, uint32_t, uint32_t, bool>> events;
    // (start, slot): the slots' next conversations, earliest first, so a
    // branch sees every conversation started before it.
    std::priority_queue<std::pair<double, uint32_t>,
                        std::vector<std::pair<double, uint32_t>>,
                        std::greater<>>
        starts;
    for (uint32_t slot = 0; slot < FLAGS_sim_conversations; ++slot) {
        starts.emplace(u(rng) * FLAGS_sim_gap_s, slot);
    }
    while (!starts.empty()) {
        auto [t, slot] = starts.top();
        starts.pop();
        if (t >= end) continue;
        SimConversation c;
        // A branch: after a turn that a conversation started in the
        // window has already committed.
        std::vector<std::pair<uint32_t, uint32_t>> sources;
        if (u(rng) < FLAGS_sim_fork_frac) {
            for (uint32_t i = 0; i < trace.conversations.size(); ++i) {
                const auto& s = trace.conversations[i];
                if (s.times.front() < t - FLAGS_sim_fork_window_s) continue;
                for (uint32_t k = 0; k < s.times.size(); ++k) {
                    if (s.times[k] + FLAGS_sim_commit_delay_s < t) {
                        sources.emplace_back(i, k);
                    }
                }
            }
        }
        if (!sources.empty()) {
            const auto [i, k] = sources[std::uniform_int_distribution<size_t>(
                0, sources.size() - 1)(rng)];
            const auto& s = trace.conversations[i];
            c.blocks.assign(s.blocks.begin(), s.blocks.begin() + s.ends[k]);
            c.ends.assign(s.ends.begin(), s.ends.begin() + k + 1);
            c.times.assign(s.times.begin(), s.times.begin() + k + 1);
            c.first_turn = k + 1;
            c.group = s.group;
        } else {
            c.group = between(0, trace.system_prompts.size() - 1);
            c.blocks = trace.system_prompts[c.group];
            for (uint32_t b = between(1, FLAGS_sim_first_blocks_max); b > 0;
                 --b) {
                c.blocks.push_back(next_block++);
            }
            c.ends.push_back(c.blocks.size());
            c.times.push_back(t);
        }
        for (uint32_t turns = between(FLAGS_sim_min_turns, FLAGS_sim_max_turns);
             c.ends.size() < c.first_turn + turns;) {
            if (c.ends.size() > c.first_turn) t += gap();
            for (uint32_t b = between(1, FLAGS_sim_turn_blocks_max); b > 0;
                 --b) {
                c.blocks.push_back(next_block++);
            }
            c.ends.push_back(c.blocks.size());
            c.times.push_back(t);
        }
        const uint32_t id = trace.conversations.size();
        for (uint32_t k = c.first_turn; k < c.ends.size(); ++k) {
            events.emplace_back(c.times[k], id, k, false);
            events.emplace_back(c.times[k] + FLAGS_sim_commit_delay_s, id, k,
                                true);
        }
        trace.conversations.push_back(std::move(c));
        starts.emplace(t + gap(), slot);
    }
    std::sort(events.begin(), events.end());
    for (const auto& [time, c, k, commit] : events) {
        trace.events.emplace_back(c, k, commit);
    }
    return trace;
}

// Touch rules at the two sites: an engine match's hit and a commit.
enum class SimTouch { kChain, kDeferred, kNode };

struct SimResult {
    // Per kind of match (0 follow-up turn, 1 branch's first turn, 2 new
    // conversation's first turn): matches, hit, best possible hit (the
    // deepest position ever committed on the path), prompt; full and zero
    // hits among matches with something to hit.
    struct Kind {
        uint64_t n{0}, full{0}, zero{0}, reusable{0};
        double m{0}, best{0}, top{0};
    } kind[3];
    // Follow-ups by the time since the conversation's previous turn.
    static constexpr double kAgeEdges[] = {30, 60, 120, 300, 1e18};
    Kind age[5];
    // Time averages over samples.
    double samples{0}, nodes{0}, leaf_state_gb{0}, superseded_state_gb{0},
        fork_state_gb{0}, kv_gb{0}, resident{0}, in_flight{0};
    std::vector<std::string> victims;
};

SimResult RunSim(const SimTrace& trace, SimTouch match_touch,
                 SimTouch commit_touch) {
    SnapshotTable table(0, match_touch == SimTouch::kDeferred ? 4096 : 0);
    CHECK(table
              .Register({.model_key = "m",
                         .ns = "st",
                         .granularity = 1,
                         .hash_block_size = 1,
                         .hash_algo = "sha256_cbor",
                         .none_hash = "00",
                         .resume = "state"})
              .has_value());
    const uint64_t kMb = 1 << 20;
    const auto kv_bytes = static_cast<uint64_t>(FLAGS_sim_kv_mb * kMb);
    const auto state_bytes = static_cast<uint64_t>(FLAGS_sim_state_mb * kMb);
    const auto capacity =
        static_cast<uint64_t>(FLAGS_sim_capacity_gb * 1024 * double(kMb));
    std::unordered_map<std::string, uint64_t> bytes;  // referenced keys
    uint64_t used = 0;
    SimResult r;
    auto id_at = [](const SimConversation& c, uint32_t position) {
        return "st/" + std::to_string(c.blocks[position - 1]);
    };
    auto touch = [&](const std::string& id, SimTouch rule) {
        if (rule == SimTouch::kNode) {
            table.TouchNode(id);
        } else if (rule == SimTouch::kChain || !table.TouchDeferred(id)) {
            table.Touch(id);
        }
    };
    auto release = [&](const SnapshotTable::Effects& effects) {
        for (const auto& [tenant, key] : effects.released) {
            used -= bytes.at(key);
            bytes.erase(key);
        }
    };
    // Commits `id` at `position` with state under the deepest node of
    // `path` left.
    auto commit = [&](const SimConversation& c, uint32_t position,
                      const std::vector<uint32_t>& path) {
        const std::string id = id_at(c, position);
        if (const auto* node = table.Find(id)) {
            if (!node->has_state) {
                bytes["s" + id] = state_bytes;
                used += state_bytes;
                table.AttachState(id, {"s" + id});
            }
            touch(id, commit_touch);
            return;
        }
        uint32_t parent = 0;
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            if (*it < position && table.Find(id_at(c, *it)) != nullptr) {
                parent = *it;
                break;
            }
        }
        bytes["k" + id] = (position - parent) * kv_bytes;
        bytes["s" + id] = state_bytes;
        used += (position - parent) * kv_bytes + state_bytes;
        table.Insert({.id = id,
                      .parent = parent == 0 ? "" : id_at(c, parent),
                      .keys = {"k" + id},
                      .state_keys = {"s" + id},
                      .position = position},
                     TenantId::Default());
        touch(id, commit_touch);
        while (used > capacity) {
            const std::string* victim = table.LruVictim(0);
            if (victim == nullptr) break;
            r.victims.push_back(*victim);
            SnapshotTable::Effects effects;
            table.EvictState(r.victims.back(), &effects);
            while (table.FreeSome(64, &effects)) {
            }
            release(effects);
        }
    };
    // The turn each conversation has sent last, for residency.
    std::vector<int64_t> sent(trace.conversations.size(), -1);
    std::vector<uint32_t> in_flight;
    auto sample = [&] {
        const auto image = table.Export();
        std::unordered_map<std::string, uint32_t> children;
        for (const auto& n : image.nodes) {
            if (!n.parent.empty()) ++children[n.parent];
        }
        const double gb = 1024.0 * kMb;
        for (const auto& n : image.nodes) {
            r.kv_gb +=
                bytes.count(n.keys.front()) ? bytes[n.keys.front()] / gb : 0;
            if (!n.has_state) continue;
            const uint32_t k = children.count(n.id) ? children[n.id] : 0;
            (k == 0   ? r.leaf_state_gb
             : k == 1 ? r.superseded_state_gb
                      : r.fork_state_gb) += state_bytes / gb;
        }
        r.nodes += image.nodes.size();
        std::erase_if(in_flight, [&](uint32_t i) {
            return sent[i] + 1 >= int64_t(trace.conversations[i].ends.size());
        });
        for (uint32_t i : in_flight) {
            const auto& c = trace.conversations[i];
            const auto* node = table.Find(id_at(c, c.ends[sent[i]]));
            r.resident += node != nullptr && node->has_state;
        }
        r.in_flight += in_flight.size();
        ++r.samples;
    };
    size_t event = 0;
    std::vector<uint32_t> hit(trace.conversations.size());  // pending commit
    for (const auto& [ci, turn, is_commit] : trace.events) {
        const SimConversation& c = trace.conversations[ci];
        std::vector<uint32_t> path;  // earlier commit points, shallow first
        const uint32_t system = trace.system_prompts[c.group].size();
        if (FLAGS_sim_junction) path.push_back(system);
        for (uint32_t k = 0; k < turn; ++k) path.push_back(c.ends[k]);
        if (is_commit) {
            // The engine computed the rest and commits the save points it
            // passed (the system prompt's end) and the prompt's end.
            if (FLAGS_sim_junction && hit[ci] < system) {
                commit(c, system, {});
            }
            commit(c, c.ends[turn], path);
            if (++event % 500 == 0) sample();
            continue;
        }
        uint32_t m = 0;
        for (auto it = path.rbegin(); it != path.rend() && m == 0; ++it) {
            const auto* node = table.Find(id_at(c, *it));
            if (node != nullptr && node->has_state) m = *it;
        }
        if (m > 0) touch(id_at(c, m), match_touch);
        const uint32_t best = path.empty() ? 0 : path.back();
        const int kind = turn > c.first_turn ? 0 : c.first_turn > 0 ? 1 : 2;
        auto count = [&](SimResult::Kind& s) {
            ++s.n;
            s.m += m;
            s.best += best;
            s.top += c.ends[turn];
            if (best > 0) {
                ++s.reusable;
                s.full += m == best;
                s.zero += m == 0;
            }
        };
        count(r.kind[kind]);
        if (kind == 0) {
            const double age = c.times[turn] - c.times[turn - 1];
            int b = 0;
            while (age >= SimResult::kAgeEdges[b]) ++b;
            count(r.age[b]);
        }
        hit[ci] = m;
        if (sent[ci] < 0 && turn == c.first_turn) in_flight.push_back(ci);
        sent[ci] = turn;
        if (++event % 500 == 0) sample();
    }
    return r;
}

int RunHitSim() {
    const SimTrace trace = MakeSimTrace();
    uint64_t turns = 0, branches = 0;
    for (const auto& c : trace.conversations) {
        turns += c.ends.size() - c.first_turn;
        branches += c.first_turn > 0;
    }
    printf("mode=hitsim conversations=%zu (branches %" PRIu64 ") turns=%" PRIu64
           " slots=%u hours=%.1f groups=%u junction=%d fork_frac=%.2f "
           "gap_s=%.0f long_gap=%.2fx%.0fs kv_mb/block=%.1f state_mb=%.1f "
           "capacity_gb=%.0f\n",
           trace.conversations.size(), branches, turns, FLAGS_sim_conversations,
           FLAGS_sim_hours, FLAGS_sim_groups, FLAGS_sim_junction ? 1 : 0,
           FLAGS_sim_fork_frac, FLAGS_sim_gap_s, FLAGS_sim_long_gap_frac,
           FLAGS_sim_long_gap_s, FLAGS_sim_kv_mb, FLAGS_sim_state_mb,
           FLAGS_sim_capacity_gb);
    const std::vector<std::tuple<const char*, SimTouch, SimTouch>> rules = {
        {"chain", SimTouch::kChain, SimTouch::kChain},
        {"deferred", SimTouch::kDeferred, SimTouch::kChain},
        {"node", SimTouch::kNode, SimTouch::kNode},
        {"node@match", SimTouch::kNode, SimTouch::kChain},
        {"node@commit", SimTouch::kChain, SimTouch::kNode},
    };
    std::vector<SimResult> results;
    auto pct = [](double a, double b) { return b > 0 ? 100 * a / b : 0.0; };
    printf(
        "%-12s %7s %7s | %6s %6s %6s | %6s %6s | %6s %6s | %6s %6s %6s %6s "
        "| %9s %5s | %8s\n",
        "rule", "hit%", "reuse%", "fu_hit", "full%", "zero%", "br_hit", "full%",
        "new", "full%", "leafGB", "supGB", "forkGB", "kvGB", "resident",
        "nodes", "victims");
    for (const auto& [name, match_touch, commit_touch] : rules) {
        results.push_back(RunSim(trace, match_touch, commit_touch));
        const SimResult& r = results.back();
        double m = 0, best = 0, top = 0;
        for (const auto& k : r.kind) {
            m += k.m;
            best += k.best;
            top += k.top;
        }
        const double s = std::max(1.0, r.samples);
        printf(
            "%-12s %7.2f %7.2f | %6.2f %6.2f %6.2f | %6.2f %6.2f | %6.2f "
            "%6.2f | %6.1f %6.1f %6.1f %6.1f | %4.0f/%-4.0f %5.0f | %8zu\n",
            name, pct(m, top), pct(m, best), pct(r.kind[0].m, r.kind[0].best),
            pct(r.kind[0].full, r.kind[0].reusable),
            pct(r.kind[0].zero, r.kind[0].reusable),
            pct(r.kind[1].m, r.kind[1].best),
            pct(r.kind[1].full, r.kind[1].reusable),
            pct(r.kind[2].m, r.kind[2].best),
            pct(r.kind[2].full, r.kind[2].reusable), r.leaf_state_gb / s,
            r.superseded_state_gb / s, r.fork_state_gb / s, r.kv_gb / s,
            r.resident / s, r.in_flight / s, r.nodes / s, r.victims.size());
        printf("RESULT {\"rule\":\"%s\",\"hit\":%.5f,\"reuse\":%.5f", name,
               m / std::max(1.0, top), m / std::max(1.0, best));
        const char* kinds[] = {"followup", "branch", "new"};
        for (int k = 0; k < 3; ++k) {
            const auto& x = r.kind[k];
            printf(",\"%s\":{\"n\":%" PRIu64
                   ",\"reuse\":%.5f,\"full\":%.5f,"
                   "\"zero\":%.5f}",
                   kinds[k], x.n, x.m / std::max(1.0, x.best),
                   double(x.full) / std::max<uint64_t>(1, x.reusable),
                   double(x.zero) / std::max<uint64_t>(1, x.reusable));
        }
        printf(",\"age_zero\":[");
        for (int b = 0; b < 5; ++b) {
            printf("%s%.5f", b ? "," : "",
                   double(r.age[b].zero) /
                       std::max<uint64_t>(1, r.age[b].reusable));
        }
        printf(
            "],\"leaf_state_gb\":%.2f,\"superseded_state_gb\":%.2f,"
            "\"fork_state_gb\":%.2f,\"kv_gb\":%.2f,\"resident\":%.5f,"
            "\"nodes\":%.1f,\"victims\":%zu}\n",
            r.leaf_state_gb / s, r.superseded_state_gb / s, r.fork_state_gb / s,
            r.kv_gb / s, r.resident / std::max(1.0, r.in_flight), r.nodes / s,
            r.victims.size());
    }
    printf(
        "follow-up zero-hit %% by time since the previous turn (<30 s, "
        "30-60, 60-120, 120-300, >=300 s):\n");
    for (size_t i = 0; i < rules.size(); ++i) {
        printf("  %-12s", std::get<0>(rules[i]));
        for (const auto& a : results[i].age) {
            printf(" %6.2f (n=%" PRIu64 ")", pct(a.zero, a.reusable),
                   a.reusable);
        }
        printf("\n");
    }
    const bool same = results[0].victims == results[1].victims;
    printf("deferred victims == chain victims: %s (%zu victims)\n",
           same ? "yes" : "NO", results[0].victims.size());
    fflush(stdout);
    return same ? 0 : 1;
}

}  // namespace
}  // namespace mooncake::bench

int main(int argc, char** argv) {
    FLAGS_logtostderr = true;
    FLAGS_minloglevel = 1;  // the eviction rounds log at INFO
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    google::InitGoogleLogging(argv[0]);
    if (FLAGS_mode == "mixed") return mooncake::bench::RunMixed();
    if (FLAGS_mode == "starve") return mooncake::bench::RunStarve();
    if (FLAGS_mode == "rwlock") return mooncake::bench::RunRwlock();
    if (FLAGS_mode == "hitsim") return mooncake::bench::RunHitSim();
    LOG(ERROR) << "unknown --mode=" << FLAGS_mode;
    return 1;
}
