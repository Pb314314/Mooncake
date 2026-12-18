#include "eviction/coordinator.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <vector>

namespace mooncake {
namespace eviction {
namespace {

using std::chrono::milliseconds;
using std::chrono::steady_clock;

int64_t ElapsedMs(steady_clock::time_point since) {
    return std::chrono::duration_cast<milliseconds>(steady_clock::now() - since)
        .count();
}

template <typename Fn>
int64_t MeasureWakeLatencyMs(EvictionCoordinator& coordinator, Fn&& notify) {
    std::atomic<bool> waiting{false};
    steady_clock::time_point wake_time;

    std::thread worker([&] {
        waiting.store(true, std::memory_order_release);
        coordinator.WaitForNextCycle(/*keep_draining_memory=*/false);
        wake_time = steady_clock::now();
    });
    while (!waiting.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    std::this_thread::sleep_for(milliseconds(10));
    const auto notify_time = steady_clock::now();
    notify();
    worker.join();
    return std::chrono::duration_cast<milliseconds>(wake_time - notify_time)
        .count();
}

TEST(EvictionCoordinatorTest, EventDrivenMemoryWakeupIsImmediate) {
    EvictionCoordinator coordinator({.idle_sleep = milliseconds(200),
                                     .no_progress_backoff = milliseconds(50)});
    const int64_t wake_ms = MeasureWakeLatencyMs(
        coordinator, [&] { coordinator.NotifyMemoryHighWatermark(); });
    EXPECT_GE(wake_ms, 0);
    EXPECT_LT(wake_ms, 50);
}

TEST(EvictionCoordinatorTest, ContinuousDrainSkipsIdleSleep) {
    EvictionCoordinator coordinator({.idle_sleep = milliseconds(200),
                                     .no_progress_backoff = milliseconds(50)});
    const auto start = steady_clock::now();
    for (int i = 0; i < 10; ++i) {
        coordinator.WaitForNextCycle(/*keep_draining_memory=*/true);
    }
    EXPECT_LT(ElapsedMs(start), 50);
}

TEST(EvictionCoordinatorTest, MemoryBackoffSuppressesWakeupUntilExpiry) {
    EvictionCoordinator coordinator({.idle_sleep = milliseconds(200),
                                     .no_progress_backoff = milliseconds(25)});
    const auto start = steady_clock::now();
    coordinator.RecordMemoryRound(/*freed_memory=*/false);
    ASSERT_TRUE(coordinator.IsInMemoryNoProgressBackoff());

    // Pressure notifications during backoff must not wake early, and
    // WaitForNextCycle clamps sleep to backoff duration (25ms < 200ms).
    coordinator.NotifyMemoryHighWatermark();
    coordinator.NotifyMemoryAllocFailure();
    coordinator.WaitForNextCycle(/*keep_draining_memory=*/false);
    const int64_t slept_ms = ElapsedMs(start);
    EXPECT_GE(slept_ms, 20);
    EXPECT_LT(slept_ms, 100);
    EXPECT_FALSE(coordinator.IsInMemoryNoProgressBackoff());
}

TEST(EvictionCoordinatorTest,
     AllocCooldownCoalescesAllocFailuresWithoutBlockingHighWatermark) {
    EvictionCoordinator coordinator({.idle_sleep = milliseconds(80),
                                     .no_progress_backoff = milliseconds(80)});
    // First below-watermark allocation failure wakes immediately when idle.
    const int64_t first_wake_ms = MeasureWakeLatencyMs(
        coordinator, [&] { coordinator.NotifyMemoryAllocFailure(); });
    EXPECT_GE(first_wake_ms, 0);
    EXPECT_LT(first_wake_ms, 35);

    // After a productive below-watermark round, subsequent allocation failures
    // are coalesced to the idle_sleep cadence.
    const auto start = steady_clock::now();
    coordinator.RecordMemoryRound(/*freed_memory=*/true,
                                  /*pace_alloc_failures=*/true);
    ASSERT_TRUE(coordinator.IsInMemoryAllocCooldown());
    ASSERT_FALSE(coordinator.IsInMemoryNoProgressBackoff());
    coordinator.NotifyMemoryAllocFailure();
    coordinator.WaitForNextCycle(/*keep_draining_memory=*/false);
    EXPECT_GE(ElapsedMs(start), 60);
    EXPECT_FALSE(coordinator.IsInMemoryAllocCooldown());

    // A high-watermark notification still wakes immediately during cooldown.
    coordinator.RecordMemoryRound(/*freed_memory=*/true,
                                  /*pace_alloc_failures=*/true);
    ASSERT_TRUE(coordinator.IsInMemoryAllocCooldown());
    const int64_t hwm_wake_ms = MeasureWakeLatencyMs(
        coordinator, [&] { coordinator.NotifyMemoryHighWatermark(); });
    EXPECT_GE(hwm_wake_ms, 0);
    EXPECT_LT(hwm_wake_ms, 35);
    EXPECT_FALSE(coordinator.IsInMemoryAllocCooldown());
}

TEST(EvictionCoordinatorTest,
     RecordMemoryRoundPreservesPendingWakeupOnProductiveRound) {
    EvictionCoordinator coordinator({.idle_sleep = milliseconds(200),
                                     .no_progress_backoff = milliseconds(50)});
    // A concurrent notification arriving before RecordMemoryRound finishes
    // must not be overwritten with kIdle.
    coordinator.NotifyMemoryAllocFailure();
    coordinator.RecordMemoryRound(/*freed_memory=*/true,
                                  /*pace_alloc_failures=*/false);
    const auto start = steady_clock::now();
    coordinator.WaitForNextCycle(/*keep_draining_memory=*/false);
    EXPECT_LT(ElapsedMs(start), 50);
}

TEST(EvictionCoordinatorTest, StopUnblocksWaitForNextCycleImmediately) {
    EvictionCoordinator coordinator({.idle_sleep = milliseconds(500),
                                     .no_progress_backoff = milliseconds(50)});
    const int64_t wake_ms =
        MeasureWakeLatencyMs(coordinator, [&] { coordinator.Stop(); });
    EXPECT_GE(wake_ms, 0);
    EXPECT_LT(wake_ms, 50);
}

TEST(EvictionCoordinatorTest,
     WaitForNextCycleReturnsImmediatelyWhenBackoffAlreadyExpired) {
    EvictionCoordinator coordinator({.idle_sleep = milliseconds(300),
                                     .no_progress_backoff = milliseconds(15)});
    coordinator.RecordMemoryRound(/*freed_memory=*/false);
    ASSERT_TRUE(coordinator.IsInMemoryNoProgressBackoff());

    // Simulate maintenance work outlasting the 15ms backoff window.
    std::this_thread::sleep_for(milliseconds(25));
    const auto start = steady_clock::now();
    coordinator.WaitForNextCycle(/*keep_draining_memory=*/false);
    EXPECT_LT(ElapsedMs(start), 50);
    EXPECT_FALSE(coordinator.IsInMemoryNoProgressBackoff());
}

// Long enough that a wait ending well before it was woken, not timed out.
constexpr milliseconds kLongWait{10000};
constexpr int64_t kPromptMs = 5000;

// Runs WaitForNextCycle on another thread, calls `notify`, and returns how
// long the wait took. The order of the two does not matter: a notification
// that comes first leaves the wakeup pending.
template <typename Fn>
int64_t WaitWithNotifyMs(EvictionCoordinator& coordinator, Fn&& notify) {
    const auto start = steady_clock::now();
    std::thread worker(
        [&] { coordinator.WaitForNextCycle(/*keep_draining_memory=*/false); });
    notify();
    worker.join();
    return ElapsedMs(start);
}

TEST(EvictionCoordinatorTest, AsyncProgressEndsNoProgressBackoff) {
    EvictionCoordinator coordinator(
        {.idle_sleep = kLongWait, .no_progress_backoff = kLongWait});
    coordinator.RecordMemoryRound(/*freed_memory=*/false);
    ASSERT_TRUE(coordinator.IsInMemoryNoProgressBackoff());

    EXPECT_LT(WaitWithNotifyMs(coordinator,
                               [&] { coordinator.NotifyAsyncProgress(); }),
              kPromptMs);
    EXPECT_FALSE(coordinator.IsInMemoryNoProgressBackoff());
}

TEST(EvictionCoordinatorTest, AsyncProgressDuringRoundPreventsBackoff) {
    EvictionCoordinator coordinator(
        {.idle_sleep = kLongWait, .no_progress_backoff = kLongWait});
    // Progress while the round runs: its result may be stale, so no backoff.
    coordinator.NotifyAsyncProgress();
    EXPECT_FALSE(coordinator.IsInMemoryNoProgressBackoff());
    coordinator.RecordMemoryRound(/*freed_memory=*/false,
                                  /*pace_alloc_failures=*/true);
    EXPECT_FALSE(coordinator.IsInMemoryNoProgressBackoff());
    EXPECT_TRUE(coordinator.IsInMemoryAllocCooldown());

    // None since: the next unproductive round backs off.
    coordinator.RecordMemoryRound(/*freed_memory=*/false,
                                  /*pace_alloc_failures=*/true);
    EXPECT_TRUE(coordinator.IsInMemoryNoProgressBackoff());
}

TEST(EvictionCoordinatorTest, AsyncProgressDoesNotCutPacingShort) {
    EvictionCoordinator coordinator(
        {.idle_sleep = kLongWait, .no_progress_backoff = kLongWait});
    coordinator.RecordMemoryRound(/*freed_memory=*/true,
                                  /*pace_alloc_failures=*/true);
    ASSERT_TRUE(coordinator.IsInMemoryAllocCooldown());
    coordinator.NotifyAsyncProgress();
    EXPECT_TRUE(coordinator.IsInMemoryAllocCooldown());
}

TEST(EvictionCoordinatorTest, CoalescedHighWatermarkWakesOnlyWhenIdle) {
    EvictionCoordinator coordinator({.idle_sleep = kLongWait,
                                     .no_progress_backoff = kLongWait,
                                     .coalesce_high_watermark = true});
    // Idle: a put over the watermark wakes the thread.
    EXPECT_LT(
        WaitWithNotifyMs(coordinator,
                         [&] { coordinator.NotifyMemoryHighWatermark(); }),
        kPromptMs);

    // Pacing after a round: it does not.
    coordinator.RecordMemoryRound(/*freed_memory=*/true,
                                  /*pace_alloc_failures=*/true);
    ASSERT_TRUE(coordinator.IsInMemoryAllocCooldown());
    coordinator.NotifyMemoryHighWatermark();
    EXPECT_TRUE(coordinator.IsInMemoryAllocCooldown());

    // Without coalescing it does.
    EvictionCoordinator eager(
        {.idle_sleep = kLongWait, .no_progress_backoff = kLongWait});
    eager.RecordMemoryRound(/*freed_memory=*/true,
                            /*pace_alloc_failures=*/true);
    ASSERT_TRUE(eager.IsInMemoryAllocCooldown());
    eager.NotifyMemoryHighWatermark();
    EXPECT_FALSE(eager.IsInMemoryAllocCooldown());
}

using AllocFailureWait = EvictionCoordinator::AllocFailureWait;

TEST(EvictionCoordinatorTest, AllocFailureWaitIsOffByDefault) {
    EvictionCoordinator coordinator;
    const uint64_t before = EvictionCoordinator::AllocFailuresOnThisThread();
    coordinator.NotifyMemoryAllocFailure();
    EXPECT_EQ(EvictionCoordinator::AllocFailuresOnThisThread(), before);
    EXPECT_EQ(coordinator.WaitForAllocFailureRound(before),
              AllocFailureWait::kSkipped);
    EXPECT_EQ(coordinator.BeginMemoryRound(), 0u);
}

// The failure's round is the first one begun after it: one begun before may
// have evicted before the failure, and one that has already ended answers
// the wait at once.
TEST(EvictionCoordinatorTest, AllocFailureWaitAnsweredByFirstRoundAfterIt) {
    EvictionCoordinator coordinator(
        {.alloc_failure_wait = kLongWait, .max_alloc_failure_waiters = 1});
    const uint64_t earlier = coordinator.BeginMemoryRound();
    uint64_t before = EvictionCoordinator::AllocFailuresOnThisThread();
    coordinator.NotifyMemoryAllocFailure();
    coordinator.EndMemoryRound(earlier, /*freed_memory=*/true);
    uint64_t round = coordinator.BeginMemoryRound();
    coordinator.EndMemoryRound(round, /*freed_memory=*/false);
    auto start = steady_clock::now();
    EXPECT_EQ(coordinator.WaitForAllocFailureRound(before),
              AllocFailureWait::kNotFreed);
    EXPECT_LT(ElapsedMs(start), kPromptMs);

    before = EvictionCoordinator::AllocFailuresOnThisThread();
    coordinator.NotifyMemoryAllocFailure();
    round = coordinator.BeginMemoryRound();
    coordinator.EndMemoryRound(round, /*freed_memory=*/true);
    start = steady_clock::now();
    EXPECT_EQ(coordinator.WaitForAllocFailureRound(before),
              AllocFailureWait::kFreed);
    EXPECT_LT(ElapsedMs(start), kPromptMs);
}

TEST(EvictionCoordinatorTest, AllocFailureWaitTimesOutAndIgnoresOtherThreads) {
    constexpr milliseconds kWait{20};
    EvictionCoordinator coordinator(
        {.alloc_failure_wait = kWait, .max_alloc_failure_waiters = 1});
    const uint64_t before = EvictionCoordinator::AllocFailuresOnThisThread();
    std::thread([&] { coordinator.NotifyMemoryAllocFailure(); }).join();
    EXPECT_EQ(coordinator.WaitForAllocFailureRound(before),
              AllocFailureWait::kSkipped);

    coordinator.NotifyMemoryAllocFailure();
    const auto start = steady_clock::now();
    EXPECT_EQ(coordinator.WaitForAllocFailureRound(before),
              AllocFailureWait::kTimedOut);
    EXPECT_GE(ElapsedMs(start), kWait.count());
}

// One round answers every waiter; past max_alloc_failure_waiters a request
// does not wait.
TEST(EvictionCoordinatorTest, AllocFailureWaitersAreCappedAndShareOneRound) {
    EvictionCoordinator coordinator(
        {.alloc_failure_wait = kLongWait, .max_alloc_failure_waiters = 2});
    std::vector<std::future<AllocFailureWait>> waits;
    for (int i = 0; i < 3; ++i) {
        waits.push_back(std::async(std::launch::async, [&] {
            const uint64_t before =
                EvictionCoordinator::AllocFailuresOnThisThread();
            coordinator.NotifyMemoryAllocFailure();
            return coordinator.WaitForAllocFailureRound(before);
        }));
    }
    // No round has begun, so the only wait that can end is the rejected one.
    size_t rejected = waits.size();
    const auto deadline = steady_clock::now() + kLongWait;
    while (rejected == waits.size() && steady_clock::now() < deadline) {
        for (size_t i = 0; i < waits.size(); ++i) {
            if (waits[i].wait_for(milliseconds(1)) ==
                std::future_status::ready) {
                rejected = i;
                break;
            }
        }
    }
    ASSERT_LT(rejected, waits.size());
    EXPECT_EQ(waits[rejected].get(), AllocFailureWait::kRejected);

    coordinator.EndMemoryRound(coordinator.BeginMemoryRound(),
                               /*freed_memory=*/true);
    for (size_t i = 0; i < waits.size(); ++i) {
        if (i != rejected) {
            EXPECT_EQ(waits[i].get(), AllocFailureWait::kFreed);
        }
    }
}

// Shutdown does not leave a handler thread waiting out alloc_failure_wait.
TEST(EvictionCoordinatorTest, StopReleasesAllocFailureWaiter) {
    EvictionCoordinator coordinator(
        {.alloc_failure_wait = kLongWait, .max_alloc_failure_waiters = 1});
    std::atomic<bool> failed{false};
    auto wait = std::async(std::launch::async, [&] {
        const uint64_t before =
            EvictionCoordinator::AllocFailuresOnThisThread();
        coordinator.NotifyMemoryAllocFailure();
        failed.store(true);
        return coordinator.WaitForAllocFailureRound(before);
    });
    while (!failed.load()) {
        std::this_thread::yield();
    }
    const auto start = steady_clock::now();
    coordinator.Stop();
    EXPECT_EQ(wait.get(), AllocFailureWait::kSkipped);
    EXPECT_LT(ElapsedMs(start), kPromptMs);
}

}  // namespace
}  // namespace eviction
}  // namespace mooncake
