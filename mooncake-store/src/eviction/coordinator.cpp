#include "eviction/coordinator.h"

namespace mooncake {
namespace eviction {

EvictionCoordinator::EvictionCoordinator(Options options) : options_(options) {}

void EvictionCoordinator::NotifyMemoryPressureSlow() {
    {
        std::lock_guard lock(mutex_);
        if (stopped_) {
            return;
        }
    }
    wake_cv_.notify_one();
}

void EvictionCoordinator::RecordMemoryRound(bool freed_memory,
                                            bool pace_alloc_failures) {
    std::lock_guard lock(mutex_);
    if (async_progress_ != async_progress_recorded_) {
        async_progress_recorded_ = async_progress_;
        freed_memory = true;
    }
    if (!freed_memory && options_.no_progress_backoff.count() > 0) {
        mem_alloc_cooldown_until_.reset();
        mem_backoff_until_ =
            std::chrono::steady_clock::now() + options_.no_progress_backoff;
        mem_state_.store(MemState::kBackoff, std::memory_order_release);
    } else if (freed_memory && pace_alloc_failures &&
               options_.idle_sleep.count() > 0) {
        mem_backoff_until_.reset();
        mem_alloc_cooldown_until_ =
            std::chrono::steady_clock::now() + options_.idle_sleep;
        mem_state_.store(MemState::kAllocCooldown, std::memory_order_release);
    } else {
        mem_backoff_until_.reset();
        mem_alloc_cooldown_until_.reset();
        auto state = mem_state_.load(std::memory_order_relaxed);
        while (state == MemState::kBackoff ||
               state == MemState::kAllocCooldown) {
            if (mem_state_.compare_exchange_weak(state, MemState::kIdle,
                                                 std::memory_order_acq_rel,
                                                 std::memory_order_relaxed)) {
                break;
            }
        }
    }
}

void EvictionCoordinator::NotifyAsyncProgress() {
    bool wake = false;
    {
        std::lock_guard lock(mutex_);
        ++async_progress_;
        // Under the lock, so a round being recorded either sees the progress
        // or has already entered the backoff this ends.
        if (mem_state_.load(std::memory_order_relaxed) == MemState::kBackoff) {
            mem_backoff_until_.reset();
            mem_state_.store(MemState::kWakePending, std::memory_order_release);
            wake = !stopped_;
        }
    }
    if (wake) {
        wake_cv_.notify_one();
    }
}

void EvictionCoordinator::WaitForNextCycle(bool keep_draining_memory) {
    if (keep_draining_memory) {
        auto expected = MemState::kWakePending;
        mem_state_.compare_exchange_strong(expected, MemState::kIdle,
                                           std::memory_order_acq_rel,
                                           std::memory_order_relaxed);
        return;
    }

    std::unique_lock lock(mutex_);
    const auto now = std::chrono::steady_clock::now();
    auto deadline = now + options_.idle_sleep;
    bool timer_expired = false;
    if (mem_backoff_until_.has_value()) {
        if (now >= *mem_backoff_until_) {
            mem_backoff_until_.reset();
            timer_expired = true;
        } else if (*mem_backoff_until_ < deadline) {
            deadline = *mem_backoff_until_;
        }
    }
    if (mem_alloc_cooldown_until_.has_value()) {
        if (now >= *mem_alloc_cooldown_until_) {
            mem_alloc_cooldown_until_.reset();
            timer_expired = true;
        } else if (mem_state_.load(std::memory_order_acquire) ==
                   MemState::kWakePending) {
            mem_alloc_cooldown_until_.reset();
        } else if (*mem_alloc_cooldown_until_ < deadline) {
            deadline = *mem_alloc_cooldown_until_;
        }
    }
    if (timer_expired) {
        mem_state_.exchange(MemState::kIdle, std::memory_order_acq_rel);
        return;
    }
    {
        struct WaitingGuard {
            std::atomic<bool>& flag;
            explicit WaitingGuard(std::atomic<bool>& f) noexcept : flag(f) {
                flag.store(true, std::memory_order_release);
            }
            ~WaitingGuard() { flag.store(false, std::memory_order_release); }
        } waiting_guard(waiting_);
        wake_cv_.wait_until(lock, deadline, [this] {
            return stopped_ || mem_state_.load(std::memory_order_acquire) ==
                                   MemState::kWakePending;
        });
    }
    const auto wake_now = std::chrono::steady_clock::now();
    if (mem_backoff_until_.has_value() && wake_now >= *mem_backoff_until_) {
        mem_backoff_until_.reset();
    }
    if (mem_alloc_cooldown_until_.has_value() &&
        (wake_now >= *mem_alloc_cooldown_until_ ||
         mem_state_.load(std::memory_order_acquire) ==
             MemState::kWakePending)) {
        mem_alloc_cooldown_until_.reset();
    }
    if (!mem_backoff_until_.has_value() &&
        !mem_alloc_cooldown_until_.has_value()) {
        mem_state_.exchange(MemState::kIdle, std::memory_order_acq_rel);
    }
}

void EvictionCoordinator::Stop() {
    {
        std::lock_guard lock(mutex_);
        stopped_ = true;
    }
    wake_cv_.notify_all();
    round_cv_.notify_all();
}

namespace {
// Allocation failures counted on this thread, and the rounds begun when it
// counted the last one. A PutStart runs on one handler thread, so the
// failures it reads are its own.
thread_local uint64_t tls_alloc_failures = 0;
thread_local uint64_t tls_rounds_begun_at_failure = 0;
}  // namespace

void EvictionCoordinator::CountAllocFailure() {
    // The caller raised the allocation-failure signal before this; a round
    // that BeginMemoryRound numbers after this point takes it.
    std::lock_guard lock(mutex_);
    ++tls_alloc_failures;
    tls_rounds_begun_at_failure = rounds_begun_;
}

uint64_t EvictionCoordinator::AllocFailuresOnThisThread() {
    return tls_alloc_failures;
}

uint64_t EvictionCoordinator::BeginMemoryRound() {
    if (options_.alloc_failure_wait.count() == 0) {
        return 0;
    }
    std::lock_guard lock(mutex_);
    return ++rounds_begun_;
}

void EvictionCoordinator::EndMemoryRound(uint64_t round, bool freed_memory) {
    if (round == 0) {
        return;
    }
    {
        std::lock_guard lock(mutex_);
        round_ended_ = round;
        if (freed_memory) {
            round_freed_ = round;
        }
    }
    round_cv_.notify_all();
}

EvictionCoordinator::AllocFailureWait
EvictionCoordinator::WaitForAllocFailureRound(uint64_t failures_before) {
    if (options_.alloc_failure_wait.count() == 0 ||
        tls_alloc_failures == failures_before) {
        return AllocFailureWait::kSkipped;
    }
    // A round begun before the failure may have evicted before it.
    const uint64_t round = tls_rounds_begun_at_failure + 1;
    std::unique_lock lock(mutex_);
    if (stopped_) {
        return AllocFailureWait::kSkipped;
    }
    if (round_ended_ < round) {
        if (alloc_failure_waiters_ >= options_.max_alloc_failure_waiters) {
            return AllocFailureWait::kRejected;
        }
        ++alloc_failure_waiters_;
        const bool answered = round_cv_.wait_for(
            lock, options_.alloc_failure_wait,
            [&] { return stopped_ || round_ended_ >= round; });
        --alloc_failure_waiters_;
        if (stopped_) {
            return AllocFailureWait::kSkipped;
        }
        if (!answered) {
            return AllocFailureWait::kTimedOut;
        }
    }
    return round_freed_ >= round ? AllocFailureWait::kFreed
                                 : AllocFailureWait::kNotFreed;
}

}  // namespace eviction
}  // namespace mooncake
