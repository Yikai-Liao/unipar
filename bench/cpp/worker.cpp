// SPDX-License-Identifier: MIT

#include "benchkit.hpp"

#include <unipar/unipar.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <condition_variable>
#include <coroutine>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#if defined(UNIPAR_HAS_RUST_BENCH)
extern "C" {
struct RustBenchHandle;
RustBenchHandle* unipar_rust_bench_prepare(std::uint32_t op_id, const std::uint8_t* col_ptr,
                                           std::size_t col_len, std::uint64_t seed);
void unipar_rust_bench_run_batch(RustBenchHandle* handle, std::size_t batch);
int unipar_rust_bench_verify(const RustBenchHandle* handle, std::uint64_t* out_digest);
void unipar_rust_bench_destroy(RustBenchHandle* handle);
}
#endif

namespace {

constexpr unsigned WORKER_THREADS = 4;

[[nodiscard]] inline std::string_view impl_name(std::string_view col) noexcept {
    const auto slash = col.find('/');
    return slash == std::string_view::npos ? col : col.substr(0, slash);
}

#if defined(UNIPAR_HAS_RUST_BENCH)
[[nodiscard]] inline bool is_rust_column(std::string_view col) noexcept {
    const auto name = impl_name(col);
    return name == "rust-unipar" || name == "rayon-tokio";
}

class RustFfiKernel final : public benchkit::Kernel {
public:
    RustFfiKernel(std::uint32_t op_id, std::string_view col, std::uint64_t seed)
        : handle_(unipar_rust_bench_prepare(
              op_id, reinterpret_cast<const std::uint8_t*>(col.data()), col.size(), seed)) {
        if (handle_ == nullptr) {
            throw std::runtime_error("failed to prepare Rust benchmark kernel");
        }
    }

    ~RustFfiKernel() override {
        if (handle_ != nullptr) {
            unipar_rust_bench_destroy(handle_);
        }
    }

    RustFfiKernel(const RustFfiKernel&) = delete;
    RustFfiKernel& operator=(const RustFfiKernel&) = delete;

    void run_batch(std::size_t batch) override {
        unipar_rust_bench_run_batch(handle_, batch);
    }

    benchkit::VerifyResult verify(std::size_t /*batch*/) override {
        benchkit::VerifyResult r;
        std::uint64_t digest = 0;
        const int ok = unipar_rust_bench_verify(handle_, &digest);
        r.ok = (ok == 1);
        r.digest = digest;
        if (!r.ok) {
            r.error = "Rust benchmark kernel digest verification failed";
        }
        return r;
    }

private:
    RustBenchHandle* handle_ = nullptr;
};
#endif

// ----------------------------------------------------------------------------
// Portable C++20 std::thread Pool Reference (`std-pool`)
// ----------------------------------------------------------------------------

class StdThreadPool {
public:
    explicit StdThreadPool(unsigned num_threads) {
        workers_.reserve(num_threads);
        for (unsigned i = 0; i < num_threads; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    ~StdThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    StdThreadPool(const StdThreadPool&) = delete;
    StdThreadPool& operator=(const StdThreadPool&) = delete;

    static StdThreadPool& instance() {
        static StdThreadPool pool(WORKER_THREADS);
        return pool;
    }

    [[nodiscard]] unsigned thread_count() const noexcept {
        return static_cast<unsigned>(workers_.size());
    }

    void post(std::function<void()> fn) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            queue_.push_back(std::move(fn));
        }
        cv_.notify_one();
    }

    template <class Fn>
    void parallel_for_static(std::size_t count, const Fn& fn) {
        if (count == 0) return;
        const std::size_t n_workers = workers_.size();
        const std::size_t chunk = (count + n_workers - 1) / n_workers;
        std::atomic<std::size_t> remaining{0};
        std::size_t launched = 0;

        {
            std::lock_guard<std::mutex> lock(mu_);
            for (std::size_t w = 0; w < n_workers; ++w) {
                const std::size_t lo = w * chunk;
                if (lo >= count) break;
                const std::size_t hi = std::min(count, lo + chunk);
                ++launched;
                remaining.fetch_add(1, std::memory_order_relaxed);
                queue_.push_back([&, lo, hi] {
                    fn(lo, hi);
                    if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> dlock(done_mu_);
                        done_cv_.notify_one();
                    }
                });
            }
        }
        if (launched == 0) return;
        cv_.notify_all();
        std::unique_lock<std::mutex> dlock(done_mu_);
        done_cv_.wait(dlock, [&] { return remaining.load(std::memory_order_acquire) == 0; });
    }

    template <class Fn>
    void parallel_for_chunks(std::size_t count, std::size_t grain, const Fn& fn) {
        if (count == 0) return;
        std::atomic<std::size_t> cursor{0};
        const std::size_t n_workers = workers_.size();
        std::atomic<std::size_t> remaining{n_workers};

        {
            std::lock_guard<std::mutex> lock(mu_);
            for (std::size_t w = 0; w < n_workers; ++w) {
                queue_.push_back([&, grain] {
                    while (true) {
                        const std::size_t lo = cursor.fetch_add(grain, std::memory_order_relaxed);
                        if (lo >= count) break;
                        const std::size_t hi = std::min(count, lo + grain);
                        fn(lo, hi);
                    }
                    if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> dlock(done_mu_);
                        done_cv_.notify_one();
                    }
                });
            }
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> dlock(done_mu_);
        done_cv_.wait(dlock, [&] { return remaining.load(std::memory_order_acquire) == 0; });
    }

private:
    void worker_loop() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) return;
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            task();
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> queue_;
    bool stop_ = false;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
};

// ----------------------------------------------------------------------------
// Portable C++20 Symmetric-Transfer Coroutine Reference (`std-pool`)
// ----------------------------------------------------------------------------

template <class T>
struct StdTask {
    struct promise_type {
        T value{};
        std::coroutine_handle<> continuation = std::noop_coroutine();

        StdTask get_return_object() noexcept {
            return StdTask{std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        std::suspend_always initial_suspend() const noexcept { return {}; }
        struct FinalAwaiter {
            bool await_ready() const noexcept { return false; }
            std::coroutine_handle<> await_suspend(std::coroutine_handle<promise_type> h) const noexcept {
                return h.promise().continuation;
            }
            void await_resume() const noexcept {}
        };
        FinalAwaiter final_suspend() const noexcept { return {}; }
        void return_value(T v) noexcept { value = std::move(v); }
        void unhandled_exception() noexcept { std::terminate(); }
    };

    std::coroutine_handle<promise_type> handle;

    explicit StdTask(std::coroutine_handle<promise_type> h) noexcept : handle(h) {}
    StdTask(const StdTask&) = delete;
    StdTask(StdTask&& o) noexcept : handle(std::exchange(o.handle, {})) {}
    ~StdTask() {
        if (handle) handle.destroy();
    }

    struct Awaiter {
        std::coroutine_handle<promise_type> h;
        bool await_ready() const noexcept { return false; }
        std::coroutine_handle<> await_suspend(std::coroutine_handle<> caller) const noexcept {
            h.promise().continuation = caller;
            return h;
        }
        T await_resume() const noexcept { return std::move(h.promise().value); }
    };

    Awaiter operator co_await() const noexcept { return Awaiter{handle}; }
};

struct StdRootTask {
    struct promise_type {
        std::atomic<std::size_t>* remaining = nullptr;
        std::mutex* done_mu = nullptr;
        std::condition_variable* done_cv = nullptr;

        StdRootTask get_return_object() noexcept {
            return StdRootTask{std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        std::suspend_always initial_suspend() const noexcept { return {}; }
        struct FinalAwaiter {
            bool await_ready() const noexcept { return false; }
            void await_suspend(std::coroutine_handle<promise_type> h) const noexcept {
                auto* rem = h.promise().remaining;
                auto* mu = h.promise().done_mu;
                auto* cv = h.promise().done_cv;
                h.destroy();
                if (rem->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lock(*mu);
                    cv->notify_one();
                }
            }
            void await_resume() const noexcept {}
        };
        FinalAwaiter final_suspend() const noexcept { return {}; }
        void return_void() const noexcept {}
        void unhandled_exception() noexcept { std::terminate(); }
    };

    std::coroutine_handle<promise_type> handle;
};

struct StdPoolYield {
    StdThreadPool* pool;
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<> h) const {
        pool->post([h] { h.resume(); });
    }
    void await_resume() const noexcept {}
};

// ----------------------------------------------------------------------------
// Shared Deterministic Hashing Helper
// ----------------------------------------------------------------------------

[[nodiscard]] inline std::uint64_t iter_hash(std::uint64_t x, unsigned rounds) noexcept {
    for (unsigned r = 0; r < rounds; ++r) {
        x = benchkit::mix64(x + r);
    }
    return x;
}

// ----------------------------------------------------------------------------
// Case 1: Parallel Highway Dot Product (`simd_dot`) - 32 MiB f64 Stream
// ----------------------------------------------------------------------------

class SimdDotKernel final : public benchkit::Kernel {
public:
    static constexpr std::size_t COUNT = std::size_t{1} << 21;  // 2M doubles x 2 = 32 MiB

    SimdDotKernel(std::string_view col, std::uint64_t seed)
        : column_(impl_name(col)), a_(COUNT), b_(COUNT) {
        if (column_ == "unipar") {
            unipar::configure({.num_threads = WORKER_THREADS, .min_grain = 4096, .max_concurrency = 64});
        }
        // Exact multiples of 2^-4 in [-1.0, +0.9375] make products exact multiples of 2^-8.
        // Sum magnitude <= 2^21 => scaled sum <= 2^29 << 2^53, so IEEE-754 double addition
        // is bit-exact across arbitrary SIMD widths and parallel reduction trees.
        std::uint64_t st = benchkit::mix64(seed ^ 0x1111ULL);
        for (std::size_t i = 0; i < COUNT; ++i) {
            st = benchkit::mix64(st + i);
            const int qa = static_cast<int>(st & 31U) - 16;
            const int qb = static_cast<int>((st >> 8) & 31U) - 16;
            a_[i] = static_cast<double>(qa) * 0.0625;
            b_[i] = static_cast<double>(qb) * 0.0625;
        }
        expected_ = scalar_dot(0, COUNT);
    }

    void run_batch(std::size_t batch) override {
        double acc = 0.0;
        for (std::size_t b = 0; b < batch; ++b) {
            if (column_ == "unipar") {
                acc = unipar::dot<double>(a_, b_);
            } else if (column_ == "std-pool") {
                acc = pool_dot();
            } else {
                acc = scalar_dot(0, COUNT);
            }
            benchkit::do_not_optimize(acc);
        }
        last_ = acc;
    }

    benchkit::VerifyResult verify(std::size_t /*batch*/) override {
        benchkit::VerifyResult r;
        const auto got_bits = std::bit_cast<std::uint64_t>(last_);
        const auto exp_bits = std::bit_cast<std::uint64_t>(expected_);
        r.ok = (got_bits == exp_bits);
        r.digest = benchkit::mix64(got_bits);
        if (!r.ok) {
            r.error = "dot mismatch: got " + std::to_string(last_) +
                      " expected " + std::to_string(expected_);
        }
        return r;
    }

private:
    [[nodiscard]] double scalar_dot(std::size_t lo, std::size_t hi) const noexcept {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        std::size_t i = lo;
        for (; i + 4 <= hi; i += 4) {
            s0 += a_[i] * b_[i];
            s1 += a_[i + 1] * b_[i + 1];
            s2 += a_[i + 2] * b_[i + 2];
            s3 += a_[i + 3] * b_[i + 3];
        }
        double tail = 0.0;
        for (; i < hi; ++i) tail += a_[i] * b_[i];
        return (s0 + s1) + (s2 + s3) + tail;
    }

    [[nodiscard]] double pool_dot() const {
        std::array<double, WORKER_THREADS> partials{};
        auto& pool = StdThreadPool::instance();
        const std::size_t chunk = (COUNT + WORKER_THREADS - 1) / WORKER_THREADS;
        pool.parallel_for_static(COUNT, [&](std::size_t lo, std::size_t hi) {
            const std::size_t slot = lo / chunk;
            partials[slot] = scalar_dot(lo, hi);
        });
        return partials[0] + partials[1] + partials[2] + partials[3];
    }

    std::string column_;
    std::vector<double> a_;
    std::vector<double> b_;
    double expected_ = 0.0;
    double last_ = 0.0;
};

// ----------------------------------------------------------------------------
// Case 2: Fine-Grained Parallel For (`parallel_for_fine`) - 64K Items
// ----------------------------------------------------------------------------

class ParallelForFineKernel final : public benchkit::Kernel {
public:
    static constexpr std::size_t COUNT = 65536;

    ParallelForFineKernel(std::string_view col, std::uint64_t seed)
        : column_(impl_name(col)), seed_(seed), in_(COUNT), out_(COUNT, 0) {
        if (column_ == "unipar") {
            unipar::configure({.num_threads = WORKER_THREADS, .min_grain = 2048, .max_concurrency = 64});
        }
        std::uint64_t expected_xor = 0;
        for (std::size_t i = 0; i < COUNT; ++i) {
            in_[i] = benchkit::mix64(seed_ ^ (static_cast<std::uint64_t>(i) * 0x9e3779b97f4a7c15ULL));
            expected_xor ^= transform(in_[i]);
        }
        expected_digest_ = benchkit::mix64(expected_xor ^ seed_);
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            if (column_ == "unipar") {
                unipar::par(std::views::iota(std::size_t{0}, COUNT)).for_each([this](std::size_t i) {
                    out_[i] = transform(in_[i]);
                });
            } else if (column_ == "std-pool") {
                StdThreadPool::instance().parallel_for_chunks(
                    COUNT, 2048, [this](std::size_t lo, std::size_t hi) {
                        for (std::size_t i = lo; i < hi; ++i) out_[i] = transform(in_[i]);
                    });
            } else {
                for (std::size_t i = 0; i < COUNT; ++i) out_[i] = transform(in_[i]);
            }
            benchkit::do_not_optimize(out_.data());
        }
    }

    benchkit::VerifyResult verify(std::size_t /*batch*/) override {
        std::uint64_t got_xor = 0;
        for (std::uint64_t v : out_) got_xor ^= v;
        const std::uint64_t digest = benchkit::mix64(got_xor ^ seed_);
        benchkit::VerifyResult r;
        r.ok = (digest == expected_digest_);
        r.digest = digest;
        if (!r.ok) r.error = "parallel_for_fine digest mismatch";
        return r;
    }

private:
    [[nodiscard]] std::uint64_t transform(std::uint64_t x) const noexcept {
        return iter_hash(x ^ seed_, 4);
    }

    std::string column_;
    std::uint64_t seed_;
    std::vector<std::uint64_t> in_;
    std::vector<std::uint64_t> out_;
    std::uint64_t expected_digest_ = 0;
};

// ----------------------------------------------------------------------------
// Case 3: Heavy-Tail Imbalanced Work-Stealing (`imbalanced_steal`)
// ----------------------------------------------------------------------------

class ImbalancedStealKernel final : public benchkit::Kernel {
public:
    static constexpr std::size_t COUNT = 2048;

    ImbalancedStealKernel(std::string_view col, std::uint64_t seed)
        : column_(impl_name(col)), seed_(seed), rounds_(COUNT, 16) {
        if (column_ == "unipar") {
            unipar::configure({.num_threads = WORKER_THREADS, .min_grain = 8, .max_concurrency = 64});
        }
        std::vector<std::size_t> order(COUNT);
        std::iota(order.begin(), order.end(), 0);
        std::uint64_t rng = benchkit::mix64(seed_ ^ 0x817426ULL);
        for (std::size_t i = COUNT - 1; i > 0; --i) {
            rng = benchkit::mix64(rng);
            std::swap(order[i], order[rng % (i + 1)]);
        }
        // 5% heavy tasks (~102 items) create strong load imbalance without dynamic stealing.
        for (std::size_t i = 0; i < 102; ++i) {
            rounds_[order[i]] = 3500;
        }
        std::uint64_t total = 0;
        for (std::size_t i = 0; i < COUNT; ++i) {
            total += iter_hash(seed_ ^ i, rounds_[i]);
        }
        expected_sum_ = total;
    }

    void run_batch(std::size_t batch) override {
        std::uint64_t total = 0;
        for (std::size_t b = 0; b < batch; ++b) {
            if (column_ == "unipar") {
                total = unipar::par(std::views::iota(std::size_t{0}, COUNT))
                            .map([this](std::size_t i) { return iter_hash(seed_ ^ i, rounds_[i]); })
                            .sum();
            } else if (column_ == "std-pool") {
                std::array<std::uint64_t, WORKER_THREADS> partials{};
                const std::size_t chunk = (COUNT + WORKER_THREADS - 1) / WORKER_THREADS;
                StdThreadPool::instance().parallel_for_static(
                    COUNT, [&](std::size_t lo, std::size_t hi) {
                        std::uint64_t s = 0;
                        for (std::size_t i = lo; i < hi; ++i) {
                            s += iter_hash(seed_ ^ i, rounds_[i]);
                        }
                        partials[lo / chunk] = s;
                    });
                total = partials[0] + partials[1] + partials[2] + partials[3];
            } else {
                total = 0;
                for (std::size_t i = 0; i < COUNT; ++i) {
                    total += iter_hash(seed_ ^ i, rounds_[i]);
                }
            }
            benchkit::do_not_optimize(total);
        }
        last_sum_ = total;
    }

    benchkit::VerifyResult verify(std::size_t /*batch*/) override {
        benchkit::VerifyResult r;
        r.ok = (last_sum_ == expected_sum_);
        r.digest = benchkit::mix64(last_sum_);
        if (!r.ok) r.error = "imbalanced_steal sum mismatch";
        return r;
    }

private:
    std::string column_;
    std::uint64_t seed_;
    std::vector<unsigned> rounds_;
    std::uint64_t expected_sum_ = 0;
    std::uint64_t last_sum_ = 0;
};

// ----------------------------------------------------------------------------
// Case 4: Skewed Two-Stage Group-By Aggregation (`skewed_groupby`)
// ----------------------------------------------------------------------------

class SkewedGroupByKernel final : public benchkit::Kernel {
public:
    static constexpr std::size_t RECORDS = 131072;
    static constexpr std::size_t BUCKETS = 256;
    static constexpr std::size_t SHARDS = 64;
    static constexpr std::size_t TILE = 16;

    struct Event {
        std::uint32_t key;
        std::uint32_t delta;
    };

    struct Bucket {
        std::uint64_t count = 0;
        std::uint64_t sum = 0;
    };

    SkewedGroupByKernel(std::string_view col, std::uint64_t seed)
        : column_(impl_name(col)),
          rows_(RECORDS),
          partials_(SHARDS * BUCKETS),
          output_(BUCKETS) {
        if (column_ == "unipar") {
            unipar::configure({.num_threads = WORKER_THREADS, .min_grain = 1, .max_concurrency = 64});
        }
        std::vector<Bucket> expected(BUCKETS);
        for (std::size_t i = 0; i < RECORDS; ++i) {
            const std::uint64_t v = benchkit::mix64(seed ^ (i * 0x517cc1b727220a95ULL));
            const auto key = static_cast<std::uint32_t>(
                (v & 7U) == 0 ? (v >> 20) % BUCKETS : (v >> 20) % 16);
            rows_[i] = Event{key, static_cast<std::uint32_t>(v >> 32)};
            aggregate_row(expected[key], rows_[i]);
        }
        expected_digest_ = hash_buckets(expected);
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            if (column_ == "serial") {
                std::fill(output_.begin(), output_.end(), Bucket{});
                for (const Event& row : rows_) aggregate_row(output_[row.key], row);
            } else {
                const auto shard_fn = [this](std::size_t shard) {
                    auto part = std::span(partials_).subspan(shard * BUCKETS, BUCKETS);
                    std::fill(part.begin(), part.end(), Bucket{});
                    const std::size_t span_len = RECORDS / SHARDS;
                    auto slice = std::span(rows_).subspan(shard * span_len, span_len);
                    for (const Event& row : slice) aggregate_row(part[row.key], row);
                };
                const auto merge_fn = [this](std::size_t block) {
                    const std::size_t first = block * TILE;
                    for (std::size_t k = first; k < first + TILE; ++k) output_[k] = Bucket{};
                    for (std::size_t shard = 0; shard < SHARDS; ++shard) {
                        const auto* part = partials_.data() + shard * BUCKETS;
                        for (std::size_t k = first; k < first + TILE; ++k) {
                            output_[k].count += part[k].count;
                            output_[k].sum += part[k].sum;
                        }
                    }
                };
                if (column_ == "unipar") {
                    unipar::par(std::views::iota(std::size_t{0}, SHARDS)).for_each(shard_fn);
                    unipar::par(std::views::iota(std::size_t{0}, BUCKETS / TILE)).for_each(merge_fn);
                } else {
                    auto& pool = StdThreadPool::instance();
                    pool.parallel_for_chunks(SHARDS, 4, [&](std::size_t lo, std::size_t hi) {
                        for (std::size_t s = lo; s < hi; ++s) shard_fn(s);
                    });
                    pool.parallel_for_static(BUCKETS / TILE, [&](std::size_t lo, std::size_t hi) {
                        for (std::size_t blk = lo; blk < hi; ++blk) merge_fn(blk);
                    });
                }
            }
            benchkit::do_not_optimize(output_.data());
        }
    }

    benchkit::VerifyResult verify(std::size_t /*batch*/) override {
        const std::uint64_t digest = hash_buckets(output_);
        benchkit::VerifyResult r;
        r.ok = (digest == expected_digest_);
        r.digest = digest;
        if (!r.ok) r.error = "skewed_groupby bucket digest mismatch";
        return r;
    }

private:
    static void aggregate_row(Bucket& bucket, Event row) noexcept {
        if ((row.delta & 7U) == 0) return;
        ++bucket.count;
        bucket.sum += (row.delta % 31U == 0) ? (iter_hash(row.delta, 12) & 0xffffU) : row.delta;
    }

    static std::uint64_t hash_buckets(const std::vector<Bucket>& buckets) noexcept {
        std::uint64_t h = 0xcbf29ce484222325ULL;
        for (const auto& bk : buckets) {
            h = benchkit::mix64(h ^ bk.count);
            h = benchkit::mix64(h ^ bk.sum);
        }
        return h;
    }

    std::string column_;
    std::vector<Event> rows_;
    std::vector<Bucket> partials_;
    std::vector<Bucket> output_;
    std::uint64_t expected_digest_ = 0;
};

// ----------------------------------------------------------------------------
// Case 5: Stackless 2-Level Coroutine Dispatch (`coro_dispatch`) - 8K Chains
// ----------------------------------------------------------------------------

struct UniparYield {
    bool await_ready() const noexcept { return false; }
    void await_suspend(std::coroutine_handle<> h) const {
        unipar::detail::executor::post(h);
    }
    void await_resume() const noexcept {}
};

unipar::flow<std::uint64_t> unipar_leaf(std::uint64_t x) {
    co_await UniparYield{};
    co_return benchkit::mix64(x);
}

unipar::flow<std::uint64_t> unipar_step(std::uint64_t x) {
    const auto a = co_await unipar_leaf(x);
    co_return co_await unipar_leaf(a ^ UINT64_C(0x55aa55aa));
}

StdTask<std::uint64_t> std_leaf(StdThreadPool* pool, std::uint64_t x) {
    co_await StdPoolYield{pool};
    co_return benchkit::mix64(x);
}

StdTask<std::uint64_t> std_step(StdThreadPool* pool, std::uint64_t x) {
    const auto a = co_await std_leaf(pool, x);
    co_return co_await std_leaf(pool, a ^ UINT64_C(0x55aa55aa));
}

StdRootTask std_lane(StdThreadPool* pool, std::uint64_t x, std::uint64_t* slot) {
    *slot = co_await std_step(pool, x);
}

class CoroDispatchKernel final : public benchkit::Kernel {
public:
    static constexpr std::size_t COUNT = 8192;

    CoroDispatchKernel(std::string_view col, std::uint64_t seed)
        : column_(impl_name(col)), seed_(seed), results_(COUNT, 0) {
        std::uint64_t total = 0;
        for (std::size_t i = 0; i < COUNT; ++i) {
            const std::uint64_t x = seed_ * UINT64_C(0x9e3779b97f4a7c15) + i;
            const std::uint64_t a = benchkit::mix64(x);
            total += benchkit::mix64(a ^ UINT64_C(0x55aa55aa));
        }
        expected_sum_ = total;
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            if (column_ == "unipar") {
                auto lane = [this](std::size_t i) -> unipar::flow<> {
                    const std::uint64_t x = seed_ * UINT64_C(0x9e3779b97f4a7c15) + i;
                    results_[i] = co_await unipar_step(x);
                };
                auto res = unipar::run(unipar::co::lanes(lane, COUNT));
                if (!res) throw std::runtime_error("unipar coro_dispatch failed");
            } else {
                auto& pool = StdThreadPool::instance();
                std::atomic<std::size_t> remaining{COUNT};
                std::mutex done_mu;
                std::condition_variable done_cv;
                for (std::size_t i = 0; i < COUNT; ++i) {
                    const std::uint64_t x = seed_ * UINT64_C(0x9e3779b97f4a7c15) + i;
                    auto root = std_lane(&pool, x, &results_[i]);
                    root.handle.promise().remaining = &remaining;
                    root.handle.promise().done_mu = &done_mu;
                    root.handle.promise().done_cv = &done_cv;
                    auto h = root.handle;
                    pool.post([h] { h.resume(); });
                }
                std::unique_lock<std::mutex> lock(done_mu);
                done_cv.wait(lock, [&] { return remaining.load(std::memory_order_acquire) == 0; });
            }
            benchkit::do_not_optimize(results_.data());
        }
    }

    benchkit::VerifyResult verify(std::size_t /*batch*/) override {
        std::uint64_t total = 0;
        for (std::uint64_t v : results_) total += v;
        benchkit::VerifyResult r;
        r.ok = (total == expected_sum_);
        r.digest = benchkit::mix64(total);
        if (!r.ok) r.error = "coro_dispatch checksum mismatch";
        return r;
    }

private:
    std::string column_;
    std::uint64_t seed_;
    std::vector<std::uint64_t> results_;
    std::uint64_t expected_sum_ = 0;
};

// ----------------------------------------------------------------------------
// Case 6: Async Non-Blocking Socket Ping-Pong (`async_pingpong`) - 32x32
// ----------------------------------------------------------------------------

class AsyncPingPongKernel final : public benchkit::Kernel {
public:
    static constexpr std::size_t PAIRS = 32;
    static constexpr std::size_t TURNS = 32;
    static constexpr std::size_t MSG_BYTES = 64;
    static constexpr std::byte XOR_MASK = std::byte{0x5A};

    AsyncPingPongKernel(std::string_view col, std::uint64_t seed)
        : column_(impl_name(col)), seed_(seed) {
        for (std::size_t p = 0; p < PAIRS; ++p) {
            if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds_[p].data()) != 0) {
                throw std::runtime_error("socketpair failed");
            }
            for (int fd : fds_[p]) {
                int fl = ::fcntl(fd, F_GETFL, 0);
                if (fl < 0 || ::fcntl(fd, F_SETFL, fl | O_NONBLOCK) != 0 ||
                    ::fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
                    throw std::runtime_error("fcntl nonblock failed");
                }
            }
        }
        std::uint64_t expected = 0;
        std::array<std::byte, MSG_BYTES> buf{};
        for (std::size_t p = 0; p < PAIRS; ++p) {
            std::uint64_t h = 0;
            for (std::size_t t = 0; t < TURNS; ++t) {
                fill_payload(buf, seed_, p, t);
                for (auto& b : buf) b ^= XOR_MASK;
                h = benchkit::mix64(h ^ benchkit::fnv1a64(buf.data(), buf.size(), seed_));
            }
            expected ^= h;
        }
        expected_digest_ = benchkit::mix64(expected);
    }

    ~AsyncPingPongKernel() override {
        for (auto& pair : fds_) {
            for (int fd : pair) {
                if (fd >= 0) ::close(fd);
            }
        }
    }

    void run_batch(std::size_t batch) override {
        for (std::size_t b = 0; b < batch; ++b) {
            pair_hashes_.fill(0);
            if (column_ == "unipar") {
                run_unipar();
            } else {
                run_std_poll();
            }
            benchkit::do_not_optimize(pair_hashes_.data());
        }
    }

    benchkit::VerifyResult verify(std::size_t /*batch*/) override {
        std::uint64_t acc = 0;
        for (std::uint64_t h : pair_hashes_) acc ^= h;
        const std::uint64_t digest = benchkit::mix64(acc);
        benchkit::VerifyResult r;
        r.ok = (digest == expected_digest_);
        r.digest = digest;
        if (!r.ok) r.error = "async_pingpong checksum mismatch";
        return r;
    }

private:
    static void fill_payload(std::array<std::byte, MSG_BYTES>& buf, std::uint64_t seed,
                             std::size_t pair_idx, std::size_t turn) noexcept {
        for (std::size_t w = 0; w < MSG_BYTES / 8; ++w) {
            const std::uint64_t val =
                benchkit::mix64(seed ^ (pair_idx << 20) ^ (turn << 8) ^ w);
            std::memcpy(buf.data() + w * 8, &val, sizeof(val));
        }
    }

    void run_unipar() {
        auto lane = [this](std::size_t idx) -> unipar::flow<> {
            const std::size_t p = idx / 2;
            const bool is_client = (idx % 2) == 0;
            std::array<std::byte, MSG_BYTES> tx{};
            std::array<std::byte, MSG_BYTES> rx{};
            if (is_client) {
                const unipar::io::socket_ref sock{fds_[p][0]};
                std::uint64_t h = 0;
                for (std::size_t t = 0; t < TURNS; ++t) {
                    fill_payload(tx, seed_, p, t);
                    (void)co_await unipar::io::write_then_read(sock, tx, rx);
                    h = benchkit::mix64(h ^ benchkit::fnv1a64(rx.data(), rx.size(), seed_));
                }
                pair_hashes_[p] = h;
            } else {
                const unipar::io::socket_ref sock{fds_[p][1]};
                for (std::size_t t = 0; t < TURNS; ++t) {
                    (void)co_await unipar::io::read_exact(sock, rx);
                    for (std::size_t i = 0; i < MSG_BYTES; ++i) tx[i] = rx[i] ^ XOR_MASK;
                    (void)co_await unipar::io::write_all(sock, tx);
                }
            }
        };
        auto res = unipar::run(unipar::co::lanes(lane, PAIRS * 2, 2));
        if (!res) throw std::runtime_error("unipar async_pingpong failed");
    }

    void run_std_poll() {
        struct PairState {
            std::size_t pair_idx = 0;
            std::size_t c_turn = 0;
            std::size_t s_turn = 0;
            std::size_t c_off = 0;
            std::size_t s_off = 0;
            bool c_reading = false;
            bool s_writing = false;
            std::uint64_t hash = 0;
            std::array<std::byte, MSG_BYTES> c_buf{};
            std::array<std::byte, MSG_BYTES> s_buf{};
        };

        StdThreadPool::instance().parallel_for_static(PAIRS, [this](std::size_t lo, std::size_t hi) {
            const std::size_t n = hi - lo;
            std::vector<PairState> states(n);
            std::vector<pollfd> pfds(n * 2);
            for (std::size_t i = 0; i < n; ++i) {
                states[i].pair_idx = lo + i;
                fill_payload(states[i].c_buf, seed_, lo + i, 0);
            }

            std::size_t active = n;
            while (active > 0) {
                std::size_t nfds = 0;
                std::vector<std::pair<std::size_t, bool>> mapping;
                mapping.reserve(n * 2);
                for (std::size_t i = 0; i < n; ++i) {
                    auto& st = states[i];
                    if (st.c_turn < TURNS) {
                        pfds[nfds++] = pollfd{
                            fds_[st.pair_idx][0],
                            static_cast<short>(st.c_reading ? POLLIN : POLLOUT),
                            0,
                        };
                        mapping.emplace_back(i, true);
                    }
                    if (st.s_turn < TURNS) {
                        pfds[nfds++] = pollfd{
                            fds_[st.pair_idx][1],
                            static_cast<short>(st.s_writing ? POLLOUT : POLLIN),
                            0,
                        };
                        mapping.emplace_back(i, false);
                    }
                }
                if (nfds == 0) break;
                const int rc = ::poll(pfds.data(), static_cast<nfds_t>(nfds), 5000);
                if (rc < 0) {
                    if (errno == EINTR) continue;
                    throw std::runtime_error("poll failed");
                }
                for (std::size_t k = 0; k < nfds; ++k) {
                    if (pfds[k].revents == 0) continue;
                    auto& st = states[mapping[k].first];
                    const bool is_client = mapping[k].second;
                    if (is_client) {
                        const int fd = fds_[st.pair_idx][0];
                        if (!st.c_reading) {
                            const ssize_t nwr = ::send(
                                fd, st.c_buf.data() + st.c_off, MSG_BYTES - st.c_off, 0);
                            if (nwr > 0) {
                                st.c_off += static_cast<std::size_t>(nwr);
                                if (st.c_off == MSG_BYTES) {
                                    st.c_off = 0;
                                    st.c_reading = true;
                                }
                            }
                        } else {
                            const ssize_t nrd = ::recv(
                                fd, st.c_buf.data() + st.c_off, MSG_BYTES - st.c_off, 0);
                            if (nrd > 0) {
                                st.c_off += static_cast<std::size_t>(nrd);
                                if (st.c_off == MSG_BYTES) {
                                    st.hash = benchkit::mix64(
                                        st.hash ^
                                        benchkit::fnv1a64(st.c_buf.data(), MSG_BYTES, seed_));
                                    st.c_off = 0;
                                    st.c_reading = false;
                                    ++st.c_turn;
                                    if (st.c_turn < TURNS) {
                                        fill_payload(st.c_buf, seed_, st.pair_idx, st.c_turn);
                                    } else {
                                        pair_hashes_[st.pair_idx] = st.hash;
                                        --active;
                                    }
                                }
                            }
                        }
                    } else {
                        const int fd = fds_[st.pair_idx][1];
                        if (!st.s_writing) {
                            const ssize_t nrd = ::recv(
                                fd, st.s_buf.data() + st.s_off, MSG_BYTES - st.s_off, 0);
                            if (nrd > 0) {
                                st.s_off += static_cast<std::size_t>(nrd);
                                if (st.s_off == MSG_BYTES) {
                                    for (auto& byte : st.s_buf) byte ^= XOR_MASK;
                                    st.s_off = 0;
                                    st.s_writing = true;
                                }
                            }
                        } else {
                            const ssize_t nwr = ::send(
                                fd, st.s_buf.data() + st.s_off, MSG_BYTES - st.s_off, 0);
                            if (nwr > 0) {
                                st.s_off += static_cast<std::size_t>(nwr);
                                if (st.s_off == MSG_BYTES) {
                                    st.s_off = 0;
                                    st.s_writing = false;
                                    ++st.s_turn;
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    std::string column_;
    std::uint64_t seed_;
    std::array<std::array<int, 2>, PAIRS> fds_{};
    std::array<std::uint64_t, PAIRS> pair_hashes_{};
    std::uint64_t expected_digest_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    unipar::configure({.num_threads = WORKER_THREADS, .min_grain = 4096, .max_concurrency = 64});
    (void)StdThreadPool::instance();

    benchkit::Registry reg;
    reg.set_flags(std::string("cxx20-release-t4-") + unipar::simd_target() + "-" +
                  unipar::io::backend());

    const auto with_rust_cols = [](std::initializer_list<std::string> base_cols) {
        std::vector<std::string> cols(base_cols);
#if defined(UNIPAR_HAS_RUST_BENCH)
        cols.insert(cols.begin() + 1, {"rust-unipar/t4", "rayon-tokio/t4"});
#endif
        return cols;
    };

    reg.add_case({
        .id = "simd_dot/2m@t4",
        .operation = "simd_dot",
        .axes = {{"profile", "2m"}},
        .work_units = SimdDotKernel::COUNT * 2 * sizeof(double),
        .unit = "bytes",
        .columns = with_rust_cols({"unipar/t4", "std-pool/t4", "serial/t4"}),
        .prepare = [](std::string_view col, std::uint64_t seed) -> std::unique_ptr<benchkit::Kernel> {
#if defined(UNIPAR_HAS_RUST_BENCH)
            if (is_rust_column(col)) return std::make_unique<RustFfiKernel>(1U, col, seed);
#endif
            return std::make_unique<SimdDotKernel>(col, seed);
        },
    });

    reg.add_case({
        .id = "parallel_for_fine/64k@t4",
        .operation = "parallel_for_fine",
        .axes = {{"profile", "64k"}},
        .work_units = ParallelForFineKernel::COUNT,
        .unit = "items",
        .columns = with_rust_cols({"unipar/t4", "std-pool/t4", "serial/t4"}),
        .prepare = [](std::string_view col, std::uint64_t seed) -> std::unique_ptr<benchkit::Kernel> {
#if defined(UNIPAR_HAS_RUST_BENCH)
            if (is_rust_column(col)) return std::make_unique<RustFfiKernel>(2U, col, seed);
#endif
            return std::make_unique<ParallelForFineKernel>(col, seed);
        },
    });

    reg.add_case({
        .id = "imbalanced_steal/2k@t4",
        .operation = "imbalanced_steal",
        .axes = {{"profile", "2k"}},
        .work_units = 1,
        .unit = "calls",
        .columns = with_rust_cols({"unipar/t4", "std-pool/t4", "serial/t4"}),
        .prepare = [](std::string_view col, std::uint64_t seed) -> std::unique_ptr<benchkit::Kernel> {
#if defined(UNIPAR_HAS_RUST_BENCH)
            if (is_rust_column(col)) return std::make_unique<RustFfiKernel>(3U, col, seed);
#endif
            return std::make_unique<ImbalancedStealKernel>(col, seed);
        },
    });

    reg.add_case({
        .id = "skewed_groupby/128k@t4",
        .operation = "skewed_groupby",
        .axes = {{"profile", "128k"}},
        .work_units = SkewedGroupByKernel::RECORDS,
        .unit = "items",
        .columns = with_rust_cols({"unipar/t4", "std-pool/t4", "serial/t4"}),
        .prepare = [](std::string_view col, std::uint64_t seed) -> std::unique_ptr<benchkit::Kernel> {
#if defined(UNIPAR_HAS_RUST_BENCH)
            if (is_rust_column(col)) return std::make_unique<RustFfiKernel>(4U, col, seed);
#endif
            return std::make_unique<SkewedGroupByKernel>(col, seed);
        },
    });

    reg.add_case({
        .id = "coro_dispatch/8k@t4",
        .operation = "coro_dispatch",
        .axes = {{"profile", "8k"}},
        .work_units = CoroDispatchKernel::COUNT,
        .unit = "items",
        .columns = with_rust_cols({"unipar/t4", "std-pool/t4"}),
        .prepare = [](std::string_view col, std::uint64_t seed) -> std::unique_ptr<benchkit::Kernel> {
#if defined(UNIPAR_HAS_RUST_BENCH)
            if (is_rust_column(col)) return std::make_unique<RustFfiKernel>(5U, col, seed);
#endif
            return std::make_unique<CoroDispatchKernel>(col, seed);
        },
    });

    reg.add_case({
        .id = "async_pingpong/32x32@t4",
        .operation = "async_pingpong",
        .axes = {{"profile", "32x32"}},
        .work_units = 1,
        .unit = "calls",
        .columns = with_rust_cols({"unipar/t4", "std-pool/t4"}),
        .prepare = [](std::string_view col, std::uint64_t seed) -> std::unique_ptr<benchkit::Kernel> {
#if defined(UNIPAR_HAS_RUST_BENCH)
            if (is_rust_column(col)) return std::make_unique<RustFfiKernel>(6U, col, seed);
#endif
            return std::make_unique<AsyncPingPongKernel>(col, seed);
        },
    });

    return reg.run_cli(argc, argv);
}
