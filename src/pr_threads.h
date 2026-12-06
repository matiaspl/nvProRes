// SPDX-License-Identifier: LGPL-2.1-or-later
/*
 * Minimal persistent thread pool with a blocking parallel_for.
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace nvpr {

class ThreadPool {
public:
    explicit ThreadPool(int threads)
    {
        if (threads <= 0) threads = (int)std::max(1u, std::thread::hardware_concurrency());
        nthreads_ = threads;
        for (int i = 1; i < threads; i++) workers_.emplace_back([this] { loop(); });
    }
    ~ThreadPool()
    {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    int size() const { return nthreads_; }

    // Calls fn(i) for i in [0, n); blocks until all done.
    void parallel_for(int n, const std::function<void(int)>& fn)
    {
        if (n <= 0) return;
        if (nthreads_ == 1 || n == 1) {
            for (int i = 0; i < n; i++) fn(i);
            return;
        }
        std::unique_lock<std::mutex> lk(m_);
        job_ = &fn;
        count_ = n;
        next_.store(0);
        active_ = (int)workers_.size();
        generation_++;
        lk.unlock();
        cv_.notify_all();
        run();
        lk.lock();
        done_cv_.wait(lk, [this] { return active_ == 0; });
        job_ = nullptr;
    }

private:
    void run()
    {
        for (;;) {
            int i = next_.fetch_add(1);
            if (i >= count_) break;
            (*job_)(i);
        }
    }
    void loop()
    {
        uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            lk.unlock();
            run();
            lk.lock();
            if (--active_ == 0) done_cv_.notify_all();
        }
    }

    int nthreads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(int)>* job_ = nullptr;
    int count_ = 0;
    std::atomic<int> next_{0};
    int active_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

} // namespace nvpr
