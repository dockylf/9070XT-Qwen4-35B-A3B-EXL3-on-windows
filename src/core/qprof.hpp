// Temporary prefill profiling helpers (enabled by QWEN4_QPROF=1 + --no-hip-graph).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

namespace qwen4 {

inline thread_local bool qprof_on = false;
inline thread_local std::unordered_map<std::string, double> qprof_ms;
inline thread_local std::unordered_map<std::string, uint64_t> qprof_n;

inline void qprof_set_enabled(bool on) { qprof_on = on; }

inline void qprof_add(const char* name, double ms) {
    qprof_ms[name] += ms;
    qprof_n[name] += 1;
}

struct QProfScope {
    const char* name;
    hipStream_t stream;
    std::chrono::steady_clock::time_point t0;
    bool on;
    QProfScope(const char* n, hipStream_t s) : name(n), stream(s), on(qprof_on) {
        if (on) {
            (void)hipStreamSynchronize(stream);
            t0 = std::chrono::steady_clock::now();
        }
    }
    ~QProfScope() {
        if (!on) return;
        (void)hipStreamSynchronize(stream);
        qprof_add(name, std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count());
    }
};

inline void qprof_dump_and_clear(const char* tag) {
    if (!qprof_on || qprof_ms.empty()) return;
    std::vector<std::pair<double, std::string>> v;
    double total = 0.0;
    for (const auto& kv : qprof_ms) {
        v.push_back({kv.second, kv.first});
        total += kv.second;
    }
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::printf("[QPROF %s] total=%.1f ms\n", tag, total);
    for (const auto& p : v) {
        const uint64_t n = qprof_n[p.second];
        std::printf("  %-22s %8.1f ms  %6.1f%%  n=%llu\n", p.second.c_str(), p.first,
                    total > 0.0 ? 100.0 * p.first / total : 0.0,
                    static_cast<unsigned long long>(n));
    }
    std::fflush(stdout);
    qprof_ms.clear();
    qprof_n.clear();
}

}  // namespace qwen4
