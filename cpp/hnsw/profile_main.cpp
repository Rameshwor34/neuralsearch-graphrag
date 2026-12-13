// Standalone profiling binary for the HNSW insert path.
//
// Builds the same fixed synthetic corpus the Python benchmarks use and prints
// wall time, distance-evaluation counts and the CPU cycles spent in those
// distance evaluations, so the build can be split into distance work and the
// rest before it is optimised. Built only when NS_BUILD_PROFILE=ON.
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "hnsw_core.h"

namespace {

double now_s() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

unsigned long long rdtsc_now() {
#if defined(_MSC_VER)
    return __rdtsc();
#else
    return 0;
#endif
}

// Cycles are converted to seconds with a QPC-calibrated rate on this machine.
double cycles_per_second() {
    const double t0 = now_s();
    const unsigned long long c0 = rdtsc_now();
    while (now_s() - t0 < 0.05) {
    }
    const unsigned long long c1 = rdtsc_now();
    return static_cast<double>(c1 - c0) / (now_s() - t0);
}

}  // namespace

int main(int argc, char** argv) {
    constexpr int dim = 384;
    constexpr int n = 5183;
    constexpr int M = 32;
    constexpr int ef_construction = 200;
    const int threads = argc > 1 ? std::atoi(argv[1]) : 1;

    std::mt19937_64 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> data(static_cast<size_t>(n) * dim);
    for (auto& x : data) x = dist(rng);

    const double rate = cycles_per_second();

    neuralsearch::HNSW hnsw(dim, M, ef_construction, 64, 42);
    hnsw.set_threads(threads);
    hnsw.set_count_distances(true);

    const double t0 = now_s();
    hnsw.add_batch(data.data(), n);
    const double build_s = now_s() - t0;

    const long long evals = hnsw.distance_evals();
    const double distance_s = static_cast<double>(hnsw.distance_cycles()) / rate;

    std::cout << "cpp_build_s " << build_s << "\n";
    std::cout << "cpp_threads " << threads << "\n";
    std::cout << "cpp_size " << hnsw.size() << "\n";
    std::cout << "cpp_levels " << hnsw.levels() << "\n";
    std::cout << "cpp_links " << hnsw.link_count() << "\n";
    std::cout << "cpp_distance_evals " << evals << "\n";
    std::cout << "cpp_distance_s " << distance_s << "\n";
    std::cout << "cpp_distance_share " << distance_s / build_s << "\n";
    return 0;
}
