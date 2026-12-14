// Standalone profiling binary for the HNSW insert path.
//
// With no data file it builds the fixed synthetic corpus the Python benchmarks
// use. With a .npy matrix (float32, C order) it builds that, so the profile can
// run on the real SciFact vectors instead of uniform random ones.
//
// It prints wall time, distance-evaluation counts and CPU cycles spent in them,
// split by phase (upper-layer descent, linking search, new-node select,
// neighbour re-prune). Built only when NS_BUILD_PROFILE=ON.
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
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
#elif defined(__x86_64__) || defined(__i386__)
    return __builtin_ia32_rdtsc();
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

    // Minimal .npy reader: only the float32 C-order 2-D case is needed here.
    bool load_npy(const std::string& path, std::vector<float>& values, int& rows, int& cols) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        char magic[8] = {0};
        in.read(magic, 6);
        if (std::strncmp(magic, "\x93NUMPY", 6) != 0) return false;
        unsigned char version[2] = {0, 0};
        in.read(reinterpret_cast<char*>(version), 2);
        std::uint32_t header_len = 0;
        if (version[0] == 1) {
            unsigned char len[2] = {0, 0};
            in.read(reinterpret_cast<char*>(len), 2);
            header_len = static_cast<std::uint32_t>(len[0]) | (static_cast<std::uint32_t>(len[1]) << 8);
        } else {
            in.read(reinterpret_cast<char*>(&header_len), 4);
        }
        std::string header(header_len, '\0');
        in.read(&header[0], static_cast<std::streamsize>(header_len));
        // Reject fortran-order arrays: we only handle C-order here. The key is
        // always present, so test its value; matching the key rejected every
        // file, including the cached C-order SciFact vectors.
        if (header.find("'fortran_order': True") != std::string::npos) return false;
        if (header.find("'<f4'") == std::string::npos) return false;

        const std::size_t shape = header.find("'shape':");
        if (shape == std::string::npos) return false;
        const std::size_t open = header.find('(', shape);
        const std::size_t comma = header.find(',', open);
        const std::size_t close = header.find(')', comma);
        if (open == std::string::npos || comma == std::string::npos || close == std::string::npos) {
            return false;
        }
        rows = std::atoi(header.substr(open + 1, comma - open - 1).c_str());
        cols = std::atoi(header.substr(comma + 1, close - comma - 1).c_str());
        if (rows <= 0 || cols <= 0) return false;

        values.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
        in.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(values.size() * sizeof(float)));
        return static_cast<bool>(in);
    }

}  // namespace

int main(int argc, char** argv) {
    constexpr int kDefaultDim = 384;
    constexpr int kDefaultN = 5183;
    constexpr int M = 32;
    constexpr int ef_construction = 200;
    const int threads = argc > 1 ? std::atoi(argv[1]) : 1;
    const std::string path = argc > 2 ? argv[2] : std::string();
    const bool count = argc > 3 ? std::atoi(argv[3]) != 0 : true;

    int dim = kDefaultDim;
    int n = kDefaultN;
    std::vector<float> data;
    if (!path.empty()) {
        if (!load_npy(path, data, n, dim)) {
            std::cerr << "cannot read " << path << " as a float32 .npy matrix\n";
            return 1;
        }
    } else {
        std::mt19937_64 rng(42);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        data.resize(static_cast<std::size_t>(n) * dim);
        for (auto& x : data) x = dist(rng);
    }

    const double rate = cycles_per_second();

    neuralsearch::HNSW hnsw(dim, M, ef_construction, 64, 42);
    hnsw.set_threads(threads);
    hnsw.set_count_distances(count);

    const double t0 = now_s();
    hnsw.add_batch(data.data(), n);
    const double build_s = now_s() - t0;

    const long long evals = hnsw.distance_evals();
    const double distance_s = static_cast<double>(hnsw.distance_cycles()) / rate;

    std::cout << "cpp_build_s " << build_s << "\n";
    std::cout << "cpp_threads " << threads << "\n";
    std::cout << "cpp_vectors " << n << "\n";
    std::cout << "cpp_dim " << dim << "\n";
    std::cout << "cpp_size " << hnsw.size() << "\n";
    std::cout << "cpp_levels " << hnsw.levels() << "\n";
    std::cout << "cpp_links " << hnsw.link_count() << "\n";
    std::cout << "cpp_distance_evals " << evals << "\n";
    std::cout << "cpp_distance_s " << distance_s << "\n";
    std::cout << "cpp_distance_share " << distance_s / build_s << "\n";

    std::cout << "cpp_counting " << (count ? 1 : 0) << "\n";

    const char* phase_names[neuralsearch::HNSW::kPhaseCount] = {"descent", "search", "select",
                                                               "prune"};
    for (int phase = 0; phase < neuralsearch::HNSW::kPhaseCount; ++phase) {
        const long long phase_evals = hnsw.evals_in_phase(phase);
        const double phase_s = static_cast<double>(hnsw.cycles_in_phase(phase)) / rate;
        std::cout << "cpp_evals_" << phase_names[phase] << " " << phase_evals << "\n";
        std::cout << "cpp_share_evals_" << phase_names[phase] << " "
                  << (evals > 0 ? static_cast<double>(phase_evals) / static_cast<double>(evals) : 0.0)
                  << "\n";
        std::cout << "cpp_s_" << phase_names[phase] << " " << phase_s << "\n";
        std::cout << "cpp_share_s_" << phase_names[phase] << " " << phase_s / build_s << "\n";
    }
    return 0;
}
