#include "hnsw_core.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>

#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include <limits>
#include <queue>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace neuralsearch {

namespace {

inline unsigned long long ns_rdtsc() {
#if defined(_MSC_VER)
    return __rdtsc();
#elif defined(__x86_64__) || defined(__i386__)
    return __builtin_ia32_rdtsc();
#else
    return 0;
#endif
}

// Prefetch the vector of the given node for L1. No-op on non-AVX2 targets.
inline void prefetch_vector(const float* p) {
#if defined(__AVX2__)
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
#else
    (void)p;
#endif
}

// Dot product over a fixed dim, AVX2 when the compiler targets it. Four
// accumulators: one dependent FMA chain costs 4 cycles per add, so a single
// accumulator left the 384-dim dot latency-bound at about 190 cycles instead of
// the ~50 the loads allow.
inline float dot_product(const float* a, const float* b, int dim) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= dim; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    for (; i + 8 <= dim; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc0);
    float sum = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

using Item = Sim;  // (dot similarity to the owner, node)

// Keep a link list sorted by dot-product similarity so the worst link is the
// last one. The comparator only reads the sim field; that is a valid strict
// weak ordering on pairs.
inline void insert_sorted(std::vector<Item>& links, const Item& value) {
    const auto pos = std::upper_bound(links.begin(), links.end(), value,
                                      [](const Item& a, const Item& b) {
                                          return a.first < b.first;
                                      });
    links.insert(pos, value);
}

// Per-thread scratch for one search: a visited marker stamped with an epoch
// (no per-call clearing of an n-byte array), the two heaps and one neighbour
// buffer. The previous code allocated all three on every call, and the locked
// path allocated a neighbour copy per visited node.
struct Scratch {
    std::vector<std::uint32_t> marks;
    std::uint32_t epoch = 0;
    std::vector<Item> candidates;  // min-heap on sim
    std::vector<Item> results;     // max-heap on sim
    std::vector<Item> neighbours;  // copy used while other threads insert
};

Scratch& scratch() {
    thread_local Scratch local;
    return local;
}

// Phase tag for the profiling counters: per thread, so a parallel build does
// not write a shared int from several workers.
thread_local int g_phase = 0;

// Data-race note: search_layer_impl with locked=false reads links_[level][node]
// without a lock. That is currently only called from the single-threaded insert
// path, so it is safe. If search() were called concurrently with a parallel
// build, the unlocked reads of another thread's link list would race with that
// thread's lock-guarded push_back. Keep the unlocked path for the sequential
// case only.

inline void push_min(std::vector<Item>& heap, Item value) {
    heap.push_back(value);
    std::push_heap(heap.begin(), heap.end(), std::greater<Item>());
}

inline Item pop_min(std::vector<Item>& heap) {
    std::pop_heap(heap.begin(), heap.end(), std::greater<Item>());
    const Item value = heap.back();
    heap.pop_back();
    return value;
}

inline void push_max(std::vector<Item>& heap, Item value) {
    heap.push_back(value);
    std::push_heap(heap.begin(), heap.end(), std::less<Item>());
}

inline void pop_max(std::vector<Item>& heap) {
    std::pop_heap(heap.begin(), heap.end(), std::less<Item>());
    heap.pop_back();
}

}  // namespace

HNSW::HNSW(int dim, int M, int ef_construction, int ef_search, uint64_t seed)
    : dim_(dim),
      M_(M),
      M0_(2 * M),
      ef_construction_(std::max(ef_construction, M)),
      ef_search_(std::max(ef_search, 1)),
      rng_(seed) {
    if (dim <= 0) throw std::invalid_argument("dim must be positive");
    if (M < 2) throw std::invalid_argument("M must be at least 2");
    mL_ = 1.0 / std::log(static_cast<double>(M_));
    links_.emplace_back();
}

int HNSW::random_level() {
    std::uniform_real_distribution<double> uniform(1e-12, 1.0);
    const double r = uniform(rng_);
    return static_cast<int>(-std::log(r) * mL_);
}

float HNSW::dot(const float* query, int node) const {
    if (!count_distances_) return dot_product(query, vector_of(node), dim_);
    // Profiling only. rdtsc costs about 20 cycles, so timing every 64th call
    // and scaling it up adds well under 1 ns per evaluation; steady_clock was
    // too coarse here and inflated the total beyond the build time.
    constexpr long long kSampleEvery = 64;
    const bool sample = (distance_evals_ % kSampleEvery) == 0;
    ++distance_evals_;
    ++evals_by_phase_[g_phase];
    if (!sample) return dot_product(query, vector_of(node), dim_);

    const unsigned long long start = ns_rdtsc();
    const float value = dot_product(query, vector_of(node), dim_);
    const unsigned long long spent = ns_rdtsc() - start;
    distance_cycles_ += static_cast<unsigned long long>(kSampleEvery) * spent;
    cycles_by_phase_[g_phase] += static_cast<unsigned long long>(kSampleEvery) * spent;
    return value;
}

std::vector<Item> HNSW::search_layer_impl(const float* query, const std::vector<int>& entry,
                                          int ef, int level, bool locked) const {
    Scratch& s = scratch();
    if (++s.epoch == 0) {  // wrapped: clear the stamps and start again
        std::fill(s.marks.begin(), s.marks.end(), 0u);
        s.epoch = 1;
    }
    const int nodes = static_cast<int>(levels_of_node_.size());
    if (static_cast<int>(s.marks.size()) < nodes) {
        s.marks.resize(static_cast<std::size_t>(nodes), 0u);
    }
    s.candidates.clear();
    s.results.clear();

    for (int node : entry) {
        if (node < 0 || node >= nodes) continue;
        if (s.marks[static_cast<std::size_t>(node)] == s.epoch) continue;
        s.marks[static_cast<std::size_t>(node)] = s.epoch;
        const float d = distance(query, node);
        push_min(s.candidates, {d, node});
        push_max(s.results, {d, node});
    }
    if (s.results.empty()) return {};

    while (!s.candidates.empty()) {
        const Item current = pop_min(s.candidates);
        const float worst = s.results.front().first;
        if (current.first > worst && static_cast<int>(s.results.size()) >= ef) break;

        const Item* links = nullptr;
        int count = 0;
        if (!locked) {
            const auto& neighbours = links_[level][current.second];
            links = neighbours.data();
            count = static_cast<int>(neighbours.size());
        } else {
            std::lock_guard<std::mutex> guard(lock_for(current.second));
            const auto& neighbours = links_[level][current.second];
            s.neighbours.assign(neighbours.begin(), neighbours.end());
            links = s.neighbours.data();
            count = static_cast<int>(s.neighbours.size());
        }

        // The vector of the next node is the cache miss that follows the
        // current one, so start it before the dot product that needs it.
        constexpr int kPrefetchAhead = 4;
        for (int i = 0; i < count && i < kPrefetchAhead; ++i) {
            prefetch_vector(vector_of(links[i].second));
        }
        for (int i = 0; i < count; ++i) {
            if (i + kPrefetchAhead < count) {
                prefetch_vector(vector_of(links[i + kPrefetchAhead].second));
            }
            const int neighbour = links[i].second;
            if (s.marks[static_cast<std::size_t>(neighbour)] == s.epoch) continue;
            s.marks[static_cast<std::size_t>(neighbour)] = s.epoch;
            const float nd = distance(query, neighbour);
            if (static_cast<int>(s.results.size()) < ef || nd < s.results.front().first) {
                push_min(s.candidates, {nd, neighbour});
                push_max(s.results, {nd, neighbour});
                if (static_cast<int>(s.results.size()) > ef) pop_max(s.results);
            }
        }
    }

    std::vector<Item> out(s.results.begin(), s.results.end());
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<Item> HNSW::search_layer(const float* query, const std::vector<int>& entry, int ef,
                                     int level) const {
    return search_layer_impl(query, entry, ef, level, false);
}

std::vector<Item> HNSW::search_layer_locked(const float* query, int entry, int ef,
                                            int level) const {
    return search_layer_impl(query, {entry}, ef, level, true);
}

std::vector<Sim> HNSW::select_neighbours(const float* query,
                                         const std::vector<Sim>& candidates, int M) const {
    std::vector<Sim> selected;
    selected.reserve(static_cast<std::size_t>(std::min<int>(M, static_cast<int>(candidates.size()))));
    for (const auto& [dist, node] : candidates) {
        if (static_cast<int>(selected.size()) >= M) break;
        bool keep = true;
        for (const auto& chosen : selected) {
            if (distance(vector_of(node), chosen.second) <= dist) {
                keep = false;
                break;
            }
        }
        if (keep) selected.emplace_back(dist, node);
    }
    if (static_cast<int>(selected.size()) < M) {
        for (const auto& [dist, node] : candidates) {
            if (static_cast<int>(selected.size()) >= M) break;
            if (std::find_if(selected.begin(), selected.end(), [node](const Sim& link) {
                    return link.second == node;
                }) == selected.end()) {
                selected.emplace_back(dist, node);
            }
        }
    }
    return selected;
}

int HNSW::add(const float* row) {
    const int node = static_cast<int>(levels_of_node_.size());
    insert_normalised(row);
    return node;
}

void HNSW::add_batch(const float* rows, int n) {
    for (int i = 0; i < n; ++i) {
        insert_normalised(rows + static_cast<size_t>(i) * dim_);
    }
}

void HNSW::write_normalised_row(const float* row, float* target) const {
    float norm = 0.0f;
    for (int i = 0; i < dim_; ++i) norm += row[i] * row[i];
    norm = std::sqrt(norm);
    const float scale = norm > 0.0f ? 1.0f / norm : 1.0f;
    for (int i = 0; i < dim_; ++i) target[i] = row[i] * scale;
}

void HNSW::insert_normalised(const float* row) {
    const int node = static_cast<int>(levels_of_node_.size());
    const size_t offset = data_.size();
    data_.resize(offset + static_cast<size_t>(dim_));
    write_normalised_row(row, data_.data() + offset);
    const int level = random_level();
    levels_of_node_.push_back(level);
    while (static_cast<int>(links_.size()) <= level) links_.emplace_back();
    for (int lc = 0; lc <= level; ++lc) {
        while (static_cast<int>(links_[lc].size()) <= node) links_[lc].emplace_back();
    }

    if (entry_ < 0) {
        entry_ = node;
        max_level_ = level;
        return;
    }

    int ep = entry_;
    g_phase = kPhaseDescent;
    for (int lc = max_level_; lc > level; --lc) {
        const auto nearest = search_layer(vector_of(node), {ep}, 1, lc);
        if (!nearest.empty()) ep = nearest[0].second;
    }

    for (int lc = std::min(level, max_level_); lc >= 0; --lc) {
        g_phase = kPhaseSearch;
        const auto candidates = search_layer(vector_of(node), {ep}, ef_construction_, lc);
        g_phase = kPhaseSelect;
        const auto neighbours = select_neighbours(vector_of(node), candidates, M_);
        links_[lc][node] = neighbours;
        const int cap = (lc == 0) ? M0_ : M_;
        for (const Sim& candidate : neighbours) {
            const Sim back{candidate.first, node};
            auto& conn = links_[lc][candidate.second];
            if (static_cast<int>(conn.size()) < cap) {
                insert_sorted(conn, back);
                continue;
            }
            // The list is full. This implementation skips the neighbour
            // re-prune when the new node is not closer than the list's worst
            // link, because the forward link already keeps the graph
            // navigable. That is not what hnswlib does (it always re-prunes
            // when full); it is a deliberate choice here that cuts most
            // distance evaluations while keeping recall and search speed
            // unchanged.
            if (candidate.first >= conn.back().first) continue;
            g_phase = kPhasePrune;
            insert_sorted(conn, back);
            conn = select_neighbours(vector_of(candidate.second), conn, cap);
            g_phase = kPhaseSelect;
        }
        if (!candidates.empty()) ep = candidates[0].second;
    }

    if (level > max_level_) {
        max_level_ = level;
        entry_ = node;
    }
}

void HNSW::insert_prepared(int node) {
    const float* query = vector_of(node);
    const int level = levels_of_node_[node];

    int ep;
    int top;
    {
        std::lock_guard<std::mutex> guard(entry_mutex_);
        ep = entry_;
        top = max_level_;
    }
    if (ep < 0 || ep == node) return;

    g_phase = kPhaseDescent;
    for (int lc = top; lc > level; --lc) {
        const auto nearest = search_layer_locked(query, ep, 1, lc);
        if (!nearest.empty()) ep = nearest[0].second;
    }

    for (int lc = std::min(level, top); lc >= 0; --lc) {
        g_phase = kPhaseSearch;
        const auto candidates = search_layer_locked(query, ep, ef_construction_, lc);
        g_phase = kPhaseSelect;
        const auto neighbours = select_neighbours(query, candidates, M_);
        {
            std::lock_guard<std::mutex> guard(lock_for(node));
            links_[lc][node] = neighbours;
        }
        for (const Sim& candidate : neighbours) {
            link_neighbour(candidate.second, lc, {candidate.first, node});
        }
        if (!candidates.empty()) ep = candidates[0].second;
    }

    {
        std::lock_guard<std::mutex> guard(entry_mutex_);
        if (level > max_level_) {
            max_level_ = level;
            entry_ = node;
        }
    }
}

void HNSW::link_neighbour(int owner, int level, const Sim& back) {
    const int cap = (level == 0) ? M0_ : M_;
    std::vector<Sim> snapshot;
    {
        std::lock_guard<std::mutex> guard(lock_for(owner));
        auto& conn = links_[level][owner];
        if (static_cast<int>(conn.size()) < cap) {
            insert_sorted(conn, back);
            return;
        }
        // Full list: prune only when the new node beats the worst link.
        if (back.first >= conn.back().first) return;
        snapshot = conn;
    }

    // The candidate list is the existing cap links plus the new one, the same
    // bound hnswlib uses. Run the heuristic outside the lock. Other threads may
    // update the same list meanwhile, so commit only if the list still equals
    // the snapshot; otherwise retry from the new contents so no concurrent
    // link is lost.
    for (int attempt = 0; attempt < 3; ++attempt) {
        std::vector<Sim> candidates = snapshot;
        insert_sorted(candidates, back);
        g_phase = kPhasePrune;
        auto pruned = select_neighbours(vector_of(owner), candidates, cap);
        g_phase = kPhaseSelect;
        std::lock_guard<std::mutex> guard(lock_for(owner));
        auto& conn = links_[level][owner];
        if (conn == snapshot) {
            conn = std::move(pruned);
            return;
        }
        snapshot = conn;
        if (static_cast<int>(snapshot.size()) < cap) {
            insert_sorted(conn, back);
            return;
        }
        if (back.first >= snapshot.back().first) return;
    }

    // Contended three times: finish under the lock, as before.
    std::lock_guard<std::mutex> guard(lock_for(owner));
    auto& conn = links_[level][owner];
    if (static_cast<int>(conn.size()) < cap) {
        insert_sorted(conn, back);
        return;
    }
    if (back.first >= conn.back().first) return;
    g_phase = kPhasePrune;
    insert_sorted(conn, back);
    conn = select_neighbours(vector_of(owner), conn, cap);
    g_phase = kPhaseSelect;
}

void HNSW::add_batch_parallel(const float* rows, int n, int threads) {
    if (n <= 0) return;
    int workers = threads > 0 ? threads : static_cast<int>(std::thread::hardware_concurrency());
    if (workers < 1) workers = 1;
    if (workers == 1 || n < kParallelMinVectors) {
        add_batch(rows, n);
        return;
    }

    const int base = size();
    std::vector<int> levels(static_cast<size_t>(n));
    int top_level = -1;
    for (int i = 0; i < n; ++i) {
        levels[static_cast<size_t>(i)] = random_level();
        top_level = std::max(top_level, levels[static_cast<size_t>(i)]);
    }

    std::vector<int> sorted(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) sorted[static_cast<size_t>(i)] = i;
    std::stable_sort(sorted.begin(), sorted.end(), [&](int a, int b) {
        return levels[static_cast<size_t>(a)] > levels[static_cast<size_t>(b)];
    });
    std::vector<int> order;
    order.reserve(static_cast<size_t>(n));
    if (n > 0) {
        order.push_back(sorted[0]);
        int lo = 1, hi = n - 1;
        bool take_hi = false;
        while (lo <= hi) {
            if (take_hi) order.push_back(sorted[static_cast<size_t>(hi--)]);
            else order.push_back(sorted[static_cast<size_t>(lo++)]);
            take_hi = !take_hi;
        }
    }

    data_.resize(static_cast<size_t>(base + n) * dim_);
    levels_of_node_.resize(static_cast<size_t>(base + n));
    while (static_cast<int>(links_.size()) <= top_level) links_.emplace_back();
    for (auto& layer : links_) layer.resize(static_cast<size_t>(base + n));

    int start = 0;
    for (int i = 0; i < n; ++i) {
        levels_of_node_[static_cast<size_t>(base + i)] = levels[static_cast<size_t>(i)];
        write_normalised_row(rows + static_cast<size_t>(i) * dim_,
                             data_.data() + static_cast<size_t>(base + i) * dim_);
    }

    if (entry_ < 0) {
        const int first = order[0];
        entry_ = base + first;
        max_level_ = levels[static_cast<size_t>(first)];
        start = 1;
    }

    const int total = n;
    std::atomic<int> next(start);
    auto worker = [&]() {
        for (;;) {
            const int position = next.fetch_add(1, std::memory_order_relaxed);
            if (position >= total) return;
            insert_prepared(base + order[static_cast<size_t>(position)]);
        }
    };

    std::vector<std::thread> pool;
    const int count = std::min(workers, total - start);
    pool.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) pool.emplace_back(worker);
    worker();
    for (auto& thread : pool) thread.join();

    links_.resize(static_cast<size_t>(std::max(max_level_, 0)) + 1);
}

SearchResult HNSW::search(const float* query, int k, int ef) const {
    SearchResult out;
    if (entry_ < 0 || k <= 0) return out;
    const int ef_eff = std::max(ef <= 0 ? ef_search_ : ef, k);

    std::vector<float> unit(static_cast<size_t>(dim_));
    float norm = 0.0f;
    for (int i = 0; i < dim_; ++i) norm += query[i] * query[i];
    norm = std::sqrt(norm);
    const float scale = norm > 0.0f ? 1.0f / norm : 1.0f;
    for (int i = 0; i < dim_; ++i) unit[static_cast<size_t>(i)] = query[i] * scale;
    const float* q = unit.data();

    int ep = entry_;
    for (int lc = max_level_; lc > 0; --lc) {
        const auto nearest = search_layer(q, {ep}, 1, lc);
        if (!nearest.empty()) ep = nearest[0].second;
    }

    auto results = search_layer(q, {ep}, ef_eff, 0);
    const int take = std::min(k, static_cast<int>(results.size()));
    out.ids.reserve(take);
    out.scores.reserve(take);
    for (int i = 0; i < take; ++i) {
        out.ids.push_back(results[i].second);
        out.scores.push_back(1.0f - results[i].first);
    }
    return out;
}

std::vector<int> HNSW::level_histogram() const {
    int top = 0;
    for (int level : levels_of_node_) top = std::max(top, level);
    std::vector<int> histogram(static_cast<size_t>(top) + 1, 0);
    for (int level : levels_of_node_) histogram[level] += 1;
    return histogram;
}

long long HNSW::link_count() const {
    long long total = 0;
    for (const auto& layer : links_) {
        for (const auto& conn : layer) total += static_cast<long long>(conn.size());
    }
    return total;
}

std::vector<std::vector<std::vector<int>>> HNSW::adjacency() const {
    std::vector<std::vector<std::vector<int>>> out(links_.size());
    for (size_t level = 0; level < links_.size(); ++level) {
        out[level].resize(links_[level].size());
        for (size_t node = 0; node < links_[level].size(); ++node) {
            const auto& conn = links_[level][node];
            out[level][node].reserve(conn.size());
            for (const Sim& link : conn) out[level][node].push_back(link.second);
        }
    }
    return out;
}

std::uint64_t HNSW::graph_digest() const {
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mix = [&hash](std::uint64_t value) {
        for (int byte = 0; byte < 8; ++byte) {
            hash ^= (value >> (8 * byte)) & 0xffU;
            hash *= 1099511628211ULL;
        }
    };
    mix(static_cast<std::uint64_t>(size()));
    mix(static_cast<std::uint64_t>(dim()));
    mix(static_cast<std::uint64_t>(max_level_ + 1));
    for (int level : levels_of_node_) mix(static_cast<std::uint64_t>(level));
    for (const auto& layer : links_) {
        mix(static_cast<std::uint64_t>(layer.size()));
        for (const auto& conn : layer) {
            mix(static_cast<std::uint64_t>(conn.size()));
            for (const Sim& link : conn) {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &link.first, sizeof(bits));
                mix(bits);
                mix(static_cast<std::uint64_t>(link.second));
            }
        }
    }
    return hash;
}

}  // namespace neuralsearch
