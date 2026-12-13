#include "hnsw_core.h"

#include <algorithm>
#include <atomic>
#include <cmath>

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

// Dot product over a fixed dim, AVX2 when the compiler targets it.
inline float dot_product(const float* a, const float* b, int dim) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= dim; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) sum += a[i] * b[i];
    return sum;
#endif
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
    if (!sample) return dot_product(query, vector_of(node), dim_);

    const unsigned long long start = ns_rdtsc();
    const float value = dot_product(query, vector_of(node), dim_);
    distance_cycles_ += static_cast<unsigned long long>(kSampleEvery) * (ns_rdtsc() - start);
    return value;
}

std::vector<std::pair<float, int>> HNSW::search_layer(const float* query,
                                                      const std::vector<int>& entry,
                                                      int ef, int level) const {
    using Item = std::pair<float, int>;  // (distance, node)
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> candidates;
    std::priority_queue<Item> results;
    std::vector<char> visited(levels_of_node_.size(), 0);

    for (int node : entry) {
        if (node < 0 || node >= static_cast<int>(levels_of_node_.size())) continue;
        if (visited[node]) continue;
        visited[node] = 1;
        const float d = distance(query, node);
        candidates.emplace(d, node);
        results.emplace(d, node);
    }
    if (results.empty()) return {};

    while (!candidates.empty()) {
        const auto [dist, node] = candidates.top();
        candidates.pop();
        const float worst = results.top().first;
        if (dist > worst && static_cast<int>(results.size()) >= ef) break;
        const auto& neighbours = links_[level][node];
        for (int neighbour : neighbours) {
            if (visited[neighbour]) continue;
            visited[neighbour] = 1;
            const float nd = distance(query, neighbour);
            if (static_cast<int>(results.size()) < ef || nd < results.top().first) {
                candidates.emplace(nd, neighbour);
                results.emplace(nd, neighbour);
                if (static_cast<int>(results.size()) > ef) results.pop();
            }
        }
    }

    std::vector<Item> out;
    out.reserve(results.size());
    while (!results.empty()) {
        out.push_back(results.top());
        results.pop();
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<int> HNSW::select_neighbours(const float* query,
                                         const std::vector<std::pair<float, int>>& candidates,
                                         int M) const {
    std::vector<int> selected;
    selected.reserve(M);
    for (const auto& [dist, node] : candidates) {
        if (static_cast<int>(selected.size()) >= M) break;
        bool keep = true;
        for (int chosen : selected) {
            if (distance(vector_of(node), chosen) <= dist) {
                keep = false;
                break;
            }
        }
        if (keep) selected.push_back(node);
    }
    if (static_cast<int>(selected.size()) < M) {
        for (const auto& [dist, node] : candidates) {
            if (static_cast<int>(selected.size()) >= M) break;
            if (std::find(selected.begin(), selected.end(), node) == selected.end()) {
                selected.push_back(node);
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
    // Normalise here as the Python core does: every distance is 1 - dot, which
    // is only cosine when both sides are unit length. Callers may pass raw rows.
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
    for (int lc = max_level_; lc > level; --lc) {
        const auto nearest = search_layer(vector_of(node), {ep}, 1, lc);
        if (!nearest.empty()) ep = nearest[0].second;
    }

    for (int lc = std::min(level, max_level_); lc >= 0; --lc) {
        const auto candidates = search_layer(vector_of(node), {ep}, ef_construction_, lc);
        const auto neighbours = select_neighbours(vector_of(node), candidates, M_);
        links_[lc][node] = neighbours;
        const int cap = (lc == 0) ? M0_ : M_;
        for (int neighbour : neighbours) {
            auto& conn = links_[lc][neighbour];
            conn.push_back(node);
            if (static_cast<int>(conn.size()) > cap) {
                std::vector<std::pair<float, int>> scored;
                scored.reserve(conn.size());
                for (int other : conn) {
                    scored.emplace_back(distance(vector_of(neighbour), other), other);
                }
                std::sort(scored.begin(), scored.end());
                links_[lc][neighbour] = select_neighbours(vector_of(neighbour), scored, cap);
            }
        }
        if (!candidates.empty()) ep = candidates[0].second;
    }

    if (level > max_level_) {
        max_level_ = level;
        entry_ = node;
    }
}

std::vector<std::pair<float, int>> HNSW::search_layer_locked(const float* query, int entry,
                                                            int ef, int level) const {
    using Item = std::pair<float, int>;  // (distance, node)
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> candidates;
    std::priority_queue<Item> results;
    std::vector<char> visited(levels_of_node_.size(), 0);

    auto visit = [&](int node) {
        const float d = distance(query, node);
        candidates.emplace(d, node);
        results.emplace(d, node);
    };

    if (entry < 0 || entry >= static_cast<int>(levels_of_node_.size())) return {};
    visited[entry] = 1;
    visit(entry);

    while (!candidates.empty()) {
        const auto [dist, node] = candidates.top();
        candidates.pop();
        const float worst = results.top().first;
        if (dist > worst && static_cast<int>(results.size()) >= ef) break;
        std::vector<int> neighbours;
        {
            std::lock_guard<std::mutex> guard(lock_for(node));
            neighbours = links_[level][node];
        }
        for (int neighbour : neighbours) {
            if (visited[neighbour]) continue;
            visited[neighbour] = 1;
            const float nd = distance(query, neighbour);
            if (static_cast<int>(results.size()) < ef || nd < results.top().first) {
                candidates.emplace(nd, neighbour);
                results.emplace(nd, neighbour);
                if (static_cast<int>(results.size()) > ef) results.pop();
            }
        }
    }

    std::vector<Item> out;
    out.reserve(results.size());
    while (!results.empty()) {
        out.push_back(results.top());
        results.pop();
    }
    std::sort(out.begin(), out.end());
    return out;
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

    for (int lc = top; lc > level; --lc) {
        const auto nearest = search_layer_locked(query, ep, 1, lc);
        if (!nearest.empty()) ep = nearest[0].second;
    }

    for (int lc = std::min(level, top); lc >= 0; --lc) {
        const auto candidates = search_layer_locked(query, ep, ef_construction_, lc);
        const auto neighbours = select_neighbours(query, candidates, M_);
        {
            std::lock_guard<std::mutex> guard(lock_for(node));
            links_[lc][node] = neighbours;
        }
        const int cap = (lc == 0) ? M0_ : M_;
        for (int neighbour : neighbours) {
            std::lock_guard<std::mutex> guard(lock_for(neighbour));
            auto& conn = links_[lc][neighbour];
            conn.push_back(node);
            if (static_cast<int>(conn.size()) > cap) {
                std::vector<std::pair<float, int>> scored;
                scored.reserve(conn.size());
                for (int other : conn) {
                    scored.emplace_back(distance(vector_of(neighbour), other), other);
                }
                std::sort(scored.begin(), scored.end());
                links_[lc][neighbour] = select_neighbours(vector_of(neighbour), scored, cap);
            }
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

void HNSW::add_batch_parallel(const float* rows, int n, int threads) {
    if (n <= 0) return;
    int workers = threads > 0 ? threads : static_cast<int>(std::thread::hardware_concurrency());
    if (workers < 1) workers = 1;
    if (workers == 1 || n < kParallelMinVectors) {
        add_batch(rows, n);
        return;
    }

    const int base = size();
    // Levels are drawn in row order before any thread starts, so the level law
    // and the Python core's sequence stay aligned.
    std::vector<int> levels(static_cast<size_t>(n));
    int top_level = -1;
    for (int i = 0; i < n; ++i) {
        levels[static_cast<size_t>(i)] = random_level();
        top_level = std::max(top_level, levels[static_cast<size_t>(i)]);
    }

    // Insert in descending level order (ties keep row order). A node links only
    // up to the highest level the graph has reached so far, so threads that run
    // before the first high-level node see a flat graph and drop their upper
    // layers. Highest first makes every node link at all of its levels, which
    // recovers the recall the row-order parallel build lost. Node ids stay
    // base + row, so the external ids and level law are unchanged.
    std::vector<int> order(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return levels[static_cast<size_t>(a)] > levels[static_cast<size_t>(b)];
    });

    // Grow every shared structure before the threads start: no vector may
    // reallocate while another thread holds a reference into it.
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
        // The highest-level node seeds the entry point; then everyone else
        // links in. It has the batch's top level, so nothing is skipped.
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

    // Layers above the entry point's level were only reserved, never linked;
    // trim them so the layer count matches the sequential build.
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

}  // namespace neuralsearch
