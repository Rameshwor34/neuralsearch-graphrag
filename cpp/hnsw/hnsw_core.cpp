#include "hnsw_core.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace neuralsearch {

namespace {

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
    return dot_product(query, vector_of(node), dim_);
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

void HNSW::insert_normalised(const float* row) {
    const int node = static_cast<int>(levels_of_node_.size());
    // Normalise here as the Python core does: every distance is 1 - dot, which
    // is only cosine when both sides are unit length. Callers may pass raw rows.
    const size_t offset = data_.size();
    data_.resize(offset + static_cast<size_t>(dim_));
    float norm = 0.0f;
    for (int i = 0; i < dim_; ++i) norm += row[i] * row[i];
    norm = std::sqrt(norm);
    const float scale = norm > 0.0f ? 1.0f / norm : 1.0f;
    float* target = data_.data() + offset;
    for (int i = 0; i < dim_; ++i) target[i] = row[i] * scale;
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
