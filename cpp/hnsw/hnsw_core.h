// HNSW core: hierarchical navigable small world graph (Malkov & Yashunin, 2016).
// Mirrors src/neuralsearch/hnsw/python_hnsw.py so the two implementations can be
// compared point for point in the benchmark tables.
#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace neuralsearch {

struct SearchResult {
    std::vector<int> ids;
    std::vector<float> scores;
};

class HNSW {
public:
    HNSW(int dim, int M, int ef_construction, int ef_search, uint64_t seed);

    // Insert one row (already L2-normalised by the caller).
    int add(const float* row);
    void add_batch(const float* rows, int n);

    SearchResult search(const float* query, int k, int ef) const;

    // Diagnostics.
    std::vector<int> level_histogram() const;
    int levels() const { return static_cast<int>(links_.size()); }
    int max_level() const { return max_level_; }
    int size() const { return static_cast<int>(levels_of_node_.size()); }
    int dim() const { return dim_; }
    long long link_count() const;
    double ef_construction() const { return ef_construction_; }
    void set_ef_search(int ef) { ef_search_ = ef; }
    int ef_search() const { return ef_search_; }
    int M() const { return M_; }

private:
    float dot(const float* query, int node) const;
    float distance(const float* query, int node) const { return 1.0f - dot(query, node); }

    std::vector<std::pair<float, int>> search_layer(const float* query,
                                                    const std::vector<int>& entry,
                                                    int ef, int level) const;
    std::vector<int> select_neighbours(const float* query,
                                       const std::vector<std::pair<float, int>>& candidates,
                                       int M) const;
    int random_level();
    void insert_normalised(const float* row);
    const float* vector_of(int node) const { return data_.data() + static_cast<size_t>(node) * dim_; }

    int dim_;
    int M_;
    int M0_;
    int ef_construction_;
    int ef_search_;
    double mL_;
    std::mt19937_64 rng_;

    std::vector<float> data_;              // n * dim
    std::vector<int> levels_of_node_;      // top level per node
    std::vector<std::vector<std::vector<int>>> links_;  // links_[level][node]
    int entry_ = -1;
    int max_level_ = -1;
};

}  // namespace neuralsearch
