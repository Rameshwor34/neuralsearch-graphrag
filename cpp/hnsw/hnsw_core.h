// HNSW core: hierarchical navigable small world graph (Malkov & Yashunin, 2016).
// Mirrors src/neuralsearch/hnsw/python_hnsw.py so the two implementations can be
// compared point for point in the benchmark tables.
#pragma once

#include <cstdint>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace neuralsearch {

struct SearchResult {
    std::vector<int> ids;
    std::vector<float> scores;
};

// A link stored with its dot-product similarity to the owning node, so the
// lists stay sorted and a neighbour can be tested against its worst link
// without a distance evaluation. Stored value is the dot product (cosine
// similarity), not 1 - dot; the ordering and the prune skip below all use
// that value.
using Sim = std::pair<float, int>;  // (dot similarity to the owner, node)

class HNSW {
public:
    HNSW(int dim, int M, int ef_construction, int ef_search, uint64_t seed);

    // Insert one row (already L2-normalised by the caller).
    int add(const float* row);
    void add_batch(const float* rows, int n);

    // Parallel batch insert with per-node locks. threads <= 0 picks the
    // hardware concurrency. Small batches stay sequential: the lock traffic is
    // not worth it below kParallelMinVectors. The batch inserts highest-level
    // nodes first, so each node links at all of its levels; that keeps recall
    // within a rounding step of the sequential build.
    void add_batch_parallel(const float* rows, int n, int threads);
    void set_threads(int threads) { threads_ = threads; }
    int threads() const { return threads_; }

    // Distance-evaluation counter for profiling. Off by default so the timed
    // builds pay nothing; the standalone profile binary turns it on.
    void set_count_distances(bool on) { count_distances_ = on; }
    long long distance_evals() const { return distance_evals_; }
    unsigned long long distance_cycles() const { return distance_cycles_; }

    // Where the distance work happens: descending through the upper layers,
    // searching at the linking levels, picking the new node's links, and
    // re-pruning a neighbour's full link list. Counters only fill when
    // set_count_distances(true); they are not atomic, so read them at 1 thread.
    enum Phase { kPhaseDescent = 0, kPhaseSearch = 1, kPhaseSelect = 2, kPhasePrune = 3,
                 kPhaseCount = 4 };
    long long evals_in_phase(int phase) const { return evals_by_phase_[phase]; }
    unsigned long long cycles_in_phase(int phase) const { return cycles_by_phase_[phase]; }

    SearchResult search(const float* query, int k, int ef) const;

    // Diagnostics.
    std::vector<int> level_histogram() const;
    int levels() const { return static_cast<int>(links_.size()); }
    int max_level() const { return max_level_; }
    int size() const { return static_cast<int>(levels_of_node_.size()); }
    int dim() const { return dim_; }
    long long link_count() const;
    // Copy of every link list as node ids, links_[level][node]. Used by tests
    // that compare graph shape, not just recall.
    std::vector<std::vector<std::vector<int>>> adjacency() const;
    // FNV-1a hash over levels, link lists and the stored similarities. Two
    // builds that produced the same graph return the same digest.
    std::uint64_t graph_digest() const;
    double ef_construction() const { return ef_construction_; }
    void set_ef_search(int ef) { ef_search_ = ef; }
    int ef_search() const { return ef_search_; }
    int M() const { return M_; }

    static constexpr int kParallelMinVectors = 1024;

private:
    float dot(const float* query, int node) const;
    float distance(const float* query, int node) const { return 1.0f - dot(query, node); }

    // One search implementation for both paths; locked=true copies each
    // neighbour list under that node's lock so it is safe while other threads
    // insert. Per-thread scratch (visited marks, heaps, copy buffer) is reused
    // across calls, so the search walk itself allocates nothing (the final
    // result vector is built on return).
    std::vector<std::pair<float, int>> search_layer_impl(const float* query,
                                                         const std::vector<int>& entry, int ef,
                                                         int level, bool locked) const;
    std::vector<std::pair<float, int>> search_layer(const float* query,
                                                    const std::vector<int>& entry,
                                                    int ef, int level) const;
    std::vector<std::pair<float, int>> search_layer_locked(const float* query, int entry,
                                                           int ef, int level) const;
    // Heuristic link selection. Returns (sim, node) pairs in ascending
    // similarity order, so a stored list keeps its sort.
    std::vector<Sim> select_neighbours(const float* query,
                                        const std::vector<Sim>& candidates, int M) const;
    int random_level();
    void write_normalised_row(const float* row, float* target) const;
    void insert_normalised(const float* row);
    // Link an already stored node into the graph (data_, levels_of_node_ and
    // links_ must already contain it).
    void insert_prepared(int node);
    // Add the back-link from neighbour owner to node. When owner's list is full
    // the re-prune runs outside the node lock, then merges only if the list is
    // unchanged; contended cases retry and finally fall back to an in-lock prune.
    void link_neighbour(int owner, int level, const Sim& back);
    std::mutex& lock_for(int node) const {
        return locks_[static_cast<size_t>(node) % locks_.size()];
    }
    const float* vector_of(int node) const { return data_.data() + static_cast<size_t>(node) * dim_; }

    int dim_;
    int M_;
    int M0_;
    int ef_construction_;
    int ef_search_;
    int threads_ = 0;  // 0 = hardware concurrency
    bool count_distances_ = false;
    double mL_;
    std::mt19937_64 rng_;

    std::vector<float> data_;              // n * dim
    std::vector<int> levels_of_node_;      // top level per node
    std::vector<std::vector<std::vector<Sim>>> links_;  // links_[level][node]

    int entry_ = -1;
    int max_level_ = -1;

    // Striped per-node locks: fixed size so the vector never grows while
    // threads hold references into it. 512 stripes keep ~10 nodes per lock on
    // the SciFact corpus, so 20 workers rarely collide.
    mutable std::vector<std::mutex> locks_{512};
    mutable std::mutex entry_mutex_;
    mutable long long distance_evals_ = 0;
    mutable unsigned long long distance_cycles_ = 0;
    mutable long long evals_by_phase_[kPhaseCount] = {0, 0, 0, 0};
    mutable unsigned long long cycles_by_phase_[kPhaseCount] = {0, 0, 0, 0};
};

}  // namespace neuralsearch
