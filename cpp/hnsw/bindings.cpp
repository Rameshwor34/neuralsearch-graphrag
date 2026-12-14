// pybind11 bindings: exposes neuralsearch._hnsw_cpp.HNSW with the same API as
// the pure-Python implementation, so callers can swap backends without changes.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>

#include "hnsw_core.h"

namespace py = pybind11;
using neuralsearch::HNSW;

namespace {

py::tuple search_py(const HNSW& self, py::array_t<float, py::array::c_style | py::array::forcecast> query,
                    int k, int ef) {
    auto buffer = query.request();
    if (buffer.ndim != 1) throw std::invalid_argument("query must be 1-D");
    const auto result = self.search(static_cast<const float*>(buffer.ptr), k, ef);
    return py::make_tuple(result.ids, result.scores);
}

void add_batch_py(HNSW& self, py::array_t<float, py::array::c_style | py::array::forcecast> rows) {
    auto buffer = rows.request();
    if (buffer.ndim != 2) throw std::invalid_argument("rows must be 2-D (n, dim)");
    self.add_batch_parallel(static_cast<const float*>(buffer.ptr),
                            static_cast<int>(buffer.shape[0]), self.threads());
}

py::dict stats_py(const HNSW& self) {
    py::dict out;
    out["backend"] = "own-hnsw-cpp";
    out["vectors"] = self.size();
    out["levels"] = self.levels();
    out["max_level"] = self.max_level();
    out["M"] = self.M();
    out["ef_construction"] = static_cast<int>(self.ef_construction());
    out["ef_search"] = self.ef_search();
    out["links"] = self.link_count();
    out["dim"] = self.dim();
    // 12 bytes per link: the node id plus the distance stored with it.
    out["memory_bytes"] = static_cast<long long>(self.size()) * self.dim() * 4 + self.link_count() * 12;
    out["threads"] = self.threads();
    return out;
}

}  // namespace

PYBIND11_MODULE(_hnsw_cpp, m) {
    m.doc() = "C++ HNSW core for NeuralSearch (cosine, normalised inputs)";

    py::class_<HNSW>(m, "HNSW")
        .def(py::init<int, int, int, int, uint64_t>(), py::arg("dim"), py::arg("M") = 16,
             py::arg("ef_construction") = 200, py::arg("ef_search") = 64,
             py::arg("seed") = 42)
        .def("add_batch", &add_batch_py, py::arg("rows"))
        .def("search", &search_py, py::arg("query"), py::arg("k") = 10, py::arg("ef") = -1)
        .def("level_histogram", &HNSW::level_histogram)
        .def("adjacency", &HNSW::adjacency)
        .def("graph_digest", &HNSW::graph_digest)
        .def("stats", &stats_py)
        .def_property("ef_search", &HNSW::ef_search, &HNSW::set_ef_search)
        // 0 = all hardware threads. Set before add_batch; small batches stay
        // sequential inside the core.
        .def_property("threads", &HNSW::threads, &HNSW::set_threads)
        .def("__len__", &HNSW::size)
        .def_property_readonly("kind", [](const HNSW&) { return std::string("cpp"); });
}
