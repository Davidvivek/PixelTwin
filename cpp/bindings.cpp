/**
 * bindings.cpp — pybind11 Python bindings for PixelTwin's C++17 core.
 *
 * Exposes:
 *   - hamming_distance(a, b)
 *   - hamming_distances(hashes_uint64, query_hash)
 *   - BruteForceIndex
 *   - LSHIndex
 */

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "bruteforce_index.hpp"
#include "hamming.hpp"
#include "lsh_index.hpp"

namespace py = pybind11;

namespace {

py::array_t<std::int32_t> py_hamming_distances(
    const py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>& hashes,
    std::uint64_t query_hash
) {
    if (hashes.ndim() != 1) {
        throw std::invalid_argument("hashes must be a 1-D uint64 array");
    }
    const auto n = static_cast<std::size_t>(hashes.shape(0));
    py::array_t<std::int32_t> out(static_cast<py::ssize_t>(n));
    const auto* in_ptr = hashes.data();
    auto* out_ptr = out.mutable_data();

    {
        py::gil_scoped_release release;
        pixeltwin::hamming_distances_raw(in_ptr, n, query_hash, out_ptr);
    }
    return out;
}

template <typename IndexT>
void bind_add_batch(IndexT& self,
                    const py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>& hashes,
                    const std::vector<std::string>& ids) {
    if (hashes.ndim() != 1) {
        throw std::invalid_argument("hashes must be a 1-D uint64 array");
    }
    self.add_batch_raw(hashes.data(), static_cast<std::size_t>(hashes.shape(0)), ids);
}

template <typename IndexT>
py::array_t<std::uint64_t> get_hashes_array(const IndexT& self) {
    const auto& vec = self.hashes();
    py::array_t<std::uint64_t> arr(static_cast<py::ssize_t>(vec.size()));
    if (!vec.empty()) {
        std::copy(vec.begin(), vec.end(), arr.mutable_data());
    }
    return arr;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "PixelTwin C++17 accelerated Hamming distance and index module";

    m.def(
        "hamming_distance",
        &pixeltwin::hamming_distance,
        py::arg("hash_a"),
        py::arg("hash_b"),
        "Compute the Hamming distance between two 64-bit integer hashes."
    );

    m.def(
        "hamming_distances",
        &py_hamming_distances,
        py::arg("hashes"),
        py::arg("query_hash"),
        "Compute Hamming distances from query_hash to every uint64 hash in hashes."
    );

    py::class_<pixeltwin::BruteForceIndexCpp>(m, "BruteForceIndex")
        .def(py::init<>())
        .def("__len__", &pixeltwin::BruteForceIndexCpp::size)
        .def("add", &pixeltwin::BruteForceIndexCpp::add,
             py::arg("hash_val"), py::arg("image_id"))
        .def("add_batch", &bind_add_batch<pixeltwin::BruteForceIndexCpp>,
             py::arg("hashes"), py::arg("ids"))
        .def("query", &pixeltwin::BruteForceIndexCpp::query,
             py::arg("query_hash"), py::arg("k") = 10, py::arg("threshold") = 10)
        .def("build_time_ns", [](const pixeltwin::BruteForceIndexCpp&) {
            return py::none();
        })
        .def("clear", &pixeltwin::BruteForceIndexCpp::clear)
        .def_property_readonly("_hashes", &get_hashes_array<pixeltwin::BruteForceIndexCpp>)
        .def_property_readonly("_ids", &pixeltwin::BruteForceIndexCpp::ids);

    py::class_<pixeltwin::LSHIndexCpp>(m, "LSHIndex")
        .def(
            py::init<int, int, std::optional<std::uint64_t>>(),
            py::arg("num_bands") = 8,
            py::arg("bits_per_band") = 8,
            py::arg("seed") = std::nullopt
        )
        .def("__len__", &pixeltwin::LSHIndexCpp::size)
        .def_property_readonly("num_bands", &pixeltwin::LSHIndexCpp::num_bands)
        .def_property_readonly("bits_per_band", &pixeltwin::LSHIndexCpp::bits_per_band)
        .def_property_readonly("seed", &pixeltwin::LSHIndexCpp::seed)
        .def_property_readonly(
            "last_candidate_count",
            &pixeltwin::LSHIndexCpp::last_candidate_count
        )
        .def("add", &pixeltwin::LSHIndexCpp::add,
             py::arg("hash_val"), py::arg("image_id"))
        .def("add_batch", &bind_add_batch<pixeltwin::LSHIndexCpp>,
             py::arg("hashes"), py::arg("ids"))
        .def("build", &pixeltwin::LSHIndexCpp::build)
        .def("build_time_ns", &pixeltwin::LSHIndexCpp::build_time_ns)
        .def("query", &pixeltwin::LSHIndexCpp::query,
             py::arg("query_hash"), py::arg("k") = 10, py::arg("threshold") = 10)
        .def("clear", &pixeltwin::LSHIndexCpp::clear)
        .def_property_readonly("_hashes", &get_hashes_array<pixeltwin::LSHIndexCpp>)
        .def_property_readonly("_ids", &pixeltwin::LSHIndexCpp::ids);
}
