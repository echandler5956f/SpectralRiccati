#include "make_solver.hpp"
#include "problem_kernels.hpp"
#include "solver.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <string>
#include <vector>

namespace nb = nanobind;
using namespace sre;

// Only _gpu links against CUDA and NVRTC, so CPU-only installs can import spectral_riccati._core without libcuda or
// libcudart.
NB_MODULE(_gpu, m)
{
    nb::module_::import_("spectral_riccati._core");
    nb::class_<ProblemKernels>(m, "ProblemKernels")
        .def(
            "__init__",
            [](ProblemKernels *self, const std::string &declaration, const std::string &definition,
               const std::vector<std::string> &include_directories, const std::string &cache,
               const CompilationNotice &notice)
            {
                new (self) ProblemKernels({declaration, definition}, {include_directories, currentComputeCapability()},
                                          cache, notice);
            },
            nb::arg("declaration"), nb::arg("definition"), nb::arg("include_directories"), nb::arg("cache"),
            nb::arg("notice"));
    m.def("make_solver", &makeSolver, nb::call_guard<nb::gil_scoped_release>(), nb::keep_alive<0, 1>(),
          nb::arg("kernels"), nb::arg("sizes"), nb::arg("options"), nb::arg("settings"));
    m.def("largest_state", &largestState, nb::arg("options"));
}
