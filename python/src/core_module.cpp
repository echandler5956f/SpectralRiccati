#include "cpu/cpu_solver.hpp"
#include "solver.hpp"

#include "sre/recording/solver_fields.hpp"
#include "sre/sqp/sqp_results.hpp"
#include "sre/sqp/sqp_settings.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace sre;

namespace
{
    const SolverField &fieldNamed(const Solver &solver, const std::string &name)
    {
        const SolverFields &all = solver.get_fields();
        for (int f = 0; f < all.count; ++f)
            if (name == all.fields[f].name) return all.fields[f];
        throw nb::key_error(name.c_str());
    }

    std::vector<std::size_t> shapeOf(const SolverField &field) { return {field.extents, field.extents + field.rank}; }

    nb::dlpack::dtype scalarOf(const SolverField &field)
    {
        switch (field.scalar)
        {
        case FieldScalar::Double:
            return nb::dtype<double>();
        case FieldScalar::Float:
            return nb::dtype<float>();
        default:
            return nb::dtype<int>();
        }
    }

    nb::ndarray<nb::numpy> read(const Solver &solver, const std::string &name)
    {
        const SolverField &field = fieldNamed(solver, name);
        auto *host = new std::vector<std::byte>(fieldBytes(field));
        const nb::capsule owner(host, [](void *p) noexcept { delete static_cast<std::vector<std::byte> *>(p); });
        solver.read(field, host->data());
        return {host->data(), std::size_t(field.rank), shapeOf(field).data(), owner, nullptr, scalarOf(field)};
    }

    void write(Solver &solver, const std::string &name, const nb::ndarray<nb::ro, nb::c_contig> &values)
    {
        const SolverField &field = fieldNamed(solver, name);
        if (values.dtype() != scalarOf(field) || values.nbytes() != fieldBytes(field))
            throw nb::value_error(("the array does not match the type and size of field " + name).c_str());
        solver.write(field, values.data());
    }

    template <class Array>
    nb::object viewOf(const SolverField &field, nb::handle owner)
    {
        return nb::cast(
            Array(field.data, std::size_t(field.rank), shapeOf(field).data(), owner, nullptr, scalarOf(field)));
    }

    nb::object onDevice(nb::handle self, const std::string &name)
    {
        const Solver &solver = nb::cast<const Solver &>(self);
        const SolverField &field = fieldNamed(solver, name);
        if (solver.onGpu()) return viewOf<nb::ndarray<nb::array_api, nb::device::cuda>>(field, self);
        return viewOf<nb::ndarray<nb::numpy, nb::device::cpu>>(field, self);
    }

    nb::dict fields(const Solver &solver)
    {
        const nb::object dtype = nb::module_::import_("numpy").attr("dtype");
        nb::dict described;
        const SolverFields &all = solver.get_fields();
        for (int f = 0; f < all.count; ++f)
        {
            const SolverField &field = all.fields[f];
            const char *scalar = field.scalar == FieldScalar::Int     ? "int32"
                                 : field.scalar == FieldScalar::Float ? "float32"
                                                                      : "float64";
            described[field.name] = nb::make_tuple(nb::tuple(nb::cast(shapeOf(field))), dtype(scalar));
        }
        return described;
    }

    void bindOptions(nb::module_ &m)
    {
        nb::class_<SqpSettings> settings(m, "SqpSettings");
        settings.def(nb::init<>());
        SqpSettings::forEachSetting([&](const char *name, auto setting) { settings.def_rw(name, setting); });
        nb::class_<ProblemSizes>(m, "ProblemSizes")
            .def(nb::init<int, int, int, int, int>(), nb::arg("states"), nb::arg("controls"), nb::arg("parameters"),
                 nb::arg("stages"), nb::arg("batch"));
        nb::class_<SolverOptions>(m, "SolverOptions")
            .def(nb::init<>())
            .def_rw("view_modes", &SolverOptions::view_modes)
            .def_rw("view_depth", &SolverOptions::view_depth)
            .def_rw("lattice_real", &SolverOptions::lattice_real)
            .def_rw("krylov_real", &SolverOptions::krylov_real)
            .def_rw("fused_batches", &SolverOptions::fused_batches);
        m.attr("HISTORY") = nb::cast(std::vector<std::string>(std::begin(kHistoryNames), std::end(kHistoryNames)));
        m.attr("STATUSES") = nb::cast(std::vector<std::string>(std::begin(kStatusNames), std::end(kStatusNames)));
    }

    void bindSolver(nb::module_ &m)
    {
        nb::class_<Solver>(m, "Solver")
            .def("run", &Solver::run, nb::call_guard<nb::gil_scoped_release>())
            .def("read", &read)
            .def("write", &write)
            .def("on_device", &onDevice)
            .def("fields", &fields);
        m.def(
            "load_cpu_solver",
            [](const std::string &library, const ProblemSizes &sizes, const SolverOptions &options,
               const SqpSettings &settings, int threads) -> std::unique_ptr<Solver>
            { return std::make_unique<CpuSolver>(library, sizes, options, settings, threads); },
            nb::call_guard<nb::gil_scoped_release>(), nb::arg("library"), nb::arg("sizes"), nb::arg("options"),
            nb::arg("settings"), nb::arg("threads"));
    }
} // namespace

// _core exposes Solver, SqpSettings, SolverOptions, and zero-copy buffer views without linking CUDA, so CPU-only
// installs can import spectral_riccati on machines without an NVIDIA driver.
NB_MODULE(_core, m)
{
    bindOptions(m);
    bindSolver(m);
}
