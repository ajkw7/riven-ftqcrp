#include <pybind11/complex.h>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <random>

#include "riven_cpp/density_matrix.hpp"
#include "riven_cpp/gates.hpp"
#include "riven_cpp/noise.hpp"
#include "riven_cpp/statevector.hpp"

namespace py = pybind11;
using namespace riven;

namespace {

// A thin RNG wrapper so Python can hold/seed a generator explicitly, giving
// experiments reproducible Monte Carlo runs.
class Rng {
   public:
    explicit Rng(uint64_t seed) : gen_(seed) {}
    std::mt19937_64& engine() { return gen_; }

   private:
    std::mt19937_64 gen_;
};

}  // namespace

PYBIND11_MODULE(riven_cpp, m) {
    m.doc() = "Riven C++ core: dense state-vector and density-matrix quantum simulation.";

    py::class_<Rng>(m, "Rng").def(py::init<uint64_t>(), py::arg("seed"));

    py::class_<StateVector>(m, "StateVector")
        .def(py::init<int>(), py::arg("num_qubits"))
        .def_static("from_amplitudes", &StateVector::from_amplitudes, py::arg("amplitudes"), py::arg("num_qubits"))
        .def_property_readonly("num_qubits", &StateVector::num_qubits)
        .def_property_readonly("dim", &StateVector::dim)
        .def_property_readonly("amplitudes", &StateVector::amplitudes)
        .def("set_amplitudes", &StateVector::set_amplitudes, py::arg("amplitudes"))
        .def("apply_gate", &StateVector::apply_gate, py::arg("gate"), py::arg("targets"))
        .def(
            "measure",
            [](StateVector& sv, int qubit, Rng& rng) { return sv.measure(qubit, rng.engine()); },
            py::arg("qubit"), py::arg("rng"))
        .def("probability", &StateVector::probability, py::arg("qubit"), py::arg("outcome"))
        .def("probabilities", &StateVector::probabilities)
        .def("normalize", &StateVector::normalize)
        .def("norm", &StateVector::norm);

    py::class_<DensityMatrix>(m, "DensityMatrix")
        .def(py::init<int>(), py::arg("num_qubits"))
        .def_static("from_statevector", &DensityMatrix::from_statevector, py::arg("statevector"))
        .def_static("from_matrix", &DensityMatrix::from_matrix, py::arg("matrix"), py::arg("num_qubits"))
        .def_property_readonly("num_qubits", &DensityMatrix::num_qubits)
        .def_property_readonly("dim", &DensityMatrix::dim)
        .def_property_readonly("matrix", &DensityMatrix::matrix)
        .def("apply_gate", &DensityMatrix::apply_gate, py::arg("gate"), py::arg("targets"))
        .def("apply_kraus", &DensityMatrix::apply_kraus, py::arg("kraus_ops"), py::arg("targets"))
        .def(
            "measure",
            [](DensityMatrix& dm, int qubit, Rng& rng) { return dm.measure(qubit, rng.engine()); },
            py::arg("qubit"), py::arg("rng"))
        .def("probability", &DensityMatrix::probability, py::arg("qubit"), py::arg("outcome"))
        .def("partial_trace", &DensityMatrix::partial_trace, py::arg("keep"))
        .def("trace", &DensityMatrix::trace)
        .def("normalize", &DensityMatrix::normalize)
        .def("fidelity", &DensityMatrix::fidelity, py::arg("other"))
        .def("purity", &DensityMatrix::purity);

    py::module_ g = m.def_submodule("gates", "Standard gate matrices");
    g.def("I", &gates::I);
    g.def("X", &gates::X);
    g.def("Y", &gates::Y);
    g.def("Z", &gates::Z);
    g.def("H", &gates::H);
    g.def("S", &gates::S);
    g.def("Sdg", &gates::Sdg);
    g.def("T", &gates::T);
    g.def("Tdg", &gates::Tdg);
    g.def("Rx", &gates::Rx, py::arg("theta"));
    g.def("Ry", &gates::Ry, py::arg("theta"));
    g.def("Rz", &gates::Rz, py::arg("theta"));
    g.def("Phase", &gates::Phase, py::arg("theta"));
    g.def("U", &gates::U, py::arg("theta"), py::arg("phi"), py::arg("lambda_"));
    g.def("CNOT", &gates::CNOT);
    g.def("CZ", &gates::CZ);
    g.def("SWAP", &gates::SWAP);
    g.def("Toffoli", &gates::Toffoli);

    py::module_ nz = m.def_submodule("noise", "Kraus-operator noise channels");
    nz.def("bit_flip_kraus", &noise::bit_flip_kraus, py::arg("p"));
    nz.def("phase_flip_kraus", &noise::phase_flip_kraus, py::arg("p"));
    nz.def("bit_phase_flip_kraus", &noise::bit_phase_flip_kraus, py::arg("p"));
    nz.def("depolarizing_kraus", &noise::depolarizing_kraus, py::arg("p"));
    nz.def("amplitude_damping_kraus", &noise::amplitude_damping_kraus, py::arg("gamma"));
    nz.def("phase_damping_kraus", &noise::phase_damping_kraus, py::arg("lambda_"));
    nz.def("thermal_relaxation_kraus", &noise::thermal_relaxation_kraus, py::arg("t1"), py::arg("t2"),
           py::arg("gate_time"), py::arg("excited_state_pop") = 0.0);

    py::class_<noise::ReadoutError>(nz, "ReadoutError")
        .def(py::init([](double p0_given_0, double p1_given_0, double p0_given_1, double p1_given_1) {
                 return noise::ReadoutError{p0_given_0, p1_given_0, p0_given_1, p1_given_1};
             }),
             py::arg("p0_given_0") = 1.0, py::arg("p1_given_0") = 0.0, py::arg("p0_given_1") = 0.0,
             py::arg("p1_given_1") = 1.0)
        .def_readwrite("p0_given_0", &noise::ReadoutError::p0_given_0)
        .def_readwrite("p1_given_0", &noise::ReadoutError::p1_given_0)
        .def_readwrite("p0_given_1", &noise::ReadoutError::p0_given_1)
        .def_readwrite("p1_given_1", &noise::ReadoutError::p1_given_1);
    nz.def("apply_readout_error", &noise::apply_readout_error, py::arg("true_outcome"), py::arg("err"),
           py::arg("uniform_draw"));

    nz.def("leakage_kraus", &noise::leakage_kraus, py::arg("prob"));
    nz.def("coherent_overrotation_kraus", &noise::coherent_overrotation_kraus, py::arg("angle_rad"));
    nz.def("crosstalk_zz_unitary", &noise::crosstalk_zz_unitary, py::arg("strength_rad"));
    nz.def("advance_drift", &noise::advance_drift, py::arg("state"), py::arg("elapsed_us"), py::arg("sigma_per_us"),
           py::arg("standard_normal_draw"));
    nz.def("cosmic_ray_kraus", &noise::cosmic_ray_kraus, py::arg("severity"));
}
