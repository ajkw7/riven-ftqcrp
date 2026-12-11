// Smoke tests for the C++ core. Run via `ctest` from the cpp build directory.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>

#include "riven_cpp/density_matrix.hpp"
#include "riven_cpp/gates.hpp"
#include "riven_cpp/noise.hpp"
#include "riven_cpp/statevector.hpp"

using namespace riven;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

#define CHECK_THROWS(expr, exc_type)                                                               \
    do {                                                                                           \
        bool threw = false;                                                                        \
        try {                                                                                      \
            (void)(expr);                                                                          \
        } catch (const exc_type&) {                                                                \
            threw = true;                                                                          \
        }                                                                                          \
        CHECK(threw);                                                                              \
    } while (0)

static bool close(cplx a, cplx b, double tol = 1e-9) { return std::abs(a - b) < tol; }

static void test_hadamard_superposition() {
    StateVector sv(1);
    sv.apply_gate(gates::H(), {0});
    double p0 = sv.probability(0, 0);
    double p1 = sv.probability(0, 1);
    CHECK(close(p0, 0.5) && close(p1, 0.5));
    printf("[ok] hadamard_superposition\n");
}

static void test_bell_state() {
    StateVector sv(2);
    sv.apply_gate(gates::H(), {0});
    sv.apply_gate(gates::CNOT(), {0, 1});
    auto probs = sv.probabilities();
    CHECK(close(probs[0], 0.5));
    CHECK(close(probs[1], 0.0));
    CHECK(close(probs[2], 0.0));
    CHECK(close(probs[3], 0.5));
    printf("[ok] bell_state\n");
}

static void test_measure_collapses() {
    std::mt19937_64 rng(42);
    StateVector sv(1);
    sv.apply_gate(gates::H(), {0});
    int outcome = sv.measure(0, rng);
    double p_outcome = sv.probability(0, outcome);
    CHECK(close(p_outcome, 1.0));
    printf("[ok] measure_collapses\n");
}

static void test_density_matrix_matches_statevector() {
    StateVector sv(2);
    sv.apply_gate(gates::H(), {0});
    sv.apply_gate(gates::CNOT(), {0, 1});
    DensityMatrix dm = DensityMatrix::from_statevector(sv);
    CHECK(close(dm.trace(), 1.0));
    CHECK(close(dm.purity(), 1.0));
    printf("[ok] density_matrix_matches_statevector\n");
}

static void test_bit_flip_noise_reduces_fidelity() {
    StateVector sv(1);
    DensityMatrix ideal = DensityMatrix::from_statevector(sv);
    DensityMatrix noisy = DensityMatrix::from_statevector(sv);
    noisy.apply_kraus(noise::bit_flip_kraus(0.3), {0});
    double f = noisy.fidelity(ideal);
    CHECK(f > 0.69 && f < 0.71);
    printf("[ok] bit_flip_noise_reduces_fidelity\n");
}

static void test_partial_trace() {
    StateVector sv(2);
    sv.apply_gate(gates::H(), {0});
    sv.apply_gate(gates::CNOT(), {0, 1});
    DensityMatrix dm = DensityMatrix::from_statevector(sv);
    DensityMatrix reduced = dm.partial_trace({0});
    CHECK(close(reduced.matrix()(0, 0), 0.5));
    CHECK(close(reduced.matrix()(1, 1), 0.5));
    printf("[ok] partial_trace\n");
}

static void test_depolarizing_preserves_trace() {
    StateVector sv(1);
    sv.apply_gate(gates::H(), {0});
    DensityMatrix dm = DensityMatrix::from_statevector(sv);
    dm.apply_kraus(noise::depolarizing_kraus(0.2), {0});
    CHECK(close(dm.trace(), 1.0, 1e-6));
    printf("[ok] depolarizing_preserves_trace\n");
}

static void test_leakage_at_probability_one_gives_maximally_mixed() {
    StateVector sv(1);
    DensityMatrix dm = DensityMatrix::from_statevector(sv);
    dm.apply_kraus(noise::leakage_kraus(1.0), {0});
    CHECK(close(dm.trace(), 1.0, 1e-6));
    CHECK(close(dm.matrix()(0, 0), cplx(0.5, 0.0)));
    CHECK(close(dm.matrix()(1, 1), cplx(0.5, 0.0)));
    printf("[ok] leakage_at_probability_one_gives_maximally_mixed\n");
}

static void test_leakage_at_probability_zero_is_identity() {
    StateVector sv(1);
    sv.apply_gate(gates::H(), {0});
    DensityMatrix dm = DensityMatrix::from_statevector(sv);
    DensityMatrix before = dm;
    dm.apply_kraus(noise::leakage_kraus(0.0), {0});
    CHECK(close(dm.fidelity(before), 1.0, 1e-9));
    printf("[ok] leakage_at_probability_zero_is_identity\n");
}

static void test_coherent_overrotation_is_unitary_and_preserves_purity() {
    StateVector sv(1);
    sv.apply_gate(gates::H(), {0});
    DensityMatrix dm = DensityMatrix::from_statevector(sv);
    dm.apply_kraus(noise::coherent_overrotation_kraus(0.3), {0});
    CHECK(close(dm.trace(), 1.0, 1e-9));
    CHECK(close(dm.purity(), 1.0, 1e-9));
    printf("[ok] coherent_overrotation_is_unitary_and_preserves_purity\n");
}

static void test_coherent_overrotation_zero_angle_is_identity() {
    StateVector sv(1);
    sv.apply_gate(gates::H(), {0});
    DensityMatrix dm = DensityMatrix::from_statevector(sv);
    DensityMatrix before = dm;
    dm.apply_kraus(noise::coherent_overrotation_kraus(0.0), {0});
    CHECK(close(dm.fidelity(before), 1.0, 1e-9));
    printf("[ok] coherent_overrotation_zero_angle_is_identity\n");
}

static void test_crosstalk_zz_is_unitary() {
    Mat4 u = noise::crosstalk_zz_unitary(0.4);
    Mat4 should_be_identity = u * u.adjoint();
    CHECK(close(should_be_identity(0, 0), cplx(1.0, 0.0)));
    CHECK(close(should_be_identity(1, 1), cplx(1.0, 0.0)));
    CHECK(close(should_be_identity(0, 1), cplx(0.0, 0.0)));
    printf("[ok] crosstalk_zz_is_unitary\n");
}

static void test_crosstalk_zz_zero_strength_is_identity() {
    Mat4 u = noise::crosstalk_zz_unitary(0.0);
    CHECK(close(u(0, 0), cplx(1.0, 0.0)));
    CHECK(close(u(1, 1), cplx(1.0, 0.0)));
    CHECK(close(u(2, 2), cplx(1.0, 0.0)));
    CHECK(close(u(3, 3), cplx(1.0, 0.0)));
    printf("[ok] crosstalk_zz_zero_strength_is_identity\n");
}

static void test_drift_is_a_bounded_random_walk() {
    double state = 1.0;
    for (int i = 0; i < 1000; ++i) {
        double gaussian = (i % 2 == 0) ? 1.0 : -1.0;
        state = noise::advance_drift(state, 10.0, 0.01, gaussian);
        CHECK(state >= 0.05);
    }
    printf("[ok] drift_is_a_bounded_random_walk\n");
}

static void test_drift_no_op_when_sigma_zero() {
    double state = noise::advance_drift(1.0, 10.0, 0.0, 5.0);
    CHECK(close(state, 1.0));
    printf("[ok] drift_no_op_when_sigma_zero\n");
}

static void test_additional_channels_and_validation() {
    StateVector sv(1);
    sv.apply_gate(gates::X(), {0});
    DensityMatrix dm = DensityMatrix::from_statevector(sv);
    dm.apply_kraus(noise::amplitude_damping_kraus(0.5), {0});
    CHECK(close(dm.probability(0, 0), 0.5));

    DensityMatrix dm_pd(1);
    dm_pd.apply_gate(gates::H(), {0});
    dm_pd.apply_kraus(noise::phase_damping_kraus(1.0), {0});
    CHECK(close(dm_pd.purity(), 0.5));

    auto tr = noise::thermal_relaxation_kraus(10.0, 15.0, 2.0, 0.0);
    CHECK(tr.size() == 4);
    DensityMatrix dm_tr(1);
    dm_tr.apply_kraus(tr, {0});
    CHECK(close(dm_tr.trace(), 1.0, 1e-6));

    DensityMatrix dm_cr(1);
    dm_cr.apply_kraus(noise::cosmic_ray_kraus(1.0), {0});
    CHECK(close(dm_cr.purity(), 0.5, 1e-6));

    std::mt19937_64 rng(7);
    DensityMatrix dm_m(1);
    dm_m.apply_gate(gates::H(), {0});
    int out = dm_m.measure(0, rng);
    CHECK(close(dm_m.probability(0, out), 1.0));

    noise::ReadoutError err{0.9, 0.1, 0.2, 0.8};
    CHECK(noise::apply_readout_error(0, err, 0.5) == 0);
    CHECK(noise::apply_readout_error(0, err, 0.95) == 1);

    StateVector sv2(2);
    CHECK_THROWS(sv2.apply_gate(gates::CNOT(), {0, 0}), std::invalid_argument);
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(noise::depolarizing_kraus(nan_val), std::invalid_argument);
    CHECK_THROWS(noise::thermal_relaxation_kraus(nan_val, 1.0, 1.0), std::invalid_argument);
    printf("[ok] additional_channels_and_validation\n");
}

int main() {
    test_hadamard_superposition();
    test_bell_state();
    test_measure_collapses();
    test_density_matrix_matches_statevector();
    test_bit_flip_noise_reduces_fidelity();
    test_partial_trace();
    test_depolarizing_preserves_trace();
    test_leakage_at_probability_one_gives_maximally_mixed();
    test_leakage_at_probability_zero_is_identity();
    test_coherent_overrotation_is_unitary_and_preserves_purity();
    test_coherent_overrotation_zero_angle_is_identity();
    test_crosstalk_zz_is_unitary();
    test_crosstalk_zz_zero_strength_is_identity();
    test_drift_is_a_bounded_random_walk();
    test_drift_no_op_when_sigma_zero();
    test_additional_channels_and_validation();
    printf("All C++ smoke tests passed.\n");
    return 0;
}
