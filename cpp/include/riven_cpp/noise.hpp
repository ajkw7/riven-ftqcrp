#pragma once

#include <vector>

#include "riven_cpp/common.hpp"

// Single- and two-qubit noise channels expressed as Kraus operators, for use
// with DensityMatrix::apply_kraus. Each factory validates its probability
// parameters are in [0, 1] (or physically sane ranges for T1/T2 channels).
namespace riven::noise {

std::vector<Mat> bit_flip_kraus(double p);
std::vector<Mat> phase_flip_kraus(double p);
std::vector<Mat> bit_phase_flip_kraus(double p);

// Symmetric single-qubit depolarizing channel: identity with probability
// 1-p, and each of X/Y/Z with probability p/3 (the standard convention,
// matching e.g. Qiskit's depolarizing_error(p, 1)).
std::vector<Mat> depolarizing_kraus(double p);

// Amplitude damping (T1 relaxation) with damping probability gamma.
std::vector<Mat> amplitude_damping_kraus(double gamma);

// Phase damping (pure T2 dephasing, no energy loss) with parameter lambda.
std::vector<Mat> phase_damping_kraus(double lambda);

// Combined thermal relaxation over a gate/idle duration `gate_time`, given
// T1 and T2 (T2 <= 2*T1 required for physical validity). `excited_state_pop`
// sets the steady-state excited population (0 = relax to |0>).
std::vector<Mat> thermal_relaxation_kraus(double t1, double t2, double gate_time,
                                           double excited_state_pop = 0.0);

// Readout (measurement) error model: a 2x2 confusion matrix where
// conf[true_outcome][reported_outcome] is the probability of reporting
// `reported_outcome` given the true pre-measurement outcome was
// `true_outcome`. Applies to classical bits, not the quantum state.
struct ReadoutError {
    double p0_given_0 = 1.0;  // P(report 0 | true 0)
    double p1_given_0 = 0.0;  // P(report 1 | true 0)
    double p0_given_1 = 0.0;  // P(report 0 | true 1)
    double p1_given_1 = 1.0;  // P(report 1 | true 1)
};

// Applies a readout error model to a true classical outcome, sampling the
// reported outcome. Caller supplies its own RNG draw in [0,1).
int apply_readout_error(int true_outcome, const ReadoutError& err, double uniform_draw);

// Scheduling-driven noise channels.

// Erasure to the maximally mixed state I/2 with probability `prob`,
// implemented via depolarizing_kraus(3 * prob / 4).
std::vector<Mat> leakage_kraus(double prob);

// Systematic Z-axis over-rotation by `angle_rad`.
std::vector<Mat> coherent_overrotation_kraus(double angle_rad);

// Two-qubit ZZ-coupling unitary: exp(-i * strength_rad * Z(x)Z / 2).
Mat4 crosstalk_zz_unitary(double strength_rad);

// Multiplicative T1/T2 drift step floored at 0.05.
double advance_drift(double state, double elapsed_us, double sigma_per_us, double standard_normal_draw);

// Strong depolarizing burst applied to affected qubits: erasure to the maximally
// mixed state I/2 with probability `severity` (1.0 = fully randomised), implemented
// via depolarizing_kraus(3 * severity / 4).
std::vector<Mat> cosmic_ray_kraus(double severity);

}  // namespace riven::noise
