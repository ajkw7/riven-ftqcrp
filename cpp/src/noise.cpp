#include "riven_cpp/noise.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "riven_cpp/gates.hpp"

namespace riven::noise {

namespace {

void check_prob(double p, const char* name) {
    if (!(p >= 0.0 && p <= 1.0)) {
        throw std::invalid_argument(std::string(name) + ": probability must be in [0,1]");
    }
}

// Cross-composes two Kraus sets for sequential application of channel A
// then channel B: returns {K_b * K_a : K_a in a, K_b in b}.
std::vector<Mat> compose(const std::vector<Mat>& a, const std::vector<Mat>& b) {
    std::vector<Mat> out;
    out.reserve(a.size() * b.size());
    for (const auto& ka : a) {
        for (const auto& kb : b) {
            out.push_back(kb * ka);
        }
    }
    return out;
}

}  // namespace

std::vector<Mat> bit_flip_kraus(double p) {
    check_prob(p, "bit_flip_kraus");
    return {std::sqrt(1.0 - p) * gates::I(), std::sqrt(p) * gates::X()};
}

std::vector<Mat> phase_flip_kraus(double p) {
    check_prob(p, "phase_flip_kraus");
    return {std::sqrt(1.0 - p) * gates::I(), std::sqrt(p) * gates::Z()};
}

std::vector<Mat> bit_phase_flip_kraus(double p) {
    check_prob(p, "bit_phase_flip_kraus");
    return {std::sqrt(1.0 - p) * gates::I(), std::sqrt(p) * gates::Y()};
}

std::vector<Mat> depolarizing_kraus(double p) {
    check_prob(p, "depolarizing_kraus");
    double pe = p / 3.0;
    return {std::sqrt(1.0 - p) * gates::I(), std::sqrt(pe) * gates::X(), std::sqrt(pe) * gates::Y(),
            std::sqrt(pe) * gates::Z()};
}

std::vector<Mat> amplitude_damping_kraus(double gamma) {
    check_prob(gamma, "amplitude_damping_kraus");
    Mat2 k0, k1;
    k0 << 1, 0, 0, std::sqrt(1.0 - gamma);
    k1 << 0, std::sqrt(gamma), 0, 0;
    return {k0, k1};
}

std::vector<Mat> phase_damping_kraus(double lambda) {
    check_prob(lambda, "phase_damping_kraus");
    Mat2 k0, k1;
    k0 << 1, 0, 0, std::sqrt(1.0 - lambda);
    k1 << 0, 0, 0, std::sqrt(lambda);
    return {k0, k1};
}

namespace {

std::vector<Mat> generalized_amplitude_damping_kraus(double gamma, double excited_state_pop) {
    check_prob(gamma, "thermal_relaxation_kraus (gamma)");
    check_prob(excited_state_pop, "thermal_relaxation_kraus (excited_state_pop)");
    double p1 = excited_state_pop;
    double p0 = 1.0 - p1;
    std::vector<Mat> ops;
    if (p0 > 0.0) {
        Mat2 k0, k1;
        k0 << 1, 0, 0, std::sqrt(1.0 - gamma);
        k0 *= std::sqrt(p0);
        k1 << 0, std::sqrt(gamma), 0, 0;
        k1 *= std::sqrt(p0);
        ops.push_back(k0);
        ops.push_back(k1);
    }
    if (p1 > 0.0) {
        Mat2 k2, k3;
        k2 << std::sqrt(1.0 - gamma), 0, 0, 1;
        k2 *= std::sqrt(p1);
        k3 << 0, 0, std::sqrt(gamma), 0;
        k3 *= std::sqrt(p1);
        ops.push_back(k2);
        ops.push_back(k3);
    }
    return ops;
}

}  // namespace

std::vector<Mat> thermal_relaxation_kraus(double t1, double t2, double gate_time, double excited_state_pop) {
    if (!(t1 > 0.0) || !(t2 > 0.0)) {
        throw std::invalid_argument("thermal_relaxation_kraus: T1 and T2 must be positive");
    }
    if (!(gate_time >= 0.0)) {
        throw std::invalid_argument("thermal_relaxation_kraus: gate_time must be non-negative");
    }
    if (!(t2 <= 2.0 * t1)) {
        throw std::invalid_argument("thermal_relaxation_kraus: requires T2 <= 2*T1");
    }

    double gamma = 1.0 - std::exp(-gate_time / t1);
    std::vector<Mat> ad = generalized_amplitude_damping_kraus(gamma, excited_state_pop);

    // Additional pure dephasing needed on top of the T1-induced dephasing so
    // that the combined off-diagonal decay matches exp(-gate_time / T2).
    double extra_log = gate_time / t1 - 2.0 * gate_time / t2;
    double lambda = 1.0 - std::exp(extra_log);
    lambda = std::min(std::max(lambda, 0.0), 1.0);
    std::vector<Mat> pd = phase_damping_kraus(lambda);

    return compose(ad, pd);
}

int apply_readout_error(int true_outcome, const ReadoutError& err, double uniform_draw) {
    if (true_outcome != 0 && true_outcome != 1) {
        throw std::invalid_argument("apply_readout_error: true_outcome must be 0 or 1");
    }
    check_prob(err.p0_given_0, "apply_readout_error (p0_given_0)");
    check_prob(err.p1_given_0, "apply_readout_error (p1_given_0)");
    check_prob(err.p0_given_1, "apply_readout_error (p0_given_1)");
    check_prob(err.p1_given_1, "apply_readout_error (p1_given_1)");
    if (std::abs(err.p0_given_0 + err.p1_given_0 - 1.0) > 1e-9 ||
        std::abs(err.p0_given_1 + err.p1_given_1 - 1.0) > 1e-9) {
        throw std::invalid_argument("apply_readout_error: confusion matrix rows must sum to 1");
    }
    if (true_outcome == 0) {
        return (uniform_draw < err.p0_given_0) ? 0 : 1;
    }
    return (uniform_draw < err.p0_given_1) ? 0 : 1;
}

std::vector<Mat> leakage_kraus(double prob) {
    check_prob(prob, "leakage_kraus");
    return depolarizing_kraus(3.0 * prob / 4.0);
}

std::vector<Mat> coherent_overrotation_kraus(double angle_rad) {
    return {gates::Rz(angle_rad)};
}

Mat4 crosstalk_zz_unitary(double strength_rad) {
    Mat4 u = Mat4::Zero();
    cplx plus = std::exp(cplx(0.0, -strength_rad / 2.0));
    cplx minus = std::exp(cplx(0.0, strength_rad / 2.0));
    u(0, 0) = plus;   // |00>: ZZ eigenvalue +1
    u(1, 1) = minus;  // |01>: ZZ eigenvalue -1
    u(2, 2) = minus;  // |10>: ZZ eigenvalue -1
    u(3, 3) = plus;   // |11>: ZZ eigenvalue +1
    return u;
}

double advance_drift(double state, double elapsed_us, double sigma_per_us, double standard_normal_draw) {
    if (sigma_per_us <= 0.0 || elapsed_us <= 0.0) return state;
    double step = standard_normal_draw * sigma_per_us * std::sqrt(elapsed_us);
    return std::max(state + step, 0.05);
}

std::vector<Mat> cosmic_ray_kraus(double severity) {
    check_prob(severity, "cosmic_ray_kraus");
    // Erasure to I/2 with probability `severity` (like leakage_kraus): depolarizing_kraus(p)
    // only reaches the maximally mixed state at p = 3/4, so passing `severity` straight
    // through made even severity 1.0 a weaker-than-full burst.
    return depolarizing_kraus(3.0 * severity / 4.0);
}

}  // namespace riven::noise
