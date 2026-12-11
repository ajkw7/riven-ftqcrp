#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <complex>
#include <random>
#include <vector>

namespace riven {

using cplx = std::complex<double>;
using Vec = Eigen::VectorXcd;
using Mat = Eigen::MatrixXcd;
using Mat2 = Eigen::Matrix2cd;
using Mat4 = Eigen::Matrix4cd;

constexpr double kPi = 3.14159265358979323846;

struct MeasurementOutcome {
    int outcome;
    double keep_prob;
};

// Shared single-qubit measurement sampling: given P(outcome=0) = p0, draws
// the collapsed outcome and its probability.
inline MeasurementOutcome sample_measurement_outcome(double p0, std::mt19937_64& rng) {
    p0 = std::clamp(p0, 0.0, 1.0);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    int outcome = (dist(rng) < p0) ? 0 : 1;
    double keep_prob = (outcome == 0) ? p0 : (1.0 - p0);
    return {outcome, keep_prob};
}

// Qubit indexing convention: qubit 0 is the most-significant bit of the
// computational-basis index, so an n-qubit operator is
// kron(op_0, op_1, ..., op_{n-1}) (see embedding.hpp).

}  // namespace riven
