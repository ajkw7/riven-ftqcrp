#include "riven_cpp/statevector.hpp"

#include <stdexcept>

#include "riven_cpp/embedding.hpp"

namespace riven {

StateVector::StateVector(int num_qubits) : n_(num_qubits) {
    if (num_qubits <= 0 || num_qubits > 30) {
        throw std::invalid_argument("StateVector: num_qubits must be in [1, 30]");
    }
    psi_ = Vec::Zero(1 << n_);
    psi_(0) = 1.0;
}

StateVector StateVector::from_amplitudes(const Vec& amplitudes, int num_qubits) {
    if (num_qubits <= 0 || num_qubits > 30) {
        throw std::invalid_argument("StateVector: num_qubits must be in [1, 30]");
    }
    if (amplitudes.size() != (1 << num_qubits)) {
        throw std::invalid_argument("from_amplitudes: size does not match 2^num_qubits");
    }
    StateVector sv(num_qubits);
    sv.psi_ = amplitudes;
    sv.normalize();
    return sv;
}

void StateVector::set_amplitudes(const Vec& amplitudes) {
    if (amplitudes.size() != (1 << n_)) {
        throw std::invalid_argument("set_amplitudes: size does not match 2^num_qubits");
    }
    psi_ = amplitudes;
}

void StateVector::apply_gate(const Mat& G, const std::vector<int>& targets) {
    apply_operator(psi_, G, targets, n_);
}

double StateVector::probability(int qubit, int outcome) const {
    if (qubit < 0 || qubit >= n_) throw std::out_of_range("probability: qubit out of range");
    if (outcome != 0 && outcome != 1) throw std::invalid_argument("probability: outcome must be 0 or 1");
    int bitpos = n_ - 1 - qubit;
    double p = 0.0;
    for (int i = 0; i < psi_.size(); ++i) {
        if (((i >> bitpos) & 1) == outcome) p += std::norm(psi_(i));
    }
    return p;
}

std::vector<double> StateVector::probabilities() const {
    std::vector<double> probs(psi_.size());
    for (int i = 0; i < psi_.size(); ++i) probs[i] = std::norm(psi_(i));
    return probs;
}

int StateVector::measure(int qubit, std::mt19937_64& rng) {
    double p0 = probability(qubit, 0);
    auto [outcome, keep_prob] = sample_measurement_outcome(p0, rng);

    int bitpos = n_ - 1 - qubit;
    double norm_factor = keep_prob > 0.0 ? std::sqrt(keep_prob) : 1.0;
    for (int i = 0; i < psi_.size(); ++i) {
        int bit = (i >> bitpos) & 1;
        if (bit == outcome) {
            psi_(i) /= norm_factor;
        } else {
            psi_(i) = 0.0;
        }
    }
    return outcome;
}

void StateVector::normalize() {
    double nrm = norm();
    if (nrm > 0.0) psi_ /= nrm;
}

double StateVector::norm() const { return psi_.norm(); }

}  // namespace riven
