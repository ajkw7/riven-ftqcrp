#pragma once

#include <random>
#include <vector>

#include "riven_cpp/common.hpp"

namespace riven {

class StateVector {
   public:
    explicit StateVector(int num_qubits);

    static StateVector from_amplitudes(const Vec& amplitudes, int num_qubits);

    int num_qubits() const { return n_; }
    int dim() const { return 1 << n_; }

    const Vec& amplitudes() const { return psi_; }
    void set_amplitudes(const Vec& amplitudes);

    void apply_gate(const Mat& G, const std::vector<int>& targets);

    // Measures `qubit` in the computational basis, collapsing the state.
    // Returns the outcome (0 or 1). `rng` drives the Born-rule sampling.
    int measure(int qubit, std::mt19937_64& rng);

    // Non-destructive readout of measurement probabilities for one qubit.
    double probability(int qubit, int outcome) const;

    // Full probability distribution over all 2^n basis states.
    std::vector<double> probabilities() const;

    void normalize();
    double norm() const;

   private:
    int n_;
    Vec psi_;
};

}  // namespace riven
