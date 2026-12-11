#pragma once

#include <random>
#include <vector>

#include "riven_cpp/common.hpp"
#include "riven_cpp/statevector.hpp"

namespace riven {

class DensityMatrix {
   public:
    explicit DensityMatrix(int num_qubits);
    static DensityMatrix from_statevector(const StateVector& sv);
    static DensityMatrix from_matrix(const Mat& rho, int num_qubits);

    int num_qubits() const { return n_; }
    int dim() const { return 1 << n_; }

    const Mat& matrix() const { return rho_; }

    void apply_gate(const Mat& G, const std::vector<int>& targets);

    // rho -> sum_i K_i rho K_i^dagger
    void apply_kraus(const std::vector<Mat>& kraus_ops, const std::vector<int>& targets);

    int measure(int qubit, std::mt19937_64& rng);
    double probability(int qubit, int outcome) const;

    // Traces out all qubits except `keep` (order-preserving), returning a
    // smaller density matrix.
    DensityMatrix partial_trace(const std::vector<int>& keep) const;

    double trace() const;
    void normalize();

    // Uhlmann fidelity against another density matrix of the same size.
    double fidelity(const DensityMatrix& other) const;
    double purity() const;

   private:
    int n_;
    Mat rho_;
};

}  // namespace riven
