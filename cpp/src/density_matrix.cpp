#include "riven_cpp/density_matrix.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

#include "riven_cpp/embedding.hpp"

namespace riven {

namespace {

void apply_left(Mat& rho, const Mat& G, const std::vector<int>& targets, int n) {
    int dim = 1 << n;
    for (int c = 0; c < dim; ++c) {
        Vec col = rho.col(c);
        apply_operator(col, G, targets, n);
        rho.col(c) = col;
    }
}

void apply_right_dagger(Mat& rho, const Mat& G, const std::vector<int>& targets, int n) {
    int dim = 1 << n;
    Mat Gc = G.conjugate();
    for (int r = 0; r < dim; ++r) {
        Vec row = rho.row(r).transpose();
        apply_operator(row, Gc, targets, n);
        rho.row(r) = row.transpose();
    }
}

}  // namespace

DensityMatrix::DensityMatrix(int num_qubits) : n_(num_qubits) {
    if (num_qubits <= 0 || num_qubits > 15) {
        throw std::invalid_argument("DensityMatrix: num_qubits must be in [1, 15]");
    }
    rho_ = Mat::Zero(1 << n_, 1 << n_);
    rho_(0, 0) = 1.0;
}

DensityMatrix DensityMatrix::from_statevector(const StateVector& sv) {
    DensityMatrix dm(sv.num_qubits());
    dm.rho_ = sv.amplitudes() * sv.amplitudes().adjoint();
    return dm;
}

DensityMatrix DensityMatrix::from_matrix(const Mat& rho, int num_qubits) {
    if (num_qubits <= 0 || num_qubits > 15) {
        throw std::invalid_argument("DensityMatrix: num_qubits must be in [1, 15]");
    }
    if (rho.rows() != (1 << num_qubits) || rho.cols() != (1 << num_qubits)) {
        throw std::invalid_argument("from_matrix: size does not match 2^num_qubits");
    }
    DensityMatrix dm(num_qubits);
    dm.rho_ = rho;
    return dm;
}

void DensityMatrix::apply_gate(const Mat& G, const std::vector<int>& targets) {
    apply_left(rho_, G, targets, n_);
    apply_right_dagger(rho_, G, targets, n_);
}

void DensityMatrix::apply_kraus(const std::vector<Mat>& kraus_ops, const std::vector<int>& targets) {
    if (kraus_ops.empty()) throw std::invalid_argument("apply_kraus: kraus_ops must not be empty");
    const int gdim = static_cast<int>(kraus_ops[0].rows());
    Mat completeness = Mat::Zero(gdim, gdim);
    for (const auto& K : kraus_ops) {
        if (K.rows() != gdim || K.cols() != gdim) {
            throw std::invalid_argument("apply_kraus: all Kraus operators must share the same dimension");
        }
        completeness += K.adjoint() * K;
    }
    if (!completeness.isApprox(Mat::Identity(gdim, gdim), 1e-6)) {
        throw std::invalid_argument("apply_kraus: Kraus operators are not trace-preserving (sum K^+K != I)");
    }

    Mat new_rho = Mat::Zero(rho_.rows(), rho_.cols());
    for (const auto& K : kraus_ops) {
        Mat term = rho_;
        apply_left(term, K, targets, n_);
        apply_right_dagger(term, K, targets, n_);
        new_rho += term;
    }
    rho_ = new_rho;
}

double DensityMatrix::probability(int qubit, int outcome) const {
    if (qubit < 0 || qubit >= n_) throw std::out_of_range("probability: qubit out of range");
    if (outcome != 0 && outcome != 1) throw std::invalid_argument("probability: outcome must be 0 or 1");
    int bitpos = n_ - 1 - qubit;
    double p = 0.0;
    for (int i = 0; i < rho_.rows(); ++i) {
        if (((i >> bitpos) & 1) == outcome) p += rho_(i, i).real();
    }
    return p;
}

int DensityMatrix::measure(int qubit, std::mt19937_64& rng) {
    double p0 = probability(qubit, 0);
    auto [outcome, keep_prob] = sample_measurement_outcome(p0, rng);
    int bitpos = n_ - 1 - qubit;
    int dim = 1 << n_;

    for (int r = 0; r < dim; ++r) {
        int rbit = (r >> bitpos) & 1;
        for (int c = 0; c < dim; ++c) {
            int cbit = (c >> bitpos) & 1;
            if (rbit != outcome || cbit != outcome) rho_(r, c) = 0.0;
        }
    }
    if (keep_prob > 0.0) rho_ /= keep_prob;
    return outcome;
}

DensityMatrix DensityMatrix::partial_trace(const std::vector<int>& keep) const {
    int m = static_cast<int>(keep.size());
    if (m == 0 || m > n_) throw std::invalid_argument("partial_trace: keep must be non-empty and at most num_qubits");
    for (int q : keep) {
        if (q < 0 || q >= n_) throw std::out_of_range("partial_trace: qubit index out of range");
    }
    if (std::set<int>(keep.begin(), keep.end()).size() != keep.size()) {
        throw std::invalid_argument("partial_trace: keep must not contain duplicate qubit indices");
    }
    std::vector<int> keep_bitpos(m);
    for (int i = 0; i < m; ++i) keep_bitpos[i] = n_ - 1 - keep[i];

    std::vector<int> trace_qubits;
    for (int q = 0; q < n_; ++q) {
        if (std::find(keep.begin(), keep.end(), q) == keep.end()) trace_qubits.push_back(q);
    }
    int t = static_cast<int>(trace_qubits.size());
    std::vector<int> trace_bitpos(t);
    for (int i = 0; i < t; ++i) trace_bitpos[i] = n_ - 1 - trace_qubits[i];

    int new_dim = 1 << m;
    int dim = 1 << n_;
    Mat new_rho = Mat::Zero(new_dim, new_dim);

    for (int full_r = 0; full_r < dim; ++full_r) {
        int keep_r = 0;
        for (int i = 0; i < m; ++i) keep_r |= (((full_r >> keep_bitpos[i]) & 1) << (m - 1 - i));
        int trace_r = 0;
        for (int i = 0; i < t; ++i) trace_r |= (((full_r >> trace_bitpos[i]) & 1) << (t - 1 - i));

        for (int full_c = 0; full_c < dim; ++full_c) {
            int trace_c = 0;
            for (int i = 0; i < t; ++i) trace_c |= (((full_c >> trace_bitpos[i]) & 1) << (t - 1 - i));
            if (trace_r != trace_c) continue;

            int keep_c = 0;
            for (int i = 0; i < m; ++i) keep_c |= (((full_c >> keep_bitpos[i]) & 1) << (m - 1 - i));
            new_rho(keep_r, keep_c) += rho_(full_r, full_c);
        }
    }
    return DensityMatrix::from_matrix(new_rho, m);
}

double DensityMatrix::trace() const { return rho_.trace().real(); }

void DensityMatrix::normalize() {
    double tr = trace();
    if (tr > 0.0) rho_ /= tr;
}

double DensityMatrix::purity() const {
    return (rho_.array() * rho_.transpose().array()).sum().real();
}

namespace {

// Square roots of the eigenvalues of a PSD matrix, with roundoff-level eigenvalues
// zeroed first. sqrt() amplifies noise (sqrt(1e-16) = 1e-8), which otherwise shows up
// as fidelities like 1.0000000258 for pure states.
Eigen::VectorXd psd_sqrt_eigenvalues(const Eigen::VectorXd& evals) {
    double max_ev = evals.size() ? evals.cwiseAbs().maxCoeff() : 0.0;
    double tol = static_cast<double>(evals.size()) * std::numeric_limits<double>::epsilon() * max_ev;
    return evals.unaryExpr([tol](double x) { return x > tol ? std::sqrt(x) : 0.0; });
}

}  // namespace

double DensityMatrix::fidelity(const DensityMatrix& other) const {
    if (other.n_ != n_) throw std::invalid_argument("fidelity: qubit count mismatch");

    Eigen::SelfAdjointEigenSolver<Mat> solver(rho_);
    Eigen::VectorXd evals_d = psd_sqrt_eigenvalues(solver.eigenvalues());
    Vec evals = evals_d.cast<cplx>();
    Mat sqrt_rho = solver.eigenvectors() * evals.asDiagonal() * solver.eigenvectors().adjoint();

    Mat M = sqrt_rho * other.rho_ * sqrt_rho;
    Eigen::SelfAdjointEigenSolver<Mat> solver2(M);
    Eigen::VectorXd m_evals_d = psd_sqrt_eigenvalues(solver2.eigenvalues());
    double s = m_evals_d.sum();
    return s * s;
}

}  // namespace riven
