#pragma once

#include <stdexcept>
#include <vector>

#include "riven_cpp/common.hpp"

namespace riven {

// Applies a k-qubit operator G (2^k x 2^k) to `vec` (a full 2^n amplitude
// vector) on `targets` in place, in O(2^n) time and O(2^k) extra memory.
inline void apply_operator(Vec& vec, const Mat& G, const std::vector<int>& targets, int n) {
    const int k = static_cast<int>(targets.size());
    if (k <= 0 || k > n) {
        throw std::invalid_argument("apply_operator: target count must be in [1, num_qubits]");
    }
    const int gdim = 1 << k;
    const int dim = 1 << n;
    if (G.rows() != gdim || G.cols() != gdim) {
        throw std::invalid_argument("apply_operator: operator dimension does not match target count");
    }
    std::vector<int> bitpos(k);
    for (int i = 0; i < k; ++i) {
        if (targets[i] < 0 || targets[i] >= n) {
            throw std::out_of_range("apply_operator: target qubit out of range");
        }
        for (int j = 0; j < i; ++j) {
            if (targets[i] == targets[j]) {
                throw std::invalid_argument("apply_operator: duplicate target qubit");
            }
        }
        bitpos[i] = n - 1 - targets[i];
    }

    Vec buf(gdim);
    Vec out(gdim);
    std::vector<int> idx(gdim);
    for (int base = 0; base < dim; ++base) {
        bool is_leader = true;
        for (int i = 0; i < k; ++i) {
            if ((base >> bitpos[i]) & 1) {
                is_leader = false;
                break;
            }
        }
        if (!is_leader) continue;

        for (int s = 0; s < gdim; ++s) {
            int index = base;
            for (int i = 0; i < k; ++i) {
                int bit = (s >> (k - 1 - i)) & 1;
                if (bit) index |= (1 << bitpos[i]);
            }
            idx[s] = index;
            buf(s) = vec(index);
        }
        out.noalias() = G * buf;
        for (int s = 0; s < gdim; ++s) vec(idx[s]) = out(s);
    }
}

}  // namespace riven
