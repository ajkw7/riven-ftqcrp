#pragma once

#include "riven_cpp/common.hpp"

namespace riven::gates {

Mat2 I();
Mat2 X();
Mat2 Y();
Mat2 Z();
Mat2 H();
Mat2 S();
Mat2 Sdg();
Mat2 T();
Mat2 Tdg();
Mat2 Rx(double theta);
Mat2 Ry(double theta);
Mat2 Rz(double theta);
Mat2 Phase(double theta);
// General single-qubit unitary in the standard (theta, phi, lambda) form.
Mat2 U(double theta, double phi, double lambda);

// Two-qubit gates, acting on (targets[0]=control/first, targets[1]=second)
// as a 4x4 matrix in basis order |q0 q1>.
Mat4 CNOT();
Mat4 CZ();
Mat4 SWAP();

// Three-qubit Toffoli (CCX), basis order |c1 c2 t>.
Mat Toffoli();

}  // namespace riven::gates
