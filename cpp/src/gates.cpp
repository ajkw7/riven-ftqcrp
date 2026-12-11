#include "riven_cpp/gates.hpp"

#include <cmath>

namespace riven::gates {

static const cplx I_UNIT(0.0, 1.0);

Mat2 I() { return Mat2::Identity(); }

Mat2 X() {
    Mat2 m;
    m << 0, 1, 1, 0;
    return m;
}

Mat2 Y() {
    Mat2 m;
    m << 0, -I_UNIT, I_UNIT, 0;
    return m;
}

Mat2 Z() {
    Mat2 m;
    m << 1, 0, 0, -1;
    return m;
}

Mat2 H() {
    Mat2 m;
    double s = 1.0 / std::sqrt(2.0);
    m << s, s, s, -s;
    return m;
}

Mat2 S() {
    Mat2 m;
    m << 1, 0, 0, I_UNIT;
    return m;
}

Mat2 Sdg() {
    Mat2 m;
    m << 1, 0, 0, -I_UNIT;
    return m;
}

Mat2 T() {
    Mat2 m;
    m << 1, 0, 0, std::exp(I_UNIT * (kPi / 4.0));
    return m;
}

Mat2 Tdg() {
    Mat2 m;
    m << 1, 0, 0, std::exp(-I_UNIT * (kPi / 4.0));
    return m;
}

Mat2 Rx(double theta) {
    Mat2 m;
    double c = std::cos(theta / 2.0), s = std::sin(theta / 2.0);
    m << c, -I_UNIT * s, -I_UNIT * s, c;
    return m;
}

Mat2 Ry(double theta) {
    Mat2 m;
    double c = std::cos(theta / 2.0), s = std::sin(theta / 2.0);
    m << c, -s, s, c;
    return m;
}

Mat2 Rz(double theta) {
    Mat2 m;
    m << std::exp(-I_UNIT * (theta / 2.0)), 0, 0, std::exp(I_UNIT * (theta / 2.0));
    return m;
}

Mat2 Phase(double theta) {
    Mat2 m;
    m << 1, 0, 0, std::exp(I_UNIT * theta);
    return m;
}

Mat2 U(double theta, double phi, double lambda) {
    Mat2 m;
    double c = std::cos(theta / 2.0), s = std::sin(theta / 2.0);
    m << c, -std::exp(I_UNIT * lambda) * s, std::exp(I_UNIT * phi) * s,
        std::exp(I_UNIT * (phi + lambda)) * c;
    return m;
}

Mat4 CNOT() {
    Mat4 m = Mat4::Zero();
    m(0, 0) = 1;
    m(1, 1) = 1;
    m(2, 3) = 1;
    m(3, 2) = 1;
    return m;
}

Mat4 CZ() {
    Mat4 m = Mat4::Identity();
    m(3, 3) = -1;
    return m;
}

Mat4 SWAP() {
    Mat4 m = Mat4::Zero();
    m(0, 0) = 1;
    m(1, 2) = 1;
    m(2, 1) = 1;
    m(3, 3) = 1;
    return m;
}

Mat Toffoli() {
    Mat m = Mat::Identity(8, 8);
    m(6, 6) = 0;
    m(7, 7) = 0;
    m(6, 7) = 1;
    m(7, 6) = 1;
    return m;
}

}  // namespace riven::gates
