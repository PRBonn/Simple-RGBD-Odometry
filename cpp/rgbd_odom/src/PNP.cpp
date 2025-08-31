// MIT License
//
// Copyright (c) 2025, Sumanth Nagulavancha, Dhagash Desai, Saurabh Gupta, Luca Lobefaro,
// Ignacio Vizzo, Tiziano Guadagnino, Cyrill Stachniss.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "PNP.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <numeric>
#include <sophus/se3.hpp>
#include <vector>

namespace Eigen {
using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix2_3d = Eigen::Matrix<double, 2, 3>;
using Matrix2_6d = Eigen::Matrix<double, 2, 6>;
using Matrix3_6d = Eigen::Matrix<double, 3, 6>;
}  // namespace Eigen

namespace {
constexpr int MAX_ITERATIONS_ = 1000;
constexpr double THRESHOLD_ = 1e-3;
constexpr double square(const double &x) { return x * x; }
}  // namespace

namespace rgbd_odom {
Sophus::SE3d LeastSquaresPNP(const Vector2dVector &points2d,
                             const Vector3dVector &points3d,
                             const Eigen::Matrix3d &intrinsics,
                             const Sophus::SE3d &initial_guess) {
    auto prediction_and_jacobian = [&intrinsics](const Eigen::Vector3d &point3d,
                                                 const Sophus::SE3d &T) {
        const auto p_camera = T.inverse() * point3d;
        const auto p_hom = intrinsics * p_camera;
        Eigen::Matrix2_3d J_hom = Eigen::Matrix2_3d::Zero();
        J_hom(0, 0) = 1.0 / p_hom.z();
        J_hom(1, 1) = 1.0 / p_hom.z();
        J_hom(0, 2) = -p_hom.x() / (p_hom.z() * p_hom.z());
        J_hom(1, 2) = -p_hom.y() / (p_hom.z() * p_hom.z());

        Eigen::Matrix3_6d J_icp = Eigen::Matrix3_6d::Zero();
        J_icp.block<3, 3>(0, 0) = -1.0 * Eigen::Matrix3d::Identity();
        J_icp.block<3, 3>(0, 3) = Sophus::SO3d::hat(point3d);

        const auto p_img = (1.0 / p_hom.z()) * p_hom.template head<2>();
        const Eigen::Matrix2_6d J = J_hom * intrinsics * T.rotationMatrix().transpose() * J_icp;
        return std::make_tuple(p_img, J);
    };

    Eigen::Vector6d dx = Eigen::Vector6d::Zero();
    auto T = initial_guess;
    std::vector<int> indices(points2d.size());
    std::iota(indices.begin(), indices.end(), 0);
    auto Kernel = [](const double &residual) { return 1.0 / residual; };
    Eigen::Matrix6d H = Eigen::Matrix6d::Zero();
    Eigen::Vector6d b = Eigen::Vector6d::Zero();
    int iter = 0;
    do {
        H.setZero();
        b.setZero();
        std::for_each(indices.cbegin(), indices.cend(), [&](const auto idx) {
            const auto [p_img, J] = prediction_and_jacobian(points3d[idx], T);
            const Eigen::Vector2d error = p_img - points2d[idx];
            const double residual = error.norm();
            const double w = Kernel(residual);
            H += J.transpose() * w * J;
            b -= J.transpose() * w * error;
        });
        dx = H.ldlt().solve(b);
        T = Sophus::SE3d::exp(dx) * T;
    } while (dx.norm() > THRESHOLD_ && iter++ < MAX_ITERATIONS_);
    return T;
}
}  // namespace rgbd_odom
