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

#pragma once
#include <Eigen/Core>
#include <sophus/se3.hpp>
#include <vector>
namespace rgbd_odom {

using Vector32i = Eigen::Matrix<int, 32, 1>;
using Vector3dVector = std::vector<Eigen::Vector3d>;
using Vector2dVector = std::vector<Eigen::Vector2d>;
using Vector32iVector = std::vector<Vector32i>;

struct Frame {
    explicit Frame(const Vector2dVector &keypoints,
                   const Vector32iVector &descriptors,
                   const std::vector<double> &depth_values,
                   const Eigen::Matrix3d &intrinsics)
        : keypoints_(keypoints),
          descriptors_(descriptors),
          depth_values_(depth_values),
          intrinsics_(intrinsics){};

    Vector3dVector TransformAndUnprojectKeypoints(const Sophus::SE3d &pose) const;

    Vector2dVector keypoints_;
    Vector32iVector descriptors_;  // orb descriptors
    std::vector<double> depth_values_;
    Eigen::Matrix3d intrinsics_;
};
}  // namespace rgbd_odom
