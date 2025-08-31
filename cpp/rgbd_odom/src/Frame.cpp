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
#include "Frame.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <sophus/se3.hpp>
#include <vector>
namespace rgbd_odom {
Vector3dVector Frame::TransformAndUnprojectKeypoints(const Sophus::SE3d &pose) const {
    const auto K_inv = intrinsics_.inverse();
    std::vector<Eigen::Vector3d> points(keypoints_.size());
    std::transform(keypoints_.cbegin(), keypoints_.cend(), depth_values_.cbegin(), points.begin(),
                   [&K_inv, &pose](const auto &keypoint, const auto &depth) {
                       const Eigen::Vector3d point_in_camera_frame =
                           depth * K_inv * Eigen::Vector3d(keypoint.x(), keypoint.y(), 1.0);
                       return pose * point_in_camera_frame;
                   });
    return points;
}
}  // namespace rgbd_odom
