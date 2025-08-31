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
#include "Ransac.hpp"

#include <Eigen/Core>
#include <Eigen/SVD>
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <random>
#include <sophus/se3.hpp>
#include <tuple>
#include <vector>

#include "PNP.hpp"
namespace {

struct KeypointPair {
    KeypointPair &operator+=(const KeypointPair &rhs) {
        this->ref += rhs.ref;
        this->query += rhs.query;
        return *this;
    }

    friend KeypointPair operator+(KeypointPair lhs, const KeypointPair &rhs) { return lhs += rhs; }
    friend KeypointPair operator/(KeypointPair lhs, const double divisor) {
        lhs.ref /= divisor;
        lhs.query /= divisor;
        return lhs;
    }

    Eigen::Vector3d ref = Eigen::Vector3d::Zero();
    Eigen::Vector3d query = Eigen::Vector3d::Zero();
};

using MatchedKeypoints = std::vector<KeypointPair>;

Sophus::SE3d KabschUmeyama(const MatchedKeypoints &matched_keypoints) {
    const auto num_points = static_cast<double>(matched_keypoints.size());
    KeypointPair mean =
        std::reduce(matched_keypoints.cbegin(), matched_keypoints.cend(), KeypointPair()) /
        num_points;
    Eigen::Matrix3d covariance_matrix =
        std::transform_reduce(matched_keypoints.cbegin(), matched_keypoints.cend(),
                              Eigen::Matrix3d().setZero(), std::plus<Eigen::Matrix3d>(),
                              [&](const auto &keypoint_pair) {
                                  return (keypoint_pair.ref - mean.ref) *
                                         ((keypoint_pair.query - mean.query).transpose());
                              }) /
        num_points;

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(covariance_matrix,
                                          Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d W = Eigen::Matrix3d::Identity();
    if (svd.matrixV().determinant() * svd.matrixU().determinant() < 0) {
        W(2, 2) = -1.0;
    }
    Eigen::Matrix3d R = svd.matrixU() * W * svd.matrixV().transpose();
    Eigen::Vector3d t = mean.query - R * mean.ref;
    return {R, t};
}

constexpr double inliers_ratio = 0.1;
constexpr double probability_success = 0.9999;
constexpr int min_points = 3;
// this cannot be const expr till cpp20
const int __RANSAC_TRIALS__ = static_cast<int>(std::ceil(
    std::log(1.0 - probability_success) / std::log(1.0 - std::pow(inliers_ratio, min_points))));
}  // namespace

namespace rgbd_odom {
std::tuple<Eigen::Matrix4d, std::vector<int>> Ransac::RansacKabschUmeyama(
    const Frame &frame,
    const Vector3dVector &world_pts,
    const Eigen::Matrix4d &initial_guess,
    const Eigen::Matrix3d &intrinsics,
    const double max_correspondence_threshold) const {
    Sophus::SE3d T(initial_guess);
    const auto frame_keypts_3d = frame.TransformAndUnprojectKeypoints(T);
    const size_t max_inliers = std::max({frame_keypts_3d.size(), world_pts.size()});

    std::vector<int> indices(max_inliers);
    std::iota(indices.begin(), indices.end(), 0);

    std::vector<int> sample_indices;
    sample_indices.reserve(min_points);
    std::vector<int> inlier_indices;
    inlier_indices.reserve(max_inliers);

    Sophus::SE3d optimal_pose;
    std::vector<int> optimal_inlier_indices;
    optimal_inlier_indices.reserve(max_inliers);
    std::vector<std::size_t> world_indices(world_pts.size());
    std::iota(world_indices.begin(), world_indices.end(), 0);

    int iter = 0;

    std::mt19937 random_generator{std::random_device{}()};

    while (iter++ < __RANSAC_TRIALS__ && static_cast<float>(optimal_inlier_indices.size()) <
                                             0.9 * static_cast<float>(max_inliers)) {
        inlier_indices.clear();
        sample_indices.clear();
        std::sample(indices.begin(), indices.end(), std::back_inserter(sample_indices), min_points,
                    random_generator);
        MatchedKeypoints sample_points(sample_indices.size());
        std::transform(sample_indices.cbegin(), sample_indices.cend(), sample_points.begin(),
                       [&](const auto &idx) {
                           return KeypointPair({frame_keypts_3d[idx], world_pts[idx]});
                       });
        auto pose = KabschUmeyama(sample_points);
        std::ranges::copy_if(world_indices, std::back_inserter(inlier_indices),
                             [&](const auto &idx) {
                                 return (pose * frame_keypts_3d[idx] - world_pts[idx]).norm() <
                                        max_correspondence_threshold;
                             });
        if (inlier_indices.size() > optimal_inlier_indices.size()) {
            optimal_inlier_indices = inlier_indices;
            optimal_pose = pose;
        }
    }
    std::vector<Eigen::Vector2d> inlier_points2d;
    inlier_points2d.reserve(optimal_inlier_indices.size());
    std::vector<Eigen::Vector3d> inlier_points3d;
    inlier_points3d.reserve(optimal_inlier_indices.size());
    std::ranges::for_each(optimal_inlier_indices, [&](auto &idx) {
        inlier_points2d.emplace_back(frame.keypoints_[idx]);
        inlier_points3d.emplace_back(world_pts[idx]);
    });
    T = optimal_pose * T;
    T = LeastSquaresPNP(inlier_points2d, inlier_points3d, intrinsics, T);
    return std::make_tuple(T.matrix(), optimal_inlier_indices);
}

}  // namespace rgbd_odom
