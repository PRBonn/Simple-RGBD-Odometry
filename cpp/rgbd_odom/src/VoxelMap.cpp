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
#include "VoxelMap.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <iterator>
#include <numeric>
#include <ranges>
#include <sophus/se3.hpp>
#include <tuple>
#include <utility>
#include <vector>

#include "Frame.hpp"

namespace rgbd_odom {

std::tuple<Vector3dVector, Vector32iVector> VoxelMap::GetPointsDescriptors(
    const Sophus::SE3d &pose, double search_radius) const {
    Vector3dVector keypoints;
    keypoints.reserve(voxel_map_.size());
    Vector32iVector descriptors;
    descriptors.reserve(voxel_map_.size());
    std::for_each(voxel_map_.cbegin(), voxel_map_.cend(), [&](const auto &voxel) {
        const auto &[v, block] = voxel;
        const Eigen::Vector3d voxel_center = v.template cast<double>() * voxel_size_;
        const Eigen::Vector3d voxel_in_local_frame = pose.inverse() * voxel_center;
        if (voxel_in_local_frame.norm() < search_radius && voxel_in_local_frame.z() > 0.0) {
            keypoints.insert(keypoints.cend(), block.keypoints_.begin(), block.keypoints_.end());
            descriptors.insert(descriptors.cend(), block.descriptors_.begin(),
                               block.descriptors_.end());
        }
    });
    return std::make_tuple(keypoints, descriptors);
}

void VoxelMap::Update(const Frame &frame, const Sophus::SE3d &pose) {
    Vector3dVector keypoints = frame.TransformAndUnprojectKeypoints(pose);
    const auto &descriptors = frame.descriptors_;

    std::vector<int> feature_ids(keypoints.size());
    std::iota(feature_ids.begin(), feature_ids.end(), 0);

    std::for_each(feature_ids.cbegin(), feature_ids.cend(), [&](const int &feat_idx) {
        const auto &keypoint = keypoints[feat_idx];
        const auto &desc = descriptors[feat_idx];
        auto voxel = Voxel((keypoint / voxel_size_).template cast<int>());
        const auto &[it, success] =
            voxel_map_.insert({voxel, VoxelBlock(keypoint, desc, max_points_per_voxel_)});
        if (!success) {
            it->second.AddPoint(keypoint, desc);
        }
    });
    RemovePointsFarFromLocation(pose);
}

void VoxelMap::RemovePointsFarFromLocation(const Sophus::SE3d &pose) {
    std::vector<Voxel> to_be_removed;
    for (const auto &[voxel, voxel_block] : voxel_map_) {
        const Eigen::Vector3d voxel_center = voxel.template cast<double>() * voxel_size_;
        const Eigen::Vector3d voxel_in_local_frame = pose.inverse() * voxel_center;
        if (voxel_in_local_frame.norm() > max_distance_ || voxel_in_local_frame.z() < 0.0) {
            to_be_removed.emplace_back(voxel);
        }
    }
    // TODO check the time for these operation vs without ranges
    std::ranges::for_each(to_be_removed, [&](const auto &v) mutable { voxel_map_.erase(v); });
}

Vector3dVector VoxelMap::Pointcloud() const {
    Vector3dVector point_cloud;
    point_cloud.reserve(voxel_map_.size() * max_points_per_voxel_);
    for (const auto &[_, voxel_block] : voxel_map_) {
        std::transform(voxel_block.keypoints_.cbegin(), voxel_block.keypoints_.cend(),
                       std::back_inserter(point_cloud), [](const auto &p) { return p; });
    }
    return point_cloud;
}
}  // namespace rgbd_odom
