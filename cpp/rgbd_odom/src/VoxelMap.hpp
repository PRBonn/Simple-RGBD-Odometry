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
#include <cstddef>
#include <map>
#include <sophus/se3.hpp>
#include <tuple>
#include <utility>
#include <vector>

#include "Frame.hpp"

using Voxel = Eigen::Vector3i;
namespace rgbd_odom {

struct VoxelMap {
    struct VoxelBlock {
        explicit VoxelBlock(const Eigen::Vector3d &point,
                            const Vector32i &descriptor,
                            int num_points)
            : num_points_(num_points) {
            keypoints_.emplace_back(point);
            descriptors_.emplace_back(descriptor);
        }

        inline void AddPoint(const Eigen::Vector3d &point, const Vector32i &descriptor) {
            if (keypoints_.size() > static_cast<size_t>(num_points_)) {
                keypoints_[index_of_last_insertion_] = point;
                descriptors_[index_of_last_insertion_] = descriptor;
                // TODO: validate on std deque
                index_of_last_insertion_ = index_of_last_insertion_ < keypoints_.size() - 1
                                               ? index_of_last_insertion_ + 1
                                               : 0;
            } else {
                keypoints_.emplace_back(point);
                descriptors_.emplace_back(descriptor);
            }
        }

        inline auto KeypointsAndDescriptors() { return std::make_pair(keypoints_, descriptors_); }

        std::vector<Eigen::Vector3d> keypoints_{};
        std::vector<Vector32i> descriptors_{};
        std::size_t index_of_last_insertion_ = 0;
        int num_points_;
    };

    struct VoxelComp {
        bool operator()(const Voxel &lhs, const Voxel &rhs) const {
            return (lhs.array() < rhs.array()).any();
        }
    };

    explicit VoxelMap(double voxel_size, double max_distance, int max_points_per_voxel)
        : voxel_size_(voxel_size),
          max_distance_(max_distance),
          max_points_per_voxel_(max_points_per_voxel) {}

    inline void Clear() { voxel_map_.clear(); }
    inline bool Empty() const { return voxel_map_.empty(); }

    void Update(const Frame &frame, const Sophus::SE3d &pose);

    void RemovePointsFarFromLocation(const Sophus::SE3d &pose);

    std::tuple<Vector3dVector, Vector32iVector> GetPointsDescriptors(const Sophus::SE3d &pose,
                                                                     double search_radius) const;

    Vector3dVector Pointcloud() const;

    double voxel_size_;
    double max_distance_;
    int max_points_per_voxel_;
    std::map<Voxel, VoxelBlock, VoxelComp> voxel_map_;
};
}  // namespace rgbd_odom
