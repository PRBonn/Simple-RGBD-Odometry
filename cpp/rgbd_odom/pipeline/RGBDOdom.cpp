#include "RGBDOdom.hpp"

#include <opencv2/core/mat.hpp>
#include <sophus/se3.hpp>

#include "rgbd_odom/src/Registration.hpp"

namespace rgbd_odom::pipeline {

Sophus::SE3d RgbdOdom::GetPredictionModel() const {
    auto nposes = poses_.size();
    return nposes < 2 ? Sophus::SE3d{} : poses_[nposes - 2].inverse() * poses_[nposes - 1];
}

Eigen::Matrix3d RgbdOdom::GetIntrinsics() const {
    Eigen::Matrix3d intrinsics;
    intrinsics << config_.fx, 0, config_.cx, 0, config_.fy, config_.cy, 0, 0, 1;
    return intrinsics;
}

void RgbdOdom::RegisterFrame(const Frame &frame) {
    if (voxel_map_.Empty()) {
        poses_.empty() ? poses_.emplace_back() : poses_.emplace_back(poses_.back());
    }
    Sophus::SE3d initial_guess = (poses_.back() * GetPredictionModel()).inverse();
    Eigen::Matrix3d intrinsics = GetIntrinsics();
    rgbd_odom::RegisterFrame(frame, voxel_map_, initial_guess, poses_.back(),
                             config_.max_correspondence_distance_);
}

}  // namespace rgbd_odom::pipeline
