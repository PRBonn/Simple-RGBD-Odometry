#pragma once
#include <sophus/se3.hpp>

// #include "VoxelHashMap.hpp"
#include "rgbd_odom/src/Frame.hpp"

namespace rgbd_odom::pipeline {

struct RGBDConfig {
    // map params
    double max_correspondence_distance_ = 0.2;
    double voxel_size_ = 0.5;
    double max_distance_ = 5.0;
    int max_points_per_voxel_ = 20;

    // cam params
    double fx{};
    double fy{};
    double cx{};
    double cy{};

    // depth params
    double depth_factor{};
    double min_range{};
    double max_range{};
    // TODO: think if adaptive threshold works
};

class RgbdOdom {
public:
    explicit RgbdOdom(const RGBDConfig &config)
        : config_(config),
          voxel_map_(config.voxel_size_, config.max_distance_, config.max_points_per_voxel_){};

    Sophus::SE3d GetPredictionModel() const;
    Eigen::Matrix3d GetIntrinsics() const;
    void RegisterFrame(const Frame &frame);
    std::vector<Sophus::SE3d> poses_{};
    RGBDConfig config_{};
    VoxelHashMap voxel_map_;
};
}  // namespace rgbd_odom::pipeline
