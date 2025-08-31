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
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

#include <Eigen/Core>
#include <memory>
#include <sophus/se3.hpp>
#include <sophus/so3.hpp>
#include <tuple>
#include <vector>

#include "rgbd_odom/metrics/Metrics.hpp"
#include "rgbd_odom/src/Frame.hpp"
#include "rgbd_odom/src/Ransac.hpp"
#include "rgbd_odom/src/VoxelMap.hpp"
#include "stl_vector_eigen.h"

namespace py = pybind11;
using namespace py::literals;
using Vector32i = Eigen::Matrix<int, 32, 1>;
using Vector32iVector = std::vector<Vector32i>;

PYBIND11_MAKE_OPAQUE(std::vector<Eigen::Vector2d>);
PYBIND11_MAKE_OPAQUE(std::vector<Eigen::Vector3d>);
PYBIND11_MAKE_OPAQUE(std::vector<Vector32i>);

namespace rgbd_odom {
PYBIND11_MODULE(rgbd_odom_pybind, m) {
    // construct required external bindings
    auto vector2dvector = pybind_eigen_vector_of_vector<Eigen::Vector2d>(
        m, "_Vector2dVector", "std::vector<Eigen::Vector2d>",
        py::py_array_to_vectors_double<Eigen::Vector2d>);
    auto vector3dvector = pybind_eigen_vector_of_vector<Eigen::Vector3d>(
        m, "_Vector3dVector", "std::vector<Eigen::Vector3d>",
        py::py_array_to_vectors_double<Eigen::Vector3d>);
    auto vector32ivector = pybind_eigen_vector_of_vector<Vector32i>(
        m, "_Vector32iVector", "std::vector<Vector32i>", py::py_array_to_vectors_int<Vector32i>);
    // Frame Representaion
    py::class_<Frame> frame(m, "_Frame", "Don't use this");
    frame
        .def(py::init<const std::vector<Eigen::Vector2d> &, const Vector32iVector &,
                      const std::vector<double> &, const Eigen::Matrix3d &>())
        .def(
            "_transform_and_unproject_keypoints",
            [](Frame &self, const Eigen::Matrix4d &T) {
                Sophus::SE3d pose(T);
                return self.TransformAndUnprojectKeypoints(pose);
            },
            "pose"_a);

    // pnpransac
    py::class_<Ransac> ransac(m, "_Ransac", "Don't use this");
    ransac.def(py::init<double, double>(), "probability"_a, "reprojection_error"_a)
        .def("_ransac_kabsch_umeyama", &Ransac::RansacKabschUmeyama, "frame"_a, "map_points"_a,
             "initial_guess"_a, "intrinsics"_a, "correspondence_threshold"_a);

    // m.def(
    // "_least_squares_pnp",
    // []() {
    // // Sophus::SE3d Twc(initial_guess);
    // return rgbd_odom::LeastSquaresPNP(img_points, world_points, intrinsics, Twc, max_iters);
    // },
    // "img_points"_a, "world_points"_a, "intrinsics"_a, "initial_guess"_a, "max_iters"_a,
    // "threshold"_a);
    // Map representation
    py::class_<VoxelMap> internal_map(m, "_VoxelMap", "Don't use this");
    internal_map
        .def(py::init<double, double, int>(), "voxel_size"_a, "max_distance"_a,
             "max_points_per_voxel"_a)
        .def("_clear", &VoxelMap::Clear)
        .def("_empty", &VoxelMap::Empty)

        // fix the update stuff
        .def(
            "_update",
            [](VoxelMap &self, const Frame &frame, const Eigen::Matrix4d &T) {
                Sophus::SE3d pose(T);
                self.Update(frame, pose);
            },
            "frame"_a, "pose"_a)

        .def("_remove_far_away_points", &VoxelMap::RemovePointsFarFromLocation, "origin"_a)
        .def("_point_cloud", &VoxelMap::Pointcloud)
        .def(
            "_get_points_descriptors",
            [](VoxelMap &self, const Eigen::Matrix4d &T, double search_radius) {
                Sophus::SE3d pose(T);
                return self.GetPointsDescriptors(pose, search_radius);
            },
            "pose"_a, "search_radius"_a);

    // Metrics
    m.def("_kitti_relative_error", &metrics::KittiRelativeError, "gt_poses"_a, "results_poses"_a);
}

}  // namespace rgbd_odom
