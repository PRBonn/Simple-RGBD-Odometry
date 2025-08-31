# MIT License
#
# Copyright (c) 2025, Sumanth Nagulavancha, Dhagash Desai, Saurabh Gupta, Luca Lobefaro,
# Ignacio Vizzo, Tiziano Guadagnino, Cyrill Stachniss.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from typing import Tuple

import numpy as np

from rgbd_odom.config import RGBDConfig
from rgbd_odom.frame import Frame
from rgbd_odom.pybind import rgbd_odom_pybind


def get_voxel_map(config: RGBDConfig):
    return VoxelMap(
        voxel_size=config.mapping.voxel_size,
        max_distance=config.data.max_range,
        max_points_per_voxel=config.mapping.max_points_per_voxel,
    )


class VoxelMap:
    def __init__(self, voxel_size: float, max_distance: float, max_points_per_voxel: int):
        self._internal_map = rgbd_odom_pybind._VoxelMap(
            voxel_size=voxel_size,
            max_distance=max_distance,
            max_points_per_voxel=max_points_per_voxel,
        )

    def clear(self):
        return self._internal_map._clear()

    def empty(self):
        return self._internal_map._empty()

    def update(self, frame: Frame, pose: np.ndarray):
        """
        Add frame to the inernal map representaion.
        The origin is needed to remove the far away poitns
        """
        self._internal_map._update(frame._frame, pose)

    def add_points(self, points3d, descriptors):
        assert len(points3d) == len(descriptors)
        self._internal_map._add_points(rgbd_odom_pybind._Vector3dVector(points3d), descriptors)

    def remove_far_away_points(self, origin):
        self._internal_map._remove_far_away_points(origin)

    def point_cloud(self) -> np.ndarray:
        """Return the internal representaion as a np.array (pointcloud)."""
        return np.asarray(self._internal_map._point_cloud())

    def get_points_descriptors(
        self,
        pose: np.ndarray,
        search_radius: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get the pair of {points, descriptors} of the same size."""

        points3d, descriptors = self._internal_map._get_points_descriptors(pose, search_radius)
        return np.asarray(points3d), np.asarray(descriptors)
