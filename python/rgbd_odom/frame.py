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

import numpy as np

from rgbd_odom.pybind import rgbd_odom_pybind


class Frame:
    def __init__(self, keypoints, descriptors, depth_values, intrinsics):
        assert len(keypoints) == len(descriptors)
        assert len(keypoints) == len(depth_values)
        self.keypoints = keypoints
        self.descriptors = descriptors
        self.depth_values = depth_values
        self.intrinsics = intrinsics
        self._frame = rgbd_odom_pybind._Frame(
            rgbd_odom_pybind._Vector2dVector(keypoints),
            rgbd_odom_pybind._Vector32iVector(descriptors),
            depth_values,
            intrinsics,
        )

    def point_cloud(self, pose=np.eye(4)) -> np.ndarray:
        return np.asarray(self._frame._transform_and_unproject_keypoints(pose))

    def point2d_to_3d(self, point, depth):
        return np.asarray(self._frame._point2d_to_3d(point, depth))

    def point3d_to_2d(self, point):
        return np.asarray(self._frame._point3d_to_2d(point))
