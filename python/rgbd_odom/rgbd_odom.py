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

from typing import List, Sequence
import cv2 as cv
import numpy as np

from rgbd_odom.config import RGBDConfig
from rgbd_odom.frame import Frame
from rgbd_odom.mapping import get_voxel_map
from rgbd_odom.preprocess import keypoints_filter
from rgbd_odom.ransac import Ransac

RED = np.array([128, 0, 0]) / 255.0
BLACK = np.array([0, 0, 0]) / 255.0
BLUE = np.array([0.4, 0.5, 0.9])

class RGBDOdom:
    def __init__(self, intrinsics: np.ndarray, config: RGBDConfig):
        self.poses = []
        self.timestamps = []
        self.config = config
        self.local_map = get_voxel_map(self.config)
        self.bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=False)
        self.ransac = Ransac(
            probability=0.99,
            reprojection_error=8.0,
        )
        self.intrinsics = intrinsics
        self.orb = cv.ORB_create(self.config.descriptor.num_descriptors)

    def register_frame(
        self,
        rgb_img: np.ndarray,
        depth_img: np.ndarray,
    ):
        gray_img = cv.cvtColor(rgb_img, cv.COLOR_RGB2GRAY)

        keypoints, descriptors = self.orb.detectAndCompute(gray_img, mask=None)

        keypoints, descriptors, depth_values = keypoints_filter(
            self.config, keypoints, descriptors, depth_img
        )

        frame = Frame(keypoints, descriptors, depth_values, self.intrinsics)

        # Compute initial_guess
        const_velocity_model = self.get_prediction_model()
        last_pose = self.poses[-1] if self.poses else np.eye(4)
        initial_guess = last_pose @ const_velocity_model

        # Run register_frame
        new_pose, corresp_tuple = self.register_frame_to_map(
            frame,
            initial_guess,
        )
        self.local_map.update(frame, new_pose)

        self.poses.append(new_pose)
        return frame.point_cloud(initial_guess), corresp_tuple

    def get_prediction_model(self):
        if len(self.poses) < 2:
            return np.eye(4)
        return np.linalg.inv(self.poses[-2]) @ self.poses[-1]

    def register_frame_to_map(self, frame, initial_guess):
        map_keypoints, map_descriptors = self.local_map.get_points_descriptors(
            initial_guess, self.config.registration.search_radius
        )

        filtered_frame, filtered_map_keypts = self.knnmatch_desc_and_ratio_test(
            frame, map_keypoints, map_descriptors
        )

        if len(filtered_map_keypts) < 4:
            print(f"points less than 4")
            corresp_tuple = (np.array([]), np.array([]))
            return initial_guess, corresp_tuple

        pose_camera_in_world_frame, inliers = self.ransac.ransac_kabsch_umeyama(
            filtered_frame,
            filtered_map_keypts,
            initial_guess,
            self.intrinsics,
            self.config.registration.max_correspondence_distance,
        )

        if inliers is None:
            return initial_guess, (np.array([]), np.array([]))

        ##for visualization of corresp
        inliers = np.array(inliers).astype(int)
        frame_pcd = filtered_frame.point_cloud(pose_camera_in_world_frame)[inliers]
        map_pcd = filtered_map_keypts[inliers]

        # for visualizing matches
        corresp_tuple = (frame_pcd, map_pcd)

        return pose_camera_in_world_frame, corresp_tuple

    def knnmatch_desc_and_ratio_test(
        self, frame: Frame, map_keypoints: np.ndarray, map_descriptors: np.ndarray
    ):
        matches = self.bf.knnMatch(
            frame.descriptors.astype(np.uint8), map_descriptors.astype(np.uint8), k=2
        )
        good_matches = self.ratio_test(matches)

        filtered_map_keypts = np.array(
            [map_keypoints[idx.trainIdx].astype(np.float64) for idx in good_matches]
        )
        inlier_indices_frame = np.array([idx.queryIdx for idx in good_matches], dtype=int)

        filtered_frame = Frame(
            frame.keypoints[inlier_indices_frame],
            frame.descriptors[inlier_indices_frame],
            frame.depth_values[inlier_indices_frame],
            frame.intrinsics,
        )
        return filtered_frame, filtered_map_keypts

    def ratio_test(self, matches: Sequence[Sequence[cv.DMatch]], ratio: float = 0.7) -> List:
        return [
            match[0]
            for match in matches
            if len(match) == 2 and match[0].distance < ratio * match[1].distance
        ]
