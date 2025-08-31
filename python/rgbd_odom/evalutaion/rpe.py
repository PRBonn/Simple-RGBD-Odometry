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

from typing import List

import argh
import numpy as np
from evo.core import metrics, sync
from evo.core.metrics import RPE, PoseRelation
from evo.tools import file_interface


def compute_rpe(gt_file: str, computed_file: str, delta_list: List[int]):
    # Read ground truth and computed trajectories
    traj_ref = file_interface.read_tum_trajectory_file(gt_file)
    traj_est = file_interface.read_tum_trajectory_file(computed_file)
    traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est)

    # Check if trajectories were read successfully
    if traj_est is None or traj_ref is None:
        print("Error: Unable to read trajectory files.")
        return []

    # Perform RPE calculation
    results = []
    data = (traj_ref, traj_est)
    # compute rmse in rotation:
    rpe_metric = RPE(delta=1, pose_relation=PoseRelation.rotation_part)
    rpe_metric.process_data(data)
    rpe_stat = rpe_metric.get_statistic(metrics.StatisticsType.rmse)
    print("RMSE RPE ROT:", rpe_stat)
    results.append(rpe_stat.real)
    # rmse in translation
    for delta in delta_list:
        rpe_metric = RPE(delta=delta)
        rpe_metric.process_data(data)
        rpe_stat = rpe_metric.get_statistic(metrics.StatisticsType.rmse)
        # Print results
        print(f"RMSE RPE Trans delta={delta}: {rpe_stat}")
        results.append(rpe_stat.real)
    return np.array(results)
