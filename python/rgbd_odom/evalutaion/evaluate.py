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
import os
import subprocess
from pathlib import Path

import numpy as np
import typer
from rpe import compute_rpe
from tqdm import tqdm

app = typer.Typer(rich_markup_mode="rich")


def run_linux_process(command):
    try:
        # Run the Linux process
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        return result.stdout
    except subprocess.CalledProcessError as e:
        print(f"Error executing command: {e}")
        return None


def append_to_file(content, file_path):
    try:
        # Append content to the file
        with open(file_path, "a") as file:
            file.write(content)
    except Exception as e:
        print(f"Error appending to file: {e}")


def find(path, filename):
    found_files = []
    for root, _, files in os.walk(path):
        for x in files:
            if filename in x:
                found_files.append(os.path.join(root, x))
    return found_files


@app.command()
def evaluation_pipeline(
    data_path: Path = typer.Argument(..., help="your data path"),
    output_path: Path = typer.Argument(..., help="Output folder"),
):
    rpe = []
    delta_list = [1, 2, 5, 10]
    output_folder = os.path.join(output_path, data_path.stem)
    os.makedirs(output_folder, exist_ok=True)
    file_path = "eval.txt"
    rpe_path = "rpe.txt"
    eval_file = os.path.join(output_folder, file_path)
    rpe_file = os.path.join(output_folder, rpe_path)
    # Define the Linux command to run
    for _ in tqdm(range(10)):
        linux_command = f"rgbd_odom_pipeline --dataloader tum {data_path}"
        # Run the Linux process
        result = run_linux_process(linux_command)
        # Check if the result is valid
        if result is not None:
            # Define the file path to append the result
            # Append the result to the file
            append_to_file(result, eval_file)
        # compute the rpe using evo
    gt_trajectory_files = find(f"{Path.cwd()}/results", f"{data_path.stem}_gt_tum.txt")
    est_trajectory_files = find(f"{Path.cwd()}/results", f"{data_path.stem}_poses_tum.txt")
    for gt, est in zip(gt_trajectory_files, est_trajectory_files):
        rpe.append(compute_rpe(gt, est, delta_list=delta_list))
    f = open(rpe_file, "w")
    f.write(f"RPE mean: rot, delta = {delta_list}, {np.mean(np.array(rpe),axis=0)}")
    f.close()
    print(f"RPE mean: rot, delta = {delta_list}, {np.mean(np.array(rpe),axis=0)}")


if __name__ == "__main__":
    app()
