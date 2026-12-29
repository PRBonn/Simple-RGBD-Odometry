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
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import natsort
import numpy as np

IMAGE_TYPES = ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage")
CAMERA_INFO_TYPE = "sensor_msgs/msg/CameraInfo"


class RosbagDataset:
    def __init__(
        self,
        data_dir: Path,
        rgb_topic: Optional[str] = None,
        depth_topic: Optional[str] = None,
        info_topic: Optional[str] = None,
        intrinsics: Optional[Sequence[float]] = None,
        max_time_diff: float = 0.02,
        *_,
        **__,
    ):
        """
        ROS1 / ROS2 bag dataloader. The depth images must be registered to the rgb camera.

        intrinsics: (fx, fy, cx, cy). If not given, they are read from the bag, either from
            info_topic or from the CameraInfo topic that belongs to rgb_topic.
        max_time_diff: maximum time difference [s] between associated rgb and depth images.
        """
        try:
            from rosbags.highlevel import AnyReader, AnyReaderError
            from rosbags.typesys import Stores, get_typestore
        except ModuleNotFoundError:
            print('rosbags library not installed, run "pip install -U rosbags rosbags-image"')
            sys.exit(1)

        self.data_dir = Path(data_dir)
        bag_paths = self._get_bag_paths(self.data_dir)
        if len(bag_paths) > 1:
            print("Reading multiple .bag files in directory:")
            print("\n".join([path.name for path in bag_paths]))
        try:
            self.bag = AnyReader(
                bag_paths,
                # Only used by old ROS2 bags that do not embed the message definitions
                default_typestore=get_typestore(Stores.ROS2_HUMBLE),
            )
            self.bag.open()
        except AnyReaderError as err:
            print(f"[ERROR] Can't open {self.data_dir} as a rosbag: {err}")
            print("If the bag was recorded with a newer ROS2, try: pip install -U rosbags")
            sys.exit(1)

        self.rgb_topic, self.depth_topic = self.check_topics(rgb_topic, depth_topic)
        self.intrinsics = (
            self._intrinsics_from_values(intrinsics)
            if intrinsics is not None
            else self._intrinsics_from_bag(info_topic)
        )

        # Associate rgb and depth images, msgs are identified by the time they were recorded
        self.connections = [
            x for x in self.bag.connections if x.topic in (self.rgb_topic, self.depth_topic)
        ]
        self.matches, self.timestamps = self._associate_images(max_time_diff)

        # Msgs are read sequentially, see __getitem__
        self._next_idx = None
        self._msgs = None
        self._pending = {}

        # Visualization Options
        self.use_global_visualizer = True

    def __len__(self):
        return len(self.matches)

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(f"Frame {idx} out of range, the dataset has {len(self)} frames")
        rgb_key, depth_key = self.matches[idx]
        if idx != self._next_idx:
            # Not a sequential access, (re)start reading the bag from the requested frame
            self._pending = {}
            # rosbags skips mcap chunks that end exactly at start, so begin 1 ns earlier
            self._msgs = self.bag.messages(
                connections=self.connections, start=min(rgb_key[1], depth_key[1]) - 1
            )
        rgb_msg, depth_msg = self._read_messages(rgb_key, depth_key)
        self._next_idx = idx + 1

        rgb, depth = self._to_rgb(rgb_msg), self._to_depth(depth_msg)
        if rgb.shape[:2] != depth.shape:
            print(
                f"[ERROR] rgb {rgb.shape[:2]} and depth {depth.shape} images differ in size. "
                "Please select a depth topic that is registered to the rgb camera."
            )
            sys.exit(1)
        return rgb, depth

    def get_intrinsics(self) -> np.ndarray:
        return self.intrinsics

    def get_frames_timestamps(self) -> np.ndarray:
        return self.timestamps

    # Bag reading ----------------------------------------------------------------------------------
    @staticmethod
    def _get_bag_paths(data_dir: Path) -> List[Path]:
        if data_dir.is_file():
            # ROS2 bags are directories, also accept any of the files inside of it
            bag_paths = [data_dir if data_dir.suffix == ".bag" else data_dir.parent]
        else:
            bag_paths = natsort.natsorted(data_dir.glob("*.bag")) or [data_dir]
        if bag_paths[0].suffix != ".bag" and not (bag_paths[0] / "metadata.yaml").exists():
            print(
                f"[ERROR] No rosbag found in {data_dir}: expected .bag files (ROS1) or a directory "
                "with a metadata.yaml (ROS2, recreate it with: ros2 bag reindex <directory>)"
            )
            sys.exit(1)
        return bag_paths

    def _read_messages(self, rgb_key, depth_key):
        while rgb_key not in self._pending or depth_key not in self._pending:
            connection, bag_time, rawdata = next(self._msgs)
            self._pending[(connection.topic, bag_time)] = (rawdata, connection.msgtype)
        msgs = [self.bag.deserialize(*self._pending[key]) for key in (rgb_key, depth_key)]
        # Matches are sorted in time, drop everything older than the current pair in each topic
        current = dict((rgb_key, depth_key))
        self._pending = {k: v for k, v in self._pending.items() if k[1] > current[k[0]]}
        return msgs

    def _associate_images(self, max_time_diff: float) -> Tuple[List, np.ndarray]:
        """One to one association of each rgb image with the closest depth image in time."""
        stamps: Dict[str, List] = {self.rgb_topic: [], self.depth_topic: []}
        for connection, bag_time, rawdata in self.bag.messages(connections=self.connections):
            stamp = self.bag.deserialize(rawdata, connection.msgtype).header.stamp
            # Integer nanoseconds, a float64 can't represent them
            header_time = stamp.sec * 10**9 + stamp.nanosec
            stamps[connection.topic].append((header_time or bag_time, bag_time))

        rgb, depth = (
            np.array(stamps[topic], dtype=np.int64).reshape(-1, 2)
            for topic in (self.rgb_topic, self.depth_topic)
        )
        if len(rgb) == 0 or len(depth) == 0:
            print(f"[ERROR] No messages in {self.rgb_topic} or {self.depth_topic}")
            sys.exit(1)

        depth_order = np.argsort(depth[:, 0], kind="stable")
        depth_times = depth[depth_order, 0]
        right = np.clip(np.searchsorted(depth_times, rgb[:, 0]), 0, len(depth) - 1)
        left = np.maximum(right - 1, 0)
        closest = np.where(
            np.abs(depth_times[left] - rgb[:, 0]) <= np.abs(depth_times[right] - rgb[:, 0]),
            left,
            right,
        )
        time_diff = np.abs(depth_times[closest] - rgb[:, 0])

        # Each depth image is used only once, by its closest rgb image
        best: Dict[int, int] = {}
        for rgb_idx in np.flatnonzero(time_diff <= max_time_diff * 1e9):
            depth_idx = closest[rgb_idx]
            if depth_idx not in best or time_diff[rgb_idx] < time_diff[best[depth_idx]]:
                best[depth_idx] = rgb_idx

        if not best:
            print(
                f"[ERROR] No rgb and depth images closer than {max_time_diff} s, "
                f"the smallest time difference is {time_diff.min() / 1e9:.4f} s."
            )
            sys.exit(1)

        pairs = sorted((rgb[r, 0], rgb[r, 1], depth[depth_order[d], 1]) for d, r in best.items())
        print(f"Associated {len(pairs)} frames from {len(rgb)} rgb and {len(depth)} depth images")
        matches = [
            ((self.rgb_topic, int(rgb_time)), (self.depth_topic, int(depth_time)))
            for _, rgb_time, depth_time in pairs
        ]
        return matches, np.array([pair[0] / 1e9 for pair in pairs])

    def _topics_of_type(self, *msgtypes: str) -> List[str]:
        return [topic for topic, info in self.bag.topics.items() if info.msgtype in msgtypes]

    def check_topics(
        self, rgb_topic: Optional[str], depth_topic: Optional[str]
    ) -> Tuple[str, str]:
        image_topics = self._topics_of_type(*IMAGE_TYPES)
        if rgb_topic in image_topics and depth_topic in image_topics:
            return rgb_topic, depth_topic

        for flag, topic in (("--rgb_topic", rgb_topic), ("--depth_topic", depth_topic)):
            if not topic:
                print(f"[ERROR] Missing topic, please provide the {flag} flag.")
            elif topic not in image_topics:
                print(f'[ERROR] "{topic}" is not an image topic, select a valid {flag}.')
        print("Available image topics:")
        print("\n".join(f"  {topic}" for topic in image_topics) or "  None")
        sys.exit(1)

    # Intrinsics -----------------------------------------------------------------------------------
    @staticmethod
    def _intrinsics_from_values(intrinsics: Sequence[float]) -> np.ndarray:
        fx, fy, cx, cy = intrinsics
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    def _find_info_topic(self, info_topics: List[str]) -> Optional[str]:
        """ROS convention: <camera>/camera_info is next to <camera>/<image>[/<transport>]"""
        namespace = self.rgb_topic
        while "/" in namespace:
            namespace = namespace.rsplit("/", 1)[0]
            if f"{namespace}/camera_info" in info_topics:
                return f"{namespace}/camera_info"
        return None

    def _intrinsics_from_bag(self, info_topic: Optional[str]) -> np.ndarray:
        info_topics = self._topics_of_type(CAMERA_INFO_TYPE)
        topic = info_topic or self._find_info_topic(info_topics)
        connections = [x for x in self.bag.connections if x.topic == topic]
        msg = None
        if topic in info_topics:
            for connection, _, rawdata in self.bag.messages(connections=connections):
                msg = self.bag.deserialize(rawdata, connection.msgtype)
                break
        if msg is None:
            print(
                f"[ERROR] Can't read the intrinsics from the bag (topic: {topic}). Please provide "
                "--intrinsics fx fy cx cy, or a valid --info_topic.\n"
                f"Available CameraInfo topics: {info_topics}"
            )
            sys.exit(1)

        # Fields are upper case in ROS1 and lower case in ROS2
        K = np.array(msg.K if hasattr(msg, "K") else msg.k, dtype=np.float64).reshape(3, 3)
        D = np.asarray(msg.D if hasattr(msg, "D") else msg.d)
        if K[0, 0] <= 0 or K[1, 1] <= 0:
            print(
                f"[ERROR] The camera in {topic} is not calibrated, "
                "please provide --intrinsics fx fy cx cy"
            )
            sys.exit(1)
        if np.any(D):
            print(f"[WARNING] {topic} has non-zero distortion, images are assumed to be rectified")
        print(
            f"Using intrinsics from {topic}: "
            f"fx={K[0, 0]:.3f} fy={K[1, 1]:.3f} cx={K[0, 2]:.3f} cy={K[1, 2]:.3f}"
        )
        return K

    # Image conversion -----------------------------------------------------------------------------
    @staticmethod
    def _to_rgb(msg) -> np.ndarray:
        if hasattr(msg, "format"):
            bgr = cv2.imdecode(np.asarray(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        from rosbags.image import message_to_cvimage

        return np.ascontiguousarray(message_to_cvimage(msg, "rgb8"))

    @staticmethod
    def _to_depth(msg) -> np.ndarray:
        """Depth in meters as float32, 0 for invalid pixels"""
        if hasattr(msg, "format"):
            data = np.asarray(msg.data, dtype=np.uint8)
            is_compressed_depth = "compressedDepth" in msg.format
            # compressed_depth_image_transport prepends a header: int32 and 2 float32 parameters
            image = cv2.imdecode(data[12:] if is_compressed_depth else data, cv2.IMREAD_UNCHANGED)
            if is_compressed_depth and msg.format.startswith("32FC1"):
                # Quantized inverse depth
                depth_quant_a, depth_quant_b = np.frombuffer(data[4:12].tobytes(), dtype="<f4")
                valid = image > 0
                depth = np.zeros(image.shape, dtype=np.float32)
                depth[valid] = depth_quant_a / (image[valid].astype(np.float32) - depth_quant_b)
                return depth
        else:
            from rosbags.image import message_to_cvimage

            image = message_to_cvimage(msg)

        # REP 118: integer images are in millimeters, floating point images in meters
        scale = 1e-3 if np.issubdtype(image.dtype, np.integer) else 1.0
        depth = image.astype(np.float32) * np.float32(scale)
        return np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
