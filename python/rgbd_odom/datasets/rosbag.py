import glob
import sys
from collections import deque
from pathlib import Path
from typing import Deque, List, Tuple
import os
from threading import Thread

import natsort
import numpy as np


class RosbagDataset:
    def __init__(
        self, data_dir: Path, info_topic: str | list, rgb_topic: str, depth_topic: str, *_, **__
    ):
        """
        Ros2 dataloader
        TODO: aslo integrate ros1 bag files into the same dataloader
        """

        try:
            from rosbags.highlevel import AnyReader
            from rosbags.image import message_to_cvimage
        except ModuleNotFoundError:
            print('rosbags library not installed, run "pip install -U rosbags rosbags-image"')
            sys.exit(1)

        self.camera_info = info_topic
        self.data_dir = Path(data_dir)
        if data_dir.is_file():
            #  self.sequence_id = os.path.basename(data_dir).split(".")[0]
            self.bag = AnyReader([data_dir])
        else:
            bagfiles = [Path(path) for path in glob.glob(os.path.join(data_dir, "*.bag"))]
            if len(bagfiles) > 0:
                #  self.sequence_id = os.path.basename(bagfiles[0]).split(".")[0]
                self.bag = AnyReader(bagfiles)
            else:
                #  self.sequence_id = os.path.basename(data_dir).split(".")[0]
                self.bag = AnyReader([data_dir])

        if len(self.bag.paths) > 1:
            print("Reading multiple .bag files in directory:")
            print("\n".join(natsort.natsorted([path.name for path in self.bag.paths])))

        self.bag.open()
        self.rgb_topic, self.depth_topic = self.check_topic(rgb_topic, depth_topic)
        self.n_imgs = self.bag.topics[self.rgb_topic].msgcount

        # limit connections to selected topic
        self.img_connections = [
            x
            for x in self.bag.connections
            if (x.topic == self.rgb_topic or x.topic == self.depth_topic)
        ]
        self.msgs = self.bag.messages(connections=self.img_connections)
        self.intrinsics = self.get_intrinsics()
        self.rgb_frame_queue = deque(maxlen=30)
        self.depth_frame_queue = deque(maxlen=30)
        self.timestamps = []
        self.timme_sync_max_limit = 0.2

        # Visualization Options
        self.use_global_visualizer = True

        # Start reading the bag on a seperate thread, all this are meant for time syncing topics
        self.read_bag_into_buffer_thread = Thread(target=self.rgb_depth_buffer)
        self.read_bag_into_buffer_thread.start()
        #TODO: properly kill the thread


    def __len__(self):
        return self.n_imgs

    @staticmethod
    def to_sec(nsec: int):
        return float(nsec) / 1e9

    def check_topic(self, rgb_topic: str, depth_topic: str) -> Tuple[str, str]:
        # Extract all Image msg topics from the bagfile
        image_topics = [
            topic
            for topic, info in self.bag.topics.items()
            if info.msgtype == "sensor_msgs/msg/Image"
        ]

        def print_available_topics_and_exit():
            print("-" * 50)
            if image_topics:
                print("Available image topics:")
                for t in image_topics:
                    print(f"  --topic {t}")
            else:
                print("[ERROR] No sensor_msgs/msg/Image topics found in this dataset.")
            print("-" * 50)
            sys.exit(1)

        # 1. Fail fast: no Image topics at all
        if not image_topics:
            print("[ERROR] Your dataset does not contain any sensor_msgs/msg/Image topic.")
            print_available_topics_and_exit()

        # 2. Happy path: both topics given and valid
        if rgb_topic in image_topics and depth_topic in image_topics:
            return rgb_topic, depth_topic

        # 3. Error handling
        if not rgb_topic or not depth_topic:
            print(
                "[ERROR] Missing topic(s). "
                "Please provide both --rgb_topic and --depth_topic flags."
            )

        if rgb_topic and rgb_topic not in image_topics:
            print(
                f'[ERROR] Dataset does not contain any messages with the topic "{rgb_topic}". '
                "Please select a valid topic with --rgb_topic."
            )

        if depth_topic and depth_topic not in image_topics:
            print(
                f'[ERROR] Dataset does not contain any messages with the topic "{depth_topic}". '
                "Please select a valid topic with --depth_topic."
            )

        print_available_topics_and_exit()

    def get_intrinsics(self) -> np.ndarray:
        #  intrinsics = np.array(([fx, 0, cx], [0, fy, cy], [0, 0, 1]))  # focal length x
        if isinstance(self.camera_info, List):
            try:
                self.calibration_matrix = (
                    np.array(self.camera_info).reshape((3, 3)).astype(np.float32)
                )
                return self.calibration_matrix
            except ValueError:
                print(
                    "Invalid camera_info: expected either a topic name (str)",
                    "or a list of 9 float values representing the 3x3 camera calibration matrix.",
                )
                sys.exit(1)

        else:
            camera_info_topics = [
                topic
                for topic, info in self.bag.topics.items()
                if info.msgtype == "sensor_msgs/msg/CameraInfo"
            ]
            if self.camera_info not in camera_info_topics:
                print(
                    "Invalid camera_info topuic: expected either a file path (str)",
                    "or a list of 9 float values representing the 3x3 camera calibration matrix.",
                    f"Available topics are: {camera_info_topics}",
                )
                sys.exit(1)

            self.sensor_info_connections = [
                x for x in self.bag.connections if (x.topic == self.camera_info)
            ]

            msgs = self.bag.messages(connections=self.sensor_info_connections)
            connection, _, rawdata = next(msgs)
            msg = self.bag.deserialize(rawdata, connection.msgtype)
            return msg.k

    def rgb_depth_buffer(self):
        while self.bag.isopen:
            if len(self.rgb_frame_queue) < 20 or len(self.depth_frame_queue) < 20:
                try:
                    connection, timestamp, rawdata = next(self.msgs)
                except:
                    continue
                msg = self.bag.deserialize(rawdata, connection.msgtype)
                if connection.topic == self.rgb_topic:
                    self.rgb_frame_queue.append((message_to_cvimage(msg), self.to_sec(timestamp)))
                elif connection.topic == self.depth_topic:
                    self.depth_frame_queue.append((message_to_cvimage(msg), self.to_sec(timestamp)))

    def get_timestamps(self):
        return self.timestamps

    def get_synced_rgb_depth_buffer(self):
        """
        function to do depth rgb time sync and skip a frame if no close match is found
        """
        if self.rgb_depth_buffer and self.depth_frame_queue:
            rgb_frame, rgb_timestamp = self.rgb_frame_queue.popleft()
            depth_frame, depth_timestamp = min(
                self.depth_frame_queue, key=lambda x: abs(x[1] - rgb_timestamp)
            )

            if abs(depth_timestamp - rgb_timestamp) < self.timme_sync_max_limit:
                self.timestamps.append(rgb_timestamp)
                return rgb_frame, depth_frame
            else:
                self.get_synced_rgb_depth_buffer()
                self.n_imgs -= 1
        return None, None

    def __getitem__(self, idx):
        rgb_frame, depth_frame = self.get_synced_rgb_depth_buffer()
        return rgb_frame, depth_frame
