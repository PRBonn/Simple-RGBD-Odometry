# rgbd_odometry

[Simple-Rgbd-Odometry](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/nagulavancha2025ecmr.pdf) is is a lightweight and efficient RGB-D odometry pipeline designed for real-time applications. This is designed to run way above 30fps on a single thread. 

## Install

```sh
git clone https://github.com/PRBonn/Simple-RGBD-Odometry.git
cd Simple-RGBD-Odometry
make install
```

## Running the system

Next, follow the instructions on how to run the system by typing:

```sh
rgbd_odom_pipeline --help
```

### Rosbags

ROS1 and ROS2 bags need `pip install rosbags rosbags-image`. The depth images must be registered to the rgb camera:

```sh
rgbd_odom_pipeline --rgb_topic /camera/rgb/image_color --depth_topic /camera/depth/image <path-to-bag>
```

The intrinsics are read from the `CameraInfo` topic that belongs to the rgb topic. Use `--info_topic <topic>` to select another one, or `--intrinsics <fx> <fy> <cx> <cy>` to provide your own.

## Citation

If you use this library for any academic work, please cite our original [paper](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/nagulavancha2025ecmr.pdf).

```bibtex
@article{nagulavancha2025ecmr,
  author    = {Nagulavancha Sumanth and Desai Dhagash and Gupta Saurabh and Lobefaro Luca and Stachniss Cyrill and Vizzo Ignacio and Guadagnino Tiziano},
  title     = {{Revisiting Fast and Accurate RGB-D Odometry for Real-World Use by Embracing Simplicity}},
  journal   = {European Conference on Mobile Robots},
  year      = {2025},
  codeurl   = {https://github.com/PRBonn/Simple-RGBD-Odometry},
}
```

## Acknowledgements
This project was inspired by and reuses modules from KISS-ICP, thanks to all the authors and contributors on this amazing project

