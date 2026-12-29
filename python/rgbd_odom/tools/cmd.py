# MIT License
#
# Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill
# Stachniss.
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
from pathlib import Path
from typing import Optional, Tuple

import typer

from rgbd_odom.datasets import (
    available_dataloaders,
    jumpable_dataloaders,
)


def guess_dataloader(data: Path) -> Optional[str]:
    if data.is_file():
        is_rosbag = data.suffix in (".bag", ".db3", ".mcap") or data.name == "metadata.yaml"
    else:
        is_rosbag = (data / "metadata.yaml").exists() or any(data.glob("*.bag"))
    return "rosbag" if is_rosbag else None


def name_callback(value: str):
    if not value:
        return value
    dl = available_dataloaders()
    if value not in dl:
        raise typer.BadParameter(f"Supported dataloaders are:\n{', '.join(dl)}")
    return value


app = typer.Typer(add_completion=False, rich_markup_mode="rich")

# Remove from the help those dataloaders we explicitly say how to use
_available_dl_help = available_dataloaders()
_available_dl_help.remove("rosbag")

docstring = f"""
:kiss: RGBDOdom, a simple yet effective rgbd odometry estimation pipeline :kiss:\n
\b
[bold green]Examples: [/bold green]
# Use a more specific dataloader: {", ".join(_available_dl_help)}
$ rgbd_odom_pipeline --dataloader tum --visualize <path-to-dataset> :

# Process a given [bold]ROS1/ROS2 [/bold]rosbag file (directory:open_file_folder:, ".bag":page_facing_up:, or "metadata.yaml":page_facing_up:)
$ rgbd_odom_pipeline --visualize --rgb_topic <rgb> --depth_topic <depth> <path-to-my-rosbag>

# Same, but with your own intrinsics instead of the ones in the bag
$ rgbd_odom_pipeline --rgb_topic <rgb> --depth_topic <depth> --intrinsics <fx> <fy> <cx> <cy> <path-to-my-rosbag>
"""


@app.command(help=docstring)
def rgbd_odom_pipeline(
    data: Path = typer.Argument(
        ...,
        help="The data directory used by the specified dataloader",
        show_default=False,
    ),
    dataloader: str = typer.Option(
        None,
        show_default=False,
        case_sensitive=False,
        autocompletion=available_dataloaders,
        callback=name_callback,
        help="[Optional] Use a specific dataloader from those supported by KISS-ICP",
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        exists=True,
        show_default=False,
        help="[Optional] Path to the configuration file",
    ),
    max_range: Optional[float] = typer.Option(
        None,
        "--max_range",
        show_default=False,
        help="[Optional] Overrides the max_range from the default configuration",
    ),
    # Aditional Options ---------------------------------------------------------------------------
    visualize: bool = typer.Option(
        False,
        "--visualize",
        "-v",
        help="[Optional] Open an online visualization of the RGBDOdom pipeline",
        rich_help_panel="Additional Options",
    ),
    rgb_topic: Optional[str] = typer.Option(
        None,
        "--rgb_topic",
        show_default=False,
        help="[Optional] Only valid when processing rosbag files",
        rich_help_panel="Additional Options",
    ),
    depth_topic: Optional[str] = typer.Option(
        None,
        "--depth_topic",
        show_default=False,
        help="[Optional] Only valid when processing rosbag files",
        rich_help_panel="Additional Options",
    ),
    info_topic: Optional[str] = typer.Option(
        None,
        "--info_topic",
        show_default=False,
        help="[Optional] Only valid when processing rosbag files. CameraInfo topic to read the intrinsics from, default is the one that belongs to the rgb topic",
        rich_help_panel="Additional Options",
    ),
    intrinsics: Optional[Tuple[float, float, float, float]] = typer.Option(
        None,
        "--intrinsics",
        metavar="FX FY CX CY",
        show_default=False,
        help="[Optional] Only valid when processing rosbag files. Overrides the intrinsics from the bag",
        rich_help_panel="Additional Options",
    ),
    n_scans: int = typer.Option(
        -1,
        "--n-scans",
        "-n",
        show_default=False,
        help="[Optional] Specify the number of scans to process, default is the entire dataset",
        rich_help_panel="Additional Options",
    ),
    jump: int = typer.Option(
        0,
        "--jump",
        "-j",
        show_default=False,
        help="[Optional] Specify if you want to start to process scans from a given starting point",
        rich_help_panel="Additional Options",
    ),
):
    # Attempt to guess some common file extensions to avoid using the --dataloader flag
    dataloader = dataloader or guess_dataloader(data)
    if not dataloader:
        print("You must specify a dataloader type ")
        raise typer.Exit(code=1)

    if jump != 0 and dataloader not in jumpable_dataloaders():
        print(f"[WARNING] '{dataloader}' does not support '--jump', starting from first frame")
        jump = 0

    # Lazy-loading for faster CLI
    from rgbd_odom.datasets import dataset_factory
    from rgbd_odom.pipeline import OdometryPipeline

    OdometryPipeline(
        dataset=dataset_factory(
            dataloader=dataloader,
            data_dir=data,
            # Additional options
            rgb_topic=rgb_topic,
            depth_topic=depth_topic,
            info_topic=info_topic,
            intrinsics=intrinsics,
        ),
        config=config,
        max_range=max_range,
        visualize=visualize,
        n_scans=n_scans,
        jump=jump,
    ).run().print()


def run():
    app()
