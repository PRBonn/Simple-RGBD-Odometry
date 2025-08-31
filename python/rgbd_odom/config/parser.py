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
# NOTE: This module is adapted from kissicp by a PR from Markus Pielmeier on PR #63
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic_settings import BaseSettings
from pydantic import PrivateAttr

from rgbd_odom.config.config import (
    DataConfig,
    ORBDescriptorConfig,
    MappingConfig,
    RegistrationConfig,
)


class RGBDConfig(BaseSettings):
    out_dir: str = "results"
    data: DataConfig = DataConfig()
    mapping: MappingConfig = MappingConfig()
    registration: RegistrationConfig = RegistrationConfig()
    descriptor: ORBDescriptorConfig = ORBDescriptorConfig()
    _config_file: Optional[Path] = PrivateAttr()

    def __init__(self, config_file: Optional[Path] = None, *args, **kwargs):
        self._config_file = config_file
        super().__init__(*args, **kwargs)

    def _yaml_source(self) -> Dict[str, Any]:
        data = None
        if self._config_file is not None:
            try:
                yaml = importlib.import_module("yaml")
            except ModuleNotFoundError:
                print(
                    "Custom configuration file specified but PyYAML is not installed on your system,"
                    "install it first. You can also modify the config.py if your "
                    "system does not support PyYaml "
                )
                sys.exit(1)
            with open(self._config_file) as cfg_file:
                data = yaml.safe_load(cfg_file)
        return data or {}

    class Config:
        @classmethod
        def customise_sources(cls, init_settings, env_settings, file_secret_settings):
            return init_settings, RGBDConfig._yaml_source


def load_config(config_file: Optional[Path], max_range: Optional[float]) -> RGBDConfig:
    """Load configuration from an Optional yaml file. Additionally, max_range can be
    also specified from the CLI interface"""

    config = RGBDConfig(config_file=config_file)
    if max_range is not None:
        config.data.max_range = max_range

    if config.data.max_range < config.data.min_range:
        print("[WARNING] max_range is smaller than min_range, settng min_range to 0.0")
        config.data.min_range = 0.0

    if config.mapping.voxel_size is None:
        config.mapping.voxel_size = float(config.data.max_range / 10.0)
        print(f"the voxel size calculated is: {config.mapping.voxel_size}")

    if config.registration.search_radius is None:
        config.registration.search_radius = float(config.data.max_range)
        print(f"the search_radius is set to max_sensor_range: {config.registration.search_radius}")

    return config


def write_config(config: RGBDConfig, filename: str):
    with open(filename, "w") as outfile:
        try:
            yaml = importlib.import_module("yaml")
            yaml.dump(config.dict(), outfile, default_flow_style=False)
        except ModuleNotFoundError:
            outfile.write(str(config.dict()))
