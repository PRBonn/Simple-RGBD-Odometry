from typing import Optional

from pydantic import BaseModel


class DataConfig(BaseModel):
    min_range: float = 0.1
    max_range: float = 5.0


class MappingConfig(BaseModel):
    voxel_size: Optional[float] = 0.5  # default= max_range/10
    max_points_per_voxel: int = 10


class RegistrationConfig(BaseModel):
    max_correspondence_distance: float = 0.1
    search_radius: Optional[float] = 3.0


class ORBDescriptorConfig(BaseModel):
    num_descriptors: int = 1000
