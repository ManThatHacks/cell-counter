"""Run settings with defaults; loaded from and saved to YAML."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

Channel = int | str


class TissueSettings(BaseModel):
    method: Literal["nuclei", "intensity"] = "nuclei"
    gap_um: float = 30.0          # nuclei method: join nuclei closer than this
    margin_um: float = 5.0        # nuclei method: rim added around the outermost nuclei
    blur_sigma_px: float = 4.0    # intensity method
    min_object_area_um2: float = 5000.0
    fill_holes: bool = True


class SegmentationSettings(BaseModel):
    model: str = "cpsam"
    diameter_px: float | None = None
    use_gpu: bool = True
    tile_on_oom: bool = True


class MeasureSettings(BaseModel):
    background: Literal["local_ring", "tissue_median", "none"] = "local_ring"
    background_ring_px: int = 10
    edge_exclusion_um: float = 2.0     # ignore marker this close to unimaged (black) areas
    neighbourhood_um: float = 10.0     # scale of the neighbourhood level for contrast


class CallSettings(BaseModel):
    method: Literal["control", "auto", "fixed"] = "control"
    feature: Literal["mean", "median", "p90", "integrated", "contrast_mean", "contrast_p90"] = "mean"
    percentile: float = 99.0
    cutoff: float | None = None


class Settings(BaseModel):
    dapi_channel: Channel = "DAPI"
    marker_channel: Channel = 1
    pixel_size_um: float | None = None
    compartment: Literal["nucleus", "cytoplasm", "membrane"] = "nucleus"
    cytoplasm_ring_px: int = 6
    membrane_ring_px: int = 2
    tissue: TissueSettings = Field(default_factory=TissueSettings)
    segmentation: SegmentationSettings = Field(default_factory=SegmentationSettings)
    measure: MeasureSettings = Field(default_factory=MeasureSettings)
    call: CallSettings = Field(default_factory=CallSettings)
    control_images: list[str] = Field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "Settings":
        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls.model_validate(data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.model_dump(), sort_keys=False))

    def hash(self) -> str:
        dumped = yaml.safe_dump(self.model_dump(), sort_keys=True)
        return hashlib.sha256(dumped.encode()).hexdigest()[:12]
