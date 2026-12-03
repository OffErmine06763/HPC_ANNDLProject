from __future__ import annotations
from pydantic import BaseModel, Field, model_validator, RootModel
from typing import Self, Literal, List, Union
import os


class HorizontalFlipCfg(BaseModel):
    model_config = {"frozen": True}
    
    horizontal_flip: float = Field(gt=0, le=1)

class VerticalFlipCfg(BaseModel):
    model_config = {"frozen": True}
    
    vertical_flip: float = Field(gt=0, le=1)

class AffineCfg(BaseModel):
    model_config = {"frozen": True}
    
    affine: tuple[int, int, float, float]

class JitterCfg(BaseModel):
    model_config = {"frozen": True}
    
    jitter: tuple[float, float, float]

class NoiseCfg(BaseModel):
    model_config = {"frozen": True}
    
    noise: float

class NormalizeCfg(BaseModel):
    model_config = {"frozen": True}
    
    normalize: None = None


class AugmentationCfg(RootModel[HorizontalFlipCfg | VerticalFlipCfg | AffineCfg | JitterCfg | NoiseCfg | NormalizeCfg]):
   pass


class TrainingCfg(BaseModel):
    model_config = {"frozen": True}

    model: Literal["custom", "convnext"]

    name: str
    desc: str

    dataset: str
    split: float = Field(ge=0, lt=1)

    lr: float = Field(gt=0)
    fine_lr: float = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    weight_decay: float = Field(gt=0)

    batch_size: int = Field(gt=0)
    epochs: int = Field(gt=0)
    patience: int = Field(gt=0)

    augmentations: list[AugmentationCfg] = list()
