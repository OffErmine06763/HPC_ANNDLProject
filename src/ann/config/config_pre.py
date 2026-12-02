
from __future__ import annotations
from pydantic import BaseModel, Field, model_validator, RootModel
from typing import Self, Literal, Union
import os


class MagicWandParamsCfg(BaseModel):
    model_config = {"frozen": True}
    
    tolerance: int = Field(ge=0, le=255)
    decay: float = Field(gt=0, le=1)


class MagicWandCfg(BaseModel):
    model_config = {"frozen": True}
    
    magic_wand: MagicWandParamsCfg



class PreTransformCfg(RootModel[Union[MagicWandCfg]]):
    pass


class PreWorkflowCfg(BaseModel):
    model_config = {"frozen": True}

    remove: list[str] | None = None
    transforms: list[PreTransformCfg] | None = None



class PreprocessingCfg(BaseModel):
    model_config = {"frozen": True}
    
    src: str
    dst: str
    desc: str

    train: PreWorkflowCfg | None = PreWorkflowCfg()
    test: PreWorkflowCfg | None = PreWorkflowCfg()
