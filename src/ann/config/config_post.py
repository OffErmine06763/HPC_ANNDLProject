from __future__ import annotations
from pydantic import BaseModel, Field, model_validator, RootModel
from typing import Self, Literal, List, Union
import os

class PostprocessingConfig(BaseModel):
    model_config = {"frozen": True}
