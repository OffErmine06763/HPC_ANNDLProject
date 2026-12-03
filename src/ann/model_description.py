from pathlib import Path
import torch
from torch import Tensor
import yaml
from pydantic import BaseModel, Field, model_validator, RootModel, ConfigDict, field_serializer


class ModelDescription(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    description: str = ""
    pretrained: bool = True

    normalized: bool = False
    model_mean: tuple[float, float, float] = (0, 0, 0)
    model_std : tuple[float, float, float] = (0, 0, 0)

    # (batch, channels, width, height)
    input_shape: torch.Size = torch.Size()
    output_classes: int = 0
    class_weights: Tensor = Tensor()


    @field_serializer("class_weights")
    def serialize_tensor(self, value: Tensor) -> list:
        return value.cpu().tolist()
    @field_serializer("input_shape")
    def serialize_size(self, value: torch.Size) -> list[int]:
        return list(value)


    def save_yaml(self, filepath: str | Path) -> None:
        data = self.model_dump(mode="json")

        with open(filepath, "w", encoding="utf-8") as file:
            yaml.safe_dump(data, file, sort_keys=False, default_flow_style=False,
                           allow_unicode=True, indent=2)

    @classmethod
    def load_yaml(cls, filepath: str | Path) -> "ModelDescription":
        with open(filepath, "r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

        if "input_shape" in data:
            data["input_shape"] = torch.Size(data["input_shape"])
        if "class_weights" in data:
            data["class_weights"] = torch.tensor(data["class_weights"])

        return cls(**data)
