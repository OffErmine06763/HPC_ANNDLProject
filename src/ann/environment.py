import os
from pathlib import Path
import torch


class Environment:
    base_dir: Path
    images_dir: Path
    data_dir: Path
    models_dir: Path
    post_dir: Path
    logs_dir: Path
    configs_dir: Path
    configs_pre_dir: Path
    configs_post_dir: Path
    configs_train_dir: Path

    seed = 42
    device: torch.device
    palette = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']

    def initialize(self):
        self.base_dir = Path(os.getcwd())
        if self.base_dir.name != "ChallengeThisTimeForReal":
            print("Run this script from the root directory")
            exit(1)

        self.images_dir = self.base_dir / "images"
        self.data_dir   = self.base_dir / "data"
        self.models_dir = self.base_dir / "models"
        self.post_dir   = self.base_dir / "post"
        self.logs_dir   = self.base_dir / "logs"
        self.configs_dir       = self.base_dir / "configs"
        self.configs_pre_dir   = self.configs_dir / "pre"
        self.configs_train_dir = self.configs_dir / "train"
        self.configs_post_dir  = self.configs_dir / "post"

        if not self.images_dir.is_dir():
            print("Cannot find images directory")
            exit(1)
        if not self.data_dir.is_dir():
            print("Cannot find data directory")
            exit(1)
        if not self.models_dir.is_dir():
            print("Cannot find models directory")
            exit(1)
        if not self.post_dir.is_dir():
            print("Cannot find post directory")
            exit(1)
        if not self.post_dir.is_dir():
            print("Cannot find logs directory")
            exit(1)
        if not self.configs_dir.is_dir():
            print("Cannot find configs directory")
            exit(1)
        if not self.configs_pre_dir.is_dir():
            print("Cannot find configs/pre directory")
            exit(1)
        if not self.configs_post_dir.is_dir():
            print("Cannot find configs/post directory")
            exit(1)
        if not self.configs_train_dir.is_dir():
            print("Cannot find configs/train directory")
            exit(1)

environment = Environment()