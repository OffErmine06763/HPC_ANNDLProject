"""Validate configuration files"""

from typing import Any

from ann.config.config_error import ConfigurationError
from ann.config.config_pre import PreprocessingCfg

def validate_preprocessing_config(config: PreprocessingCfg) -> None:
    if config.src == config.dst or config.dst.startswith((config.src + "/", config.src + "\\")):
        raise ConfigurationError("Source and destination directories must differ")
