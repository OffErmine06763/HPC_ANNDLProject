"""Loads workflow configuration files."""

from pathlib import Path
from typing import Any, Mapping
import yaml
from pydantic import ValidationError

from ann.config.config_error import ConfigurationError
from ann.config.config_pre import PreprocessingCfg
from ann.config.config_train import TrainingCfg
from ann.environment import environment


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping."""

    try:
        with path.open("r", encoding="utf-8") as config_file:
            data = yaml.safe_load(config_file)
    except OSError as error:
        raise ConfigurationError(f"Could not read configuration file '{path}': {error}") from error
    except yaml.YAMLError as error:
        raise ConfigurationError(f"Invalid YAML in configuration file '{path}': {error}") from error

    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ConfigurationError(f"Configuration file '{path}' must contain a YAML mapping.")
    return dict(data)



def load_preprocessing_config(conf_path_rel: Path) -> PreprocessingCfg:
    path = environment.configs_pre_dir / conf_path_rel
    if not path.exists() or not path.is_file():
        raise ConfigurationError(f"Missing configuration file {conf_path_rel}")

    try:
        config = PreprocessingCfg.model_validate(_read_yaml(path))
    except ValidationError as e:
        errors = e.errors()

        formatted_errors = "\n".join(
            f"  - Field: {'.'.join(str(loc) for loc in error['loc'])}\n"
            f"    Error: {error['msg']}"
            for error in errors
        )

        raise ConfigurationError(f"Configuration files did NOT pass validation:\n{formatted_errors}") from e

    return config


def load_train_config(conf_path_rel: Path) -> TrainingCfg:
    path = environment.configs_train_dir / conf_path_rel
    if not path.exists() or not path.is_file():
        raise ConfigurationError(f"Missing configuration file {conf_path_rel}")

    try:
        config = TrainingCfg.model_validate(_read_yaml(path))
    except ValidationError as e:
        errors = e.errors()

        formatted_errors = "\n".join(
            f"  - Field: {'.'.join(str(loc) for loc in error['loc'])}\n"
            f"    Error: {error['msg']}"
            for error in errors
        )

        raise ConfigurationError(f"Configuration files did NOT pass validation:\n{formatted_errors}") from e

    return config
