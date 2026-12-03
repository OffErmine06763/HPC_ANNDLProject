
import argparse
import logging
import sys
import random
from pathlib import Path
import torch
import seaborn as sns
import numpy as np
import matplotlib

from ann.environment import environment
from ann.config.config_loader import load_train_config
from ann.utils.utils import delete_path, setup_logging
from ann.train.training import do_training


def parse_arguments():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="CNN training workflow")

    parser.add_argument(
        "config",
        type=Path,
        help="Path of the config file to use, relative to configs/train/"
    )

    return parser.parse_args()


def main():
    """Main application entry point."""

    environment.initialize()
    args = parse_arguments()

    sns.set_theme(style='whitegrid', palette=environment.palette, font_scale=1.2,
                  rc={'grid.color': '#e1e0d9', 'axes.edgecolor': '#c3c2b7', 'lines.linewidth': 2})

    # Seed the Python, NumPy and PyTorch random number generators
    random.seed(environment.seed)
    np.random.seed(environment.seed)
    torch.manual_seed(environment.seed)

    setup_logging(True)
    logger = logging.getLogger(__name__)

    try:
        logger.info("Starting training")

        environment.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.backends.cudnn.benchmark = True
        logger.info(f"Device: {environment.device}")

        # Load and validate configuration
        config = load_train_config(args.config)
        logger.info("Loaded and validated \"%s\" workflow configuration", args.config)
        logger.info("Description: %s", config.desc)

        do_training(config)

        logger.info("Workflow completed successfully!")

    except KeyboardInterrupt:
        logger.warning("Workflow interrupted by user")
        sys.exit(130)

    except Exception as e:
        logger.error("Workflow failed: %s", e, exc_info=e)
        sys.exit(1)


if __name__ == "__main__":
    main()
