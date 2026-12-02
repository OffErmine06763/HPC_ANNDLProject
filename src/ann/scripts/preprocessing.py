
import argparse
import logging
import sys
from pathlib import Path

from ann.environment import environment
from ann.config.config_loader import load_preprocessing_config
from ann.utils.utils import delete_path, setup_logging
from ann.pre.preprocessing import do_preprocessing


def parse_arguments():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="CNN training workflow")

    parser.add_argument(
        "config",
        type=Path,
        help="Path of the config file to use, relative to configs/pre/"
    )

    return parser.parse_args()


def main():
    """Main application entry point."""

    environment.initialize()
    args = parse_arguments()

    setup_logging(True)
    logger = logging.getLogger(__name__)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    
    try:
        logger.info("Starting preprocessing")

        # Load and validate configuration
        config = load_preprocessing_config(args.config)
        logger.info("Loaded and validated \"%s\" workflow configuration", args.config)

        do_preprocessing(config)

        logger.info("Workflow completed successfully!")

    except KeyboardInterrupt:
        logger.warning("Workflow interrupted by user")
        sys.exit(130)

    except Exception as e:
        logger.error("Workflow failed: %s", e, exc_info=e)
        sys.exit(1)


if __name__ == "__main__":
    main()
