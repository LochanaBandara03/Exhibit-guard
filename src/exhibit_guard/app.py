"""Entry point: setup mode and guard mode."""

import cv2
import numpy as np

from exhibit_guard import __version__, config


def main() -> None:
    print(f"Exhibit Guard {__version__}")
    print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}")
    for warning in config.placeholder_warnings(config.load(config.DEFAULT_PATH)):
        print(f"WARNING: {warning}")
    print("Nothing is implemented yet. See plan.md.")


if __name__ == "__main__":
    main()
