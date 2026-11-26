import cv2

import exhibit_guard


def test_package_imports():
    assert exhibit_guard.__version__


def test_aruco_is_available():
    # The plan relies on ArUco from plain opencv-python (no contrib build).
    assert hasattr(cv2, "aruco")
