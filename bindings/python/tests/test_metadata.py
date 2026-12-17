from importlib.metadata import metadata


def test_license_in_package_metadata():
    # PyPI and license checkers read the license from the package metadata; 1.0.0 shipped without one.
    assert metadata("tokenizers")["License-Expression"] == "Apache-2.0"
