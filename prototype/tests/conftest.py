"""Make the `feri` package importable when running `pytest` from anywhere."""
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
