"""Entry point used by the combined dashboard (hub/state_runner.py). The portal itself is o3c/portal.py."""
import pathlib
import runpy

runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] / "o3c" / "portal.py"), run_name="__main__")
