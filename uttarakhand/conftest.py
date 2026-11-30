"""pytest: put the Uttarakhand Objective 3 root on sys.path (o3c.bridge adds the frozen O2 snapshot itself).
Run from this folder:  cd uttarakhand && python -m pytest -q
legacy_50L/ is the archived 50 L Objective 3 with its own O2 snapshot (another top-level `src`); its tests run in their own
process:  cd uttarakhand/legacy_50L && python -m pytest -q"""
import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

collect_ignore = ["legacy_50L"]
