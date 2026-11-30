"""pytest: put the ARCHIVED 50 L Uttarakhand O3 root on sys.path (o3.o2_bridge adds the frozen O2 snapshot itself).
Run from this folder, in its own process:  cd uttarakhand/legacy_50L && python -m pytest -q
(Never in the same process as the current uttarakhand/ tests: both snapshots define the top-level `src` package.)"""
import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
