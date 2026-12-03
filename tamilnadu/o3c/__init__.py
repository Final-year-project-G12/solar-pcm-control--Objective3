"""Objective 3 on the rebuilt common plant (Tamil Nadu). Only flow is controlled; Objective 2 physics is unchanged."""
import os
import sys
from pathlib import Path

# In the shared GitHub repository the Objective-2 files live in deploy/vendor/ instead of a sibling folder.
# plant.py is frozen (hashed by the pre-registration), so the location is redirected here.
_ROOT = Path(__file__).resolve().parents[1]
if not (_ROOT.parent / "objective2_design_optimization").exists():
    _V = Path(os.environ.get("O2_ROOT") or _ROOT.parent / "deploy" / "vendor" / "objective2-tamilnadu")
    if _V.exists():
        sys.path.insert(0, str(_V))
        from o3c import plant as _P
        _P.O2 = _V
        _P.RESULT_DIR = _V / "results" / "common100L_5e66ebc47a07"
        _P.CONTRACT_PATH = _P.RESULT_DIR / "o3_environment_contract_tamilnadu.json"
