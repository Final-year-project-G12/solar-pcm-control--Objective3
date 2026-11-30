"""
scripts/c00_snapshot_o2.py -- L10 step 2: byte-exact snapshot of the rebuilt Objective 2 (100 L / 2.0 m2 plant at 175 L/day,
branch uttarakhand-o2-175L) into o2_frozen/.

Copies the working-tree bytes of Objective---2/objective2-uttarakhand at commit EXPECTED_COMMIT (the contract's provenance hashes
are computed on those bytes), after checking that the commit is checked out and the tracked files are unmodified. Writes
o2_frozen/O2_SNAPSHOT.json with the SHA-256 of every copied file; tests/test_c_snapshot.py re-hashes them.
Usage: python scripts/c00_snapshot_o2.py D:/Objective---2
"""
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_COMMIT = "6f86781c5adb00a291ec678e8371a7d2c55d9396"
SUB = "objective2-uttarakhand"
DEST = Path(__file__).resolve().parents[1] / "o2_frozen"
TREES = ["src", "configs", "data/objective1", "data/demand", "data/weather/point_years"]
FILES = ["config.py",
         "results/obj3_environment_contract_uttarakhand_100L_d175.json",
         "results/wp6_band.csv", "results/o1_manifest_uttarakhand.json", "results/l2_input_manifest.json",
         "results/o2_output_manifest.json", "results/o2_test_2006_2010.csv", "results/o2_test_2006_2010_plain_hygiene.csv",
         "results/o2_test_night.csv", "results/o2_report_2022_2025.csv", "results/o2_report_2022_2025_plain_hygiene.csv",
         "results/locks/o2_test_2a12f61b697e.lock"] +         [f"results/g10_selection_r{k}.json" for k in range(4)] + [f"results/g10_selection_candidates_r{k}.csv" for k in range(4)]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(repo: Path):
    root = repo / SUB
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != EXPECTED_COMMIT:
        sys.exit(f"Objective---2 HEAD is {head}, expected {EXPECTED_COMMIT}")
    dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no", SUB],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        sys.exit(f"tracked files modified in {SUB}:\n{dirty}")
    tracked = set(subprocess.run(["git", "-C", str(repo), "ls-files", SUB], capture_output=True, text=True,
                                 check=True).stdout.split())
    rels = [f for f in FILES]
    for t in TREES:
        rels += sorted(str(p.relative_to(root)).replace("\\", "/") for p in (root / t).rglob("*")
                       if p.is_file() and "__pycache__" not in p.parts)
    missing = [r for r in rels if f"{SUB}/{r}" not in tracked]
    if missing:
        sys.exit(f"not tracked in git (refusing to snapshot): {missing[:10]}")
    if DEST.exists():
        shutil.rmtree(DEST)
    hashes = {}
    for r in rels:
        dst = DEST / r
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / r, dst)
        hashes[r] = sha(dst)
    meta = {"source_repo": "https://github.com/Final-year-project-G12/Objective---2", "source_path": SUB,
            "source_commit": EXPECTED_COMMIT, "copied_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "bytes": "working-tree bytes of the clean checkout (the contract provenance hashes refer to these bytes)",
            "rule": "READ-ONLY. Objective 3 never edits these files; tests/test_c_snapshot.py re-hashes them.",
            "n_files": len(hashes), "sha256": hashes}
    (DEST / "O2_SNAPSHOT.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(hashes)} files -> {DEST}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "D:/Objective---2"))
