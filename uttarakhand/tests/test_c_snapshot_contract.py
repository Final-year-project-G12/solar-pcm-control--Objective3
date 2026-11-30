"""L10 / O3-0: the O2 snapshot (175 L/day, commit 6f86781) is byte-exact and the contract check fails closed."""
import json

import pytest

from o3c import bridge as br


def test_snapshot_rehash():
    meta = json.loads((br.O2_ROOT / "O2_SNAPSHOT.json").read_text(encoding="utf-8"))
    assert meta["source_commit"] == "6f86781c5adb00a291ec678e8371a7d2c55d9396"
    bad = [rel for rel, h in meta["sha256"].items() if br.sha256_file(br.O2_ROOT / rel) != h]
    assert not bad, bad
    assert meta["n_files"] == len(meta["sha256"])


def test_contract_verifies():
    checks = br.verify_contract()
    assert checks and all(checks.values())
    assert br.load_contract()["contract_version"] == "obj3_contract_v3.0_uttarakhand_100L_d175_2026-11-23"


def test_contract_check_fails_closed(monkeypatch):
    monkeypatch.setattr(br, "CONTRACT_SHA256", "0" * 64)
    with pytest.raises(br.ContractError):
        br.verify_contract()


def test_contract_refuses_other_installed_design(monkeypatch):
    cfg = dict(br.load_config())
    cfg["installed"] = {**cfg["installed"], 3: "pcm"}
    monkeypatch.setattr(br, "load_config", lambda: cfg)
    with pytest.raises(br.ContractError, match="installed:r3"):
        br.verify_contract()


def test_contract_refuses_other_demand(monkeypatch):
    cfg = dict(br.load_config())
    cfg["demand"] = {**cfg["demand"], "daily_total_L": 100.0}
    monkeypatch.setattr(br, "load_config", lambda: cfg)
    with pytest.raises(br.ContractError, match="demand_175L_day"):
        br.verify_contract()


def test_installed_designs():
    want = {0: ("PureTemp 58", 140, "staggered"), 1: ("PureTemp 58", 140, "single-layer"),
            2: ("savE® OM55", 190, "radial"), 3: (None, 0, None)}
    for k, (pcm, n, arr) in want.items():
        d = br.installed_design(k)
        assert (d["pcm"], d["N"], d["arrangement"]) == (pcm, n, arr)


def test_kernel_cases_have_the_installed_capsules_and_requested_dt():
    from o3c import roles
    for regime in range(4):
        w = roles.load_weather(regime, 2017, "train")
        for dt in (150, 18.75):
            case = br.build_kernel_case(regime, w.iloc[:1], dt)
            assert case.n_caps.sum() == br.installed_design(regime)["N"]
            assert case.has_pcm == (regime != 3)
            assert case.dt_s == dt
            assert case.target_C == 45.0
            assert case.with_target(50.0).target_C == 50.0 and case.target_C == 45.0
        if regime != 3:
            assert case.pcm_solidus_C < case.pcm_liquidus_C
            assert br.build_kernel_case(regime, w.iloc[:1], 150, water_only=True).n_caps.sum() == 0
