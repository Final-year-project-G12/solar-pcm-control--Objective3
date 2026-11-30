"""L10 / plan 7.5: year roles of the common plan; test and report years are locked; the legacy roles cannot leak in."""
import pytest

from o3c import roles


def test_role_table():
    assert roles.years_for("train") == [2016, 2017, 2018, 2019]
    assert roles.years_for("validate") == [2020, 2021]
    assert roles.years_for("extra_train") == [2022, 2023]
    assert roles.years_for("report") == [2024, 2025]
    assert roles.years_for("test") == [2006, 2007, 2008, 2009, 2010]


def test_legacy_roles_refused():
    # legacy O3: 2020 was train and 2021-2023 validate; in the common plan 2020 is validate, 2022 extra_train
    with pytest.raises(PermissionError):
        roles.load_weather(1, 2020, "train")
    with pytest.raises(PermissionError):
        roles.load_weather(1, 2022, "validate")


def test_test_and_report_years_need_the_lock():
    if not roles.LOCK_PATH.exists():                 # before L16
        with pytest.raises(roles.O3LockError):
            roles.load_weather(1, 2008, "test")
        with pytest.raises(roles.O3LockError):
            roles.load_weather(1, 2024, "report")
        with pytest.raises(roles.O3LockError):
            roles.attach_existing_lock("x")
        return
    # after the one-shot test (2026-11-29): the years stay closed to anyone who has not joined / attached, a wrong
    # fingerprint is refused, and a second test run fails closed (exclusive create)
    with pytest.raises(roles.O3LockError):
        roles.load_weather(1, 2008, "test")
    with pytest.raises(roles.O3LockError):
        roles.load_weather(1, 2024, "report")
    with pytest.raises(roles.O3LockError):
        roles.attach_existing_lock("x")
    with pytest.raises(roles.O3LockError):
        roles.join_o3_test_lock("o3test_not_this_run")
    before = roles.LOCK_PATH.read_bytes()
    with pytest.raises(roles.O3LockError):
        roles.acquire_o3_test_lock("again", "x", "x", "x")
    assert roles.LOCK_PATH.read_bytes() == before


def test_lock_path_is_keyed_to_the_plant_hash():
    assert "common100L_2a12f61b697e" in str(roles.LOCK_PATH)
    assert roles.LOCK_PATH.name == "o3_test.lock"


def test_loading_and_members():
    w = roles.load_weather(3, 2019, "train")
    assert len(w) == 8760 and set(w.point_id) == {"UKP_0041"}
    members = roles.member_points(3)
    assert len(members) == 2 and "UKP_0041" not in members
    wm = roles.load_weather(3, 2019, "train", point=members[0])
    assert len(wm) == 8760
