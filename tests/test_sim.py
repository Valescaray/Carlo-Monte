"""Unit tests for the Monte Carlo simulation outage, enforcement, and tier logic."""

from __future__ import annotations

import numpy as np
import pytest

import sim


def _base_test_params(**overrides):
    cfg = {
        "tenant_bounce_threshold": 0.05,
        "tenant_complaint_threshold": 0.001,
        "tenant_min_volume": 1000,
        "account_bounce_threshold": 0.05,
        "account_complaint_threshold": 0.001,
        "account_min_volume": 100,
        "rolling_window_days": 3,
        "horizon_days": 10,
        "n_tenants": 4,
        "n_runs": 1,
        "batch_size": 1,
        "warmup_clean_baseline": False,
        "promotion_days": None,
        "promotion_min_cumulative_volume": 500,
        "use_placeholders_when_unset": False,
    }
    cfg.update(overrides)
    return sim.resolve_config(cfg).params


def _custom_population(
    daily_vol,
    bnc_rate,
    cmp_rate,
    init_tier,
    is_abuser,
):
    vol = np.asarray(daily_vol, dtype=np.float32)[None, :]
    bnc = np.asarray(bnc_rate, dtype=np.float32)[None, :]
    cmp_ = np.asarray(cmp_rate, dtype=np.float32)[None, :]
    tier = np.asarray(init_tier, dtype=np.int8)[None, :]
    abuser = np.asarray(is_abuser, dtype=bool)[None, :]
    n_abusers = int(np.sum(abuser))
    n_legit = vol.shape[1] - n_abusers
    return {
        "daily_vol": vol,
        "bnc_rate": bnc,
        "cmp_rate": cmp_,
        "init_tier": tier,
        "is_abuser": abuser,
        "n_abusers": np.int32(n_abusers),
        "n_legit": np.int32(n_legit),
    }


def test_resolve_config_requires_verified_ses_unless_placeholders_enabled():
    with pytest.raises(ValueError, match="SES parameters are unset"):
        sim.resolve_config({"use_placeholders_when_unset": False})

    resolved = sim.resolve_config({"use_placeholders_when_unset": True})
    assert resolved.using_placeholders is True
    assert set(resolved.unset_ses_keys) == set(sim.SES_PARAM_KEYS)
    assert resolved.params["rolling_window_days"] == sim.PLACEHOLDER_SES_DEFAULTS["rolling_window_days"]


def test_tier_isolation_quarantine_pause_does_not_affect_standard_or_dedicated():
    # 1 abuser in Quarantine (100% bounce), 1 legit in Quarantine, 1 legit in Standard, 1 legit in Dedicated
    params = _base_test_params(n_tenants=4, account_min_volume=50, tenant_min_volume=10000)
    pop = _custom_population(
        daily_vol=[200, 100, 5000, 5000],
        bnc_rate=[1.0, 0.0, 0.0, 0.0],
        cmp_rate=[0.0, 0.0, 0.0, 0.0],
        init_tier=[sim.TIER_QUARANTINE, sim.TIER_QUARANTINE, sim.TIER_STANDARD, sim.TIER_DEDICATED],
        is_abuser=[True, False, False, False],
    )
    catch_day = np.array([[99]], dtype=np.int32)  # Missed by detector
    rng = np.random.default_rng(0)

    res_tiered = sim.simulate_architecture_batch(pop, params, catch_day, rng, tiered=True)
    assert bool(res_tiered["any_paused"][0]) is True
    assert bool(res_tiered["quarantine_paused"][0]) is True
    assert bool(res_tiered["standard_paused"][0]) is False
    assert bool(res_tiered["dedicated_paused"][0]) is False
    # Only 1 of the 3 legitimate tenants (the one in Quarantine) was affected
    assert np.isclose(res_tiered["legit_affected_frac"][0], 1.0 / 3.0)

    # In Shared, total bounces = 200 / 10,300 = 1.94% < 5%, so Shared does NOT pause
    res_shared = sim.simulate_architecture_batch(pop, params, catch_day, rng, tiered=False)
    assert bool(res_shared["any_paused"][0]) is False
    assert np.isclose(res_shared["legit_affected_frac"][0], 0.0)


def test_shared_pause_affects_all_legitimate_tenants():
    params = _base_test_params(n_tenants=3, account_min_volume=50, tenant_min_volume=10000)
    pop = _custom_population(
        daily_vol=[500, 100, 100],
        bnc_rate=[1.0, 0.0, 0.0],
        cmp_rate=[0.0, 0.0, 0.0],
        init_tier=[sim.TIER_QUARANTINE, sim.TIER_STANDARD, sim.TIER_DEDICATED],
        is_abuser=[True, False, False],
    )
    catch_day = np.array([[99]], dtype=np.int32)
    rng = np.random.default_rng(1)

    res_shared = sim.simulate_architecture_batch(pop, params, catch_day, rng, tiered=False)
    assert bool(res_shared["any_paused"][0]) is True
    assert np.isclose(res_shared["legit_affected_frac"][0], 1.0)


def test_per_tenant_min_volume_gating_concentrated_vs_distributed():
    # Concentrated abuser sends 1500/day (>= tenant_min_volume=1000) -> paused after Day 0,
    # so with a 7-day warmup window (or high enough legit dilution) it only gets 1 day of sends.
    # Distributed abuser sends 100/day (3-day max 300 < 1000) -> never per-tenant paused, keeps sending!
    params = _base_test_params(
        n_tenants=2,
        rolling_window_days=3,
        horizon_days=5,
        tenant_min_volume=1000,
        account_bounce_threshold=0.90,  # Keep account from pausing so we observe tenant enforcement
        account_complaint_threshold=0.90,
        account_min_volume=100,
    )
    # Test 1: Concentrated abuser (daily_vol=1500, bnc=1.0) -> paused after Day 0, stopped on Day 1.
    # We detect whether it stopped sending by lowering account_bounce_threshold in a second check?
    # Better: check on Day 0 total bounces <= 1500 vs if unpaused over 5 days would be 7500.
    # Let's place a legit tenant sending 1500/day cleanly and set account_bounce_threshold = 0.24:
    # - If abuser sends 1 day (1500 bad, 7500 total over 5d? Wait: over 3-day window on Day 0: 1500 / 3000 = 0.50 > 0.24).
    # Instead, set account_bounce_threshold = 0.26, legit sends 4500/day:
    # - Concentrated (1500/day, bnc=1.0): Day 0 rate = 1500/(1500+4500)=0.25 <= 0.26; paused end of Day 0!
    #   Never sends on Days 1..4 -> account NEVER pauses!
    params_check = dict(params, account_bounce_threshold=0.26)
    pop_conc = _custom_population(
        daily_vol=[1500, 4500],
        bnc_rate=[1.0, 0.0],
        cmp_rate=[0.0, 0.0],
        init_tier=[sim.TIER_STANDARD, sim.TIER_STANDARD],
        is_abuser=[True, False],
    )
    catch_never = np.array([[99]], dtype=np.int32)
    res_conc = sim.simulate_architecture_batch(
        pop_conc, params_check, catch_never, np.random.default_rng(2), tiered=False
    )
    assert bool(res_conc["any_paused"][0]) is False

    # Now distributed abuser with same 25% daily contribution if legit is 300/day & abuser is 100/day?
    # Wait: if abuser=100/day (3d=300 < 1000) and legit=250/day, rate = 100/350 = 0.285 > 0.26 on Day 0.
    # Better test: legit=300/day, abuser=100/day (rate=0.25 <= 0.26), and add a second distributed abuser:
    # each has 100/day (3d=300 < 1000), combined 200/day vs legit 500/day -> 200/700 = 0.286 > 0.26!
    pop_dist = _custom_population(
        daily_vol=[100, 100, 500],
        bnc_rate=[1.0, 1.0, 0.0],
        cmp_rate=[0.0, 0.0, 0.0],
        init_tier=[sim.TIER_STANDARD, sim.TIER_STANDARD, sim.TIER_STANDARD],
        is_abuser=[True, True, False],
    )
    res_dist = sim.simulate_architecture_batch(
        pop_dist,
        dict(params_check, n_tenants=3),
        np.array([[99, 99]], dtype=np.int32),
        np.random.default_rng(3),
        tiered=False,
    )
    assert bool(res_dist["any_paused"][0]) is True


def test_detector_zero_miss_prevents_day0_abuse():
    params = _base_test_params(n_tenants=2, account_min_volume=10)
    pop = _custom_population(
        daily_vol=[5000, 100],
        bnc_rate=[1.0, 0.0],
        cmp_rate=[0.0, 0.0],
        init_tier=[sim.TIER_QUARANTINE, sim.TIER_QUARANTINE],
        is_abuser=[True, False],
    )
    catch_day0 = np.array([[0]], dtype=np.int32)
    res = sim.simulate_architecture_batch(
        pop, params, catch_day0, np.random.default_rng(4), tiered=False
    )
    assert bool(res["any_paused"][0]) is False


def test_clean_period_promotion_requires_days_and_min_volume():
    # Clean tenant (500/day, 0% bounce) promotes on Day 2 when promotion_days=3 and
    # promotion_min_cumulative_volume=250. Once it leaves Quarantine, the remaining
    # 10/day 100%-bounce abuser pushes Quarantine over threshold on Day 5 without
    # affecting the already-promoted clean tenant.
    params = _base_test_params(
        n_tenants=2,
        rolling_window_days=3,
        horizon_days=8,
        tenant_min_volume=1000,
        account_min_volume=20,
        account_bounce_threshold=0.05,
        promotion_days=3,
        promotion_min_cumulative_volume=250,
    )
    pop = _custom_population(
        daily_vol=[10, 500],
        bnc_rate=[1.0, 0.0],
        cmp_rate=[0.0, 0.0],
        init_tier=[sim.TIER_QUARANTINE, sim.TIER_QUARANTINE],
        is_abuser=[True, False],
    )
    res_promoted = sim.simulate_architecture_batch(
        pop, params, np.array([[99]], dtype=np.int32), np.random.default_rng(5), tiered=True
    )
    assert bool(res_promoted["quarantine_paused"][0]) is True
    assert bool(res_promoted["standard_paused"][0]) is False
    assert int(res_promoted["final_legit_counts"][0, sim.TIER_STANDARD]) == 1
    assert int(res_promoted["final_legit_counts"][0, sim.TIER_QUARANTINE]) == 0
    assert int(res_promoted["final_abuser_tier"][0, 0]) == sim.TIER_QUARANTINE
    assert np.isclose(res_promoted["legit_affected_frac"][0], 0.0)

    # Requiring higher cumulative volume (5000 > 8*500=4000) prevents premature promotion
    params_blocked = dict(params, promotion_min_cumulative_volume=5000)
    res_not_promoted = sim.simulate_architecture_batch(
        pop, params_blocked, np.array([[99]], dtype=np.int32), np.random.default_rng(5), tiered=True
    )
    assert int(res_not_promoted["final_legit_counts"][0, sim.TIER_QUARANTINE]) == 1
    assert int(res_not_promoted["final_legit_counts"][0, sim.TIER_STANDARD]) == 0
    assert bool(res_not_promoted["quarantine_paused"][0]) is False


def test_run_miss_rate_sweep_reproducible_and_bounded():
    cfg = {
        "n_tenants": 100,
        "horizon_days": 10,
        "n_runs": 10,
        "batch_size": 5,
        "seed": 123,
        "use_placeholders_when_unset": True,
    }
    df1, res1 = sim.run_miss_rate_sweep([0.0, 0.5], cfg)
    df2, _ = sim.run_miss_rate_sweep([0.0, 0.5], cfg)

    assert res1.using_placeholders is True
    assert df1.equals(df2)
    assert ((df1["shared_ci_low"] <= df1["shared_pause_prob"]) & (df1["shared_pause_prob"] <= df1["shared_ci_high"])).all()
    assert ((df1["tiered_ci_low"] <= df1["tiered_any_pause_prob"]) & (df1["tiered_any_pause_prob"] <= df1["tiered_ci_high"])).all()

