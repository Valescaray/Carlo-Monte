"""Vectorized Monte Carlo simulation for shared vs. tiered email sending architectures.

All data produced by this module is synthetic. SES thresholds and windows are
passed via configuration and are NOT asserted as factual AWS limits unless
explicitly verified by the user.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

TIER_QUARANTINE = 0
TIER_STANDARD = 1
TIER_DEDICATED = 2
TIER_NAMES = ("Quarantine", "Standard", "Dedicated")

# SES parameters that MUST live in the top-level notebook CONFIG dict.
SES_PARAM_KEYS = (
    "tenant_bounce_threshold",
    "tenant_complaint_threshold",
    "tenant_min_volume",
    "account_bounce_threshold",
    "account_complaint_threshold",
    "account_min_volume",
    "rolling_window_days",
)

# Illustrative synthetic defaults used ONLY when verified SES thresholds are left
# unset (None) and `use_placeholders_when_unset=True`.
# Do not present these numbers as AWS SES facts.
PLACEHOLDER_SES_DEFAULTS: dict[str, Any] = {
    "tenant_bounce_threshold": 0.05,      # TODO: verify against AWS docs
    "tenant_complaint_threshold": 0.001,  # TODO: verify against AWS docs
    "tenant_min_volume": 1000,            # TODO: verify against AWS docs
    "account_bounce_threshold": 0.05,     # TODO: verify against AWS docs
    "account_complaint_threshold": 0.001, # TODO: verify against AWS docs
    "account_min_volume": 1000,           # TODO: verify against AWS docs
    "rolling_window_days": 7,             # TODO: verify against AWS docs
}

DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    # Population and horizon
    "n_tenants": 5000,
    "horizon_days": 90,
    "n_runs": 1000,
    "batch_size": 200,
    "seed": 42,
    # Abuse mix
    "abusive_fraction": 0.02,
    "concentrated_abuser_share": 0.20,
    "quarantine_abuser_share": 0.90,
    # Legitimate tenant initial tier split: (Quarantine, Standard, Dedicated)
    "legit_tier_shares": (0.10, 0.75, 0.15),
    # Legitimate traffic distributions (skewed daily volume + low baseline rates)
    "legit_volume_median": 80.0,
    "legit_volume_sigma": 1.3,
    "legit_bounce_mean": 0.006,
    "legit_bounce_concentration": 600.0,
    "legit_complaint_mean": 0.00020,
    "legit_complaint_concentration": 15000.0,
    # Concentrated abuser distributions (high volume, exceeds tenant_min_volume)
    "concentrated_volume_median": 55000.0,
    "concentrated_volume_sigma": 0.45,
    # Distributed abusers stay below tenant_min_volume over the rolling window
    "distributed_window_volume_fraction": 0.75,
    "abuser_bounce_range": (0.08, 0.18),
    "abuser_complaint_range": (0.008, 0.020),
    # Promotion rules from Quarantine -> Standard (Tiered architecture)
    "promotion_days": 14,
    "promotion_min_cumulative_volume": 500,
    "promotion_max_bounce_rate": None,     # Defaults to tenant_bounce_threshold
    "promotion_max_complaint_rate": None,  # Defaults to tenant_complaint_threshold
    "promotion_require_clean_streak": True,
    # Start Day 0 with a (W - 1)-day clean legitimate baseline in the rolling window
    # so Day-0 ratios do not spike purely from a 1-day denominator.
    "warmup_clean_baseline": True,
    # Allow running with clearly flagged synthetic placeholders when SES params are None
    "use_placeholders_when_unset": True,
}


@dataclass(frozen=True)
class ResolvedConfig:
    """Validated simulation parameters plus whether placeholder SES values were used."""

    params: dict[str, Any]
    using_placeholders: bool
    unset_ses_keys: tuple[str, ...]


def resolve_config(user_config: Mapping[str, Any] | None = None) -> ResolvedConfig:
    """Merge user config with defaults and resolve unset SES parameters.

    If any SES parameter is None:
    - When `use_placeholders_when_unset` is True, fills it from
      `PLACEHOLDER_SES_DEFAULTS` and records `using_placeholders=True`.
    - Otherwise raises ValueError so callers do not run with unverified limits.
    """
    params = dict(DEFAULT_MODEL_CONFIG)
    if user_config:
        params.update(user_config)

    unset_keys = tuple(k for k in SES_PARAM_KEYS if params.get(k) is None)
    using_placeholders = len(unset_keys) > 0

    if using_placeholders:
        if not params.get("use_placeholders_when_unset", False):
            raise ValueError(
                "SES parameters are unset (None): "
                f"{', '.join(unset_keys)}. "
                "Verify values against https://docs.aws.amazon.com/ses/latest/dg/tenants.html "
                "or set use_placeholders_when_unset=True for illustrative synthetic runs."
            )
        for key in unset_keys:
            params[key] = PLACEHOLDER_SES_DEFAULTS[key]

    if params["promotion_max_bounce_rate"] is None:
        params["promotion_max_bounce_rate"] = params["tenant_bounce_threshold"]
    if params["promotion_max_complaint_rate"] is None:
        params["promotion_max_complaint_rate"] = params["tenant_complaint_threshold"]

    _validate_params(params)
    return ResolvedConfig(
        params=params,
        using_placeholders=using_placeholders,
        unset_ses_keys=unset_keys,
    )


def _validate_params(params: Mapping[str, Any]) -> None:
    """Check structural invariants on resolved simulation parameters."""
    if params["n_tenants"] <= 0:
        raise ValueError("n_tenants must be positive.")
    if params["horizon_days"] <= 0:
        raise ValueError("horizon_days must be positive.")
    if params["n_runs"] <= 0:
        raise ValueError("n_runs must be positive.")
    if params["rolling_window_days"] < 1:
        raise ValueError("rolling_window_days must be >= 1.")
    if not (0.0 <= params["abusive_fraction"] <= 1.0):
        raise ValueError("abusive_fraction must be in [0, 1].")
    if not (0.0 <= params["concentrated_abuser_share"] <= 1.0):
        raise ValueError("concentrated_abuser_share must be in [0, 1].")
    if not (0.0 <= params["quarantine_abuser_share"] <= 1.0):
        raise ValueError("quarantine_abuser_share must be in [0, 1].")
    shares = params["legit_tier_shares"]
    if len(shares) != 3 or not np.isclose(sum(shares), 1.0):
        raise ValueError("legit_tier_shares must be a 3-tuple summing to 1.0.")


def wilson_ci(successes: np.ndarray | int, n: int, z: float = 1.959963984540054) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute proportion and 95% Wilson score confidence interval."""
    k = np.asarray(successes, dtype=np.float64)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z / denom) * np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    low = np.clip(center - margin, 0.0, 1.0)
    high = np.clip(center + margin, 0.0, 1.0)
    return p, low, high


def _sample_beta_rates(
    rng: np.random.Generator,
    mean: float,
    concentration: float,
    shape: tuple[int, int],
) -> np.ndarray:
    """Draw baseline rates from Beta(mean * c, (1 - mean) * c)."""
    alpha = max(mean * concentration, 1e-6)
    beta = max((1.0 - mean) * concentration, 1e-6)
    return rng.beta(alpha, beta, size=shape).astype(np.float32)


def generate_population_batch(
    rng: np.random.Generator,
    batch_size: int,
    params: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Generate a batch of synthetic tenant populations.

    Abusers are placed at indices [0, n_abusers) and legitimate tenants at
    [n_abusers, n_tenants). Using fixed index ranges avoids per-run sorting
    while preserving randomized per-tenant attributes.
    """
    n_tenants = int(params["n_tenants"])
    n_abusers = int(round(n_tenants * params["abusive_fraction"]))
    n_legit = n_tenants - n_abusers
    n_conc = int(round(n_abusers * params["concentrated_abuser_share"]))
    n_dist = n_abusers - n_conc
    window_days = int(params["rolling_window_days"])

    daily_vol = np.zeros((batch_size, n_tenants), dtype=np.float32)
    bnc_rate = np.zeros((batch_size, n_tenants), dtype=np.float32)
    cmp_rate = np.zeros((batch_size, n_tenants), dtype=np.float32)
    init_tier = np.zeros((batch_size, n_tenants), dtype=np.int8)

    is_abuser = np.zeros((batch_size, n_tenants), dtype=bool)
    is_abuser[:, :n_abusers] = True

    if n_conc > 0:
        conc_vol = rng.lognormal(
            mean=np.log(params["concentrated_volume_median"]),
            sigma=params["concentrated_volume_sigma"],
            size=(batch_size, n_conc),
        )
        daily_vol[:, :n_conc] = np.maximum(1.0, np.rint(conc_vol)).astype(np.float32)

    if n_dist > 0:
        # Cap distributed abusers so their rolling-window volume remains strictly
        # below tenant_min_volume, preventing per-tenant enforcement from pausing them.
        tenant_min_vol = float(params["tenant_min_volume"])
        target_total = tenant_min_vol * float(params["distributed_window_volume_fraction"])
        max_daily = max(1, int(np.floor((tenant_min_vol - 1.0) / window_days)))
        target_daily = np.clip(target_total / window_days, 1.0, float(max_daily))
        jitter = rng.uniform(0.65, 1.0, size=(batch_size, n_dist))
        dist_vol = np.clip(np.rint(target_daily * jitter), 1.0, float(max_daily))
        daily_vol[:, n_conc:n_abusers] = dist_vol.astype(np.float32)

    if n_abusers > 0:
        b_lo, b_hi = params["abuser_bounce_range"]
        c_lo, c_hi = params["abuser_complaint_range"]
        bnc_rate[:, :n_abusers] = rng.uniform(b_lo, b_hi, size=(batch_size, n_abusers)).astype(np.float32)
        cmp_rate[:, :n_abusers] = rng.uniform(c_lo, c_hi, size=(batch_size, n_abusers)).astype(np.float32)

        in_q = rng.random((batch_size, n_abusers)) < float(params["quarantine_abuser_share"])
        init_tier[:, :n_abusers] = np.where(in_q, TIER_QUARANTINE, TIER_STANDARD).astype(np.int8)

    if n_legit > 0:
        legit_vol = rng.lognormal(
            mean=np.log(params["legit_volume_median"]),
            sigma=params["legit_volume_sigma"],
            size=(batch_size, n_legit),
        )
        daily_vol[:, n_abusers:] = np.maximum(1.0, np.rint(legit_vol)).astype(np.float32)
        bnc_rate[:, n_abusers:] = _sample_beta_rates(
            rng, params["legit_bounce_mean"], params["legit_bounce_concentration"], (batch_size, n_legit)
        )
        cmp_rate[:, n_abusers:] = _sample_beta_rates(
            rng, params["legit_complaint_mean"], params["legit_complaint_concentration"], (batch_size, n_legit)
        )

        shares = np.asarray(params["legit_tier_shares"], dtype=np.float64)
        u = rng.random((batch_size, n_legit))
        q_cut = shares[0]
        s_cut = shares[0] + shares[1]
        legit_tiers = np.where(u < q_cut, TIER_QUARANTINE, np.where(u < s_cut, TIER_STANDARD, TIER_DEDICATED))
        init_tier[:, n_abusers:] = legit_tiers.astype(np.int8)

    return {
        "daily_vol": daily_vol,
        "bnc_rate": bnc_rate,
        "cmp_rate": cmp_rate,
        "init_tier": init_tier,
        "is_abuser": is_abuser,
        "n_abusers": np.int32(n_abusers),
        "n_legit": np.int32(n_legit),
    }


def simulate_architecture_batch(
    pop: Mapping[str, np.ndarray],
    params: Mapping[str, Any],
    catch_day: np.ndarray,
    abuser_rng: np.random.Generator,
    tiered: bool,
) -> dict[str, np.ndarray]:
    """Run one batch of Monte Carlo trials for either Shared or Tiered architecture.

    Key modeling choices:
    - Pre-send detection: an abuser caught on `catch_day` is suspended before
      sending on `day == catch_day` (so miss_rate=0% prevents Day-0 abusive sends).
    - Rolling window memory: when a tenant is suspended or paused, its historical
      sends remain in the trailing W-day window until they age out.
    - Account isolation: pausing one tier stops sending and promotion in that tier
      only; other tiers continue independently over the 90-day horizon.
    - Vectorization optimization: legitimate tenants have constant per-run daily
      expected rates, so their per-tier pauses and Quarantine->Standard promotions
      are pre-scheduled in O(B * N_legit) once before the 90-day loop, leaving only
      the `n_abusers` tenants inside the per-day rolling-window loop.
    """
    daily_vol = pop["daily_vol"]
    bnc_rate = pop["bnc_rate"]
    cmp_rate = pop["cmp_rate"]
    n_abusers = int(pop["n_abusers"])
    n_legit = int(pop["n_legit"])
    batch_size, n_tenants = daily_vol.shape

    horizon_days = int(params["horizon_days"])
    window_days = int(params["rolling_window_days"])
    n_accounts = 3 if tiered else 1
    warmup = bool(params.get("warmup_clean_baseline", True)) and window_days > 1

    tenant_bnc_thr = float(params["tenant_bounce_threshold"])
    tenant_cmp_thr = float(params["tenant_complaint_threshold"])
    tenant_min_vol = float(params["tenant_min_volume"])
    acct_bnc_thr = float(params["account_bounce_threshold"])
    acct_cmp_thr = float(params["account_complaint_threshold"])
    acct_min_vol = float(params["account_min_volume"])

    promo_days = params["promotion_days"]
    promo_enabled = bool(tiered and promo_days is not None and promo_days > 0)
    promo_min_cum_vol = float(params["promotion_min_cumulative_volume"])
    promo_max_bnc = float(params["promotion_max_bounce_rate"])
    promo_max_cmp = float(params["promotion_max_complaint_rate"])
    require_streak = bool(params["promotion_require_clean_streak"])

    # --- Precompute exact legitimate aggregate schedules (O(B * n_legit) once) ---
    acct_legit_vol = np.zeros((batch_size, n_accounts), dtype=np.float64)
    acct_legit_bnc = np.zeros((batch_size, n_accounts), dtype=np.float64)
    acct_legit_cmp = np.zeros((batch_size, n_accounts), dtype=np.float64)
    acct_legit_cnt = np.zeros((batch_size, n_accounts), dtype=np.int32)

    pause_sched_vol = np.zeros((batch_size, n_accounts, window_days), dtype=np.float64)
    pause_sched_bnc = np.zeros((batch_size, n_accounts, window_days), dtype=np.float64)
    pause_sched_cmp = np.zeros((batch_size, n_accounts, window_days), dtype=np.float64)

    promo_sched_vol = np.zeros((batch_size, horizon_days), dtype=np.float64)
    promo_sched_bnc = np.zeros((batch_size, horizon_days), dtype=np.float64)
    promo_sched_cmp = np.zeros((batch_size, horizon_days), dtype=np.float64)
    promo_sched_cnt = np.zeros((batch_size, horizon_days), dtype=np.int32)

    if n_legit > 0:
        l_vol = daily_vol[:, n_abusers:].astype(np.float64)
        l_bnc_r = bnc_rate[:, n_abusers:].astype(np.float64)
        l_cmp_r = cmp_rate[:, n_abusers:].astype(np.float64)
        l_bnc = l_vol * l_bnc_r
        l_cmp = l_vol * l_cmp_r
        l_tier = pop["init_tier"][:, n_abusers:] if tiered else np.zeros((batch_size, n_legit), dtype=np.int8)

        for a_idx in range(n_accounts):
            in_a = l_tier == a_idx
            acct_legit_vol[:, a_idx] = np.sum(l_vol * in_a, axis=1)
            acct_legit_bnc[:, a_idx] = np.sum(l_bnc * in_a, axis=1)
            acct_legit_cmp[:, a_idx] = np.sum(l_cmp * in_a, axis=1)
            acct_legit_cnt[:, a_idx] = np.sum(in_a, axis=1, dtype=np.int32)

        # Legitimate tenants whose own baseline rate exceeds tenant thresholds
        bad_rate = (l_bnc_r > tenant_bnc_thr) | (l_cmp_r > tenant_cmp_thr)
        if warmup:
            pause_day = np.where(window_days * l_vol >= tenant_min_vol, 0, window_days)
        else:
            pause_day = np.ceil(tenant_min_vol / np.maximum(l_vol, 1.0)).astype(np.int32) - 1
            pause_day = np.maximum(pause_day, 0)
        will_pause = bad_rate & (pause_day < window_days)

        if np.any(will_pause):
            rb, rj = np.nonzero(will_pause)
            rt = l_tier[rb, rj]
            rd = pause_day[rb, rj]
            np.add.at(pause_sched_vol, (rb, rt, rd), l_vol[rb, rj])
            np.add.at(pause_sched_bnc, (rb, rt, rd), l_bnc[rb, rj])
            np.add.at(pause_sched_cmp, (rb, rt, rd), l_cmp[rb, rj])

        if promo_enabled:
            can_promo = (
                (l_tier == TIER_QUARANTINE)
                & (~will_pause)
                & (l_bnc_r <= promo_max_bnc)
                & (l_cmp_r <= promo_max_cmp)
            )
            if np.any(can_promo):
                p_day = np.maximum(
                    int(promo_days) - 1,
                    np.ceil(promo_min_cum_vol / np.maximum(l_vol, 1.0)).astype(np.int32) - 1,
                )
                valid_p = can_promo & (p_day < horizon_days)
                if np.any(valid_p):
                    pb, pj = np.nonzero(valid_p)
                    pd_idx = p_day[pb, pj]
                    np.add.at(promo_sched_vol, (pb, pd_idx), l_vol[pb, pj])
                    np.add.at(promo_sched_bnc, (pb, pd_idx), l_bnc[pb, pj])
                    np.add.at(promo_sched_cmp, (pb, pd_idx), l_cmp[pb, pj])
                    np.add.at(promo_sched_cnt, (pb, pd_idx), 1)

    # --- Abuser-only per-tenant state (shape: (B, n_abusers)) ---
    ab_vol = daily_vol[:, :n_abusers]
    ab_bnc_rate = bnc_rate[:, :n_abusers]
    ab_cmp_rate = cmp_rate[:, :n_abusers]
    ab_tier = pop["init_tier"][:, :n_abusers].copy() if tiered else np.zeros((batch_size, n_abusers), dtype=np.int8)
    ab_paused = np.zeros((batch_size, n_abusers), dtype=bool)

    ab_hist_vol = np.zeros((window_days, batch_size, n_abusers), dtype=np.float32)
    ab_hist_bnc = np.zeros((window_days, batch_size, n_abusers), dtype=np.float32)
    ab_hist_cmp = np.zeros((window_days, batch_size, n_abusers), dtype=np.float32)
    ab_win_vol = np.zeros((batch_size, n_abusers), dtype=np.float32)
    ab_win_bnc = np.zeros((batch_size, n_abusers), dtype=np.float32)
    ab_win_cmp = np.zeros((batch_size, n_abusers), dtype=np.float32)

    ab_clean_streak = np.zeros((batch_size, n_abusers), dtype=np.int16)
    ab_promo_cum_vol = np.zeros((batch_size, n_abusers), dtype=np.float32)

    # --- Account-level state and rolling window ---
    acct_paused = np.zeros((batch_size, n_accounts), dtype=bool)
    legit_affected_cnt = np.zeros(batch_size, dtype=np.int32)

    acct_hist_vol = np.zeros((window_days, batch_size, n_accounts), dtype=np.float64)
    acct_hist_bnc = np.zeros((window_days, batch_size, n_accounts), dtype=np.float64)
    acct_hist_cmp = np.zeros((window_days, batch_size, n_accounts), dtype=np.float64)
    acct_win_vol = np.zeros((batch_size, n_accounts), dtype=np.float64)
    acct_win_bnc = np.zeros((batch_size, n_accounts), dtype=np.float64)
    acct_win_cmp = np.zeros((batch_size, n_accounts), dtype=np.float64)

    # Warmup (W - 1) pre-horizon days of clean legitimate traffic
    if warmup:
        for pre_d in range(window_days - 1):
            slot = pre_d % window_days
            acct_hist_vol[slot] = acct_legit_vol
            acct_hist_bnc[slot] = acct_legit_bnc
            acct_hist_cmp[slot] = acct_legit_cmp
            acct_win_vol += acct_legit_vol
            acct_win_bnc += acct_legit_bnc
            acct_win_cmp += acct_legit_cmp

    batch_idx = np.arange(batch_size)[:, None]
    start_slot = (window_days - 1) if warmup else 0

    for day in range(horizon_days):
        if np.all(acct_paused):
            break

        slot = (start_slot + day) % window_days

        # 1. Abuser daily sends (caught pre-send if day >= catch_day)
        if n_abusers > 0:
            suspended_ab = day >= catch_day
            ab_acct_paused = acct_paused[batch_idx, ab_tier]
            ab_can_send = (~ab_paused) & (~ab_acct_paused) & (~suspended_ab)

            ab_day_vol = np.where(ab_can_send, ab_vol, 0.0)
            if np.any(ab_can_send):
                ab_vol_int = ab_day_vol.astype(np.int32)
                ab_day_bnc = abuser_rng.binomial(ab_vol_int, ab_bnc_rate).astype(np.float32)
                ab_day_cmp = abuser_rng.binomial(ab_vol_int, ab_cmp_rate).astype(np.float32)
            else:
                ab_day_bnc = np.zeros((batch_size, n_abusers), dtype=np.float32)
                ab_day_cmp = np.zeros((batch_size, n_abusers), dtype=np.float32)

            ab_win_vol += ab_day_vol - ab_hist_vol[slot]
            ab_win_bnc += ab_day_bnc - ab_hist_bnc[slot]
            ab_win_cmp += ab_day_cmp - ab_hist_cmp[slot]
            ab_hist_vol[slot] = ab_day_vol
            ab_hist_bnc[slot] = ab_day_bnc
            ab_hist_cmp[slot] = ab_day_cmp
            np.maximum(ab_win_vol, 0.0, out=ab_win_vol)
            np.maximum(ab_win_bnc, 0.0, out=ab_win_bnc)
            np.maximum(ab_win_cmp, 0.0, out=ab_win_cmp)

            safe_ab_vol = np.maximum(ab_win_vol, 1.0)
            ab_bnc_wrate = ab_win_bnc / safe_ab_vol
            ab_cmp_wrate = ab_win_cmp / safe_ab_vol
            ab_paused |= (ab_win_vol >= tenant_min_vol) & (
                (ab_bnc_wrate > tenant_bnc_thr) | (ab_cmp_wrate > tenant_cmp_thr)
            )

        # 2. Account-level daily sends (active legit baseline + active abusers)
        acct_active = ~acct_paused
        day_acct_vol = np.where(acct_active, acct_legit_vol, 0.0)
        day_acct_bnc = np.where(acct_active, acct_legit_bnc, 0.0)
        day_acct_cmp = np.where(acct_active, acct_legit_cmp, 0.0)

        if n_abusers > 0:
            for a_idx in range(n_accounts):
                in_a = ab_tier == a_idx
                day_acct_vol[:, a_idx] += np.sum(ab_day_vol * in_a, axis=1, dtype=np.float64)
                day_acct_bnc[:, a_idx] += np.sum(ab_day_bnc * in_a, axis=1, dtype=np.float64)
                day_acct_cmp[:, a_idx] += np.sum(ab_day_cmp * in_a, axis=1, dtype=np.float64)

        acct_win_vol += day_acct_vol - acct_hist_vol[slot]
        acct_win_bnc += day_acct_bnc - acct_hist_bnc[slot]
        acct_win_cmp += day_acct_cmp - acct_hist_cmp[slot]
        acct_hist_vol[slot] = day_acct_vol
        acct_hist_bnc[slot] = day_acct_bnc
        acct_hist_cmp[slot] = day_acct_cmp
        np.maximum(acct_win_vol, 0.0, out=acct_win_vol)
        np.maximum(acct_win_bnc, 0.0, out=acct_win_bnc)
        np.maximum(acct_win_cmp, 0.0, out=acct_win_cmp)

        # 3. Account-level enforcement
        safe_acct_vol = np.maximum(acct_win_vol, 1.0)
        acct_bnc_wrate = acct_win_bnc / safe_acct_vol
        acct_cmp_wrate = acct_win_cmp / safe_acct_vol
        newly_paused_acct = (
            (~acct_paused)
            & (acct_win_vol >= acct_min_vol)
            & ((acct_bnc_wrate > acct_bnc_thr) | (acct_cmp_wrate > acct_cmp_thr))
        )
        if np.any(newly_paused_acct):
            acct_paused |= newly_paused_acct
            for a_idx in range(n_accounts):
                paused_runs = newly_paused_acct[:, a_idx]
                if np.any(paused_runs):
                    legit_affected_cnt = np.where(
                        paused_runs, legit_affected_cnt + acct_legit_cnt[:, a_idx], legit_affected_cnt
                    )

        # 4. End-of-day legitimate per-tenant pauses (only possible during first W days)
        if day < window_days and n_legit > 0:
            unpaused_acct = ~acct_paused
            acct_legit_vol -= np.where(unpaused_acct, pause_sched_vol[:, :, day], 0.0)
            acct_legit_bnc -= np.where(unpaused_acct, pause_sched_bnc[:, :, day], 0.0)
            acct_legit_cmp -= np.where(unpaused_acct, pause_sched_cmp[:, :, day], 0.0)
            np.maximum(acct_legit_vol, 0.0, out=acct_legit_vol)
            np.maximum(acct_legit_bnc, 0.0, out=acct_legit_bnc)
            np.maximum(acct_legit_cmp, 0.0, out=acct_legit_cmp)

        # 5. End-of-day clean-period promotion: Quarantine -> Standard
        if promo_enabled:
            q_open = ~acct_paused[:, TIER_QUARANTINE]
            if n_legit > 0:
                acct_legit_vol[q_open, TIER_QUARANTINE] -= promo_sched_vol[q_open, day]
                acct_legit_bnc[q_open, TIER_QUARANTINE] -= promo_sched_bnc[q_open, day]
                acct_legit_cmp[q_open, TIER_QUARANTINE] -= promo_sched_cmp[q_open, day]
                acct_legit_cnt[q_open, TIER_QUARANTINE] -= promo_sched_cnt[q_open, day]

                acct_legit_vol[q_open, TIER_STANDARD] += promo_sched_vol[q_open, day]
                acct_legit_bnc[q_open, TIER_STANDARD] += promo_sched_bnc[q_open, day]
                acct_legit_cmp[q_open, TIER_STANDARD] += promo_sched_cmp[q_open, day]
                acct_legit_cnt[q_open, TIER_STANDARD] += promo_sched_cnt[q_open, day]

            if n_abusers > 0:
                in_q_active = (
                    (ab_tier == TIER_QUARANTINE)
                    & q_open[:, None]
                    & (~ab_paused)
                    & (~suspended_ab)
                )
                ab_promo_cum_vol += np.where(in_q_active, ab_day_vol, 0.0)
                clean_today = in_q_active & (ab_bnc_wrate <= promo_max_bnc) & (ab_cmp_wrate <= promo_max_cmp)
                ab_clean_streak = np.where(
                    clean_today, ab_clean_streak + 1, 0 if require_streak else ab_clean_streak
                )
                promote = (
                    in_q_active
                    & (ab_clean_streak >= int(promo_days))
                    & (ab_promo_cum_vol >= promo_min_cum_vol)
                )
                if np.any(promote):
                    ab_tier[promote] = TIER_STANDARD

    any_paused = np.any(acct_paused, axis=1)
    if n_legit > 0:
        legit_affected_frac = legit_affected_cnt.astype(np.float64) / float(n_legit)
    else:
        legit_affected_frac = np.zeros(batch_size, dtype=np.float64)

    out: dict[str, np.ndarray] = {
        "any_paused": any_paused,
        "legit_affected_frac": legit_affected_frac,
    }
    if tiered:
        out["quarantine_paused"] = acct_paused[:, TIER_QUARANTINE]
        out["standard_paused"] = acct_paused[:, TIER_STANDARD]
        out["dedicated_paused"] = acct_paused[:, TIER_DEDICATED]
        out["final_abuser_tier"] = ab_tier
        out["final_legit_counts"] = acct_legit_cnt
    return out


def run_miss_rate_sweep(
    miss_rates: Sequence[float],
    user_config: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, ResolvedConfig]:
    """Run paired Monte Carlo simulations across a sweep of detector miss rates."""
    resolved = resolve_config(user_config)
    params = resolved.params
    n_runs = int(params["n_runs"])
    batch_size = min(int(params["batch_size"]), n_runs)
    base_seed = int(params["seed"])

    miss_rate_list = [float(m) for m in miss_rates]
    for mr in miss_rate_list:
        if not (0.0 <= mr <= 1.0):
            raise ValueError(f"miss_rate must be in [0, 1], got {mr}")

    n_mr = len(miss_rate_list)
    shared_pauses = np.zeros(n_mr, dtype=np.int64)
    tiered_any_pauses = np.zeros(n_mr, dtype=np.int64)
    tiered_q_pauses = np.zeros(n_mr, dtype=np.int64)
    tiered_s_pauses = np.zeros(n_mr, dtype=np.int64)
    tiered_d_pauses = np.zeros(n_mr, dtype=np.int64)
    shared_legit_sum = np.zeros(n_mr, dtype=np.float64)
    tiered_legit_sum = np.zeros(n_mr, dtype=np.float64)

    pop_rng = np.random.default_rng(base_seed)
    det_rngs = [np.random.default_rng(base_seed + idx * 100 + 1) for idx in range(n_mr)]
    shared_rngs = [np.random.default_rng(base_seed + idx * 100 + 2) for idx in range(n_mr)]
    tiered_rngs = [np.random.default_rng(base_seed + idx * 100 + 3) for idx in range(n_mr)]

    # Reuse each population batch across miss_rates (common random numbers) to
    # cut population sampling overhead and smooth cross-setting comparisons.
    remaining = n_runs
    while remaining > 0:
        cur_b = min(batch_size, remaining)
        pop = generate_population_batch(pop_rng, cur_b, params)
        n_abusers = int(pop["n_abusers"])

        for idx, miss_rate_f in enumerate(miss_rate_list):
            if n_abusers == 0 or miss_rate_f == 0.0:
                catch_day = np.zeros((cur_b, n_abusers), dtype=np.int32)
            elif miss_rate_f == 1.0:
                catch_day = np.full((cur_b, n_abusers), int(params["horizon_days"]) + 1, dtype=np.int32)
            else:
                catch_day = (
                    det_rngs[idx].geometric(1.0 - miss_rate_f, size=(cur_b, n_abusers)) - 1
                ).astype(np.int32)

            res_shared = simulate_architecture_batch(pop, params, catch_day, shared_rngs[idx], tiered=False)
            res_tiered = simulate_architecture_batch(pop, params, catch_day, tiered_rngs[idx], tiered=True)

            shared_pauses[idx] += int(np.sum(res_shared["any_paused"]))
            tiered_any_pauses[idx] += int(np.sum(res_tiered["any_paused"]))
            tiered_q_pauses[idx] += int(np.sum(res_tiered["quarantine_paused"]))
            tiered_s_pauses[idx] += int(np.sum(res_tiered["standard_paused"]))
            tiered_d_pauses[idx] += int(np.sum(res_tiered["dedicated_paused"]))
            shared_legit_sum[idx] += float(np.sum(res_shared["legit_affected_frac"]))
            tiered_legit_sum[idx] += float(np.sum(res_tiered["legit_affected_frac"]))

        remaining -= cur_b

    rows: list[dict[str, Any]] = []
    for idx, miss_rate_f in enumerate(miss_rate_list):
        s_prob, s_lo, s_hi = wilson_ci(int(shared_pauses[idx]), n_runs)
        t_prob, t_lo, t_hi = wilson_ci(int(tiered_any_pauses[idx]), n_runs)
        q_prob, _, _ = wilson_ci(int(tiered_q_pauses[idx]), n_runs)
        st_prob, _, _ = wilson_ci(int(tiered_s_pauses[idx]), n_runs)
        d_prob, _, _ = wilson_ci(int(tiered_d_pauses[idx]), n_runs)

        rows.append(
            {
                "miss_rate": miss_rate_f,
                "shared_pause_prob": float(s_prob),
                "shared_ci_low": float(s_lo),
                "shared_ci_high": float(s_hi),
                "tiered_any_pause_prob": float(t_prob),
                "tiered_ci_low": float(t_lo),
                "tiered_ci_high": float(t_hi),
                "tiered_quarantine_pause_prob": float(q_prob),
                "tiered_standard_pause_prob": float(st_prob),
                "tiered_dedicated_pause_prob": float(d_prob),
                "shared_legit_affected_share": float(shared_legit_sum[idx]) / n_runs,
                "tiered_legit_affected_share": float(tiered_legit_sum[idx]) / n_runs,
            }
        )

    return pd.DataFrame(rows), resolved


def run_sensitivity_grid(
    abusive_fractions: Sequence[float],
    quarantine_shares: Sequence[float],
    miss_rate: float = 0.25,
    user_config: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Evaluate Shared vs. Tiered outcomes across (abusive_fraction, quarantine_abuser_share)."""
    rows: list[dict[str, Any]] = []
    base = dict(user_config or {})
    for af in abusive_fractions:
        for qs in quarantine_shares:
            cfg = dict(base)
            cfg["abusive_fraction"] = float(af)
            cfg["quarantine_abuser_share"] = float(qs)
            df, _ = run_miss_rate_sweep([miss_rate], cfg)
            row = df.iloc[0].to_dict()
            row["abusive_fraction"] = float(af)
            row["quarantine_abuser_share"] = float(qs)
            rows.append(row)
    return pd.DataFrame(rows)
