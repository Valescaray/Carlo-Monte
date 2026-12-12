# Shared vs. Tiered Multi-Tenant Email Sending: Monte Carlo Simulation

> **Disclaimer:** All data in this repository is **100% synthetic** and does **not** represent real traffic, incidents, or metrics from any company. This project is an independent modeling exercise and is **not affiliated with, sponsored by, or endorsed by Amazon Web Services (AWS)** or any other company named.

## Purpose

When an email platform hosts thousands of independent tenants, a missed abusive sender can degrade aggregate reputation metrics and trigger an account-level sending pause that impacts legitimate tenants. This repository builds a reproducible Monte Carlo simulation to illustrate how often a detector miss escalates into a full-account sending pause under two architectures:

- **(A) Shared:** All tenants share a single sending account.
- **(B) Tiered:** Tenants are isolated across three separate accounts — **Quarantine** (new/unverified), **Standard**, and **Dedicated** — so an account-level pause in one tier does not pause the others.

This is a modeling argument rather than an empirical measurement of any production system.

## SES Parameters (Unset Until Verified)

In [`simulation.ipynb`](simulation.ipynb), all threshold, minimum-volume, and rolling-window keys in the top-level `CONFIG` dictionary are intentionally set to `None` with `# TODO: verify against AWS docs` comments until you fill in verified values from the AWS documentation:

- AWS SES Tenants Documentation: <https://docs.aws.amazon.com/ses/latest/dg/tenants.html>

When `use_placeholders_when_unset=True`, `sim.py` uses clearly flagged **illustrative synthetic placeholders** (`PLACEHOLDER_SES_DEFAULTS`) so the notebook can execute out of the box without presenting unverified numbers as AWS facts. Setting `use_placeholders_when_unset=False` enforces that all SES parameters are explicitly populated before running.

## How to Run

1. Create and activate a Python virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   # source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the unit tests:
   ```bash
   pytest -v
   ```
3. Launch Jupyter and run `simulation.ipynb` (or execute it headless):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace simulation.ipynb
   ```
   Running the notebook regenerates [`results/main_chart.png`](results/main_chart.png), the summary table, and the sensitivity analysis.

## Repository Structure

- [`sim.py`](sim.py) — Vectorized NumPy simulation engine, configuration resolution, Wilson 95% confidence intervals, and sensitivity grid runner.
- [`tests/test_sim.py`](tests/test_sim.py) — `pytest` unit tests for configuration guards, tier isolation, minimum-volume gating, detector catches, and clean-period promotion.
- [`simulation.ipynb`](simulation.ipynb) — Main notebook with top-level `CONFIG`, `miss_rate` sweep, `results/main_chart.png` plot, summary table, and sensitivity analysis.
- [`results/main_chart.png`](results/main_chart.png) — Saved comparison chart (generated with synthetic data).
- [`requirements.txt`](requirements.txt) — Python dependencies (`numpy`, `pandas`, `matplotlib`, `jupyter`, `pytest`).

## Modeling Assumptions

- **Population & Horizon:** $N = 5{,}000$ tenants simulated over a $90$-day horizon with $1{,}000$ paired Monte Carlo runs per `miss_rate` setting (`0%` to `50%`) and fixed random seeds.
- **Legitimate Traffic:** Daily send volumes follow a skewed lognormal distribution (median 80 emails/day, $\sigma = 1.3$); baseline bounce and complaint rates are drawn per tenant from low-rate Beta distributions (means ~0.6% and ~0.02%). Legitimate daily counts use expected values (`volume * rate`) for vectorization speed.
- **Abusive Population & Two Patterns:** $2\%$ of tenants are abusive (100 tenants), split into **Concentrated** (20%, high daily volume from a lognormal median of 55,000/day, exceeding per-tenant minimum volume) and **Distributed** (80%, low daily volume capped so each tenant's rolling-window volume remains strictly below `tenant_min_volume`). Abuser bounce rates are drawn from $[8\%, 18\%]$ and complaint rates from $[0.8\%, 2.0\%]$, with daily events sampled via `Binomial`.
- **Day-0 Arrival:** All abusive tenants are active starting on Day 0.
- **Pre-Send Detection & Zero False Positives:** Each day before sending, each active abusive tenant is caught with probability $1 - \text{miss\_rate}$ and suspended (equivalent to a geometric catch-day distribution). Legitimate tenants are not falsely flagged by the abuse detector.
- **Rolling Window & Warmup:** Accounts begin Day 0 with a $(W - 1)$-day clean legitimate baseline in the rolling window so Day-0 ratios are not distorted by a 1-day denominator; historical sends from suspended or paused tenants age out naturally after $W$ days.
- **Per-Tenant Enforcement:** A tenant is paused if its trailing $W$-day volume meets `tenant_min_volume` and its bounce or complaint rate exceeds the tenant threshold.
- **Account-Level Enforcement & Blast Radius:** An account pauses if its trailing $W$-day volume meets `account_min_volume` and its aggregate bounce or complaint rate exceeds the account threshold. Pausing an account affects all legitimate tenants currently residing in that account. Under **Tiered**, pausing one account does not affect the other two accounts.
- **Main Chart Metric:** On the main chart, the **Tiered** line shows the probability that **any of the three accounts** (Quarantine, Standard, or Dedicated) experiences at least one pause within 90 days; per-tier probabilities and the share of legitimate tenants affected are broken out separately in the summary table.
- **Tier Assignment & Clean-Period Promotion:** Legitimate tenants start split across Quarantine (10%), Standard (75%), and Dedicated (15%); abusive tenants start in Quarantine with probability `quarantine_abuser_share` (default 90%) and in Standard otherwise. Tenants in Quarantine promote to Standard only after `promotion_days` (default 14) consecutive clean active days (while Quarantine is unpaused, below clean-period rate limits, and with at least `promotion_min_cumulative_volume` sends so silent accounts cannot age out without sending).
- **Confidence Bands:** 95% confidence intervals are computed using the Wilson score interval.

## Limitations

- **Placeholder Thresholds:** Until verified values are entered from the AWS SES Tenants documentation, outputs rely on illustrative synthetic placeholders and show qualitative dynamics rather than exact SES outage probabilities.
- **Omitted SES Signals:** The AWS SES documentation also references third-party feedback loops and blocklists; this model captures bounce-rate and complaint-rate triggers only.
- **Static Cohort & No Unpausing:** Tenant count is fixed at $N = 5{,}000$ without mid-horizon signups/churn or post-pause recovery/remediation workflows within the 90-day window.
- **Simplified Legitimate Variance:** Legitimate tenants use fixed per-tenant expected daily bounce/complaint fractions rather than per-day Binomial draws, which slightly understates day-to-day noise in small accounts.
