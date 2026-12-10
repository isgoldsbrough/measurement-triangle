"""Generate synthetic marketing data with known true channel effects.

The data imitates a UK subscription product over two years. Every conversion
is simulated from explicit causes (a baseline intent, or a specific marketing
touch), so the true incremental effect of each channel is known and written to
data_gen/truth.yml. Nothing here is real data.

Run:  uv run python data_gen/generate.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START = pd.Timestamp("2024-07-01")
N_DAYS = 728  # 104 weeks
END = START + pd.Timedelta(days=N_DAYS)
DAY = 86_400  # seconds
POOL_DAYS = 21  # how long a user stays "in market" after arriving
ARRIVALS_PER_DAY = 450
BASELINE_RATE = 0.03  # share of users who would convert with no marketing
BASELINE_LAG_DAYS = 5.0
CONSENT_RATE = 0.72  # share of users who accept tracking cookies
ATT_OPT_IN = 0.38  # share of iOS installs that allow tracking
PAID_RATE = 0.35  # trial to paid

GEOS = {
    "London": 0.16,
    "South East": 0.15,
    "North West": 0.11,
    "East of England": 0.09,
    "West Midlands": 0.09,
    "South West": 0.08,
    "Yorkshire and the Humber": 0.08,
    "Scotland": 0.08,
    "East Midlands": 0.07,
    "Wales": 0.04,
    "North East": 0.03,
    "Northern Ireland": 0.02,
}
GEO_NAMES = list(GEOS)
GEO_W = np.array(list(GEOS.values()))

# Geo holdout: paid social switched off in five regions for eight weeks.
TEST_GEOS = ["North West", "South West", "Yorkshire and the Humber", "East Midlands", "Wales"]
TEST_START = pd.Timestamp("2026-02-16")
TEST_END = pd.Timestamp("2026-04-13")  # exclusive

# Causes of conversion. Index 0 is the no-marketing baseline.
CAUSES = [
    "baseline",
    "paid_search_generic",
    "paid_social",
    "display",
    "app_install_ads",
    "affiliates",
    "email",
]

# Channels whose touches are driven by spend (exogenous).
#   touches: average user-level touches per day
#   spend: average spend per day (GBP)
#   gamma: touches grow as spend ** gamma (below 1 = diminishing returns)
#   imp_share: share of touches that are impressions rather than clicks
#   e_click / e_imp: chance that one touch causes a conversion
#   lag: mean days from a causal touch to the conversion (carry-over)
#   flight: how strongly spend is pulsed week to week
DRIVEN = {
    "paid_search_generic": {
        "touches": 180, "spend": 700, "gamma": 0.80, "imp_share": 0.0, "e_click": 0.035, "e_imp": 0.0,
        "lag": 1.0, "flight": 0.15, "medium": "cpc", "sources": {"google": 0.85, "bing": 0.15},
        "campaigns": ["generic_accounting_software", "generic_invoicing", "generic_self_assessment"],
        "devices": [0.50, 0.45, 0.05],
    },
    "paid_social": {
        "touches": 300, "spend": 420, "gamma": 0.70, "imp_share": 0.60, "e_click": 0.040, "e_imp": 0.008,
        "lag": 5.0, "flight": 0.45, "medium": "paid_social",
        "sources": {"facebook": 0.5, "instagram": 0.3, "tiktok": 0.2},
        "campaigns": ["prospecting_lookalike", "prospecting_interest", "retargeting_visitors"],
        "devices": [0.85, 0.12, 0.03],
    },
    "display": {
        "touches": 600, "spend": 330, "gamma": 0.65, "imp_share": 0.90, "e_click": 0.020, "e_imp": 0.005,
        "lag": 7.0, "flight": 0.50, "medium": "display", "sources": {"dv360": 1.0},
        "campaigns": ["prospecting_contextual", "retargeting_site"],
        "devices": [0.60, 0.33, 0.07],
    },
    "app_install_ads": {
        "touches": 180, "spend": 300, "gamma": 0.75, "imp_share": 0.0, "e_click": 0.030, "e_imp": 0.0,
        "lag": 3.0, "flight": 0.35, "medium": "app_install",
        "sources": {"meta_app": 0.45, "google_uac": 0.40, "tiktok_app": 0.15},
        "campaigns": ["app_ios", "app_android"],
        "devices": [0.97, 0.0, 0.03],
    },
    "affiliates": {  # content and review sites on a flat fee
        "touches": 60, "spend": 120, "gamma": 1.0, "imp_share": 0.0, "e_click": 0.015, "e_imp": 0.0,
        "lag": 2.0, "flight": 0.0, "medium": "affiliate", "sources": {"awin": 1.0},
        "campaigns": ["content_reviews"],
        "devices": [0.55, 0.40, 0.05],
    },
    "email": {
        "touches": 150, "spend": 40, "gamma": 1.0, "imp_share": 0.0, "e_click": 0.008, "e_imp": 0.0,
        "lag": 2.0, "flight": 0.0, "medium": "email", "sources": {"crm": 1.0},
        "campaigns": ["newsletter_weekly", "nurture_series"],
        "devices": [0.65, 0.32, 0.03],
    },
}
DEVICES = np.array(["mobile", "desktop", "tablet"])
APP_NETWORK = {"meta_app": "Meta Ads", "google_uac": "Google App Campaigns", "tiktok_app": "TikTok Ads"}
UPPER_FUNNEL = {0, 2, 3}  # baseline, paid social, display: these people go on to search the brand
BRAND_CPC = 0.60
VOUCHER_COMMISSION = 25.0
PLANS = {"starter": 180.0, "standard": 324.0, "plus": 540.0}  # first-year revenue
PLAN_P = [0.50, 0.35, 0.15]


def seasonality() -> np.ndarray:
    """Demand index by day: January peak, tax-year-end bump, weekday pattern."""
    dates = START + pd.to_timedelta(np.arange(-POOL_DAYS, N_DAYS), unit="D")
    doy = dates.day_of_year.to_numpy()
    annual = 1 + 0.35 * np.cos(2 * np.pi * (doy - 20) / 365)
    tax = 1 + 0.25 * np.exp(-0.5 * ((doy - 92) / 10) ** 2)
    weekday = np.where(dates.day_of_week < 5, 1.1, np.where(dates.day_of_week == 5, 0.8, 0.7))
    s = annual * tax * weekday
    return s / s.mean()


def ts(seconds: np.ndarray) -> pd.Series:
    """Seconds since START to ISO timestamp strings."""
    return (START + pd.to_timedelta(np.round(seconds), unit="s")).strftime("%Y-%m-%d %H:%M:%S")


def main(out: Path, truth_path: Path) -> None:
    rng = np.random.default_rng(SEED)
    season = seasonality()  # index 0 is day -POOL_DAYS
    season_d = season[POOL_DAYS:]
    n_geo = len(GEO_NAMES)
    test_geo_idx = np.array([GEO_NAMES.index(g) for g in TEST_GEOS])
    t0, t1 = (TEST_START - START).days, (TEST_END - START).days

    # ---- users -----------------------------------------------------------
    arrivals = rng.poisson(ARRIVALS_PER_DAY * season)
    u_day = np.repeat(np.arange(-POOL_DAYS, N_DAYS), arrivals)
    n_users = len(u_day)
    u_geo = rng.choice(n_geo, size=n_users, p=GEO_W)
    order = np.lexsort((u_day, u_geo))
    u_day, u_geo = u_day[order], u_geo[order]
    u_key = u_geo * 100_000 + (u_day + POOL_DAYS)
    u_arrival = u_day * DAY + rng.uniform(0, DAY, n_users)
    u_consent = rng.random(n_users) < CONSENT_RATE

    def assign_users(geo: np.ndarray, day: np.ndarray) -> np.ndarray:
        """Give each touch to a random user in that region who arrived in the last POOL_DAYS."""
        lo = np.searchsorted(u_key, geo * 100_000 + day, side="left")
        hi = np.searchsorted(u_key, geo * 100_000 + day + POOL_DAYS, side="right")
        idx = lo + np.floor(rng.random(len(geo)) * np.maximum(hi - lo, 1)).astype(int)
        return np.minimum(idx, n_users - 1)

    # ---- spend and spend-driven touches ------------------------------------
    touch_frames: list[pd.DataFrame] = []
    spend_frames: list[pd.DataFrame] = []
    week = np.arange(N_DAYS) // 7

    for ci, (channel, cfg) in enumerate(DRIVEN.items(), start=1):
        flight = np.clip(rng.lognormal(0, cfg["flight"], N_DAYS // 7 + 1), 0.3, 2.5)[week]
        national = cfg["spend"] * (0.6 + 0.4 * season_d) * flight * rng.lognormal(0, 0.10, N_DAYS)
        if cfg["gamma"] == 1.0:  # flat-fee channels: constant spend
            national = np.full(N_DAYS, float(cfg["spend"]))
        share = GEO_W[None, :] * rng.lognormal(0, 0.08, (N_DAYS, n_geo))
        share /= share.sum(axis=1, keepdims=True)
        spend = national[:, None] * share  # day x geo
        raw = spend ** cfg["gamma"]
        mean_touches = raw * (cfg["touches"] * N_DAYS / raw.sum())
        if channel == "paid_social":
            spend[t0:t1, test_geo_idx] = 0.0
            mean_touches[t0:t1, test_geo_idx] = 0.0
        counts = rng.poisson(mean_touches)

        day = np.repeat(np.arange(N_DAYS), n_geo).reshape(N_DAYS, n_geo)
        geo = np.tile(np.arange(n_geo), (N_DAYS, 1))
        t_day = np.repeat(day.ravel(), counts.ravel())
        t_geo = np.repeat(geo.ravel(), counts.ravel())
        n = len(t_day)
        user = assign_users(t_geo, t_day)
        secs = t_day * DAY + rng.uniform(7 * 3600, 23 * 3600, n)
        secs = np.maximum(secs, u_arrival[user] + 60)
        is_imp = rng.random(n) < cfg["imp_share"]
        effect = np.where(is_imp, cfg["e_imp"], cfg["e_click"])
        fired = rng.random(n) < effect
        cause_time = np.where(fired, secs + rng.exponential(cfg["lag"] * DAY, n), np.inf)
        src_names = list(cfg["sources"])
        touch_frames.append(pd.DataFrame({
            "user": user, "secs": secs, "geo": t_geo, "channel": channel, "cause": ci,
            "touch_type": np.where(is_imp, "impression", "click"),
            "utm_source": rng.choice(src_names, n, p=list(cfg["sources"].values())),
            "utm_medium": cfg["medium"],
            "utm_campaign": rng.choice(cfg["campaigns"], n),
            "device": rng.choice(DEVICES, n, p=cfg["devices"]),
            "cause_time": cause_time,
        }))

        imps = np.zeros_like(spend)
        clicks = np.zeros_like(spend)
        np.add.at(imps, (t_day[is_imp], t_geo[is_imp]), 1)
        np.add.at(clicks, (t_day[~is_imp], t_geo[~is_imp]), 1)
        platform_imps = {
            "paid_search_generic": clicks / 0.06, "paid_social": imps * 120, "display": imps * 250,
            "app_install_ads": clicks / 0.012, "affiliates": np.zeros_like(clicks), "email": clicks * 30,
        }[channel]
        spend_frames.append(pd.DataFrame({
            "day": day.ravel(), "geo": geo.ravel(), "channel": channel,
            "spend": spend.ravel(), "impressions": np.round(platform_imps.ravel()), "clicks": clicks.ravel(),
        }))

    touches = pd.concat(touch_frames, ignore_index=True)

    # ---- conversions from causes ------------------------------------------
    conv_time = np.full(n_users, np.inf)
    base = rng.random(n_users) < BASELINE_RATE
    base_time = np.where(base, u_arrival + rng.exponential(BASELINE_LAG_DAYS * DAY, n_users), np.inf)
    np.minimum.at(conv_time, np.arange(n_users), base_time)
    end_s = N_DAYS * DAY
    mask = np.zeros(n_users, dtype=np.int64)
    mask[base_time < end_s] |= 1
    live = touches["cause_time"].to_numpy() < end_s
    np.minimum.at(conv_time, touches["user"].to_numpy()[live], touches["cause_time"].to_numpy()[live])
    np.bitwise_or.at(mask, touches["user"].to_numpy()[live], 1 << touches["cause"].to_numpy()[live])
    converted = (conv_time >= 0) & (conv_time < end_s)  # trials inside the two-year window
    conv_users = np.flatnonzero(converted)
    n_conv = len(conv_users)

    # which cause came first (decides whether the user goes on to search the brand)
    first_cause = np.zeros(n_users, dtype=int)
    hit = live & (touches["cause_time"].to_numpy() == conv_time[touches["user"].to_numpy()])
    first_cause[touches["user"].to_numpy()[hit]] = touches["cause"].to_numpy()[hit]

    # ---- touches that are a consequence of intent, not a cause ---------------
    def consequence(users, secs, channel, source, medium, campaign, devices):
        n = len(users)
        return pd.DataFrame({
            "user": users, "secs": np.maximum(secs, u_arrival[users] + 30), "geo": u_geo[users],
            "channel": channel, "cause": -1, "touch_type": "click",
            "utm_source": source, "utm_medium": medium, "utm_campaign": campaign,
            "device": rng.choice(DEVICES, n, p=devices), "cause_time": np.inf,
        })

    ct = conv_time[conv_users]
    upper = np.isin(first_cause[conv_users], list(UPPER_FUNNEL))
    brand = rng.random(n_conv) < np.where(upper, 0.62, 0.25)
    voucher = rng.random(n_conv) < 0.18
    organic = rng.random(n_conv) < 0.45
    others = np.flatnonzero(~converted)
    b_other = others[rng.random(len(others)) < 0.02]
    o_other = others[rng.random(len(others)) < 0.06]
    brand_users = np.concatenate([conv_users[brand], b_other])
    brand_secs = np.concatenate([
        ct[brand] - 60 - rng.exponential(3 * 3600, brand.sum()),
        u_arrival[b_other] + rng.uniform(0, POOL_DAYS * DAY, len(b_other)),
    ])
    org_users = np.concatenate([conv_users[organic], o_other])
    org_secs = np.concatenate([
        ct[organic] - 60 - rng.exponential(DAY, organic.sum()),
        u_arrival[o_other] + rng.uniform(0, POOL_DAYS * DAY, len(o_other)),
    ])
    org_src = rng.choice(["google", "bing", "(direct)"], len(org_users), p=[0.55, 0.10, 0.35])
    extra = [
        consequence(brand_users, brand_secs, "paid_search_brand", "google", "cpc",
                    rng.choice(["brand_exact", "brand_phrase"], len(brand_users)), [0.50, 0.45, 0.05]),
        consequence(conv_users[voucher], ct[voucher] - 30 - rng.exponential(25 * 60, voucher.sum()),
                    "affiliates", "awin", "affiliate", "voucher_codes", [0.50, 0.45, 0.05]),
        consequence(org_users, org_secs, "organic", org_src,
                    np.where(org_src == "(direct)", "(none)", "organic"), None, [0.50, 0.45, 0.05]),
    ]
    touches = pd.concat([touches, *extra], ignore_index=True)
    touches = touches[(touches["secs"] >= 0) & (touches["secs"] < end_s)].reset_index(drop=True)

    # ---- spend rows for the demand-driven costs ----------------------------
    bt = touches[touches["channel"] == "paid_search_brand"]
    brand_spend = (bt.assign(day=(bt["secs"] // DAY).astype(int)).groupby(["day", "geo"]).size()
                   .rename("clicks").reset_index())
    brand_spend["channel"] = "paid_search_brand"
    brand_spend["spend"] = brand_spend["clicks"] * BRAND_CPC * rng.lognormal(0, 0.05, len(brand_spend))
    brand_spend["impressions"] = np.round(brand_spend["clicks"] / 0.35)
    spend = pd.concat([*spend_frames, brand_spend], ignore_index=True)
    # voucher sites are paid a commission on every sale they touch
    vu = conv_users[voucher]
    comm = (pd.DataFrame({"day": (conv_time[vu] // DAY).astype(int), "geo": u_geo[vu]})
            .groupby(["day", "geo"]).size().rename("n").reset_index())
    spend = spend.merge(comm.assign(channel="affiliates"), on=["day", "geo", "channel"], how="left")
    spend["spend"] += spend["n"].fillna(0) * VOUCHER_COMMISSION
    spend = spend.drop(columns="n")

    # ---- write: daily_spend --------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    spend["date"] = (START + pd.to_timedelta(spend["day"], unit="D")).dt.strftime("%Y-%m-%d")
    spend["geo"] = np.array(GEO_NAMES)[spend["geo"]]
    spend["spend"] = spend["spend"].round(2)
    spend[["impressions", "clicks"]] = spend[["impressions", "clicks"]].astype(int)
    spend = spend.sort_values(["date", "channel", "geo"])
    spend[["date", "channel", "geo", "spend", "impressions", "clicks"]].to_csv(out / "daily_spend.csv", index=False)

    # ---- write: conversions ------------------------------------------------------
    uid = pd.Series(np.arange(n_users)).map(lambda i: f"u{i:07d}").to_numpy()
    trial = pd.DataFrame({
        "user_id": uid[conv_users], "secs": ct, "conversion_type": "trial",
        "plan": None, "revenue": 0.0, "geo": np.array(GEO_NAMES)[u_geo[conv_users]],
    })
    pays = rng.random(n_conv) < PAID_RATE
    paid_secs = ct + 30 * DAY + rng.uniform(0, 6 * 3600, n_conv)
    pays &= paid_secs < end_s
    plan = rng.choice(list(PLANS), n_conv, p=PLAN_P)
    paid = pd.DataFrame({
        "user_id": uid[conv_users][pays], "secs": paid_secs[pays], "conversion_type": "paid",
        "plan": plan[pays], "revenue": pd.Series(plan[pays]).map(PLANS).to_numpy(),
        "geo": np.array(GEO_NAMES)[u_geo[conv_users]][pays],
    })
    conv = pd.concat([trial, paid]).sort_values("secs").reset_index(drop=True)
    conv.insert(0, "conversion_id", [f"c{i:07d}" for i in range(len(conv))])
    conv["conversion_ts"] = ts(conv["secs"].to_numpy())
    conv[["conversion_id", "user_id", "conversion_ts", "conversion_type", "plan", "revenue", "geo"]].to_csv(
        out / "conversions.csv", index=False)

    # ---- write: app_installs -----------------------------------------------------
    app = touches[touches["channel"] == "app_install_ads"]
    app = app[rng.random(len(app)) < 0.22]
    ad_inst = pd.DataFrame({
        "user": app["user"].to_numpy(), "secs": app["secs"].to_numpy() + rng.exponential(2 * 3600, len(app)),
        "platform": np.where(app["utm_campaign"] == "app_ios", "ios", "android"),
        "network": app["utm_source"].map(APP_NETWORK).to_numpy(),
    })
    org = conv_users[rng.random(n_conv) < 0.12]
    org_inst = pd.DataFrame({
        "user": org, "secs": conv_time[org] + rng.exponential(DAY, len(org)),
        "platform": rng.choice(["ios", "android"], len(org), p=[0.55, 0.45]), "network": "organic",
    })
    inst = pd.concat([ad_inst, org_inst]).sort_values("secs").drop_duplicates("user")
    inst = inst[(inst["secs"] >= 0) & (inst["secs"] < end_s)].reset_index(drop=True)
    att = np.where(inst["platform"] == "ios", rng.random(len(inst)) < ATT_OPT_IN, True)
    hidden = (inst["network"] != "organic") & ~att
    inst["attributed_network"] = np.where(hidden, "unattributed", inst["network"])
    inst["att_consent"] = att
    inst["install_id"] = [f"i{i:07d}" for i in range(len(inst))]
    inst["user_id"] = uid[inst["user"]]
    inst["install_ts"] = ts(inst["secs"].to_numpy())
    inst["geo"] = np.array(GEO_NAMES)[u_geo[inst["user"]]]
    inst[["install_id", "user_id", "install_ts", "platform", "att_consent", "attributed_network", "geo"]].to_csv(
        out / "app_installs.csv", index=False)

    # ---- write: touchpoints (consented users only, with a few duplicate rows) ----
    seen = touches[u_consent[touches["user"].to_numpy()]].sort_values("secs").reset_index(drop=True)
    seen.insert(0, "touch_id", [f"t{i:08d}" for i in range(len(seen))])
    seen["user_id"] = uid[seen["user"]]
    seen["touch_ts"] = ts(seen["secs"].to_numpy())
    seen["geo"] = np.array(GEO_NAMES)[seen["geo"]]
    cols = ["touch_id", "user_id", "touch_ts", "touch_type", "utm_source", "utm_medium", "utm_campaign", "device", "geo"]
    dupes = seen.sample(frac=0.005, random_state=SEED)
    pd.concat([seen, dupes]).sort_values("touch_ts", kind="stable")[cols].to_csv(out / "touchpoints.csv", index=False)

    # ---- write: geo_test ----------------------------------------------------------
    pd.DataFrame({
        "geo": GEO_NAMES,
        "test_group": ["test" if g in TEST_GEOS else "control" for g in GEO_NAMES],
        "test_channel": "paid_social",
        "test_start": TEST_START.strftime("%Y-%m-%d"),
        "test_end": (TEST_END - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    }).to_csv(out / "geo_test.csv", index=False)

    # ---- truth ---------------------------------------------------------------------
    m = mask[conv_users]
    n_causes = np.array([(x).bit_count() for x in m])
    total_spend = spend.groupby("channel")["spend"].sum()
    value_per_trial = PAID_RATE * float(np.dot(list(PLANS.values()), PLAN_P))
    lines = [
        "# TRUE channel effects. Do not open until the plan says so (day 8).",
        "# incremental_trials: trials that would not have happened without the channel.",
        "# shared_credit_trials: where several causes were present, the trial is split equally.",
        f"total_trials: {n_conv}",
        f"trials_from_users_without_tracking_consent: {int((~u_consent[conv_users]).sum())}",
        f"value_per_trial_gbp: {value_per_trial:.2f}  # trial-to-paid rate x average first-year revenue",
        "channels:",
    ]
    for i, name in enumerate(CAUSES):
        bit = 1 << i
        incr = int((m == bit).sum())
        shared = float(((m & bit) > 0).astype(float).__truediv__(n_causes).sum())
        lines.append(f"  {name}:")
        lines.append(f"    incremental_trials: {incr}")
        lines.append(f"    shared_credit_trials: {shared:.0f}")
        lines.append(f"    shared_credit_share: {shared / n_conv:.4f}")
        if name != "baseline":
            sp = float(total_spend[name])
            lines.append(f"    spend_gbp: {sp:.0f}")
            lines.append(f"    incremental_cost_per_trial_gbp: {sp / max(incr, 1):.2f}")
            lines.append(f"    incremental_roi: {incr * value_per_trial / sp:.2f}  # value per GBP spent")
    lines += [
        "  paid_search_brand:",
        "    incremental_trials: 0",
        f"    spend_gbp: {float(total_spend['paid_search_brand']):.0f}",
        "    note: brand clicks are made by people who had already decided; they cause nothing here.",
        "  organic:",
        "    incremental_trials: 0",
        "    note: organic and direct visits are a symptom of intent (see baseline), not a cause.",
    ]
    cg, cd = u_geo[conv_users], conv_time[conv_users] // DAY
    in_window = (cd >= t0) & (cd < t1) & ~np.isin(cg, test_geo_idx)
    social_only = (m == (1 << 2))
    lines += [
        "geo_test:",
        "  channel: paid_social",
        f"  test_regions: {TEST_GEOS}",
        f"  window: {TEST_START.date()} to {(TEST_END - pd.Timedelta(days=1)).date()}",
        f"  true_share_of_trials_incremental_to_paid_social: {social_only[in_window].mean():.4f}",
        "  note: measured in control regions during the window. Switching paid social off should cut",
        "    trials by about this share, arriving gradually because of the lag between ad and trial.",
        "built_in_traps:",
        "  - Brand search and voucher affiliates are clicked just before conversion by people who were converting anyway.",
        "  - Voucher sites are paid commission on every sale they touch, so their spend follows sales.",
        "  - Display and paid social work mostly through impressions, which click-only models ignore.",
        "  - Paid social and display act slowly (5 to 7 day mean lag); generic search acts within a day.",
        f"  - {1 - CONSENT_RATE:.0%} of users decline tracking: their conversions exist but their paths do not.",
        f"  - Only {ATT_OPT_IN:.0%} of iOS installs allow tracking; the rest of the ad-driven ones show as unattributed.",
        "  - Spend rises with seasonal demand, so spend and conversions correlate even where ads do nothing.",
        "  - Touchpoints contain 0.5% duplicate rows and some touches after the conversion.",
        "response_curves:",
        "  note: touches = k * spend ** gamma per region per day; gamma below 1 means diminishing returns.",
    ]
    for name, cfg in DRIVEN.items():
        lines.append(f"  {name}: {{gamma: {cfg['gamma']}, mean_lag_days: {cfg['lag']}}}")
    truth_path.write_text("\n".join(lines) + "\n")

    print(f"users simulated: {n_users:,}  trials: {n_conv:,}  paid: {int(pays.sum()):,}")
    print(f"touchpoint rows: {len(seen) + len(dupes):,}  installs: {len(inst):,}  spend rows: {len(spend):,}")
    print(f"written to {out}/ (truth in {truth_path}: don't peek yet)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=root / "data" / "raw")
    args = p.parse_args()
    main(args.out, Path(__file__).with_name("truth.yml"))
