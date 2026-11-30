"""Synthetic stand-in for the Kaggle electronics-store event log.

Why this exists
---------------
The real dataset cannot be committed to this repository (Infotact guidelines) and was
not available when the pipeline was finished. To develop and test every step end to
end, this module generates an event log with the **same columns and conventions** as
the Kaggle file::

    event_time, event_type, product_id, category_id, category_code, brand,
    price, user_id, user_session

Everything about the generated customers (purchase rates, churn, prices, seasonality)
is *invented*. Results computed from it demonstrate that the code works; they say
nothing about real shoppers. Re-run the pipeline on the real ``events.csv`` for real
results.

The generator deliberately injects the kinds of dirt a real log has - duplicated rows,
zero / negative prices, missing brands, categories and sessions - so the cleaning step
has something to do.

Customer behaviour follows a BG/NBD-style process (each customer purchases at their own
Poisson rate and may "drop out" after any purchase) plus a Black-Friday / Christmas
acquisition bump and a weaker-retaining Black-Friday cohort. Because the purchase
process resembles the BG/NBD model, the model's fit on this data is optimistic and is
not evidence about real-data fit.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pandas as pd

BLACK_FRIDAY = pd.Timestamp("2020-11-27")
CHRISTMAS_PEAK = pd.Timestamp("2020-12-18")

# (category_code, median price, log-sigma, sampling weight)
CATEGORIES = [
    ("electronics.smartphone", 320.0, 0.65, 0.20),
    ("electronics.audio.headphone", 55.0, 0.70, 0.15),
    ("electronics.video.tv", 480.0, 0.60, 0.07),
    ("electronics.tablet", 260.0, 0.55, 0.05),
    ("computers.notebook", 720.0, 0.50, 0.07),
    ("computers.peripherals.mouse", 22.0, 0.55, 0.08),
    ("computers.peripherals.keyboard", 38.0, 0.60, 0.05),
    ("computers.components.videocards", 410.0, 0.50, 0.03),
    ("appliances.kitchen.blender", 45.0, 0.55, 0.06),
    ("appliances.kitchen.washer", 380.0, 0.45, 0.04),
    ("appliances.environment.vacuum", 130.0, 0.60, 0.07),
    ("appliances.personal.hair_dryer", 28.0, 0.50, 0.05),
    ("accessories.bag", 24.0, 0.45, 0.04),
    ("auto.accessories.player", 70.0, 0.50, 0.04),
]
BRANDS = [
    "samsung", "apple", "xiaomi", "huawei", "sony", "lg", "bosch", "philips",
    "lenovo", "asus", "hp", "acer", "jbl", "logitech", "canon", "dell", "oppo",
]


def _uuid_strings(rng: np.random.Generator, n: int) -> np.ndarray:
    hi = rng.integers(0, 2**62, size=n, dtype=np.int64)
    lo = rng.integers(0, 2**62, size=n, dtype=np.int64)
    return np.array([str(uuid.UUID(int=(int(h) << 64) | int(l))) for h, l in zip(hi, lo)])


def _build_catalog(rng: np.random.Generator, n_products: int = 520) -> pd.DataFrame:
    weights = np.array([c[3] for c in CATEGORIES])
    weights = weights / weights.sum()
    cat_idx = rng.choice(len(CATEGORIES), size=n_products, p=weights)
    medians = np.array([CATEGORIES[i][1] for i in cat_idx])
    sigmas = np.array([CATEGORIES[i][2] for i in cat_idx])
    price = np.round(medians * np.exp(rng.normal(0, 1, n_products) * sigmas), 2).clip(min=3.0)
    cat_code = np.array([CATEGORIES[i][0] for i in cat_idx], dtype=object)
    brand = rng.choice(BRANDS, size=n_products).astype(object)
    brand[rng.random(n_products) < 0.12] = None
    cat_code[rng.random(n_products) < 0.07] = None
    return pd.DataFrame(
        {
            "product_id": 1_515_966_000_000_000_000 + rng.permutation(n_products) * 104_729,
            "category_id": 2_053_013_550_000_000_000 + cat_idx * 1_000_003,
            "category_code": cat_code,
            "brand": brand,
            "price": price,
            "cat_idx": cat_idx,
        }
    )


def _acquisition_days(rng: np.random.Generator, n: int, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    days = np.arange(0, (end - start).days + 1)
    d_bf = (BLACK_FRIDAY - start).days
    d_xm = (CHRISTMAS_PEAK - start).days
    w = (1 + 0.004 * days) * (1 + 1.4 * np.exp(-(((days - d_bf) / 5.0) ** 2)))
    w = w * (1 + 0.5 * np.exp(-(((days - d_xm) / 10.0) ** 2)))
    return rng.choice(days, size=n, p=w / w.sum())


def _time_of_day_seconds(rng: np.random.Generator, n: int) -> np.ndarray:
    hours = rng.choice(24, size=n, p=_HOUR_PROFILE)
    return hours * 3600 + rng.integers(0, 3600, size=n)


_HOUR_PROFILE = np.array(
    [1, 1, 1, 1, 1, 2, 3, 5, 6, 7, 7, 7, 7, 7, 7, 7, 7, 8, 9, 10, 10, 9, 6, 3], dtype=float
)
_HOUR_PROFILE = _HOUR_PROFILE / _HOUR_PROFILE.sum()


def generate_synthetic_events(
    n_buyers: int = 11_000,
    n_browsers: int = 36_000,
    start: str = "2020-09-01",
    end: str = "2021-02-14",
    seed: int = 42,
) -> pd.DataFrame:
    """Build the synthetic event log (see module docstring)."""
    rng = np.random.default_rng(seed)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    n_days = (end_ts - start_ts).total_seconds() / 86400.0

    catalog = _build_catalog(rng)
    cat_groups = {
        c: catalog.index[catalog["cat_idx"] == c].to_numpy() for c in range(len(CATEGORIES))
    }
    cat_weights = np.array([c[3] for c in CATEGORIES])
    cat_weights = cat_weights / cat_weights.sum()
    price_rank = {}
    for c, idx in cat_groups.items():
        order = catalog.loc[idx, "price"].rank(method="first").to_numpy()
        price_rank[c] = (order - 1) / max(len(idx) - 1, 1)

    # --- customers -------------------------------------------------------------------
    user_ids = 1_515_915_625_000_000_000 + rng.permutation(n_buyers + n_browsers) * 7_919
    buyer_ids, browser_ids = user_ids[:n_buyers], user_ids[n_buyers:]

    acq_day = _acquisition_days(rng, n_buyers, start_ts, end_ts.normalize())
    acq_sec = _time_of_day_seconds(rng, n_buyers)
    acq_t = acq_day + acq_sec / 86400.0  # days since start
    acq_t = np.minimum(acq_t, n_days - 1e-3)

    # BG/NBD-style heterogeneity (per-week purchase rate, dropout probability).
    r, alpha, a, b = 0.55, 9.0, 0.8, 2.4
    lam_week = rng.gamma(r, 1.0 / alpha, n_buyers)
    lam_day = lam_week / 7.0
    in_bf_window = np.abs(acq_t - (BLACK_FRIDAY - start_ts).days) <= 4
    b_i = np.where(in_bf_window, b * 0.55, b)  # promo-acquired customers churn faster
    p_drop = rng.beta(a, b_i)
    quant = rng.beta(2.0, 2.0, n_buyers)  # preferred price quantile
    n_items_base = rng.random(n_buyers)

    # --- simulate purchase times -------------------------------------------------------
    orders: list[tuple[int, float]] = []  # (buyer index, time in days)
    alive_until = np.full(n_buyers, n_days)
    for i in range(n_buyers):
        t = acq_t[i]
        orders.append((i, t))
        while True:
            if rng.random() < p_drop[i]:
                alive_until[i] = t
                break
            t += rng.exponential(1.0 / lam_day[i]) if lam_day[i] > 0 else np.inf
            if t > n_days:
                break
            orders.append((i, t))
    # Black-Friday / Christmas extra purchases from customers still around.
    for day, prob in (((BLACK_FRIDAY - start_ts).days + 0.6, 0.05), ((CHRISTMAS_PEAK - start_ts).days + 0.5, 0.03)):
        eligible = np.where((acq_t < day) & (alive_until >= day))[0]
        hit = eligible[rng.random(len(eligible)) < prob]
        orders.extend((int(i), float(day + rng.uniform(-0.2, 0.2))) for i in hit)

    order_buyer = np.array([o[0] for o in orders])
    order_t = np.array([o[1] for o in orders])
    order_session = _uuid_strings(rng, len(orders))

    # --- events ------------------------------------------------------------------------
    rows: list[tuple] = []
    base = start_ts.value // 10**9

    def add(sec: float, etype: str, prod_row: int, uid: int, sess: str | None) -> None:
        rows.append((base + int(sec), etype, prod_row, uid, sess))

    for k in range(len(orders)):
        i, t_days = order_buyer[k], order_t[k]
        uid, sess = int(buyer_ids[i]), order_session[k]
        t_sec = t_days * 86400.0
        n_items = 1 + min(int(rng.poisson(0.35 + 0.5 * n_items_base[i] ** 3)), 3)
        for _ in range(n_items):
            c = rng.choice(len(CATEGORIES), p=cat_weights)
            idx = cat_groups[c]
            aff = np.exp(-((price_rank[c] - quant[i]) ** 2) / (2 * 0.25**2))
            prod = int(rng.choice(idx, p=aff / aff.sum()))
            for _v in range(1 + int(rng.poisson(1.4))):
                add(t_sec - rng.uniform(300, 2400), "view", prod, uid, sess)
            add(t_sec - rng.uniform(30, 300), "cart", prod, uid, sess)
            if rng.random() < 0.05:
                add(t_sec - rng.uniform(10, 30), "remove_from_cart", prod, uid, sess)
                add(t_sec - rng.uniform(1, 10), "cart", prod, uid, sess)
            add(t_sec + rng.uniform(0, 20), "purchase", prod, uid, sess)

    # Browsing-only sessions: by buyers (before / after buying) and by non-buyers.
    def browse(uid: int, t_start_days: float) -> None:
        sess = str(uuid.UUID(int=int(rng.integers(0, 2**62)) << 64 | int(rng.integers(0, 2**62))))
        t_sec = t_start_days * 86400.0
        for _v in range(2 + int(rng.poisson(2.0))):
            c = rng.choice(len(CATEGORIES), p=cat_weights)
            prod = int(rng.choice(cat_groups[c]))
            add(t_sec, "view", prod, uid, sess)
            t_sec += rng.uniform(20, 300)
            if rng.random() < 0.08:
                add(t_sec, "cart", prod, uid, sess)
                t_sec += rng.uniform(10, 60)

    for i in range(n_buyers):
        for _s in range(int(rng.poisson(1.2))):
            browse(int(buyer_ids[i]), float(rng.uniform(0, n_days - 0.05)))
    for uid in browser_ids:
        first = float(rng.uniform(0, n_days - 0.05))
        for s in range(1 + int(rng.poisson(0.7))):
            browse(int(uid), min(first + s * float(rng.exponential(12.0)), n_days - 0.05))

    ev = pd.DataFrame(rows, columns=["ts", "event_type", "prod_row", "user_id", "user_session"])
    ev = ev.merge(catalog, left_on="prod_row", right_index=True, how="left")
    ev["event_time"] = (
        pd.to_datetime(ev["ts"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S") + " UTC"
    )
    ev["_ts"] = ev["ts"]
    ev = ev.sort_values(["_ts", "user_id"], kind="stable").reset_index(drop=True)
    out = ev[
        ["event_time", "event_type", "product_id", "category_id", "category_code", "brand", "price", "user_id", "user_session"]
    ].copy()

    # --- realistic dirt ----------------------------------------------------------------
    n = len(out)
    is_purchase = (out["event_type"] == "purchase").to_numpy()
    zero_price = is_purchase & (rng.random(n) < 0.003)
    neg_price = is_purchase & (rng.random(n) < 0.001)
    out.loc[zero_price, "price"] = 0.0
    out.loc[neg_price, "price"] = -out.loc[neg_price, "price"]
    miss_sess = (~is_purchase) & (rng.random(n) < 0.015)
    out.loc[miss_sess, "user_session"] = None
    dup_rows = out.sample(frac=0.004, random_state=seed)
    out = pd.concat([out, dup_rows]).sort_index(kind="stable").reset_index(drop=True)
    return out


def write_synthetic_events(path: str | Path, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_events(**kwargs)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":  # pragma: no cover
    import argparse

    from .config import SYNTHETIC_PATH

    parser = argparse.ArgumentParser(description="Generate the synthetic demo event log.")
    parser.add_argument("--out", default=str(SYNTHETIC_PATH))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    p = write_synthetic_events(args.out, seed=args.seed)
    print(f"Wrote {p}")
