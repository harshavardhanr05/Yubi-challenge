"""Derive the golden expected values from explicit textbook formulas.

This script deliberately does NOT import ``illiquidiq``: every number is written out
as the hand calculation shown in each ``hand_calc`` string, so the golden test is an
independent check of the pricing core. Run it to regenerate ``golden_bonds.json``:

    uv run python tests/golden/derive_golden.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path


def street_dirty(flows: list[float], w: float, y: float, f: int) -> float:
    return sum(cf / (1 + y / f) ** (k + w) for k, cf in enumerate(flows))


def bisect_yield(fn, target: float, lo: float = -0.05, hi: float = 5.0) -> float:  # type: ignore[no-untyped-def]
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if fn(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def days(a: date, b: date) -> int:
    return (b - a).days


cases: list[dict[str, object]] = []

# 1. Bullet, semi-annual, 30/360, mid-period. Period 15 Jan -> 15 Jul 2025.
acc1 = 4.0 * 85 / 180  # 30/360 days 15-Jan -> 10-Apr = 2*30 + 25 = 85
w1 = 95 / 180
flows1 = [4.0] * 9 + [104.0]  # Jul-25 .. Jan-30
d1 = street_dirty(flows1, w1, 0.075, 2)
cases.append(
    dict(
        name="bullet_semi_30360",
        spec=dict(issue="2020-01-15", maturity="2030-01-15", coupon=0.08, freq=2, dc="30_360"),
        settle="2025-04-10",
        y=0.075,
        accrued=acc1,
        dirty=d1,
        clean=d1 - acc1,
        hand_calc="AI = 4 * 85/180; w = 95/180; P = sum 4/1.0375^(k+w) + 100/1.0375^(9+w)",
    )
)

# 2. Bullet, annual, ACT/ACT ICMA. Period 30 Jun 2025 -> 30 Jun 2026 (365 days), 140 days accrued.
acc2 = 7.25 * 140 / 365
flows2 = [7.25] * 5 + [107.25]  # Jun-26 .. Jun-31
d2 = street_dirty(flows2, 225 / 365, 0.07, 1)
cases.append(
    dict(
        name="bullet_annual_icma",
        spec=dict(issue="2021-06-30", maturity="2031-06-30", coupon=0.0725, freq=1, dc="ACTACT_ICMA"),
        settle="2025-11-17",
        y=0.07,
        accrued=acc2,
        dirty=d2,
        clean=d2 - acc2,
        hand_calc="AI = 7.25 * 140/365; w = 225/365; annual street discounting",
    )
)

# 3. Zero coupon 5y, ACT/365F annual compounding.
t3 = days(date(2025, 3, 3), date(2029, 3, 1)) / 365
d3 = 100 / 1.078**t3
cases.append(
    dict(
        name="zero_5y",
        spec=dict(issue="2024-03-01", maturity="2029-03-01", coupon=0.0, freq=0, dc="ACT365F"),
        settle="2025-03-03",
        y=0.078,
        accrued=0.0,
        dirty=d3,
        clean=d3,
        macaulay=t3,
        hand_calc="T = 1459/365; P = 100/1.078^T; D_mac = T",
    )
)

# 4. Month-end issue with EOM, quarterly ICMA. Period 30 Apr -> 31 Jul 2025 (92 days), 46 accrued.
flows4 = [2.0] * 18 + [102.0]  # Jul-25 .. Jan-30 = 19 flows
d4 = street_dirty(flows4, 0.5, 0.08, 4)
cases.append(
    dict(
        name="eom_quarterly_icma",
        spec=dict(issue="2025-01-31", maturity="2030-01-31", coupon=0.08, freq=4, dc="ACTACT_ICMA"),
        settle="2025-06-15",
        y=0.08,
        accrued=1.0,
        dirty=d4,
        clean=d4 - 1.0,
        schedule_head=["2025-01-31", "2025-04-30", "2025-07-31", "2025-10-31", "2026-01-31"],
        hand_calc="EOM dates 30 Apr, 31 Jul, 31 Oct; AI = 2 * 46/92 = 1; w = 0.5",
    )
)

# 5. Leap-year accrual across 29 Feb under ACT/ACT ISDA, semi-annual 9%.
yf_full = 17 / 365 + 166 / 366  # 15 Dec 2023 -> 15 Jun 2024
acc5 = 9.0 * (17 / 365 + 74 / 366)  # 15 Dec 2023 -> 15 Mar 2024
cpn5 = 9.0 * yf_full
w5 = (92 / 366) / yf_full


# later coupons: ISDA fractions per period (15 Jun -> 15 Dec etc.)
def isda(a: date, b: date) -> float:
    tot, cur = 0.0, a
    while cur < b:
        nxt = min(date(cur.year + 1, 1, 1), b)
        tot += days(cur, nxt) / (366 if cur.year % 4 == 0 else 365)
        cur = nxt
    return tot


sched5 = [date(2023, 12, 15)] + [date(2024 + (m // 12), m % 12 + 1, 15) for m in range(5, 5 + 6 * 10, 6)]
cpns5 = [9.0 * isda(a, b) for a, b in zip(sched5, sched5[1:], strict=False)]
flows5 = cpns5[:-1] + [cpns5[-1] + 100.0]
d5 = street_dirty(flows5, w5, 0.085, 2)
cases.append(
    dict(
        name="leap_isda",
        spec=dict(issue="2023-12-15", maturity="2028-12-15", coupon=0.09, freq=2, dc="ACTACT_ISDA"),
        settle="2024-03-15",
        y=0.085,
        accrued=acc5,
        dirty=d5,
        clean=d5 - acc5,
        first_coupon=cpn5,
        hand_calc="AI = 9*(17/365 + 74/366); coupon = 9*(17/365 + 166/366)",
    )
)

# 6. Short first coupon, ICMA semi 8%: 1 Jun -> 15 Sep 2025 (106 days) in notional 15 Mar -> 15 Sep (184).
acc6 = 4.0 * 30 / 184
first6 = 4.0 * 106 / 184
flows6 = [first6] + [4.0] * 4 + [104.0]  # Sep-25 + Mar-26..Sep-27 + Mar-28
d6 = street_dirty(flows6, 76 / 184, 0.08, 2)
cases.append(
    dict(
        name="short_first_coupon",
        spec=dict(issue="2025-06-01", maturity="2028-03-15", coupon=0.08, freq=2, dc="ACTACT_ICMA"),
        settle="2025-07-01",
        y=0.08,
        accrued=acc6,
        dirty=d6,
        clean=d6 - acc6,
        first_coupon=first6,
        hand_calc="first = 4 * 106/184; AI = 4 * 30/184; w = 76/184",
    )
)

# 7. Amortising 33.33 / 33.33 / 33.34, annual ICMA 9%.
acc7 = 9.0 * 184 / 365
flows7 = [9.0 + 33.33, 0.09 * 66.67 + 33.33, 0.09 * 33.34 + 33.34]
d7 = street_dirty(flows7, 181 / 365, 0.09, 1)
cases.append(
    dict(
        name="amortising_3",
        spec=dict(
            issue="2024-03-15",
            maturity="2027-03-15",
            coupon=0.09,
            freq=1,
            dc="ACTACT_ICMA",
            amortization=[["2025-03-15", 0.3333], ["2026-03-15", 0.3333], ["2027-03-15", 0.3334]],
        ),
        settle="2024-09-15",
        y=0.09,
        accrued=acc7,
        dirty=d7,
        clean=d7 - acc7,
        hand_calc="coupons on outstanding 100, 66.67, 33.34; AI = 9 * 184/365; w = 181/365",
    )
)

# 8. Settlement on a coupon date: par bond at its own coupon yield prices at 100.
cases.append(
    dict(
        name="settle_on_coupon",
        spec=dict(issue="2020-01-15", maturity="2030-01-15", coupon=0.08, freq=2, dc="30_360"),
        settle="2025-07-15",
        y=0.08,
        accrued=0.0,
        dirty=100.0,
        clean=100.0,
        hand_calc="AI = 0; w = 1; par bond at coupon yield = 100",
    )
)

# 9. Inside the record window (15 days): settle 5 Jul, coupon 15 Jul excluded, AI negative.
w9 = 10 / 180
acc9 = -4.0 * 10 / 180
# remaining: Jul-25 (coupon dropped), Jan-26 .. Jul-29 (8 coupons), Jan-30 (104)
d9 = street_dirty([0.0] + [4.0] * 8 + [104.0], w9, 0.075, 2)
cases.append(
    dict(
        name="record_window",
        spec=dict(
            issue="2020-01-15", maturity="2030-01-15", coupon=0.08, freq=2, dc="30_360", record_days=15
        ),
        settle="2025-07-05",
        y=0.075,
        accrued=acc9,
        dirty=d9,
        clean=d9 - acc9,
        hand_calc="ex-coupon: AI = -4 * 10/180; Jul-25 coupon dropped; w = 10/180",
    )
)

# 10. Distressed: 10y 30/360 semi 9% bond priced at 25 clean, settle on a coupon date.
flows10 = [4.5] * 13 + [104.5]  # 2025-07-15 -> 14 remaining semis to 2032-07-15
y10 = bisect_yield(lambda y: street_dirty(flows10, 1.0, y, 2), 25.0)
cases.append(
    dict(
        name="distressed_25",
        spec=dict(issue="2022-07-15", maturity="2032-07-15", coupon=0.09, freq=2, dc="30_360"),
        settle="2025-07-15",
        clean_target=25.0,
        yield_expected=y10,
        hand_calc="bisection on street price = 25; spread far above 1,000 bp",
    )
)

out = Path(__file__).with_name("golden_bonds.json")
out.write_text(json.dumps(cases, indent=2) + "\n")
print(f"wrote {len(cases)} golden bonds to {out}")
