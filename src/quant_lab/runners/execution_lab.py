"""Compare three simulated parent buys on the very same BTCUSDT USD-M recording."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_lab.config import REPORTS_DIR
from quant_lab.data.execution_tape import load_tape
from quant_lab.execution_report import write_report
from quant_lab.execution_replay import (
    ALGORITHMS, HORIZON, MARKOUT, ExecutionConfig, MissingData, ParentOrder, lots,
)
from quant_lab.runners.record_execution import DATABASE

OUTPUT = REPORTS_DIR / "execution_lab"


def local_time(ms):
    return pd.to_datetime(ms, unit="ms", utc=True).tz_convert("Asia/Shanghai").isoformat()


def replay(tape, cfg):
    first = (tape.start + 59999) // 60000 * 60000
    metrics, orders, fills, audit = [], [], [], []
    for i, start in enumerate(range(first, tape.end - HORIZON - MARKOUT + 1, HORIZON)):
        key = dict(window=i + 1, start_cn=local_time(start), segment="first_hour" if i < 12 else "later")
        try:
            tape.validate(start)
            parents = [ParentOrder(tape, start, name, cfg) for name in ALGORITHMS]
            results = [parent.run() for parent in parents]
        except MissingData as exc:
            audit.append(dict(**key, start_ms=start, status="excluded", reason=str(exc)))
            continue
        complete = all(r["complete"] for r in results)
        status = "complete" if complete else "partial"
        audit.append(dict(**key, start_ms=start, status=status, reason="" if complete else "depth_limit"))
        for parent, row in zip(parents, results, strict=True):
            metrics.append(dict(**key, paired_complete=complete, **row))
            orders.extend(dict(**key, **order) for order in parent.orders)
            fills.extend(dict(**key, **fill) for fill in parent.fills)
    return tuple(pd.DataFrame(rows) for rows in (metrics, orders, fills, audit))


def summarize(metrics):
    rows = []
    for sample, take in (("all", metrics), ("paired", metrics[metrics.paired_complete])):
        for segment in ("total", "first_hour", "later"):
            chosen = take if segment == "total" else take[take.segment == segment]
            for name, group in chosen.groupby("algorithm", sort=False):
                rows.append(dict(
                    sample=sample, segment=segment, algorithm=name, windows=len(group),
                    completed=int(group.complete.sum()), fill_pct=100 * group.filled_btc.sum() / group.target_btc.sum(),
                    maker_pct=100 * group.maker_btc.sum() / group.filled_btc.sum() if group.filled_btc.sum() else np.nan,
                    fills=int(group.fills.sum()), mean_is_bps=group.shortfall_bps.mean(),
                    median_is_bps=group.shortfall_bps.median(), p95_is_bps=group.shortfall_bps.quantile(.95),
                    mean_is_usdt=group.shortfall_usdt.mean(),
                    **{col: group[col].mean() for col in (
                        "slippage_bps", "timing_bps", "spread_bps", "sweep_bps", "fee_bps", "opportunity_bps",
                        "no_fee_is_bps", "adverse_1s_bps", "adverse_5s_bps", "markout_cost_5s_bps")}))
    return pd.DataFrame(rows)


def paired_deltas(metrics):
    rows = []
    for _, group in metrics.groupby("window"):
        by_name = group.set_index("algorithm")
        candidate = by_name.loc["OBI"]
        rows.append(dict(window=candidate.window, start_cn=candidate.start_cn, segment=candidate.segment,
                         paired_complete=candidate.paired_complete,
                         split_complete=bool(candidate.complete and by_name.loc["TWAP", "complete"]),
                         **{f"obi_minus_{label}_{col}": candidate[col] - by_name.loc[base, col]
                            for base, label in (("Taker", "taker"), ("TWAP", "twap"))
                            for col in ("shortfall_bps", "no_fee_is_bps", "fee_bps", "shortfall_usdt")}))
    return pd.DataFrame(rows)


def split_analysis(metrics, fills, deltas, cfg):
    """Use all same-quantity TWAP/OBI pairs, independent of one-shot book capacity."""
    pairs = deltas[deltas.split_complete]
    rows = []
    maker = fills[(fills.algorithm == "OBI") & (fills.liquidity == "maker")]
    maker_weight = (maker.price * maker.qty_btc / maker.arrival_mid).groupby(maker.window).sum()
    for name in ("total", "first_hour", "later"):
        part = pairs if name == "total" else pairs[pairs.segment.eq(name)]
        if part.empty:
            continue
        qty = metrics.loc[metrics.window.isin(part.window), "target_btc"].iloc[0]
        share = maker_weight.reindex(part.window, fill_value=0.).mean() / qty
        price = part.obi_minus_twap_no_fee_is_bps.mean()
        # With a common taker fee, only the passive notional receives a discount.
        same_fee = price * (1 + cfg.taker_bps / 10000)
        delta = part.obi_minus_twap_shortfall_bps
        expected = same_fee - share * (cfg.taker_bps - cfg.maker_bps)
        if not np.isclose(expected, delta.mean(), atol=1e-8):
            raise ValueError("Maker discount did not reconcile")
        rows.append(dict(segment=name, windows=len(part), cheaper=int(delta.lt(-1e-9).sum()),
                         tied=int(delta.abs().le(1e-9).sum()), dearer=int(delta.gt(1e-9).sum()),
                         price_delta_bps=price, fee_delta_bps=part.obi_minus_twap_fee_bps.mean(),
                         is_delta_bps=delta.mean(), is_delta_usdt=part.obi_minus_twap_shortfall_usdt.mean(),
                         maker_discount_breakeven_bps=same_fee / share if share > 0 else np.nan))
    return pd.DataFrame(rows)


def child_comparison(orders, fills, paired_windows):
    """Compare same-sized OBI and TWAP decisions at identical times, including their residual fills."""
    decisions = orders[orders.window.isin(paired_windows) & orders.algorithm.eq("OBI") & orders.obi.notna()]
    groups = fills.groupby(["window", "child", "algorithm"])
    rows = []
    for order in decisions.itertuples():
        pair = {}
        for name in ("OBI", "TWAP"):
            group = groups.get_group((order.window, order.child, name))
            if not np.isclose(group.qty_btc.sum(), order.requested_btc, atol=1e-10, rtol=0):
                # The deadline sweep can combine leftovers from several different children.
                break
            pair[name] = group
        if len(pair) != 2:
            continue
        obi, twap = pair["OBI"], pair["TWAP"]
        scale = 10000 / (order.requested_btc * obi.arrival_mid.iloc[0])
        price_diff = ((obi.price * obi.qty_btc).sum() - (twap.price * twap.qty_btc).sum()) * scale
        fee_diff = (obi.fee.sum() - twap.fee.sum()) * scale
        maker = obi.loc[obi.liquidity.eq("maker"), "qty_btc"].sum()
        if order.reason == "obi_cross":
            action = "cross"
        elif order.result in ("post_only_reject", "unseen_queue"):
            action = "rejected_or_unseen"
        elif maker == 0:
            action = "expired"
        else:
            action = "passive_fill"
        rows.append(dict(window=order.window, child=order.child, sent_ms=order.sent_ms,
                         signal_obi=order.obi, action=action, maker_btc=maker,
                         price_delta_bps=price_diff, fee_delta_bps=fee_diff, is_delta_bps=price_diff + fee_diff,
                         adverse_delta_5s_bps=(obi.adverse_5s.sum() - twap.adverse_5s.sum()) * scale))
    return pd.DataFrame(rows, columns=["window", "child", "sent_ms", "signal_obi", "action", "maker_btc",
                                       "price_delta_bps", "fee_delta_bps", "is_delta_bps", "adverse_delta_5s_bps"])


def by_liquidity(fills, paired_windows):
    rows = []
    for (algorithm, kind), group in fills[fills.window.isin(paired_windows)].groupby(["algorithm", "liquidity"]):
        scale = 10000 / (group.qty_btc * group.arrival_mid).sum()
        rows.append(dict(algorithm=algorithm, liquidity=kind, qty_btc=group.qty_btc.sum(), fills=len(group),
                         **{key + "_bps": group[key].sum() * scale
                            for key in ("spread", "sweep", "fee", "adverse_1s", "adverse_5s", "markout_cost_5s")}))
    return pd.DataFrame(rows)


def study(path, run_id, folder, cfg):
    tape, info = load_tape(path, run_id)
    folder.mkdir(parents=True, exist_ok=True)
    metrics, orders, fills, audit = replay(tape, cfg)
    info.update(start_cn=local_time(tape.start), end_cn=local_time(tape.end), config=vars(cfg))
    (folder / "capture.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    pd.DataFrame(tape.gaps, columns=["last_ms", "next_ms", "stream"]).to_csv(folder / "gaps.csv", index=False)
    audit.to_csv(folder / "windows.csv", index=False)
    if metrics.empty:
        raise ValueError("No eligible five-minute windows. See windows.csv and gaps.csv")
    for frame, name in ((orders, "orders"), (fills, "fills"), (metrics, "parents")):
        for col in ("trade_id", "cancel_effective_ms", "signal_uid", "signal_available_ms", "signal_time_ms"):
            if col in frame:
                frame[col] = frame[col].astype("Int64")
        frame.to_csv(folder / f"{name}.csv", index=False)
    summary = summarize(metrics)
    summary.to_csv(folder / "comparison.csv", index=False)
    deltas = paired_deltas(metrics)
    deltas.to_csv(folder / "paired_deltas.csv", index=False)
    split = split_analysis(metrics, fills, deltas, cfg)
    split.to_csv(folder / "split_comparison.csv", index=False)
    complete = set(metrics.loc[metrics.paired_complete, "window"])
    liquidity = by_liquidity(fills, complete)
    liquidity.to_csv(folder / "liquidity.csv", index=False)
    children = child_comparison(orders, fills, complete)
    children.to_csv(folder / "child_pairs.csv", index=False)
    variants = {"base": metrics}
    for name, params in (("double_queue", replace(cfg, queue_multiple=2)),
                         ("slow_150ms", replace(cfg, latency_ms=150))):
        variant, *_ = replay(tape, params)
        variants[name] = variant
        complete.intersection_update(variant.loc[variant.paired_complete, "window"] if len(variant) else [])
    stress = []
    if complete:
        for name, frame in variants.items():
            compared = summarize(frame[frame.window.isin(complete)])
            stress.append(compared[(compared.segment == "total") & (compared["sample"] == "paired")].assign(case=name))
    sensitivity = pd.concat(stress, ignore_index=True) if stress else pd.DataFrame()
    sensitivity.to_csv(folder / "sensitivity.csv", index=False)
    write_report(folder, info, audit, metrics, orders, summary, liquidity, deltas, sensitivity, children, split)
    print(json.dumps(info, indent=2))
    print(summary[summary.segment == "total"][["sample", "algorithm", "windows", "completed", "maker_pct",
                                              "mean_is_bps", "mean_is_usdt", "adverse_5s_bps"]].to_string(index=False))
    print(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DATABASE)
    parser.add_argument("--run-id")
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--btc", type=lots, default=5000)
    parser.add_argument("--maker-bps", type=float, default=2.)
    parser.add_argument("--taker-bps", type=float, default=5.)
    args = parser.parse_args()
    folder = args.report_dir or (OUTPUT / "preview" if args.db.suffix == ".parquet" else OUTPUT)
    study(args.db, args.run_id, folder,
          ExecutionConfig(quantity=args.btc, maker_bps=args.maker_bps, taker_bps=args.taker_bps))


if __name__ == "__main__":
    main()
