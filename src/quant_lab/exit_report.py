"""Offline presentation of the pre-registered exit experiment."""
from __future__ import annotations

import numpy as np


def plot_diagnostics(trades, diag, path):
    from matplotlib import font_manager, rc_context
    from matplotlib.figure import Figure

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
                 if f in fonts), "DejaVu Sans")
    ink = "#18324b"
    with rc_context({"font.family": font, "axes.unicode_minus": False, "text.color": ink,
                     "axes.labelcolor": ink, "axes.edgecolor": "#dae4ec",
                     "xtick.color": "#476074", "ytick.color": "#476074",
                     "axes.spines.top": False, "axes.spines.right": False}):
        fig = Figure(figsize=(14, 9.6), facecolor="#f7fafd")
        scatter, mae, timing, post = fig.subplots(2, 2).flat
        fig.subplots_adjust(left=.065, right=.969, bottom=.08, top=.84, wspace=.18, hspace=.38)
        fig.text(.065, .938, "三币永续 CTA   /   出场与利润回吐", size=20, weight="bold")
        fig.text(.065, .895, "BTC、ETH、SOL    ·    原策略全退    ·    4h 标记价    ·    1R = 入场数量绝对值 × 3 × ATR"
                 "    |    蓝色 IS 用于诊断，橙色 OOS 仅作留出展示", size=11)
        winners = trades[trades.realized_R > 0]
        bins_mae = np.linspace(min(-1.1, trades.mae_R.min()), 0, 26)
        bins_bars = np.linspace(0, winners.bars_to_mfe.max()+1, 21)
        bins_post = np.linspace(0, trades.post_stop_48h_favorable_R.max()+.01, 23)
        for seg, color in (("IS", "#176dbb"), ("OOS", "#d8722a")):
            sub = trades[trades.segment == seg]
            win = sub.realized_R > 0
            scatter.scatter(sub.mfe_R, sub.realized_R, s=20, alpha=.6, color=color,
                            linewidths=0, label=f"{seg}  ·  {len(sub)} 笔")
            mae.hist(sub.loc[~win, "mae_R"], bins_mae, color=color, alpha=.43, label=seg+" 亏损")
            mae.hist(sub.loc[win, "mae_R"], bins_mae, color=color, histtype="step",
                     linewidth=1.8, label=seg+" 盈利")
            timing.hist(sub.loc[win, "bars_to_mfe"], bins_bars, color=color, alpha=.6, label=seg)
            post.hist(sub.post_stop_48h_favorable_R.dropna(), bins_post, color=color, alpha=.6, label=seg)
        scatter.plot([0, trades.mfe_R.max()], [0, trades.mfe_R.max()], "--",
                     color="#62778a", lw=1.2, label="无回吐  y = x")
        mae.axvline(-1, ls="--", color="#a43950", lw=1.5, label="初始止损 -1R")
        q = diag["winners_giveback_fraction"]
        timing.text(.97, .74, "IS 盈利单回吐比例\nP25 / P50 / P75\n" +
                    "  /  ".join(f"{x:.1%}" for x in q.values()),
                    transform=timing.transAxes, ha="right", va="top", linespacing=1.6)
        for ax, title, xlabel, ylabel, loc in (
            (scatter, "01    最大浮盈与实际收益", "最大浮盈 MFE（R）", "净实现（R）", "upper left"),
            (mae, "02    最大浮亏分布", "最大浮亏 MAE（R）", "交易笔数", "upper left"),
            (timing, "03    盈利单何时达到最大浮盈", "入场后第几根 4h K 线", "交易笔数", "upper right"),
            (post, "04    亏损退出后 48h 内的有利波动", "相对出场价，沿原方向（R）", "交易笔数", "upper right"),
        ):
            ax.set_title(title, loc="left", pad=12, size=13, color=ink, weight="bold")
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e5edf3")
            ax.legend(loc=loc, frameon=False, fontsize=9, ncol=2 if ax is not scatter else 1)
        fig.savefig(path, dpi=155)


def write_report(metrics, summary, path):
    d = summary["is_diagnostics"]
    q = d["winners_giveback_fraction"]
    passed = [name for name, item in summary["candidates"].items() if item["passed"]]
    verdict = "通过研究门槛的方案为 " + "、".join(passed) if passed else "两种分批止盈均未通过，保留原版全退"
    lines = [
        "# 永续 CTA 出场体检报告", "", f"**{verdict}。** 本次没有变更策略或模拟盘。",
        f"冻结基线与原存档 {summary['frozen_daily_rows']:,} 个日净值逐点相等，最大绝对误差为 0。"
        "同成本三组开仓时间、币种一致，跨段持仓连续记账。", "",
        "## 样本内诊断", "",
        f"2023-01-02 至 2025-06-30 共 {d['closed']} 笔平仓，盈利 {d['winners']} 笔。"
        f"盈利单达到最大浮盈的中位时间为第 {d['winners_bars_to_mfe_median']:g} 根 4h K 线，"
        f"回吐中位数 {d['winners_giveback_R_median']:.3f}R。"
        f"回吐占最大浮盈比例的 25%、50%、75% 分位依次为 {q['0.25']:.1%}、{q['0.5']:.1%}、{q['0.75']:.1%}。",
        "", f"有 {d['losing_stops_observed']} 笔亏损规则退出具备完整的后续 48h 数据。"
        f"沿原方向的最大有利变化中位数为 {d['post_stop_median_R']:.3f}R，达到 1R 的占 {d['post_stop_above_1R_share']:.1%}。"
        "这是事后极值，无法据此认定放宽止损可以获利。", "",
        "![逐笔诊断](reports/exit_audit/mfe_mae_diagnostics.png)", "",
        "### 减仓省下多少回吐，又放弃多少收益", "",
        "只用 1× 成本的 IS 已平仓交易，按币种、方向、开平仓时间配对，逐笔比较减仓与全退的净实现 R。"
        "各笔用各自开仓风险归一化，加总只衡量交易效果，账户复利收益见下表。", "",
        "|阈值|实际减仓|改善笔数|恶化笔数|改善合计|恶化合计|净变化|",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[f"|{summary['thresholds_R'][name]:.1f}R|{v['reduced']}|{v['improved']}|{v['worsened']}|"
          f"{v['gained_R']:+.2f}R|{v['lost_R']:+.2f}R|{v['difference_R']:+.2f}R|"
          for name, v in d["paired_effects"].items()], "",
        "## 固定规则与验收", "",
        "BTC、ETH、SOL 等分初始资金。趋势盈利可能集中在少数长尾交易，提前落袋可减少部分回吐，也可能截断右尾。"
        "只比较原 Donchian 20 / 3×ATR 全退、首次触及 1.5R 或 2R 后减半。"
        "以入场时已知的 3×ATR 乘开仓数量绝对值定义 R。持仓期用标记价极值，4h 收盘确认后按下一根成交开盘价执行。"
        "先结算资金费和强平、原规则全退，再按数量精度向下取整减半，余仓保留原追踪线，不移保本。",
        "", "OOS 固定为 2025-07-01 至 2026-11-30，仅用于留出检验。"
        "两档成本均须零强平，IS 与 OOS 的日频夏普、Calmar 均不低于对应基线，"
        "且 1× 至少一项提高 0.05。该门槛衡量经济改善，未作统计显著性推断。", "",
    ]
    for name, info in summary["candidates"].items():
        diffs = info["delta_vs_baseline"]
        delta = "，".join(f"{s} 夏普 {diffs[s+'_1x']['sharpe_daily']:+.3f}、Calmar {diffs[s+'_1x']['calmar']:+.3f}"
                          for s in ("IS", "OOS"))
        lines.append(f"- **{name}** {'通过' if info['passed'] else '拒批'}。1× 相对全退的变化为 {delta}。")
    for multiple in (1, 2):
        lines += ["", f"### {multiple}× 成本 · 单边 {7*multiple} bp", "",
                  "|出场|分段|净收益|年化|日夏普|最大回撤|Calmar|PF|年换手倍数|胜率|盈亏比|成交|减仓|强平|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in metrics[metrics.cost_multiplier == multiple].itertuples():
            lines.append(f"|{r.strategy}|{r.segment}|{r.net_return_pct:.2f}%|{r.cagr_pct:.2f}%|"
                         f"{r.sharpe_daily:.3f}|{r.max_drawdown_pct:.2f}%|{r.calmar:.3f}|"
                         f"{r.profit_factor:.3f}|{r.annual_turnover_x:.2f}|{r.trade_win_rate_pct:.2f}%|"
                         f"{r.trade_payoff_ratio:.2f}|{r.fills}|{r.partial_fills}|{r.liquidations}|")
    lines += ["", "1× 单边手续费 5 bp 加滑点 2 bp，2× 同时翻倍。资金费、逐仓强平沿用冻结规则。"
              "胜率、盈亏比及 PF 按合并减仓与尾仓后的净盈亏计算，以最终平仓日归段。成交计入每次减仓。"
              "年换手为日成交额除以前日权益后取均值乘 365。首日净值作收益基数。",
              "", "出场当根是退出后的第一根，观察 12 根，缺标记价、窗口不足或越过分段边界时留空。"
              "逐笔回吐为 MFE 减净实现 R，回吐比例仅计算最大浮盈为正的盈利单。",
              "", "用 `uv run ql-exit-audit` 复现。"
              "[逐笔数据](reports/exit_audit/trades_mfe_mae.csv) · [完整比较](reports/exit_audit/exit_variants_vs_baseline.csv)"
              " · [各组交易](reports/exit_audit/variant_trades.csv) · [日净值](reports/exit_audit/daily_equity.csv)"
              " · [晋级检查](reports/exit_audit/summary.json) · [预登记](RESEARCH.md)", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
