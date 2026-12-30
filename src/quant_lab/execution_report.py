"""Local execution diagnostics. Never place orders or contact a trading account."""

from matplotlib import font_manager
from matplotlib import pyplot as plt
import numpy as np


def plot_execution(folder, metrics, audit):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC") if f in fonts), None)
    labels = {"Taker": "#6c7a8e", "TWAP": "#245dba", "OBI": "#007969"}
    window = metrics[metrics.complete].pivot(index="window", columns="algorithm", values="shortfall_bps")
    window = window.reindex(audit.window)
    x = window.index.to_numpy()
    delta = window.OBI - window.TWAP
    passive = metrics[(metrics.algorithm == "OBI") & metrics.complete].set_index("window").reindex(x)
    def loc(cn, en):
        return cn if font else en

    with plt.rc_context({"font.family": font or "DejaVu Sans", "axes.unicode_minus": False,
                         "font.size": 10, "text.color": "#16334a", "axes.labelcolor": "#16334a"}):
        fig, axes = plt.subplots(3, 1, figsize=(11.5, 7.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1.65, 1, .7]})
        fig.subplots_adjust(left=.11, right=.97, top=.84, hspace=.22, bottom=.11)
        fig.suptitle(loc("BTCUSDT 永续   /   同一买单的三种执行路径", "BTCUSDT perpetual   /   execution replay"),
                     x=.11, y=.965, ha="left", weight="bold", size=16)
        for name, color in labels.items():
            one_shot = name == "Taker"
            axes[0].plot(x, window[name], label=name, color=color, marker="D" if one_shot else "o",
                         markersize=5 if one_shot else 4, lw=0 if one_shot else 1.6, zorder=4 if one_shot else 3)
        axes[0].legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-.01, 1.))
        axes[0].set_ylabel(loc("含费执行短缺 (bp)", "Shortfall (bp)"))
        axes[1].bar(x, delta, color=np.where(delta <= 0, "#007969", "#ce6635"), width=.72)
        axes[1].set_ylabel("OBI − TWAP (bp)")
        axes[2].bar(x, passive.maker_btc / passive.target_btc * 100, width=.72, color="#75aaa6")
        axes[2].set_ylabel(loc("OBI 挂单占比 (%)", "Passive (%)"))
        axes[2].set_ylim(0, 100)
        axes[2].set_xticks(x)
        axes[2].set_xlabel(loc("5 分钟窗口编号   /   仅显示各算法买足的窗口，灰带为行情缺口",
                              "5-minute window   /   full fills only, grey bands indicate data gaps"))
        for ax in axes:
            for i in audit.loc[audit.status.eq("excluded"), "window"]:
                ax.axvspan(i-.5, i+.5, color="#e3e9ed", lw=0, zorder=0)
            ax.axhline(0, color="#546879", lw=.75)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", lw=.55, color="#b2c6d3", alpha=.55)
            ax.tick_params(length=0, pad=6, colors="#425d71")
            ax.set_axisbelow(True)
            ax.set_xlim(x.min() - .65, x.max() + .65)
            if x.min() <= 12 < x.max():
                ax.axvline(12.5, color="#718592", lw=.9, linestyle="--")
        fig.savefig(folder / "execution.png", dpi=155)
        plt.close(fig)


def table(frame, fields):
    header = "| " + " | ".join(fields.values()) + " |"
    separator = "|" + "|".join("---" if i == 0 else "---:" for i in range(len(fields))) + "|"
    def fmt(value):
        return f"{value:.3f}" if isinstance(value, float) else str(value)
    return "\n".join([header, separator] + ["| " + " | ".join(fmt(row[key]) for key in fields) + " |"
                                           for row in frame.to_dict(orient="records")])


def write_report(folder, info, audit, metrics, orders, summary, liquidity, deltas, sensitivity, children, split):
    main = summary[summary["sample"] == "paired"]
    total = main[main.segment == "total"]
    all_rows = summary[(summary["sample"] == "all") & (summary.segment == "total")]
    d = deltas[deltas.paired_complete]
    c = info["config"]
    header = {"preview": "预览", "interrupted": "中断批次复核"}.get(info["state"], "执行复盘")
    parts = [f"# BTCUSDT 永续盘口{header}",
             f"北京时间 {info['start_cn']} 至 {info['end_cn']}。共同覆盖 {info['span_seconds']/60:.2f} 分钟。"
             f"记录编号 `{info['run_id']}`，状态 `{info['state']}`。",
             f"共 {info['aggTrade']['rows']:,} 条聚合成交，{info['depth5']['rows']:,} 张五档快照，"
             f"{info['depth20']['rows']:,} 张二十档快照。连接异常 {info['errors']} 次，检测到 {info['gaps']} 处时序缺口。"
             f"成交量字段排除了 {info['ignored_qty_btc']:.3f} BTC 的非普通或无法分类成交。",
             f"每单目标 {c['quantity']/1000:g} BTC，时限 5 分钟。共 {len(audit)} 个不重叠窗口，"
             f"数据异常剔除 {sum(audit.status == 'excluded')} 个，三种算法全部买足 {len(d)} 组。"
             "全部为公开行情上的模拟成交，未向币安发送订单。正数为买方成本，负数为改善。1 bp 为 0.01%。"]
    core = dict(algorithm="算法", windows="组数", mean_is_bps="短缺 bp", mean_is_usdt="短缺 USDT",
                median_is_bps="中位 bp", p95_is_bps="P95 bp", slippage_bps="成交滑点 bp",
                maker_pct="挂单量 %", adverse_5s_bps="5 秒逆选 bp")
    if len(d):
        diff = d.obi_minus_twap_shortfall_bps
        quote_age = orders.loc[(orders.algorithm == "OBI") & orders.obi.notna()
                               & orders.window.isin(d.window)]
        ages = quote_age.sent_ms - quote_age.signal_time_ms
        attempts = quote_age[quote_age.reason == "obi_post"]
        fills = (attempts.filled_btc > 0).sum()
        rejections = attempts.result.eq("post_only_reject").sum()
        unknown = attempts.result.eq("unseen_queue").sum()
        cheapest = total.sort_values("mean_is_bps").iloc[0]
        parts.extend(["## 三种算法共同买足的窗口",
                      f"按每笔母单的平均含费短缺，**{cheapest.algorithm}** 在本批次成本最低，"
                      f"为 {cheapest.mean_is_bps:+.3f} bp（{cheapest.mean_is_usdt:+.2f} USDT）。"
                      "这个比较要求起点的可见卖盘能容纳整笔市价单，会偏向流动性充足的时点。"
                      "分批买入会承担几分钟内的价格变化，行情下跌时可出现负短缺。单次盘中录制不足以判定长期优劣。",
                      table(total, core),
                      f"OBI 相对 TWAP 的含费差额均值为 {diff.mean():+.3f} bp，"
                      f"每单 {d.obi_minus_twap_shortfall_usdt.mean():+.2f} USDT。"
                      f"其中成交价差额 {d.obi_minus_twap_no_fee_is_bps.mean():+.3f} bp，"
                      f"手续费差额 {d.obi_minus_twap_fee_bps.mean():+.3f} bp。"
                      f"OBI 成本更低的窗口有 {sum(diff < -1e-9)} 个，持平 {sum(diff.abs() <= 1e-9)} 个。",
                      f"OBI 共做出 {len(quote_age)} 次子单决策，其中 {len(attempts)} 次尝试挂买一，"
                      f"{fills} 次获得至少部分被动成交，{rejections} 次到达时已穿价，{unknown} 次超出可见买档。"
                      f"做决策时所见的五档快照距撮合时间中位数为 {ages.median():.0f} ms，"
                      f"P95 为 {ages.quantile(.95):.0f} ms。该时间差也可能包含本机时钟偏差。",
                      "## 成本拆解与逆向选择",
                      table(total, dict(algorithm="算法", timing_bps="等待 bp", spread_bps="价差 bp",
                                        sweep_bps="扫档 bp", fee_bps="费用 bp", no_fee_is_bps="零费用短缺 bp",
                                        adverse_1s_bps="1 秒逆选 bp", adverse_5s_bps="5 秒逆选 bp")),
                      table(liquidity, dict(algorithm="算法", liquidity="流动性", qty_btc="总成交 BTC",
                                            fills="成交明细数", adverse_1s_bps="1 秒逆选 bp",
                                            adverse_5s_bps="5 秒逆选 bp", markout_cost_5s_bps="5 秒成交价偏离 bp"))])
        if len(children):
            actions = children.groupby("action", as_index=False).agg(
                n=("child", "size"), price=("price_delta_bps", "mean"), fee=("fee_delta_bps", "mean"),
                delta=("is_delta_bps", "mean"), adverse=("adverse_delta_5s_bps", "mean"))
            actions["action"] = actions.action.map({"cross": "信号主动吃单", "expired": "挂单未成交",
                                                   "passive_fill": "至少部分被动成交",
                                                   "rejected_or_unseen": "穿价或队列不可见"})
            parts.extend(["## 同一时刻的 OBI 与 TWAP 子单",
                          f"按相同下单时刻和数量配对 {len(children)} 笔。表中为 OBI 减 TWAP 的平均差额，负数表示 OBI 成本更低。"
                          "包括挂单后转主动的余量，无法归属到单笔的截止补单不参与此表。分组由实际成交结果决定，只用于事后归因。",
                          table(actions, dict(action="OBI 路径", n="子单数", price="价格差 bp", fee="费用差 bp",
                                              delta="含费差 bp", adverse="5 秒逆选差 bp"))])
        parts.extend(["## 按时间与撮合假设复核",
                      "first_hour 为前 12 个计划窗口，later 为后续窗口。参数保持一致。两个时段来自同一场录制，不能替代跨日期样本外检验。",
                      table(main[main.segment != "total"], dict(segment="时段", algorithm="算法", windows="组数",
                            mean_is_bps="短缺 bp", mean_is_usdt="短缺 USDT", maker_pct="挂单量 %"))])
        if len(sensitivity):
            parts.extend(["仅保留三个情景均全额完成的窗口，依次比较原假设、两倍队列和 150 ms 单程延迟。",
                          table(sensitivity, dict(case="情景", algorithm="算法", windows="组数",
                                mean_is_bps="短缺 bp", no_fee_is_bps="零费用短缺 bp", maker_pct="挂单量 %"))])
    else:
        parts.append("三种算法没有共同买足的有效窗口。无法对同量成交成本排名。")
    if len(split):
        subset = deltas.loc[deltas.split_complete, "window"]
        matched = metrics[metrics.window.isin(subset) & metrics.algorithm.isin(["TWAP", "OBI"])]
        two = matched.groupby("algorithm", as_index=False).agg(
            windows=("window", "count"), mean_is_bps=("shortfall_bps", "mean"),
            mean_is_usdt=("shortfall_usdt", "mean"), slippage_bps=("slippage_bps", "mean"),
            adverse_5s_bps=("adverse_5s_bps", "mean"), fee_bps=("fee_bps", "mean"))
        r = split.iloc[0]
        parts.extend(["## 两种拆单都买足的窗口",
                      "这里放宽对一次市价单可见深度的要求。仍要求 TWAP 与 OBI 在同一窗口内买足相同数量。",
                      table(two, dict(algorithm="算法", windows="组数", mean_is_bps="含费短缺 bp",
                                      mean_is_usdt="短缺 USDT", slippage_bps="成交滑点 bp", fee_bps="费用 bp",
                                      adverse_5s_bps="5 秒逆选 bp")),
                      "下表为 OBI 减 TWAP。负数代表 OBI 成本更低。",
                      table(split, dict(segment="时段", windows="组数", cheaper="更低", tied="相同", dearer="更高",
                                        price_delta_bps="价格差 bp", fee_delta_bps="费用差 bp",
                                        is_delta_bps="含费差 bp", is_delta_usdt="每单差 USDT"))])
        if np.isfinite(r.maker_discount_breakeven_bps):
            parts.append(f"保持本批成交数量、价格和主动费率不变，两种算法平均含费短缺相等时，"
                         f"主动费率减被动费率为 {r.maker_discount_breakeven_bps:.3f} bp。"
                         f"本次假设费率差为 {c['taker_bps'] - c['maker_bps']:.2f} bp。"
                         "该平衡点由本批成交倒推，费率或排队环境变化后需要重算。")
        plot_execution(folder, metrics, audit)
        parts.append("![执行短缺及挂单比例](execution.png)")
    missing = int((~metrics.loc[metrics.algorithm == "Taker", "complete"]).sum())
    parts.extend(["## 所有有效订单及覆盖限制",
                  f"一次市价单有 {missing} 个窗口受限于可见二十档卖量。深档的真实成交价未知。"
                  "未买足时若后续价格下跌，按截止中价估值会产生负机会成本。不能把该列当成全额买入成本排名。",
                  table(all_rows, dict(algorithm="算法", windows="组数", completed="完成组数", fill_pct="完成量 %",
                                       opportunity_bps="机会成本 bp", mean_is_bps="含机会成本短缺 bp")),
                  f"五档 OBI 为买量减卖量除以两侧总量。高于 {c['obi_limit']:.2f} 时立即吃单，否则挂买一。"
                  f"TWAP 和 OBI 每 30 秒一笔，挂单等待 {c['rest_ms']/1000:g} 秒。单程延迟 {c['latency_ms']} ms，"
                  f"撤单生效后等 {c['cancel_ack_ms']} ms 再提交余量。两种拆单在截止前 1 秒对不足量兜底一次。"
                  f"主动费率 {c['taker_bps']:g} bp，被动费率 {c['maker_bps']:g} bp，均为实验假设。",
                  "以起点已收到的五档买一卖一中价为基准。主动买单按交易所时间最近一张已形成的二十档快照逐档消耗。"
                  "未成交量按截止中价计算机会成本。含费执行短缺等于成交金额加手续费，加剩余量按截止中价的估值，再减去母单基准金额。"
                  "逆选成本用成交时中价减去 1 秒或 5 秒后的中价，正数代表买后下跌。成交价偏离用实际模拟成交价减未来中价。两者为独立诊断，不再加进短缺。",
                  "被动单排在可见同价量之后。只用买方为挂单方的普通聚合成交量，撤单不减少队列，穿透成交最多按观察到的量计入。"
                  "价格跨过卖一触发只挂单拒绝。快照不能观察真实排队次序、隐藏量、每笔撤单和反事实价格冲击。"
                  "盘口中断超过 1 秒、聚合成交编号缺口或所用快照过旧时排除整组，详见 [窗口审计](windows.csv)。",
                  "[币安盘口流](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/ws-streams/public) · "
                  "[币安聚合成交字段](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/ws-streams/market) · "
                  "[逐单结果](parents.csv) · [委托](orders.csv) · [逐档及被动成交](fills.csv) · [配对差额](paired_deltas.csv) · "
                  "[子单归因](child_pairs.csv) · [拆单差额](split_comparison.csv) · [压力复核](sensitivity.csv) · [录制信息](capture.json)"])
    (folder / "REPORT.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
