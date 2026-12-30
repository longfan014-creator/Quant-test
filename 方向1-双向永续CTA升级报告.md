# 方向 1｜双向永续 CTA 升级

**晋级未通过。** 8 币连续仓位通过了成本和换手门槛，零强平和随机信号检验未通过。现有两腿组合继续采用原 3 币二元 CTA。

## 实验设计

对 BTC、ETH、SOL 原池和新增 BNB、XRP、DOGE、LINK、AVAX 的扩展池分别运行二元与连续仓位。8 只合约均有 2022 年 12 月的官方成交月档。研究期每币有 8,580 根成交 K 线与标记 K 线、4,290 次资金费率结算。通过币安公开 REST 补齐 96 根缺失的标记 K 线。固定币池仍存在幸存者偏差。 [上市与流动性证据](reports/futures_carver/universe_eligibility.csv)

连续方案将三档 EWMAC 按 20 日波动率标准化，使用 IS 拟合并冻结标度。目标年化波动率为 20%，调仓死区为最大袖套仓位的 10%。连续方案同时改变信号、仓位和预算方式。 [实验协议](RESEARCH.md)

## OOS 消融对照

区间为 2025-07-01 至 2026-11-30。双边年化换手以净值倍数表示。

| 策略 | 年化 | 日频夏普 | 最大回撤 | 年化换手 | 强平 |
|---|---:|---:|---:|---:|---:|
| 原 3 币二元 | 27.20% | 0.964 | −24.53% | 56.87× | 0 |
| 8 币二元 | 12.77% | 0.582 | −24.88% | 55.59× | 0 |
| 3 币连续 | 30.29% | 1.224 | −16.03% | 20.05× | 0 |
| 8 币连续 | 25.91% | 1.144 | −12.74% | 17.97× | 1 |

固定币池时，连续仓位提升了夏普。连续方案扩至 8 币后，最大回撤收窄 3.29 个百分点，年化收益下降 4.38 个百分点。 [完整 IS/OOS 对照](reports/futures_carver/baseline_vs_new.csv) · [消融效应](reports/futures_carver/ablation_effects.csv)

## 8 币连续方案验收

- 25 组 IS 参数均取得正夏普，范围 0.332–0.508。冻结参数为 0.437。 [IS 热力图](reports/futures_carver/is_sensitivity.png)
- 1×、2×、3× 成本下，OOS 年化分别为 25.91%、24.33%、22.86%，夏普分别为 1.144、1.087、1.034。1× 年化换手较原基线下降 68.4%。 [成本压测](reports/futures_carver/cost_stress.csv)
- 三档成本下各有一次模拟强平。1× 情景在 2025-10-10 20:00–24:00 UTC 期间由 DOGEUSDT 标记价急跌触发。 [成交与强平流水](reports/futures_carver/carver_8_events.csv)
- 100 次随机循环平移有 15 次达到或超过候选夏普，单侧经验 p 值为 0.1584，高于 0.05 门槛。 [随机对照分布](reports/futures_carver/random_signals.png) · [晋级记录](reports/futures_carver/summary.json)

行情已就绪时，运行 `uv run ql-futures-carver` 可复现。 [现有两腿组合对照](reports/portfolio_two_leg/baseline_vs_new.csv)
