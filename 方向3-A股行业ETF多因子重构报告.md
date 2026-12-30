# 方向 3｜A 股行业 ETF 多因子重构

**时间纪律通过，绩效及因子门槛未通过。** 冻结旧树的 IS 净收益 −70.09% 已复现。新版浅树把 IS 最大回撤收窄到 −25.79%，距要求仍差 0.79 个百分点。

## 实验设计

沪深 300 ETF 跌破 MA60 且行业宽度低于 40% 时，次日开盘把风险预算降至零并切入国债 ETF。风险仓在原 10 日调仓节奏恢复。新版使用次日开盘至第 11 个交易日开盘的截面超额收益训练，并固定路径效率、量价配合、低下行波动和相对强弱加速度四个特征。对照等权 Rank、Ridge 和极浅 LightGBM。 [实验协议](RESEARCH.md)

## 四阶段消融

IS 为 2021-01-28 至 2024-06-28，OOS 为 2024-07-01 至 2026-12-09。行业策略每笔买入或卖出扣 6.5 bp。

| 阶段 | 策略 | IS 净收益 | IS 夏普 | IS 最大回撤 | OOS 净收益 | OOS 夏普 |
|---|---|---:|---:|---:|---:|---:|
| 1 | 旧行业 LightGBM | −70.09% | −1.347 | −71.33% | +23.06% | 0.445 |
| 2 | 旧树 + 宏观闸门 | −48.41% | −1.219 | −50.30% | +7.05% | 0.241 |
| 3 | 10 日超额标签 · 等权 Rank | −32.16% | −0.642 | −40.54% | −2.71% | 0.062 |
| 3 | 10 日超额标签 · Ridge | −20.79% | −0.331 | −39.03% | −17.14% | −0.203 |
| 3 | 10 日超额标签 · 浅树 LightGBM | −21.82% | −0.375 | −25.79% | −10.06% | −0.075 |
| 4 | 原跨资产 6-ETF | +25.64% | 0.714 | −15.64% | +40.88% | 0.842 |
| 4 | 跨资产 6-ETF · 同费率 | +24.71% | 0.693 | −16.13% | +39.64% | 0.823 |

宏观闸门把旧树 IS 最大回撤收窄 21.03 个百分点，旧树 OOS 净收益降至 +7.05%。三种新版模型的 OOS 净收益均为负。 [完整同口径对照](reports/factors_defensive/baseline_vs_new.csv) · [净值及回撤图](reports/factors_defensive/ablation_nav.png)

## 验收依据

- 143 个重训窗口的训练标签退出日均严格早于预测日。 [标签审计](reports/factors_defensive/training_windows.csv)
- 四个新因子中，只有路径效率的 IS/OOS 平均 RankIC 同为正，分别为 +0.0442 和 +0.0180。 [因子检验](reports/factors_defensive/factor_summary.csv) · [五分位与换手](reports/factors_defensive/quintile_summary.csv)
- 预登记的主模型 Ridge 相对旧树的夏普差为 IS +1.015、OOS −0.648。配对块 Bootstrap 的 95% 区间均包含零。 [显著性检验](reports/factors_defensive/sharpe_paired_bootstrap.csv) · [验收记录](reports/factors_defensive/acceptance.json)

运行 `uv run ql-factors-defensive` 可复现。同花顺可选适配器已预留按发布时间对齐的入口，本轮使用本地量价数据。 [复现说明](README.md)

## 同花顺扩展

本次扩展复跑逐日复现了冻结旧树净值。当前本地数据的第三阶段复跑与上表的历史记录存在差异，新增因子会和同次复跑的纯量价模型对照。 [同花顺接口覆盖表](reports/hithink/同花顺接口历史深度与字段实测表.md) · [本次纯量价基线指标](reports/hithink/ohlcv_reference/baseline_vs_new.csv) · [预测 RankIC](reports/hithink/ohlcv_reference/forecast_rank_ic.csv)
