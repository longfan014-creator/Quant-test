# quant-lab — 双市场量化投研与交易系统 (NautilusTrader + DuckDB)

> 仓库包含代码、测试和研究报告。行情数据库、模拟盘账本与个人复盘保存在本机。首次使用请按下文准备本地数据。可复制 [复盘模板](TRADING_JOURNAL.example.md) 为 `TRADING_JOURNAL.md`。

面向 **职业量化交易员求职（Quant Trader / QR）** 与 **个人系统化自动交易** 双目标打造的端到端工程底座：
- **核心引擎**：[NautilusTrader](https://github.com/nautechsystems/nautilus_trader)（Rust 内核 + Python 策略接口，**回测与 24/7 模拟实盘共用同一份策略代码**）
- **本地数据底座**：`DuckDB` + `Parquet`（严格 UTC 时间戳去重存储 + 复权/拆股异常审计）
- **双市场覆盖**：
  1. **加密货币（Binance Spot 4h）**：`BTC/ETH/SOL` 多品种趋势 CTA（Donchian 突破 + EMA 宏观过滤 + ATR 波动率定仓 + Chandelier 移动止损），支持一键接入币安实时 WebSocket + Sandbox 24/7 模拟实盘。
  2. **A 股与跨境 ETF（日线后复权 `hfq`）**：沪深 300 (`510300`)、中证 500 (`510500`)、创业板 (`159915`)、纳指 100 (`513100`)、黄金 (`518880`)、国债 (`511010`) 双动量门控 + 波动率倒数配权 + 现金两阶段结算（100 份整手）。

---

## 本地量化看盘台 QL Desk

在项目目录运行 `uv run ql-desk`，服务就绪后自动打开 [本地看盘台](http://127.0.0.1:8765/)。使用 `uv run ql-desk --no-browser` 可关闭自动打开浏览器，`--port 8766` 可更换端口。只监听 IPv4 回环地址，前台运行时按 Ctrl+C 停止。

页面使用本地 Lightweight Charts 4.2.3 和 ECharts 5.6.0 common，脚本与许可文件位于 `src/quant_lab/web/static/vendor/`。安装依赖并备好数据后，主图和复盘可离线使用。刷新按钮重新读取本地文件。“同步任务”会调用原有 CLI，可能访问外部数据源并更新模拟账本或日报。请勿同时手动启动其他写入命令。

永续页独立请求 `GET /api/crypto/microstructure?symbol=BTCUSDT`，支持 BTCUSDT、ETHUSDT、SOLUSDT。服务端并发读取币安公开 USD-M 行情，每路最多 4.8 秒，内存缓存 60 秒。按币种和来源保存最近有效快照到 `data/desk_microstructure/`，失败时标出缓存时间或留空。OI 变化字段 `oi_change_pct` 为百分数。72h 分布把 288 根已收盘 15m K 线的成交量按高低区间与 40 档价格的重叠长度分配，从峰值档向相邻较大成交量档扩展至至少 70%。只用于观察，不作为策略输入。

- 总览按两本模拟账本估值，1 USDT 按 1 USD 折算。采用当日及以前的本地 ECB 日报汇率与 DEXCHUS 归档。日盈亏优先对比北京时间零点永续权益和上一交易日 ETF 权益。日报保留运行时的临时标记价，可能与已入账净值不同。两腿相关性需要 30 段共同日期收益，休市日仅为净值图延续上次 ETF 估值。
- 永续图只读取币安 USD-M 永续成交 K 线，缺失时保留缺口。每次每日同步按 UTC 4 小时开盘时间检查 BTCUSDT、ETHUSDT、SOLUSDT，自 2023 年起补缺，并重新抓取上次未收盘的 K 线。图中盘中快照标明同步时间，不参与账本信号。通道不含当根，浮盈和止损缓冲使用账本最近已收盘的信号价格。预估强平价只反映本地逐仓模型。
- ETF 页复用 `rotation_view`，按共同后复权交易日计算下一次调仓，目标与待执行订单分开显示。龙虎榜只统计单日披露，避免重复计算多日榜。API 的比例字段用小数，页面显示百分数，机构净额单位为亿元。
- 复盘页仅修改 `TRADING_JOURNAL.md` 已有日报后的三行。自动块缺失、标记重复、字段不匹配或写入时文件发生变化都会拒绝保存。

## 快速命令

运行 `uv run ql-exit-audit` 复核三币冻结出场与两种分批止盈。读取本地冻结行情及原日净值，输出至 `reports/exit_audit/` 和 [永续 CTA 出场体检报告](永续CTA出场体检报告.md)。实验约定见 [预登记](RESEARCH.md)。

```powershell
# 1. 拉取并更新双市场历史数据到 DuckDB + Parquet
uv run ql-fetch

# 2. 运行加密货币 CTA 回测与样本内外审计（生成 reports/crypto_cta_tearsheet.png）
uv run ql-bt-crypto

# 3. 运行 A 股/跨境 ETF 轮动回测与样本内外审计（生成 reports/etf_rotation_tearsheet.png）
uv run ql-bt-etf

# 4. 启动 24/7 加密货币模拟盘（币安公开行情、本地持久化 100,000 虚拟 USDT，无需 API Key）
uv run ql-paper-crypto --bar-spec 4-HOUR-LAST
# 快速连通性验证（1 分钟 K 线运行 60 秒后自动退出）
uv run ql-paper-crypto --bar-spec 1-MINUTE-LAST --duration-sec 60
```

---

## 目录结构

```text
├── data/
│   ├── market.duckdb              # 本地 DuckDB 行情库（crypto_ohlcv + etf_daily）
│   └── parquet/                   # Parquet 导出副本
├── reports/
│   ├── crypto_cta_tearsheet.png   # 加密 CTA 净值 / 回撤 / 滚动夏普三联图
│   ├── crypto_cta_audit.json      # 加密 CTA 全样本 / IS / OOS 审计指标
│   ├── etf_rotation_tearsheet.png # A股/跨境 ETF 轮动三联图
│   └── etf_rotation_audit.json    # A股/跨境 ETF 轮动审计指标
└── src/quant_lab/
    ├── config.py                  # 标的池、路径、IS/OOS 切分日期
    ├── instruments.py             # NautilusTrader CurrencyPair / Equity 工厂与 Bar 转换
    ├── analytics.py               # 日频账户净值夏普、回撤、胜率/盈亏比与三联图生成
    ├── data/
    │   ├── store.py               # DuckDB 表结构与读写封装
    │   ├── crypto_fetcher.py      # CCXT 币安分页拉数（自动剔除未收盘 K 线防未来函数）
    │   └── etf_fetcher.py         # AKShare ETF 后复权 (hfq) 日线拉数
    ├── strategies/
    │   ├── crypto_cta.py          # 回测 + 实盘共用策略：多币种趋势 CTA
    │   └── etf_rotation.py        # A股/跨境 ETF 双动量 + 波动率倒数轮动
    └── runners/
        ├── fetch_data.py          # ql-fetch
        ├── backtest_crypto.py     # ql-bt-crypto
        ├── backtest_etf.py        # ql-bt-etf
        └── paper_crypto.py        # ql-paper-crypto
```

---

## 工程与量化纪律（求职面试核心亮点）

1. **零未来函数与数据清洗**：
   - 加密货币拉数时自动丢弃尚未收盘的当前 K 线，并以 K 线**收盘时刻**作为 `ts_event`。
   - A 股 ETF 采用**后复权 (`hfq`)**，规避前复权历史尺度漂移，且通过异常跳空审计（如消除 `513100` 2022-01-14 1拆5 拆股假暴跌）。
2. **真实交易成本与约束**：
   - 币安现货按单边 0.1%（10 bps）保守计提手续费 + 滑点；A 股 ETF 按单边 1.5 bps + 100 份整手（1 手）+ 两阶段先卖后买现金结算约束。
3. **日频账户净值夏普（Daily Wallet Balance Sharpe）**：
   - 严格按每日 Mark-to-Market 账户总净值计算夏普/索提诺/卡玛比率，避免多仓位重叠时“按平仓单笔收益算夏普”虚高的经典坑。
4. **严格样本内外（IS / OOS）切分**：
   - 参数未做网格过拟合寻优，所有报告强制展示全样本、样本内（IS）、样本外（OOS）以及基准对照。

---

## 投研与模拟盘验收

```powershell
uv run ql-audit all
# 也可运行 ql-bt-crypto --audit 或 ql-bt-etf --audit
uv run ql-research-data futures
uv run ql-research-data industries
uv run ql-research-data fx
uv run ql-futures
uv run ql-futures-audit
uv run ql-factors
uv run ql-portfolio
uv run ql-paper-check
```

| 模块 | 输出目录 | 主要证据 |
|---|---|---|
| 稳健性 | `reports/robustness/{crypto,etf}` | `sensitivity.png`、`walk_forward.png`、逐折明细与分布 |
| 模拟盘 | `reports/paper`、`data/paper_crypto.duckdb` | 回放对照、订单/成交/资金/仓位/指标状态、内存和行情健康 |
| 衍生品 | `reports/futures`、`reports/robustness/futures_cta` | 相关矩阵、逐笔资金费与强平、IS 参数热力图、三档成本与 100 次随机对照 |
| 因子研究 | `reports/factors` | IC/RankIC/ICIR、五分位收益和换手、滚动标签时间与消融 |
| 跨市场 | `reports/portfolio_two_leg` | 双向永续 CTA 与原 6-ETF 轮动两腿的相关矩阵、逐月权重、净值、最长水下时间 |

每个模块输出 `baseline_vs_new.csv`。按日频净收益计算胜率与平均正负收益比。有独立平仓账的策略还报告平仓胜率、平均盈亏比和利润因子。组合的成交笔数统计调权腿。原始 `ql-bt-crypto` 和 `ql-bt-etf` 报表可照常生成。[实验协议](RESEARCH.md)

`ql-portfolio` 使用 `ql-futures` 导出的单独 CTA 日净值，以及原 6-ETF 轮动。两腿采用相同风险预算时，风险平价与波动率倒数权重相同。原三腿对照仍见 `reports/portfolio`。

### 行业 ETF 防守消融

```powershell
uv run ql-factors-defensive
```

`reports/factors_defensive` 保留旧树、仅加 40% 宏观宽度闸门、10 日超额标签的等权 Rank／Ridge／浅树，以及原 6-ETF 对照。行业回测每边计 6.5 bp，另输出同费率 6-ETF 对照。默认只读取本地行情，旧 `ql-factors` 可独立运行。 [实验协议](RESEARCH.md)

### 同花顺数据接入

```powershell
uv run ql-hithink-probe
uv run ql-hithink-collect
uv run python -m quant_lab.data.hithink_aggregation --members <历史成分.parquet> --baskets <成分覆盖.parquet> --stocks <股票数据.parquet> --filings <披露版本.parquet> --output data/hithink_etf_pit.parquet
uv run ql-factors-defensive --hithink-pit data/hithink_etf_pit.parquet
```

探测与采集程序只从当前进程读取 `HITHINK_FINANCE_API_KEY`。默认抽查关键日期，可用 `--start YYYY-MM-DD --end YYYY-MM-DD` 对本地日历指定区间逐交易日探测。权限、日期和字段证据写入 `reports/hithink`，首次命中只说明该样本可查。 [同花顺 REST 契约](https://github.com/Hithink-Tech-Org/Financial-API/blob/main/docs/api/README.md)

收盘采集按北京时间 15:15 和公开交易日历执行，默认写入 `data/hithink_pit.duckdb`。先查 `ths_runs` 的状态与覆盖数。数据源尚未发布或缺页时保留缺口并返回非零退出码。再次运行按主键补缺，次交易日也会复核前次机构榜。个股估值按当日 A 股代码表每批最多 100 只请求。空字段保留 NULL。快照只在当日采集，停机错过的历史估值无法由新快照恢复。

| DuckDB 表 | 记录内容 |
|---|---|
| `ths_universe`、`ths_valuations` | 当日股票目录及五项估值，保留上游时间与本地接收时间 |
| `ths_limit_pools`、`ths_limit_details` | 涨停、炸板、跌停的完整名单与价格、封板等明细 |
| `ths_lhb_board`、`ths_lhb_institution`、`ths_lhb_departments` | 机构榜、净买卖金额与席位详情，单日和三日分别存储。因子只取单日 |
| `ths_lhb_unmapped` | 目录外或无法唯一映射的证券单独留存 |

`available_at` 采用本机首次成功接收该记录的带时区时间。估值或股票池上游时间略晚时取两者较晚值，跨日和收盘前时间会被拦截。机构榜按返回的交易日核验，延迟补采保留真实接收时间。下游使用多条数据时须取所有依赖的最晚可用时点，行情日与披露日分别存储。按 ETF 聚合还需核实历史有效成分、行业成交额与因子覆盖。

聚合命令接受经过覆盖和发布日期核验的 Parquet 导出。`session` 表示上海交易日，`symbol` 是六位 ETF 字符串，`thscode` 是带交易所后缀的成分股代码。各 `*_available_at` 必须带时区，并取对应数据最后一项实际可用的时间。

| 输入 | 所需字段与覆盖 |
|---|---|
| `--members` | `session, symbol, thscode`，每个历史交易日该 ETF 对应指数的完整有效成分 |
| `--baskets` | `session, symbol, member_count, available_at`，独立核验的有效成分总数和名单可用时点 |
| `--stocks` | `session, thscode`。情绪列为 `limit_up, limit_break, limit_down, pool_available_at`，三池定稿和所有页核实后记录各股 0/1。机构列为 `org_net_cny, turnover_cny, lhb_available_at`，只收单日记录，确认全榜覆盖后才能为未上榜成分记零。估值列为 `pb_mrq, pb_available_at`，按股票保存当时已披露财报版本对应的收盘快照 |
| `--filings` | `thscode, report, roe_pct, available_at`，`report` 为 `YYYY-1` 至 `YYYY-4`，每条历史版本独立记录真实公告时间，ROE 使用百分数原值 |

`--stocks` 与 `--filings` 可按已有数据选用。聚合输出 `symbol, factor, value, observed_at, available_at`，模型通过 `asof_feature_panels` 对齐北京时间 15:00。历史成分、财报披露版本和全量来源的核验是导入前提。

增强版输出到 `reports/factors_defensive_hithink`。先查 `hithink_coverage.csv` 的预训练、IS、OOS 覆盖。通过后，`ohlcv_vs_hithink.csv` 以相同 ETF、日期、标签及每边 6.5 bp 成本比较两版的预测 RankIC、净收益、日频夏普及基线指标。`factor_summary.csv` 提供各因子分段 RankIC。可用 `--report-dir` 为不同数据版本分别落盘。

### Carver 连续永续 CTA

```powershell
uv run ql-research-data futures-carver --start-month 2023-01 --end-month 2026-11
uv run ql-futures-carver
```

输出在 `reports/futures_carver`，包括 2022 年上市证据、2×2 消融、1×/2×/3× 成本表、IS 参数热力图、100 次随机平移与晋级记录。旧 3 币执行代码及现有两腿组合继续可直接运行。满足四项预登记门槛时，研究脚本会在 `reports/futures_carver/qualified_two_leg` 写出连续 CTA 与原 6-ETF 的复测结果。[实验口径](RESEARCH.md)

默认模拟盘使用币安公开 WS 与 REST，以及本地持久化现金撮合。订单按收盘价加减 2 bp 滑点并扣 10 bp 手续费，用同一事务写入账户、订单、成交和通知状态。旧版 Sandbox 可通过 `--legacy-sandbox` 启动。不同时间周期使用不同的 `--db`。

```powershell
# 1 分钟接真实公开行情作短测
uv run ql-paper-crypto --bar-spec 1-MINUTE-LAST --duration-sec 100 --db data/paper_smoke.duckdb
# 用短测已产生成交的 DB 做真实行情连接中断试验
uv run python tests/paper_live_recovery.py data/paper_smoke.duckdb
# 连续耐久测试与结果检查
uv run ql-paper-crypto --duration-sec 172845 --db data/paper_crypto_soak.duckdb
uv run ql-paper-check --soak-db data/paper_crypto_soak.duckdb
```

推送配置读取环境变量 `QL_FEISHU_WEBHOOK`，或 `QL_TELEGRAM_BOT_TOKEN` 与 `QL_TELEGRAM_CHAT_ID`。通知先入库，发送失败会重试，接收端可能收到重复消息。耐久验收命令需在测试实例退出后读取 DuckDB。它要求连续 48 小时、预热期后行情心跳正常、30 秒抽样间隔无超过 90 秒的缺口，并检查首个稳定小时以后 RSS 峰值增长是否在 64 MiB 内。

### 两腿纸面跟踪

```powershell
# 单次同步三币永续行情、补账、ETF 收盘信号、汇率折算并更新交易日志
uv run ql-daily-brief
# 单独补齐看盘台 4h 永续行情，不写账本或交易日志
uv run ql-daily-brief --klines-only
# 只补永续账本并退出
uv run ql-paper-futures --sync-once
# 常驻 BTC/ETH/SOL 双向永续模拟盘
uv run ql-paper-futures
# 永续冻结基线对账
uv run ql-paper-futures --reconcile
# 北京时间交易日 15:10 后，出收盘指令并结算尚未结算的上一单
uv run ql-etf-signal
# 交易日 09:30 后，单独结算已保存的开盘计划
uv run ql-etf-signal --settle-open
```

日报按北京时间自然日合并两个独立模拟账户，1 USDT 按 1 USD 估算。用欧洲央行最新已发布的欧元兑人民币和欧元兑美元参考价交叉换算。日初采用北京时间零点前的 ETF 最后一笔净值、永续零点已收盘净值及前一自然日之前或当天已公布的最近汇率。汇兑分项为日初永续净值乘汇率变化。缺少日初基准时标明缺失。 [欧洲央行参考汇率](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html)

永续补账会检查当前尚未收盘的标记价极值并按最新标记价估值，信号只吸收已收盘 K 线。ETF 会按顺序补齐上次记账后数据完整的交易日。两腿或汇率有一项失败时命令以非零状态退出，成功的补账可在重跑时复用。日报默认更新 [交易日志模板](TRADING_JOURNAL.example.md)，同日仅替换 HTML 注释标记内的卡片，手填区放在结束标记下方。可传 `--journal <路径>` 指定另一份日志。各行情源遇到系统代理连接错误时以 HTTPS 对该主机直连重试。

看盘台增量行情保存在 `data/binance_um/klines/desk-4h.parquet`。三币数据全部通过校验后一起原子替换，后续正式永续月档优先。增量文件独立于冻结回测输入。行情更新失败会保留旧文件，日报仍会尝试补账和写入，并以非零状态报告异常。

永续账户保存在 `data/paper_futures.duckdb`。唤醒或重启先按最后提交的时间槽补齐成交 K 线、标记价极值及已结算资金费，再继续订阅。交易、NAV、带符号仓位、保证金和游标在同一事务中提交。新账户从下一根 4h 开盘开始，离线期间的成交仍是按历史开盘与标记价估算的纸面成交。原生订单适配器作为独立切口，默认连接只有币安公开行情。

ETF 账户保存在 `data/etf_paper_ledger.duckdb`，每 10 个共同交易日复用原轮动规则。份额与结算使用未复权价格，整手向下取整为 100 份。下一交易日先卖后买，跳空导致资金不足时按实际开盘价缩减买入手数。默认收盘命令也会补记未结算的开盘。若上游后复权延迟，只有确认当日原始收盘、报价昨收一致且近期复权因子稳定时才暂估当日后复权。暂估数只用于当天信号，正式数据才写入行情库。非正价格或单日涨跌超过 21% 会拦截信号和结算，并留下闸门记录。 [验证总报告](reports/RESULTS.md)

## 全球 ETF、三币集成与组合风控

`uv run ql-portfolio-upgrade` 重放原 6 只 ETF、平铺和分桶 10 只 ETF、三币二元与 Carver 等资金集成，核对冻结净值后输出 14 组美元组合结果。初次运行会获取新增 4 只 ETF 的后复权日线，后续复用 `data/parquet/global_etfs_hfq.parquet`。需要本地原始行情、汇率和已生成的基线、Carver、两腿组合报告。命令只做历史研究，保留 `ql-portfolio`、两腿模拟账户及日报配置。

参阅[全球双腿与组合风控验证报告](全球双腿与组合风控验证报告.md)。[完整对照](reports/portfolio_upgrade/baseline_vs_new.csv)中，无后缀沿用原月初配权，`_calendar` 加入 ETF 交易日约束，`_guarded` 在相同日历上启用三项风控。另有[风险验收](reports/portfolio_upgrade/risk_assessment.csv)、[压力月](reports/portfolio_upgrade/stress_windows.csv)和[历史告警](reports/portfolio_upgrade/manual_alerts.csv)。可用 `--report-dir` 将复跑结果写入其他目录。

## BTCUSDT 盘口录制与执行回放

使用币安 USDⓈ-M 永续公开 WebSocket。无需密钥，不创建或提交真实委托。第一条命令在前台运行 125 分钟后退出，第二条使用最近一次完成的录制。已有数据时可以直接运行第二条。

```powershell
uv run ql-record-execution --minutes 125
uv run ql-execution-lab
```

- 录制写入 `data/btcusdt_execution.duckdb`。不同批次有独立 `run_id`，每约两秒事务提交，自动重连并记录异常。进度可读 `data/btcusdt_execution.status.json`。录制期间该库由写进程独占。加 `--preview` 可在 7 分钟后输出一份预览切片，调用 `ql-execution-lab --db data/<run_id>_preview.parquet` 单独检查。
- 表 `captures`、`market_events`、`stream_errors` 保存批次、行情及异常。主键为批次、流名、交易所编号。视图 `agg_trades` 提供聚合成交量和不含 RPI 的普通量，`book_snapshots` 提供五档与二十档买卖数组。交易所撮合时间 `trade_ms`、发布时间 `event_ms` 以毫秒计，本机接收时间 `received_ns` 以纳秒计。三者均为 Unix 时间。聚合成交无法复原每笔独立订单。
- 每个窗口模拟 5 分钟买 5 BTC。五档决策只用当时已收到的快照，二十档按撮合时间取最近过去一张。TWAP 与 OBI 各 10 份。支持 `--btc 5 --maker-bps 2 --taker-bps 5`，单笔数量须能均分为十份且每份为 0.001 BTC 的整数倍。传入 `--run-id` 选择旧批次，`--report-dir` 可另存结果。
- [执行报告](reports/execution_lab/REPORT.md)及[逐单成本](reports/execution_lab/parents.csv)给出统一基准价的模拟执行短缺。决策和队列假设见[实验设计](RESEARCH.md)。未买足的母单有机会成本记录，单独披露同组全额完成的结果。该实验不反推实盘排队位置。

检查最近一批数据的 SQL 示例

```sql
SELECT stream, count(*) AS events, min(trade_ms) AS first_ms, max(trade_ms) AS last_ms
FROM market_events
WHERE run_id = (SELECT run_id FROM captures WHERE state='complete' ORDER BY started_ms DESC LIMIT 1)
GROUP BY stream;
```
