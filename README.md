# A · 继续改进 Idea 管线

从 [V5](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/26e787027e4911a251c11de75dd1798aada50534) 出发，聚焦 USA D1 单条普通 Alpha。保留提出预测、检验和反馈增强的主线。过程可选经济假说或直接声明可测预测，成品附收益归因。

本分支与主工作区的研究运行环境 v2 配套，工作树位于 `pipelines/idea`。由独立执行会话领取任务，使用分配目录，通过 `run/brain_v5_research.py` 登记，`run/brain_v5_session.py` 执行。可将 `thesis.mode` 设为 `predictive`，保留比较与否决条件，按可测结果复核。专项研究不入库。整线按同版至少三轮，每轮自主选择 20–60 分钟，累计每小时至少 8 条验收。

## 完整检查优先版

前版两轮独立实测中，第二轮的重复单查占用了完整检查的回收时间。新版沿用开题与归因方法，按到期时间优先回收已启动的完整检查。首次被限流时等退避到期，取得完整检查的成功响应后才安排生产相关性单查。最多同时等待三份空白完整表，另受滚动启动数和服务退避约束。首次检查在合格候选中依次优先全池夏普和 Fitness，完整表、数据多样性和逐对共存要求保持一致。

人工核销仅在本地保留经授权的单笔凭据。新一轮读取原始请求，用完整公式和设置过滤选题、登记与实际派发。刷新同一账号历史时，按原始时间、公式和设置将迟到记录写入本轮 `settlement-readback.json`，不重发、不计数。普通传输超时仍保持未决，须凭原始记录对账。

## 美股 D1 分散选题版

**用途。** 在 4 路独立实测中检验同一问题。把盈亏来源不同的几个信号放进同一条选股规则，能否在可投资约束下保留正收益，并与当前已交及储备共存？沿用 V5 的预测登记、模拟回执和入库事务。开题改用开发期日盈亏筛选互补信号，按实测冲突与收益不足调整下一批。平台自相关按现役规则用本地逐对复算，保留平台明确失败拦截。成品附收益分解。

### 独立执行

在主项目根目录使用共用研究运行环境 v2。长期改进者用 `A prepare trial` 发布，执行者在全新会话用 `A claim` 领取，核对 4 路名额、其他在途、周额度和时限。收到暂停、活动目录出现 STOP、周额度剩余不超过 5% 或有效读数过期时只做收尾。原 V5 的研究状态独立保存。

执行者就本轮的研究问题自主决定信号数量、预期和事前否决条件。启动一份进程，整轮复用一张工作页。将示意目录换成领取的 `folder`。阈值用小数表示。

```powershell
python -B -X utf8 pipelines/idea/run/brain_idea_start.py output/<folder> '本轮研究问题' '可检验预测' --sizes 2 3 --min-sharpe 1.58 --min-constrained-return 0.02
```

1. **选题与测量。** 用最近完整的顾问模拟历史增量刷新全账号记录。保留美股 D1、同样本窗口且有可用开发期日盈亏的交易。按开发期风险调整收益和公式复杂度取舍，近乎同一条盈亏曲线只保留一个。试验池用事前交易数、当轮随机种子和历史资料生成。收益和共存预测取自标准化日盈亏的线性近似，最终公式将个股的截面标准分相加，执行统一的交易设置。两者的权重与覆盖范围可能不同。
2. **反馈。** 每次发布前冻结题目、来源、否决条件、完整公式和设置。在开发样本内优先取与现有曲线及本轮已测预测重合较少的搭配，降低反复使用同一信号和实测受阻信号的优先级。全池夏普和同本金可投资情景的年化收益共同检验预测。模拟、平台检查和共存各自判定。
3. **资格。** 所有成品都需要本版新测 ID、合格模拟、数据多样性、同 ID 的有效生产相关性与全部已交及现役储备的逐对共存证据。先启动完整表，等待期间单查生产相关。最终入库持共用锁重读名单，按最新提交明细重算本地自相关。停发后至截止时间继续核验，待核留在本轮。无正式提交操作。
4. **收益归因。** 按 `development.json` 的原始公式和 `results-state.json` 的 `benchmarks` 核对每笔成品。执行者将参照 ID 与简短中文交易方向写为本轮 `trades.json` 对象，描述明确做多、做空哪类股票。可在等待检查时逐步补充。进程退出后运行下列命令，回读 `attribution.json`，逐条核对数字与交易描述后 `A finish`。没有成品时交空对象。

```powershell
python -B -X utf8 pipelines/idea/run/brain_idea_trial.py output/<folder>
```

归因使用回测每日盈亏，在共同日做含截距的多元回归。各参照同期盈亏乘估计斜率得到可复现金额，余差包括截距和非共同日的全部盈亏。拟合度单列。共同日不足或参照完全共线时按年份分解实际盈亏。每个 ID 有 `returns-<ID>.json` 和 `pnl-<ID>.csv` 支持重算。参照交易会有重叠，结果是对同期收益的估算，不能识别具体持仓的因果贡献。

**复核。** 运行 `python -B -X utf8 pipelines/idea/run/test-brain-idea-trial.py` 做离线回归。既有 V5 的手动登记和研究脚本仍可供专项使用。实测以运行环境的版本、轮次、入库和归因清单为准，按首轮发布至末轮交回的总时间统计。部署依赖主项目现有本地账户历史、曲线、提交检查、浏览器与运行环境。所有运行材料留在本机。

## 版本导航

| 分支或版本 | 主要用途 |
| --- | --- |
| [v1.0.0](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/v1.0.0) | 经济问题起步，四类增强方向的基线 |
| [V2](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/v2-backtest-guided) · [V2.1](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/v2.1-auto-admission) | 依据回测反馈调整，自动核验入库和待增强项 |
| [V3 开题](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/v3-random-opening) · [V3 持续生产](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/v3-continuous) | 分散开题、记录跨题进展 |
| [V4.2](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/8cceec3758bef53b904b2f07a5191ef6f7682a23) · [V5](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/26e787027e4911a251c11de75dd1798aada50534) | 顾问验收、独立执行和产量复核的历史版本 |
| [Theme](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/codex/theme-pipeline) | 定向主题研究 |
| [A · idea-continuous](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/idea-continuous) | 从 V5 继续改进美股 D1 Idea 管线 |
| [B · open-discovery](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/open-discovery) | 自主设计新的单条 Alpha 挖掘方法 |

用本地 Git 固定每次实测所用版本。阶段性成果与最终交付同步到 GitHub，发布时间由各线自行选择。同步时说明变动、适用范围、运行入口和验证情况。仓库只保存可公开的研究方法、源码和说明，运行数据和账号材料保存在本地。
