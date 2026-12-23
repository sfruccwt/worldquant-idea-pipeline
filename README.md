# A · 继续改进 Idea 管线

从 [V5](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/26e787027e4911a251c11de75dd1798aada50534) 出发，聚焦 USA D1 单条普通 Alpha。保留提出预测、检验和反馈增强的主线。过程可选经济假说或直接声明可测预测，成品附收益归因。

本分支是新一轮起点。与主工作区的研究运行环境 v2 配套，工作树位于 `pipelines/idea`。由独立执行会话领取任务，使用分配目录，通过 `run/brain_v5_research.py` 登记，`run/brain_v5_session.py` 执行。可将 `thesis.mode` 设为 `predictive`，保留比较与否决条件，按可测结果复核。专项研究不入库。整线按同版至少三轮，每轮自主选择 20–60 分钟，累计每小时至少 8 条验收。实测结果待记录。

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
