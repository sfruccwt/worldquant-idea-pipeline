# B · 单条 Alpha 自主探索

从 WorldQuant BRAIN 顾问的实际研究需求出发，设计一套可重复运行的普通 Alpha 挖掘管线。可根据市场、延迟、限时主题与金字塔覆盖选择任务。研究起点、数据分析、信号构造和增强方法由研究者决定。产出以实际合格新增和成品收益归因为准。

## B1 · 从交易收益筛选单条预测

适用美股 TOP3000、Delay 1、REGULAR、FULL。输入为同一账号完整的顾问模拟历史、可查的日盈亏和共用的已交及顾问储备。运行时用账号历史补齐本地快照。所有实验数据保留在本机。

### 独立执行

在主项目根目录领取派发号，核对运行手册、账号其他在途、时窗与剩余名额。新开局只在新目录执行。每次执行使用一个浏览器工作页，连接与登录遵循主项目浏览器说明。

```powershell
python -B -X utf8 research-runtime/run/wq_runtime.py B claim <ticket>
python -B -X utf8 pipelines/discovery/run/discovery_session.py output/<folder>
```

执行入口生成本轮候选并维护 4 路模拟。按派发号设随机种子，预估筛选使用顾问模拟的训练段和截至 2022 年末的盈亏。先按日盈亏相似度合并高度重叠的交易，从不同组抽二至四路交易。每路原信号做横截面排序并居中，缺失贡献记零，按原交易日盈亏波动的倒数给分，权重设上下限。合成一个标量后用统一的行业或市场中性化和衰减，形成单条股票预测。

历史交易等风险相加只能近似新预测的表现。先按原交易的训练段质量和对现役库的历史重叠程度选择构件，优先测试全期及后段风险调整收益较高、与参照和同批提案较少重叠的候选。排序、缺失处理和统一中性化会改变持仓。验收用实际模拟和顾问检查，按共用口径比较对全部已交的近四年、对现役储备的全期日盈亏。全历史去重。合格者在入库锁内重查名单、新增记录并回读。收益归因回归只用共同开发样本，按各参照的回归系数乘其同期盈亏，另列未解释的余额。

执行者查看 search.json、checkpoint.json 和 results-state.json。按实际反馈检查字段、错误和名额，等待时保持进程。中断先对账，同目录重入不会重发未确认的模拟。周额度过期、降至 5% 或收到暂停立即停止新增，保留断点，核实在途和页面清理。按手册交回未决项。无暂停时到 drain 停发，最迟到 end 停止入库。

每条入库记录会生成 attribution.json、以 ID 命名的归因明细和共同日盈亏 CSV。执行者结合明细中的交易表达式，用通俗中文在 attribution.json 的 summary 补充买卖方向、主要参照交易和各自贡献，定量结论与明细对账。文件由进程追加，待关闭后合并文字。核对 browser-cleanup.json、空在途、逐对共存、检查回执和成品数后，在主项目运行 `python -B -X utf8 research-runtime/run/wq_runtime.py B finish '结果和文件位置'`。

### 验证

主项目运行 `python -B -X utf8 pipelines/discovery/run/test_discovery.py`，合成样本覆盖提案、归因、检查单、去重、请求状态和整轮核账。交回后由改进者运行 `python -B -X utf8 pipelines/discovery/run/discovery_audit.py output/<folder>` 复算归因、核对日盈亏原件，检查中文解释后再 collect。实测以运行环境按版本登记的独立开局为准。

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
