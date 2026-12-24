# B · 用逐股机器学习发现单条 Alpha

现行路线自 2026 年 12 月 24 日 B4 结清后启用。每个信号都须说明模型从当时可用的逐股数据中学到了什么，如何改变买卖排序，在哪些时期与股票池内有证据支持。按[研究目标](docs/机器学习研究目标.md)和[接续说明](docs/接续.md)执行。运行记录与成品归因保存在本机。整线脚本按当前的 Git 版本选择模型，历史章节所列命令对应各自版本。三线长期名额为 A 三路、B 三路、C 两路。B 整线按三路验收，专项至多三路，旧四路结果单独统计。

## ML38 · 不同年份与股票池上的联合收益预测

[逐股训练的分组权重](docs/不同年份与股票池上的联合收益预测.md)。从三年六组二阶矩同时估计多个系数，比较偏重弱组、等组权、固定打分和删除交互后的分数。整线入口见[整线运行](docs/机器学习整线运行.md)。

## ML37 · 让股票预测兼顾不同年份和成交活跃程度

[逐步学习股票特征](docs/让股票预测兼顾不同年份和成交活跃程度.md)。从每只股票的持有期暴露出发，让拟合同时考虑不同年份及活跃股票，另外剔除三项常见方向的共同波动，比较持仓增量。

## ML36 · 用现金流修正预测价格模型的误差

[逐股事件与价格预测误差](docs/用现金流修正预测价格模型的误差.md)。先学价格方向，再学习哪些现金流预期变动包含新的信息。整线入口见[整线运行](docs/机器学习整线运行.md)。

## ML35 · 从预期修正的幅度学习股票方向

[现金流预期事件](docs/从预期修正的幅度学习股票方向.md)。按早期逐股样本学出的修正幅度分界，用后来已经兑现的收益更新分组预测，实测分组、合并及去掉事件的差额。入口见[整线运行](docs/机器学习整线运行.md)。

## ML34 · 同时学习期权差和活跃股票的收盘偏离

[活跃度与收盘价](docs/同时学习期权差和活跃股票的收盘偏离.md)。从历史股票中学习期权报价差与收盘偏离在不同交易状况下的预测能力。与固定权重、去掉新列及历史同组的配套研究逐项核验。整线入口见[整线运行](docs/机器学习整线运行.md)。

## ML33 · 怎样区分预期修正后的延续和反转

[盈利预期修正的方向](docs/怎样区分预期修正后的延续和反转.md)。仅在公司预期变动时观察价格、成交与修正幅度。用前期选择的分界逐日学习延续或反转，核对未来五日和真实日期持有的收益。

## ML32 · 隔夜与日内的交易变化如何影响未来收益

[学习逐日持仓的收益](docs/隔夜与日内的交易变化如何影响未来收益.md)。对实际持有期的两列股票特征做滚动学习，核实分数变动的惩罚能否降低换手与保留预测力。

## ML31 · 同类公司过去的误差能否预测个股回报

[历史同组学习](docs/同类公司过去的误差能否预测个股回报.md)。让每只股票沿其曾经所属的同类公司估计新特征的预测能力，按相同输入的固定斜率和去掉新特征的交易复核。整线入口见[整线运行](docs/机器学习整线运行.md)。

## ML30 · 逐项核对异组报价的覆盖和分母

[逐项覆盖](docs/逐项核对异组报价的覆盖和分母.md)。按有效报价的总量和计数计算另一组的均值，比较要求对侧信息前后的实际持仓和收益。

## ML29 · 借券条件相似时另一批股票的期权报价

[借券与跨公司预测](docs/借券条件相似时另一批股票的期权报价.md)。在借券条件相似的公司间，用另一批股票的期权差训练逐股预测，检验自身报价和借券变量能复现多少。

## ML28 · 在实际持仓中分离档内预测与基础评分

[分开检验持仓](docs/在实际持仓中分离档内预测与基础评分.md)。在单条表达式内训练逐股预测，比较只交易预测误差、固定方向、加回原分数和原分数本身。

## ML27 · 同档内的独立选股收益

[同档内的收益从何而来](docs/同档内的独立选股收益.md)。在逐股历史中分别交易档内学习的预测修正量和原始分数，核对独立收益及两者重合程度。

## ML26 · 按可交易日学习价格压力与成交状态

[交易日与个股预测](docs/按可交易日学习价格压力与成交状态.md)。在当地历史股票池里，按实际有可投资成员的日期学习价格压力、交易状态、风险与规模差异。

## ML25 · 在较小股票池学习公司与交易信息

[较小股票池的选股实验](docs/在较小股票池学习公司与交易信息.md)。在官方工作区用当地逐股数据拟合，按原始成员和窄池分别核对滚动预测。

## ML24 · 相似股票之间的信号差异

[分档和组内贡献](docs/从相似股票中学习增量预测.md)。独立整线领取后从主项目根运行 `python -B -X utf8 pipelines/discovery/run/ml_trial.py output/<folder>`。

## ML23 · 生产相关性回执的延迟核对

[区分数值时效与长期空白](docs/生产相关性回执的延迟核对.md)。抽取原先测过的生产相关性分项，低频核实到期以后的回执，不计产量。

## ML22 · 学习持有期内哪几天的收益

[持有期标签与逐股学习](docs/学习持有期内哪几天的收益.md)。在 Labs 逐日学习公司信息和定价差异，比较未来不同交易日收益的预测目标。

## ML21 · 从强弱股分组走到每日持仓

[公司信息与持仓变化](docs/从强弱股分组走到每日持仓.md)。在 Labs 逐股重训四列分类，区分拟合、股票池和持仓形成的作用。

## ML20 · 依据公司信息学习收益两端的分数

[分档和两端标签](docs/从强弱股分类到单条预测.md)。整线入口在主项目根运行 `python -B -X utf8 pipelines/discovery/run/ml_trial.py output/<folder>`。

## ML19 · 不同消息的预测持续多久

[当前观测与历史观测的作用](docs/不同消息的预测持续多久.md)。在 Labs 逐日学习新闻、社交关注和期权变化对后续收益的预测作用。

## ML18 · 用公司信息识别十日收益两端

[市值档内的逻辑回归和对照](docs/公司信息与未来十日强弱股.md)。在 Labs 实测投资者预期、电话会和内部人信息的覆盖及联合预测能力。

## ML17 · 按已有信息分档，学习档内预测

[档内选股与逐期比较](docs/相似评分内的逐股学习.md)。在 Labs 独立零模拟专项中，按两段训练期分别估计每项交互的预测力，在较晚的逐股样本中核对收益。

## ML16 · 学习两种信息相左时股票的后续表现

[条件预测和三方配对](docs/价格和另一项信息分歧时的逐股预测.md)。独立整线领取后从主项目根运行 `python -B -X utf8 pipelines/discovery/run/ml_trial.py output/<folder>`。

## ML15 · 分市场学习价格压力和近期下跌

[跨市场逐股预测比较](docs/跨市场逐股预测比较.md)。按各市场不同的股票池和日历估计模型，比较收益幅度、收益排名和固定预测。独立领单后从主项目根运行 `python -B -X utf8 pipelines/discovery/run/ml_study.py output/<folder> replication`。

## ML14 · 检验逐股树学习的中等波动率分组

[分组与配对](docs/波动率相近时的收盘偏离.md)。核对标签时点，按两组各七种方法比较新增分界点的作用。独立领单后从主项目根目录运行 `python -B -X utf8 pipelines/discovery/run/ml_study.py output/<folder> branch`。

## ML13 · 借券条件和期权报价

[借券条件与期权预测](docs/借券条件与期权预测.md)，按股票不同的借券条件拆开报价差。独立领单后，从主项目根运行 `python -B -X utf8 pipelines/discovery/run/ml_trial.py output/<folder>`。

## ML12 · 期权报价的组内与组间预测

[专项设计](docs/期权报价的组内与组间学习.md)。四项分组条件，每项六个配对。独立领单后从主项目根目录运行 `python -B -X utf8 pipelines/discovery/run/ml_study.py output/<folder> between`。

## ML11 · 在 Labs 核对逐股分组的未来收益

[分组设计与核对方法](docs/逐股分组专项.md)。零模拟专项。用 [ml_labs.py](run/ml_labs.py) 在官方环境中训练决策树和岭回归，保存验证期分组收益的逐期汇总。

## ML10 · 状态与预测斜率

[按流动性状态学习两组斜率](docs/股票状态与价格偏离.md)，与共同斜率配对。领取后在主项目根目录运行 `python -B -X utf8 pipelines/discovery/run/ml_trial.py output/<folder>`。

## ML9 · 从逐股预测误差学习

用[历史误差修正](docs/逐股误差修正.md)给当前股票打分。在主项目根目录运行 `python -B -X utf8 pipelines/discovery/run/ml_trial.py output/<folder>`。

## ML8 · 方向与幅度的贡献

用[分时价格专项](docs/逐股特征的方向和形状.md)检验固定反向、只学方向和完整直线。领单后运行 `python -B -X utf8 pipelines/discovery/run/ml_study.py output/<folder> direction`。

## ML7 · 逐股特征的方向和形状

比较[固定方向、逐日学习的直线与折线](docs/逐股特征的方向和形状.md)。新领单后在主项目根目录运行 `python -B -X utf8 pipelines/discovery/run/ml_study.py output/<folder> shape`。

## ML6 · 用历史股票的相似度预测未来收益

[四维股票排名模型](docs/相似股票与未来收益.md)用已兑现收益标签估计打分方向。每类首个学习版在模拟前就指定固定对照。整线新领单后在主项目根目录运行 `python -B -X utf8 pipelines/discovery/run/ml_trial.py output/<folder>`。

## ML5 · 先选股票，再看未来收益

在官方分析工作区用早期逐股历史学习决策树和岭回归，再比较固定规则和训练所得股票组的后续五日收益。只交聚合证据，详见[逐股分组专项](docs/逐股分组专项.md)。

## ML4 · 按历史股票群体学习

ML4 的整线按每只股票过去的市值或成交量分组历史拟合，对照为相同三项输入的固定打分。详见[分组逐股学习](docs/分组逐股学习.md)。执行命令与下文 ML3 相同，该版本用分组回归自主生成方案。

## ML3 · 从滚动学习到顾问入库

在同一条表达式内用历史截面估计两个特征的权重。独立执行者从逐股字段生成训练任务，模拟过关后补测相同输入的固定打分，按原顾问标准逐项核验、串行重查入库和保存归因。新整线领单后执行 `python -B -X utf8 pipelines/discovery/run/ml_trial.py output/<folder>`。见[实测与核账](docs/机器学习整线运行.md)。

## ML2 · 期权分歧与收盘压力

把滚动岭回归的五个截面统计量放进单条 Fast Expression，在两套逐股特征上分别比较固定系数和按日期更新的系数。详见[逐股面板回归](docs/逐股面板回归.md)。本轮领单后用 `python -B -X utf8 pipelines/discovery/run/ml_study.py output/<folder> panel`，数值测试用 `python -B -X utf8 pipelines/discovery/run/test_panel.py`。

## ML1 · 价格压力与后续相对收益

首项实验检验成交量异常是否改变短期价格压力与随后相对收益的关系。逐日训练岭回归，以固定反转、固定收盘偏离和仅主效应的回归作对照。每个模型直接生成一条独立的 Python REGULAR。执行者领取专项后，在 WorldQuant 主项目根运行 `python -B -X utf8 pipelines/discovery/run/ml_study.py output/<folder>`。本机合成测试入口为 `python -B -X utf8 pipelines/discovery/run/test_ml.py`。

## 历史路线

B1 至 B4 已归档，下面的指令只用于查阅旧实验。现行研究禁止沿用持仓变体生成器起题。

### B4 · 持仓变体与顾问核验

适用美股 TOP3000、Delay 1、REGULAR、FULL。以同一账号已测的选股表达式为起点，研究持有期、同行比较范围与单股权重上限对交易表现的影响。输入是完整的顾问模拟历史、可查的日盈亏、已交名单和现役储备。运行时从账号补齐本地快照。所有实验数据保留在本机。

### 检查顺序

平台检查可能先返回空内容。只要候选仍在核验窗口内，已受理且到期的请求优先于新候选，等待多次后仍保留回查机会。完整检查最早在上次空响应后 150、240、300、360 秒分别回查，此后每次至少间隔 360 秒。已取得完整检查而生产相关性仍缺结果时，另取同一 ID 的分项回执。单查达到 4 次仍缺结论时，再核对一次完整检查。分项实测超过或等于适用上限的候选退出本轮核验。

完整检查与生产相关性单查各自的最小间隔为 30 秒。任一核验接口返回 429 后，两种核验至少暂停 60 秒。一个新 ID 的首次完整检查获得 HTTP 200 后，通常至少等 60 秒再查下一个新 ID，完整检查受限后的 10 分钟内增至 120 秒。以平台返回的更长 Retry-After 为准。新 ID 的先后取决于训练段表现和与已交、现役储备的实测重叠。

### 独立执行

在主项目根目录领取派发号，核对运行手册、账号其他在途、时窗与剩余名额。新开局只在新目录执行。每次执行使用一个浏览器工作页，连接与登录遵循主项目浏览器说明。

```powershell
python -B -X utf8 research-runtime/run/wq_runtime.py B claim <ticket>
python -B -X utf8 pipelines/discovery/run/discovery_session.py output/<folder>
```

执行入口生成本轮候选并维护 4 路模拟。按派发号设随机种子，预估筛选使用顾问模拟的训练段和截至 2022 年末的盈亏。在完整表达式对应的训练记录中选出表现较强且与现役库重叠较低的交易。按衰减、行业中性化和权重上限构造持仓变体。衰减增加通常意味着更多沿用前几天的目标仓位。细化中性化范围会缩小同行比较范围。对成交较频繁的交易优先考察延长持仓，对周转较低的交易也考察缩短持仓。每个选股表达式在每轮最多测试一种新设置，优先分散交易来源和回测日盈亏，按当轮新种子打破近似并列。派发前排除历史上已有的完整公式与设置。

验收用实际模拟和顾问检查，按共用口径比较对全部已交的近四年、对现役储备的全期日盈亏。全历史去重。合格者在入库锁内重查名单、新增记录并回读。收益归因回归只用共同开发样本，按参照原交易的回归系数乘其同期盈亏，另列未解释的余额。同一资金规模下的盈亏差额与回归余项分别记录。明细还列出原交易盈利和未盈利日的新交易盈亏、日盈亏标准差、换手与改善年份数。

执行者查看 search.json、checkpoint.json 和 results-state.json。按实际反馈检查字段、错误和名额，等待时保持进程。中断先对账，同目录重入不会重发未确认的模拟。额度守卫停发、读数失效或收到暂停立即停止新增，保留断点，核实在途和页面清理。按手册交回未决项。无暂停时到 drain 停发，最迟到 end 停止入库。

每条入库记录会生成 attribution.json、以 ID 命名的归因明细和共同日盈亏 CSV。执行者结合明细中的交易表达式，用通俗中文在 attribution.json 的 summary 补充买卖方向、主要参照交易和各自贡献，定量结论与明细对账。文件由进程追加，待关闭后合并文字。核对 browser-cleanup.json、空在途、逐对共存、检查回执和成品数后，在主项目运行 `python -B -X utf8 research-runtime/run/wq_runtime.py B finish '结果和文件位置'`。

### 验证

主项目运行 `python -B -X utf8 pipelines/discovery/run/test_discovery.py`，合成样本覆盖提案、归因、检查单、去重、请求状态和整轮核账。慢速检查测试连续加入新候选，验证等待多次的旧任务仍能取回结果。交回后由改进者运行 `python -B -X utf8 pipelines/discovery/run/discovery_audit.py output/<folder>` 复算归因、核对日盈亏原件，检查中文解释后再 collect。实测以运行环境按版本登记的独立开局为准。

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
