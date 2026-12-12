# V3 独立开题设计

V3 沿用 V2.1 的自动成品检查、独立复核和回测反馈增强。独立开题使用公用随机主题队列，题内保留研究自主性。待增强事项优先处理。

## 经济主题与自主经济想法

[主题配置](../run/brain-idea-themes.json)保存 21 个经济主题的简明定义、开放性例子和自主构思提示词。经济主题指选股信号希望刻画的经济现象或经济特征。研究预测说明谁相对谁、在何种条件下、未来多久、收益方向如何；字段和公式对应实际预测。收益生成机制的具体解释和识别可按研究问题开展。

> 围绕抽中的经济主题，从不同经济现象和研究角度主动发散。示例仅用于理解主题，也应考虑示例之外的研究方向。最终选择一个具有经济含义、可以检验的收益预测。

BRAIN 字段用于构思、度量信号和公式实现。论文、研报、论坛、市场观察与字段都可以启发自主经济想法。

## 共用队列与双来源轮换

所有执行者使用同一个开题状态文件。每轮随机打乱 21 个主题，每次独立开题取队首，直至队列用完后重新随机排列；新一轮避免与前一轮最后一个主题立即重复。状态随抽取保存，续跑继续原队列。

独立开题按自主经济想法、已有 Alpha 交替分配。已抽主题没有可供选择的 Alpha 时，使用自主经济想法，下一次独立开题仍优先安排已有 Alpha。待增强事项不消耗主题队列或来源轮换机会。

### 已有 Alpha 的候选池

一级因子库使用本地主题索引，每条保留一个用于抽取的主要经济主题；独立的其他信号含义可作为研究记录。未明确主要研究对象的复杂组合或信号保留在原库，待辨析后补充索引。完整公式、原研究预测、设置及真实历史回执供研究时查阅；已有 Alpha 的评级只描述原版本的回测表现。简单公式可沿输入、方向、比较关系与最终排序读出选股信号。原文缺少收益预测时，区分公式能直接读出的含义和本题提出的方向、期限及研究依据。

同一主题的 Alpha 先随机洗牌。候选池至多 11 条时，将剩余候选全量提供；超过 11 条时分成数量尽可能均衡的小组，组数为向上取整的候选数除以 10。例如 32 条随机划成 4 组，每组 8 条。每次提供下一组候选的简要资料，Agent 选择一个 Alpha 形成研究起点，随后读取该 Alpha 的完整资料。当前小组在本轮展示后退出，其他小组依次抽取。

组轮换完成后，从尚未实际选作研究起点的 Alpha 重新随机分组；已展示但未选中的候选保留。全部可用 Alpha 均已选过一次后，重新开始该主题的候选轮换。小池同样优先尚未成为起点的 Alpha。若当前候选无法形成有经济依据的选股问题，记录具体结题原因并结束这次开题。其他执行者已领取、尚在研究的 Alpha 不重复派发。

## 共用开题入口

在项目分支中使用 [开题调度器](../run/brain_idea_opening.py)。默认主题配置位于 `run/brain-idea-themes.json`，共享状态位于本地 `output/idea-v3-opening/openings.json`。一级库及主题索引位于本地 `output/level1-materials/inventory.json` 和 `idea-theme-index.json`。本地数据和实际研究记录均由工作区提供。

索引格式为包含 `items` 数组的 JSON，每项有 `alpha`（一级库 Alpha ID）及 `theme`（1 至 21 的主题编号，未辨析的条目为 `null`）。索引按原始预测和实际选股信号建立；新入库资料在确认主题后补入索引。执行者支持显式指定 `--inventory`、`--theme-index` 和 `--state`。同一次 V3 生产中的所有执行者使用同一个 `--state`，各自使用独立运行目录。

从仓库根目录领取本次研究起点，例中运行目录只是启动参数示例。

```powershell
python run/brain_idea_opening.py --workdir output/alpha-idea-v3-01 claim
```

`claim` 返回当前已领取起点或下一起点。已有 Alpha 路径返回本组选股信号的标题、公式、已有预测和主要回测指标；自主路径返回主题定义、例子及提示词；待增强路径返回失败原因、冲突对象和原回执。已有 Alpha 从本组选择一个，再登记本题名称。

```powershell
python run/brain_idea_opening.py --workdir output/alpha-idea-v3-01 begin --family example-idea --alpha SELECTED_ALPHA_ID
```

自主经济想法和待增强事项登记 `begin --family example-idea`，省略 `--alpha`。`begin` 写入当前研究家族及所选起点编号，续跑调用 `claim` 或 `status` 可读取相同起点。开题的实际经济预测在首个提案中登记。后续候选及对照使用同一 `family`，不同题使用不同版本编号。

`begin` 返回的 `baselineRequest` 采用已实测的完整公式和原始设置。复用整式的提案设置 `useStartingAlpha: true`，保留预测和独立复核意见。以该版本为基线的增强提案填写已登记的父版编号。仅取部分信号时另写首版，按实际表达式和设置查找回执。

`campaign.py` 以登记的研究家族作为唯一新增请求的选题范围，并自动保留开题编号、来源、主题与起点 Alpha ID。运行目录的 `slot-allocation.json` 仍提供实际回测名额；调度器决定当前研究家族。启动真实研究前按现有 BRAIN 登录、浏览器传输和名额协调说明执行。传输 worker 的运行目录须与开题入口一致。

```powershell
python output/alpha-idea-multi-agent-20261204/campaign.py --workdir output/alpha-idea-v3-01
```

收齐本题回测和自动入库检查，写下结题依据，再关闭并领取下一题。

```powershell
python run/brain_idea_opening.py --workdir output/alpha-idea-v3-01 close --reason "本题的具体结论"
python run/brain_idea_opening.py --workdir output/alpha-idea-v3-01 claim
```

## 题内反馈与归因

生产执行者继续负责选题、独立设计复核、公式自查、送测和入库。改进研究在独立分支读取已有回执，研究发现与正式生产版本分开记录。手头一轮在途时，可准备同一问题的两种后续对照，说明哪种结果会改变下一步。回执到齐后按证据取舍，保留独立复核。收口前不开新题。

写提案时，把能被推翻的判断写进原有的 `prediction` 和 `test`。例如，若下跌源于短时卖压，交易冲击越大的股票随后回升应越明显。如果加入反转信号后只降低了组合风险，这一结果支持分散化，卖压解释仍待检验。回测后才想到的解释记作新假说，在后面的对照中检验。经济解释的证据不改变入库标准。

### 看本轮结果

```powershell
$state = "output/alpha-idea-v3-01/results-state.json"
python run/brain_idea_feedback.py example-idea --state $state --brief
python run/brain_idea_feedback.py example-idea --state $state --preview draft.json
```

简报按 `predictionIndex` 从 0 起引用原预测，给出测试项、实际表现、资格问题、冲突对象与同设置下相对登记父版的变化。收益率、换手和回撤沿用回执中的小数。历史复用标为 `archived`。不加选项可读完整笔记、回执与待增强事项。

收到平台 `UNITS` 警告后，若定位到用加法判断缺失的写法，检查点的 `roundFeedback` 和简报会给出分项判缺的建议。下一批登记前可用 `--preview` 查同题草稿中重复出现的写法。草稿为提案数组，放在生产批次目录外。提示只对应历史警告，需核对变量含义、缺失值行为与改后算子数。工具不修改或派发公式，最终请求仍走完整自查。

### 比较两个版本

```powershell
python run/brain_idea_feedback.py example-idea --state $state --compare BASE_ID NEW_ID --pnl-dir output/local-cache/daily-pnl
```

选用本题或引用记录中的两个已完成版本编号。先读运行目录的 `daily-pnl`，再查指定目录中按 Alpha ID 命名的 JSON，可重复指定。缺失时列出所缺回执。设置不同则列出差异。命令只读本地，依赖 NumPy 和 pandas。

选对照以研究问题为准。若新版本既改变权重又延长窗口，先与同窗口、未改权重的版本比，再比较两种权重下延长窗口各自带来的变化。`isRegisteredParent` 只表示登记关系。股票池、可用字段、筛选和持仓限制一起变化时，差值只能归给整组改动。

共同日期的日盈亏按全额账本折算基点，保留双方独有天数、共同样本中空缺的整月、平台总盈亏与可见日额合计的差异。夏普按日均值除以样本日标准差再乘 √252 重算。分别先替换均值和先替换波动，取两条路径的平均贡献，两项加总等于夏普变化。`priorRiskComparison` 用每年开始前已有共同日的两版波动比缩放基版，列出随后一年收益差和实际波动。估计风险相近，实际风险仍可能不同。

均值差使用 20 阶 Bartlett HAC 近似 95% 区间。数据不足时只给点估计。区间以已选版本为条件，未修正多次选版。若同一套回测决定了选版，分年结果只说明表现是否集中。解释股票为何跑赢还需要持仓或个股对照，尤其是能区分竞争解释的可观测事实。

### 从入库成品追到原始对照

```powershell
$research = 'run/brain_idea_evidence.py'
$history = python $research --state $state --pnl-dir output/local-cache/daily-pnl | ConvertFrom-Json
$history.roots | Select-Object version, role, test, @{ n = 'count'; e = { $_.members.Count } }
$history.outside
$history.sameDailyPnl.groups
```

沿登记的父版逐级追溯，也读取明确引用的其他运行目录。结果按起始版本分组，保留原预测、试验目的、提案或对照身份和每条入库成品的路径。指向外部 Alpha 或缺失父版的另列。共同起点不改变入库数，也不能据此推断成品持仓或收益相同。

提供日盈亏目录后，在追溯结果中另列所有已完成版本里可见日期和单位资金日盈亏逐日相同的组，并报告缺少曲线的版本数。比较跨题相同曲线时，查看它们各自的原预测与对照。公式修正可能使相同盈亏通过原先未通过的检查，保留两条回执。仅凭相同的历史盈亏不能替代入库去重规则或判定未来持仓相同。

### 增强后还剩多少独立于原组合的收益

```powershell
$targets = ($history.roots | Where-Object version -EQ 'ROOT_ID').members.version
python $research --state $state --targets $targets --controls BASE_ID --pnl-dir output/local-cache/daily-pnl
python $research --state $state --targets PRODUCT_ID --controls FIRST_ID SECOND_ID --pnl-dir output/local-cache/daily-pnl
```

用本运行目录内的版本号指定目标与对照。每个目标等名义资金，先与等资金对照组合比较，再用更早年份的日盈亏估计目标对各对照的载荷。每年只用上一年底已知的载荷乘以该年的对照收益，截距留在剩余项内。单列逐年载荷、平均贡献、剩余收益和扣除对照后减少的方差比例。对照缺乏独立变化时跳过无法估计的年份。未计入的共同月份及每条曲线排除的交易日数一并保留。

只读取本地日盈亏。缺一条就列出缺失的 Alpha，避免悄悄改动组合。对照选择、覆盖、设置变化、交易成本和筛选历史都影响结果。联合信号先与两个单项对照及其组合比较，若仅有单项暴露和风险变化能解释的收益，就不据此主张额外的交互机制。要归到具体股票和事件，还需逐股仓位或独立重建并检验其与原策略的联动。

### 衡量已有储备能复现多少

```powershell
python $research --state $state --targets $targets --reference-of ADMISSION_VERSION
```

以某条已经做过逐对比较的版本号指定名单。命令读取那次准入记录的 `admission.pairs`，保留当时的已交与储备范围。用开跑前已有的策略比较本轮成品时，选择首条成品入库之前、名单完整的比较记录。目标不得已在该名单内。保留全部目标和全部对照共同的交易日，按各自总名义资金折算日盈亏。缺少记录时列出相应 Alpha。

此项依赖 SciPy，按现有布局从运行目录的同级储备库读取详情，并从各研究目录和指定的 `--pnl-dir` 读取日盈亏。`equalBook` 是两个等额组合的比较。`priorBook` 将每年以前的日盈亏分别减去自身均值，选择一组非负、合计为一的权重，使差额波动最小。在下一年固定权重，用实际日盈亏计算日均差、相关性和抵消的方差。日均差额的区间采用 60 阶 Bartlett HAC。训练期没有目标波动时跳过该年。

组合之间可能持有相反的股票头寸，账本等额不保证合并后的股票仓位相等。过去的涨跌能被跟踪和平均收益能被复现是两个判断。将同时期筛选出的策略隔年比较，仍有共同的历史选版偏差。存量对照供研究解释，准入仍沿用本轮逐对规则。

### 找出等待环节

```powershell
python run/brain_simulation_usage.py $state --slots 3 --until (Get-Date).ToUniversalTime().ToString("o")
```

在名额固定的时段内，从受理到收到终态回执计算在途时间。已结清时可省略截止时间，统计到最后一条终态回执。分别查看各并发数的时间和同题、换题的全空间隔。轮询等待计入在途时间，空档还包括研究与成品检查。此处无法推算服务器算力占用或账户额度。比较改版时同时保留每百次受理的去重入库数、每小时去重入库数和失败原因，避免单看忙闲。

## 待增强事项及成品检查

所有 Excellent 或 Spectacular 实际回执（包括研究对照）沿用 V2.1 机械执行资格、去重和共存检查。实际未通过的不同成品记录具体失败检查或相关冲突，进入待增强清单。

本题收口后 `claim` 优先领取已结题的待增强事项，优先本运行目录，也可领取其他运行目录已结题的待办，包括已达到产出目标的运行。跨目录待办保留原回执和设置引用，结题决定记回原成品所在目录。若尚有待办，但其原题仍在研究或已由其他执行者领取，返回 `waitingForEnhancementTodos`。已有在研题按其研究思路收口。待办新轮的首个提案必须把 `parent` 和 `enhancementTodo` 指向领取的失败成品版本，并提供新的明确经济预测。独立复核和公式自查按原流程进行。待办结题时 `close` 记录实际结题原因，后续新产生的待办继续优先处理。全部待办结清后，恢复独立主题队列。

## 持续生产

默认持续挖掘 Excellent 和 Spectacular。主题轮换只用于拓展研究方向，每轮 21 个主题结束后继续抽取。待增强事项优先逐条处理，缺少新预测或进一步改法时可直接记录结论并关闭。

同一生产批共用开题状态，跨目录按 Alpha ID 与完整公式和设置去重。执行器等待其他执行者的同式在途结果，已有匹配回执时直接复用。每个目录的 `checkpoint.json` 给出本地 `admitted` 和全批去重后的 `sharedAdmitted`。开题状态中未指定 `target` 时不限产出数量。如需限量，`target` 指这批共享状态下实际入库的成品总条数。

运行目录与浏览器传输目录保持一致，放在研究数据工作区的 `output` 下。暂停时在运行目录创建 `STOP`，停止派发，收齐在途并完成高评级回执检查。恢复时移除该目录的 `STOP`，沿用原目录与共享状态。正式 Alpha 提交独立于本研究管线。

派发明确返回 401 且没有模拟 ID，或活动查询明确返回 401 时，执行器暂停同一会话的队列，并在下一轮检查点显示 `waiting_for_login`。按登录说明恢复原账号，执行器间隔至少 30 秒只读核对一次账号。核对通过后，按原模拟 ID 继续收取在途结果，未派发的版本继续排队。已被 401 拒绝的请求保留原回执，核对确实未受理后再按原公式和设置登记新版本，执行器不会自动重发该请求。

## 离线验证

```powershell
python run/test-brain-current-idea-preflight.py
python run/test-brain-idea-opening.py
python run/test-brain-idea-evidence.py
```

验证主题与来源在执行者之间共享、断点续取、组内抽取范围、组间不放回、已选 Alpha 拆组后排除、待办优先、结清约束和实际 worker 的家族登记范围。V3 开题规则等待真实试跑后固定稳定版本。
