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

收到平台 `UNITS` 警告后，若定位到用加法判断缺失的写法，检查点的 `roundFeedback` 和简报会给出分项判缺的建议。登记前用 `--preview` 查看同题重复警告。跨题增强的首批草稿可用 `--state` 指定已有回执文件。如果草稿沿用直接父版的变量定义、在已报警的判缺加法后追加字段，提示会覆盖整个新判缺式。回放已有批次时，只引用登记前可见的警告。

草稿中若同时用行业中性化的全天收益字段和价格分段收益判断方向，`signComparisonHints` 会在首批提示可能的单位冲突。适用范围是已对各乘数做乘积判缺、用 `max` 判断各项是否全负的写法。候选公式逐项和零比较，直接拆分超出 64 个算子时，尝试在判缺与判断方向时复用同一项乘积。预览给出直接拆分和复用后的算子数、是否超限及候选全文，保留原草稿。用价格分段之和替换全天收益字段会改变信号定义，按另一个研究版本记录。

要求一段历史完全无缺失时，`historyConcentrations` 按计数前相同的变量定义、输入和窗口，跨题查找登记前已有的集中度失败。列出当时的中性化设置、日期、权重和同窗口检查总数，另列较短窗口的通过、失败次数。它提示哪种覆盖要求值得单独对照，后续选股和组合设置可以不同。预览不拦截登记。

草稿为提案数组，放在生产批次目录外。需核对变量含义、缺失值行为与改后算子数。工具不修改或派发公式，最终请求仍走完整自查。

简报的 `subMargin` 是平台所列子池夏普减去该版本的门槛。父子版本设置相同时，`changeVsParent` 并列给出子池夏普、门槛和差额的变化。子池夏普提高而差额缩小，说明门槛升得更快。通过时也要区分子池本身变强与门槛下降。最终结论沿用平台检查结果，差额只用于比较。

### 等待回测时准备下一组对照

对指定父版的登记请求做一处改动，预览相应的公式和设置。父版可以仍在运行。按研究问题选一种或几种改动，每条预览只改一个维度。

```powershell
python run/brain_idea_variants.py --state $state --parents VERSION_A VERSION_B --holding 1-20 21-40
python run/brain_idea_variants.py --state $state --parents VERSION_A --tenor 30 60 180 --neutralization MARKET SECTOR
```

- `--holding` 使用从 1 开始且包含两端的交易日编号，只改最外层的固定天数均值和可选的外层延迟。21–40 日对应先求 20 日均值再滞后 20 日。信号内的事件定义及标准化窗口保留。
- `--tenor` 只改唯一一处同期限的看涨减看跌隐含波动率、再除以同期限平均值的比率。触发条件中另外用到的同名字段保持原样。
- `--neutralization` 只改持仓中性化设置。每条草稿的 `settings` 是相对父版的变动。

`preview` 列出可供选择的草稿，多个来源得到相同词元和完整设置只保留一份。`seen` 给出本状态文件中相同请求的版本号和实际状态，发出失败也保留状态。`skipped` 列出未定位到唯一目标、超过算子数上限的情形。沿用混合单位及权重集中的提示。只写标准输出。

选中后用正式版本号，按本题经济判断填写预期、依据和对照。复核父版回执、字段可用性和本轮设置，登记时沿用现有的预检和全库查重。

### 比较两个版本

```powershell
python run/brain_idea_feedback.py example-idea --state $state --compare BASE_ID NEW_ID --pnl-dir output/local-cache/daily-pnl
```

选用本题或引用记录中的两个已完成版本编号。先读运行目录的 `daily-pnl`，再查指定目录中按 Alpha ID 命名的 JSON，可重复指定。缺失时列出所缺回执。命令只读本地，依赖 NumPy 和 pandas。

平台回执中公式相同，且仅改变 `neutralization`、`decay` 或 `truncation` 一项时，`singleSetting` 记录变动项，同期收益差反映这项持仓设置的影响。若公式与设置同时变化、改变多项设置或更换股票池，只列回执与差异。

两版各保留集中度检查原值 `concentration`。若回执给出超限日期，`daily.concentrationDays` 列出哪一版超限、新版减基版的当日差、随后两个共同可见日的日期和合计差、前后各 20 个共同可见日连同当日的合计差与窗口外日均差。不同超限日各自计算，重叠窗口不能相加。超限日缺少共同盈亏时只记 `observed=false`，不挪到相邻日期。检查未报告日期时保留原回执。

选对照以研究问题为准。若新版本既改变权重又延长窗口，先与同窗口、未改权重的版本比，再比较两种权重下延长窗口各自带来的变化。`isRegisteredParent` 只表示登记关系。股票池、可用字段、筛选和持仓限制一起变化时，差值只能归给整组改动。

共同日期的日盈亏按全额账本折算基点，保留双方独有天数、共同样本中空缺的整月、平台总盈亏与可见日额合计的差异。夏普按日均值除以样本日标准差再乘 √252 重算。分别先替换均值和先替换波动，取两条路径的平均贡献，两项加总等于夏普变化。

`priorRiskComparison` 每年用此前所有共同日的新版与基版波动比调整基版。只在能估计比率的日期分解原日均差 `rawMeanBp`，它等于基版缩放产生的日均变化 `rescalingBp` 加上新版相对调整后基版的日均差 `meanBp`。汇总按日计，剩余差额用 60 阶 Bartlett HAC 区间。逐年保留估计天数、比率和两版当年实际波动。这项比较衡量按旧波动比放大或缩小原组合能复现多少差额，未假设当年风险完全相同。

均值差使用 20 阶 Bartlett HAC 近似 95% 区间。数据不足时只给点估计。区间以已选版本为条件，未修正多次选版。若同一套回测决定了选版，分年结果只说明表现是否集中。解释股票为何跑赢还需要持仓或个股对照，尤其是能区分竞争解释的可观测事实。

基版有逐对冲突时，`priorConflicts` 逐条对照新版。用原检查起止日和日数对齐两条曲线，已交和储备的比较窗口可以不同。记新旧两版的相关为 a，基版与冲突对象的相关为 b，新版与该对象的相关为 c。标准化日盈亏后，把新版投影到基版上。

- `projectedChange` 为 (a − 1)b，来自新版随基版共同变化的部分减少。
- `residualChange` 为 c − ab，来自新版剩余部分与冲突对象的共同变化。两项相加等于 c − b。
- `meanChangeBp` 是同一段日期的日均收益差。两版逐对记录不同期或缺少对照时，保留缺口。

相关下降可伴随平均收益减少。这个分解说明哪些共同波动变了，不能单凭剩余项认定新增了可预测收益或刻意规避某个风险。

若平台设置相同，回执公式仅改变时间序列算子的天数，简报与成对比较中的 `windowChanges` 列出每一处变动。简报比较登记的父版，成对比较可另选两版。若 `ts_count_nans` 和 `ts_sum` 同时由 20 日变为 5 日，完整历史要求和事件的回看期可能一起变化。先对照不分首次和重复、只改完整历史要求的全体事件版本。平台的 `longCount` 和 `shortCount` 描述组合持仓，不能据此推算进入事件筛选的股票数。

### 跨题寻找相同改动

```powershell
python run/brain_idea_contrast.py --state $state --replace 'ts_mean(x,20)' 'ts_mean(x,40)' --pnl-dir output/local-cache/daily-pnl
```

先写出待检查的条件和拟替换的内容。每个 `--replace` 给出一处变化，可重复使用。程序按原式中的完整词元匹配，同一片段出现多次就替换多次，所有指定改动都要发生。只查当前运行中已完成的真实回执，变更后全式及全部设置一致才配成一对。不会生成模拟。相同公式与设置只取一次。查不到对照的来源版本在 `unmatched` 中。不同题里同名变量的经济含义要结合各自的定义解释。

`pairs` 列出每对的实测表现、入库结果和有共同日时的日盈亏比较。任一配对缺少日线时列出 `missingDaily`，不计算截掉缺失对之后的总体效果。资料齐全时，`equalPairs` 固定所有对的共同日期，先在同一天内等权，再用 20 阶和 60 阶 Bartlett HAC 估计平均差值的区间。`sharedControls` 列出反复用到的同一个对照，`omitOnePairBp` 每次去掉一对，日期仍保持不变。多对用到同一批交易日，不能按独立重复试验计数。

这些结果回答在已有组合里改掉某一项之后表现如何。若要区分收益究竟来自信息、风险还是交易限制，还应找各解释预测不同的时点、股票或外部事实。看过结果后才挑选的改动及缺少对照的版本都限制结论外推。

### 哪些入库结果依赖少数交易日

```powershell
python run/brain_idea_evidence.py --state $state --sensitivity
python run/brain_idea_evidence.py --state $state --sensitivity VERSION_A VERSION_B
```

用各自入库当时的比较名单、交易日期和记录中的 Sharpe 例外。已交对象只考虑候选是否有例外，未交储备两边都考虑。若不指定版本，检查当前记录的全部入库成品。需在本地能找到原参照明细和日盈亏。共同交易日数或全期相关与回执不符时会指出具体的比较对象。

`nearest` 是没有 Sharpe 例外时相关最高的对象。`aboveLimitByException` 计入实际用到例外才共存的对象数。`omitDay` 和 `omitQuarter` 每次同时删除某日或某一自然季度并重新计算相关，列出会出现冲突的时期、冲突数和最高相关对象。共同日不足 500 个或删后缺少波动的时期单列在 `insufficient`。删除区间会大量重叠，不能用冲突次数估计未来概率。此处只研究固定名单对少数行情的依赖，不改变已入库记录。

### 从入库成品追到原始对照

默认报告里的 `admissionBasis` 只读入库时的逐对记录。每个入库版本计一次。`belowLimit` 表示相关都低于 0.70，`higherCandidate` 表示仅靠候选自身的 Sharpe 优势取得例外，`higherReserve` 表示仅靠已有储备的优势，`both` 表示不同对照分别用到了两个方向。`incomplete` 记录证据不全或无法按上述规则还原的情况。已交对象不能反向提供例外。

每项例外给出高 Sharpe 减去低 Sharpe 的 1.10 倍所得的差额 `margin`。若低的一方比回执高 0.01 后该例外不再成立，`oneStepSensitive` 为真。这是固定其余数字的敏感性检验。入库数、后续顺序及正式提交条件仍按原流程执行。

```powershell
$research = 'run/brain_idea_evidence.py'
$history = python $research --state $state --pnl-dir output/local-cache/daily-pnl | ConvertFrom-Json
$history.roots | Select-Object version, role, test, @{ n = 'count'; e = { $_.members.Count } }
$history.outside
$history.admittedHypotheses
$history.concurrentConflicts
$history.sameDailyPnl.groups
```

`admittedHypotheses` 按运行记录、研究题和原文一致的预测归组，列出本次入库版本和同一预测下其他版本各自的 `role`、`test`、回测及准入结果。`--compare` 的 `hypotheses` 只取本题和已引用的版本。未完成、拒绝受理和重复请求保留状态，不计新结果。

`concurrentConflicts` 对照同题同预测、在首个结果返回前均已登记的两个版本。若后来被拒的版本只与先入库者冲突，且通过的其他对象恰好是先入库者当时比较的全部对象，则列出双方回测和相关性。它说明入库次序影响了逐对检查，替换后的完整检查结果仍然未知。

`completionGapSeconds` 以两条模拟完成时间相减，正数表示被拒版更晚返回。加上 `--pnl-dir`，每一组的 `swap` 只替换这一条储备，后续逐对回执的其他对象保持原样。先跳过另有冲突的版本，再按两条储备的共同交易日盈亏和双向夏普例外，列出会新增冲突的 `wouldBlock`、会清除最后一个冲突的 `wouldClear`。缺日盈亏、共同日期不足 500 天或无波动的列入 `unavailable`。各组单独计算，前一组的替换不会改变下一组的名单。

同一批可以用相反条件检验一句话。若预期上涨时信号更强，而入库的是下跌组，先比较两组原定指标。第三组若只收紧了覆盖范围，应当回到它的直接对照。入库表示符合共存条件，不能给整批预测作证。

沿登记的父版逐级追溯，也读取明确引用的其他运行目录。结果按起始版本分组，保留原预测、试验目的、提案或对照身份和每条入库成品的路径。指向外部 Alpha 或缺失父版的另列。共同起点不改变入库数，也不能据此推断成品持仓或收益相同。

提供日盈亏目录后，在追溯结果中另列所有已完成版本里可见日期和单位资金日盈亏逐日相同的组，并报告缺少曲线的版本数。比较跨题相同曲线时，查看它们各自的原预测与对照。公式修正可能使相同盈亏通过原先未通过的检查，保留两条回执。仅凭相同的历史盈亏不能替代入库去重规则或判定未来持仓相同。

### 增强后还剩多少独立于原组合的收益

```powershell
$targets = ($history.roots | Where-Object version -EQ 'ROOT_ID').members.version
python $research --state $state --targets $targets --controls BASE_ID --pnl-dir output/local-cache/daily-pnl
python $research --state $state --targets PRODUCT_ID --controls FIRST_ID SECOND_ID --pnl-dir output/local-cache/daily-pnl
python $research --state $state --targets CHANGED_ID --subtract BASE_ID --controls REVERSAL_ID --pnl-dir output/local-cache/daily-pnl
```

只考察一次改动时，用 `--subtract` 从目标组合中逐日扣掉原版。例如把偏价的权重从股价同向换到背离，再用独立的反转组合解释两版的差额。`targetChange` 给出原版和改动版的配对结果，`contrastToControls` 比较差额与等权对照，`priorExposure` 只拟合差额。每一版都用相同日期、各自名义本金的基点，差额不缩放。若直接拟合改动版，共有部分可能掩盖真正发生变化的部分。

用本运行目录内的版本号指定目标与对照。每个目标等名义资金，先与等资金对照组合比较，再用更早年份的日盈亏估计目标对各对照的载荷。每年只用上一年底已知的载荷乘以该年的对照收益，截距留在剩余项内。单列逐年载荷、平均贡献、剩余收益和扣除对照后减少的方差比例。对照缺乏独立变化时跳过无法估计的年份。未计入的共同月份及每条曲线排除的交易日数一并保留。

只读取本地日盈亏。缺一条就列出缺失的 Alpha，避免悄悄改动组合。对照选择、覆盖、设置变化、交易成本和筛选历史都影响结果。联合信号先与两个单项对照及其组合比较，若仅有单项暴露和风险变化能解释的收益，就不据此主张额外的交互机制。要归到具体股票和事件，还需逐股仓位或独立重建并检验其与原策略的联动。

使用 `--subtract` 时，`changeAttribution` 把目标减原版的日盈亏分成三项。对每一年，先用过去年份的数据估计单独持有原版需要的金额，再用相同的过去年份估计原版与全部对照合用的金额。两次都只拟合波动，复制组合不另计常数收益。

| 项目 | 当天的计算 |
|---|---|
| `baseResizing` | 只用原版复制目标，减去原来一份原版 |
| `addedControls` | 原版与对照共同复制的结果，减去只用原版的结果 |
| `remaining` | 目标的实际盈亏减去共同复制的结果 |

三项逐日相加等于 `totalChange`。原版和对照重合的部分优先归到原版，调换顺序会改变分解。两次复制只比较同一批可估计的年份。`extraVarianceReduction` 是两次复制对目标方差抵消比例的差，负值表示加入对照后，在后续年份反而跟踪得更差。抵消更多波动不保证能解释更多平均收益。另列的 `priorExposure` 直接用对照解释差额。它不调整原版金额，回答的是另一个问题。

当 `--targets` 恰好指定两条策略且没有 `--subtract` 时，另给 `twoBooks`。把两条的等权均值记为 C，两条的差额除以二记为 D，按第一条减第二条计算。原两条逐日等于 C+D 和 C−D。`halfDifference` 给出 D 的日均、波动与 60 阶区间。用过去年份的对照组合载荷分别扣除两条策略的共同暴露，`remainingCorrelation` 衡量随后年份剩余盈亏是否互相抵消。`priorHalfDifference` 直接对 D 做相同估计。

若这两条策略有且仅有一个对照，`twoBooks.rebuildControl` 还会尝试用两条策略重建对照。每年按往年日盈亏估计一组非负且合计为一的权重，最小化差额方差。下一年固定配比，计算对照减去复制组合的实际日盈亏。往年两条策略的差额为常数时均分。互斥事件各自建仓会放大罕见事件的占比，先比较等额与估计配比，再和只留其中一条比较。若几乎全靠一条就能复现对照，不能用重建相关高来证明第二条也有增量。

`varianceShareOfAverage` 等于 C 的方差除以 C 和 D 的方差之和，分母恰好等于原两条方差的平均值。这个比例描述这两条策略分开和合并时的风险差异。某条原版能解释合并后多少波动，另看 `priorExposure.varianceReduction`。载荷不带入回归截距，`remaining` 与 `remaining60` 给出同一净差额在 20 阶与 60 阶的区间。两个版本的股票权重如何归一、是否有持仓截断、两边信号是否互补，都要结合具体回执解释。

### 衡量已有储备能复现多少

```powershell
python $research --state $state --targets $targets --reference-of ADMISSION_VERSION
python $research --state $state --targets $targets --reference-of ADMISSION_VERSION --field-prefixes implied_volatility_call_ implied_volatility_put_
```

用 `--field-prefixes` 将当时的对照名单分成两组，比较某类字段对跟踪能力的贡献。例中的 `fieldComparison.withAll` 要求同一个实测表达式同时直接引用两类字段，`remaining` 保留其余全部对照。剔除本地变量、函数名和字符串。两组各自按往年重新拟合，沿用完整比较的目标与交易日。字段共现不能证明收益机制相同。

想知道同一类字段从哪一步开始集中，可以单独查运行记录。

```powershell
python $research --state $state --field-prefixes implied_volatility_call_ implied_volatility_put_
```

`fieldUsage.groups` 区分自主开题、已有 Alpha 和增强待办，按版本统计登记、重复、请求被拒、已受理、模拟失败、完成、达到等级、入库复核未过与入库。以平台实测公式为先，其次读取请求和登记式。受理按模拟回执计，含仍在途的任务。达到等级后可能还在等待入库检查。仅审阅结清、没有登记版本的待办不在表内。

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
python run/test-brain-idea-contrast.py
python run/test-brain-idea-variants.py
```

验证主题与来源在执行者之间共享、断点续取、组内抽取范围、组间不放回、已选 Alpha 拆组后排除、待办优先、结清约束和实际 worker 的家族登记范围。V3 开题规则等待真实试跑后固定稳定版本。
