# V4 顾问版美股 Idea

以实际新增入库数为产出。沿用 [V3 的经济主题、基线与增强](Idea管线v3开题设计.md)，在独立的 V4 队列里逐题领取、复核、回测、增强和结题。生产只做研究模拟与入库。日常正式提交由工作区原有任务独立执行。

## 运行

在 V4 工作树运行。主工作区保管账号资料、目录快照、传输入口、运行回执和统一储备。工作树从 Git 的公共目录定位主工作区。研究目录放在主工作区 output 下，V4 默认开题状态为 output/idea-v4-opening/openings.json。V3 的暂停点、待办与结果留在原处。

```powershell
python -B -X utf8 run/brain_idea_opening.py --workdir $workdir claim
python -B -X utf8 run/brain_idea_opening.py --workdir $workdir begin --family $family
python -B -X utf8 output/alpha-idea-multi-agent-20261204/campaign.py --workdir $workdir
```

已有 Alpha 起点还要在 begin 传入 --alpha。执行器常驻期间，同目录写入逐批提案并等待回执。与 V3 一样，需要先协调模拟名额，配置 slot-allocation.json 并启动同目录的浏览器传输。调度器提供美东本季已交估计、差一条的塔、储备类别和最近主题回执。以当天平台的实际条件和 Genius 进度为准。经济主题仍按 21 类轮换，在同一经济预测内优先研究一到两类数据。无关字段不能用于凑塔。按平台 MATCHES_PYRAMID 记录，超过两类计零，三条完成一座塔。

执行器用含未交回执的完整历史作为增量查询起点。每日提交目录中的纯已交名单只覆盖已交组合。首次核对后，运行目录的 `consultant-history.json` 保留同一账户、当前窗口的已测记录。重启时从最新创建时点补读，包含时间戳相同的其他回执。历史只用于匹配完整公式和设置。入库时仍需核对实时已交名单以及本地和平台检查。

## 从回执到验收

- 当前美股股票、D1、REGULAR、FULL 的顾问模拟窗口为 2014–2023。只复用公式和设置均匹配的十年回执。遇平台滚动窗口，先核对回执并同步 brain_consultant.WINDOW。旧评级仅供追溯。
- 检查 Sharpe、Fitness、换手上下限、集中度、子池和阶梯或近两年测试。完整检查还要通过自身相关、生产相关、数据多样性。显式失败单独记录，已知分类 WARNING 不拦截。当天提交额度只在正式提交前要求。候选、对照和复用回执均按相同规则验收。
- 研究入库逐对检查全部已交和最新 Idea。已交用截至模拟末日的最近四年有符号日盈亏，储备看共同历史，另记最近四年模拟先后提交的结果。至少 500 个共同交易日。高相关例外须同口径 Sharpe 至少高 10%。保留全库同 ID 和同式同设置去重。
- 记录完整检查的 HTTP 耗时、自相关和生产相关状态。等待结果时继续本题工作，遵守 Retry-After。连续四次未决转入 deferredChecks，执行器每隔至少 15 分钟重试，可先结题。待核既不计入库也不当成经济假说失败。当前题的低 Sharpe 和低 Fitness 按研究线索在题内处理，避免所有弱版自动重开。达基础收益门槛却因稳定性、子池、相关性等落选的版本可进入增强待办。
- 保留 V3 的批量登记和按需读取历史库。等回执期间可用同题公式预览检查已有请求。相关性敏感性、对照与收益归因工具按问题使用。

## 选优

已有通过证据的候选优先。以共同日盈亏历史构建个人已交池，每条按波动率归一化后等权，记录加入候选前后年化 Sharpe 变化。只作样本内互补性诊断，未扣交易成本，不估算平台隐藏样本外 VF。缺完整曲线时不推断增量。

在相同核验状态下，依次比较是否有负增量、自身和生产相关均低于 0.5、子池保留率至少 70% 且 Margin 高于 4 bp 和换手低于 30%、能完成几座塔、命中限时主题、可推进几座塔、动态倍数、Sharpe 至少 2 且 Fitness 至少 1.5。其后看历史增量、生产相关、自身相关、Fitness、Sharpe 与 ID。上述偏好不代替提交检查。每次正式提交后刷新名单与排序。仅限最新 Idea，当日手动和自动合计至多四条，每个假设家族只取一条。

## 离线观察

在独立分支运行 [生产观察](../run/brain_idea_observation.py)。命令只读已保存的结果、基线、检查点、最新 Idea 和已交名单。固定名额可用 `--slots`。分配发生变化时用 `--allocations` 指向按生效时间排列的 JSON 数组，每条包含带时区的 `asOf` 和当时实际的 `slots`。缺少分配历史时可省略两个参数。

```powershell
python -B -X utf8 run/brain_idea_observation.py $workdir --allocations "$observation/allocations.json"
python -B -X utf8 run/test-brain-idea-observation.py
```

受理按 HTTP 201 和模拟 ID 计数。平台返回已有结果也可能占用一次受理。纯本地复用另列。每百次受理分别报告历史新增入库、其中本轮新测入库，以及观察时仍在最新库或已经正式提交的数量。出现差异时，查看 `products` 的来源与去向，结合检查点时间复核。无受理时比率留空。

利用率把跨时段任务按实际在途秒数拆分，等待时间按受理时段归组。原始派发文件包含后来重试成功的 429，进度轮询另计。模拟必需项通过与所有标签判定通过分列。未知 WARNING 仍按原规则待核。

生产观察按已登记待派发的数量及空余名额计算 `registeredWaiting`。`registeredOverlap` 分别计入上述空档与发送、等详情、完整检查 HTTP、从收齐模拟详情至本版日盈亏回执重叠的名额秒。每项独立计算，不能相加推算节省时间。日盈亏区间还包括同步已交名单等工作，早于本次模拟的历史曲线不计入。

自身、生产相关共用一次 HTTP。单次请求耗时、模拟完成至首次完整检查回执、至两项均有 PASS 或 FAIL、至完整终判分别统计。未决版本按本地核对、待首查、尚缺相关判定、已见两项判定但整体未决分组。HTTP 200 未含两项结果、明确的相关性 ERROR、未收到 HTTP 回执分开。类别取平台检查，组合增量取入库时的对照名单与共同日期。

本分支的执行器在已经通过本地逐对检查的版本中，按 `checkDue` 最早的到期版本分配下一次完整检查。同一到期时间沿用登记顺序。新完成版本可先做本地核对。所有复核保留账户、最新名单和逐对核验。执行器重启时，从已保存的最后一次检查恢复跨版本等待，另行遵守单版延后时刻。

[字段使用统计](Idea管线v3开题设计.md#衡量已有储备能复现多少)中的 `consultant` 分列当前窗口的新测、已核对复用、常规通过、完整通过、待核和延后版本。旧评级列只统计历史口径。字段统计按版本展开，去重后的新增产出以生产观察为准。题内简报和原始对照把已匹配且完成验收登记的复用回执标为 `archived`。

### 组合增量对比较窗口有多敏感

```powershell
python -B -X utf8 run/brain_idea_evidence.py --state "$workdir/results-state.json" --increment
python -B -X utf8 run/brain_idea_evidence.py --state "$workdir/results-state.json" --increment VERSION --pnl-dir "$workdir/daily-pnl"
python -B -X utf8 run/brain_idea_evidence.py --state "$workdir/results-state.json" --sensitivity VERSION --pnl-dir "$workdir/daily-pnl"
```

默认复算入库记录。将 `VERSION` 替换为版本编号，也可复核保留原始逐对名单的落选版本。`--sensitivity` 核对各参照的原始窗口、相关值、Sharpe 例外和删期后的冲突。`--increment` 使用记录中当时的已交名单，不加入未交储备。在共同历史上按各自日波动归一化后等权，复核组合增量、人数和共同日数。缺少原始日盈亏或无法还原记录时给出缺口。均值和波动贡献采用先换均值与先换波动两条路径的平均值。

`missingMonths` 列出共同历史首末日之间完全没有日盈亏的月份，缺日不补零。`priorVolatility` 用以前年份的日波动确定各年权重。固定这些评价日，`sameDates` 用同期波动，`poolOnly` 和 `candidateOnly` 分别只替换已交组合或候选的波动估计。两种替换顺序取平均后，`poolEffect` 与 `candidateEffect` 之和等于事前定权相对同期定权的增量变化。两种口径均保留原始入库判定。

分别取截至模拟末日的最近四年、逐次删除一个自然年度或季度，重新估计波动与 Sharpe。少于 500 日或无法计算的样本单列。另从第二个自然年起只用往年历史确定风险权重，和相同日期上全期估计的结果并列。正负变化只说明历史判断的敏感性，保留原有验收和排序。
