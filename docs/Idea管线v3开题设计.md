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

一级因子库使用本地主题索引，每条保留一个用于抽取的主要经济主题；独立的其他信号含义可作为研究记录。未明确主要研究对象的复杂组合或信号保留在原库，待辨析后补充索引。完整公式、原研究预测、设置及真实历史回执供研究时查阅；已有 Alpha 的评级只描述原版本的回测表现。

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

自主经济想法和待增强事项登记 `begin --family example-idea`，省略 `--alpha`。`begin` 写入当前研究家族及所选起点编号，续跑调用 `claim` 或 `status` 可读取相同起点。开题的实际经济预测在首个提案中登记。后续候选及对照使用同一 `family`。

`campaign.py` 以登记的研究家族作为唯一新增请求的选题范围，并自动保留开题编号、来源、主题与起点 Alpha ID。运行目录的 `slot-allocation.json` 仍提供实际回测名额；调度器决定当前研究家族。启动真实研究前按现有 BRAIN 登录、浏览器传输和名额协调说明执行。传输 worker 的运行目录须与开题入口一致。

```powershell
python output/alpha-idea-multi-agent-20261204/campaign.py --workdir output/alpha-idea-v3-01
```

收齐本题回测和自动入库检查，写下结题依据，再关闭并领取下一题。

```powershell
python run/brain_idea_opening.py --workdir output/alpha-idea-v3-01 close --reason "本题的具体结论"
python run/brain_idea_opening.py --workdir output/alpha-idea-v3-01 claim
```

## 待增强事项及成品检查

所有 Excellent 或 Spectacular 实际回执（包括研究对照）沿用 V2.1 机械执行资格、去重和共存检查。实际未通过的不同成品记录具体失败检查或相关冲突，进入待增强清单。

本题收口后 `claim` 优先领取已结题的待增强事项，优先本运行目录，也可领取其他运行目录已结题的待办，包括已达到产出目标的运行。跨目录待办保留原回执和设置引用，结题决定记回原成品所在目录。若尚有待办，但其原题仍在研究或已由其他执行者领取，返回 `waitingForEnhancementTodos`。已有在研题按其研究思路收口。待办新轮的首个提案必须把 `parent` 和 `enhancementTodo` 指向领取的失败成品版本，并提供新的明确经济预测。独立复核和公式自查按原流程进行。待办结题时 `close` 记录实际结题原因，后续新产生的待办继续优先处理。全部待办结清后，恢复独立主题队列。

本次生产的目标达成后停止新增派发，已取得的高评级回执继续完成入库检查。正式 Alpha 提交独立于本研究管线。

## 离线验证

```powershell
python run/test-brain-current-idea-preflight.py
python run/test-brain-idea-opening.py
```

验证主题与来源在执行者之间共享、断点续取、组内抽取范围、组间不放回、已选 Alpha 拆组后排除、待办优先、结清约束和实际 worker 的家族登记范围。V3 开题规则等待真实试跑后固定稳定版本。
