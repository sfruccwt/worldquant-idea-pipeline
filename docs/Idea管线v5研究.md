# V5 美股 Idea 研究

V5 从 `v4-consultant` 的 `8cceec3` 分出。V4.2 管理登录、账户历史、公式和字段预检、回测回执、入库核验。V5 在同一执行器中分散测试多项事先写清的经济预测，按回执安排下一批。一个会话持有一张工作页和全部获分配的模拟名额。

## 选择下一条预测

1. 从顾问窗口已有回执中拆出有经济含义的观察。解释信号方向、比较对象和预计作用期限。旧回执用来选题，成品需要独立的十年回执。
2. 优先比较经济来源不同、共同指向同一预期的观察。基础版固定分项方向和相对权重。各分项横截面标准化，再以 `add(..., filter=true)` 相加。单项有值时可以建仓，因而不能把相加解释为严格的双条件事件。
3. 条件版只改变信号生效的股票或持仓强度。研究者预先写明条件为何影响收益，给出位于 0 到 1 的截面分位。连续加权、只在高分组生效以及其他股票的对照，分别检验预期增强、分组收益和持仓覆盖。配对实验同时生成两个版本，交替安排送测，统一股票池、衰减、中性化、截断和分项权重。
4. 每题优先取一个直接对照。对模拟过线却卡在共存或生产相关性的版本，`choose_parents` 优先选靠近边界的父版，已入库、有在途或待核结果的题暂缓。保留父版最相关的原对象，同时比较当时的全部名单。对由集中度、子池或低收益造成的失败，另查持仓和信号覆盖。
5. 已测公式与设置核对顾问窗口账户历史。无新证据时不在相同持仓上连续调参。直接提案入口每个家族最多登记 30 条。研究者可以更早收口。

## 送测前的重叠诊断

保留前一轮的分项目录和已测结果。相同分项定义、两个标准分加权相加的回执可用于估计新配对的日盈亏形状。按交易日对齐十年曲线，去均值、缩放到相同长度后，以分项权重为解释变量做岭回归。逐题留出同两个分项的全部设置及相反顺序的配对，检查重构序列与回执的相关性，以及相对开局名单最高相关性的误差。送测候选另与当前完整名单比较。

```powershell
python -B -X utf8 run/brain_v5_overlap.py "$historyFolder" "$catalog" "$plan" "$workdir/overlap.json"
```

`minN` 表示最少见的分项已有多少种不同搭配。为零时跳过预估。条件配对只报基础版，第三项信息配对报添加第三项的版本。估计不能预知平台生产相关性，也不判定能否入库。覆盖不足的题仍可用小批新测补充。优先保留不同风险来源、不同持仓形状的预测，接近阈值时以实际回执为准。

## 从已有回执挑出新问题

为下一批候选指定可比较的信号类别和事先选定的权重，使用一个或多个已测研究目录。目录共用同一分项命名，分项必须同时有 title 和 formula。只有定义和回执都能核对的双项基础版用于拟合。

```powershell
python -B -X utf8 run/brain_v5_selection.py "$catalog" "$groups" "$workdir/shortlist.json" "$historyFolder" "$secondHistory"
```

`groups` 是数组。每个元素从两组或三组经济观察中各取一项。两组时首个权重给第一组，三组时第二个权重给整体标准化之后添加的第三组。下例的键是分项目录中的代称。

```json
[
  {"groups":[["opening","closeout"],["debt","earnings"]],"weights":[0.5]},
  {"groups":[["opening","closeout"],["debt","earnings"],["term","hedge"]],"weights":[0.5,0.35]}
]
```

同一组分项的不同顺序和权重只考察一次。先排除已在输入目录按分项名登记的组合、超过算子预算的组合，以及任一分项只见过一种搭配或未经测量的组合。在其余组合中，依次选择预估最高本地相关性较低者。默认返回至多 16 项，每一分项最多用两次，预估与已交、最新 Idea 和本批在选组合的相关性均低于 0.70。传入 `--limit` 可调本批总量。新观察先用小批直接测量，以免只围绕现有的分项选题。

研究者核对每项是否有共同的收益机制和一致的收益方向，再确定检验、分项、交易设置并送预审。预估有误差，特别是只见过少数搭配或中性化变更时。即便两项分别有效，相加也可能集中在相同持仓上。正式准入仍使用平台和本地原始回执。

## 执行

代码在 V5 工作树。账户和完整回执留在主检出目录。先核对当前模拟进程及检查点，使用新的 `output/alpha-idea-v5-*` 运行目录。准备 `slot-allocation.json`，填写 `pipeline` 为 `V5`、实际可用 `slots`（至多 8）、`prodLanes`（1、2 或 6，均串行查询）及本轮结束时间。研究目录不能与其他任务共用。主工作区保管传输脚本、目录和账户资料。原生产暂停标记不随 V5 改动。

独立会话可在离线目录写研究提案。模拟和本地准入统一由同一执行器完成。使用主工作区 docs/brain-login.md 指定的专用无头登录入口。启动前检查配置中的时间和结束策略。任务结束时确认已受理模拟与待核结果的去向，再停止会话。

在 V5 分支根目录运行，`$workdir` 是本轮主工作区绝对输出路径，`$history` 是前一轮已结清的顾问账户模拟历史。执行器从该历史增量补读。若无历史可省略 `--history`。

```powershell
python -B -X utf8 -u run/brain_v5_session.py "$workdir" --history "$history"
```

另一个终端提交预审后的独立题组，或使用成对实验入口。标签必须在该运行目录唯一。每个批次先整体预检再以完整文件交给执行器。

```powershell
python -B -X utf8 run/brain_v5_research.py "$workdir" 001 "$proposals"
python -B -X utf8 run/brain_v5_pairs.py "$workdir" 002 "$plan" "$catalog"
```

- `proposals` 为 JSON 数组。每项包含 id、family、role、title、prediction、source、test、designReview、formulaReview、formula 和 settings。可用 parent 引用同一题中已测的直接父版。settings 只改 neutralization、decay 和 truncation。
- `catalog` 为研究者本地的 signals 和 contexts 字典。signals 的各项至少含 formula。分项内部临时变量名在同式中互异，保留 legx、legy、legz、cx 和 outv 给生成器。contexts 的各项包含 name、formula、prediction、review 和 formulaReview。
- `plan` 为 JSON 数组。每项填写 id、variant、family、title、source、prediction、legs（两个分项键）、weight（第一项权重）、settings、context、mode、designReview、formulaReview。mode 取 tilt、concentrate、event、complement 或 persist。连续加权分别为 0.2+x 与 0.12+x³，事件组 x>0.65，补集 x≤0.65，持续组取事件组指示函数的 20 日均值。
- 单独检验第三项信息时，使用 confirm 替代 context 和 mode，填写 key、weight、prediction、review 和 formulaReview。key 指向一个带 title 的新分项。基础两项得分整体标准化，与第三项的标准分加权求和。两种检验分别汇总。`brain_v5_pairs.evaluate(rows, treatment)` 的 treatment 分别为 `conditional` 和 `confirmation`，按配对编号核对同题和相同交易设置，单列被同对另一版本挡住的情形。

运行中 `checkpoint.json` 显示在途、待核和入库。新成品入库时，V5 针对仍未发起生产核验的排队候选计算新的一对相关性。可能发生冲突的候选回到全量核对环节，已开始的核验照常查询。正式写入仍在锁内重新核对全库。需要收尾时先把 slots 调到 0，让执行器继续接收回执和核验。确认在途与待核为零后写 STOP。若需紧急停止，STOP 优先，保留待核和已受理记录。核对 `browser-cleanup.json` 和进程，再交回名额。重新启动沿用同一工作目录对账。已有结果的目录可以设置 `slots=0`，仅接收与核验。传输超时时，确认工作页已释放后，执行器从保存的回执自动重连一次。无法确认受理的 POST 保留原始请求并查账号历史，不自动重发。

生产相关性查询保持至少 30 秒间隔，429 后至少 60 秒，遵守更长的 Retry-After。滚动五分钟最多开始三个新 ID。1 和 2 沿用原有计时，6 适用于多个 ID 等待数分钟的情形。6 指最多保留六个已请求但无结果的 ID，每次仍只发一个请求。对 HTTP 200 空正文，前半小时内最近四个已出数 ID 的等待中位数用于安排第一次复查。取其八成，限制在 60 至 420 秒，样本不足两个时采用 72 秒。后续空响应按已等待时间延长复查间隔。每个 ID 和账户原有的退避、探测、降频、超时及每日提交让行规则继续生效。

若出现生产相关性长时间没有数值，沿用 25 分钟单轮观察和全局降频规则。只有原队列已结清、另一条 ID 在超时之后取得有效生产相关性时，才考虑单独补核。用配置的 `shutdown` 将会话正常交接到 `paused`，待进程和工作页释放后，将结束时间更新至下一观察窗口，保留 `slots=0`。人工 STOP 仍然优先。

```powershell
python -B -X utf8 -u run/brain_v5_session.py "$workdir" --review-timeouts
```

每个超时 ID 只重开一次观察，保留原始请求、查询历史、到期时间和超时判定，重新核对当前名单，不重复模拟。高生产相关性、模拟警告及明确拒绝的版本不进入这一步。

## 验收

按 [V4.2 顾问规则](Idea管线v4顾问验收.md) 核对 USA D1 REGULAR、2014–2023 FULL 模拟检查，逐对比较当前全部已交和最新 Idea，检验同一 Alpha ID 的生产相关性。保留同口径 Sharpe 例外、全库去重和研究标志 `submissionVerified=false`。每日正式提交归原有流程。

```powershell
python -B -X utf8 run/brain_v5_ledger.py "$workdir" --out "$workdir/ledger.json"
python -B -X utf8 run/brain_v5_panel.py "$workdir" "$workdir/ledger.json" --out "$workdir/panel.json"
```

从首笔新模拟被平台接受开始连续计时，包含检查等待与空档。按储备真实写入时间划分左闭右开的整小时。最后一段保留实际时长。`hours` 同时记录每个小时受理的模拟数、按写入时间统计的新增、其中来自较早模拟的数量，以及本小时送测最终带来的新增。两类新增不能相加。每个新 ID 与同式同设置只计一次，历史复用、仅回测、仅本地通过、生产相关性待核均不计。运行结束可将最后核对时刻以带时区时间传给台账的 `--end`。日盈亏复核独立对齐交易日，验证全部逐对结果和高相关例外。前后五年均为样本内观察。

先前批次已登记的相同公式与设置也在预检中拦截。台账的 `--end` 同时限制已受理、已取得指标和新入库三个数量。时点以后才完成的回测计入受理，指标留给后续时段。`outcomes` 显示读取时队列的最终或当前状态。

`panel.json` 的 `recent` 另按近四年复算同一批新增之间的相关性。`conflicts` 列出按当时条件换顺序也无法同交的两项，`precedence` 列出要先后考虑的两项。研究入库比较储备时使用较长共同历史，因此近期冲突与研究入库可以同时成立。正式提交前仍需按届时适用的区间、已交名单和完整检查另行判断。
