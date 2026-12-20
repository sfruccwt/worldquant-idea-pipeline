# V5 改进任务的管理与验收

改进会话负责定位瓶颈、修改代码、设计对照和核对结果。生产验证由另一个会话独立提出经济预测、登记对照、派发回测并收口。两边使用同一份本机任务状态。正式提交仍归每日任务。

## 恢复工作

从 V5 工作树根目录读取当前状态。

```powershell
python -B -X utf8 run/brain_v5_runtime.py status
```

先读角色、阶段、约定、上一轮结论和下一步。主工作区的 `output/v5-improvement-runtime/state.json` 保存各轮试验问题、验收标准、发布范围、证据、结论和历次变化。写入持有本机锁，完整替换状态文件。拒绝的生产操作另记在 `denied.jsonl`。会话中断后继续读同一份文件，不重复初始化。

| 阶段 | 改进者可做的事 | 进入下一步的条件 |
| --- | --- | --- |
| design | 登记要比较的做法和可核对指标 | 选定诊断或独立实测 |
| develop | 改代码，跑离线测试，收集只读诊断 | 诊断交零模拟记录。实测交已提交的版本、目录和独立执行会话 |
| observe | 读独立执行进度，分析已落盘的回执 | 独立会话收口，当前进程的回执齐全，重新核账 |
| review | 对照事前指标记录结论 | 设计下一轮或暂停对齐 |
| hold | 保留现场，等用户确认 | 有新的明确约定后登记，回到设计阶段 |

`CODEX_THREAD_ID` 标识当前会话，命令行不能选择自己的角色。绑定的改进者不能兼任执行者。没有身份或身份不符时，生产入口关闭。执行者只在 observe 阶段、指定版本、授权目录和有效时间内工作。每个批次与模拟记录携带轮次、执行会话和版本。程序在提案登记、执行器启动、派发、模拟请求和入库时检查权限。V5 接口拒绝正式提交。

这些约束适用于本工作树的 V5 路径。项目启动指引负责提示恢复动作。账号、系统终端、每日任务、其他工作树及自行编写的外部脚本有各自的权限边界。

## 改进者的操作

首次建立任务时使用 `init` 登记目标。已有任务直接查看状态。命令中的变量由本次试验确定。

```powershell
python -B -X utf8 run/brain_v5_runtime.py design diagnostic "$hypothesis" "$criterion"
python -B -X utf8 run/brain_v5_runtime.py evidence "$report"
python -B -X utf8 run/brain_v5_runtime.py decide "$finding" --hold
```

诊断记录放在主工作区 output 下，JSON 的 kind 为 diagnostic、simulations 为 0，metrics 列出可复算的测量。只读计时仅可在诊断的 develop 阶段启动。生产结果必须走独立验收。

```powershell
python -B -X utf8 run/brain_v5_runtime.py design experiment "$hypothesis" "$criterion"
python -B -X utf8 run/brain_v5_runtime.py release "$workdir" "$executorThreadId"
python -B -X utf8 run/brain_v5_runtime.py collect
python -B -X utf8 run/brain_v5_runtime.py decide "$finding"
```

release 前先协调全账户名额并准备空白 V5 目录。名额、停发时间、停机时间、允许补核的旧批次和复核目录从本轮配置读取。release 只绑定已有会话和试验范围。执行者从自己的会话查看状态，再按[研究流程](Idea管线v5研究.md)工作。已启动的试验可以降至零名额继续核验，不能再派发。运行中可以缩短期限，不能通过修改本地配置延长。候选不符合经济判据时如实记为否决。

计时从发布开始，包含独立会话接手的等待。collect 核对批次身份、最终检查点、在途与待查清单、最新工作进程的关闭时间，并用真实台账重算实际入库数和时速。快照不能代替台账。重复试验保留零产出与交接空档。

`hold "$reason"` 可中止当前轮，关闭后续生产权限，已经受理的模拟仍需对账。暂停时不能直接启动下一轮。用户重新确认以后，改进者用 `align "$agreement"` 记下新约定，再登记试验。

## 生产相关性计时

只读计时使用已结束、经济复核通过、未提交且生产相关性仍缺数的既有候选。先固定配对、分组、观察期和截止时间。工作目录为主工作区 `output/<本次诊断>/prod-pairs`。程序核对账号身份，只对计划内 ID 读取 `/alphas/{id}/correlations/prod`。目录中的 `plan.json` 保留试验方案，`events.json` 保留原始回执。中途中断且仍有未对账的请求时，先核对 `pending.json`。遇到限流或无法解释的回执时停止。

| 分组 | 首次响应后的目标回查时点 |
| --- | --- |
| 提前 | 32、66、165、465 秒 |
| 常规 | 165、465 秒 |

两组均在首个有效数值出现时停止。以同一个 ID 的首次响应作为零点。各组按全部入选 ID 统计 90 秒内出数、末次观察前出数、请求数和低于 0.70 的条数。用时中位数只在有结果的 ID 中计算。不同 ID 的既往查询、平台负载和各自准备时间均可能影响结果。计时程序不写待提交库。

```powershell
python -B -X utf8 run/brain_v5_probe.py "$study"
python -B -X utf8 run/brain_v5_probe.py "$study" --report
```

`--report` 单独离线执行。它核对路径、数值、时点、账号间隔、首次请求额度和最后一张工作页的关闭记录，再写入同目录的 `report.json`。

生产队列在第 32 秒增加一次回查。未取得有效数值时，继续在第 165 和 465 秒回查。第 66 秒的额外观测仅用于对照试验。正常单项查询连续为空时，跳过已错过的时点，后续每 300 秒回读。原有的全账户间隔、平台指定的更长等待、每日任务让行、队列冷却、最后一次补证次数和 25 分钟观察上限继续生效。完整检查、自相关和日盈亏共存分别核验。
