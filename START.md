# C 两路整线启动

在 WorldQuant 主项目根目录执行命令。主管线检查版本和账号名额，已预留不超过 6 路且本线可派发时，按两路发布整线任务。离线回归由独立执行会话完成。

```powershell
python -B -X utf8 pipelines/theme/tests/test_theme_c.py
python -B -X utf8 pipelines/theme/tests/test_theme_c_session.py
python -B -X utf8 pipelines/theme/tests/test_queued_review.py
python -B -X utf8 pipelines/theme/tests/test_c_local_review.py
python -B -X utf8 pipelines/theme/tests/test_c_held_queue.py
```

主管线发布时开始计时。

```powershell
python -B -X utf8 research-runtime/run/wq_runtime.py C status
python -B -X utf8 research-runtime/run/wq_runtime.py C prepare trial 40 2 '按当前账号的有效主题独立开题、模拟、增强、入库和归因'
```

新独立 Session 将 `$ticket` 设为本次派发号，`$round` 设为 `output/<folder>`，领取后启动一个执行进程。浏览器沿用主项目 BRAIN 专用无头登录入口。先读项目的浏览器部署和启动权限说明。

```powershell
python -B -X utf8 research-runtime/run/wq_runtime.py C claim $ticket
python -B -X utf8 pipelines/theme/run/theme_c_session.py $round
```

领取后、启动执行进程前，可在本轮目录写入 `reference-cache.json`，用 `{"manifest":"output/<参考目录>/reference-manifest.json"}` 指向已核实的本地对照索引。执行器按当期已交和现役名单核对每份原件，再补取缺失项。本轮候选的顾问检查、候选及同轮对照的日盈亏均须当轮读取。

等待 `markets.json`，按本轮清单选 `themeId`、地区、延迟和股票池。执行进程持有本任务工作页，可在另一个终端通过原子替换 JSON 补充输入。

- `research-requests.json` 是可选的数组。用 `{"id":"fields","path":"/data-fields?…"}` 读取字段。用 `{"id":"history","market":{"theme":"本轮主题ID","region":"地区","delay":1}}` 提前读取该地区和延迟的完整账号历史。结果见 `research-<id>.json` 和 `consultant-history.json`。
- `proposals.json` 是数组。每条给唯一 `id`、`themeId`、`role`、`request` 和 `thesis.observations`。每项观察填写 `fields` 和 `meaning`，覆盖表达式使用的字段。候选给 `baselineAlpha` 或同轮 `baselineJob`，后者指向已登记的 `control`。候选与参照使用同市场、延迟、股票池和回测时段。历史参照来自账号历史。
- `request` 按 `{"type":"REGULAR","regular":"实际表达式","settings":{…}}` 填写。复用历史合法请求的设置形状，并按本轮 `simulation-options.json` 核对选项。设置中包含 `instrumentType=EQUITY`、`region`、`delay`、`universe`、`simulationMode=FULL` 及所需研究参数。美国 D1 用顾问窗口，起止日期以平台详情核对。

先测原始假设或对照，再依据已回读的覆盖、质量和稳定性结果改动候选。用新 `id` 登记每个变体。及时查看 `results-state.json`、`registration.json` 和 `checkpoint.json`。可从首份清单覆盖的有效主题中换题。仅出现在刷新清单中的主题由新派发建立首份清单。

发起模拟前，执行器复用当前市场、延迟和股票池的字段覆盖回执。若返回 `vector_requires_reduction`，先根据经济含义把 VECTOR 字段聚合成单值，再用于 `ts_backfill`。`reserved_assignment:<变量>:<行>:<列>` 指向语句开头需要换名的局部变量，行列从 1 开始。`empty_statement` 后的行列指向连续两个语句分隔符中的第二个。被拒绝的提案保留原因，执行器继续检查后续提案。

模拟质量和目标通过后，[顾问检查](run/theme_c_queued_review.py)和对照读取分别按[平台退避](run/theme_c_review_reads.py)推进。核查 `review-reads.json` 中的操作时点和 `review-blockers.json` 中的缺口。按同一候选的 `completedAt`、`firstAdvisorAt`、`platformReadyAt`、`allCurvesReadAt` 和 `admission.at` 记录实际耗时。

若 `review-blockers.json` 中出现 `coexistence`，本地已有共同日盈亏和当期名单足以确认冲突。该候选暂缓后续顾问查询，保留当前阶段、对照 ID、共同日数、相关系数与例外判据。名单变化后重新判断，冲突解除时按已有退避继续。缺曲线、共同日不足或证据不完整时沿用原核查。实际入库仍在共用锁内按当期全名单逐对复算。

待核候选全部暂缓、没有顾问或曲线任务需要推进时，停发前仍可读取字段和账号历史来准备候补。重启后先核验当前账号，再按当期名单恢复本地曲线和冲突判断。

到 drain 停发。已结清模拟和待入库时关闭工作页。end 后剩余的明确受理模拟继续按原路径对账。遇到 STOP 立即进入收尾，断点中的未知受理继续以原命令回执核对。确认 `checkpoint.json` 的在途为空、`browser-cleanup.json` 已关闭和 `products-preview.json` 已核账后交回。

```powershell
python -B -X utf8 research-runtime/run/wq_runtime.py C finish '成品数量、结账结果和本轮证据目录'
python -B -X utf8 research-runtime/run/wq_runtime.py C status
```
