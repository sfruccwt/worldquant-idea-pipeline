# C · 通用 Theme Alpha 管线

按账号当前可用 Theme 的条件产出合格单条 Alpha。同一条管线接到下一个 Theme 时，按新条件继续开题、实测和改进。研究方法和市场由任务决定。既有美股研究可供参考。

| 版本 | 用途 |
| --- | --- |
| [codex/theme-pipeline](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/codex/theme-pipeline) | V4.2 质量验收、主题读取、字段覆盖、匹配和历史实测 |
| [theme-continuous](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/theme-continuous) | 通用主题切换、独立执行和两路整线验收 |

主工作区的 `pipelines/theme` 是本线工作树，依赖 [共用运行环境](https://github.com/sfruccwt/worldquant-research-runtime)。主管线使用 GPT-6.3 Astra 的 Continue 模式，负责派发、复核、版本集成和下一轮决策。具体研究、验证和试跑交给新建的顶层 Session，统一使用 GPT-6.2 Sol、Extra High、Fast。每次实验绑定本地 Git 提交，阶段性成果按需要同步到本分支。

执行程序在研究、发起每笔模拟、入库、核销在途前使用 [authorize](run/theme_continuous_runtime.py)，将返回的绑定写进任务记录。旧版 [Theme 方法文档](docs/Theme研究管线.md) 可作参考，运行时以共用 C 线为准。

两路整线每轮 20–60 分钟，同版至少三轮，合格实际新增按总用时平均至少 8 条/小时。达到市场质量标准、逐对共存、去重、真实入库与成品归因之外，每项计数须保留事先读取的账号主题清单原件 `theme-catalog.json`（status、path、at、body）和任务的 `themeId`。以平台 `MATCHES_THEMES` 中目标 ID 的明确通过及当期有效为准。保留用于核验的实际结果、阶段用时和证据。任务数据、私有候选和账号资料留在本地。
