# Idea-driven Alpha Research Pipeline for WorldQuant BRAIN

- [V4 顾问版美股 Idea](Idea管线v4顾问验收.md) · 顾问验收、计塔与提交优先级。

基于经济想法的 Alpha 因子挖掘管线，使用 [WorldQuant BRAIN](https://platform.worldquantbrain.com/) 进行模拟回测和研究迭代。

## Motivation

我们希望探索怎样将经济学研究中的想法、对股票市场的观察以及对数据含义的理解，转化为有经济逻辑、可检验的选股信号，并在 WorldQuant BRAIN 上持续验证和改进这些信号。

管线从一个具体的经济问题起步，提出关于股票未来收益的预测，选择能够度量相关经济现象的数据，构建 Alpha 表达式及必要的对照。根据实际回测结果进一步研究，每轮增强都保留明确的理由和检验依据。研究目标是挖掘具有经济解释、良好回测表现及独立预测价值的 Alpha，并形成可复用、可迭代的因子研究方法。

本仓库公开研究规则、流程图和关键执行源代码，并用版本管理比较增强方法的变化。

## Research Pipeline

1. V3 在研究收口后优先完成待增强事项；独立开题按公用随机主题队列，交替使用自主经济想法与已有 Alpha。
2. 将研究想法写成可检验的收益预测，构建首版 Alpha 和对照，并在 BRAIN 上回测。
3. 根据经济预测和回测反馈逐轮增强，检验各项改动的贡献。
4. 高评级回执自动核对成品资格及与现役参照的共存关系，合格即入库，落选携具体障碍进入后续增强待办。

每道题形成完整的研究循环，后续版本通过可比的研究试验评估方法改进。

## 版本

| 版本 | 研究方法 | 状态 |
| --- | --- | --- |
| `v1.0.0` | 合成、切割、加增量信息、调参四个增强方向 | 现役基线 |
| `v2-backtest-guided` | 读本题完整回执，每轮自主选择增强或探测 | V2 试跑基线 |
| `v2.1-auto-admission` | [自动检查所有高评级回执，落选进入后续增强待办](Idea管线v2设计.md)；主 Agent 构思，独立复核 | V2.1 基线，已离线验证 |
| `v3-random-opening` | [公用主题随机队列、双来源轮换及已有 Alpha 分组选择](Idea管线v3开题设计.md)；按优先级处理待增强事项 | 开发分支，待实测 |

- [V3 开题与抽取入口](Idea管线v3开题设计.md) · [主题配置](../run/brain-idea-themes.json) · [开题调度器](../run/brain_idea_opening.py)
- [题内反馈与归因](Idea管线v3开题设计.md#题内反馈与归因) · [逐版简报](../run/brain_idea_feedback.py) · [配对收益与风险](../run/brain_idea_evidence.py) · [回测在途时长](../run/brain_simulation_usage.py)
- [V3 总流程图（Mermaid）](因子增强总管线.mmd)
- [V3 研究启动说明](2026-12-01-第二轮-字段与经济想法起步的Idea增强.md) · [含登记、复核与入库的完整流程](2026-12-01-独立Idea增强流程图.mmd)
- 单轮参考图：[Sharpe](因子增强-Sharpe探测与尝试流程图.mmd) · [Fitness 与换手](因子增强-Fitness与换手流程图.mmd) · [相关性](相关性增强.mmd)
- [执行器](../output/alpha-idea-multi-agent-20261204/campaign.py) · [本题完整回执入口](../run/brain_idea_feedback.py)
- [V1 稳定基线](https://github.com/sfruccwt/worldquant-idea-pipeline/tree/v1.0.0)

## 版本口径

主要版本反映研究方法的变化，例如增强方案如何产生、选择以及根据实测判断。公式语法、平台报错、兼容性、去重、轮询和回执留档等修复属于当前版本内维护。稳定版本用 Git tag 固定，后续设计和试验从单独分支开始，方法确定并通过实测验证后再形成新的稳定版本。

本仓库发布管线设计和关键执行代码。完整运行依赖研究者自己的 BRAIN 账号、本地共享运行模块及研究资料。实际账户数据、回测原始回执和候选 Alpha 库保存在本地工作区。
