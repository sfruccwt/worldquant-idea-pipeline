# B 线研究约定

2026 年 12 月 24 日 B4 结束后，B 线专做基于真实逐股历史数据的机器学习选股。改进者接续或上下文压缩后先在 WorldQuant 根目录运行 `python -B -X utf8 research-runtime/run/wq_runtime.py B status`。收到全新专项或整线派发的执行者先用派发号运行 `B claim`，接续用 `B status`。

读[研究目标](docs/机器学习研究目标.md)、[接续](docs/接续.md)及主项目共用手册。运行时查本地 `pipelines/discovery/output/接续.md`。禁止用历史 Alpha 排序、组合、调仓、检查预测或归因代替逐股模型的信号发现。旧版入口仅供复核。受控执行者以外不在真实数据上探索新预测。严守独立 Test，遵守派发窗口、周额度、hold、STOP 和账号总名额。改进者只维护 B 工作树，执行者只写分配的活动目录和获准的入库位置。
