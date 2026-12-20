# WorldQuant BRAIN · Theme Alpha 研究

这条分支专门研究如何在 BRAIN 当期的限时 Theme 下挖掘合格 Alpha。平台主题决定可选市场、延迟和其他条件，经济假设决定研究什么信号。主题更换后，管线重新读取要求，按新条件选题。

研发目标是固定版本多次独立启动后，平均每小时新增 **8 条**合格的主题 Alpha。每条成果都要通过研究验收，在入库时命中目标 Theme 且处于有效期内。奖励倍数单独记录。

当前提供选题范围、字段预检、回执核验和试验统计模块。独立执行者通过本机运行环境接收已授权的研究请求，实际产量按逐轮台账核对。

- [研究流程、入库规则与试验方法](docs/Theme研究管线.md)
- [通用 Idea 研究方法](docs/README.md)
- [主题筛选](run/brain_theme.py) · [研究验收](run/brain_theme_research.py) · [试验记录](run/brain_theme_trial.py) · [离线测试](run/test-brain-theme.py)

## 本地检查

用 Python 3.11 或更高版本运行，环境需提供 IANA 时区数据。Windows 缺少时区数据库时可安装 `tzdata`。

```console
python -B -X utf8 run/test-brain-theme.py
```

测试使用示例数据，无需 BRAIN 账号。
