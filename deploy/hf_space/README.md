---
title: Detection Test Lab
emoji: 🐠
colorFrom: purple
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: '3.12'
app_file: app.py
pinned: false
license: mit
short_description: 目标检测回归诊断 Agent · LangGraph、MCP、BGE、Qdrant 与 Qwen
---

# 目标检测回归诊断 Agent

点击“8图门禁FAIL深挖”即可查看回归报告、漏检类别、工具调用记录和手册引用。另提供 500 图主回归、噪声退化与并发压测三个场景。

默认页面先展示已有报告，点击后实时运行 LangGraph 和 MCP。BGE 与 Qdrant 检索排查手册，Qwen 约束生成复查建议。首次加载模型需要一些时间。演示只读取已有报告，不发起训练或压测。

[项目代码与本地复测方法](https://github.com/deliria7/detection-test-lab)
