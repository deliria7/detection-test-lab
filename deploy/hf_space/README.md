---
title: Detection Test Lab
emoji: 🔬
colorFrom: indigo
colorTo: teal
sdk: docker
app_port: 7860
pinned: false
short_description: 目标检测评测、回归门禁与 AI 归因诊断平台（在线演示）
---

# 目标检测算法评测与自动化回归平台（在线演示）

本项目为 [deliria7/detection-test-lab](https://github.com/deliria7/detection-test-lab) 的 **Hugging Face Spaces 公网在线演示环境**。

### 在线可直接体验的能力
1. **7 页面评测可视化工作台**：工作台总览、评测与模型对照（YOLO11n/11s 500 图 `COCOeval`）、错例库筛选、100 图鲁棒性退化图表、JMeter 并发性能报告；
2. **实时 AI 归因诊断（`#triage`）**：一键体验 4 个预设场景（含 8 图回归 `FAIL` 自动多步下钻定位 `person` 漏检、JMeter 64 并发单卡锁排队定位），实时展示 Function Calling 工具调用链与后置防幻觉溯源核验；
3. **16 项 Agent 自动化评测基准**：点击「重跑 16 项评测」在线实时运行路由、错参自纠、路径穿越拦截与防幻觉门禁测试。

> 说明：公网演示环境默认开启 `PLATFORM_READONLY_DEMO=1`（禁用远程新建重型训练任务与关机接口）；如需运行完整本地 GPU 推理、任务调度与 JMeter 压测，请拉取 GitHub 仓库后使用 `docker compose up --build` 启动完整版。
