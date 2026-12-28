# 目标检测算法评测与自动化回归平台（detection-test-lab）

[在线运行回归诊断](https://deliria7-detection-test-lab.hf.space/) · [本地安装与复测](docs/本地回归诊断.md)

选择“8图门禁FAIL深挖”，LangGraph 通过 MCP 查询回归结果和漏检记录，再用 BGE 与 Qdrant 检索排查手册。Qwen 在原文范围内生成复查建议，实测指标直接取自报告。

[![CI Quality Gate & Docker Smoke](https://github.com/deliria7/detection-test-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/deliria7/detection-test-lab/actions/workflows/ci.yml)
[![Hugging Face Spaces Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Spaces-yellow)](https://huggingface.co/spaces/deliria7/detection-test-lab)

> **公网在线演示（免安装直接体验 AI 归因诊断、错例筛选与 16 项 Agent 评测）**：[Hugging Face Space 展示页](https://huggingface.co/spaces/deliria7/detection-test-lab) · [直连体验页](https://deliria7-detection-test-lab.hf.space)

面向计算机视觉目标检测场景的本地一体化评测、回归门禁、AI 归因诊断与自动化测试平台。基于官方 YOLO11 预训练检测器，完成固定 COCO 验证子集审计、正式 COCOeval 效果评测、错例几何归因与可视化叠框、光度扰动鲁棒性对照、模型版本回归门禁、FastAPI + SQLite 本地任务调度平台、基于 Function Calling 的 AI 回归归因 Agent 与 16 项防幻觉评测基准、`Playwright` POM 端到端 UI 自动化测试、`pytest` 自动化测试套件以及 JMeter 分档并发压测。

## 核心能力与可视化平台

双击项目根目录的 [启动算法测试平台.cmd](启动算法测试平台.cmd)（或运行 `scripts/serve_platform.py`），即可在浏览器访问 **http://127.0.0.1:8787**；关闭时双击 [停止算法测试平台.cmd](停止算法测试平台.cmd)。服务在后台运行，重复启动自动复用已有实例。

平台采用 `FastAPI` + `SQLite` + 原生离线 `HTML/CSS/JS`（无 CDN 依赖），提供七个核心页面：**工作台、任务中心、评测与模型对照、错例库、鲁棒性测试、性能报告、AI 归因诊断**，支持以下能力：

- **六类任务调度**：支持 `evaluation`、`robustness`、`regression`、`performance`、`tests` 与一键 `pipeline`，单 worker 串行排队，实时阶段进度与增量日志，取消任务时精准终止任务所属父子进程树，重启后自动保留历史任务记录；每次任务输出独立隔离在 `reports/platform_runs/<任务ID>`，不覆盖主基准报告。
- **质量门禁与执行故障分离**：模型回归若发生可比的质量退化（如 8 图负例中 Recall 下降 7.32 个百分点超过预设 2 个百分点上限），平台标记门禁 `FAIL` 并继续采集后续性能与自动化测试证据，界面明确展示“门禁未通过”；若发生协议不可比或程序执行异常则立即中止。
- **错例原图追溯**：支持按类别与错例类型筛选、分页，并按 `run_id` 与 `image_id` 校验数据哈希后返回原图，在前端通过 SVG `viewBox` 精准叠绘 FP 预测框与 FN 真值框。
- **AI 回归归因与防幻觉评测**：提供 4 个白名单只读 Function Calling 工具（回归门禁、错例明细、鲁棒性扰动、JMeter 瓶颈），支持离线确定性多步规划与 OpenAI 兼容大模型无缝切换；内置路径穿越阻断、步数熔断与后置防幻觉证据核验（校验文件溯源、数值一致与结论一致），配套 16 项自动化评测基准（覆盖路由归因、错参自纠、安全拦截与幻觉捕获）。
- **全套自动化验收**：175 项 `pytest` + 17 个子测试全部通过，包含基于 `Playwright` POM 分层的 12 项真实浏览器端到端自动化测试（覆盖 7 页面导航、SVG 错例叠框、任务提交/取消闭环、AI 归因调用链、390px 窄屏零横向溢出及失败自动留存截图与 Trace）。

## 实测报告与工程文档

- [项目实测总报告](reports/project_summary.md) 与 [实测总览图](reports/project_overview.png)
- [可视化自动化平台验收报告](reports/platform_acceptance/验收报告.md)
- [JMeter 性能与逐级压力测试实测报告](reports/jmeter/20261103-134816/实测报告.md)
- [动态微批（Dynamic Batching）vs 串行推理 RTX 5060 实测对照报告](reports/dynamic_batch_benchmark/report.md)
- [AI 归因 Agent 自动化评测报告（16 项基准）](reports/triage_eval/report.md)
- [工程难点与故障排查记录](docs/工程难点与落地记录.md) · [开源项目设计参考](docs/开源项目对标.md)

| 模块 | 核心实现与实测结果 |
| --- | --- |
| 数据审计 | 固定 COCO `val2017` 子集 500 图（`seed=20261023`），3,699 条原始标注（含 50 条 `crowd`）、3,649 个非 crowd 目标框、覆盖 79 类；绑定图像/标注 SHA-256 与类别映射 |
| 正式评测 | 同 500 图正式 `COCOeval`（`maxDets=100`，AP 候选 `conf≥0.001`，工作点 `conf≥0.25 / IoU≥0.50`）；YOLO11n `mAP50–95 = 42.04%`（P `74.38%` / R `52.26%` / F1 `61.39%`），YOLO11s `mAP50–95 = 49.73%` |
| 错例分析 | 导出 YOLO11n 基准 2,399 条 FP/FN 错例明细（657 FP / 1,742 FN），按类别混淆、定位偏差、重复检测等几何线索分类归档并支持平台原图叠框复核 |
| 鲁棒性对照 | 同 100 图构造 `clean` / 亮度（×0.6） / 噪声（`sigma=15`） / 模糊（`5×5, sigma=1.5`）确定性扰动；噪声场景下 `mAP` 较 `clean` 基线下降 7.57 个百分点 |
| 回归门禁 | `n → s` 校验数据哈希、图像 ID 清单与指标协议一致性，显式允许权重变更；500 图与 100 图回归 `PASS`，8 图负例 Recall 下降 7.32 个百分点自动触发 `FAIL` 拦截 |
| 自动化测试 | 184 项 `pytest` + 17 个子测试全通过：含离线契约与回归门禁单测、13 项 AI Agent 单测、8 项多后端/动态微批/复合索引/Celery/Webhook 架构测试，以及 12 项 `Playwright` POM 真实浏览器 E2E（失败自动保存截图与 Trace、390px 移动端零横向溢出） |
| 架构可扩展性 | 抽象 `DetectorAdapter` 统一协议（支持本地 YOLO、远程黑盒 HTTP 与 ONNX 插件零改代码接入）；`SQLAlchemy 2.0` 错例库建 `(run_id, kind, category_name, hint)` 复合索引（兼容 PostgreSQL/MySQL/SQLite）；提供 `Redis + Celery` 多 Worker 调度与 `docker-compose.prod.yml`；支持 YAML 可配置门禁与失败自动 AI 归因 → 飞书卡片 / 钉钉加签 Webhook 告警 |
| 动态微批优化 | `DynamicBatchInferenceService`（`batch=8, max_wait=10ms`）在 RTX 5060 同 50 图实测对照：16/32/64 并发 P95 延迟较串行分别下降 **65.2% / 64.0% / 46.3%**，吞吐分别提升 **+72.7% / +83.6% / +70.0%**（同步量化了 1 并发下攒批窗口带来的 +40.3% 延迟权衡） |
| AI 归因与评测 | `triage_tools` + `triage_agent` + `triage_eval` 实现多步 Function Calling 归因（8 图 FAIL 自动下钻 `query_bad_cases` 定位 `person` 漏检）与后置防幻觉核验；16 项基准评测门禁全过（工具选择、Schema 合法、证据溯源与安全兜底均为 100%） |
| 持续集成与交付 | 内置 `Dockerfile`（非 root 用户 + `HEALTHCHECK`）与 `docker-compose.yml` 一键部署；配置 `.github/workflows/ci.yml` 三段流水线（离线单测与 16 项 Agent 评测门禁、12 项 Playwright 浏览器 E2E、真实 Docker 镜像构建与容器接口冒烟） |
| 性能与压测 | 本地 `127.0.0.1:8765/predict` HTTP 推理服务；JMeter 固定 50 图 1→64 逐级并发及单并发恢复共 29,172 请求 0 失败；32 并发通过 500 ms 预设基线，64 并发 P95 达 664.70 ms（主因为单卡 GPU 锁串行排队，纯推理 P50 5.15 ms），恢复单并发 P95 降至 13.00 ms |

## 项目结构

```text
configs/                     评测、候选模型、扰动、回归、性能及 JMeter 压测配置
web/                         离线原生 HTML/CSS/JS 前端界面（6 页面 + SVG 错例叠框）
src/detection_eval/
  inference.py               显式加载 torchvision.ops.nms 的受检推理入口（含超时熔断）
  matching.py                单图普通框一对一匹配与逐框证据分析模块
  evaluation.py              固定数据推理、官方 COCOeval 与错例导出
  robustness.py              确定性同尺寸光度扰动（按 image_id 派生 seed）
  regression.py              可比性协议校验、允许变更白名单与质量门禁
  service.py                 FastAPI 原始图像字节 HTTP 推理服务（支持串行与 Dynamic Batching 动态微批）
  adapters.py                统一 DetectorAdapter 插件协议（本地 YOLO / 远程黑盒 HTTP / ONNX）
  storage.py                 SQLAlchemy 2.0 多数据库索引存储（复合索引错例库 + 共享任务状态表）
  celery_queue.py            Redis + Celery 多 Worker 分布式任务调度与撤回接口
  gate_notify.py             可配置 YAML 多测试集门禁与飞书卡片 / 钉钉加签 Webhook 告警闭环
  performance.py             分位数延迟、吞吐量与分阶段耗时统计
  platform_api.py            可视化平台后端接口（任务管理、错例图校验、AI 归因接口、公网只读保护）
  platform_jobs.py           持久化任务队列、阶段调度与子进程树取消
  platform_media.py          冻结数据哈希核验与原图安全读取
  triage_tools.py            OpenAI 兼容 Function Calling 只读工具集与白名单安全分发器
  triage_agent.py            多步归因 Agent 编排器（离线确定性 / OpenAI 兼容）与防幻觉证据核验
  triage_eval.py             16 项 Agent 自动化评测基准（路由、错参自纠、安全拦截、幻觉捕获）
scripts/                     命令行分阶段入口、平台服务、动态微批压测、门禁告警与 JMeter 驱动
tests/                       184 项 pytest + 17 子测试（含 tests/e2e/ Playwright POM 端到端套件）
.github/workflows/ci.yml     GitHub Actions 持续测试、告警验证与双 Dockerfile 容器冒烟流水线
Dockerfile / docker-compose  单机版与 PostgreSQL + Redis + Celery 多容器生产编排（docker-compose.prod.yml）
docs/                        工程难点与故障排查记录、开源设计参考
reports/                     关键实测汇总报告与总览图表
```

## 快速运行

### 1. 环境准备

运行环境示例：Python 3.11、PyTorch（CUDA）、`torchvision`、`Ultralytics`、`pycocotools`、`FastAPI`、`Uvicorn`、`OpenCV`、`pytest`。新机器请先按 [PyTorch 官方指南](https://pytorch.org/get-started/locally/) 安装与本机 GPU 匹配的 `torch` / `torchvision`，再安装依赖：

```powershell
pip install -r requirements.txt
```

校验环境与准备固定 500 图 COCO 验证子集：

```powershell
python scripts/check_environment.py
python scripts/download_annotations.py
python scripts/prepare_dataset.py --annotations data/raw/instances_val2017.json --size 500 --seed 20261023 --workers 4
```

模型权重 `weights/yolo11n.pt` 与 `weights/yolo11s.pt` 取自 [Ultralytics 官方 assets v8.3.0](https://github.com/ultralytics/assets/releases/tag/v8.3.0)，校验值如下：
- `yolo11n.pt` SHA-256：`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`
- `yolo11s.pt` SHA-256：`85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`

### 2. 一键全流程与分阶段命令行

```powershell
# 全流程串行执行（测试 -> 基线 -> 候选 -> 扰动 -> 回归 -> HTTP 性能 -> 总报告）
python scripts/run_project.py

# 分阶段单独执行
python scripts/evaluate_dataset.py --config configs/evaluation.yaml
python scripts/evaluate_dataset.py --config configs/candidate_yolo11s.yaml
python scripts/evaluate_robustness.py --config configs/robustness.yaml
python scripts/compare_runs.py reports/baseline reports/candidate_yolo11s --allow-config-change weights --output reports/regression
python scripts/benchmark_performance.py
python -m pytest tests -q --junitxml=reports/tests/junit.xml
python -m pytest tests/e2e -v                     # 单独运行 12 项 Playwright POM 端到端测试
python scripts/evaluate_triage_agent.py eval      # 运行 16 项 AI 归因 Agent 自动化评测基准
python scripts/evaluate_triage_agent.py diagnose --run-id 20261023-165336-08d265e7f0 --question "分析回归门禁失败原因"
python scripts/ci_gate_notify.py --profile smoke_8_negative --run-id 20261023-165336-08d265e7f0 --dry-run
python scripts/benchmark_dynamic_batch.py --requests 160 --batch-size 8 --max-wait-ms 10
python scripts/build_report.py
```

回归退出码约定：`0` = `PASS`，`1` = 质量门禁 `FAIL`，`2` = 数据或协议 `NOT_COMPARABLE`。

### 3. 启动本地推理服务与 JMeter 压测

单独启动 HTTP 推理服务（仅监听 `127.0.0.1:8765`，`GET /health`、`POST /predict` 接收原始图片字节，含空内容 `400`、坏图 `422`、不支持类型 `415`、超 10 MiB `413`、未就绪 `503` 契约校验）：

```powershell
python scripts/serve_model.py
```

JMeter 压测入口（便携安装 Apache JMeter 5.6.3 后可直接运行，自动拉起专属服务并在退出或异常时按父进程 ID 清理）：
- `JMeter_1_GUI.cmd`：打开 JMeter GUI 调试单次请求；
- `JMeter_2_smoke.cmd`：执行单请求冒烟与 JSON 响应契约校验；
- `JMeter_3_load.cmd`：执行 1 / 4 / 8 / 16 / 32 / 64 逐级并发及单用户恢复压测并汇总稳态报告与进程树资源指标。

### 4. Docker 容器化部署、Hugging Face Spaces 与 GitHub Actions CI

使用 Docker Compose 一键构建并启动可视化工作台（支持 Linux / Windows / macOS，任务数据库持久化至命名卷 `platform_state`）：

```bash
docker compose up --build -d
# 访问 http://127.0.0.1:8787  |  健康检查 http://127.0.0.1:8787/api/health

# 或启动团队级多容器生产栈（PostgreSQL + Redis + FastAPI + 2x Celery Worker）：
docker compose -f docker-compose.prod.yml up --build -d --scale celery-worker=2
```

或使用原生 Docker 命令构建运行：

```bash
docker build -t detection-test-lab .
docker run -d --name detection-test-lab -p 127.0.0.1:8787:8787 detection-test-lab
```

**免费公网在线演示（Hugging Face Spaces Docker SDK）**：
仓库已内置轻量无 `torch` 演示镜像（[Dockerfile.hf](Dockerfile.hf)，监听 `7860`、UID `1000`、`PLATFORM_READONLY_DEMO=1` 只读保护）、Space 配置（[deploy/hf_space/README.md](deploy/hf_space/README.md)）、一键部署脚本（[scripts/deploy_hf_space.py](scripts/deploy_hf_space.py)）以及自动同步工作流（[deploy-hf-space.yml](.github/workflows/deploy-hf-space.yml)）。在 GitHub 仓库 Secrets 中配置 `HF_TOKEN` 与 `HF_SPACE_ID`（如 `<username>/detection-test-lab`）后，每次推送自动发布在线只读演示版（支持实时 AI 归因诊断与 16 项 Agent 评测）。

每次 `push` 或 `pull_request` 至 `main` 分支，GitHub Actions（[ci.yml](.github/workflows/ci.yml)）自动触发三项检查：
1. **`unit-and-agent-eval`**：在 Ubuntu Runner 运行全部离线单元测试、API 契约、回归门禁与 16 项 AI Agent 评测基准，上传 JUnit 与评测报告；
2. **`playwright-e2e`**：安装无头 Chromium 运行 12 项 Playwright POM 浏览器端到端用例，失败时自动归档页面截图与 Trace 诊断包；
3. **`docker-build-smoke`**：真实构建完整版 `Dockerfile` 与 Hugging Face 轻量演示版 `Dockerfile.hf`，拉起容器验证 `/api/health`、只读保护（`403`）、反代同源头与 `/api/triage/diagnose` 端到端连通性。

## 关键评测约定

- **显式编译版 NMS 与超时熔断**：推理入口显式加载 `torchvision.ops.nms`（修复纯 Python NMS 退化导致单图 432.7 ms 超时截断问题，降至 0.37 ms），并在检测到 NMS 超时告警时拒绝导出潜在截断结果。
- **数据与标注一致性**：COCO 类别 ID 不连续，显式维护映射并校验图像/标注 SHA-256；保留原始 `crowd` 标注供官方 `COCOeval` 使用，YOLO 标注仅保留普通目标框。
- **评测口径隔离**：正式批量评测固定 `maxDets=100`，区分多 IoU `mAP` 与固定工作点 `Precision/Recall/F1`；鲁棒性 `clean` 与扰动严格基于同一组 100 图对照，禁止跨样本量直接相减归因。
- **适用边界**：本项目聚焦检测模型离线评测、工程化回归门禁与本地单机服务压测，不涉及检测器训练、量化/TensorRT 导出或线上分布式生产部署。

## 参考资料

[COCOeval 实现](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) · [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · [FastAPI](https://fastapi.tiangolo.com/) · [pytest](https://docs.pytest.org/) · [Apache JMeter](https://jmeter.apache.org/)
