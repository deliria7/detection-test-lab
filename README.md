# 目标检测算法评测与自动化回归平台（detection-test-lab）

面向计算机视觉目标检测场景的本地一体化评测、回归门禁与性能压测平台。基于官方 YOLO11 预训练检测器，完成固定 COCO 验证子集审计、正式 COCOeval 效果评测、错例几何归因与可视化叠框、光度扰动鲁棒性对照、模型版本回归门禁、FastAPI + SQLite 本地任务调度平台、`pytest` 自动化测试套件以及 JMeter 分档并发压测。

## 核心能力与可视化平台

双击项目根目录的 [启动算法测试平台.cmd](启动算法测试平台.cmd)（或运行 `scripts/serve_platform.py`），即可在浏览器访问 **http://127.0.0.1:8787**；关闭时双击 [停止算法测试平台.cmd](停止算法测试平台.cmd)。服务在后台运行，重复启动自动复用已有实例。

平台采用 `FastAPI` + `SQLite` + 原生离线 `HTML/CSS/JS`（无 CDN 依赖），提供六个核心页面：**工作台、任务中心、评测与模型对照、错例库、鲁棒性测试、性能报告**，支持以下能力：

- **六类任务调度**：支持 `evaluation`、`robustness`、`regression`、`performance`、`tests` 与一键 `pipeline`，单 worker 串行排队，实时阶段进度与增量日志，取消任务时精准终止任务所属父子进程树，重启后自动保留历史任务记录；每次任务输出独立隔离在 `reports/platform_runs/<任务ID>`，不覆盖主基准报告。
- **质量门禁与执行故障分离**：模型回归若发生可比的质量退化（如 8 图负例中 Recall 下降 7.32 个百分点超过预设 2 个百分点上限），平台标记门禁 `FAIL` 并继续采集后续性能与自动化测试证据，界面明确展示“门禁未通过”；若发生协议不可比或程序执行异常则立即中止。
- **错例原图追溯**：支持按类别与错例类型筛选、分页，并按 `run_id` 与 `image_id` 校验数据哈希后返回原图，在前端通过 SVG `viewBox` 精准叠绘 FP 预测框与 FN 真值框。
- **全套自动化验收**：144 项 `pytest` + 15 个子测试（159 项 JUnit 检查）全部通过，覆盖 6 页面与 390px 窄屏响应式布局检查。

## 实测报告与工程文档

- [项目实测总报告](reports/project_summary.md) 与 [实测总览图](reports/project_overview.png)
- [可视化自动化平台验收报告](reports/platform_acceptance/验收报告.md)
- [JMeter 性能与逐级压力测试实测报告](reports/jmeter/20261103-134816/实测报告.md)
- [工程难点与故障排查记录](docs/工程难点与落地记录.md) · [开源项目设计参考](docs/开源项目对标.md)

| 模块 | 核心实现与实测结果 |
| --- | --- |
| 数据审计 | 固定 COCO `val2017` 子集 500 图（`seed=20261023`），3,699 条原始标注（含 50 条 `crowd`）、3,649 个非 crowd 目标框、覆盖 79 类；绑定图像/标注 SHA-256 与类别映射 |
| 正式评测 | 同 500 图正式 `COCOeval`（`maxDets=100`，AP 候选 `conf≥0.001`，工作点 `conf≥0.25 / IoU≥0.50`）；YOLO11n `mAP50–95 = 42.04%`（P `74.38%` / R `52.26%` / F1 `61.39%`），YOLO11s `mAP50–95 = 49.73%` |
| 错例分析 | 导出 YOLO11n 基准 2,399 条 FP/FN 错例明细（657 FP / 1,742 FN），按类别混淆、定位偏差、重复检测等几何线索分类归档并支持平台原图叠框复核 |
| 鲁棒性对照 | 同 100 图构造 `clean` / 亮度（×0.6） / 噪声（`sigma=15`） / 模糊（`5×5, sigma=1.5`）确定性扰动；噪声场景下 `mAP` 较 `clean` 基线下降 7.57 个百分点 |
| 回归门禁 | `n → s` 校验数据哈希、图像 ID 清单与指标协议一致性，显式允许权重变更；500 图与 100 图回归 `PASS`，8 图负例 Recall 下降 7.32 个百分点自动触发 `FAIL` 拦截 |
| 自动化测试 | 144 项 `pytest` + 15 个子测试全通过，覆盖数据契约、指标导出、扰动确定性、回归门禁、HTTP 接口边界、进程树取消与 NMS 超时熔断 |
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
  service.py                 FastAPI 原始图像字节 HTTP 推理服务（含 GPU 互斥锁）
  performance.py             分位数延迟、吞吐量与分阶段耗时统计
  platform_api.py            可视化平台后端接口（任务管理、错例图校验、产物下载）
  platform_jobs.py           SQLite 持久化任务队列、阶段调度与子进程树取消
  platform_media.py          冻结数据哈希核验与原图安全读取
scripts/                     命令行分阶段入口、平台服务、报告生成与 JMeter 驱动
tests/                       144 项 pytest + 15 子测试自动化回归套件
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

## 关键评测约定

- **显式编译版 NMS 与超时熔断**：推理入口显式加载 `torchvision.ops.nms`（修复纯 Python NMS 退化导致单图 432.7 ms 超时截断问题，降至 0.37 ms），并在检测到 NMS 超时告警时拒绝导出潜在截断结果。
- **数据与标注一致性**：COCO 类别 ID 不连续，显式维护映射并校验图像/标注 SHA-256；保留原始 `crowd` 标注供官方 `COCOeval` 使用，YOLO 标注仅保留普通目标框。
- **评测口径隔离**：正式批量评测固定 `maxDets=100`，区分多 IoU `mAP` 与固定工作点 `Precision/Recall/F1`；鲁棒性 `clean` 与扰动严格基于同一组 100 图对照，禁止跨样本量直接相减归因。
- **适用边界**：本项目聚焦检测模型离线评测、工程化回归门禁与本地单机服务压测，不涉及检测器训练、量化/TensorRT 导出或线上分布式生产部署。

## 参考资料

[COCOeval 实现](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) · [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · [FastAPI](https://fastapi.tiangolo.com/) · [pytest](https://docs.pytest.org/) · [Apache JMeter](https://jmeter.apache.org/)
