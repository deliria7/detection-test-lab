# 目标检测算法评测与自动化回归平台：实测报告

本报告基于项目评测、回归与性能实测产物自动生成。

![项目实测总览](project_overview.png)

## 数据与协议

固定 COCO val2017 子集500图，seed=20261023；3699条原始标注含50条crowd、3649个普通目标，实际覆盖79类。
YOLO11n/s 均使用640输入、FP32、同一GPU、NMS IoU=.70、最多输出100个框。AP保留conf≥.001候选，采用官方COCOeval IoU=.50:.95及maxDets100；工作点conf≥.25、IoU=.50，同样遵循crowd/ignore规则。
设备：NVIDIA GeForce RTX 5060；Torch 2.11.0+cu130，Ultralytics 8.4.84。

## 500图模型对照

| 模型 | mAP50–95 | AP50 | Precision | Recall | F1 | TP / FP / FN | 忽略预测 |
|---|---:|---:|---:|---:|---:|---|---:|
| YOLO11n | 42.04% | 58.06% | 74.38% | 52.26% | 61.39% | 1907 / 657 / 1742 | 140 |
| YOLO11s | 49.73% | 66.01% | 74.54% | 61.55% | 67.43% | 2246 / 767 / 1403 | 142 |

候选s的mAP提高7.70个百分点；这是上游两个预训练模型的对照，不是本项目训练带来的提升。
回归结果：**PASS**。仅允许weights变化，核对相同数据、原始权重SHA和指标协议；预先规定mAP最多下降0.01、Recall最多下降0.02。通过只说明效果门禁，候选s未单独做服务性能验证，不能据此直接决定部署。

## 错例与归因线索

n基准共有2399条FP/FN记录，12张错例预览。

| 类型 | 几何线索 | 数量 |
|---|---|---:|
| FN | class_confusion_overlap | 94 |
| FN | localization_overlap | 423 |
| FN | no_same_class_overlap | 1210 |
| FN | same_class_candidate_present | 15 |
| FP | class_confusion_overlap | 92 |
| FP | duplicate_or_competing_detection | 94 |
| FP | localization_overlap | 266 |
| FP | no_annotated_overlap | 205 |

这些是基于框位置、类别与IoU的自动线索，需要人工复查图像；没有标注重叠不等同于图中不存在该物体。

## 同100图鲁棒性对照

| 场景 | mAP50–95 | 相对clean变化（百分点） | Recall |
|---|---:|---:|---:|
| clean | 48.10% | +0.00 | 53.05% |
| brightness | 48.05% | -0.05 | 51.97% |
| noise | 40.53% | -7.57 | 43.28% |
| blur | 44.85% | -3.25 | 46.95% |

同一组100图、同一模型与标签；亮度×0.6、噪声sigma15、5×5高斯模糊sigma1.5，噪声按seed和image ID确定。该结果不能直接与500图clean基准相减。

## 本地HTTP性能

5次预热剔除，并发1/4/8各50个计量请求；单worker、GPU模型调用加锁串行。成功吞吐用成功数除以整段实际时长。

| 并发 | 成功 / 请求 | P50 ms | P95 ms | P99 ms | 成功吞吐 req/s | 模型前向P50 ms | GPU排队P50 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 / 50 | 14.23 | 21.85 | 29.18 | 65.94 | 5.53 | 0.00 |
| 4 | 50 / 50 | 55.17 | 85.21 | 105.90 | 67.70 | 6.59 | 36.83 |
| 8 | 50 / 50 | 99.10 | 186.56 | 188.18 | 68.75 | 6.22 | 84.48 |

HTTP端到端包含排队、序列化与本机网络；模型前向取Ultralytics的inference阶段，不包含解码、预处理、NMS和HTTP。并发增大时，GPU锁等待明显增加。每档50次的小样本P99和短测吞吐不代表线上容量或长期稳定性。CPU/RSS为采样值，显存为Torch allocator观测值。

## 自动化与证据

JUnit记录120个检查结果（包含子测试），失败0、错误0、跳过0。终端项目测试与子测试分别计数，勿将两种口径重复相加。

覆盖数据映射、损坏图、类别/IoU/重复框、crowd/空预测/导出、扰动确定性、回归可比性和门禁、HTTP输入边界与GPU锁、百分位及成功吞吐统计。

- [基准指标](baseline/metrics.json) / [候选指标](candidate_yolo11s/metrics.json) / [模型比较CSV](model_comparison.csv)
- [错例CSV](baseline/bad_cases.csv) / [错例聚合](bad_case_summary.csv) / [逐类指标](baseline/per_class.csv)
- [鲁棒性报告](robustness_yolo11n/summary.md) / [回归报告](regression/comparison.md)
- [HTTP原始请求](performance/requests.csv) / [性能方法与环境](performance/metadata.json) / [JUnit](tests/junit.xml)
- [工程难点与落地记录](../docs/工程难点与落地记录.md)

本项目完成固定数据的评测与测试工程，没有训练检测器、验证跨业务域泛化、做ONNX/TensorRT部署或长期线上压测。

## 官方依据

- [COCOeval实现](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
- [Ultralytics预测参数](https://docs.ultralytics.com/modes/predict/)
- [YOLO11模型](https://docs.ultralytics.com/models/yolo11/)
