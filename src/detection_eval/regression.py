"""Compare persisted detection evaluations under identical data/metric scopes."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path


def _flatten(value: dict, prefix: str = "") -> dict:
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            result.update(_flatten(item, name))
        else:
            result[name] = item
    return result


def load_run(directory: str | Path) -> dict:
    directory = Path(directory)
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    predictions = json.loads((directory / "predictions.json").read_text(encoding="utf-8"))
    result = {"metrics": metrics, "predictions": predictions, "directory": str(directory.resolve())}
    for name in ("config", "provenance", "images"):
        path = directory / f"{name}.json"
        if path.exists():
            result[name] = json.loads(path.read_text(encoding="utf-8"))
        elif name in metrics:
            result[name] = metrics[name]
    for filename in ("inference.json", "run.json"):
        run_path = directory / filename
        if run_path.exists():
            metadata = json.loads(run_path.read_text(encoding="utf-8"))
            for name in ("config", "provenance", "images"):
                if name not in result and name in metadata:
                    result[name] = metadata[name]
    return result


def _image_ids(run: dict) -> list[int]:
    images = run.get("images")
    if images is None:
        images = run.get("metrics", {}).get("scope", {}).get("image_ids")
    if images is None:
        raise ValueError("missing evaluated image IDs (predictions cannot identify empty images)")
    identifiers = [int(row.get("image_id", row.get("id"))) if isinstance(row, dict) else int(row) for row in images]
    if not identifiers or len(identifiers) != len(set(identifiers)):
        raise ValueError("empty or duplicate evaluated image IDs")
    return sorted(identifiers)


def _number(metrics: dict, section: str, key: str) -> float:
    try:
        value = metrics[section][key]
        if isinstance(value, bool):
            raise ValueError()
        value = float(value)
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"missing or invalid metric: {section}.{key}") from None
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"invalid metric: {section}.{key}")
    return value


def _prediction_groups(run: dict, image_ids: list[int]) -> dict:
    groups = defaultdict(list)
    if not isinstance(run.get("predictions"), list):
        raise ValueError("missing predictions list")
    for pred in run["predictions"]:
        if pred["image_id"] not in image_ids:
            raise ValueError("prediction references an unevaluated image")
        if (len(pred["bbox"]) != 4 or not all(math.isfinite(float(v)) for v in pred["bbox"])
                or pred["bbox"][2] <= 0 or pred["bbox"][3] <= 0
                or not math.isfinite(float(pred["score"])) or not 0 <= pred["score"] <= 1):
            raise ValueError("invalid prediction geometry or score")
        groups[pred["image_id"]].append({key: pred[key] for key in ("category_id", "bbox", "score")})
    for rows in groups.values():
        rows.sort(key=lambda row: json.dumps(row, sort_keys=True))
    return groups


def compare_runs(baseline: dict, candidate: dict, *, max_map_drop: float = .01,
                 max_recall_drop: float = .02, allow_config_changes: list[str] | None = None) -> dict:
    """Return PASS/FAIL or NOT_COMPARABLE; never silently relax data or metrics."""
    for limit in (max_map_drop, max_recall_drop):
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("drop limits must be finite and nonnegative")
    errors, changes = [], []
    allowed = set(allow_config_changes or [])
    protected = ("manifest", "annotations", "dataset", "category_mapping", "confidence", "match_iou",
                 "metric", "evaluation", "operating_confidence", "eval_confidence", "max_det")
    if any(any(part.startswith(prefix) for prefix in protected) for path in allowed for part in path.split(".")):
        raise ValueError("data and metric definitions cannot be allowed changes")
    ids_a, ids_b = [], []
    try:
        ids_a, ids_b = _image_ids(baseline), _image_ids(candidate)
        if ids_a != ids_b:
            errors.append("evaluated image IDs differ")
        if baseline["metrics"].get("robustness") != candidate["metrics"].get("robustness"):
            errors.append("robustness scenarios or corruption settings differ")
        for run, identifiers in ((baseline, ids_a), (candidate, ids_b)):
            claimed = run.get("provenance", {}).get("image_ids")
            if claimed is not None and sorted(claimed) != identifiers:
                errors.append("provenance image IDs do not match evaluated images")
            scope_count = run["metrics"].get("scope", {}).get("images")
            if scope_count is not None and scope_count != len(identifiers):
                errors.append("metric image count does not match evaluated images")
        for key in ("config", "provenance"):
            if not baseline.get(key) or not candidate.get(key):
                errors.append(f"missing {key}")
        configs = [_flatten(run.get("config", {})) for run in (baseline, candidate)]
        # Output destinations and source config filenames are not inference settings.
        ignored = {"output", "output_dir", "config_path", "_config_path", "_config_sha256", "project_root", "_project_root", "_root"}
        for key in sorted(set(configs[0]) | set(configs[1])):
            left, right = configs[0].get(key), configs[1].get(key)
            if left != right and key not in ignored:
                expected = key in allowed
                changes.append({"key": key, "baseline": left, "candidate": right, "allowed": expected})
                if not expected:
                    errors.append(f"unexpected config change: {key}")
        # Mandatory source-data identity evidence, independent of config paths.
        provs = [_flatten(run.get("provenance", {})) for run in (baseline, candidate)]
        identity_keys = sorted({key for prov in provs for key in prov
                                if any(term in key.lower() for term in ("manifest", "annotation", "dataset", "image_ids", "category_mapping"))})
        fingerprint_keys = [key for key in identity_keys if "sha" in key.lower() or "hash" in key.lower()]
        if not fingerprint_keys:
            errors.append("missing dataset content fingerprint")
        for key in identity_keys:
            if provs[0].get(key) != provs[1].get(key):
                errors.append(f"dataset provenance differs: {key}")
        for key in sorted({key for prov in provs for key in prov if "evaluation_protocol" in key}):
            if provs[0].get(key) != provs[1].get(key):
                errors.append(f"evaluation protocol differs: {key}")
        for key in sorted({key for prov in provs for key in prov if "weights" in key and ("sha" in key or "hash" in key)}):
            if provs[0].get(key) != provs[1].get(key):
                changes.append({"key": f"provenance.{key}", "baseline": provs[0].get(key),
                                "candidate": provs[1].get(key), "allowed": "weights" in allowed})
                if "weights" not in allowed:
                    errors.append(f"unexpected weights fingerprint change: {key}")
        scope_a, scope_b = baseline["metrics"].get("scope"), candidate["metrics"].get("scope")
        if not scope_a or not scope_b:
            errors.append("missing metric scope")
        elif scope_a != scope_b:
            errors.append("metric scopes differ")
        for key in ("confidence", "iou", "max_dets"):
            if baseline["metrics"].get("operating_point", {}).get(key) != candidate["metrics"].get("operating_point", {}).get(key):
                errors.append(f"operating-point definitions differ: {key}")
        groups_a, groups_b = _prediction_groups(baseline, ids_a), _prediction_groups(candidate, ids_b)
        values = {"map": (_number(baseline["metrics"], "coco", "map"),
                          _number(candidate["metrics"], "coco", "map"), max_map_drop),
                  "recall": (_number(baseline["metrics"], "operating_point", "recall"),
                             _number(candidate["metrics"], "operating_point", "recall"), max_recall_drop)}
    except (ValueError, KeyError, TypeError) as exc:
        errors.append(str(exc))
        values, groups_a, groups_b = {}, {}, {}
    metric_rows = [{"metric": key, "baseline": a, "candidate": b, "delta": b - a,
                    "max_drop": limit, "pass": b - a >= -limit - 1e-12}
                   for key, (a, b, limit) in values.items()]
    differences = [{"image_id": identifier, "baseline_predictions": len(groups_a.get(identifier, [])),
                    "candidate_predictions": len(groups_b.get(identifier, [])),
                    "changed": groups_a.get(identifier, []) != groups_b.get(identifier, [])}
                   for identifier in ids_a if identifier in ids_b]
    comparable = not errors
    passed = comparable and all(row["pass"] for row in metric_rows)
    return {"status": "PASS" if passed else "FAIL" if comparable else "NOT_COMPARABLE",
            "comparable": comparable, "passed": passed, "errors": errors,
            "metrics": metric_rows, "config_changes": changes,
            "image_count": len(ids_a), "changed_image_count": sum(row["changed"] for row in differences),
            "image_differences": differences,
            "baseline": baseline.get("directory"), "candidate": candidate.get("directory"),
            "interpretation": "Identical settings/weights are an evidence consistency smoke check, not a model-version comparison."
            if not changes else "Comparison of the explicitly recorded model/config changes."}


def write_comparison(result: dict, output: str | Path) -> None:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, rows, fields in (("metrics", result["metrics"], ["metric", "baseline", "candidate", "delta", "max_drop", "pass"]),
                               ("image_differences", result["image_differences"], ["image_id", "baseline_predictions", "candidate_predictions", "changed"])):
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    lines = [f"# Regression: {result['status']}", "", result["interpretation"], "",
             f"Images: {result['image_count']}; changed prediction sets: {result['changed_image_count']}.", "",
             "| Metric | Baseline | Candidate | Delta | Allowed drop | Pass |", "|---|---:|---:|---:|---:|---|"]
    lines += [f"| {r['metric']} | {r['baseline']:.6f} | {r['candidate']:.6f} | {r['delta']:+.6f} | {r['max_drop']:.6f} | {r['pass']} |" for r in result["metrics"]]
    lines += ["", "Errors:"] + [f"- {error}" for error in result["errors"]] if result["errors"] else []
    lines += ["", "Config changes:"] + [f"- {row['key']}: {row['baseline']} -> {row['candidate']} (allowed={row['allowed']})" for row in result["config_changes"]] if result["config_changes"] else []
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
