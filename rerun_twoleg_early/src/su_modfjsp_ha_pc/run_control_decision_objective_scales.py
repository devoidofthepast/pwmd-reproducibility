from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np

from su_modfjsp_ha_pc.generator import generate_instance
from su_modfjsp_ha_pc.neural_operation_rollout import decode_rule_operation_rollout
from su_modfjsp_ha_pc.objective_contract import (
    OBJECTIVE_NAMES,
    ObjectiveScales,
    evaluate_objective_contract,
    write_objective_scales,
)
from su_modfjsp_ha_pc.offline_logs import write_csv
from su_modfjsp_ha_pc.path_conflict_neural_dataset import (
    _explicit_preference_id,
    _explicit_teacher_preferences,
)
from su_modfjsp_ha_pc.pgnd_v4_data import LEVELS, MODES, PREFERENCE_INDEXES, sha256_file
from su_modfjsp_ha_pc.structural import realize_structural_events


SCALE_QUANTILE = 0.95
SCALE_QUANTILE_METHOD = "linear"
FROZEN_SAMPLE_COUNT = 480
DEFAULT_OUTPUT_DIR = Path(
    r"D:\codex_experiments\Playground\output\control_decision_objective_contract_20260714\scales_train_100_119"
)


def expected_scale_contexts(seeds: Iterable[int]) -> tuple[tuple[int, str, str, int], ...]:
    return tuple(
        (int(seed), level, mode, preference_index)
        for seed in seeds
        for level in LEVELS
        for mode in MODES
        for preference_index in PREFERENCE_INDEXES
    )


def build_scale_source_rows(seeds: Iterable[int]) -> tuple[dict[str, object], ...]:
    rows: list[dict[str, object]] = []
    for seed, level, mode, preference_index in expected_scale_contexts(seeds):
        raw_instance = generate_instance(level, "small", seed)
        instance = (
            realize_structural_events(raw_instance).instance
            if mode == "realized"
            else raw_instance
        )
        preferences = _explicit_teacher_preferences(len(instance.objectives), max_preferences=6)
        if len(preferences) != 6:
            raise RuntimeError(f"expected six preferences, got {len(preferences)}")
        preference = preferences[preference_index]
        preference_id = _explicit_preference_id(preference_index, preference)
        schedule = decode_rule_operation_rollout(
            instance=instance,
            preference=preference,
            rule="lookahead",
            random_seed=seed,
        )
        evaluation = evaluate_objective_contract(instance, schedule)
        if evaluation.hard_audit["feasible"] != 1.0:
            raise RuntimeError(
                f"infeasible OSL scale schedule: seed={seed}, level={level}, "
                f"mode={mode}, preference_index={preference_index}"
            )
        row: dict[str, object] = {
            "context_id": f"seed{seed:03d}_{level}_{mode}_pref{preference_index:02d}",
            "seed": seed,
            "level": level,
            "mode": mode,
            "preference_index": preference_index,
            "preference_id": preference_id,
            "preference": ";".join(f"{weight:.10g}" for weight in preference),
        }
        row.update(evaluation.raw)
        row.update(evaluation.soft_components)
        row.update(evaluation.hard_audit)
        rows.append(row)
    return tuple(rows)


def quantile_scales(rows: Iterable[dict[str, object]]) -> dict[str, float]:
    materialized = tuple(rows)
    if not materialized:
        raise ValueError("scale source rows must not be empty")
    scales = {
        name: float(
            np.quantile(
                np.asarray([float(row[name]) for row in materialized], dtype=np.float64),
                SCALE_QUANTILE,
                method=SCALE_QUANTILE_METHOD,
            )
        )
        for name in OBJECTIVE_NAMES
    }
    if any(not math.isfinite(value) or value <= 1.0e-12 for value in scales.values()):
        raise ValueError(f"all computed scales must be positive finite values: {scales}")
    return scales


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the train-only objective scales for the Control and Decision manuscript."
    )
    parser.add_argument("--start-seed", type=int, default=100)
    parser.add_argument("--end-seed", type=int, default=119)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--allow-diagnostic-count", action="store_true")
    args = parser.parse_args()

    if args.end_seed < args.start_seed:
        raise ValueError("end seed must not be smaller than start seed")
    seeds = tuple(range(args.start_seed, args.end_seed + 1))
    contexts = expected_scale_contexts(seeds)
    if len(contexts) != FROZEN_SAMPLE_COUNT and not args.allow_diagnostic_count:
        raise ValueError(
            f"frozen scale build requires exactly {FROZEN_SAMPLE_COUNT} contexts; "
            "use --allow-diagnostic-count only for a smoke diagnostic"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.output_dir / "scale_source_rows.csv"
    scales_path = args.output_dir / (
        "objective_scales.json"
        if len(contexts) == FROZEN_SAMPLE_COUNT
        else "diagnostic_objective_scales.json"
    )
    manifest_path = args.output_dir / "scale_build_manifest.json"
    for path in (rows_path, scales_path, manifest_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing scale artifact: {path}")

    rows = build_scale_source_rows(seeds)
    if len(rows) != len(contexts) or len({str(row["context_id"]) for row in rows}) != len(contexts):
        raise RuntimeError("scale source coverage is incomplete or duplicated")
    write_csv(rows_path, rows)
    source_sha256 = sha256_file(rows_path)
    values = quantile_scales(rows)

    if len(rows) == FROZEN_SAMPLE_COUNT:
        write_objective_scales(
            scales_path,
            ObjectiveScales(
                values=values,
                quantile=SCALE_QUANTILE,
                quantile_method=SCALE_QUANTILE_METHOD,
                sample_count=len(rows),
                source=str(rows_path.resolve()),
                source_sha256=source_sha256,
            ),
        )
    else:
        _write_json_atomic(
            scales_path,
            {
                "diagnostic_only": True,
                "objective_names": list(OBJECTIVE_NAMES),
                "values": values,
                "quantile": SCALE_QUANTILE,
                "quantile_method": SCALE_QUANTILE_METHOD,
                "sample_count": len(rows),
                "source": str(rows_path.resolve()),
                "source_sha256": source_sha256,
            },
        )

    _write_json_atomic(
        manifest_path,
        {
            "protocol": "control-decision-objective-contract-v1",
            "diagnostic_only": len(rows) != FROZEN_SAMPLE_COUNT,
            "seeds": list(seeds),
            "levels": list(LEVELS),
            "modes": list(MODES),
            "preference_indexes": list(PREFERENCE_INDEXES),
            "sample_count": len(rows),
            "objective_names": list(OBJECTIVE_NAMES),
            "quantile": SCALE_QUANTILE,
            "quantile_method": SCALE_QUANTILE_METHOD,
            "source_csv": str(rows_path.resolve()),
            "source_sha256": source_sha256,
            "scale_json": str(scales_path.resolve()),
        },
    )
    print(json.dumps({"rows": len(rows), "scales": values, "output": str(args.output_dir)}, indent=2))
    return 0


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
