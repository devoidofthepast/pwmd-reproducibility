from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from su_modfjsp_ha_pc.exact_advantage_learnability import build_learning_rows_from_labeled_candidates
from su_modfjsp_ha_pc.objective_contract import read_objective_scales
from su_modfjsp_ha_pc.path_aware_selection_attention_policy import build_path_aware_selection_dataset
from su_modfjsp_ha_pc.pgnd_v4_data import (
    PROTOCOL_VERSION,
    context_name,
    sha256_file,
    validate_context_rows,
    validate_seed_role,
    write_metadata_atomic,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--level", choices=("L4", "L5"), required=True)
    parser.add_argument("--mode", choices=("raw", "realized"), required=True)
    parser.add_argument("--preference-index", type=int, choices=range(6), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--objective-scales", type=Path, required=True)
    args = parser.parse_args()
    objective_scales = read_objective_scales(args.objective_scales)
    objective_scales_sha256 = sha256_file(args.objective_scales)
    scale_source = Path(objective_scales.source)
    if not scale_source.exists() or sha256_file(scale_source) != objective_scales.source_sha256:
        raise RuntimeError("objective scale source CSV hash mismatch")
    validate_seed_role(args.seed, args.role)
    name = context_name(
        seed=args.seed, level=args.level, mode=args.mode, preference_index=args.preference_index
    )
    csv_path = args.output_dir / f"{name}.csv"
    metadata_path = args.output_dir / f"{name}.json"
    if csv_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("objective_scales_sha256") != objective_scales_sha256:
            raise RuntimeError(f"existing context uses a different objective scale: {name}")
        print(f"exists {name}", flush=True)
        return 0

    dataset = build_path_aware_selection_dataset(
        levels=(args.level,),
        modes=(args.mode,),
        size="small",
        start_seed=args.seed,
        end_seed=args.seed,
        max_preferences=6,
        max_groups_per_context=0,
        trajectory_policy="lookahead",
        label_continuation_rule="lookahead",
        label_objective_value_mode="contract",
        preference_indexes=(args.preference_index,),
        objective_scales=objective_scales,
    )
    rows = build_learning_rows_from_labeled_candidates(
        dataset.rows,
        material_threshold_mode="contract-relative",
    )
    validate_context_rows(rows, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temporary = csv_path.with_suffix(csv_path.suffix + f".tmp-{os.getpid()}")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "group_id", "seed", "regime", "candidate_key", "is_base", "advantage",
                "material_threshold", "base_value", "features",
            ),
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "group_id": row.group_id,
                    "seed": row.seed,
                    "regime": row.regime,
                    "candidate_key": row.candidate_key,
                    "is_base": row.is_base,
                    "advantage": row.advantage,
                    "material_threshold": row.material_threshold,
                    "base_value": row.base_value,
                    "features": ";".join(f"{value:.12g}" for value in row.features),
                }
            )
    temporary.replace(csv_path)
    metadata = {
        "protocol": PROTOCOL_VERSION,
        "context": name,
        "seed": args.seed,
        "role": args.role,
        "level": args.level,
        "mode": args.mode,
        "preference_index": args.preference_index,
        "rows": len(rows),
        "groups": len({row.group_id for row in rows}),
        "sha256": sha256_file(csv_path),
        "trajectory_policy": "lookahead",
        "continuation_rule": "lookahead",
        "objective_value_mode": "contract",
        "objective_names": list(objective_scales.values),
        "objective_scales_sha256": objective_scales_sha256,
        "objective_scale_source_sha256": objective_scales.source_sha256,
        "max_groups_per_context": 0,
        "material_threshold_mode": "contract-relative",
    }
    write_metadata_atomic(metadata_path, metadata)
    print(f"wrote {name} rows={metadata['rows']} groups={metadata['groups']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
