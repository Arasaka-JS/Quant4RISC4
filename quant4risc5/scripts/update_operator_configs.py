#!/usr/bin/env python3
import argparse
import re
from pathlib import Path
from typing import Any

import yaml


OP_KEYS = ("QLinearOp", "QConvOp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch update per-operator quantization YAML configs by regex.")
    parser.add_argument(
        "--config-dir",
        type=Path,
        required=True,
        help="Directory containing operator YAML files, or an experiment config directory containing operators/.",
    )
    parser.add_argument("--match", action="append", default=[], help="Regex matched against operator name. May be repeated.")
    parser.add_argument("--exclude", action="append", default=[], help="Regex exclusion matched against operator name. May be repeated.")
    parser.add_argument(
        "--set",
        dest="matched_sets",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="Set dotted YAML path for matched operators. VALUE is parsed as YAML.",
    )
    parser.add_argument(
        "--unmatched-set",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="Set dotted YAML path for unmatched operators. VALUE is parsed as YAML.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned changes without writing files.")
    return parser.parse_args()


def operator_files(config_dir: Path) -> list[Path]:
    root = config_dir / "operators" if (config_dir / "operators").is_dir() else config_dir
    return sorted(path for path in root.glob("*.yaml") if path.name != "template.yaml")


def operator_key(data: dict[str, Any]) -> str | None:
    for key in OP_KEYS:
        if key in data:
            return key
    return None


def operator_config(data: dict[str, Any]) -> dict[str, Any]:
    key = operator_key(data)
    if key is None:
        return data
    return data[key]


def parse_assignment(value: str) -> tuple[list[str], Any]:
    if "=" not in value:
        raise ValueError(f"Assignment must use PATH=VALUE format: {value}")
    path, raw_value = value.split("=", 1)
    keys = [part for part in path.split(".") if part]
    if not keys:
        raise ValueError(f"Assignment path is empty: {value}")
    return keys, yaml.safe_load(raw_value)


def set_path(root: dict[str, Any], keys: list[str], value: Any) -> tuple[Any, Any]:
    current = root
    for key in keys[:-1]:
        next_value = current.get(key)
        if not isinstance(next_value, dict):
            next_value = {}
            current[key] = next_value
        current = next_value
    leaf = keys[-1]
    old_value = current.get(leaf)
    current[leaf] = value
    return old_value, value


def matches(name: str, include: list[re.Pattern], exclude: list[re.Pattern]) -> bool:
    included = True if not include else any(pattern.search(name) for pattern in include)
    excluded = any(pattern.search(name) for pattern in exclude)
    return included and not excluded


def main() -> None:
    args = parse_args()
    include = [re.compile(pattern) for pattern in args.match]
    exclude = [re.compile(pattern) for pattern in args.exclude]
    matched_sets = [parse_assignment(item) for item in args.matched_sets]
    unmatched_sets = [parse_assignment(item) for item in args.unmatched_set]

    files = operator_files(args.config_dir)
    if not files:
        raise FileNotFoundError(f"No operator YAML files found under: {args.config_dir}")

    matched_count = 0
    changed_count = 0
    for path in files:
        data = yaml.safe_load(path.read_text()) or {}
        op = operator_config(data)
        name = op.get("name", path.stem)
        is_match = matches(name, include, exclude)
        assignments = matched_sets if is_match else unmatched_sets
        if is_match:
            matched_count += 1
        if not assignments:
            continue

        changes = []
        for keys, value in assignments:
            old_value, new_value = set_path(op, keys, value)
            if old_value != new_value:
                changes.append((".".join(keys), old_value, new_value))

        if not changes:
            continue
        changed_count += 1
        print(f"{path}: name={name} matched={is_match}")
        for key_path, old_value, new_value in changes:
            print(f"  {key_path}: {old_value!r} -> {new_value!r}")
        if not args.dry_run:
            path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))

    mode = "dry-run" if args.dry_run else "updated"
    print(f"{mode}: files={len(files)} matched={matched_count} changed={changed_count}")


if __name__ == "__main__":
    main()
