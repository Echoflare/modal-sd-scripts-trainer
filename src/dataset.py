import copy
import json
import os
import posixpath
import re
import shutil
from pathlib import Path


def dataset_name(dataset_cfg):
    name = (dataset_cfg.get("name") or "default").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name) or name in (".", ".."):
        raise ValueError(f"dataset.json 中的 name 不合法: {name}")
    return name


def dataset_root(datasets_root, dataset_cfg):
    return posixpath.join(datasets_root, dataset_name(dataset_cfg))


def sync_dataset(source, datasets_root, dataset_cfg):
    source = Path(source)
    target = Path(datasets_root) / dataset_name(dataset_cfg)

    if not source.exists():
        raise FileNotFoundError(f"本地数据集目录不存在: {source}")

    if dataset_cfg.get("clear_on_deploy", True) and target.exists():
        shutil.rmtree(target)

    target.mkdir(parents=True, exist_ok=True)

    file_count = 0
    total_size = 0
    for root, dirs, files in os.walk(source):
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", ".ipynb_checkpoints"}]
        for filename in files:
            if filename in {".DS_Store", "Thumbs.db"}:
                continue
            src_file = Path(root) / filename
            rel_path = src_file.relative_to(source)
            dst_file = target / rel_path
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            file_count += 1
            total_size += src_file.stat().st_size

    print(f"数据集已上传: {source} -> {target} ({file_count} 个文件, {total_size / 1024 / 1024:.1f} MB)")
    return target


def _toml_key(key):
    key = str(key)
    if re.fullmatch(r"[A-Za-z0-9_-]+", key):
        return key
    return json.dumps(key, ensure_ascii=False)


def _toml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise ValueError(f"不支持的 TOML 值: {value}")


def _toml_table(path, table, lines):
    for key, value in table.items():
        if isinstance(value, dict) or (isinstance(value, list) and value and all(isinstance(item, dict) for item in value)):
            continue
        if value is None:
            continue
        lines.append(f"{_toml_key(key)} = {_toml_value(value)}")
    for key, value in table.items():
        if isinstance(value, dict):
            new_path = path + [str(key)]
            lines.append("")
            lines.append("[" + ".".join(_toml_key(part) for part in new_path) + "]")
            _toml_table(new_path, value, lines)
        elif isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            new_path = path + [str(key)]
            for item in value:
                lines.append("")
                lines.append("[[" + ".".join(_toml_key(part) for part in new_path) + "]]")
                _toml_table(new_path, item, lines)


def _toml_dumps(data):
    lines = []
    _toml_table([], data, lines)
    return "\n".join(lines).strip() + "\n"


def _resolve_path(value, root):
    if not value:
        return value
    path = str(value)
    if os.path.isabs(path):
        return path
    if path == ".":
        return root
    return posixpath.join(root, path)


def build_dataset_toml(dataset_cfg, datasets_root, output_path):
    name = dataset_name(dataset_cfg)
    root = posixpath.join(datasets_root, name)
    config = copy.deepcopy(dataset_cfg.get("config", {}))

    for dataset in config.get("datasets", []):
        for subset in dataset.get("subsets", []):
            if "image_dir" in subset:
                subset["image_dir"] = _resolve_path(subset["image_dir"], root)
            if "metadata_file" in subset:
                subset["metadata_file"] = _resolve_path(subset["metadata_file"], root)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_toml_dumps(config), encoding="utf-8")
    print(f"数据集配置: {output_path}")
    return output_path


def resolve_dataset_file(dataset_cfg, datasets_root, value):
    if not value:
        return None
    path = str(value)
    if os.path.isabs(path):
        return path
    return posixpath.join(dataset_root(datasets_root, dataset_cfg), path)
