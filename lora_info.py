import argparse
import json
from pathlib import Path


def parse_json_value(value):
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"none", "null"}:
        return None
    try:
        return json.loads(text)
    except Exception:
        return text


def find_dim(handle, keys):
    for key in keys:
        if key.endswith("lora_down.weight"):
            shape = handle.get_slice(key).get_shape()
            if shape:
                return int(shape[0])
    return None


def as_number(value):
    value = float(value)
    return int(value) if value.is_integer() else value


def find_alpha(handle, keys):
    values = []
    for key in keys:
        if key.endswith(".alpha"):
            try:
                value = float(handle.get_tensor(key).item())
            except Exception:
                continue
            if value not in values:
                values.append(value)
    return values


def guess_module(keys):
    joined = "\n".join(keys)
    if "lokr_" in joined:
        return "networks.lokr"
    if "hada_" in joined:
        return "networks.loha"
    if "oft_" in joined:
        return "networks.oft_v2"
    if "boft_" in joined:
        return "networks.boft"
    if "lora_down" in joined or "lora_up" in joined:
        return "networks.lora"
    return ""


def read_safetensors(path, all_metadata=False):
    try:
        from safetensors import safe_open
    except ImportError:
        print("缺少 safetensors，请先执行: pip install safetensors")
        return 1

    path = Path(path)
    if not path.exists():
        print(f"文件不存在: {path}")
        return 1
    if path.suffix.lower() != ".safetensors":
        print("目前只支持 .safetensors 文件。")
        return 1

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        keys = list(handle.keys())
        dim = metadata.get("ss_network_dim")
        try:
            dim = int(dim) if dim is not None else None
        except Exception:
            dim = None
        if dim is None:
            dim = find_dim(handle, keys)

        alpha_values = find_alpha(handle, keys)
        alpha = None
        if metadata.get("ss_network_alpha") is not None:
            try:
                alpha = float(metadata["ss_network_alpha"])
            except Exception:
                alpha = None
        if alpha is None and alpha_values:
            alpha = alpha_values[0]

        module_from_metadata = bool(str(metadata.get("ss_network_module") or "").strip())
        module = str(metadata.get("ss_network_module") or "").strip()
        if not module:
            module = guess_module(keys)

        network_args = parse_json_value(metadata.get("ss_network_args"))
        base_model = (
            metadata.get("ss_base_model_version")
            or metadata.get("ss_sd_model_name")
            or metadata.get("modelspec.architecture")
            or ""
        )
        trigger = metadata.get("modelspec.trigger_phrase") or metadata.get("modelspec.trigger_words") or ""

    alpha = as_number(alpha) if alpha is not None else None

    print(f"文件: {path}")
    print(f"元数据: {'有' if metadata else '无'}")
    module_label = module or "未找到"
    if module and not module_from_metadata:
        module_label += "（推测）"
    print(f"network_module: {module_label}")
    print(f"network_dim: {dim if dim is not None else '未找到'}")
    print(f"network_alpha: {alpha if alpha is not None else '未找到'}")
    print(f"network_args: {json.dumps(network_args, ensure_ascii=False) if network_args else '无'}")
    print(f"base_model: {base_model or '未找到'}")
    print(f"trigger_phrase: {trigger or '未找到'}")

    if all_metadata:
        print("\n全部元数据:")
        for key in sorted(metadata):
            print(f"{key}: {metadata[key]}")

    suggested = {}
    if module:
        suggested["network_module"] = module
    if dim is not None:
        suggested["network_dim"] = dim
    if alpha is not None:
        suggested["network_alpha"] = alpha
    if isinstance(network_args, dict):
        suggested["network_args"] = [f"{k}={v}" for k, v in network_args.items()]
    elif isinstance(network_args, list):
        suggested["network_args"] = network_args
    suggested["network_weights"] = f"/upload/{path.name}"

    print("\n建议 args:")
    print(json.dumps({"args": suggested}, ensure_ascii=False, indent=2))
    if not metadata:
        print("\n注意: 文件没有元数据，network_module / network_args 可能不准确。")
    if alpha is None:
        print("注意: 没有找到 alpha，续训前请向作者确认原值。")
    if not module_from_metadata:
        print("注意: network_module 不是从元数据读取的，请根据原训练脚本确认。")
    if not base_model:
        print("注意: 没有找到底模信息，续训前请确认底模架构。")
    return 0


def main():
    parser = argparse.ArgumentParser(description="读取 LoRA 的 network 参数")
    parser.add_argument("path", help="LoRA .safetensors 文件")
    parser.add_argument("--all-metadata", action="store_true", help="输出全部元数据")
    args = parser.parse_args()
    return read_safetensors(args.path, all_metadata=args.all_metadata)


if __name__ == "__main__":
    raise SystemExit(main())
