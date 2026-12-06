import sys
from pathlib import Path

import modal

from src.caption_merge import merge_caption
from src.config_loader import ConfigLoader
from src.dataset_path import resolve_dataset_path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DATASET_MOUNT = "/root/dataset_input"
MODEL_ROOT = "/tagger-models"

config = ConfigLoader()
app_cfg = config.app_config
tagger_cfg = config.tagger_config
tokens_cfg = config.tokens_config
catalog = config.tagger_models_config

app_name = tagger_cfg.get("app_name", "sd-scripts-tagger")
function_name = tagger_cfg.get("function_name", "tag_dataset")
device_mode = str(tagger_cfg.get("device", "cpu")).strip().lower()
gpu_type = str(tagger_cfg.get("gpu_type") or "").strip()
volume_name = tagger_cfg.get("model_volume_name", "sd-scripts-tagger-models")
default_model = tagger_cfg.get("model", "wd14-eva02-large")
hf_token = tokens_cfg.get("huggingface_token", "")

if device_mode not in {"cpu", "gpu"}:
    raise ValueError("config/tagger.json 的 device 必须是 cpu 或 gpu")

sys_python = f"{sys.version_info.major}.{sys.version_info.minor}"
env_python = app_cfg.get("python_version", sys_python)
python_version = sys_python if str(env_python).lower() == "auto" else env_python

Path("dataset").mkdir(parents=True, exist_ok=True)

image = modal.Image.debian_slim(python_version=python_version).apt_install(
    "git",
    "libgl1",
    "libglib2.0-0",
    "libgomp1",
    "libsm6",
    "libxext6",
)

if device_mode == "gpu":
    image = image.uv_pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        index_url="https://download.pytorch.org/whl/cu128",
        extra_index_url="https://pypi.org/simple",
    )
    image = image.uv_pip_install("onnxruntime-gpu")
else:
    image = image.uv_pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        index_url="https://download.pytorch.org/whl/cpu",
        extra_index_url="https://pypi.org/simple",
    )
    image = image.uv_pip_install("onnxruntime")

image = image.uv_pip_install(
    "transformers==4.57.6",
    "accelerate",
    "timm",
    "einops",
    "sentencepiece",
    "protobuf",
    "pillow",
    "numpy",
    "huggingface_hub",
)
image = image.add_local_python_source("src", copy=True)
image = image.add_local_file("config/tagger.json", remote_path="/root/config/tagger.json", copy=True)
image = image.add_local_file(
    "mappings/tagger_models.json",
    remote_path="/root/mappings/tagger_models.json",
    copy=True,
)
image = image.add_local_dir("dataset", remote_path=DATASET_MOUNT)

volume = modal.Volume.from_name(volume_name, create_if_missing=True)
app = modal.App(app_name, image=image)

function_options = {
    "name": function_name,
    "image": image,
    "volumes": {MODEL_ROOT: volume},
}
for option in ["region", "cloud", "cpu", "memory", "ephemeral_disk", "timeout"]:
    value = tagger_cfg.get(option)
    if value is not None:
        function_options[option] = value
if device_mode == "gpu" and gpu_type:
    function_options["gpu"] = gpu_type


@app.function(**function_options)
def tag_dataset(rel_paths, model_spec, requested_device, options, token):
    import os

    os.environ["HF_HOME"] = f"{MODEL_ROOT}/.cache/huggingface"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    import torch

    if requested_device == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("要求 GPU，但当前容器没有可用 CUDA")
    device = "cuda" if requested_device == "gpu" else "cpu"

    if not rel_paths:
        return {}

    repo_id = model_spec["repo_id"]
    slug = repo_id.replace("/", "--")
    kind = model_spec.get("kind", "wd14")

    if kind == "wd14":
        from src.tagger import WD14Tagger, tag_images

        model_dir = Path(MODEL_ROOT) / "wd14" / slug
        tagger = WD14Tagger(
            repo_id=repo_id,
            model_dir=model_dir,
            general_threshold=options["general_threshold"],
            character_threshold=options["character_threshold"],
            remove_underscore=options["remove_underscore"],
            character_first=options["character_first"],
            use_rating_tag=options["use_rating_tag"],
            undesired_tags=options["undesired_tags"],
            prefix=options["prefix"],
            suffix=options["suffix"],
            device=device,
            token=token,
        )
        result = tag_images(DATASET_MOUNT, rel_paths, tagger, batch_size=options["batch_size"])
    else:
        from src.captioner import CaptionGenerator, caption_images

        model_dir = Path(MODEL_ROOT) / "caption" / slug
        prompt = options.get("prompt") or model_spec.get("task") or model_spec.get("prompt", "")
        generator = CaptionGenerator(
            backend=model_spec.get("backend", "florence2"),
            repo_id=repo_id,
            model_dir=model_dir,
            device=device,
            prompt=prompt,
            max_new_tokens=options.get("max_new_tokens") or model_spec.get("max_new_tokens", 256),
            num_beams=model_spec.get("num_beams", 3),
            do_sample=model_spec.get("do_sample", False),
            temperature=model_spec.get("temperature", 0.6),
            top_p=model_spec.get("top_p", 0.9),
            token=token,
        )
        result = caption_images(
            DATASET_MOUNT,
            rel_paths,
            generator,
            prefix=options["prefix"],
            suffix=options["suffix"],
        )

    try:
        volume.commit()
    except Exception as e:
        print(f"提交打标模型媒介失败: {e}")
    return result


def collect_images(root, recursive=True):
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() in IMAGE_EXTENSIONS else []
    if not root.exists():
        return []

    iterator = root.rglob("*") if recursive else root.glob("*")
    images = []
    for path in iterator:
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        images.append(path)
    return sorted(images)


def print_models(models):
    print("可用模型:")
    for key, spec in models.items():
        print(f"  {key:20} [{spec.get('kind', 'wd14'):7}] {spec.get('description', '')}")



@app.local_entrypoint()
def main(
    model: str = "",
    batch_size: int = 0,
    threshold: float = 0.0,
    character_threshold: float = 0.0,
    limit: int = 0,
    existing: str = "",
    separator: str = "\n\n",
    dry_run: bool = False,
    path: str = "",
    prefix: str = "",
    suffix: str = "",
    prompt: str = "",
    max_new_tokens: int = 0,
    list_models: bool = False,
):
    cfg = ConfigLoader().tagger_config
    models = ConfigLoader().tagger_models_config
    tokens = ConfigLoader().tokens_config
    dataset_dir = Path("dataset")

    try:
        target = resolve_dataset_path(path, dataset_dir)
    except ValueError as e:
        print(e)
        return

    if list_models:
        print_models(models)
        return

    model_key = model or cfg.get("model", default_model)
    model_spec = models.get(model_key)
    if not model_spec:
        print(f"未知模型: {model_key}")
        print_models(models)
        return

    requested_device = str(cfg.get("device", "cpu")).strip().lower()
    existing_mode = str(existing or cfg.get("existing_caption", "skip")).strip().lower()
    if existing_mode not in {"append", "prepend", "overwrite", "skip"}:
        print("existing_caption 只能是 append、prepend、overwrite 或 skip。")
        return

    batch = batch_size or cfg.get("batch_size", 8)
    general = threshold or cfg.get("general_threshold", 0.35)
    character = character_threshold or cfg.get("character_threshold", 0.85)
    recursive = cfg.get("recursive", True)
    remove_underscore = cfg.get("remove_underscore", True)
    character_first = cfg.get("character_first", True)
    use_rating_tag = cfg.get("use_rating_tag", False)
    undesired_tags = cfg.get("undesired_tags", [])
    final_prefix = prefix or cfg.get("prefix", "")
    final_suffix = suffix or cfg.get("suffix", "")
    final_prompt = prompt or cfg.get("caption_prompt", "")
    final_max_new_tokens = max_new_tokens or cfg.get("max_new_tokens", 0)

    images = collect_images(target, recursive=recursive)
    todo = []
    existing_count = 0
    for path in images:
        rel_path = path.relative_to(dataset_dir)
        caption_path = dataset_dir / rel_path.with_suffix(".txt")
        if caption_path.exists():
            existing_count += 1
            if existing_mode == "skip":
                continue
        todo.append(rel_path.as_posix())

    if limit > 0:
        todo = todo[:limit]

    if not todo:
        print("没有需要打标的图片。已有同名 .txt 时按 existing_caption 处理，可用 append/prepend/overwrite 重新打标。")
        return

    options = {
        "batch_size": batch,
        "general_threshold": general,
        "character_threshold": character,
        "remove_underscore": remove_underscore,
        "character_first": character_first,
        "use_rating_tag": use_rating_tag,
        "undesired_tags": undesired_tags,
        "prefix": final_prefix,
        "suffix": final_suffix,
        "prompt": final_prompt,
        "max_new_tokens": final_max_new_tokens,
    }

    print(f"数据集: {target.resolve()}")
    print(f"模型: {model_key} ({model_spec.get('repo_id')})")
    print(f"设备: {requested_device}" + (f" / {gpu_type}" if requested_device == "gpu" else ""))
    print(f"图片数量: {len(todo)}，已有 caption: {existing_count}，处理方式: {existing_mode}")

    results = tag_dataset.remote(todo, model_spec, requested_device, options, tokens.get("huggingface_token", ""))

    if dry_run:
        print("dry-run: 不写入文件。")
        for rel_path, text in list(results.items())[:10]:
            caption_path = dataset_dir / Path(rel_path).with_suffix(".txt")
            old_text = caption_path.read_text(encoding="utf-8") if caption_path.exists() else ""
            _, status = merge_caption(old_text, text, existing_mode, separator)
            print(f"[{status}] {rel_path}: {text}")
        return

    counts = {"written": 0, "appended": 0, "prepended": 0, "overwritten": 0, "unchanged": 0, "empty": 0}
    for rel_path, text in results.items():
        caption_path = dataset_dir / Path(rel_path).with_suffix(".txt")
        old_text = caption_path.read_text(encoding="utf-8") if caption_path.exists() else ""
        new_text, status = merge_caption(old_text, text, existing_mode, separator)
        counts[status] = counts.get(status, 0) + 1
        if status in {"written", "appended", "prepended", "overwritten"}:
            caption_path.parent.mkdir(parents=True, exist_ok=True)
            caption_path.write_text(new_text, encoding="utf-8")

    failed = len(todo) - len(results)
    print(
        f"完成: 新建 {counts['written']}，追加 {counts['appended']}，前置 {counts['prepended']}，"
        f"覆盖 {counts['overwritten']}，未变更 {counts['unchanged']}，空结果 {counts['empty']}，失败 {failed}。"
    )
