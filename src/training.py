import json
import os
import subprocess
import threading
import time
from pathlib import Path

from .dataset import build_dataset_toml, dataset_name, resolve_dataset_file
from .downloader import _spec_is_empty, resolve_base_path, resolve_component_path


RESERVED_ARGS = {
    "pretrained_model_name_or_path",
    "dataset_config",
    "output_dir",
    "output_name",
    "logging_dir",
    "mixed_precision",
    "resume",
    "sample_prompts",
}


def normalize_model_type(value):
    return str(value or "").strip().lower().replace("-", "_")


def normalize_train_type(value):
    return str(value or "").strip().lower().replace("-", "_")


def resolve_script(training_cfg, trainer_mappings):
    model_type = normalize_model_type(training_cfg.get("model_type", "sdxl"))
    train_type = normalize_train_type(training_cfg.get("train_type", "lora"))
    script = training_cfg.get("script") or ""
    if script:
        return model_type, train_type, script
    scripts = (trainer_mappings or {}).get("scripts", {}).get(model_type, {})
    if train_type not in scripts:
        available = ", ".join(sorted(scripts.keys())) or "无"
        raise ValueError(
            f"{model_type} 不支持 train_type={train_type}，可用: {available}；"
            "新模型请直接填写 training.json 的 script"
        )
    return model_type, train_type, scripts[train_type]


def _arg_key(key):
    return str(key).lstrip("-").replace("-", "_")


def _raw_args_contain(extra_args, key):
    target = _arg_key(key)
    for item in extra_args or []:
        value = str(item)
        if not value.startswith("--"):
            continue
        name = value[2:].split("=", 1)[0]
        if _arg_key(name) == target:
            return True
    return False


def _append_arg(args, key, value):
    key = str(key)
    if not key.startswith("--"):
        key = "--" + key
    if isinstance(value, bool):
        if value:
            args.append(key)
        return
    if value is None:
        return
    if isinstance(value, (list, tuple)):
        if not value:
            return
        args.append(key)
        for item in value:
            if isinstance(item, dict):
                for item_key, item_value in item.items():
                    args.append(f"{item_key}={item_value}")
            else:
                args.append(str(item))
        return
    if isinstance(value, dict):
        if not value:
            return
        args.append(key)
        for item_key, item_value in value.items():
            args.append(f"{item_key}={item_value}")
        return
    args.extend([key, str(value)])


def resolve_mixed_precision(training_cfg):
    return str(training_cfg.get("mixed_precision", "bf16") or "no")


def build_output_dir(training_cfg, outputs_root):
    output_name = str(training_cfg.get("output_name") or "").strip()
    if not output_name:
        raise ValueError("training.json 中的 output_name 不能为空")
    subdir = str(training_cfg.get("output_subdir") or "").strip()
    relative = subdir or output_name
    path = Path(relative)
    if path.is_absolute():
        return path
    return Path(outputs_root) / path


def build_training_command(
    training_cfg,
    models_cfg,
    trainer_mappings,
    paths,
    output_dir,
    dataset_toml,
    sample_prompts,
):
    model_type, train_type, script = resolve_script(training_cfg, trainer_mappings)
    install_path = Path(paths["install_path"])
    script_path = Path(script)
    if not script_path.is_absolute():
        script_path = install_path / script_path

    base_path = resolve_base_path(paths["models"], models_cfg.get("base"))
    if not base_path.exists():
        raise FileNotFoundError(f"底模不存在: {base_path}")

    user_args = training_cfg.get("args", {}) or {}
    user_keys = {_arg_key(key) for key in user_args.keys()}
    extra_args = training_cfg.get("extra_args", []) or []
    if isinstance(extra_args, str):
        extra_args = [extra_args]

    components = models_cfg.get("components", {}) or {}

    output_dir = Path(output_dir)
    output_name = str(training_cfg.get("output_name")).strip()
    mixed_precision = resolve_mixed_precision(training_cfg)

    accelerate_cfg = training_cfg.get("accelerate", {}) or {}
    num_processes = int(accelerate_cfg.get("num_processes", 1) or 1)
    num_machines = int(accelerate_cfg.get("num_machines", 1) or 1)
    num_cpu_threads = int(accelerate_cfg.get("num_cpu_threads_per_process", 1) or 1)
    dynamo_backend = str(accelerate_cfg.get("dynamo_backend", "no") or "")

    cmd = ["accelerate", "launch"]
    if num_processes > 1:
        cmd.append("--multi_gpu")
    cmd.extend(
        [
            "--num_processes",
            str(num_processes),
            "--num_machines",
            str(num_machines),
            "--mixed_precision",
            mixed_precision,
            "--num_cpu_threads_per_process",
            str(num_cpu_threads),
        ]
    )
    if dynamo_backend:
        cmd.extend(["--dynamo_backend", dynamo_backend])
    for item in accelerate_cfg.get("extra_args", []) or []:
        cmd.append(str(item))

    cmd.append(str(script_path))

    cmd.extend(["--pretrained_model_name_or_path", str(base_path)])

    for key, spec in components.items():
        if _spec_is_empty(spec):
            continue
        if _arg_key(key) in user_keys or _raw_args_contain(extra_args, key):
            continue
        path = resolve_component_path(paths["models"], spec)
        if path is None:
            continue
        if not path.exists():
            raise FileNotFoundError(f"模型组件 {key} 不存在: {path}")
        option = str(key)
        if not option.startswith("--"):
            option = "--" + option
        cmd.extend([option, str(path)])

    cmd.extend(["--dataset_config", str(dataset_toml)])
    cmd.extend(["--output_dir", str(output_dir)])
    cmd.extend(["--output_name", output_name])
    if "logging_dir" not in user_keys and not _raw_args_contain(extra_args, "logging_dir"):
        cmd.extend(["--logging_dir", str(output_dir / "logs")])
    if "mixed_precision" not in user_keys and not _raw_args_contain(extra_args, "mixed_precision"):
        cmd.extend(["--mixed_precision", mixed_precision])

    resume = training_cfg.get("resume") or ""
    if resume and "resume" not in user_keys and not _raw_args_contain(extra_args, "resume"):
        resume_path = Path(str(resume))
        if not resume_path.is_absolute():
            resume_path = output_dir / resume_path
        cmd.extend(["--resume", str(resume_path)])

    if sample_prompts and "sample_prompts" not in user_keys and not _raw_args_contain(extra_args, "sample_prompts"):
        cmd.extend(["--sample_prompts", str(sample_prompts)])

    for key, value in user_args.items():
        if _arg_key(key) in RESERVED_ARGS:
            continue
        _append_arg(cmd, key, value)

    cmd.extend([str(item) for item in extra_args])

    return {
        "command": cmd,
        "model_type": model_type,
        "train_type": train_type,
        "script": str(script_path),
        "output_dir": str(output_dir),
        "dataset_toml": str(dataset_toml),
    }


def _write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _start_committer(volume, interval, stop_event):
    if volume is None or interval <= 0:
        return None

    def loop():
        while not stop_event.wait(interval):
            try:
                volume.commit()
                print("已提交输出媒介")
            except Exception as e:
                print(f"提交输出媒介失败: {e}")

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread


def run_training(
    training_cfg,
    dataset_cfg,
    models_cfg,
    hub_cfg,
    tokens_cfg,
    trainer_cfg,
    trainer_mappings,
    paths,
    output_volume=None,
    commit_interval=300,
):
    from .hub import upload_output

    install_path = Path(paths["install_path"])
    outputs_root = Path(paths["outputs"])
    output_dir = build_output_dir(training_cfg, outputs_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_toml_cfg = training_cfg.get("dataset_config") or ""
    if dataset_toml_cfg:
        dataset_toml = Path(dataset_toml_cfg)
        if not dataset_toml.is_absolute():
            dataset_toml = Path(paths["datasets"]) / dataset_name(dataset_cfg) / dataset_toml
    else:
        dataset_toml = build_dataset_toml(dataset_cfg, paths["datasets"], output_dir / "dataset.toml")

    if not Path(dataset_toml).exists():
        raise FileNotFoundError(f"数据集配置不存在: {dataset_toml}")

    sample_prompts = resolve_dataset_file(dataset_cfg, paths["datasets"], training_cfg.get("sample_prompts"))
    if sample_prompts and not Path(sample_prompts).exists():
        raise FileNotFoundError(f"sample_prompts 不存在: {sample_prompts}")

    built = build_training_command(
        training_cfg,
        models_cfg,
        trainer_mappings,
        paths,
        output_dir,
        dataset_toml,
        sample_prompts,
    )

    if not Path(built["script"]).exists():
        raise FileNotFoundError(f"训练脚本不存在: {built['script']}")

    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    run_info = {
        "started_at": started_at,
        "model_type": built["model_type"],
        "train_type": built["train_type"],
        "script": built["script"],
        "command": built["command"],
        "dataset_config": built["dataset_toml"],
        "output_dir": built["output_dir"],
        "training": training_cfg,
        "dataset": dataset_cfg,
        "models": models_cfg,
    }
    _write_json(output_dir / "run.json", run_info)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(install_path) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HF_HOME"] = str(Path(paths["models"]) / ".cache" / "huggingface")
    env["TOKENIZERS_PARALLELISM"] = "false"
    if tokens_cfg.get("huggingface_token"):
        env["HF_TOKEN"] = str(tokens_cfg["huggingface_token"])
        env["HUGGING_FACE_HUB_TOKEN"] = str(tokens_cfg["huggingface_token"])
    if trainer_cfg.get("hf_transfer", False):
        env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    for key, value in (trainer_cfg.get("env", {}) or {}).items():
        env[str(key)] = str(value)

    print("训练命令:")
    print(" ".join(built["command"]))
    print(f"工作目录: {install_path}")

    stop_event = threading.Event()
    committer = _start_committer(output_volume, int(commit_interval or 0), stop_event)

    returncode = 1
    error = None
    try:
        process = subprocess.Popen(
            built["command"],
            cwd=str(install_path),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        if process.stdout is not None:
            for line in process.stdout:
                print(line, end="", flush=True)
        returncode = process.wait()
    except Exception as e:
        error = str(e)
        print(f"训练执行失败: {e}")
    finally:
        stop_event.set()
        if committer is not None:
            committer.join(timeout=5)
        if output_volume is not None:
            try:
                output_volume.commit()
            except Exception as e:
                print(f"提交输出媒介失败: {e}")

    finished_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    summary = {
        "started_at": started_at,
        "finished_at": finished_at,
        "returncode": returncode,
        "error": error,
        "output_dir": str(output_dir),
        "command": built["command"],
        "upload": None,
    }

    if returncode != 0:
        _write_json(output_dir / "summary.json", summary)
        raise RuntimeError(f"训练失败，返回码: {returncode}")

    upload_result = upload_output(output_dir, hub_cfg, tokens_cfg, training_cfg.get("output_name"))
    summary["upload"] = upload_result
    _write_json(output_dir / "summary.json", summary)

    if output_volume is not None:
        try:
            output_volume.commit()
        except Exception as e:
            print(f"提交输出媒介失败: {e}")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
