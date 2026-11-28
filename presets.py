import argparse
import json
import shutil
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "config"

SDXL_ARGS = {
    "network_module": "networks.lora",
    "network_dim": 32,
    "network_alpha": 16,
    "learning_rate": 1e-4,
    "unet_lr": 1e-4,
    "text_encoder_lr": 1e-5,
    "optimizer_type": "AdamW8bit",
    "lr_scheduler": "constant",
    "lr_warmup_steps": 0,
    "max_train_epochs": 10,
    "save_every_n_epochs": 1,
    "save_model_as": "safetensors",
    "seed": 42,
    "sdpa": True,
    "gradient_checkpointing": True,
    "cache_latents": True,
    "cache_text_encoder_outputs": True,
    "network_train_unet_only": True,
    "max_data_loader_n_workers": 4,
    "persistent_data_loader_workers": True,
}

SD15_ARGS = {
    "network_module": "networks.lora",
    "network_dim": 32,
    "network_alpha": 16,
    "learning_rate": 1e-4,
    "unet_lr": 1e-4,
    "text_encoder_lr": 1e-5,
    "optimizer_type": "AdamW8bit",
    "lr_scheduler": "constant",
    "lr_warmup_steps": 0,
    "max_train_epochs": 10,
    "save_every_n_epochs": 1,
    "save_model_as": "safetensors",
    "seed": 42,
    "sdpa": True,
    "gradient_checkpointing": True,
    "cache_latents": True,
    "cache_text_encoder_outputs": True,
    "network_train_unet_only": True,
    "max_data_loader_n_workers": 4,
    "persistent_data_loader_workers": True,
    "clip_skip": 2,
}

ANIMA_ARGS = {
    "network_module": "networks.lora_anima",
    "network_dim": 8,
    "network_alpha": 1,
    "learning_rate": 1e-4,
    "optimizer_type": "AdamW8bit",
    "lr_scheduler": "constant",
    "lr_warmup_steps": 0,
    "max_train_epochs": 10,
    "save_every_n_epochs": 1,
    "save_model_as": "safetensors",
    "seed": 42,
    "gradient_checkpointing": True,
    "cache_latents": True,
    "cache_text_encoder_outputs": True,
    "network_train_unet_only": True,
    "timestep_sampling": "sigmoid",
    "discrete_flow_shift": 1.0,
    "vae_chunk_size": 64,
    "vae_disable_cache": True,
    "qwen3_max_token_length": 512,
    "t5_max_token_length": 512,
    "max_data_loader_n_workers": 4,
    "persistent_data_loader_workers": True,
}

PRESETS = {
    "illustrious": {
        "title": "Illustrious XL v2.0",
        "family": "SDXL",
        "description": "二次元 SDXL 基座，1024 分辨率，标签与自然语言提示词混合。",
        "dataset_hint": "推荐 dataset resolution = 1024，enable_bucket = true。",
        "output_name": "illustrious_lora",
        "model_type": "sdxl",
        "train_type": "lora",
        "base": {
            "url": "https://huggingface.co/Jommarn/Illustrious-XL-v2.0/resolve/main/Illustrious-XL-v2.0.safetensors",
            "name": "Illustrious-XL-v2.0.safetensors",
        },
        "components": {},
        "args": {**SDXL_ARGS},
    },
    "noobai": {
        "title": "NoobAI XL v1.1",
        "family": "SDXL",
        "description": "二次元 SDXL，Danbooru 标签训练，1024 分辨率。",
        "dataset_hint": "推荐 dataset resolution = 1024，enable_bucket = true。",
        "output_name": "noobai_lora",
        "model_type": "sdxl",
        "train_type": "lora",
        "base": {
            "url": "https://huggingface.co/Laxhar/noobai-XL-1.1/resolve/main/NoobAI-XL-v1.1.safetensors",
            "name": "NoobAI-XL-v1.1.safetensors",
        },
        "components": {},
        "args": {**SDXL_ARGS},
    },
    "noobai_vpred": {
        "title": "NoobAI XL V-Pred v1.0",
        "family": "SDXL v-prediction",
        "description": "NoobAI 的 v-prediction 版本，预设已加入 v_parameterization。",
        "dataset_hint": "推荐 dataset resolution = 1024；不要添加 noise_offset 或 zero_terminal_snr。",
        "output_name": "noobai_vpred_lora",
        "model_type": "sdxl",
        "train_type": "lora",
        "base": {
            "url": "https://huggingface.co/Laxhar/noobai-XL-Vpred-1.0/resolve/main/NoobAI-XL-Vpred-v1.0.safetensors",
            "name": "NoobAI-XL-Vpred-v1.0.safetensors",
        },
        "components": {},
        "args": {**SDXL_ARGS, "v_parameterization": True},
    },
    "anima": {
        "title": "Anima Base v1.0",
        "family": "Anima",
        "description": "Anima DiT + Qwen3-0.6B 文本编码器 + Qwen-Image VAE，1024 分辨率。",
        "dataset_hint": "推荐 dataset resolution = 1024；自然语言与长标签都可以。",
        "output_name": "anima_lora",
        "model_type": "anima",
        "train_type": "lora",
        "base": {
            "url": "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors",
            "name": "anima-base-v1.0.safetensors",
        },
        "components": {
            "qwen3": {
                "url": "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors",
                "name": "qwen_3_06b_base.safetensors",
            },
            "vae": {
                "url": "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors",
                "name": "qwen_image_vae.safetensors",
            },
        },
        "args": {**ANIMA_ARGS},
    },
    "animagine": {
        "title": "Animagine XL 4.0",
        "family": "SDXL",
        "description": "CagliostroLab 的二次元 SDXL 模型，1024 分辨率。",
        "dataset_hint": "推荐 dataset resolution = 1024，enable_bucket = true。",
        "output_name": "animagine_lora",
        "model_type": "sdxl",
        "train_type": "lora",
        "base": {
            "url": "https://huggingface.co/cagliostrolab/animagine-xl-4.0/resolve/main/animagine-xl-4.0.safetensors",
            "name": "animagine-xl-4.0.safetensors",
        },
        "components": {},
        "args": {**SDXL_ARGS},
    },
    "pony": {
        "title": "Pony Diffusion V6 XL",
        "family": "SDXL",
        "description": "Pony V6 XL，二次元与风格化混合，预设已加入 clip_skip=2。",
        "dataset_hint": "推荐 dataset resolution = 1024；保留 clip_skip = 2。",
        "output_name": "pony_lora",
        "model_type": "sdxl",
        "train_type": "lora",
        "base": {
            "url": "https://huggingface.co/LyliaEngine/Pony_Diffusion_V6_XL/resolve/main/ponyDiffusionV6XL_v6StartWithThisOne.safetensors",
            "name": "ponyDiffusionV6XL_v6StartWithThisOne.safetensors",
        },
        "components": {},
        "args": {**SDXL_ARGS, "clip_skip": 2},
    },
    "aam": {
        "title": "AAM XL Anime Mix",
        "family": "SDXL",
        "description": "Lykon 的二次元 SDXL 混合模型，1024 分辨率。",
        "dataset_hint": "推荐 dataset resolution = 1024，enable_bucket = true。",
        "output_name": "aam_lora",
        "model_type": "sdxl",
        "train_type": "lora",
        "base": {
            "url": "https://huggingface.co/Lykon/AAM_XL_AnimeMix/resolve/main/AAM_XL_Anime_Mix.safetensors",
            "name": "AAM_XL_Anime_Mix.safetensors",
        },
        "components": {},
        "args": {**SDXL_ARGS},
    },
    "wai_illustrious": {
        "title": "WAI-NSFW-Illustrious XL v14",
        "family": "SDXL",
        "description": "基于 Illustrious 的二次元混合模型，NSFW，1024 分辨率。",
        "dataset_hint": "推荐 dataset resolution = 1024；模型许可与内容限制由原仓库决定。",
        "output_name": "wai_illustrious_lora",
        "model_type": "sdxl",
        "train_type": "lora",
        "base": {
            "url": "https://huggingface.co/TheReprinter/WAI-NSFW-illustrious-SDXL/resolve/main/waiNSFWIllustrious_v14.safetensors",
            "name": "waiNSFWIllustrious_v14.safetensors",
        },
        "components": {},
        "args": {**SDXL_ARGS},
    },
    "meinamix": {
        "title": "MeinaMix V10",
        "family": "SD1.5",
        "description": "经典 SD1.5 二次元混合模型，512/768 分辨率，预设已加入 clip_skip=2。",
        "dataset_hint": "推荐 dataset resolution = 512，enable_bucket = true，max_bucket_reso 不超过 1024。",
        "output_name": "meinamix_lora",
        "model_type": "sd15",
        "train_type": "lora",
        "base": {
            "url": "https://huggingface.co/Meina/MeinaMix/resolve/main/Meina%20V10%20-%20baked%20VAE.safetensors",
            "name": "MeinaV10.safetensors",
        },
        "components": {},
        "args": {**SD15_ARGS},
    },
}

PRESET_KEYS = list(PRESETS.keys())


def load_json(path):
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"读取失败: {path}: {e}")
        return {}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    temp_path.replace(path)


def build_models(preset):
    return {
        "base": deepcopy(preset["base"]),
        "components": deepcopy(preset.get("components", {})),
    }


def build_training(preset, current):
    current = current or {}
    accelerate = current.get("accelerate") or {
        "num_processes": 1,
        "num_machines": 1,
        "num_cpu_threads_per_process": 1,
        "dynamo_backend": "no",
        "extra_args": [],
    }
    return {
        "model_type": preset["model_type"],
        "train_type": preset["train_type"],
        "script": "",
        "output_name": preset["output_name"],
        "output_subdir": "",
        "dataset_config": current.get("dataset_config", ""),
        "sample_prompts": current.get("sample_prompts", ""),
        "mixed_precision": "bf16",
        "resume": "",
        "accelerate": deepcopy(accelerate),
        "args": deepcopy(preset["args"]),
        "extra_args": [],
    }


def print_warning():
    print("!" * 78)
    print("警告: 运行本脚本会覆盖 config/models.json 和 config/training.json。")
    print("      training.json 中的 args、模型类型、输出名会被整体替换，慎用。")
    print("      覆盖前会把原文件备份到 config/backups/<时间戳>/。")
    print("      config/dataset.json、config/app.json、config/tokens.json、config/hub.json 不会被修改。")
    print("!" * 78)


def list_presets():
    print("")
    print("可用预设:")
    print("-" * 78)
    for key in PRESET_KEYS:
        preset = PRESETS[key]
        print(f"{key:18} {preset['title']:30} {preset['family']}")
        print(f"{'':18} {preset['description']}")
    print("-" * 78)


def choose_preset():
    if not sys.stdin.isatty():
        print("非交互环境，请使用 --preset 指定预设。")
        return None

    list_presets()
    print("")
    key = input("输入预设名称，输入 q 退出: ").strip()
    if key.lower() in {"q", "quit", "exit"}:
        return None
    if key not in PRESETS:
        print(f"未知预设: {key}")
        return None
    return key


def confirm(preset_key):
    preset = PRESETS[preset_key]
    print("")
    print(f"已选择: {preset['title']} ({preset_key})")
    print(f"模型: {preset['description']}")
    print(f"数据集提示: {preset['dataset_hint']}")
    print("")
    answer = input('确认覆盖配置请输入 "yes"，其他任意输入取消: ').strip()
    return answer.lower() == "yes"


def describe_changes(config_dir, preset, new_models, new_training):
    old_models = load_json(config_dir / "models.json")
    old_training = load_json(config_dir / "training.json")
    old_base = (old_models.get("base") or {}).get("name", "无")
    new_base = new_models["base"].get("name", "无")
    print("")
    print("即将覆盖:")
    print(f"  models.json   base: {old_base} -> {new_base}")
    print(
        "  training.json "
        f"model_type: {old_training.get('model_type', '无')} -> {new_training['model_type']}, "
        f"train_type: {old_training.get('train_type', '无')} -> {new_training['train_type']}"
    )
    print(
        f"                output_name: {old_training.get('output_name', '无')} -> "
        f"{new_training['output_name']}"
    )
    print(f"                args: {len(old_training.get('args', {}))} 项 -> {len(new_training['args'])} 项")
    print("将保留: dataset_config、sample_prompts、accelerate")
    print("将清空: resume、extra_args、output_subdir")


def backup_config(config_dir):
    backups_root = config_dir / "backups"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_dir = backups_root / stamp
    suffix = 1
    while backup_dir.exists():
        backup_dir = backups_root / f"{stamp}-{suffix}"
        suffix += 1
    copied = []
    for name in ("models.json", "training.json"):
        source = config_dir / name
        if source.exists():
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, backup_dir / name)
            copied.append(name)
    if copied:
        print(f"已备份: {backup_dir}")
        return backup_dir
    print("没有找到需要备份的配置文件，跳过备份。")
    return None


def apply_preset(config_dir, preset_key, assume_yes, dry_run, no_backup):
    preset = PRESETS[preset_key]
    models = build_models(preset)
    training = build_training(preset, load_json(config_dir / "training.json"))

    describe_changes(config_dir, preset, models, training)

    if dry_run:
        print("")
        print("dry-run: 未写入任何文件。")
        return 0

    if not assume_yes:
        if not sys.stdin.isatty():
            print("非交互环境，请加 --yes 确认。")
            return 1
        if not confirm(preset_key):
            print("已取消。")
            return 1

    backup_dir = None
    if not no_backup:
        try:
            backup_dir = backup_config(config_dir)
        except Exception as e:
            print(f"备份失败，已中止: {e}")
            return 1

    try:
        write_json(config_dir / "models.json", models)
        write_json(config_dir / "training.json", training)
    except Exception as e:
        print(f"写入失败: {e}")
        if backup_dir is not None:
            for name in ("models.json", "training.json"):
                source = backup_dir / name
                if source.exists():
                    shutil.copy2(source, config_dir / name)
            print("已尝试从备份恢复。")
        return 1

    print("")
    print(f"完成: {preset['title']}")
    print(f"数据集提示: {preset['dataset_hint']}")
    print("下一步: 检查 config/models.json、config/training.json 和 dataset.json，然后运行 modal run main.py。")
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description="为 sd-scripts Trainer 应用常见二次元模型预设")
    parser.add_argument("--preset", choices=PRESET_KEYS, help="要应用的预设名称")
    parser.add_argument("--list", action="store_true", help="列出预设，不写入文件")
    parser.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR), help="配置目录")
    parser.add_argument("--yes", "-y", action="store_true", help="跳过交互确认")
    parser.add_argument("--dry-run", action="store_true", help="只显示变更，不写入")
    parser.add_argument("--no-backup", action="store_true", help="不备份原配置")
    return parser.parse_args()


def main():
    args = parse_args()
    print_warning()

    if args.list:
        list_presets()
        print("")
        print("仅列出预设，未写入任何文件。")
        return 0

    preset_key = args.preset or choose_preset()
    if not preset_key:
        print("未选择预设，退出。")
        return 1

    return apply_preset(
        Path(args.config_dir),
        preset_key,
        assume_yes=args.yes,
        dry_run=args.dry_run,
        no_backup=args.no_backup,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("")
        print("已中断。")
        raise SystemExit(130)
