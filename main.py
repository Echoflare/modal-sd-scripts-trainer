import sys
from pathlib import Path

import modal

from src.config_loader import ConfigLoader


MODELS_ROOT = "/models"
DATASETS_ROOT = "/datasets"
OUTPUTS_ROOT = "/outputs"
DATASET_UPLOAD_ROOT = "/root/dataset_upload"


config = ConfigLoader()
app_cfg = config.app_config
trainer_cfg = config.trainer_config
models_cfg = config.models_config
dataset_cfg = config.dataset_config
files_cfg = config.files_config
tokens_cfg = config.tokens_config

install_path = trainer_cfg.get("install_path", "/root/sd-scripts")
hf_token = tokens_cfg.get("huggingface_token", "")
aria2_args = trainer_cfg.get("aria2_args", [])

Path("dataset").mkdir(parents=True, exist_ok=True)


def upload_dataset_build(upload_root, dataset_config, datasets_root):
    from src.dataset import sync_dataset

    sync_dataset(upload_root, datasets_root, dataset_config)


def download_models_build(models_config, files_config, token, aria2_args, models_root):
    from src.downloader import download_extra_files, prepare_models

    prepare_models(models_config, models_root, token=token, aria2_args=aria2_args)
    download_extra_files(files_config, models_root, token=token, aria2_args=aria2_args)


sys_python = f"{sys.version_info.major}.{sys.version_info.minor}"
env_python = app_cfg.get("python_version") or sys_python
python_version = sys_python if str(env_python).lower() == "auto" else env_python

image = modal.Image.debian_slim(
    python_version=python_version,
    force_build=app_cfg.get("rebuild_on_deploy", False),
)

apt_packages = [
    "git",
    "wget",
    "curl",
    "aria2",
    "ca-certificates",
    "build-essential",
    "pkg-config",
    "libssl-dev",
    "libgl1",
    "libglib2.0-0",
    "libsm6",
    "libxext6",
    "libxrender1",
    "libgomp1",
    "unzip",
]
for package in app_cfg.get("extra_packages", []) or []:
    if package not in apt_packages:
        apt_packages.append(package)
image = image.apt_install(*apt_packages)

base_requirements = ["huggingface_hub", "packaging"]
if trainer_cfg.get("hf_transfer", False):
    base_requirements.append("hf_transfer")
for requirement in app_cfg.get("extra_requirements", []) or []:
    if requirement not in base_requirements:
        base_requirements.append(requirement)
image = image.uv_pip_install(*base_requirements)

torch_version = str(trainer_cfg.get("torch_version") or "").strip()
torchvision_version = str(trainer_cfg.get("torchvision_version") or "").strip()
torch_index_url = str(trainer_cfg.get("torch_index_url") or "").strip()
if torch_version:
    torch_packages = [f"torch=={torch_version}"]
    if torchvision_version:
        torch_packages.append(f"torchvision=={torchvision_version}")
    if torch_index_url:
        image = image.uv_pip_install(
            *torch_packages,
            index_url=torch_index_url,
            extra_index_url="https://pypi.org/simple",
        )
    else:
        image = image.uv_pip_install(*torch_packages)

repo_url = trainer_cfg.get("repo_url", "https://github.com/kohya-ss/sd-scripts")
branch = trainer_cfg.get("branch", "master")
image = image.run_commands(f"git clone --depth 1 --branch {branch} {repo_url} {install_path}")

requirements_file = trainer_cfg.get("requirements_file", "requirements.txt")
if requirements_file:
    image = image.run_commands(
        f"cd {install_path} && pip install --no-cache-dir -r {requirements_file}"
    )

extra_requirements = trainer_cfg.get("extra_requirements", []) or []
if extra_requirements:
    image = image.uv_pip_install(*extra_requirements)

xformers_version = str(trainer_cfg.get("xformers_version") or "").strip()
if xformers_version:
    image = image.uv_pip_install(f"xformers=={xformers_version}")

deepspeed_version = str(trainer_cfg.get("deepspeed_version") or "").strip()
if deepspeed_version:
    image = image.uv_pip_install(f"deepspeed=={deepspeed_version}")

update_command = f"cd {install_path} && git pull"
if requirements_file:
    update_command += f" && pip install --no-cache-dir -r {requirements_file}"
image = image.run_commands(update_command, force_build=trainer_cfg.get("update_on_deploy", False))

image = image.add_local_python_source("src", copy=True)


vol_models = modal.Volume.from_name(
    app_cfg.get("model_volume_name", "sd-scripts-models"),
    create_if_missing=True,
)
vol_datasets = modal.Volume.from_name(
    app_cfg.get("dataset_volume_name", "sd-scripts-datasets"),
    create_if_missing=True,
)
vol_outputs = modal.Volume.from_name(
    app_cfg.get("output_volume_name", "sd-scripts-outputs"),
    create_if_missing=True,
)

image = image.add_local_dir("dataset", remote_path=DATASET_UPLOAD_ROOT, copy=True)
image = image.run_function(
    upload_dataset_build,
    args=(DATASET_UPLOAD_ROOT, dataset_cfg, DATASETS_ROOT),
    volumes={DATASETS_ROOT: vol_datasets},
    timeout=app_cfg.get("prepare_timeout", 3600),
)
model_download_env = None
if trainer_cfg.get("hf_transfer", False):
    model_download_env = {"HF_HUB_ENABLE_HF_TRANSFER": "1"}
image = image.run_function(
    download_models_build,
    args=(models_cfg, files_cfg, hf_token, aria2_args, MODELS_ROOT),
    volumes={MODELS_ROOT: vol_models},
    timeout=app_cfg.get("prepare_timeout", 3600),
    env=model_download_env,
)

for config_name in [
    "app.json",
    "trainer.json",
    "models.json",
    "dataset.json",
    "training.json",
    "files.json",
    "tokens.json",
    "hub.json",
]:
    image = image.add_local_file(
        f"config/{config_name}",
        remote_path=f"/root/config/{config_name}",
        copy=True,
    )

image = image.add_local_file(
    "mappings/trainer.json",
    remote_path="/root/mappings/trainer.json",
    copy=True,
)

image = image.add_local_dir("upload", remote_path="/upload", copy=True)

app = modal.App(app_cfg.get("app_name", "sd-scripts-trainer"), image=image)

volume_mounts = {
    MODELS_ROOT: vol_models,
    DATASETS_ROOT: vol_datasets,
    OUTPUTS_ROOT: vol_outputs,
}

function_options = {
    "name": app_cfg.get("function_name", "train"),
    "image": image,
    "volumes": volume_mounts,
}
gpu_type = app_cfg.get("gpu_type")
if gpu_type is not None:
    function_options["gpu"] = gpu_type
region = app_cfg.get("region")
if region is not None:
    function_options["region"] = region
cloud = app_cfg.get("cloud")
if cloud is not None:
    function_options["cloud"] = cloud
timeout = app_cfg.get("timeout")
if timeout is not None:
    function_options["timeout"] = timeout
max_containers = app_cfg.get("max_containers")
if max_containers is not None:
    function_options["max_containers"] = max_containers
scaledown_window = app_cfg.get("scaledown_window")
if scaledown_window is not None:
    function_options["scaledown_window"] = scaledown_window
for option in ["cpu", "memory", "ephemeral_disk"]:
    value = app_cfg.get(option)
    if value is not None:
        function_options[option] = value


@app.function(**function_options)
def train():
    from src.training import run_training

    current_config = ConfigLoader()
    return run_training(
        current_config.training_config,
        current_config.dataset_config,
        current_config.models_config,
        current_config.hub_config,
        current_config.tokens_config,
        current_config.trainer_config,
        current_config.trainer_mappings,
        {
            "models": MODELS_ROOT,
            "datasets": DATASETS_ROOT,
            "outputs": OUTPUTS_ROOT,
            "install_path": current_config.trainer_config.get("install_path", install_path),
        },
        output_volume=vol_outputs,
        commit_interval=app_cfg.get("output_commit_interval", 300),
    )


@app.local_entrypoint()
def main():
    result = train.remote()
    print(result)
