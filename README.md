# Modal: sd-scripts Trainer

[中文](./README.md) | [English](./README_EN.md)

这是一个在 [Modal](https://modal.com) 平台上运行 [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) 的训练项目。

## 前置要求

1.  **注册 [Modal](https://modal.com) 账号**
2.  **安装 Python 3.10+**
3.  **安装 Modal 客户端**：
    ```bash
    pip install modal
    ```
4.  **配置 Modal 账户**：
    ```bash
    python3 -m modal setup
    ```

## 目录结构

```text
config/        配置文件
mappings/      用户可编辑的映射列表
upload/        部署时上传的额外文件
dataset/       本地数据集，部署时整体上传
src/           训练、下载、打标等实现
main.py        Modal 训练应用
trigger.py     启动已部署的训练函数
tagger.py      Modal 打标应用
tensorboard_app.py TensorBoard Web 应用
caption_text.py 批量追加/前置/覆盖 caption
caption_replace.py 批量替换 caption 字段
caption_search.py 搜索 caption 字段
lora_info.py   读取 LoRA 参数
resizer.py     本地批量缩放
presets.py     常见二次元模型快捷预设
```

## 配置说明

项目所有的配置项位于 `config/` 目录下。在部署前，请根据您的需求修改以下文件：

### 1. `app.json` (应用资源)

控制 Modal 应用、媒介、GPU 和超时等。

```json5
{
  "app_name": "sd-scripts-trainer", // Modal 应用名
  "function_name": "train", // 训练函数名
  "model_volume_name": "sd-scripts-models", // 模型媒介命名
  "dataset_volume_name": "sd-scripts-datasets", // 数据集媒介命名
  "output_volume_name": "sd-scripts-outputs", // 输出媒介命名
  "python_version": "3.12", // 镜像 Python 版本 (设为 "auto" 可对齐本地 Python 版本)
  "rebuild_on_deploy": false, // 是否在每次部署时强制重建基础镜像
  "gpu_type": "A100", // GPU 类型: T4、L4、A10、A100、A100-80GB、H100、... (查看 https://modal.com/docs/guide/gpu 的 Specifying GPU type 条目)
  "region": null, // 容器运行区域，null 使用 Modal 默认
  "cloud": null, // 云厂商: aws、gcp、oci、auto；null 使用 Modal 默认
  "cpu": null, // CPU 核数；null 使用 Modal 默认
  "memory": null, // 内存 MB；null 使用 Modal 默认
  "ephemeral_disk": null, // 临时磁盘 MiB；null 使用 Modal 默认
  "timeout": 86400, // 单次训练超时时间，单位秒
  "prepare_timeout": 3600, // 数据上传和模型下载的超时时间，单位秒
  "max_containers": 1, // 最大并发容器数
  "scaledown_window": 2, // 训练结束后的空闲缩容时间，最低 2 秒
  "output_commit_interval": 300, // 输出媒介自动提交间隔，单位秒，0 为关闭
  "extra_packages": [], // 额外安装的 Debian 软件包
  "extra_requirements": [] // 额外安装的 Pypi 依赖 (全局环境)
}
```

### 2. `trainer.json` (sd-scripts 环境)

控制仓库、PyTorch、依赖和下载工具。

```json5
{
  "repo_url": "https://github.com/kohya-ss/sd-scripts", // sd-scripts 仓库地址
  "branch": "main", // 仓库分支或标签，例如 v0.13.1
  "install_path": "/root/sd-scripts", // 仓库安装路径
  "update_on_deploy": false, // 是否在部署时 git pull 并重新安装依赖
  "torch_version": "2.8.0", // PyTorch 版本，留空则不安装
  "torchvision_version": "0.23.0", // torchvision 版本，留空则不安装
  "torch_index_url": "https://download.pytorch.org/whl/cu128", // PyTorch 轮子索引，留空则使用默认 PyPI
  "requirements_file": "requirements.txt", // sd-scripts 依赖文件，留空则跳过
  "extra_requirements": [], // 额外 Pypi 依赖
  "xformers_version": "", // xformers 版本，留空则不安装
  "deepspeed_version": "", // DeepSpeed 版本，留空则不安装
  "hf_transfer": false, // 是否启用 hf_transfer 加速 HuggingFace 下载
  "aria2_args": [ // aria2c 下载参数
    "--console-log-level=error",
    "-c",
    "-x",
    "16",
    "-s",
    "16",
    "-k",
    "1M"
  ],
  "env": { // 训练进程环境变量
    "PYTHONUNBUFFERED": "1"
  }
}
```

### 3. `models.json` (模型文件)

配置底模和训练所需的模型组件。所有文件都会存储到云端媒介。

```json5
{
  "base": { // 底模，必填
    "url": "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0_0.9vae.safetensors", // 公有下载地址
    "name": "sd_xl_base_1.0_0.9vae.safetensors" // 保存文件名，同名文件存在时直接复用
  },
  "components": {
    "vae": { "url": "", "name": "" },
    "clip_l": { "url": "", "name": "" },
    "clip_g": { "url": "", "name": "" },
    "t5xxl": { "url": "", "name": "" },
    "ae": { "url": "", "name": "" },
    "gemma2": { "url": "", "name": "" },
    "text_encoder": { "url": "", "name": "" },
    "byt5": { "url": "", "name": "" },
    "qwen3": { "url": "", "name": "" },
    "llm_adapter_path": { "url": "", "name": "" },
    "t5_tokenizer_path": { "url": "", "name": "" },
    "tokenizer_cache_dir": { "url": "", "name": "" }
  }
}
```

需要重新下载时，请删除媒介中的对应文件，或修改 `name`。

私有文件使用 HuggingFace 仓库配置：

```json5
{
  "base": {
    "repo": "User/Repository", // 仓库名
    "path": "model.safetensors", // 仓库内文件路径
    "repo_type": "model", // model、dataset
    "name": "model.safetensors" // 保存文件名，可省略
  }
}
```

组件也可以直接填写媒介内的路径：

```json5
{
  "components": {
    "qwen3": "components/Qwen3-0.6B", // 相对于 /models 的目录
    "tokenizer_cache_dir": "/models/components/tokenizer"
  }
}
```

`components` 的可用键：

| 键 | 对应参数 | 说明 |
| --- | --- | --- |
| `vae` | `--vae` | SDXL、SD3、HunyuanImage、Anima、MOSS-Image 等 |
| `clip_l` | `--clip_l` | SD3、FLUX.1 |
| `clip_g` | `--clip_g` | SD3 |
| `t5xxl` | `--t5xxl` | SD3、FLUX.1、Chroma |
| `ae` | `--ae` | FLUX.1、Chroma、Lumina Image 2.0 |
| `gemma2` | `--gemma2` | Lumina Image 2.0 |
| `text_encoder` | `--text_encoder` | HunyuanImage-2.1、MOSS-Image |
| `byt5` | `--byt5` | HunyuanImage-2.1 |
| `qwen3` | `--qwen3` | Anima |
| `llm_adapter_path` | `--llm_adapter_path` | Anima 可选 |
| `t5_tokenizer_path` | `--t5_tokenizer_path` | Anima 可选 |
| `tokenizer_cache_dir` | `--tokenizer_cache_dir` | MOSS-Image 可选 |


### 4. `dataset.json` (数据集)

控制数据集上传位置和 sd-scripts 数据集配置。

```json5
{
  "name": "example", // 数据集媒介目录名
  "clear_on_deploy": true, // 部署时是否清空同名目录后重新上传
  "config": { // 原样转换为 sd-scripts 的 TOML 数据集配置
    "general": {
      "shuffle_caption": true,
      "caption_extension": ".txt",
      "keep_tokens": 1
    },
    "datasets": [
      {
        "resolution": 1024,
        "batch_size": 4,
        "enable_bucket": true,
        "bucket_no_upscale": true,
        "min_bucket_reso": 256,
        "max_bucket_reso": 2048,
        "bucket_reso_steps": 64,
        "subsets": [
          {
            "image_dir": "images", // 相对于 /datasets/<name>，也可以写绝对路径
            "num_repeats": 10,
            "class_tokens": "sks"
          }
        ]
      }
    ]
  }
}
```

`config` 支持 sd-scripts 数据集配置的全部字段：

| 位置 | 字段 |
| --- | --- |
| `[general]` / `[[datasets]]` | `batch_size`、`bucket_no_upscale`、`bucket_reso_steps`、`enable_bucket`、`max_bucket_reso`、`min_bucket_reso`、`resolution`、`skip_image_resolution` |
| `[[datasets.subsets]]` | `image_dir`、`num_repeats`、`class_tokens`、`caption_extension`、`is_reg`、`metadata_file`、`color_aug`、`face_crop_aug_range`、`flip_aug`、`keep_tokens`、`random_crop`、`shuffle_caption`、`caption_prefix`、`caption_suffix`、`caption_separator`、`keep_tokens_separator`、`secondary_separator`、`enable_wildcard`、`enable_multiline_caption`、`multiline_caption_separator`、`resize_interpolation`、`cache_info`、`caption_dropout_every_n_epochs`、`caption_dropout_rate`、`caption_tag_dropout_rate` |

完整说明见 [sd-scripts 数据集配置文档](https://github.com/kohya-ss/sd-scripts/blob/main/docs/config_README-en.md)。

### 5. `training.json` (训练参数)

控制训练脚本、输出和全部 sd-scripts 命令行参数。

```json5
{
  "model_type": "sdxl", // 模型类型，见下方支持表
  "train_type": "lora", // 训练类型，见下方支持表
  "script": "", // 自定义脚本文件名；新模型直接填这里，留空则按内置映射选择
  "output_name": "sdxl_lora", // 输出文件名前缀
  "output_subdir": "", // 输出子目录，留空则为 output_name
  "dataset_config": "", // 自定义数据集 TOML 路径，留空则使用 dataset.json 生成
  "sample_prompts": "", // 采样提示词文件，相对于 /datasets/<name>，也可以写绝对路径
  "mixed_precision": "bf16", // no、fp16、bf16
  "resume": "", // 续训 state 路径，相对于输出目录，也可以写绝对路径
  "accelerate": {
    "num_processes": 1, // 进程数，大于 1 时自动添加 --multi_gpu
    "num_machines": 1, // 机器数
    "num_cpu_threads_per_process": 1, // 每进程 CPU 线程数
    "dynamo_backend": "no", // accelerate dynamo_backend
    "extra_args": [] // 额外 accelerate launch 参数
  },
  "args": { // 键名加 -- 即为命令行参数；特殊写法用 extra_args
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
    "sdpa": true,
    "gradient_checkpointing": true,
    "cache_latents": true,
    "cache_text_encoder_outputs": true,
    "network_train_unet_only": true,
    "max_data_loader_n_workers": 4,
    "persistent_data_loader_workers": true
  },
  "extra_args": [] // 直接追加到训练命令的原始参数，例如 "--foo=bar"
}
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `network_module` | `networks.lora`、`networks.loha`、`networks.lokr`、`networks.oft_v2`、`networks.boft` 等 |
| `network_dim` / `network_alpha` | 网络维度与 alpha |
| `network_args` | 传递给网络模块的额外参数 |
| `learning_rate` / `unet_lr` / `text_encoder_lr` | 学习率 |
| `optimizer_type` / `optimizer_args` | 优化器及参数 |
| `lr_scheduler` / `lr_warmup_steps` / `lr_scheduler_num_cycles` / `lr_scheduler_power` | 学习率调度 |
| `max_train_steps` / `max_train_epochs` | 训练步数或轮数 |
| `save_every_n_epochs` / `save_every_n_steps` / `save_model_as` / `save_state` | 保存策略 |
| `seed` / `gradient_accumulation_steps` / `max_grad_norm` | 其他训练参数 |
| `gradient_checkpointing` / `xformers` / `sdpa` | 显存与注意力 |
| `cache_latents` / `cache_latents_to_disk` | latent 缓存 |
| `cache_text_encoder_outputs` / `cache_text_encoder_outputs_to_disk` / `network_train_unet_only` | 文本编码器缓存 |
| `clip_skip` / `v2` / `v_parameterization` | SD1.x / SD2.x |
| `train_inpainting` | 所有训练脚本通用的 inpainting 开关 |
| `min_timestep` / `max_timestep` / `noise_offset` | 时间步与噪声 |
| `sample_every_n_epochs` / `sample_every_n_steps` / `sample_sampler` | 训练中采样 |
| `validation_seed` / `validation_split` / `validation_data_dir` | 验证 |

模型专用参数：

| 模型 | 常用参数 |
| --- | --- |
| SD3 / SD3.5 | `t5xxl_max_token_length`、`apply_lg_attn_mask`、`apply_t5_attn_mask`、`clip_l_dropout_rate`、`clip_g_dropout_rate`、`t5_dropout_rate`、`pos_emb_random_crop_rate`、`enable_scaled_pos_embed`、`training_shift`、`weighting_scheme`、`logit_mean`、`logit_std`、`mode_scale`、`blocks_to_swap` |
| FLUX.1 | `guidance_scale`、`timestep_sampling`、`sigmoid_scale`、`discrete_flow_shift`、`timestep_cutoff`、`timestep_uniform_ratio`、`model_prediction_type`、`blocks_to_swap`、`block_swap_h2d_only`、`block_swap_ring_size`、`use_pinned_memory_for_block_swap`、`cpu_offload_checkpointing`、`fp8_base`、`fp8_base_unet` |
| Chroma | `guidance_scale`、`timestep_sampling`、`apply_t5_attn_mask`、`blocks_to_swap`、`fp8_base` |
| Lumina Image 2.0 | `gemma2_max_token_length`、`timestep_sampling`、`discrete_flow_shift`、`model_prediction_type`、`system_prompt`、`use_flash_attn`、`use_sage_attn`、`sample_batch_size`、`blocks_to_swap`、`fp8_base` |
| HunyuanImage-2.1 | `network_train_unet_only`、`discrete_flow_shift`、`model_prediction_type`、`timestep_sampling`、`sigmoid_scale`、`attn_mode`、`split_attn`、`fp8_scaled`、`fp8_vl`、`text_encoder_cpu`、`blocks_to_swap`、`vae_chunk_size` |
| Anima | `qwen3_max_token_length`、`t5_max_token_length`、`timestep_sampling`、`discrete_flow_shift`、`sigmoid_scale`、`attn_mode`、`split_attn`、`blocks_to_swap`、`unsloth_offload_checkpointing`、`gradient_checkpointing_skip_blocks`、`vae_chunk_size`、`qwen_image_vae_2d`、`self_attn_lr`、`cross_attn_lr`、`mlp_lr`、`mod_lr` |
| MOSS-Image | `convrot_int8`、`convrot_int8_text_encoder`、`text_encoder_blocks_to_swap`、`convrot_int8_bwd`、`blocks_to_swap`、`gradient_checkpointing_skip_blocks`、`cache_text_encoder_outputs`、`cache_latents`、`text_encoder_batch_size`、`moss_max_token_length`、`sample_uncond_skip_layers` |

切换 `train_type` 时，`args` 需要替换为对应脚本的参数。


完整参数见 [sd-scripts 文档](https://github.com/kohya-ss/sd-scripts/tree/main/docs)。

### 6. `files.json` (额外文件)

用于下载模型以外的文件。

```json5
{
  "public_files": { // 公有下载 (使用 aria2)
    "tools": [
      {
        "url": "https://example.com/file.bin",
        "name": "file.bin"
      }
    ]
  },
  "private_files": { // 私有下载 (使用 huggingface_hub)
    "tools": [
      {
        "repo": "User/Repository",
        "path": "file.bin",
        "repo_type": "model",
        "name": "file.bin"
      }
    ]
  }
}
```

### 7. `tokens.json` (敏感信息)

配置 HuggingFace Token，用于下载私有模型和上传训练结果。

```json5
{
  "huggingface_token": ""
}
```

### 8. `hub.json` (HuggingFace 上传)

训练成功后可选上传到 HuggingFace（无论是否上传，训练结果都会保留在输出媒介中）。

```json5
{
  "enabled": false, // 是否启用上传
  "repo_id": "", // 仓库名，例如 User/my-lora
  "repo_type": "model", // model、dataset、space
  "private": true, // 仓库不存在时是否创建私有仓库
  "create_if_missing": true, // 仓库不存在时是否自动创建
  "path_in_repo": "", // 上传到仓库内的子目录
  "allow_patterns": [ // 只上传匹配的文件
    "*.safetensors",
    "*.ckpt",
    "*.pt",
    "*.png",
    "*.jpg",
    "*.json",
    "*.toml",
    "*.txt",
    "*.log",
    "**/events.out.tfevents.*"
  ],
  "ignore_patterns": [], // 排除的文件
  "commit_message": "", // 提交信息，留空自动生成
  "fail_on_error": false // 上传失败时是否让训练任务失败
}
```

### 9. `tagger.json` (打标器)

控制打标器、模型预设、CPU/GPU 模式和模型媒介。

```json5
{
  "app_name": "sd-scripts-tagger", // 打标器 Modal 应用名
  "function_name": "tag_dataset", // 打标函数名
  "model": "wd14-eva02-large", // 默认模型预设，见 mappings/tagger_models.json
  "device": "cpu", // cpu 或 gpu；切换后需要重新部署镜像
  "gpu_type": "T4", // device=gpu 时使用的 GPU 型号
  "region": null, // 容器运行区域，null 使用 Modal 默认
  "cloud": null, // 云厂商: aws、gcp、oci、auto；null 使用 Modal 默认
  "cpu": null, // CPU 核数；null 使用 Modal 默认
  "memory": null, // 内存 MB；null 使用 Modal 默认
  "ephemeral_disk": null, // 临时磁盘 MiB；null 使用 Modal 默认
  "model_volume_name": "sd-scripts-tagger-models", // 打标模型缓存媒介
  "batch_size": 8, // WD14 单批图片数
  "general_threshold": 0.35, // WD14 普通标签阈值
  "character_threshold": 0.85, // WD14 角色标签阈值
  "remove_underscore": true, // WD14 标签下划线转空格
  "character_first": true, // WD14 角色标签排前面
  "use_rating_tag": false, // WD14 是否输出 rating 标签
  "undesired_tags": [ // WD14 始终过滤的标签
    "watermark",
    "signature",
    "artist name"
  ],
  "prefix": "", // 每个 caption 的前缀，例如 "sks"
  "suffix": "", // 每个 caption 的后缀，例如 "masterpiece, best quality"
  "existing_caption": "skip", // 已有 .txt 处理方式：append、prepend、overwrite、skip
  "caption_prompt": "", // 自然语言模型的提示词，留空用模型预设
  "max_new_tokens": 0, // 自然语言最大生成长度，0 用模型预设
  "recursive": true, // 是否递归子目录
  "timeout": 7200 // 超时时间，单位秒
}
```

## 上传文件

把任意文件放进 `upload/`，部署后可在 `/upload/` 下直接访问。

```text
upload/
├── lora/
│   └── old_lora.safetensors
└── scripts/
    └── tool.py
```

对应路径：

```text
/upload/lora/old_lora.safetensors
/upload/scripts/tool.py
```

## 映射

`mappings/` 里是用户可编辑的映射列表：

- `mappings/trainer.json`：`model_type` / `train_type` 到训练脚本
- `mappings/tagger_models.json`：打标模型预设

```json5
// mappings/trainer.json
{
  "scripts": {
    "sdxl": {
      "lora": "sdxl_train_network.py",
      "fine_tune": "sdxl_train.py"
    }
  }
}
```

```json5
// mappings/tagger_models.json
{
  "wd14-eva02-large": {
    "kind": "wd14",
    "repo_id": "SmilingWolf/wd-eva02-large-tagger-v3"
  }
}
```

## 工具

打标器、批量文本、替换、搜索和缩放器的路径都限制在 `dataset/` 内。

### 打标器

`tagger.py` 是独立的 Modal 应用，会将本地 `dataset/` 临时挂到容器里，打标后将图片对应的 `.txt` 文档传回本地。

```bash
# 列出所有 WD14 / 自然语言模型预设
modal run tagger.py --list-models

# WD14 标签，默认 wd14-eva02-large
modal run tagger.py --model wd14-eva02-large

# 只打标 dataset/ 下的某个子目录或单张图
modal run tagger.py --model wd14-eva02-large --path images/sketch

# 先试跑 10 张，不写入
modal run tagger.py --model wd14-vit --limit 10 --dry-run

# Florence-2 英文自然语言描述
modal run tagger.py --model florence2-large --limit 10 --dry-run

# 覆盖已有 caption
modal run tagger.py --model wd14-eva02-large --existing overwrite

# 空一行后追加新 caption
modal run tagger.py --model wd14-eva02-large --existing append

# 空一行后前置新 caption
modal run tagger.py --model wd14-eva02-large --existing prepend

# 直接拼接，不加空行
modal run tagger.py --model wd14-eva02-large --existing append --separator ""

# 自定义提示词和长度（自然语言模型）
modal run tagger.py --model qwen25-vl-3b --prompt "Describe this anime image in detail." --max-new-tokens 192
```

内置模型：

| 预设 | 类型 | 说明 |
| --- | --- | --- |
| `wd14-eva02-large` | WD14 | 可使用 CPU；综合效果最好 |
| `wd14-vit-large` | WD14 | 可使用 CPU；老牌稳定 |
| `wd14-swinv2` | WD14 | 可使用 CPU；速度快 |
| `wd14-vit` | WD14 | 可使用 CPU；体积较小 |
| `florence2-large` | 自然语言 | 可使用 CPU；英文详细描述，偏写实 |
| `florence2-base` | 自然语言 | 可使用 CPU；更小更快 |
| `joycaption` | 自然语言 | 建议使用 GPU；英文自然描述 |
| `qwen25-vl-3b` | 自然语言 | 建议使用 GPU；中英文，显存较低 |
| `qwen25-vl-7b` | 自然语言 | 建议使用 GPU；中英文，质量更高 |

CPU/GPU 切换：

```json5
// config/tagger.json
{
  "device": "gpu",
  "gpu_type": "A10G"
}
```

- `device` 为 `cpu` 或 `gpu`，切换后镜像会重建。
- `gpu_type` 可选 `T4`、`L4`、`A10G`、`A100` 等；`T4` 16GB 对 7B 模型偏紧，建议 `L4`/`A10G` 24GB 以上。
- `existing_caption` 控制已有 `.txt`：`skip` 跳过、`overwrite` 覆盖、`append` 空一行后追加、`prepend` 空一行后前置；输出与已有内容一致时不写入（比较时忽略首尾空白）；`append` / `prepend` 模式下新内容若已作为完整段落存在，也不会重复写入。
- `--path` 指定 `dataset/` 下的子目录或单张图；不填则处理整个 `dataset/`。
- `--existing` 可临时覆盖 `existing_caption`。
- `--separator` 控制 `append` / `prepend` 的分隔符，默认空行；设为 `""` 直接拼接。
- `--limit` 用于先验证效果；`--prefix`、`--suffix` 可覆盖配置文本。
- Florence-2 的 `--prompt` 要填 `<MORE_DETAILED_CAPTION>` 这类 task token；JoyCaption / Qwen 填自然语言提示词。

### LoRA 信息

`lora_info.py` 读取 LoRA 的 network 参数，并给出一段续训用的 `args`。

```bash
pip install safetensors
python lora_info.py old_lora.safetensors
```

会输出 `network_module`、`network_dim`、`network_alpha`、`network_args`、底模、触发词和建议参数。加 `--all-metadata` 可以查看全部元数据。

如果文件没有元数据，维度和 alpha 会尽量从权重推断，`network_module` 和 `network_args` 可能不准确。

### 批量文本

`caption_text.py` 在本地给数据集中所有图片追加、前置或覆盖 caption 文本，适合统一加触发词、质量词或固定描述。

```bash
# 预览
python caption_text.py dataset --text "masterpiece, best quality" --mode append --dry-run

# 空一行后追加
python caption_text.py dataset --text "masterpiece, best quality" --mode append

# 空一行后前置
python caption_text.py dataset --text "sks" --mode prepend

# 直接拼接，不加空行
python caption_text.py dataset --text "sks" --mode append --separator ""

# 直接覆盖
python caption_text.py dataset --text "sks, 1girl" --mode overwrite

# 从文件读取文本
python caption_text.py dataset --text-file extra.txt --mode append

# 覆盖前备份原 .txt
python caption_text.py dataset --text "sks" --mode overwrite --backup
```

- `append` 会在已有内容后空一行追加；如果新内容与已有内容一致，或已作为完整段落存在，则不写入
- `prepend` 会在已有内容前空一行插入；判断规则与 `append` 相同
- `--separator` 控制 `append` / `prepend` 的分隔符，默认空行；设为 `""` 直接拼接
- `overwrite` 直接替换已有内容；内容一致时不写入
- 没有 `.txt` 的图片会新建
- `--backup` 会把原 caption 备份到 `.caption_backups/<时间戳>/`
- `--no-recursive` 关闭子目录递归

### 批量替换

`caption_replace.py` 批量替换 caption 里的字段，默认纯文本查找。

```bash
# 纯文本替换
python caption_replace.py "1girl" "1boy" dataset

# 正则替换，使用命名变量
python caption_replace.py --mode regex '(?P<tag>white) dress' '\g<tag> clothes' dataset

# 正则替换，使用数字变量
python caption_replace.py --mode regex '1girl, (.*)' '1boy, \1, clothes' dataset

# 只预览
python caption_replace.py "1girl" "1boy" dataset --dry-run

# 替换前备份
python caption_replace.py "1girl" "1boy" dataset --backup
```

- `--mode regex` 时，替换内容支持 `\1`、`\g<name>` 等正则变量
- `--ignore-case` 忽略大小写
- `--no-recursive` 不搜索子目录
- 会打印每个被修改的文件和替换次数，最后统计文件数和总次数

### 搜索 Caption

`caption_search.py` 在 caption 文本中查找字段，打印匹配的文件，最后统计文件数和出现次数。

```bash
# 搜索 dataset/ 下所有 .txt
python caption_search.py "sks" dataset

# 只匹配完整的逗号分隔字段
python caption_search.py "long hair" dataset --whole-tag

# 区分大小写
python caption_search.py "SKS" dataset --case-sensitive

# 不搜索子目录
python caption_search.py "masterpiece" dataset --no-recursive
```

### 缩放器

`resizer.py` 在本地运行，将所有图片缩放到目标分辨率：

```bash
pip install pillow

# 只预览
python resizer.py dataset --resolution 1024x1024 --dry-run

# 原地缩小，会覆盖原图
python resizer.py dataset --resolution 1024x1024

# 输出到 dataset/resized，并复制同名 .txt
python resizer.py dataset --resolution 1024x1024 --output resized

# 统一转成 jpg，尺寸已经够的图也会转
python resizer.py dataset --resolution 1024 --format jpg

# 尺寸已经够的图跳过格式转换
python resizer.py dataset --resolution 1024 --format jpg --skip-convert-no-resize

# 原地转换时保留原文件
python resizer.py dataset --resolution 1024 --format png --keep-original

# 指定并行数，默认自动
python resizer.py dataset --resolution 1024 --workers 4

# 更快的编码设置，文件可能略大
python resizer.py dataset --resolution 1024 --fast

# 只指定单边，等价于 1024x1024 的目标框
python resizer.py dataset --resolution 1024
```

- 该脚本会整体缩放图片，不会裁切。
- 不带参数时默认处理 `dataset/`，建议先用 `--dry-run` 预览。
- 默认原地覆盖；`--output` 也位于 `dataset/` 内；建议先用 `--dry-run`。
- `--format` 转换格式，支持 `jpg`、`png`、`webp`、`bmp`；原地转换默认删除原文件，`--keep-original` 可保留
- `--skip-convert-no-resize` 让无需缩放的图片跳过格式转换
- `--workers` 控制并行数，默认自动；`--fast` 使用更快的编码设置
- `--no-recursive` 关闭子目录递归，`--quality` 控制 JPEG/WebP 质量

## 快捷预设

`presets.py` 提供常见二次元模型的配置替换。

```bash
python presets.py                 # 交互选择预设
python presets.py --list          # 只列出预设，不写入
python presets.py --preset anima --dry-run
python presets.py --preset anima --yes
```

| 预设 | 模型 | 架构 | 说明 |
| --- | --- | --- | --- |
| `illustrious` | [Illustrious XL v2.0](https://huggingface.co/Jommarn/Illustrious-XL-v2.0) | SDXL | 二次元基座，1024 |
| `noobai` | [NoobAI XL v1.1](https://huggingface.co/Laxhar/noobai-XL-1.1) | SDXL | Danbooru 标签，1024 |
| `noobai_vpred` | [NoobAI XL V-Pred v1.0](https://huggingface.co/Laxhar/noobai-XL-Vpred-1.0) | SDXL v-pred | 已加 `v_parameterization`，不要加 `noise_offset` / `zero_terminal_snr` |
| `anima` | [Anima Base v1.0](https://huggingface.co/circlestone-labs/Anima) | Anima | 自动配置 Qwen3-0.6B 与 Qwen-Image VAE |
| `animagine` | [Animagine XL 4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0) | SDXL | 二次元，1024 |
| `pony` | [Pony Diffusion V6 XL](https://huggingface.co/LyliaEngine/Pony_Diffusion_V6_XL) | SDXL | 已加 `clip_skip = 2` |
| `aam` | [AAM XL Anime Mix](https://huggingface.co/Lykon/AAM_XL_AnimeMix) | SDXL | 二次元混合模型，1024 |
| `wai_illustrious` | [WAI-NSFW-Illustrious XL v14](https://huggingface.co/TheReprinter/WAI-NSFW-illustrious-SDXL) | SDXL | 基于 Illustrious 的 NSFW 混合模型 |
| `meinamix` | [MeinaMix V10](https://huggingface.co/Meina/MeinaMix) | SD1.5 | 512/768，已加 `clip_skip = 2` |

## 支持的模型

`model_type`、`train_type` 的映射位于 `mappings/trainer.json`，也可以直接在 `training.json` 填写 `script`。

| `model_type` | 支持的 `train_type` | 必需 `components` |
| --- | --- | --- |
| `sd15` | `lora`、`fine_tune`、`dreambooth`、`textual_inversion`、`control_net`、`leco` | 无 |
| `sd21` | `lora`、`fine_tune`、`dreambooth`、`textual_inversion`、`control_net`、`leco` | 无 |
| `sdxl` | `lora`、`fine_tune`、`dreambooth`、`textual_inversion`、`control_net`、`control_net_lllite`、`leco` | 无 |
| `sd3` | `lora`、`fine_tune` | 无，单文件底模可包含全部组件 |
| `flux` | `lora`、`fine_tune`、`control_net` | `clip_l`、`t5xxl`、`ae` |
| `chroma` | `lora` | `t5xxl`、`ae` |
| `lumina` | `lora`、`fine_tune` | `gemma2`、`ae` |
| `hunyuan_image` | `lora` | `text_encoder`、`byt5`、`vae` |
| `anima` | `lora`、`fine_tune`、`control_net_lllite` | `qwen3`、`vae` |
| `moss_image` | `lora` | `text_encoder`、`vae` |

新模型在 `mappings/trainer.json` 增加脚本映射，或直接在 `training.json` 填写 `script`。

各模型的关键配置：

| 模型 | 训练要点 |
| --- | --- |
| SD1.5 / SD2.1 | SD2.x 在 `args` 中设置 `v2`，768px v-prediction 模型同时设置 `v_parameterization` |
| SDXL | LoRA 可设置 `text_encoder_lr` (多个 Text Encoder 用列表)；不训练文本编码器时设置 `network_train_unet_only` 与 `cache_text_encoder_outputs` |
| SD3 / SD3.5 | `network_module` 使用 `networks.lora`；单文件底模可省略组件；分别提供组件时填写 `clip_l`、`clip_g`、`t5xxl`、`vae`；SD3.5 可设置 `pos_emb_random_crop_rate` |
| FLUX.1 | `components` 必须包含 `clip_l`、`t5xxl`、`ae`；`guidance_scale` 通常设为 `1.0`；`network_module` 使用 `networks.lora_flux` |
| Chroma | 在 `training.json` 中设置 `"model_type": "chroma"`；`guidance_scale` 设为 `0.0`，开启 `apply_t5_attn_mask`；`network_module` 使用 `networks.lora_flux` |
| Lumina Image 2.0 | `network_module` 使用 `networks.lora_lumina`；必须提供 `gemma2`、`ae`；`timestep_sampling` 推荐 `nextdit_shift`，`discrete_flow_shift` 推荐 `6.0` |
| HunyuanImage-2.1 | `network_module` 使用 `networks.lora_hunyuan_image`；必须提供 `text_encoder`、`byt5`、`vae`；必须开启 `network_train_unet_only`；低显存使用 `fp8_scaled` 与 `blocks_to_swap` |
| Anima | 必须提供 `qwen3`、`vae`；`components` 可提供 `llm_adapter_path`、`t5_tokenizer_path`；`network_module` 使用 `networks.lora_anima` |
| MOSS-Image | 必须提供 `text_encoder`、`vae`；`network_module` 使用 `networks.lora_generic`；可开启 `convrot_int8` 与 `cache_text_encoder_outputs` |

## 数据集

将图片和对应的 `.txt` 标注放在 `dataset/` 下：

```text
dataset/
└── images/
    ├── 001.png
    ├── 001.txt
    ├── 002.jpg
    └── 002.txt
```

`dataset/` 中的全部文件会在部署时上传到 `/datasets/<name>`。修改 `dataset.json` 中的 `config` 可以添加多个 `datasets`、多个 `subsets`、正则化目录、metadata 文件、分辨率分桶、caption 处理等。

训练中的采样提示词文件放在 `dataset/` 下，并在 `training.json` 中设置 `sample_prompts`：

```text
dataset/
└── sample_prompts.txt
```

```json5
{
  "sample_prompts": "sample_prompts.txt"
}
```

## 小贴士

### 从零开始训练 LoRA

1. 把图片放进 `dataset/images`。
2. 进行图片缩放：

```bash
python resizer.py dataset --resolution 1024
```

3. 打标：

```bash
modal run tagger.py --model wd14-eva02-large
```

已经有 `.txt` 时，可以用 `--existing append|prepend|overwrite|skip` 控制处理方式。

4. 需要统一加触发词、质量词或固定描述：

```bash
python caption_text.py dataset --text "sks" --mode append
```

5. 改好 `models.json` 和 `training.json` 后开始训练：

```bash
modal run --detach main.py
```

### 在已有 LoRA 上继续训练

先用工具确认参数：

```bash
python lora_info.py old_lora.safetensors
```

只是拿旧 LoRA 当初始权重：

```json5
{
  "args": {
    "network_weights": "/upload/old_lora.safetensors",
    "network_module": "networks.lora_anima"
  }
}
```

把旧 LoRA 放进 `upload/`，路径写 `/upload/<文件名>`。需要注意 `network_module`、`network_dim`、`network_alpha` 要和原来一致。

想继续上次的训练状态：

```json5
{
  "resume": "model-state-000002"
}
```

并且上次要存过 state：

```json5
{
  "args": {
    "save_state": true
  }
}
```

注意: `network_weights` 只能加载旧权重；`resume` 才是恢复优化器和训练进度的选项。

### 一个常见坑

- Anima 开了 `cache_text_encoder_outputs` 就不能开 `shuffle_caption`，二选一，否则会报错。

## 部署与运行

### 直接运行

训练时间通常较长，建议加 `--detach`。这样本地终端意外断开后，云端训练仍会继续：

```bash
modal run --detach main.py
```

### 更安全的启动方式

先部署应用：

```bash
modal deploy main.py
```

然后用触发脚本启动训练：

```bash
python trigger.py
```

`trigger.py` 提交训练后会立即退出，云端继续运行。如果需要等待最终结果，可添加 `--wait` 参数：

```bash
python trigger.py --wait
```

使用该方法启动不会实时回传运行日志。如需查看运行日志，可使用控制台链接，或：

```bash
modal app list
modal logs <app-id> --follow
```

### 输出

训练结果保存在输出媒介 `/outputs/<output_name>`（设置 `output_subdir` 时使用该值）：

```text
outputs/<output_name>/
├── dataset.toml
├── logs/
├── run.json
├── summary.json
└── <output_name>.safetensors
```

查看和下载输出：

```bash
modal volume ls sd-scripts-outputs
modal volume get sd-scripts-outputs /<output_name> ./
```

启用 `hub.json` 后，训练成功会自动上传到配置的 HuggingFace 仓库。

## TensorBoard

利用 `tensorboard_app.py` 可启动 TensorBoard Web 应用，读取输出媒介里的 `/outputs`。

```bash
# 临时使用
modal serve tensorboard_app.py

# 长期部署
modal deploy tensorboard_app.py
```

打开部署输出里的 Web Server 地址即可查看 loss 曲线。

## 常用目录

- `/upload/`：`upload/` 上传的任意文件，LoRA、脚本、配置都可以
- `/models/<model_type>/`：模型媒介，底模和组件
- `/datasets/<name>/`：`dataset/` 上传的数据集
- `/outputs/<output_name>/`：训练输出

例如把 `upload/lora/old_lora.safetensors` 上传后，续训时写：

```json5
{
  "args": {
    "network_weights": "/upload/lora/old_lora.safetensors"
  }
}
```

