# Modal: sd-scripts Trainer

[中文](./README.md) | [English](./README_EN.md)

A training project for [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) on [Modal](https://modal.com).

## Prerequisites

1.  **Create a [Modal](https://modal.com) account**
2.  **Install Python 3.10+**
3.  **Install the Modal client**:
    ```bash
    pip install modal
    ```
4.  **Configure the Modal account**:
    ```bash
    python3 -m modal setup
    ```

## Directory Structure

```text
config/        configuration files
mappings/      user-editable mapping lists
upload/        extra files uploaded during deployment
dataset/       local dataset, fully uploaded during deployment
src/           training, downloading, tagging, etc.
main.py        Modal training app
trigger.py     start a deployed training function
tagger.py      Modal tagging app
tensorboard_app.py TensorBoard web app
caption_text.py batch append/prepend/overwrite captions
caption_replace.py batch replace caption fields
caption_search.py search caption fields
lora_info.py   read LoRA parameters
resizer.py     local batch resizing
presets.py     quick presets for common anime models
```

## Configuration

All configuration files are in `config/`. Edit the following files before deployment:

### 1. `app.json` (Application Resources)

Controls the Modal app, volumes, GPU, and timeout.

```json5
{
  "app_name": "sd-scripts-trainer", // Modal app name
  "function_name": "train", // training function name
  "model_volume_name": "sd-scripts-models", // model volume name
  "dataset_volume_name": "sd-scripts-datasets", // dataset volume name
  "output_volume_name": "sd-scripts-outputs", // output volume name
  "python_version": "3.12", // image Python version ("auto" uses the local version)
  "rebuild_on_deploy": false, // force rebuilding the base image on every deployment
  "gpu_type": "A100", // GPU type: T4, L4, A10, A100, A100-80GB, H100, ... (see the Specifying GPU type section at https://modal.com/docs/guide/gpu)
  "region": null, // container region; null uses the Modal default
  "cloud": null, // cloud provider: aws, gcp, oci, auto; null uses the Modal default
  "cpu": null, // CPU cores; null uses the Modal default
  "memory": null, // memory in MB; null uses the Modal default
  "ephemeral_disk": null, // ephemeral disk in MiB; null uses the Modal default
  "timeout": 86400, // training timeout in seconds
  "prepare_timeout": 3600, // dataset upload and model download timeout in seconds
  "max_containers": 1, // maximum number of concurrent containers
  "scaledown_window": 2, // idle scale-down window after training, minimum 2 seconds
  "output_commit_interval": 300, // output volume commit interval in seconds, 0 disables it
  "extra_packages": [], // additional Debian packages
  "extra_requirements": [] // additional PyPI packages (global environment)
}
```

### 2. `trainer.json` (sd-scripts Environment)

Controls the repository, PyTorch, dependencies, and download tools.

```json5
{
  "repo_url": "https://github.com/kohya-ss/sd-scripts", // sd-scripts repository
  "branch": "main", // branch or tag, for example v0.13.1
  "install_path": "/root/sd-scripts", // repository installation path
  "update_on_deploy": false, // git pull and reinstall dependencies on deployment
  "torch_version": "2.8.0", // PyTorch version, empty to skip
  "torchvision_version": "0.23.0", // torchvision version, empty to skip
  "torch_index_url": "https://download.pytorch.org/whl/cu128", // PyTorch wheel index, empty for default PyPI
  "requirements_file": "requirements.txt", // sd-scripts requirements file, empty to skip
  "extra_requirements": [], // additional PyPI packages
  "xformers_version": "", // xformers version, empty to skip
  "deepspeed_version": "", // DeepSpeed version, empty to skip
  "hf_transfer": false, // enable hf_transfer for faster HuggingFace downloads
  "aria2_args": [ // aria2c download arguments
    "--console-log-level=error",
    "-c",
    "-x",
    "16",
    "-s",
    "16",
    "-k",
    "1M"
  ],
  "env": { // training process environment variables
    "PYTHONUNBUFFERED": "1"
  }
}
```

### 3. `models.json` (Model Files)

Configures the base model and model components required for training. All files are stored in the cloud volume.

```json5
{
  "base": { // base model, required
    "url": "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0_0.9vae.safetensors", // public download URL
    "name": "sd_xl_base_1.0_0.9vae.safetensors" // saved file name; an existing file with the same name is reused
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

To re-download, delete the corresponding file from the volume or change `name`.

Private files use a HuggingFace repository spec:

```json5
{
  "base": {
    "repo": "User/Repository", // repository name
    "path": "model.safetensors", // file path in the repository
    "repo_type": "model", // model or dataset
    "name": "model.safetensors" // saved file name, optional
  }
}
```

A component can also be a path inside the volume:

```json5
{
  "components": {
    "qwen3": "components/Qwen3-0.6B", // directory relative to /models
    "tokenizer_cache_dir": "/models/components/tokenizer"
  }
}
```

Available `components` keys:

| Key | Argument | Notes |
| --- | --- | --- |
| `vae` | `--vae` | SDXL, SD3, HunyuanImage, Anima, MOSS-Image, etc. |
| `clip_l` | `--clip_l` | SD3, FLUX.1 |
| `clip_g` | `--clip_g` | SD3 |
| `t5xxl` | `--t5xxl` | SD3, FLUX.1, Chroma |
| `ae` | `--ae` | FLUX.1, Chroma, Lumina Image 2.0 |
| `gemma2` | `--gemma2` | Lumina Image 2.0 |
| `text_encoder` | `--text_encoder` | HunyuanImage-2.1, MOSS-Image |
| `byt5` | `--byt5` | HunyuanImage-2.1 |
| `qwen3` | `--qwen3` | Anima |
| `llm_adapter_path` | `--llm_adapter_path` | Anima, optional |
| `t5_tokenizer_path` | `--t5_tokenizer_path` | Anima, optional |
| `tokenizer_cache_dir` | `--tokenizer_cache_dir` | MOSS-Image, optional |


### 4. `dataset.json` (Dataset)

Controls the dataset upload destination and the sd-scripts dataset configuration.

```json5
{
  "name": "example", // dataset volume directory name
  "clear_on_deploy": true, // clear the same directory before uploading on deployment
  "config": { // converted directly to the sd-scripts TOML dataset config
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
            "image_dir": "images", // relative to /datasets/<name>, absolute paths are allowed
            "num_repeats": 10,
            "class_tokens": "sks"
          }
        ]
      }
    ]
  }
}
```

`config` supports all sd-scripts dataset configuration fields:

| Location | Fields |
| --- | --- |
| `[general]` / `[[datasets]]` | `batch_size`, `bucket_no_upscale`, `bucket_reso_steps`, `enable_bucket`, `max_bucket_reso`, `min_bucket_reso`, `resolution`, `skip_image_resolution` |
| `[[datasets.subsets]]` | `image_dir`, `num_repeats`, `class_tokens`, `caption_extension`, `is_reg`, `metadata_file`, `color_aug`, `face_crop_aug_range`, `flip_aug`, `keep_tokens`, `random_crop`, `shuffle_caption`, `caption_prefix`, `caption_suffix`, `caption_separator`, `keep_tokens_separator`, `secondary_separator`, `enable_wildcard`, `enable_multiline_caption`, `multiline_caption_separator`, `resize_interpolation`, `cache_info`, `caption_dropout_every_n_epochs`, `caption_dropout_rate`, `caption_tag_dropout_rate` |

See the [sd-scripts dataset configuration documentation](https://github.com/kohya-ss/sd-scripts/blob/main/docs/config_README-en.md) for details.

### 5. `training.json` (Training Arguments)

Controls the training script, output, and all sd-scripts command-line arguments.

```json5
{
  "model_type": "sdxl", // model type, see the support table below
  "train_type": "lora", // training type, see the support table below
  "script": "", // custom script file name; set it directly for new models, empty uses the built-in mapping
  "output_name": "sdxl_lora", // output file name prefix
  "output_subdir": "", // output subdirectory; empty uses output_name
  "dataset_config": "", // custom dataset TOML path; empty uses dataset.json
  "sample_prompts": "", // sample prompt file, relative to /datasets/<name> or absolute
  "mixed_precision": "bf16", // no, fp16, bf16
  "resume": "", // resume state path, relative to the output directory or absolute
  "accelerate": {
    "num_processes": 1, // number of processes; more than 1 adds --multi_gpu
    "num_machines": 1, // number of machines
    "num_cpu_threads_per_process": 1, // CPU threads per process
    "dynamo_backend": "no", // accelerate dynamo_backend
    "extra_args": [] // extra accelerate launch arguments
  },
  "args": { // the key is prefixed with --; use extra_args for exact or special forms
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
  "extra_args": [] // raw arguments appended to the training command, for example "--foo=bar"
}
```

Common arguments:

| Argument | Notes |
| --- | --- |
| `network_module` | `networks.lora`, `networks.loha`, `networks.lokr`, `networks.oft_v2`, `networks.boft`, etc. |
| `network_dim` / `network_alpha` | network dimension and alpha |
| `network_args` | extra arguments passed to the network module |
| `learning_rate` / `unet_lr` / `text_encoder_lr` | learning rates |
| `optimizer_type` / `optimizer_args` | optimizer and arguments |
| `lr_scheduler` / `lr_warmup_steps` / `lr_scheduler_num_cycles` / `lr_scheduler_power` | learning rate schedule |
| `max_train_steps` / `max_train_epochs` | training steps or epochs |
| `save_every_n_epochs` / `save_every_n_steps` / `save_model_as` / `save_state` | save policy |
| `seed` / `gradient_accumulation_steps` / `max_grad_norm` | other training options |
| `gradient_checkpointing` / `xformers` / `sdpa` | memory and attention |
| `cache_latents` / `cache_latents_to_disk` | latent caching |
| `cache_text_encoder_outputs` / `cache_text_encoder_outputs_to_disk` / `network_train_unet_only` | text encoder caching |
| `clip_skip` / `v2` / `v_parameterization` | SD1.x / SD2.x |
| `train_inpainting` | inpainting switch available in all training scripts |
| `min_timestep` / `max_timestep` / `noise_offset` | timesteps and noise |
| `sample_every_n_epochs` / `sample_every_n_steps` / `sample_sampler` | sampling during training |
| `validation_seed` / `validation_split` / `validation_data_dir` | validation |

Model-specific arguments:

| Model | Common arguments |
| --- | --- |
| SD3 / SD3.5 | `t5xxl_max_token_length`, `apply_lg_attn_mask`, `apply_t5_attn_mask`, `clip_l_dropout_rate`, `clip_g_dropout_rate`, `t5_dropout_rate`, `pos_emb_random_crop_rate`, `enable_scaled_pos_embed`, `training_shift`, `weighting_scheme`, `logit_mean`, `logit_std`, `mode_scale`, `blocks_to_swap` |
| FLUX.1 | `guidance_scale`, `timestep_sampling`, `sigmoid_scale`, `discrete_flow_shift`, `timestep_cutoff`, `timestep_uniform_ratio`, `model_prediction_type`, `blocks_to_swap`, `block_swap_h2d_only`, `block_swap_ring_size`, `use_pinned_memory_for_block_swap`, `cpu_offload_checkpointing`, `fp8_base`, `fp8_base_unet` |
| Chroma | `guidance_scale`, `timestep_sampling`, `apply_t5_attn_mask`, `blocks_to_swap`, `fp8_base` |
| Lumina Image 2.0 | `gemma2_max_token_length`, `timestep_sampling`, `discrete_flow_shift`, `model_prediction_type`, `system_prompt`, `use_flash_attn`, `use_sage_attn`, `sample_batch_size`, `blocks_to_swap`, `fp8_base` |
| HunyuanImage-2.1 | `network_train_unet_only`, `discrete_flow_shift`, `model_prediction_type`, `timestep_sampling`, `sigmoid_scale`, `attn_mode`, `split_attn`, `fp8_scaled`, `fp8_vl`, `text_encoder_cpu`, `blocks_to_swap`, `vae_chunk_size` |
| Anima | `qwen3_max_token_length`, `t5_max_token_length`, `timestep_sampling`, `discrete_flow_shift`, `sigmoid_scale`, `attn_mode`, `split_attn`, `blocks_to_swap`, `unsloth_offload_checkpointing`, `gradient_checkpointing_skip_blocks`, `vae_chunk_size`, `qwen_image_vae_2d`, `self_attn_lr`, `cross_attn_lr`, `mlp_lr`, `mod_lr` |
| MOSS-Image | `convrot_int8`, `convrot_int8_text_encoder`, `text_encoder_blocks_to_swap`, `convrot_int8_bwd`, `blocks_to_swap`, `gradient_checkpointing_skip_blocks`, `cache_text_encoder_outputs`, `cache_latents`, `text_encoder_batch_size`, `moss_max_token_length`, `sample_uncond_skip_layers` |

When switching `train_type`, replace `args` with the arguments for the corresponding script.


See the [sd-scripts documentation](https://github.com/kohya-ss/sd-scripts/tree/main/docs) for all arguments.

### 6. `files.json` (Extra Files)

Downloads files other than models.

```json5
{
  "public_files": { // public download (aria2)
    "tools": [
      {
        "url": "https://example.com/file.bin",
        "name": "file.bin"
      }
    ]
  },
  "private_files": { // private download (huggingface_hub)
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

### 7. `tokens.json` (Secrets)

HuggingFace token for downloading private models and uploading training results.

```json5
{
  "huggingface_token": ""
}
```

### 8. `hub.json` (HuggingFace Upload)

Optionally uploads training results to HuggingFace after a successful run (results are kept in the output volume whether or not upload is enabled).

```json5
{
  "enabled": false, // enable upload
  "repo_id": "", // repository name, for example User/my-lora
  "repo_type": "model", // model, dataset, space
  "private": true, // create the repository as private when missing
  "create_if_missing": true, // create the repository automatically
  "path_in_repo": "", // subdirectory in the repository
  "allow_patterns": [ // only upload matching files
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
  "ignore_patterns": [], // excluded files
  "commit_message": "", // commit message, generated automatically when empty
  "fail_on_error": false // fail the training task when upload fails
}
```

### 9. `tagger.json` (Tagger)

Controls the tagger, model preset, CPU/GPU mode, and model volume.

```json5
{
  "app_name": "sd-scripts-tagger", // tagger Modal app name
  "function_name": "tag_dataset", // tagger function name
  "model": "wd14-eva02-large", // default model preset, see mappings/tagger_models.json
  "device": "cpu", // cpu or gpu; switching rebuilds the image
  "gpu_type": "T4", // GPU type used when device=gpu
  "region": null, // container region; null uses the Modal default
  "cloud": null, // cloud provider: aws, gcp, oci, auto; null uses the Modal default
  "cpu": null, // CPU cores; null uses the Modal default
  "memory": null, // memory in MB; null uses the Modal default
  "ephemeral_disk": null, // ephemeral disk in MiB; null uses the Modal default
  "model_volume_name": "sd-scripts-tagger-models", // tagger model cache volume
  "batch_size": 8, // WD14 images per batch
  "general_threshold": 0.35, // WD14 general tag threshold
  "character_threshold": 0.85, // WD14 character tag threshold
  "remove_underscore": true, // replace underscores with spaces for WD14
  "character_first": true, // put WD14 character tags first
  "use_rating_tag": false, // include the WD14 rating tag
  "undesired_tags": [ // WD14 tags to always filter out
    "watermark",
    "signature",
    "artist name"
  ],
  "prefix": "", // caption prefix, for example "sks"
  "suffix": "", // caption suffix, for example "masterpiece, best quality"
  "existing_caption": "skip", // how to handle an existing .txt: append, prepend, overwrite, skip
  "caption_prompt": "", // prompt for natural-language models; empty uses the preset
  "max_new_tokens": 0, // maximum generated tokens; 0 uses the preset
  "recursive": true, // recurse into subdirectories
  "timeout": 7200 // timeout in seconds
}
```

## Uploaded Files

Put any files under `upload/`; after deployment they are available directly under `/upload/`.

```text
upload/
├── lora/
│   └── old_lora.safetensors
└── scripts/
    └── tool.py
```

Corresponding paths:

```text
/upload/lora/old_lora.safetensors
/upload/scripts/tool.py
```

## Mappings

`mappings/` contains the user-editable mapping lists:

- `mappings/trainer.json`: `model_type` / `train_type` to training script
- `mappings/tagger_models.json`: tagger model presets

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

## Tools

The tagger, batch text, replace, search, and resizer are all limited to paths under `dataset/`.

### Tagger

`tagger.py` is a standalone Modal app. It temporarily mounts the local `dataset/` into the container and sends the `.txt` files for each image back to the local machine after tagging.

```bash
# list all WD14 / natural-language model presets
modal run tagger.py --list-models

# WD14 tags, default wd14-eva02-large
modal run tagger.py --model wd14-eva02-large

# only tag a subdirectory or a single image under dataset/
modal run tagger.py --model wd14-eva02-large --path images/sketch

# try 10 images without writing
modal run tagger.py --model wd14-vit --limit 10 --dry-run

# Florence-2 English natural-language captions
modal run tagger.py --model florence2-large --limit 10 --dry-run

# overwrite existing captions
modal run tagger.py --model wd14-eva02-large --existing overwrite

# append new captions after a blank line
modal run tagger.py --model wd14-eva02-large --existing append

# prepend new captions with a blank line
modal run tagger.py --model wd14-eva02-large --existing prepend

# concatenate directly without a blank line
modal run tagger.py --model wd14-eva02-large --existing append --separator ""

# custom prompt and length for natural-language models
modal run tagger.py --model qwen25-vl-3b --prompt "Describe this anime image in detail." --max-new-tokens 192
```

Built-in models:

| Preset | Type | Notes |
| --- | --- | --- |
| `wd14-eva02-large` | WD14 | CPU supported; best overall |
| `wd14-vit-large` | WD14 | CPU supported; stable classic |
| `wd14-swinv2` | WD14 | CPU supported; fast |
| `wd14-vit` | WD14 | CPU supported; smaller |
| `florence2-large` | natural language | CPU supported; detailed English, literal |
| `florence2-base` | natural language | CPU supported; smaller and faster |
| `joycaption` | natural language | GPU recommended; natural English descriptions |
| `qwen25-vl-3b` | natural language | GPU recommended; Chinese and English, lower VRAM |
| `qwen25-vl-7b` | natural language | GPU recommended; Chinese and English, higher quality |

CPU/GPU switch:

```json5
// config/tagger.json
{
  "device": "gpu",
  "gpu_type": "A10G"
}
```

- `device` is `cpu` or `gpu`; switching rebuilds the image.
- `gpu_type` can be `T4`, `L4`, `A10G`, `A100`, etc.; T4 16GB is tight for 7B models; L4/A10G 24GB or more is recommended.
- `existing_caption` handles existing `.txt` files: `skip` leaves them, `overwrite` replaces them, `append` adds a blank line plus the new content, and `prepend` inserts the new content before the existing text with a blank line; nothing is written when the generated text equals the existing text (leading and trailing whitespace is ignored); in `append` / `prepend` mode, a new block already present as a complete paragraph is not written again.
- `--path` selects a subdirectory or a single image under `dataset/`; omit it to process all of `dataset/`.
- `--existing` overrides `existing_caption` for one run.
- `--separator` controls the `append` / `prepend` separator; the default is a blank line, and `""` concatenates directly.
- `--limit` is useful for a quick test; `--prefix` and `--suffix` override the configured text.
- For Florence-2, `--prompt` must be a task token such as `<MORE_DETAILED_CAPTION>`; JoyCaption / Qwen use natural-language prompts.

### LoRA Info

`lora_info.py` reads a LoRA's network parameters and generates a set of training `args`.

```bash
pip install safetensors
python lora_info.py old_lora.safetensors
```

It prints `network_module`, `network_dim`, `network_alpha`, `network_args`, base model, trigger phrase, and suggested arguments. Use `--all-metadata` to see all metadata.

If the file has no metadata, dimensions and alpha are inferred from the weights when possible; `network_module` and `network_args` may be inaccurate.

### Batch Text

`caption_text.py` appends, prepends, or overwrites caption text for every image in a dataset locally. It is useful for adding a trigger word, quality tags, or a fixed description.

```bash
# preview
python caption_text.py dataset --text "masterpiece, best quality" --mode append --dry-run

# append after a blank line
python caption_text.py dataset --text "masterpiece, best quality" --mode append

# prepend with a blank line
python caption_text.py dataset --text "sks" --mode prepend

# concatenate directly without a blank line
python caption_text.py dataset --text "sks" --mode append --separator ""

# overwrite
python caption_text.py dataset --text "sks, 1girl" --mode overwrite

# read text from a file
python caption_text.py dataset --text-file extra.txt --mode append

# back up original .txt files before overwriting
python caption_text.py dataset --text "sks" --mode overwrite --backup
```

- `append` adds a blank line and the new text after the existing text; nothing is written when the new text is identical to the existing text or already present as a complete paragraph
- `prepend` inserts a blank line and the new text before the existing text; the same rules as `append` apply
- `--separator` controls the `append` / `prepend` separator; the default is a blank line, and `""` concatenates directly
- `overwrite` replaces the existing text; nothing is written when the text is identical
- Images without a `.txt` get a new caption
- `--backup` copies original captions to `.caption_backups/<timestamp>/`
- `--no-recursive` disables subdirectory recursion

### Batch Replace

`caption_replace.py` replaces caption fields in batch; plain-text search is the default.

```bash
# plain-text replace
python caption_replace.py "1girl" "1boy" dataset

# regex replace with a named variable
python caption_replace.py --mode regex '(?P<tag>white) dress' '\g<tag> clothes' dataset

# regex replace with a numbered variable
python caption_replace.py --mode regex '1girl, (.*)' '1boy, \1, clothes' dataset

# preview only
python caption_replace.py "1girl" "1boy" dataset --dry-run

# back up before replacing
python caption_replace.py "1girl" "1boy" dataset --backup
```

- With `--mode regex`, the replacement supports `\1`, `\g<name>`, and other regex variables
- `--ignore-case` ignores case
- `--no-recursive` disables subdirectory recursion
- Each modified file and replacement count is printed, followed by a file and total count

### Search Captions

`caption_search.py` searches caption text for a field, prints matching files, and reports the file and occurrence counts.

```bash
# search every .txt under dataset/
python caption_search.py "sks" dataset

# match a complete comma-separated field only
python caption_search.py "long hair" dataset --whole-tag

# case-sensitive search
python caption_search.py "SKS" dataset --case-sensitive

# do not search subdirectories
python caption_search.py "masterpiece" dataset --no-recursive
```

### Resizer

`resizer.py` runs locally and resizes all images to the target resolution:

```bash
pip install pillow

# preview only
python resizer.py dataset --resolution 1024x1024 --dry-run

# in-place resize, overwrites originals
python resizer.py dataset --resolution 1024x1024

# write to dataset/resized and copy matching .txt files
python resizer.py dataset --resolution 1024x1024 --output resized

# convert everything to jpg, including images that already fit
python resizer.py dataset --resolution 1024 --format jpg

# skip format conversion for images that need no resizing
python resizer.py dataset --resolution 1024 --format jpg --skip-convert-no-resize

# keep the original file when converting in place
python resizer.py dataset --resolution 1024 --format png --keep-original

# set the number of workers; the default is automatic
python resizer.py dataset --resolution 1024 --workers 4

# faster encoding settings; files may be slightly larger
python resizer.py dataset --resolution 1024 --fast

# single value means a square target box
python resizer.py dataset --resolution 1024
```

- The script scales images as a whole without cropping.
- Without arguments, it processes `dataset/`; use `--dry-run` first.
- In-place is the default; `--output` is also under `dataset/`; use `--dry-run` first.
- `--format` converts formats; `jpg`, `png`, `webp`, and `bmp` are supported; in-place conversion removes the original by default, and `--keep-original` preserves it
- `--skip-convert-no-resize` skips format conversion when no resizing is needed
- `--workers` controls parallelism and defaults to automatic; `--fast` uses faster encoding settings
- `--no-recursive` disables subdirectory recursion; `--quality` controls JPEG/WebP quality

## Quick Presets

`presets.py` replaces configuration for common anime models.

```bash
python presets.py                 # interactive selection
python presets.py --list          # list only, no writes
python presets.py --preset anima --dry-run
python presets.py --preset anima --yes
```

| Preset | Model | Architecture | Notes |
| --- | --- | --- | --- |
| `illustrious` | [Illustrious XL v2.0](https://huggingface.co/Jommarn/Illustrious-XL-v2.0) | SDXL | anime base, 1024 |
| `noobai` | [NoobAI XL v1.1](https://huggingface.co/Laxhar/noobai-XL-1.1) | SDXL | Danbooru tags, 1024 |
| `noobai_vpred` | [NoobAI XL V-Pred v1.0](https://huggingface.co/Laxhar/noobai-XL-Vpred-1.0) | SDXL v-pred | adds `v_parameterization`; do not add `noise_offset` / `zero_terminal_snr` |
| `anima` | [Anima Base v1.0](https://huggingface.co/circlestone-labs/Anima) | Anima | configures Qwen3-0.6B and Qwen-Image VAE automatically |
| `animagine` | [Animagine XL 4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0) | SDXL | anime, 1024 |
| `pony` | [Pony Diffusion V6 XL](https://huggingface.co/LyliaEngine/Pony_Diffusion_V6_XL) | SDXL | adds `clip_skip = 2` |
| `aam` | [AAM XL Anime Mix](https://huggingface.co/Lykon/AAM_XL_AnimeMix) | SDXL | anime mix, 1024 |
| `wai_illustrious` | [WAI-NSFW-Illustrious XL v14](https://huggingface.co/TheReprinter/WAI-NSFW-illustrious-SDXL) | SDXL | NSFW anime mix based on Illustrious |
| `meinamix` | [MeinaMix V10](https://huggingface.co/Meina/MeinaMix) | SD1.5 | 512/768, adds `clip_skip = 2` |

## Supported Models

`model_type` and `train_type` map to training scripts in `mappings/trainer.json`; you can also set `script` directly in `training.json`.

| `model_type` | Supported `train_type` | Required `components` |
| --- | --- | --- |
| `sd15` | `lora`, `fine_tune`, `dreambooth`, `textual_inversion`, `control_net`, `leco` | none |
| `sd21` | `lora`, `fine_tune`, `dreambooth`, `textual_inversion`, `control_net`, `leco` | none |
| `sdxl` | `lora`, `fine_tune`, `dreambooth`, `textual_inversion`, `control_net`, `control_net_lllite`, `leco` | none |
| `sd3` | `lora`, `fine_tune` | none; a single-file base model may contain all components |
| `flux` | `lora`, `fine_tune`, `control_net` | `clip_l`, `t5xxl`, `ae` |
| `chroma` | `lora` | `t5xxl`, `ae` |
| `lumina` | `lora`, `fine_tune` | `gemma2`, `ae` |
| `hunyuan_image` | `lora` | `text_encoder`, `byt5`, `vae` |
| `anima` | `lora`, `fine_tune`, `control_net_lllite` | `qwen3`, `vae` |
| `moss_image` | `lora` | `text_encoder`, `vae` |

For new models, add a script mapping in `mappings/trainer.json` or set `script` directly in `training.json`.

Model-specific configuration:

| Model | Training notes |
| --- | --- |
| SD1.5 / SD2.1 | Set `v2` in `args` for SD2.x; also set `v_parameterization` for 768px v-prediction models |
| SDXL | LoRA supports `text_encoder_lr` (use a list for multiple text encoders); use `network_train_unet_only` with `cache_text_encoder_outputs` when not training text encoders |
| SD3 / SD3.5 | Use `networks.lora`; a single-file base model may omit components; otherwise provide `clip_l`, `clip_g`, `t5xxl`, and `vae`; `pos_emb_random_crop_rate` is available for SD3.5 |
| FLUX.1 | `components` must contain `clip_l`, `t5xxl`, and `ae`; `guidance_scale` is usually `1.0`; use `networks.lora_flux` |
| Chroma | Set `"model_type": "chroma"` in `training.json`; set `guidance_scale` to `0.0` and enable `apply_t5_attn_mask`; use `networks.lora_flux` |
| Lumina Image 2.0 | Use `networks.lora_lumina`; `gemma2` and `ae` are required; `timestep_sampling` is usually `nextdit_shift`, `discrete_flow_shift` is usually `6.0` |
| HunyuanImage-2.1 | Use `networks.lora_hunyuan_image`; `text_encoder`, `byt5`, and `vae` are required; `network_train_unet_only` is required; use `fp8_scaled` and `blocks_to_swap` for low VRAM |
| Anima | `qwen3` and `vae` are required; `components` may provide `llm_adapter_path` and `t5_tokenizer_path`; use `networks.lora_anima` |
| MOSS-Image | `text_encoder` and `vae` are required; use `networks.lora_generic`; `convrot_int8` and `cache_text_encoder_outputs` are available |

## Dataset

Place images and their `.txt` captions under `dataset/`:

```text
dataset/
└── images/
    ├── 001.png
    ├── 001.txt
    ├── 002.jpg
    └── 002.txt
```

Everything under `dataset/` is uploaded to `/datasets/<name>` during deployment. Edit `config` in `dataset.json` to add multiple `datasets`, multiple `subsets`, regularization directories, metadata files, resolution buckets, caption processing, and other options.

Place the sample prompt file under `dataset/` and set `sample_prompts` in `training.json`:

```text
dataset/
└── sample_prompts.txt
```

```json5
{
  "sample_prompts": "sample_prompts.txt"
}
```

## Tips

### Training a LoRA from scratch

1. Put images into `dataset/images`.
2. Resize the images:

```bash
python resizer.py dataset --resolution 1024
```

3. Tag the images:

```bash
modal run tagger.py --model wd14-eva02-large
```

When `.txt` files already exist, use `--existing append|prepend|overwrite|skip` to control how they are handled.

4. Add a unified trigger word, quality tags, or fixed description:

```bash
python caption_text.py dataset --text "sks" --mode append
```

5. Configure `models.json` and `training.json`, then start training:

```bash
modal run --detach main.py
```

### Continue training from an existing LoRA

Check the parameters first:

```bash
python lora_info.py old_lora.safetensors
```

Use the old LoRA as initial weights:

```json5
{
  "args": {
    "network_weights": "/upload/old_lora.safetensors",
    "network_module": "networks.lora_anima"
  }
}
```

Put the old LoRA under `upload/` and use `/upload/<filename>`. Make sure `network_module`, `network_dim`, and `network_alpha` match the original.

To continue from the last training state:

```json5
{
  "resume": "model-state-000002"
}
```

The previous run must have saved a state file:

```json5
{
  "args": {
    "save_state": true
  }
}
```

Note: `network_weights` only loads the old weights; `resume` is the option that restores the optimizer and training progress.

### A common pitfall

- With Anima, do not enable both `cache_text_encoder_outputs` and `shuffle_caption`; pick one, otherwise training will fail.

## Deployment and Run

### Direct Run

Training usually takes a while. Add `--detach` so that the remote run continues even if the local terminal disconnects unexpectedly:

```bash
modal run --detach main.py
```

### Safer Launch

Deploy the app first:

```bash
modal deploy main.py
```

Then start training with the trigger script:

```bash
python trigger.py
```

`trigger.py` submits the run and exits immediately; the cloud training continues even if the terminal is closed. Add `--wait` to wait for the final result:

```bash
python trigger.py --wait
```

The trigger does not stream logs; it prints the result at the end. For live logs, use the dashboard link or:

```bash
modal app list
modal logs <app-id> --follow
```

### Output

Results are saved in the output volume at `/outputs/<output_name>` (`output_subdir` when set):

```text
outputs/<output_name>/
├── dataset.toml
├── logs/
├── run.json
├── summary.json
└── <output_name>.safetensors
```

List and download outputs:

```bash
modal volume ls sd-scripts-outputs
modal volume get sd-scripts-outputs /<output_name> ./
```

When `hub.json` is enabled, successful runs are uploaded to the configured HuggingFace repository.

## TensorBoard

`tensorboard_app.py` starts a TensorBoard web app that reads `/outputs` from the output volume.

```bash
# temporary use
modal serve tensorboard_app.py

# persistent deployment
modal deploy tensorboard_app.py
```

Open the Web server URL printed by the deployment to view loss curves.

## Common Directories

- `/upload/`: any files uploaded from `upload/`, including LoRA files, scripts, and configs
- `/models/<model_type>/`: model volume for base models and components
- `/datasets/<name>/`: dataset uploaded from `dataset/`
- `/outputs/<output_name>/`: training outputs

For example, after uploading `upload/lora/old_lora.safetensors`, use it for continued training with:

```json5
{
  "args": {
    "network_weights": "/upload/lora/old_lora.safetensors"
  }
}
```

