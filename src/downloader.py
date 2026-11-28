import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlparse


def _url_name(url):
    path = unquote(urlparse(url).path)
    name = Path(path).name
    return name or "download"


def _spec_name(spec, default_name=None):
    name = spec.get("name") or default_name
    if not name and spec.get("url"):
        name = _url_name(spec["url"])
    if not name and spec.get("path"):
        name = Path(spec["path"]).name
    return name


def _spec_is_empty(spec):
    if not spec:
        return True
    if isinstance(spec, str):
        return not spec.strip()
    return not any(spec.get(key) for key in ("url", "repo", "path", "name"))


def resolve_base_path(root, spec):
    if not spec:
        raise ValueError("models.json 中的 base 未配置")
    if isinstance(spec, str):
        path = Path(spec)
        return path if path.is_absolute() else Path(root) / path
    name = _spec_name(spec)
    if not name:
        raise ValueError("models.json 中的 base 缺少 name")
    return Path(root) / "base" / name


def resolve_component_path(root, spec):
    if not spec:
        return None
    if isinstance(spec, str):
        path = Path(spec)
        return path if path.is_absolute() else Path(root) / path
    name = _spec_name(spec)
    if not name:
        return None
    return Path(root) / "components" / name


class FileStore:
    def __init__(self, token=None, aria2_args=None):
        self.token = token
        self.aria2_args = aria2_args or [
            "--console-log-level=error",
            "-c",
            "-x",
            "16",
            "-s",
            "16",
            "-k",
            "1M",
        ]

    def ensure(self, spec, target_dir, default_name=None):
        if _spec_is_empty(spec):
            return None

        if isinstance(spec, str):
            path = Path(spec)
            if not path.is_absolute():
                path = Path(target_dir) / spec
            if not path.exists():
                raise FileNotFoundError(f"本地文件不存在: {path}")
            print(f"已存在: {path}")
            return path

        target_dir = Path(target_dir)
        name = _spec_name(spec, default_name)
        if not name:
            raise ValueError(f"无法确定文件名: {spec}")

        target = target_dir / name
        if target.exists() and (target.is_dir() or target.stat().st_size > 0):
            print(f"已存在: {target}")
            return target

        target.parent.mkdir(parents=True, exist_ok=True)

        if spec.get("url"):
            self._download_url(spec["url"], target)
        elif spec.get("repo") and spec.get("path"):
            self._download_hub(spec, target)
        else:
            raise ValueError(f"文件配置不完整: {spec}")

        if not target.exists() or target.stat().st_size == 0:
            raise RuntimeError(f"下载失败: {target}")

        return target

    def _download_url(self, url, target):
        print(f"下载: {url} -> {target}")
        cmd = [
            "aria2c",
            *self.aria2_args,
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            "-d",
            str(target.parent),
            "-o",
            target.name,
            url,
        ]
        result = subprocess.run(cmd)
        if result.returncode != 0:
            if target.exists():
                target.unlink()
            raise RuntimeError(f"aria2c 下载失败 ({result.returncode}): {url}")

    def _download_hub(self, spec, target):
        from huggingface_hub import hf_hub_download

        repo_id = spec["repo"]
        filename = spec["path"]
        repo_type = spec.get("repo_type", "model")
        print(f"下载: {repo_id}/{filename} ({repo_type}) -> {target}")
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type=repo_type,
            local_dir=str(target.parent),
            token=self.token,
        )
        local_path = Path(local_path)
        if local_path.resolve() != target.resolve():
            if target.exists():
                target.unlink()
            shutil.move(str(local_path), str(target))


def prepare_models(models_cfg, root, token=None, aria2_args=None):
    root = Path(root)
    store = FileStore(token=token, aria2_args=aria2_args)

    base = models_cfg.get("base")
    if isinstance(base, str):
        base_path = resolve_base_path(root, base)
        if not base_path.exists():
            raise FileNotFoundError(f"底模不存在: {base_path}")
    else:
        base_path = store.ensure(base, root / "base")
    if base_path is None:
        raise ValueError("models.json 中的 base 未配置")
    print(f"底模: {base_path}")

    components = models_cfg.get("components", {})
    for key, spec in components.items():
        if _spec_is_empty(spec):
            continue
        if isinstance(spec, str):
            path = resolve_component_path(root, spec)
            if not path.exists():
                raise FileNotFoundError(f"组件 {key} 不存在: {path}")
            print(f"组件 {key}: {path}")
            continue
        path = store.ensure(spec, root / "components", default_name=f"{key}.safetensors")
        print(f"组件 {key}: {path}")


def download_extra_files(files_cfg, root, token=None, aria2_args=None):
    root = Path(root)
    store = FileStore(token=token, aria2_args=aria2_args)

    for dest, items in files_cfg.get("public_files", {}).items():
        target_dir = root / dest if dest and dest != "." else root
        for item in items:
            store.ensure(item, target_dir)

    for dest, items in files_cfg.get("private_files", {}).items():
        target_dir = root / dest if dest and dest != "." else root
        for item in items:
            store.ensure(item, target_dir)

