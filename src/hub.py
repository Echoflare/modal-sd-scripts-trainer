from pathlib import Path


def _repo_url(repo_id, repo_type):
    if repo_type == "dataset":
        return f"https://huggingface.co/datasets/{repo_id}"
    if repo_type == "space":
        return f"https://huggingface.co/spaces/{repo_id}"
    return f"https://huggingface.co/{repo_id}"


def upload_output(output_dir, hub_cfg, tokens_cfg, output_name):
    hub_cfg = hub_cfg or {}
    if not hub_cfg.get("enabled", False):
        return {"enabled": False, "status": "disabled"}

    repo_id = str(hub_cfg.get("repo_id") or "").strip()
    if not repo_id:
        message = "hub.json 已启用，但 repo_id 为空"
        print(message)
        if hub_cfg.get("fail_on_error", False):
            raise ValueError(message)
        return {"enabled": True, "status": "skipped", "error": message}

    token = str((tokens_cfg or {}).get("huggingface_token") or "").strip()
    if not token:
        message = "上传 HuggingFace 需要 tokens.json 中的 huggingface_token"
        print(message)
        if hub_cfg.get("fail_on_error", False):
            raise ValueError(message)
        return {"enabled": True, "status": "skipped", "error": message}

    from huggingface_hub import HfApi

    repo_type = str(hub_cfg.get("repo_type", "model") or "model")
    private = bool(hub_cfg.get("private", True))
    path_in_repo = str(hub_cfg.get("path_in_repo") or "").strip() or None
    allow_patterns = hub_cfg.get("allow_patterns") or None
    ignore_patterns = hub_cfg.get("ignore_patterns") or None
    commit_message = str(hub_cfg.get("commit_message") or "").strip() or f"Upload {output_name}"
    api = HfApi(token=token)

    try:
        if hub_cfg.get("create_if_missing", True):
            api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True, token=token)

        print(f"上传到 HuggingFace: {repo_id} ({repo_type})")
        api.upload_folder(
            repo_id=repo_id,
            folder_path=str(Path(output_dir)),
            repo_type=repo_type,
            path_in_repo=path_in_repo,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            commit_message=commit_message,
            token=token,
        )
        url = _repo_url(repo_id, repo_type)
        print(f"上传完成: {url}")
        return {"enabled": True, "status": "uploaded", "url": url, "repo_id": repo_id, "repo_type": repo_type}
    except Exception as e:
        message = f"上传失败: {e}"
        print(message)
        if hub_cfg.get("fail_on_error", False):
            raise
        return {"enabled": True, "status": "failed", "error": message}
