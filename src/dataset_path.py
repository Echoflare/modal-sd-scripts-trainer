from pathlib import Path


def resolve_dataset_path(value="", root="dataset"):
    root_path = Path(root)
    if not value:
        target = root_path
    else:
        candidate = Path(value)
        if candidate.is_absolute():
            try:
                relative = candidate.resolve().relative_to(root_path.resolve())
            except ValueError as e:
                raise ValueError("路径必须位于 dataset/ 内。") from e
            target = root_path / relative
        else:
            if candidate.parts and candidate.parts[0] == "dataset":
                candidate = Path(*candidate.parts[1:])
            target = root_path / candidate

    try:
        target.resolve().relative_to(root_path.resolve())
    except ValueError as e:
        raise ValueError("路径必须位于 dataset/ 内。") from e

    return target
