import argparse
import shutil
from datetime import datetime
from pathlib import Path

from src.caption_merge import merge_caption
from src.dataset_path import resolve_dataset_path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def collect_images(root, recursive=True):
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() in IMAGE_EXTENSIONS else []
    if not root.exists():
        return []
    iterator = root.rglob("*") if recursive else root.glob("*")
    images = []
    for path in iterator:
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)
    return sorted(images)


def read_text(path):
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def backup_caption(caption_path, source_root, backup_root):
    if not caption_path.exists():
        return
    if source_root.is_file():
        rel_path = Path(caption_path.name)
    else:
        rel_path = caption_path.relative_to(source_root)
    destination = backup_root / rel_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(caption_path, destination)


def main():
    parser = argparse.ArgumentParser(description="给数据集中所有图片追加、前置或覆盖 caption 文本")
    parser.add_argument("path", nargs="?", default="dataset", help="图片文件或目录")
    parser.add_argument("--text", default="", help="要写入的文本")
    parser.add_argument("--text-file", default="", help="从文件读取要写入的文本")
    parser.add_argument("--mode", choices=["append", "prepend", "overwrite"], default="append", help="append、prepend 或 overwrite")
    parser.add_argument("--separator", default="\n\n", help="append/prepend 的分隔符，默认空行")
    parser.add_argument("--dry-run", action="store_true", help="只显示变更，不写入")
    parser.add_argument("--no-recursive", action="store_true", help="不递归子目录")
    parser.add_argument("--backup", action="store_true", help="覆盖前备份原 caption")
    args = parser.parse_args()

    if args.text and args.text_file:
        parser.error("--text 和 --text-file 只能使用一个")
    if args.text_file:
        text = read_text(Path(args.text_file))
    else:
        text = args.text
    text = text.strip()
    if not text:
        parser.error("必须提供 --text 或 --text-file")

    try:
        source_root = resolve_dataset_path(args.path)
    except ValueError as e:
        print(e)
        return 1

    images = collect_images(source_root, recursive=not args.no_recursive)
    if not images:
        print(f"没有找到图片: {source_root}")
        return 1

    backup_root = None
    if args.backup and not args.dry_run:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = source_root if source_root.is_dir() else source_root.parent
        backup_root = base / ".caption_backups" / stamp

    counts = {"written": 0, "appended": 0, "prepended": 0, "overwritten": 0, "unchanged": 0, "failed": 0}
    shown = 0

    for image_path in images:
        try:
            caption_path = image_path.with_suffix(".txt")
            old_text = read_text(caption_path)
            new_text, status = merge_caption(old_text, text, args.mode, args.separator)
            counts[status] = counts.get(status, 0) + 1

            if args.dry_run:
                if shown < 10:
                    print(f"[{status}] {image_path}")
                    shown += 1
                continue

            if status in {"written", "appended", "prepended", "overwritten"}:
                if backup_root is not None:
                    backup_caption(caption_path, source_root, backup_root)
                caption_path.parent.mkdir(parents=True, exist_ok=True)
                caption_path.write_text(new_text, encoding="utf-8")
        except Exception as e:
            counts["failed"] += 1
            print(f"失败: {image_path}: {e}")

    action = "将处理" if args.dry_run else "已处理"
    print(
        f"{action} {len(images)} 张：新建 {counts['written']}，追加 {counts['appended']}，"
        f"前置 {counts['prepended']}，覆盖 {counts['overwritten']}，未变更 {counts['unchanged']}，失败 {counts['failed']}。"
    )
    if backup_root is not None and backup_root.exists():
        print(f"原 caption 已备份到: {backup_root.resolve()}")
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
