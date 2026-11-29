import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path

from src.dataset_path import resolve_dataset_path


def collect_captions(root, recursive=True):
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() == ".txt" else []
    if not root.exists():
        return []
    iterator = root.rglob("*.txt") if recursive else root.glob("*.txt")
    captions = []
    for path in iterator:
        if not path.is_file():
            continue
        if ".caption_backups" in path.parts:
            continue
        captions.append(path)
    return sorted(captions)


def backup_caption(path, source_root, backup_root):
    if source_root.is_file():
        relative = Path(path.name)
    else:
        relative = path.relative_to(source_root)
    destination = backup_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, destination)


def replace_text(text, find, replacement, mode, ignore_case):
    if mode == "text":
        if not ignore_case:
            count = text.count(find)
            return text.replace(find, replacement), count
        pattern = re.compile(re.escape(find), re.IGNORECASE)
        return pattern.subn(lambda match: replacement, text)

    flags = re.IGNORECASE if ignore_case else 0
    pattern = re.compile(find, flags)
    return pattern.subn(replacement, text)


def main():
    parser = argparse.ArgumentParser(description="批量替换 caption 字段")
    parser.add_argument("find", help="要查找的内容")
    parser.add_argument("replace", help="替换后的内容")
    parser.add_argument("path", nargs="?", default="dataset", help="caption 文件或目录")
    parser.add_argument("--mode", choices=["text", "regex"], default="text", help="查找模式：text 或 regex")
    parser.add_argument("--ignore-case", action="store_true", help="忽略大小写")
    parser.add_argument("--dry-run", action="store_true", help="只显示变更，不写入")
    parser.add_argument("--backup", action="store_true", help="替换前备份原 caption")
    parser.add_argument("--no-recursive", action="store_true", help="不递归子目录")
    args = parser.parse_args()

    if not args.find:
        parser.error("查找内容不能为空")

    try:
        source_root = resolve_dataset_path(args.path)
    except ValueError as e:
        print(e)
        return 1

    captions = collect_captions(source_root, recursive=not args.no_recursive)
    if not captions:
        print(f"没有找到 caption 文件: {source_root}")
        return 1

    backup_root = None
    if args.backup and not args.dry_run:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = source_root if source_root.is_dir() else source_root.parent
        backup_root = base / ".caption_backups" / stamp

    changed_files = 0
    changed_count = 0
    failed = 0

    for path in captions:
        try:
            text = path.read_text(encoding="utf-8")
            new_text, count = replace_text(
                text,
                args.find,
                args.replace,
                args.mode,
                args.ignore_case,
            )
            if count <= 0 or new_text == text:
                continue
            changed_files += 1
            changed_count += count
            print(f"{path}: {count}")
            if args.dry_run:
                continue
            if backup_root is not None:
                backup_caption(path, source_root, backup_root)
            path.write_text(new_text, encoding="utf-8")
        except Exception as e:
            failed += 1
            print(f"失败: {path}: {e}")

    action = "将修改" if args.dry_run else "已修改"
    print(f"{action} {changed_files} 个文件，替换 {changed_count} 处，失败 {failed} 个。")
    if backup_root is not None and backup_root.exists():
        print(f"原 caption 已备份到: {backup_root.resolve()}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
