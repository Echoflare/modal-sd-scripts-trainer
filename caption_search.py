import argparse
from pathlib import Path

from src.dataset_path import resolve_dataset_path


def collect_captions(root, recursive=True):
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() == ".txt" else []
    if not root.exists():
        return []
    iterator = root.rglob("*.txt") if recursive else root.glob("*.txt")
    return sorted(path for path in iterator if path.is_file())


def count_matches(text, query, case_sensitive=False, whole_tag=False):
    if whole_tag:
        tags = [tag.strip() for tag in text.replace("\n", ",").split(",")]
        if case_sensitive:
            return sum(1 for tag in tags if tag == query)
        target = query.casefold()
        return sum(1 for tag in tags if tag.casefold() == target)

    if case_sensitive:
        return text.count(query)
    return text.casefold().count(query.casefold())


def main():
    parser = argparse.ArgumentParser(description="在 caption 文本中搜索字段并统计数量")
    parser.add_argument("query", help="要搜索的字段")
    parser.add_argument("path", nargs="?", default="dataset", help="caption 文件或目录")
    parser.add_argument("--case-sensitive", action="store_true", help="区分大小写")
    parser.add_argument("--whole-tag", action="store_true", help="只匹配完整的逗号分隔字段")
    parser.add_argument("--no-recursive", action="store_true", help="不递归子目录")
    args = parser.parse_args()

    query = args.query.strip()
    if not query:
        parser.error("搜索字段不能为空")

    try:
        root = resolve_dataset_path(args.path)
    except ValueError as e:
        print(e)
        return 1

    captions = collect_captions(root, recursive=not args.no_recursive)
    if not captions:
        print(f"没有找到 caption 文件: {root}")
        return 1

    matched_files = 0
    matched_count = 0
    for path in captions:
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as e:
            print(f"读取失败: {path}: {e}")
            continue
        count = count_matches(text, query, case_sensitive=args.case_sensitive, whole_tag=args.whole_tag)
        if count <= 0:
            continue
        matched_files += 1
        matched_count += count
        display = path.relative_to(root) if root.is_dir() else Path(path.name)
        print(f"{display}: {count}")

    print(f"完成: 匹配 {matched_files} 个文件，共 {matched_count} 处。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
