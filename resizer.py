import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from src.dataset_path import resolve_dataset_path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".bmp": "BMP",
}
TARGET_SUFFIXES = {
    "jpg": ".jpg",
    "jpeg": ".jpg",
    "png": ".png",
    "webp": ".webp",
    "bmp": ".bmp",
}


def parse_resolution(value):
    text = str(value).lower().replace("*", "x").strip()
    if "x" in text:
        width, height = text.split("x", 1)
        width, height = int(width), int(height)
    else:
        width = height = int(text)
    if width <= 0 or height <= 0:
        raise ValueError("分辨率必须大于 0")
    return width, height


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


def save_image(image, path, suffix, quality, fast=False):
    fmt = FORMATS.get(suffix.lower())
    if fmt is None:
        return
    if fmt == "JPEG" and image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    params = {}
    if fmt == "JPEG":
        params = {"quality": quality}
        if not fast:
            params.update({"optimize": True, "progressive": True})
    elif fmt == "WEBP":
        params = {"quality": quality, "method": 2 if fast else 6}
    elif fmt == "PNG":
        params = {} if fast else {"optimize": True}
    icc_profile = image.info.get("icc_profile")
    if icc_profile and fmt in ("JPEG", "PNG", "WEBP"):
        params["icc_profile"] = icc_profile

    temp_path = path.with_name(f"{path.stem}.__resize_tmp{path.suffix}")
    image.save(temp_path, format=fmt, **params)
    os.replace(temp_path, path)


def relative_output_path(source_root, source_file, output_root):
    source_root = Path(source_root)
    if source_root.is_file():
        return Path(output_root) / source_file.name
    return Path(output_root) / source_file.relative_to(source_root)


def process_image(task):
    (
        image_path,
        source_root,
        output_root,
        target_width,
        target_height,
        target_suffix,
        quality,
        dry_run,
        fast,
        skip_convert_no_resize,
        keep_original,
    ) = task
    image_path = Path(image_path)
    source_root = Path(source_root)
    output_root = Path(output_root) if output_root is not None else None
    source_suffix = image_path.suffix.lower()
    needs_convert = bool(target_suffix) and source_suffix != target_suffix

    if output_root is not None and output_root.is_dir() and output_root.resolve() in image_path.resolve().parents:
        return {"status": "skipped", "path": str(image_path)}

    try:
        with Image.open(image_path) as image:
            try:
                transposed = ImageOps.exif_transpose(image, in_place=True)
                if transposed is not None:
                    image = transposed
            except TypeError:
                image = ImageOps.exif_transpose(image)
            width, height = image.size
            needs_resize = width > target_width or height > target_height

            if not needs_resize and not needs_convert:
                return {"status": "skipped", "path": str(image_path)}
            if not needs_resize and skip_convert_no_resize:
                return {"status": "skipped", "path": str(image_path)}

            if needs_resize:
                ratio = min(target_width / width, target_height / height)
                new_width = min(target_width, max(1, round(width * ratio)))
                new_height = min(target_height, max(1, round(height * ratio)))
            else:
                new_width, new_height = width, height

            if dry_run:
                return {
                    "status": "processed",
                    "path": str(image_path),
                    "old": (width, height),
                    "new": (new_width, new_height),
                    "resized": needs_resize,
                    "converted": needs_convert,
                    "saved": 0,
                }

            if output_root is not None:
                destination = relative_output_path(source_root, image_path, output_root)
            else:
                destination = image_path
            if needs_convert:
                destination = destination.with_suffix(target_suffix)
            destination.parent.mkdir(parents=True, exist_ok=True)

            if needs_resize:
                output_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            else:
                output_image = image
            old_size = image_path.stat().st_size
            save_image(output_image, destination, destination.suffix, quality, fast=fast)
            new_size = destination.stat().st_size
            saved_bytes = max(0, old_size - new_size)

            if output_root is not None:
                caption = image_path.with_suffix(".txt")
                if caption.exists():
                    shutil.copy2(caption, destination.with_suffix(".txt"))

            if (
                output_root is None
                and needs_convert
                and not keep_original
                and image_path.resolve() != destination.resolve()
            ):
                image_path.unlink()

            return {
                "status": "processed",
                "path": str(image_path),
                "old": (width, height),
                "new": (new_width, new_height),
                "resized": needs_resize,
                "converted": needs_convert,
                "saved": saved_bytes,
            }
    except Exception as e:
        return {"status": "failed", "path": str(image_path), "error": str(e)}


def main():
    parser = argparse.ArgumentParser(description="按目标分辨率等比缩小并转换图片格式")
    parser.add_argument("path", nargs="?", default="dataset", help="图片文件或目录")
    parser.add_argument("--resolution", default="1024", help="目标分辨率，例如 1024 或 1024x1024")
    parser.add_argument("--output", default="", help="输出目录，留空则原地覆盖")
    parser.add_argument("--format", choices=["", "jpg", "jpeg", "png", "webp", "bmp"], default="", help="转换到的目标格式")
    parser.add_argument("--skip-convert-no-resize", action="store_true", help="无需缩放时跳过格式转换")
    parser.add_argument("--keep-original", action="store_true", help="原地转换时保留原文件")
    parser.add_argument("--quality", type=int, default=95, help="JPEG/WebP 质量")
    parser.add_argument("--workers", type=int, default=0, help="并行进程数，0 为自动")
    parser.add_argument("--fast", action="store_true", help="使用更快的编码设置")
    parser.add_argument("--dry-run", action="store_true", help="只显示变更，不写入")
    parser.add_argument("--no-recursive", action="store_true", help="不递归子目录")
    args = parser.parse_args()

    target_width, target_height = parse_resolution(args.resolution)
    target_suffix = TARGET_SUFFIXES.get(args.format, "")
    try:
        source_root = resolve_dataset_path(args.path)
        output_root = resolve_dataset_path(args.output) if args.output else None
    except ValueError as e:
        print(e)
        return 1
    recursive = not args.no_recursive
    quality = max(1, min(100, int(args.quality)))

    print(f"扫描图片: {source_root.resolve()}", flush=True)
    images = collect_images(source_root, recursive=recursive)
    if not images:
        print(f"没有找到图片: {source_root}")
        return 1

    if output_root is not None and source_root.is_dir():
        if output_root.resolve() == source_root.resolve():
            print("输出目录不能与输入目录相同；原地覆盖请省略 --output。")
            return 1

    workers = args.workers if args.workers > 0 else min(4, os.cpu_count() or 1)
    workers = max(1, min(workers, len(images)))
    if args.dry_run:
        workers = 1

    print(f"图片目录: {source_root.resolve()}")
    print(f"目标分辨率: {target_width}x{target_height}")
    print(f"目标格式: {target_suffix.lstrip('.') or '保持原格式'}")
    print(f"找到图片: {len(images)} 张")
    print(f"并行数: {workers}")
    print("开始处理，按 Ctrl+C 可中断。", flush=True)

    processed = 0
    resized = 0
    converted = 0
    skipped = 0
    failed = 0
    saved_bytes = 0

    tasks = [
        (
            str(image_path),
            str(source_root),
            str(output_root) if output_root is not None else None,
            target_width,
            target_height,
            target_suffix,
            quality,
            args.dry_run,
            args.fast,
            args.skip_convert_no_resize,
            args.keep_original,
        )
        for image_path in images
    ]

    def handle(result, index):
        nonlocal processed, resized, converted, skipped, failed, saved_bytes
        if result["status"] == "processed":
            processed += 1
            if result.get("resized"):
                resized += 1
            if result.get("converted"):
                converted += 1
            saved_bytes += result.get("saved", 0)
            if args.dry_run:
                old = result["old"]
                new = result["new"]
                suffix = Path(result["path"]).suffix
                target = target_suffix if result.get("converted") else suffix
                print(f"{result['path']}: {old[0]}x{old[1]} -> {new[0]}x{new[1]} {target}")
        elif result["status"] == "skipped":
            skipped += 1
        else:
            failed += 1
            print(f"失败: {result['path']}: {result.get('error', '')}")
        if index % 10 == 0 or index == len(tasks):
            print(f"进度: {index}/{len(tasks)}", flush=True)

    if workers == 1:
        for index, task in enumerate(tasks, 1):
            handle(process_image(task), index)
    else:
        executor = None
        try:
            executor = ProcessPoolExecutor(max_workers=workers)
            print("并行模式: 进程", flush=True)
        except Exception as e:
            print(f"进程池不可用，改用线程池: {e}", flush=True)
            executor = ThreadPoolExecutor(max_workers=workers)
            print("并行模式: 线程", flush=True)
        with executor:
            for index, result in enumerate(executor.map(process_image, tasks), 1):
                handle(result, index)

    action = "将处理" if args.dry_run else "已处理"
    print(
        f"{action} {processed} 张：缩放 {resized} 张，转换 {converted} 张，"
        f"跳过 {skipped} 张，失败 {failed} 张，节省约 {saved_bytes / 1024 / 1024:.1f} MB。"
    )
    if output_root is not None:
        print(f"输出目录: {output_root.resolve()}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已中断。")
        raise SystemExit(130)
