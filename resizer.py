import argparse
import os
import shutil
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


def save_image(image, path, suffix, quality):
    fmt = FORMATS.get(suffix.lower())
    if fmt is None:
        return
    if fmt == "JPEG" and image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    params = {}
    if fmt == "JPEG":
        params = {"quality": quality, "optimize": True, "progressive": True}
    elif fmt == "WEBP":
        params = {"quality": quality, "method": 6}
    elif fmt == "PNG":
        params = {"optimize": True}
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


def main():
    parser = argparse.ArgumentParser(description="按目标分辨率等比缩小数据集图片")
    parser.add_argument("path", nargs="?", default="dataset", help="图片文件或目录")
    parser.add_argument("--resolution", default="1024", help="目标分辨率，例如 1024 或 1024x1024")
    parser.add_argument("--output", default="", help="输出目录，留空则原地覆盖")
    parser.add_argument("--quality", type=int, default=95, help="JPEG/WebP 质量")
    parser.add_argument("--dry-run", action="store_true", help="只显示变更，不写入")
    parser.add_argument("--no-recursive", action="store_true", help="不递归子目录")
    args = parser.parse_args()

    target_width, target_height = parse_resolution(args.resolution)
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

    print(f"图片目录: {source_root.resolve()}")
    print(f"目标分辨率: {target_width}x{target_height}")
    print(f"找到图片: {len(images)} 张")
    print("开始处理，按 Ctrl+C 可中断。", flush=True)

    resized = 0
    skipped = 0
    failed = 0
    saved_bytes = 0

    for index, image_path in enumerate(images, 1):
        if index % 10 == 0 or index == len(images):
            print(f"进度: {index}/{len(images)}", flush=True)
        if output_root is not None and output_root.is_dir() and output_root.resolve() in image_path.resolve().parents:
            continue
        try:
            with Image.open(image_path) as image:
                image = ImageOps.exif_transpose(image)
                width, height = image.size
                if width <= target_width and height <= target_height:
                    skipped += 1
                    continue

                ratio = min(target_width / width, target_height / height)
                new_width = min(target_width, max(1, round(width * ratio)))
                new_height = min(target_height, max(1, round(height * ratio)))
                if new_width == width and new_height == height:
                    skipped += 1
                    continue

                if args.dry_run:
                    print(f"{image_path}: {width}x{height} -> {new_width}x{new_height}")
                    resized += 1
                    continue

                if output_root is not None:
                    destination = relative_output_path(source_root, image_path, output_root)
                else:
                    destination = image_path
                destination.parent.mkdir(parents=True, exist_ok=True)

                resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                old_size = image_path.stat().st_size
                save_image(resized_image, destination, destination.suffix, quality)
                new_size = destination.stat().st_size
                saved_bytes += max(0, old_size - new_size)
                resized += 1

                if output_root is not None:
                    caption = image_path.with_suffix(".txt")
                    if caption.exists():
                        shutil.copy2(caption, destination.with_suffix(".txt"))
        except Exception as e:
            failed += 1
            print(f"失败: {image_path}: {e}")

    action = "将调整" if args.dry_run else "已调整"
    print(
        f"{action} {resized} 张，跳过 {skipped} 张（未超过目标分辨率），失败 {failed} 张，"
        f"节省约 {saved_bytes / 1024 / 1024:.1f} MB。"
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
