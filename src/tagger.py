import csv
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps


KAOMOJIS = {
    "0_0",
    "(o)_(o)",
    "+_+",
    "+_-",
    "._.",
    "<o>_<o",
    "<|>_<|>",
    "=_=",
    ">_<",
    "3_3",
    "6_9",
    ">_o",
    "@_@",
    "^_^",
    "o_o",
    "u_u",
    "x_x",
    "|_|",
    "||_||",
}


class WD14Tagger:
    def __init__(
        self,
        repo_id,
        model_dir,
        general_threshold=0.35,
        character_threshold=0.85,
        remove_underscore=True,
        character_first=True,
        use_rating_tag=False,
        undesired_tags=None,
        prefix="",
        suffix="",
        device="cpu",
        token=None,
    ):
        self.repo_id = repo_id
        self.model_dir = Path(model_dir)
        self.device = device
        self.token = token
        self.general_threshold = float(general_threshold)
        self.character_threshold = float(character_threshold)
        self.remove_underscore = bool(remove_underscore)
        self.character_first = bool(character_first)
        self.use_rating_tag = bool(use_rating_tag)
        self.prefix = str(prefix or "").strip().rstrip(",")
        self.suffix = str(suffix or "").strip().rstrip(",")
        self.undesired_tags = set()
        for tag in undesired_tags or []:
            tag = str(tag).strip()
            if not tag:
                continue
            self.undesired_tags.add(tag)
            if self.remove_underscore:
                self.undesired_tags.add(tag.replace("_", " "))

        self.model_path = self.model_dir / "model.onnx"
        self.labels_path = self.model_dir / "selected_tags.csv"
        self._ensure_files()

        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if self.device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        shape = input_meta.shape
        self.nhwc = len(shape) == 4 and shape[-1] == 3
        if self.nhwc:
            size = shape[1]
        elif len(shape) == 4 and shape[1] == 3:
            size = shape[2]
        else:
            size = 448
        self.target_size = size if isinstance(size, int) else 448
        self.fixed_batch = isinstance(shape[0], int) and shape[0] == 1
        self._load_labels()

    def _ensure_files(self):
        if self.model_path.exists() and self.labels_path.exists():
            return
        self.model_dir.mkdir(parents=True, exist_ok=True)
        hf_hub_download(repo_id=self.repo_id, filename="model.onnx", local_dir=str(self.model_dir), token=self.token)
        hf_hub_download(repo_id=self.repo_id, filename="selected_tags.csv", local_dir=str(self.model_dir), token=self.token)
        if not self.model_path.exists() or not self.labels_path.exists():
            raise FileNotFoundError(f"打标模型文件缺失: {self.model_dir}")

    def _load_labels(self):
        self.tag_names = []
        self.rating_indices = []
        self.general_indices = []
        self.character_indices = []

        with open(self.labels_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row["name"]
                category = int(row["category"])
                index = len(self.tag_names)
                self.tag_names.append(name)
                if category == 9:
                    self.rating_indices.append(index)
                elif category == 0:
                    self.general_indices.append(index)
                elif category == 4:
                    self.character_indices.append(index)

    def _tag_name(self, name):
        if self.remove_underscore and name not in KAOMOJIS:
            return name.replace("_", " ")
        return name

    def prepare_image(self, image):
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            canvas.alpha_composite(rgba)
            image = canvas.convert("RGB")
        elif image.mode != "RGB":
            image = image.convert("RGB")

        width, height = image.size
        side = max(width, height)
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(image, ((side - width) // 2, (side - height) // 2))
        if side != self.target_size:
            canvas = canvas.resize((self.target_size, self.target_size), Image.Resampling.BICUBIC)

        array = np.asarray(canvas, dtype=np.float32)
        return array[:, :, ::-1]

    def _format_tags(self, probs):
        general = []
        for index in self.general_indices:
            score = float(probs[index])
            if score >= self.general_threshold:
                general.append((self._tag_name(self.tag_names[index]), score))
        general.sort(key=lambda item: item[1], reverse=True)

        character = []
        for index in self.character_indices:
            score = float(probs[index])
            if score >= self.character_threshold:
                character.append((self._tag_name(self.tag_names[index]), score))
        character.sort(key=lambda item: item[1], reverse=True)

        rating = ""
        if self.rating_indices:
            best = max(self.rating_indices, key=lambda index: float(probs[index]))
            rating = self._tag_name(self.tag_names[best])

        tags = []
        if self.character_first:
            tags.extend([name for name, _ in character])
            tags.extend([name for name, _ in general])
        else:
            tags.extend([name for name, _ in general])
            tags.extend([name for name, _ in character])

        if self.use_rating_tag and rating:
            tags.append(rating)
        if self.prefix:
            tags.insert(0, self.prefix)
        if self.suffix:
            tags.append(self.suffix)

        tags = [tag for tag in tags if tag and tag not in self.undesired_tags]
        return ", ".join(tags)

    def predict_batch(self, arrays):
        if not arrays:
            return []
        if self.fixed_batch:
            results = []
            for array in arrays:
                batch = np.expand_dims(array, axis=0)
                if not self.nhwc:
                    batch = batch.transpose(0, 3, 1, 2)
                preds = self.session.run(None, {self.input_name: batch})[0]
                results.append(self._format_tags(preds[0]))
            return results

        batch = np.stack(arrays)
        if not self.nhwc:
            batch = batch.transpose(0, 3, 1, 2)
        preds = self.session.run(None, {self.input_name: batch})[0]
        return [self._format_tags(row) for row in preds]


def tag_images(root, rel_paths, tagger, batch_size=8):
    root = Path(root)
    batch_size = max(1, int(batch_size))
    results = {}
    arrays = []
    names = []

    def flush():
        if not arrays:
            return
        texts = tagger.predict_batch(arrays)
        for name, text in zip(names, texts):
            results[name] = text
        arrays.clear()
        names.clear()

    for index, rel_path in enumerate(rel_paths, 1):
        path = root / rel_path
        try:
            with Image.open(path) as image:
                arrays.append(tagger.prepare_image(image))
            names.append(rel_path)
        except Exception as e:
            print(f"跳过无法读取的图片: {rel_path}: {e}")
            continue

        if len(arrays) >= batch_size:
            flush()
            print(f"已打标: {index}/{len(rel_paths)}")

    flush()
    return results
