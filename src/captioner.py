from pathlib import Path

from huggingface_hub import snapshot_download
from PIL import Image, ImageOps


class CaptionGenerator:
    def __init__(
        self,
        backend,
        repo_id,
        model_dir,
        device="cpu",
        prompt="",
        max_new_tokens=256,
        num_beams=3,
        do_sample=False,
        temperature=0.6,
        top_p=0.9,
        token=None,
    ):
        self.backend = backend
        self.repo_id = repo_id
        self.model_dir = Path(model_dir)
        self.device = device
        self.prompt = str(prompt or "").strip()
        self.max_new_tokens = int(max_new_tokens or 256)
        self.num_beams = int(num_beams or 1)
        self.do_sample = bool(do_sample)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.token = token
        self._ensure_model()
        self._load_model()

    def _ensure_model(self):
        self.model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=self.repo_id,
            local_dir=str(self.model_dir),
            token=self.token,
        )

    def _load_model(self):
        import torch
        from transformers import AutoProcessor

        self.torch = torch
        if self.device == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32

        self.processor = AutoProcessor.from_pretrained(str(self.model_dir), trust_remote_code=True)

        if self.backend == "florence2":
            from transformers import AutoModelForCausalLM

            self.prompt = self.prompt or "<MORE_DETAILED_CAPTION>"
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.model_dir),
                trust_remote_code=True,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            ).to(self.device)
        elif self.backend == "joycaption":
            from transformers import LlavaForConditionalGeneration

            self.prompt = self.prompt or "Write a long descriptive caption for this image in a formal tone."
            self.model = LlavaForConditionalGeneration.from_pretrained(
                str(self.model_dir),
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            ).to(self.device)
        elif self.backend == "qwen25_vl":
            from transformers import Qwen2_5_VLForConditionalGeneration

            self.prompt = self.prompt or "Describe this image in detail."
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(self.model_dir),
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            ).to(self.device)
        else:
            raise ValueError(f"未知的自然语言打标后端: {self.backend}")

        self.model.eval()

    def _generation_kwargs(self):
        kwargs = {"max_new_tokens": self.max_new_tokens, "use_cache": True}
        if self.do_sample:
            kwargs.update(
                {
                    "do_sample": True,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                }
            )
        else:
            kwargs["do_sample"] = False
        return kwargs

    def _generate_florence(self, image):
        inputs = self.processor(text=self.prompt, images=image, return_tensors="pt")
        inputs = inputs.to(self.device, self.dtype)
        with self.torch.inference_mode():
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                num_beams=self.num_beams,
                **self._generation_kwargs(),
            )
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        try:
            parsed = self.processor.post_process_generation(
                generated_text,
                task=self.prompt,
                image_size=(image.width, image.height),
            )
            return parsed.get(self.prompt, generated_text)
        except Exception:
            return generated_text

    def _generate_joycaption(self, image):
        convo = [
            {"role": "system", "content": "You are a helpful image captioner."},
            {"role": "user", "content": self.prompt},
        ]
        convo_string = self.processor.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[convo_string], images=[image], return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        kwargs = self._generation_kwargs()
        if self.do_sample:
            kwargs["top_k"] = None
        with self.torch.inference_mode():
            generated_ids = self.model.generate(**inputs, **kwargs)[0]
        generated_ids = generated_ids[inputs["input_ids"].shape[1]:]
        return self.processor.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    def _generate_qwen(self, image):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt").to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with self.torch.inference_mode():
            generated_ids = self.model.generate(**inputs, **self._generation_kwargs())
        generated_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    def generate(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        if self.backend == "florence2":
            text = self._generate_florence(image)
        elif self.backend == "joycaption":
            text = self._generate_joycaption(image)
        else:
            text = self._generate_qwen(image)
        return " ".join(str(text).split())


def caption_images(root, rel_paths, generator, prefix="", suffix=""):
    root = Path(root)
    prefix = str(prefix or "").strip().rstrip(",")
    suffix = str(suffix or "").strip().rstrip(",")
    results = {}

    for index, rel_path in enumerate(rel_paths, 1):
        try:
            with Image.open(root / rel_path) as image:
                caption = generator.generate(image)
        except Exception as e:
            print(f"跳过无法描述的图片: {rel_path}: {e}")
            continue

        parts = []
        if prefix:
            parts.append(prefix)
        if caption:
            parts.append(caption)
        if suffix:
            parts.append(suffix)
        results[rel_path] = ", ".join(parts)
        if index % 10 == 0 or index == len(rel_paths):
            print(f"已描述: {index}/{len(rel_paths)}")

    return results
