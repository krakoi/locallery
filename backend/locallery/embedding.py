"""Official Transformers preprocessing, projected pooling, and normalization."""

from pathlib import Path

import numpy as np

from .config import Config

MODEL = "google/embeddinggemma-2"
REVISION = "914f7f89142e33e77833254d9c9b90c3cef7303b"


def cache_miss(error):
    from huggingface_hub.errors import LocalEntryNotFoundError

    cause = error
    while cause is not None:
        if isinstance(cause, PermissionError):
            return False
        if isinstance(cause, (LocalEntryNotFoundError, FileNotFoundError)):
            return True
        cause = cause.__cause__ or cause.__context__
    # Transformers sometimes discards the underlying cache-miss exception.
    message = str(error)
    return isinstance(error, OSError) and (
        "does not appear to have a file named" in message
        or message.startswith(
            (
                "Can't load tokenizer for",
                "Can't load image processor for",
                "Can't load feature extractor for",
                "Can't load video processor for",
            )
        )
    )


def local_first(loader, model, *args, **kwargs):
    from huggingface_hub import is_offline_mode

    try:
        return loader(model, *args, local_files_only=True, **kwargs)
    except OSError as error:
        if Path(model).is_dir() or is_offline_mode() or not cache_miss(error):
            raise
    print(
        "Required model files are missing locally; fetching from Hugging Face",
        flush=True,
    )
    return loader(model, *args, local_files_only=False, **kwargs)


def load_processor(model, **kwargs):
    from transformers import AutoProcessor
    from transformers.utils.hub import cached_file

    try:
        processor = AutoProcessor.from_pretrained(model, **kwargs)
    except ValueError as error:
        if str(error).startswith("Unrecognized image processor in"):
            # Missing nested processor config is reported as an architecture error.
            # Let the official file resolver distinguish missing and invalid config.
            cached_file(model, "processor_config.json", **kwargs)
        raise
    if not processor.chat_template:
        raise FileNotFoundError("Checkpoint is missing its processor chat template")
    return processor


def normalize(values, dimensions=768):
    vector = np.asarray(values, dtype=np.float32)
    if vector.shape != (dimensions,) or not np.isfinite(vector).all():
        raise ValueError(f"Embedding must contain {dimensions} finite values")
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Embedding must have a finite, nonzero norm")
    return vector / norm


def is_device_oom(error):
    import torch

    return isinstance(error, torch.OutOfMemoryError) or (
        isinstance(error, RuntimeError)
        and str(error).startswith(
            ("CUDA out of memory", "MPS backend out of memory", "HIP out of memory")
        )
    )


class Embedder:
    def __init__(self, config: Config, reference=False):
        """`reference` gives the plain float32 model that others are compared with."""
        self.config = config
        self.reference = reference
        self.model = None
        self.compiled = []
        self.compilation_works = False

    def release_device_cache(self):
        import torch

        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()

    def prepare_image(self, bitmap):
        """Run the processor for one bitmap. Safe on several threads after load().

        Never pass padding here: it would change the shared tokenizer's state.
        """
        return self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image", "image": bitmap}]}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

    def embed_images(self, prepared):
        """Embed independent prepare_image() results as one batch, in order."""
        import torch

        if not prepared:
            return np.empty((0, 768), dtype=np.float32)
        self.load()
        text = ("input_ids", "attention_mask")
        batch = dict(
            self.processor.tokenizer.pad(
                {key: [inputs[key][0] for inputs in prepared] for key in text},
                return_tensors="pt",
            )
        )
        for key in prepared[0]:
            if key not in text:
                batch[key] = torch.cat([inputs[key] for inputs in prepared])
        vectors = self._pool(
            {key: value.to(self.device) for key, value in batch.items()}
        )
        if vectors.shape != (len(prepared), 768):
            raise ValueError("Image batch returned an unexpected embedding shape")
        return vectors

    def _pool(self, inputs):
        if inputs["input_ids"].shape[-1] > 8192:
            raise ValueError("Query exceeds the model's 8,192-token context")
        visual = any(key.startswith("pixel_values") for key in inputs)
        if visual and self.compiled and not self.compilation_works:
            # Layers compile on first use, which can fail on some systems.
            try:
                vectors = self._run(inputs)
                self.compilation_works = True
                return vectors
            except Exception as error:
                if is_device_oom(error):
                    raise
                reason = str(error).strip().partition("\n")[0]
            print(f"Using the model without compilation: {reason}", flush=True)
            for layer in self.compiled:
                layer._compiled_call_impl = None
            self.compiled = []
        return self._run(inputs)

    def _run(self, inputs):
        import torch

        with torch.inference_mode():
            tokens = self.model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            if torch.any(mask.sum(dim=1) == 0):
                raise ValueError("Embedding input has an empty attention mask")
            pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1)
        return np.stack([normalize(row) for row in pooled.cpu().numpy()])

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoConfig, AutoModel

        device = self.config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = (
            "bfloat16"
            if not self.reference
            and device.startswith("cuda")
            and torch.cuda.is_bf16_supported()
            else "float32"
        )
        cache_dir = self.config.cache_dir
        options = dict(
            revision=REVISION,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
        model_config = local_first(AutoConfig.from_pretrained, MODEL, **options)
        # Only vision and text are used; avoid loading the independent audio tower.
        model_config.audio_config = None
        processor = local_first(load_processor, MODEL, **options)
        model = (
            local_first(
                AutoModel.from_pretrained,
                MODEL,
                config=model_config,
                dtype=getattr(torch, dtype),
                **options,
            )
            .to(device)
            .eval()
        )
        self.processor, self.model, self.device = processor, model, device
        if device.startswith("cuda") and not self.reference:
            self.compile_vision()
        print(f"EmbeddingGemma 2 loaded on {device} ({dtype})", flush=True)

    def compile_vision(self):
        """Speed up photos and video frames; results stay the same."""
        self.compiled = [
            module
            for module in self.model.modules()
            if type(module).__name__ == "Gemma4VisionEncoderLayer"
        ]
        for layer in self.compiled:
            layer.compile()

    def embed(
        self,
        query: str | None = None,
        image=None,
        video: str | None = None,
    ):
        """Embed text, a bitmap, or the frames in a video manifest, or combine them."""
        self.load()
        content = []
        if video:
            content.append({"type": "video"})
        if image is not None:
            content.append({"type": "image", "image": image})
        if query:
            content.append(
                {"type": "text", "text": f"task: search result | query: {query}"}
            )
        if not content:
            raise ValueError("An image, video, or query is required")
        messages = [{"role": "user", "content": content}]
        if video:
            from .videos import load_video_cache

            frames, metadata = load_video_cache(video)
            prompt = self.processor.apply_chat_template(messages, tokenize=False)
            inputs = self.processor(
                text=prompt,
                videos=[frames],
                video_metadata=[metadata],
                do_sample_frames=False,
                add_timestamps=self.config.video.add_timestamps,
                return_tensors="pt",
            ).to(self.device)
        else:
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True, return_dict=True, return_tensors="pt"
            ).to(self.device)
        return self._pool(inputs)[0]
