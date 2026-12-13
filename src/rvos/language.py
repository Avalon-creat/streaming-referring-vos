"""Questions put to a vision-language model about a referring sentence."""

from pathlib import Path

import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

FALLBACK_PHRASE = "object"


def shrink_frame(frame: Image.Image, max_side: int) -> Image.Image:
    """Scale a frame down so that its longer side is at most `max_side`."""
    scale = max_side / max(frame.size)
    if scale >= 1:
        return frame
    return frame.resize((round(frame.width * scale), round(frame.height * scale)))


PHRASE_PROMPT = """\
A segmentation model has to find the objects described by this sentence in a video:

"{sentence}"

The segmentation model only understands a short noun phrase naming a kind of \
object, such as "elephant", "person" or "red car". Looking at this first frame \
of the video, which kind of object does the sentence refer to?

Answer with the noun phrase only: singular, lower case, at most three words."""


class VisionLanguageModel:
    """A chat vision-language model loaded from a local directory."""

    def __init__(self, model_path: str | Path, device: str = "cuda"):
        self.processor = AutoProcessor.from_pretrained(model_path)
        config = AutoConfig.from_pretrained(model_path)
        self.template_options = {}
        model_class = AutoModelForImageTextToText
        if config.model_type == "qwen3_5":
            from transformers import Qwen3_5ForConditionalGeneration

            model_class = Qwen3_5ForConditionalGeneration
            self.template_options["enable_thinking"] = False
        self.model = model_class.from_pretrained(
            model_path, dtype=torch.bfloat16
        ).to(device)
        self.model.eval()

    @torch.inference_mode()
    def ask(self, images: list[Image.Image], prompt: str, max_new_tokens: int = 64) -> str:
        """Return the model's answer to `prompt` about `images`."""
        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": prompt})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            **self.template_options,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        answer_ids = output_ids[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(answer_ids, skip_special_tokens=True).strip()


def propose_phrase(vlm: VisionLanguageModel, frame: Image.Image, sentence: str) -> str:
    """Turn a referring sentence into the noun phrase to give the detector."""
    answer = vlm.ask([frame], PHRASE_PROMPT.format(sentence=sentence), max_new_tokens=16)
    return parse_phrase(answer)


def parse_phrase(answer: str) -> str:
    """Clean a model answer into a short lower-case noun phrase."""
    first_line = answer.strip().splitlines()[0] if answer.strip() else ""
    phrase = first_line.strip(" \t\"'`.,:;").lower()
    return " ".join(phrase.split()[:3])
