import argparse
import json
from pathlib import Path

import torch
from dataflow.core import LLMServingABC
from dataflow.operators.core_vision import PromptedVQAGenerator
from dataflow.utils.storage import FileStorage
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


class SmolVLMServing(LLMServingABC):
    def __init__(self, model_path, image_root, longest_edge):
        self.model_path = model_path
        self.image_root = image_root
        self.longest_edge = longest_edge

    def start_serving(self):
        self.processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path, local_files_only=True, use_safetensors=True
        ).eval()

    @torch.inference_mode()
    def generate_from_input(self, user_inputs, system_prompt):
        answers = []
        for item in user_inputs:
            messages = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": f"{system_prompt}\n{item['question']}"},
            ]}]
            prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            with Image.open(self.image_root / item["image"]) as image:
                inputs = self.processor(
                    text=prompt, images=[image], return_tensors="pt",
                    size={"longest_edge": self.longest_edge},
                )
            tokens = self.model.generate(**inputs, max_new_tokens=16, do_sample=False)
            answer = self.processor.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            answers.append(answer.strip())
        return answers

    def cleanup(self):
        del self.model, self.processor


parser = argparse.ArgumentParser(description="Generate and review four image-question pairs.")
parser.add_argument("output", type=Path)
parser.add_argument("model", type=Path)
parser.add_argument("--longest-edge", type=int, default=512)
args = parser.parse_args()
output = args.output.resolve()
model_path = args.model.resolve()
image_root = output / "images"
image_root.mkdir(parents=True)
torch.set_num_threads(4)

for color in ("red", "blue"):
    Image.new("RGB", (384, 384), color).save(image_root / f"{color}.png")
circles = Image.new("RGB", (384, 384), "white")
draw = ImageDraw.Draw(circles)
draw.ellipse((45, 120, 145, 220), fill="black")
draw.ellipse((235, 120, 335, 220), fill="black")
circles.save(image_root / "circles.png")
Image.new("RGB", (384, 384), "white").save(image_root / "blank.png")

questions = [
    ("red", "What is the color of the image? Reply with one color word.", "red"),
    ("blue", "What is the color of the image? Reply with one color word.", "blue"),
    ("circles", "How many black circles are there? Reply with one number.", "2"),
    ("blank", "What number is on the speed limit sign? If there is no sign, reply unknown.", "unknown"),
]
rows = [{
    "id": name,
    "raw_content": {"image": f"{name}.png", "question": question},
    "expected_answer": expected,
} for name, question, expected in questions]
input_path = output / "input.jsonl"
write_jsonl(input_path, rows)

serving = SmolVLMServing(model_path, image_root, args.longest_edge)
serving.start_serving()
generator = PromptedVQAGenerator(serving, system_prompt="Answer using the image.")
storage = FileStorage(str(input_path), cache_path=str(output), file_name_prefix="vision")
generator.run(storage.step())
generated = storage.step().read().to_dict(orient="records")
assert [item["id"] for item in generated] == [item["id"] for item in rows]

review = []
training = []
for item in generated:
    actual = item["generated_content"]
    expected = item["expected_answer"]
    normalized = actual.casefold().strip(" .!")
    if normalized == "two":
        normalized = "2"
    passed = normalized == expected
    review.append({
        "id": item["id"], "expected": expected, "actual": actual,
        "exact_match": actual == expected, "normalized_match": passed,
    })
    if passed:
        content = item["raw_content"]
        training.append({
            "messages": [
                {"role": "user", "content": f"<image>\n{content['question']}"},
                {"role": "assistant", "content": expected},
            ],
            "images": [f"images/{content['image']}"],
        })
write_jsonl(output / "review.jsonl", review)
write_jsonl(output / "sft.jsonl", training)
assert training
print(json.dumps(review, indent=2))

missing_path = output / "missing_input.jsonl"
write_jsonl(missing_path, [rows[0], {"id": "missing", "raw_content": None}])
missing = FileStorage(str(missing_path), cache_path=str(output), file_name_prefix="missing")
try:
    generator.run(missing.step())
except ValueError as exc:
    assert "Length of values" in str(exc)
    (output / "missing_error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
else:
    raise AssertionError("Expected the upstream generator to fail on an empty raw_content row")
finally:
    serving.cleanup()
