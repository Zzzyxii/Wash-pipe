"""Reproduce the previous VQA null-row failure with a fixed local response."""
import json
import sys
from pathlib import Path

from dataflow.operators.core_text import PandasOperator
from dataflow.operators.core_vision import PromptedVQAGenerator
from dataflow.pipeline import PipelineABC
from dataflow.utils.storage import FileStorage


class FixedAnswer:
    def generate_from_input(self, inputs, system_prompt):
        return ["red" for _ in inputs]


def keep_complete_rows(frame):
    valid = frame["raw_content"].map(
        lambda item: isinstance(item, dict)
        and isinstance(item.get("image"), str)
        and bool(item["image"].strip())
        and isinstance(item.get("question"), str)
        and bool(item["question"].strip())
    )
    return frame.loc[valid]


class VQA(PipelineABC):
    def __init__(self, source, output, guarded):
        super().__init__()
        self.storage = FileStorage(str(source), cache_path=str(output))
        self.guard = PandasOperator([keep_complete_rows]) if guarded else None
        self.generate = PromptedVQAGenerator(FixedAnswer())

    def forward(self):
        if self.guard is not None:
            self.guard.run(self.storage.step())
        self.generate.run(self.storage.step())


def main(output):
    workspace = Path(__file__).resolve().parents[2]
    source = workspace / "工程案例" / "DataFlow" / "图文结果" / "missing_input.jsonl"
    output.mkdir(parents=True, exist_ok=False)
    bare = VQA(source, output / "unguarded", guarded=False)
    bare.compile()
    try:
        bare.forward()
    except ValueError as error:
        assert "Length of values (1) does not match length of index (2)" in str(error)
        failure = str(error)
    else:
        raise AssertionError("Expected a runtime length mismatch")

    guarded = VQA(source, output / "guarded", guarded=True)
    guarded.compile()
    guarded.forward()
    cached = Path(guarded.storage._get_cache_file_path(2))
    records = [json.loads(line) for line in cached.read_text(encoding="utf-8").splitlines()]
    assert [(row["id"], row["generated_content"]) for row in records] == [("red", "red")]
    report = {
        "input": str(source.relative_to(workspace)),
        "serving": "fixed response red, for row alignment only",
        "unguarded": {"compile_passed": True, "runtime_error": failure},
        "guarded": {
            "compile_passed": True,
            "input_rows": 2,
            "retained_ids": [row["id"] for row in records],
            "filtered_ids": ["missing"],
        },
    }
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
