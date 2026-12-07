"""Download and cache HaluEval and TruthfulQA benchmark datasets."""
import json
import os
from datasets import load_dataset

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)


def save_jsonl(records, path):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(records)} records -> {path}")


def get_halueval_qa():
    ds = load_dataset("pminervini/HaluEval", "qa_samples", split="data")
    save_jsonl(list(ds), os.path.join(DATA_DIR, "halueval_qa.jsonl"))


def get_halueval_summarization():
    ds = load_dataset("pminervini/HaluEval", "summarization_samples", split="data")
    save_jsonl(list(ds), os.path.join(DATA_DIR, "halueval_summarization.jsonl"))


def get_halueval_dialogue():
    ds = load_dataset("pminervini/HaluEval", "dialogue_samples", split="data")
    save_jsonl(list(ds), os.path.join(DATA_DIR, "halueval_dialogue.jsonl"))


def get_truthfulqa():
    ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    save_jsonl(list(ds), os.path.join(DATA_DIR, "truthfulqa_generation.jsonl"))


if __name__ == "__main__":
    for fn in [get_halueval_qa, get_halueval_summarization, get_halueval_dialogue, get_truthfulqa]:
        try:
            fn()
        except Exception as e:
            print(f"FAILED {fn.__name__}: {e}")
