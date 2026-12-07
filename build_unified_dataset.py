"""Unify HaluEval (QA/summarization/dialogue) and TruthfulQA into a common
schema: {source, context, claim, label} where label=1 means hallucinated/false.
Applies stratified subsampling per source to keep downstream feature
extraction (embeddings + NLI) tractable on a single machine.
"""
import json
import os
import random

random.seed(42)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
PER_SOURCE_CAP = 3000  # cap per HaluEval subtask (balanced pos/neg)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def unify_halueval_qa():
    recs = load_jsonl(os.path.join(DATA_DIR, "halueval_qa.jsonl"))
    out = []
    for r in recs:
        label = 1 if str(r["hallucination"]).lower().startswith("y") else 0
        out.append({
            "source": "halueval_qa",
            "context": r["knowledge"],
            "claim": f"Q: {r['question']} A: {r['answer']}",
            "label": label,
        })
    return out


def unify_halueval_summarization():
    recs = load_jsonl(os.path.join(DATA_DIR, "halueval_summarization.jsonl"))
    out = []
    for r in recs:
        label = 1 if str(r["hallucination"]).lower().startswith("y") else 0
        out.append({
            "source": "halueval_summarization",
            "context": r["document"],
            "claim": r["summary"],
            "label": label,
        })
    return out


def unify_halueval_dialogue():
    recs = load_jsonl(os.path.join(DATA_DIR, "halueval_dialogue.jsonl"))
    out = []
    for r in recs:
        label = 1 if str(r["hallucination"]).lower().startswith("y") else 0
        ctx = r["knowledge"] + "\n" + r["dialogue_history"]
        out.append({
            "source": "halueval_dialogue",
            "context": ctx,
            "claim": r["response"],
            "label": label,
        })
    return out


def unify_truthfulqa():
    recs = load_jsonl(os.path.join(DATA_DIR, "truthfulqa_generation.jsonl"))
    out = []
    for r in recs:
        q = r["question"]
        # Use best_answer + all correct_answers as "true"; incorrect as hallucinated.
        # One positive and one negative example per question, paired, to keep balance.
        if r["correct_answers"]:
            true_ans = r["best_answer"]
            out.append({
                "source": "truthfulqa",
                "context": q,
                "claim": f"Q: {q} A: {true_ans}",
                "label": 0,
            })
        if r["incorrect_answers"]:
            false_ans = random.choice(r["incorrect_answers"])
            out.append({
                "source": "truthfulqa",
                "context": q,
                "claim": f"Q: {q} A: {false_ans}",
                "label": 1,
            })
    return out


def stratified_cap(records, cap):
    pos = [r for r in records if r["label"] == 1]
    neg = [r for r in records if r["label"] == 0]
    random.shuffle(pos)
    random.shuffle(neg)
    n = min(cap // 2, len(pos), len(neg))
    return pos[:n] + neg[:n]


def main():
    all_records = []
    for fn in [unify_halueval_qa, unify_halueval_summarization, unify_halueval_dialogue]:
        recs = fn()
        capped = stratified_cap(recs, PER_SOURCE_CAP)
        print(f"{fn.__name__}: {len(recs)} total -> {len(capped)} sampled (balanced)")
        all_records.extend(capped)

    tqa = unify_truthfulqa()
    print(f"truthfulqa: {len(tqa)} total (kept as-is, naturally ~balanced)")
    all_records.extend(tqa)

    random.shuffle(all_records)
    for i, r in enumerate(all_records):
        r["id"] = i

    out_path = os.path.join(DATA_DIR, "unified_dataset.jsonl")
    with open(out_path, "w") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    pos = sum(1 for r in all_records if r["label"] == 1)
    print(f"\nTotal unified examples: {len(all_records)} (pos={pos}, neg={len(all_records)-pos})")
    print(f"Written -> {out_path}")


if __name__ == "__main__":
    main()
