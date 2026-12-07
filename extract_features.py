"""Extract three interpretable, non-LLM signal groups for each (context, claim)
pair in the unified dataset:
  1. Embedding semantic-consistency features (sentence-transformers, encoder-only)
  2. NLI entailment/neutral/contradiction probabilities (cross-encoder NLI model)
  3. Lexical/statistical features (n-gram overlap, entity overlap, numeric
     consistency, length ratios) -- no neural model at all
Plus cheap meta-features used later for adaptive gating.
No generative LLM is invoked anywhere in this pipeline.
"""
import json
import os
import re
import time

import numpy as np
import spacy
from sentence_transformers import SentenceTransformer, CrossEncoder

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

print("Loading models...")
nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer", "tagger"])
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
nli_model = CrossEncoder("cross-encoder/nli-deberta-v3-small")
NLI_LABELS = ["contradiction", "entailment", "neutral"]  # this checkpoint's label order


def truncate(text, max_chars=2000):
    return text[:max_chars] if text else ""


def lexical_features(context, claim):
    ctx_words = re.findall(r"\w+", context.lower())
    clm_words = re.findall(r"\w+", claim.lower())
    ctx_set = set(ctx_words)
    clm_set = set(clm_words)

    if len(clm_set) == 0:
        unigram_overlap = 0.0
        novel_ratio = 1.0
    else:
        unigram_overlap = len(ctx_set & clm_set) / len(clm_set)
        novel_ratio = 1.0 - unigram_overlap

    ctx_bigrams = set(zip(ctx_words, ctx_words[1:]))
    clm_bigrams = set(zip(clm_words, clm_words[1:]))
    bigram_overlap = (len(ctx_bigrams & clm_bigrams) / len(clm_bigrams)) if clm_bigrams else 0.0

    ctx_doc = nlp(truncate(context, 3000))
    clm_doc = nlp(truncate(claim, 1000))
    ctx_ents = set(e.text.lower() for e in ctx_doc.ents)
    clm_ents = set(e.text.lower() for e in clm_doc.ents)
    if len(clm_ents) == 0:
        entity_overlap = 1.0  # no entities to verify -> neutral, not penalized
        n_claim_entities = 0
    else:
        entity_overlap = len(ctx_ents & clm_ents) / len(clm_ents)
        n_claim_entities = len(clm_ents)

    ctx_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", context))
    clm_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", claim))
    if len(clm_nums) == 0:
        numeric_consistency = 1.0
        has_numeric_claim = 0
    else:
        numeric_consistency = len(ctx_nums & clm_nums) / len(clm_nums)
        has_numeric_claim = 1

    len_ratio = len(clm_words) / max(len(ctx_words), 1)

    return {
        "unigram_overlap": unigram_overlap,
        "bigram_overlap": bigram_overlap,
        "novel_unigram_ratio": novel_ratio,
        "entity_overlap": entity_overlap,
        "n_claim_entities": n_claim_entities,
        "numeric_consistency": numeric_consistency,
        "has_numeric_claim": has_numeric_claim,
        "claim_len_words": len(clm_words),
        "context_len_words": len(ctx_words),
        "len_ratio": len_ratio,
    }


def main():
    records = []
    with open(os.path.join(DATA_DIR, "unified_dataset.jsonl")) as f:
        for line in f:
            records.append(json.loads(line))
    print(f"Loaded {len(records)} records")

    contexts = [truncate(r["context"]) for r in records]
    claims = [truncate(r["claim"], 800) for r in records]

    t0 = time.time()
    print("Encoding embeddings (batched)...")
    ctx_emb = embed_model.encode(contexts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    clm_emb = embed_model.encode(claims, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    cos_sim = np.sum(ctx_emb * clm_emb, axis=1) / (
        np.linalg.norm(ctx_emb, axis=1) * np.linalg.norm(clm_emb, axis=1) + 1e-8
    )
    print(f"Embeddings done in {time.time()-t0:.1f}s")

    t0 = time.time()
    print("Running NLI cross-encoder (batched)...")
    pairs = list(zip(contexts, claims))
    nli_scores = nli_model.predict(pairs, batch_size=64, show_progress_bar=True, apply_softmax=True)
    print(f"NLI done in {time.time()-t0:.1f}s")

    print("Computing lexical features...")
    out_records = []
    for i, r in enumerate(records):
        lex = lexical_features(r["context"] or "", r["claim"] or "")
        nli_probs = nli_scores[i]
        rec = {
            "id": r["id"],
            "source": r["source"],
            "label": r["label"],
            "embed_cos_sim": float(cos_sim[i]),
            "nli_contradiction": float(nli_probs[NLI_LABELS.index("contradiction")]),
            "nli_entailment": float(nli_probs[NLI_LABELS.index("entailment")]),
            "nli_neutral": float(nli_probs[NLI_LABELS.index("neutral")]),
            **lex,
        }
        out_records.append(rec)
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{len(records)}")

    out_path = os.path.join(DATA_DIR, "features.jsonl")
    with open(out_path, "w") as f:
        for r in out_records:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote features -> {out_path}")


if __name__ == "__main__":
    main()
