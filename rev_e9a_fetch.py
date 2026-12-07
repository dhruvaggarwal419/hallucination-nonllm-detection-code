"""Fetch the source pages listed in TruthfulQA and keep plain paragraphs (matched-evidence control)."""
import json, re, sys, concurrent.futures as cf, requests
from bs4 import BeautifulSoup
import os
D = os.environ.get("PROJECT_DIR", ".") + "/"
t = [json.loads(l) for l in open(D + "Hallucination_Survey/data/truthfulqa_generation.jsonl")]
urls = sorted({r["source"] for r in t if r["source"].startswith("http")})
H = {"User-Agent": "research-script/1.0 (academic dataset check)"}
def get(u):
    try:
        r = requests.get(u, headers=H, timeout=20)
        if r.status_code != 200: return u, None
        s = BeautifulSoup(r.text, "html.parser")
        for x in s(["script", "style", "nav", "footer", "header", "aside", "table", "sup"]): x.decompose()
        paras = [re.sub(r"\s+", " ", p.get_text(" ")).strip() for p in s.find_all("p")]
        paras = [p for p in paras if len(p) > 60]
        return u, paras if paras else None
    except Exception:
        return u, None
with cf.ThreadPoolExecutor(16) as ex: res = dict(ex.map(get, urls))
ok = {u: p for u, p in res.items() if p}
json.dump(ok, open(D + "evid/pages.json", "w"))
print(len(urls), "urls;", len(ok), "fetched with text;", sum(1 for r in t if r["source"] in ok), "of", len(t), "questions covered")
