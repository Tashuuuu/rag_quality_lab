"""Measure retrieval hit-rate, MRR, answer match, refusals and faithfulness."""
import argparse
import json
import os
import pathlib
import re

from rag import REFUSAL, Retriever, answer, load_chunks, tokenize

ROOT = pathlib.Path(__file__).parent


def faithfulness(text, hits):
    """Share of answer sentences with >=60% of their words in one retrieved chunk.

    A crude word-overlap check: it misses negations and penalises paraphrase."""
    contexts = [set(tokenize(c["doc"] + " " + c["text"])) for c in hits]
    scores = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        words = set(tokenize(sentence))
        if words:
            scores.append(any(len(words & c) / len(words) >= 0.6 for c in contexts))
    return sum(scores) / len(scores) if scores else 0.0


def run(rows, method, size, llm, k=3):
    retriever = Retriever(load_chunks(size), method)
    details = []
    for row in rows:
        text, hits = answer(row["question"], retriever, k=k, llm=llm)
        docs = [c["doc"] for c in hits]
        refused = text == REFUSAL
        details.append({
            **row, "retrieved": docs, "answer": text, "refused": refused,
            "rank": docs.index(row["gold"]) + 1 if row["gold"] in docs else 0,
            "match": bool(row["expect"]) and not refused
                     and row["expect"].lower() in " ".join(text.split()).lower(),
            "faithfulness": faithfulness(text, hits) if llm and not refused else None,
        })
    known = [d for d in details if d["gold"]]
    unknown = [d for d in details if not d["gold"]]
    faith = [d["faithfulness"] for d in details if d["faithfulness"] is not None]
    summary = {
        "method": method, "chunk": size,
        "hit@1": f"{sum(d['rank'] == 1 for d in known)}/{len(known)}",
        "hit@3": f"{sum(d['rank'] > 0 for d in known)}/{len(known)}",
        "mrr@3": f"{sum(1 / d['rank'] for d in known if d['rank']) / len(known):.3f}",
        "answer match": f"{sum(d['match'] for d in known)}/{len(known)}",
        "false refusals": f"{sum(d['refused'] for d in known)}/{len(known)}",
        "correct refusals": f"{sum(d['refused'] for d in unknown)}/{len(unknown)}",
        "faithfulness": f"{sum(faith) / len(faith):.3f}" if faith else "n/a",
    }
    return summary, details


def table(summaries):
    keys = list(summaries[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(s[k]) for k in keys) + " |" for s in summaries]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="needs GROQ_API_KEY")
    args = parser.parse_args()
    if args.llm and not os.getenv("GROQ_API_KEY"):
        parser.error("set GROQ_API_KEY first")
    with open(ROOT / "data" / "questions.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    configs = [("bm25", 120)] if args.llm else [
        (m, s) for m in ("bm25", "tfidf") for s in (60, 120)]
    summaries, suffix = [], "llm" if args.llm else "offline"
    (ROOT / "results").mkdir(exist_ok=True)
    for method, size in configs:
        summary, details = run(rows, method, size, args.llm)
        summaries.append(summary)
        path = ROOT / "results" / f"{suffix}_{method}_{size}.json"
        path.write_text(json.dumps(details, indent=1), encoding="utf-8")
    (ROOT / "results" / f"{suffix}_table.md").write_text(table(summaries), encoding="utf-8")
    print(table(summaries))
