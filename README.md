# RAG Answer Quality Lab

A small retrieval-augmented Q&A system over 24 Python standard-library module docs,
with an evaluation harness for retrieval hit-rate and answer faithfulness.
No third-party packages. Python 3.10+.

## Run
```bash
git clone https://github.com/Tashuuuu/rag_quality_lab
cd rag_quality_lab
python -m unittest discover -s tests
python evaluate.py      # offline: BM25 vs TF-IDF, 60 vs 120 word chunks
```

For LLM answers and faithfulness, set a Groq API key in the terminal (no `.env` file is read):
```bash
export GROQ_API_KEY=your_key          # PowerShell: $env:GROQ_API_KEY="your_key"
python rag.py "How do I prompt for a password with echo turned off?"
python evaluate.py --llm
```

## How it works
1. **Documents:** module docstrings in `data/docs/`. `build_corpus.py` regenerates them (text varies by Python version).
2. **Chunking:** paragraphs packed up to a word limit, with the file name indexed as a title.
3. **Retrieval:** BM25 or TF-IDF, written from scratch. Top 3 chunks.
4. **Refusal:** if no retrieved chunk covers 40% of the question's IDF weight. The LLM can also refuse.
5. **Answer:** offline mode quotes the top chunk. LLM mode uses `openai/gpt-oss-120b` on Groq.

## Metrics
The test set has 30 answerable and 8 unanswerable questions (`data/questions.jsonl`).

| Metric | Meaning |
|---|---|
| hit@k, mrr@3 | Was the correct document retrieved, and how high |
| answer match | Answer contains the expected string |
| false refusals | Answerable questions refused |
| correct refusals | Unanswerable questions refused |
| faithfulness | Share of answer sentences with at least 60% word overlap with one retrieved chunk |

## Results
Offline (extractive). Faithfulness is not measured, since a quoted chunk is faithful by construction.

| method | chunk | hit@1 | hit@3 | mrr@3 | answer match | false refusals | correct refusals |
|---|---|---|---|---|---|---|---|
| bm25 | 60 | 30/30 | 30/30 | 1.000 | 25/30 | 4/30 | 7/8 |
| bm25 | 120 | 30/30 | 30/30 | 1.000 | 27/30 | 3/30 | 7/8 |
| tfidf | 60 | 30/30 | 30/30 | 1.000 | 25/30 | 4/30 | 7/8 |
| tfidf | 120 | 30/30 | 30/30 | 1.000 | 26/30 | 3/30 | 7/8 |

LLM (BM25, 120-word chunks):

| hit@1 | hit@3 | mrr@3 | answer match | false refusals | correct refusals | faithfulness |
|---|---|---|---|---|---|---|
| 30/30 | 30/30 | 1.000 | 18/30 | 5/30 | 8/8 | 0.673 |

Per-question outputs are in `results/`. See [WRITEUP.md](WRITEUP.md) for what failed and why.

## AI use
Claude (Anthropic) wrote the code, test questions and documentation, and reviewed the results.
I ran the project, applied a rate-limit fix it suggested and produced the LLM results.
The corpus is Python's own documentation text (PSF License).
