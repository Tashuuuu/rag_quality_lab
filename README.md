# RAG Answer Quality Lab

Question answering over 24 Python standard-library module docs, with an evaluation harness.
No third-party packages. Python 3.10+.

## Run
```bash
python rag.py "How do I prompt for a password with echo turned off?"
python evaluate.py                          # offline: BM25 vs TF-IDF, 60 vs 120 word chunks
python -m unittest discover -s tests
```
LLM answers and faithfulness (Groq key needed):
```bash
export GROQ_API_KEY=your_key                # PowerShell: $env:GROQ_API_KEY="your_key"
python evaluate.py --llm
```

## How it works
- Documents: module docstrings in `data/docs/` (`build_corpus.py` regenerates them; text varies by Python version).
- Chunks: paragraphs packed up to a word limit. The file name is indexed as a title.
- Refusal: if no retrieved chunk covers 40% of the question's IDF weight.
- Offline answer: quotes the top chunk. LLM answer: generated from the top 3 chunks.

## Metrics
- Test set: 30 answerable and 8 unanswerable questions (`data/questions.jsonl`).
- Hit@k / MRR: was the correct document retrieved, and how high.
- Answer match: does the answer contain the expected string.
- Faithfulness (LLM only): share of sentences with at least 60% word overlap with a retrieved chunk.
  Not measured offline, because a quoted chunk is faithful by construction.

## Offline results
| method | chunk | hit@1 | hit@3 | mrr@3 | answer match | false refusals | correct refusals | faithfulness |
|---|---|---|---|---|---|---|---|---|
| bm25 | 60 | 30/30 | 30/30 | 1.000 | 25/30 | 4/30 | 7/8 | n/a |
| bm25 | 120 | 30/30 | 30/30 | 1.000 | 27/30 | 3/30 | 7/8 | n/a |
| tfidf | 60 | 30/30 | 30/30 | 1.000 | 25/30 | 4/30 | 7/8 | n/a |
| tfidf | 120 | 30/30 | 30/30 | 1.000 | 26/30 | 3/30 | 7/8 | n/a |

See [WRITEUP.md](WRITEUP.md) for failures and limits.

## AI use
Claude (Anthropic) wrote the code, the test questions and these documents.
The corpus is Python's own documentation text (PSF License).
