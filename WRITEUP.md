# What failed and why

Setting discussed: BM25, 120-word chunks (offline).

## Results
The correct document was ranked first for 30/30 answerable questions, but the answer
contained the expected string for only 27/30. 3 answerable questions were refused,
and 7/8 unanswerable ones were refused.

## Failures
| Question | What happened | Likely cause |
|---|---|---|
| Push an item onto a priority queue? | False refusal | "push" does not match `heappush`; no subword matching |
| Wrap and fill text? | False refusal | "wrap" does not match "wrapping"; only plurals are stripped |
| Lexer for shell-like syntax? | False refusal | "lexer" does not match "lexical analyzer" |
| Parse a JSON string? (not in corpus) | Answered anyway | Generic words like "parse" and "string" passed the threshold |

## What changed between runs
Going from 60 to 120 word chunks raised answer match (BM25 25 to 27, TF-IDF 25 to 26)
and cut false refusals from 4 to 3. BM25 and TF-IDF retrieved equally well.

## Limits
- The test set is too easy: questions were written from the documents and share their words,
  and file names are indexed. A perfect hit-rate does not mean retrieval is good.
- Several documents are only one line long.
- 38 questions is small, and the settings were compared on the same set (no held-out split).
- The 40% refusal threshold was not tuned.
- LLM faithfulness is not reported here; the word-overlap check would miss negations.

## Next
Harder paraphrased questions, sentence embeddings, a held-out set, and an NLI faithfulness check.
