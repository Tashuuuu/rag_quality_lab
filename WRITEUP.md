# What failed and why

## Summary
Retrieval ranked the correct document first for all 30 answerable questions. The problems
were in refusal, grounding and how the answers were scored.

## 1. False refusals
| Question | Likely cause | Offline (BM25, 120) | LLM |
|---|---|---|---|
| Push an item onto a priority queue? | "push" does not match `heappush` | Refused | Refused |
| Wrap and fill text? | "wrap" does not match "wrapping" | Refused | Refused |
| Lexer for shell-like syntax? | "lexer" does not match "lexical analyzer" | Refused | Refused |
| Algorithms for bisection? | The document is two words and names no algorithm | Answered | Refused |
| Pick a weighted random sample? | The document lists the feature but gives no function | Answered | Refused |

The last two refusals are arguably right: the documents do not really answer the question.

## 2. Grounding failures
The prompt said to answer only from the context, but the model still added outside knowledge:
`copytree` and `make_archive` (shutil), and `token_hex` and `token_urlsafe` (secrets).
These functions exist, but the documents never mention them. The CSV answer also gave an
explanation that goes beyond its source. A prompt instruction alone did not enforce grounding.

## 3. Weak scoring
- **Answer match 18/30** undercounts. Of the 12 misses, 5 were refusals. The other 7 looked
  correct on review but were worded differently ("echo disabled" vs "echo turned off").
- **Faithfulness 0.673** penalises paraphrase. Some correct answers scored 0.
- Word overlap would also miss a negation, so the score can be wrong in both directions.

## What changed between runs
- Chunks of 120 words instead of 60 improved offline answer match (BM25 25 to 27,
  TF-IDF 25 to 26) and cut false refusals from 4 to 3.
- The LLM run refused all 8 unanswerable questions (offline: 7/8). The offline miss was
  "parse a JSON string", where generic words passed the threshold.

## Limits
- The test set is too easy: questions share words with the documents, and file names are indexed.
- Several documents are only one line long.
- 38 questions, one LLM run, and no held-out set. The refusal threshold was not tuned.

## Next
Paraphrased questions, sentence embeddings, a held-out set, and an NLI or LLM-judge
faithfulness check.
