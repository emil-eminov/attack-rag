# attack-rag

Retrieval-augmented generation (RAG) over MITRE ATT&CK for alert triage. Paste an alert or a question, get the most likely ATT&CK techniques and an answer that cites them, with every citation checked against what was actually retrieved.

```
$ python -m attack_rag ask "A user got about 20 MFA push prompts at 2am and approved one"
Most likely ATT&CK techniques (extractive mode, no LLM):
- [T1621] Multi-Factor Authentication Request Generation: To circumvent this, adversaries may abuse the automatic generation of push notifications to MFA services such as Duo Push, Microsoft Authenticator, Okta, or similar services to have the user grant access to their account.
- [T1189] Drive-by Compromise: ...
- [T1566.004] Spearphishing Voice: Adversaries may also combine voice phishing with Multi-Factor Authentication Request Generation in order to trick users into divulging MFA credentials or accepting authentication prompts.
...
Retrieved:
  T1621      Multi-Factor Authentication Request Generation  https://attack.mitre.org/techniques/T1621/
  ...
```

With `ANTHROPIC_API_KEY` set, the answer is written by Claude from the retrieved context instead of extracted.

## How it works

```
ATT&CK STIX bundle ──> 706 techniques ──> 1,430 chunks (120 words, 30 overlap, ID + name + tactics header on every chunk)
                                              │
question ──> BM25 (keyword) ──┐               │
         └─> MiniLM embeddings (semantic) ──> Reciprocal Rank Fusion ──> top-k techniques
                                                                              │
                                        Claude, told to answer only from context and cite [T####]
                                                                              │
                                        citation guard: every cited ID must be in the top-k
```

- **Chunking with headers.** Long technique descriptions are split into overlapping windows, and every chunk starts with its technique ID, name and tactics, so a chunk retrieved on its own still says what it belongs to. Chunk scores roll up to one row per technique.
- **Hybrid retrieval.** BM25 (written out in `attack_rag/retrieve.py`, no search library) catches exact terms such as `lsass`, `comsvcs.dll` or `T1110.003`. Sentence embeddings (`all-MiniLM-L6-v2`) catch paraphrases. Reciprocal Rank Fusion merges the two rankings by rank, so their scores never have to be put on the same scale.
- **Citation guard.** The model sees only the retrieved techniques and must cite IDs in square brackets. Any cited ID that was not in the context is flagged as unsupported, and the CLI exits with code 2. An ID the model was never shown usually means it answered from memory instead of from the evidence.
- **Works without an LLM.** With no API key, extractive mode returns each retrieved technique with the sentence that best matches the question.

## Retrieval evaluation

ATT&CK records thousands of real observations such as "APT29 has used encoded PowerShell commands...", each linked to one technique. Those procedure examples are **never indexed** (only technique descriptions are), so they make a labelled test set: the observation is the query, its technique is the answer key. 1,000 are sampled with a fixed seed from 17,563, and the task is to find the right technique among all 706.

<!-- EVAL -->
| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR | Family Recall@5 |
|---|---|---|---|---|---|
| bm25 | 0.270 | 0.479 | 0.588 | 0.362 | 0.587 |
| dense | 0.296 | 0.566 | 0.688 | 0.414 | 0.662 |
| hybrid | 0.341 | 0.607 | 0.714 | 0.450 | 0.684 |

1000 held-out procedure examples per retriever.
<!-- /EVAL -->

Hybrid retrieval wins on every metric: the right technique is in the top 5 for 60.7% of queries, against 47.9% for keywords alone and 56.6% for embeddings alone. The two retrievers fail on different queries, so fusing them helps more than either one improves on its own.

*Recall@k*: the exact technique (for example T1055.011) is in the top k. *MRR*: mean reciprocal rank of the exact technique within the top 10. *Family Recall@5*: the right parent technique (T1055) is in the top 5. The `retrieval-eval` job in CI reruns this table on every push.

This is a hard test: procedure examples are short, often name the threat actor or malware rather than the behavior, and many techniques are close siblings. The numbers are reported as measured, not tuned to the test set.

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/emil-eminov/attack-rag.git
cd attack-rag
pip install -e .                       # BM25 + extractive answers (numpy only)
python -m attack_rag build             # downloads ATT&CK Enterprise 20.1 (about 55 MB) to data/
python -m attack_rag ask "rundll32 loaded comsvcs.dll MiniDump against lsass"

pip install -e ".[dense]"              # adds sentence-transformers
python -m attack_rag ask "..." --retriever hybrid
python -m attack_rag eval --retrievers bm25 dense hybrid -n 1000

pip install -e ".[llm]"                # adds the Anthropic SDK
export ANTHROPIC_API_KEY=...           # optional; model set by ATTACK_RAG_MODEL
python -m attack_rag ask "..." --retriever hybrid
```

## Tests

```bash
pip install pytest numpy
python -m pytest
```

The tests run offline on a small fixture bundle (`tests/fixtures/mini_attack.json`). The embedding model and the LLM are replaced with deterministic fakes, so the tests cover the parsing, chunking, BM25, dense caching, rank fusion, citation guard and metrics without a network or API key. The real embedding model runs in the CI `retrieval-eval` job.

## Limits

- Retrieval is measured; answer quality is not. A next step is an answer-level eval (citation precision against the procedure's true technique).
- The LLM path is checked against the official SDK with a mocked server, not against live API output in CI.
- English ATT&CK Enterprise only. Mobile and ICS matrices are not loaded.

## Credits

Design and direction by [Emil Eminov](https://github.com/emil-eminov), drawing on security operations and anomaly detection research. Implementation written with an AI pair-programmer. ATT&CK data is © The MITRE Corporation, used under the [ATT&CK terms of use](https://attack.mitre.org/resources/legal-and-branding/terms-of-use/); it is downloaded at build time, not redistributed here.

## License

MIT (code)
