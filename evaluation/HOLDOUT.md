# Holdout v1

A synthetic, in-domain test of new questions over the same ten seed documents as the development set. The source texts and 500-character recursive chunker correspond to 325c8de. The verifier and generators have seen similar concepts during development. This is not independent human annotation, an unseen-document benchmark, or a production accuracy estimate.

## Protocol

1. From the project root run `python -m evaluation.holdout`. It checks for duplicate question strings (ignoring punctuation and case), label structure and the full normalized text of each cited reference against the local Chroma collection. Resolve index differences before running. No LLM is used here.
2. Review labels before inference. Keep the corpus, prompts, models, retrieval settings and benchmark frozen. Commit the dataset and runner before the first live run. Record the exact commit and environment with the results. Do not use holdout misses to rewrite references. Report suspected annotation mistakes separately.
3. `python -m evaluation.holdout --run` sends the synthetic question and retrieved text to the configured NVIDIA endpoint and enables the current verifier. Allow for up to 50 generations and 50 additional checks in a clean run, plus any provider retries. Each completed response is checkpointed under `evaluation/results/holdout_v1/run.json`. Repeating the command resumes. Keep one process per run. Do not change code or settings while resuming. The signature covers the dataset, chunks and explicit top-k settings, not the entire execution environment. Keep raw responses local.
4. Review the 30 answerable cases against the reference answers and actual cited evidence. Mark answers correct only when they address every required part and make no unsupported claims. Record partial, incorrect and abstained outcomes separately. For each factual claim check its attached citation(s) against the text at the indicated one-based position in retrieved_sources. A self-verification pass is not a human correctness score.

## Label policy

- 12 paraphrased lookups, 10 multi-document questions and 8 false premises that the corpus can correct are answerable. Every listed source contributes to a reference answer. Other valid passages may exist. Exact-ID metrics are a diagnostic.
- 6 unsupported allegations, 6 questions with missing referents and 8 absent deployment facts require withholding a definitive answer. The automated metric scores the pipeline's abstained flag. A useful clarification request can be noted in manual review. No examples require blanket refusal merely because a question is broad.
- Technical errors remain separate from abstentions. Report completed cases and denominators. Do not present abstention decision agreement as answer accuracy.
- If you tune against this set, retire it as a holdout. Use fresh documents and independently reviewed questions to measure wider generalization.
