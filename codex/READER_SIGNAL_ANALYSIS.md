# Reader confidence / attention exploration

## Target and units

For each extracted question, Qwen3-VL-4B-Thinking receives only the image(s) and the English question, answers briefly in no-thinking mode, and records:

- answer correctness against an independently written visual reference answer;
- first answer-token top-2 logit margin;
- mean generated answer-token log-probability;
- prefill image-attention share and selectivity at a frozen layer;
- abstention, parser/blank status, and truncation.

The reference is authored by the assistant from the image, following the user's instruction. It is a provisional human-style label, not an external benchmark gold. Ambiguous questions should be marked `ambiguous` and excluded from correctness-based statistics while remaining counted in the full extraction denominator. Never use the candidate response or benchmark preference to write the reference.

## Analysis without a fixed threshold

Do not select a universal cutoff on this sample. Report, per benchmark and pooled with equal benchmark weight:

1. Correctness rate and answerability/abstention/truncation rates.
2. AUROC and rank correlation of each continuous signal with correctness. Attention is a diagnostic signal, not a probability of correctness.
3. Empirical risk–coverage curves: sort within each benchmark by each signal, retain each possible fraction, and plot error rate among retained questions. Compare to random retention at the same coverage. This is descriptive; it does not imply a chosen operating threshold.
4. Item-cluster bootstrap intervals: questions from the same source item are correlated. Resample source items, carrying all their questions together. For cross-benchmark summary, compute each benchmark metric then macro-average.
5. For paired signal comparisons, use identical labeled questions and paired item-cluster bootstrap.

Raw mean token probability/log-probability is not a calibrated probability that the answer is correct. Do not call it calibrated confidence, ECE, or Brier score unless a probability mapping is fit on a separate development set and evaluated on held-out items. With only the current exploratory labels, report ranking and risk–coverage. Avoid fitting a calibrator or choosing a threshold on the same questions used for evaluation.

## Reader prompt and image handling

Use English extracted questions from frozen I1 prompt v4. Reader instruction: inspect only image(s), answer with the shortest factual response, no explanation, answer `UNKNOWN` when not visually determinable. For MMRB2 reasoning items preserve all original images in order; do not silently reduce to the first image. Attention layer, resolution, dtype, model checkpoint, and decoding must remain fixed throughout the batch.

Question-level results are diagnostic. The eventual I1 unit is the source item: aggregate multiple questions per item using a preregistered rule (for example, minimum confidence among facts used or all-facts-correct), and report alternative aggregation sensitivity. Never inflate n by treating many facts from one item as independent examples.

## Current scripts and limitations

- `extract_facts.py --prompt-version v4` uses the frozen English `question` field (Chinese is retained only for audit).
- `read_facts.py` records answers and signals and supports multiple images.
- `analyze_reader_signals.py` expects `question_id, benchmark, accepted_answers` labels. It reports Spearman rank correlation, item-cluster bootstrap AUROC intervals, and empirical risk–coverage curves. Its current pooled estimate is still exploratory and the small label count makes intervals unstable.

## First executed pilot (2026-12-17)

The v4 English extraction completed on 181 prepared roster items (50 VLRB, 31 original MLLM pair, 50 MMRB2 reasoning, 50 Multi-Crit); 19 original MLLM-pair IDs had non-A/B preference and were recorded separately. Nineteen replacement MLLM-pair items were prepared and extracted, restoring 50 items per source without changing the original manifest. Across the final 200 scorable items, there were 400 candidate-response extractions and 475 parsed questions: 434 questions from the main 181 items and 41 from replacements. Two candidate outputs were parse errors and remain failures. There were 131 successful empty extractions; the remaining 267 responses yielded at least one question. Candidate-level empty extraction was common, especially on some Multi-Crit response types.

On the 20-item development set, the reader answered 39 v4 English questions (15 questions had multiple images; all 130 image instances were passed in the original order). It returned `UNKNOWN` on 12/39. Attention/logprob features were captured for all 39.

Assistant-authored reference answers were prepared for 17 questions; 8 were labeled clear and 9 moderate/ambiguous. At the current accepted-answer rubric, the all-label set has 5/17 correct (29.4%). In the clear-only set, n=8 from only five source items and accuracy is 4/8 (50%). Clear-only AUROC: first-token margin 0.56, mean answer log-prob 0.56, prefill selectivity 0.50, image-attention share 0.81. When moderate labels are included, these change to 0.48, 0.40, 0.70, and 0.53 respectively. Cluster-bootstrap intervals span most of [0,1]. This small, assistant-labeled dev sample does **not** establish that image attention is better; it shows the signals disagree and fixed cutoffs would be unjustified. The low reader accuracy and substantial abstention also reveal that extraction/reader question quality and answerability need auditing before claiming a reliability selector.

These numbers are a pipeline check and an initial falsification probe, not a benchmark-level estimate. They were produced from development items previously inspected while iterating the prompt, and the assistant reference answers are not independent human annotations. Do not use these values as final test performance or to choose a threshold. The next validation should use the frozen 200-item roster, blind answer references written before viewing reader outputs, clear/ambiguous adjudication, and item-clustered estimates by benchmark.
