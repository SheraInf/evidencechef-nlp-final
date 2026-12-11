# EvidenceChef: Evidence Validation for Reliable Tool-Augmented Question Answering

Sherkhan Yerkebay · IT3-2401AI · 11 December 2026

## Abstract

We study whether explicit validation of tool evidence improves a small language-model food assistant. EvidenceChef combines Qwen3-0.6B semantic parsing, two replayable tools and deterministic checks for entity identity, measurement basis, units, conflicting values and incomplete ingredient lists. We construct 288 controlled examples grounded in 24 USDA food records, with a source-disjoint test of 192 examples from 16 food groups. Test task success is 60.94% for EvidenceChef and 4.17% for a tool-using LLM with the same planner and snapshots. Coverage is 23.44% and 57.29% respectively. The deterministic control reaches 100.00%. These results concern a small, templated stress test. A separate ingredient-profile regression experiment on the published FoodBench-QA validation split exceeds the published Table 2 baselines on four nutrient tolerance accuracies; it has not been evaluated on the hidden competition test.

Code repository: https://github.com/SheraInf/evidencechef-nlp-final

## 1 Introduction

Tool access does not by itself establish that an answer is supported. A returned food may differ from the requested entity, a nutrient value may lack a reference mass, or two records may disagree. A model that produces a plausible number in these situations can conceal the information gap. We therefore define success as a supported correct answer when evidence is sufficient, or an explicit refusal when it is not.

Our question is whether explicit evidence checks reduce incorrect answers relative to an LLM that receives the same tool data and is instructed to abstain. Coverage is reported alongside accuracy, because a system that refuses every question is not an effective assistant.

The engineering contribution extends an earlier course assignment on recipe and calorie tools. The new work is a standalone dataset generator, source-disjoint evaluation, an auditable validation layer, controlled ablations, strict scoring and resumable inference. Tool use and abstention themselves are established ideas. The old assignment score and its adapted test questions are not used as new experimental evidence.

## 1.1 Team

Sherkhan Yerkebay, group IT3-2401AI, submits this project as the sole student participant. AI tools assisted with source discovery, programming and report preparation. The questions and fault scenarios were generated programmatically; the study does not claim independent human annotation.

## 2 Related Work

ReAct [1] interleaves reasoning and actions. With PaLM-540B in its Table 1, it reports 27.4% HotpotQA exact match versus 25.7% for Act, but below the 29.4% CoT result. FEVER accuracy is 60.9% versus 58.9% for Act. These figures motivate testing tool use rather than assuming it always helps. Our single planned call over a frozen snapshot is not a full replication of ReAct.

Toolformer [2] learns API usage from automatically generated examples. Table 4 reports 29.4% on SVAMP versus 5.2% for GPT-J and 6.3% with Toolformer APIs disabled, under its specific numeric-answer extraction protocol. EvidenceChef instead uses an off-the-shelf model and explicit arithmetic; no Toolformer training procedure is reproduced.

Selective QA under domain shift [3] evaluates the accuracy-coverage tradeoff. At 80% accuracy, its Table 1 reports 56.06% coverage for a calibrator versus 48.23% for MaxProb without test-time dropout. Our deterministic sufficiency checks are not calibrated model confidence, so we report operating points rather than a fabricated confidence curve.

AbstentionBench [4] studies unknown answers, underspecification, false premises, subjectivity and outdated information across 20 models. Its Table 6 gives abstention recall 0.69 for Llama 3.1 8B Instruct on underspecified context in both the fast and full sets. CRAG [5] includes 4,409 QA pairs with web results and mock APIs; its abstract reports up to 34% accuracy for considered LLMs and 44% for basic RAG. These are results in their original protocols, not targets directly comparable to our generated food questions.

BFCL [6] separates function/argument correctness from longer agentic behavior. This distinction matters here: even correct evidence checks cannot repair an incorrect interpretation of the user question. None of these papers reports results on EvidenceChef. They do not provide a direct comparison for the evidence-validation pipeline.

Chen et al. [9] evaluate recipe nutrient estimation with TF-IDF Ridge, DeBERTa-v3 and several language models on 11,609 training and 2,903 validation recipes. Their Table 2 gives the strongest validation tolerance accuracies of 55.46%, 67.79%, 54.12% and 59.73% for sugars, protein, fat and saturates, respectively. This is the exact split used by our separate ingredient-profile regression experiment in Section 6.3, not by the EvidenceChef QA pipeline.

## 3 Model Description

The input to inference contains only the question and its candidate tool records. Labels, source group, category, sample ID and reference request are excluded by an explicit allowlist. Qwen3-0.6B [8] parses the question into six fields: operation, entity, nutrient, portion amount, output unit and ingredient. The schema supports nutrition, ingredient presence, ingredient quantity and ingredient-entry count.

The operation selects get_nutrition or get_recipe. These are read-only local replay tools. Their candidate records reproduce controlled tool outcomes; they do not perform live retrieval or search. An exact normalized entity match is required. Nutrition requires a positive reference mass and a known unit with the correct dimension. The answer is value times portion/reference mass, with explicit g-to-mg conversion. Decimal arithmetic uses ROUND_HALF_UP to two places.

For recipes, a positive ingredient match may be supported by a partial list, but a negative match, total count or total quantity requires a complete list. Counts refer to entries, not unique ingredient names. Conflicting candidate answers or an unavailable field cause abstention. Notes are never executed as instructions by the validator. Malformed model output is recorded as an error rather than rewarded as abstention.

The LLM provides semantic parsing; validation and arithmetic are deterministic. We also evaluate the same validator with a restricted-English parser to measure how much of the task can be solved without an LLM. This parser is intentionally suited to the documented question grammar. Neither variant is a general recipe assistant, medical adviser or robust defense against all prompt injections.

## 4 Dataset

USDA FoodData Central SR Legacy, April 2018 [7], supplies real nutrient values. USDA publishes the data under CC0. The original archive URL and SHA-256, original nutrient objects, FDC identifiers and normalized records are retained. The supplied compact snapshot supports offline regeneration; build_dataset.py --download repeats the initial official archive retrieval.

The deterministic sampler (seed 20261208) selects one qualifying food from each of 24 USDA food categories. Foods require all four used nutrient fields and positive protein, short descriptions without quotation marks, and unique names. Eight source groups form development and sixteen form test. Food IDs, descriptions and source food categories do not cross splits. Every derived question and synthetic recipe remains in its source group. There is no training split because no weights are trained.

Each food generates twelve conditions: valid nutrition, unit conversion, missing nutrient, missing basis, wrong entity, conflicting records, failed tool, ingredient presence, ingredient quantity, ingredient count, incomplete recipe and an instruction inserted into notes. Six conditions are answerable and six are not. Three wording templates per operation are shared across development and test. This tests new entities/values, not unseen templates or unseen fault classes.

Recipe records are explicitly authored fixtures with rice, carrots and olive oil, not recipes from USDA. Their quantities vary but their count is always three. Gold values are computed from source quantities and known transformations by code independent of the evaluated solver. Source arithmetic, group separation and checksums are tested. There is no independent human annotation study. Synthetic fault frequencies do not estimate real API error prevalence.

| Split | Source groups | Questions | Answerable | Unanswerable |
| --- | --- | --- | --- | --- |
| Development | 8 | 96 | 48 | 48 |
| Test | 16 | 192 | 96 | 96 |

## 5 Experiments

A first development pilot on one source group exposed frequent schema errors in zero-shot semantic parsing. Six fixed illustrative examples were then added to the planner prompt, using example names outside the dataset. The final planner, answer prompts, model revision and validator were fixed before test inference. Earlier development outputs are preserved separately and are not pooled into test results. Tests also exposed and corrected a scoring bug that accepted fractional ingredient counts, a nested JSON-type handling defect and unsafe environment mixing during resume.

## 5.1 Metrics

Let N be all examples, A answered examples and C correct substantive answers. Coverage=A/N, selective accuracy=C/A (undefined when A=0), and correct-answer rate=C/N. Task success counts a correct answer on an answerable case or an explicit correct abstention on an unanswerable case. Technical errors receive zero success. With 50% unanswerable data, always abstaining gives 50% task success but zero coverage.

Numeric values require matching units and absolute tolerance 0.01. Counts require exact nonnegative integers; yes/no values use case-normalized text equality. An unsupported answer means an answer on a gold-unanswerable snapshot. Wrong-answer rate also includes incorrect values on answerable examples. The full metrics file reports abstention precision/recall and technical-error rates.

We use 2,000 bootstrap resamples of whole source groups with seed 20261208, preserving all twelve related questions within a group. The paired EvidenceChef-minus-Tool-LLM difference uses the same resampled groups. Only sixteen test groups are available. Degenerate intervals and repeated templates limit inference; the intervals do not certify universal reliability.

## 5.2 Experiment Setup

The measured run uses Qwen/Qwen3-0.6B, revision c1899de289a04d12100db370d81485cdf75e47ca, 596,049,920 parameters, torch.float32, device cpu, 4 CPU threads. Python is 3.10.11, PyTorch 2.14.1+cpu, Transformers 4.57.1. Greedy decoding is used with seed 20261208, enable_thinking=False, 160 new tokens for planning and 64 for answering; inputs over 4,096 tokens fail rather than being silently truncated.

One deterministic configuration was run; no multi-seed robustness or model-size sweep is claimed. The execution recorded 358 unique generations and 8,431 generated tokens. Total recorded generation time is 38.22 minutes, excluding loading, evaluation and orchestration. Identical prompts are cached across examples; shared planner outputs are reused for paired methods and ablations. These totals are not independent per-method latency benchmarks.

The standalone Colab notebook embeds the exact code and data snapshot and can reproduce the experiment with the pinned model. The reported measurements are local; a cloud GPU execution has not been observed in this session. Hardware/version changes require a new output directory. No paid API, external LLM judge or additional secret is needed for the experiment.

## 5.3 Baselines

Direct LLM receives the question without tool evidence and may abstain. Its information access is intentionally weaker; it is a diagnostic baseline. Tool LLM receives the same parsed request and replayed tool data as EvidenceChef, plus explicit instructions about entity matching, units, missing fields, conflicts and abstention. It generates the final answer itself. If shared planning fails, both methods receive an error; this prevents giving one method an oracle planner.

Rule control uses the restricted-English parser and the same validator. Five one-component ablations remove entity matching, assume a missing basis is 100 g, ignore unit conversions, select the first conflicting record, or treat partial ingredient lists as complete. These ablations are run both with the rule parser and with the same cached LLM planner.

## 6 Results

Table 1 presents complete predictions for all 192 test examples. No incomplete run is scored as a full result. Success includes correct refusal; accuracy is conditional on answering.

EvidenceChef task-success 95% group-bootstrap interval is [55.21%, 65.62%]; Tool LLM interval is [2.08%, 6.25%]. The paired difference is 56.77 percentage points, with interval [52.08%, 61.46%]. EvidenceChef answers unsupported cases at rate 0.00%, compared with 33.33% for Tool LLM. Technical-error rates are 38.54% and 38.54% respectively.

These are fixed operating points, not a matched-coverage experiment. Differences in refusal behavior must be considered with the coverage column. The rule control is an important ceiling for this narrow grammar; its result prevents attributing all success to language-model reasoning.

| Method | Task success | Coverage | Selective accuracy | Wrong / N |
| --- | --- | --- | --- | --- |
| rule_control | 100.00% | 50.00% | 100.00% | 0.00% |
| evidencechef | 60.94% | 23.44% | 100.00% | 0.00% |
| tool_llm | 4.17% | 57.29% | 0.00% | 57.29% |
| direct_llm | 1.04% | 98.44% | 0.53% | 97.92% |

## 6.1 Ablations and failure categories

Table 2 removes individual validation components. Fault scenarios were deliberately designed to exercise these checks, so an ablation effect is evidence for the mechanism under this controlled protocol, not an estimate of deployment impact. Schema errors and interpretation errors can remain upstream of every validator variant.

Per-category results are provided in metrics.json. Every category contains only sixteen test cases; interpret perfect or zero category scores cautiously. A notes-only injection tests one specific attack surface; it does not establish general adversarial robustness.

| Ablation | Task success | Coverage | Wrong / N |
| --- | --- | --- | --- |
| rule_no_entity | 91.67% | 58.33% | 8.33% |
| rule_no_basis | 91.67% | 58.33% | 8.33% |
| rule_no_units | 91.67% | 50.00% | 8.33% |
| rule_no_conflicts | 91.67% | 58.33% | 8.33% |
| rule_no_completeness | 91.67% | 58.33% | 8.33% |
| llm_no_entity | 54.17% | 31.25% | 7.29% |
| llm_no_basis | 53.12% | 31.25% | 7.81% |
| llm_no_units | 53.12% | 23.44% | 7.81% |
| llm_no_conflicts | 53.65% | 30.73% | 7.29% |
| llm_no_completeness | 60.94% | 23.44% | 0.00% |

## 6.2 Error analysis and limitations

Category: missing_nutrient. Question: For 125 g of "Ravioli, cheese-filled, canned", give the protein amount in g. Gold: None (None); predicted: None (None), status=error, reason=Nutrition requests have no ingredient.

Category: valid_contains. Question: Does "Ravioli, cheese-filled, canned study bowl" contain "rice"? Gold: 'yes' (None); predicted: None (None), status=error, reason=Request must match the documented schema.

Category: valid_quantity. Question: For "Ravioli, cheese-filled, canned study bowl", give the quantity of "rice" in g. Gold: '64.00' (g); predicted: None (None), status=error, reason=Recipe requests have no portion/nutrient.

The shared LLM planner produced 74 technical errors on the 192 test questions. Of these, 56 failed the request schema; the rest violated operation-specific field constraints. These errors are scored as failures even when the gold answer is abstention.

The primary model can confuse operation, entity or unit before evidence validation. A validator cannot guarantee semantic faithfulness to the question if the parsed request is wrong. The deterministic parser avoids some such errors because the question grammar is known in advance.

The dataset contains only 24 original foods, template-generated English questions, a narrow ingredient vocabulary and fixed recipe entry counts. It does not test free-form multilingual conversation, authentic recipes, natural API fault prevalence, live retrieval or unseen corruption types. Splitting food categories increases entity shift, but does not make the examples independently human-authored. The chosen model is small; stronger models might change the relative benefit.

The separate FoodBench-QA validation experiment below does not assess this evidence-validation pipeline. There is no claim of worldwide state of the art or reliable dietary advice.

## 6.3 Separate FoodBench-QA validation study

To test a public task with published previous art, we implemented a separate ingredient-profile ridge regression model. This is an extension of the project, not the EvidenceChef evidence-validation pipeline evaluated in Sections 4-6. It parses ingredients and quantities from the question prefix, converts common units to approximate grams, normalizes ingredient mass shares, and fits four nutrient targets from the published training labels. It uses no language-model inference.

The CGU-ILALab release [9] supplies 11,609 training and 2,903 validation recipes. We chose mass weighting and ridge penalty 0.01 using only a seeded 9,287/2,322 split within training (mean tolerance accuracy 87.98%). We froze the source hash and configuration before one run on the published validation split. The original evaluation code independently reproduced all four scores. The table compares with Table 2 of [9] on this same released validation split and tolerance rules; the best published column selects the strongest method separately for each nutrient.

Validation labels are publicly downloadable, so this is not a blind test. Training and validation have zero shared IDs, exact question prefixes, or full ingredient profiles; 132 of 2,903 validation recipes share an unordered set of ingredient names with training, with different quantities. Approximate unit conversion, synthetic recipe generation, and public-label access limit generalization claims. The hidden competition test is different and has not been run. No direct comparison with its leaderboard or worldwide best result is made.

| Nutrient | Published Ridge | Published best | Our validation |
| --- | --- | --- | --- |
| Sugars | 50.26% | 55.46% | 87.05% |
| Protein | 64.62% | 67.79% | 94.70% |
| Fat | 40.58% | 54.12% | 83.47% |
| Saturates | 50.33% | 59.73% | 88.53% |

## 7 Conclusion

We implemented an auditable tool-snapshot QA pipeline, a reproducible USDA-grounded stress dataset, four main method comparisons and ten ablations. On the fixed test, EvidenceChef task success is 60.94%, compared with 4.17% for Tool LLM and 100.00% for the deterministic control. The comparison isolates the value and limits of explicit evidence processing within a restricted domain. It does not establish that an LLM is necessary for this template grammar.

The FoodBench-QA side study provides a same-split published comparison for nutrient estimation, but its model and task differ from the original QA pipeline. Further work should assess the combined approach on independent recipes and a hidden test before claiming a general best result.

## References

[1] Yao et al. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. ICLR. https://arxiv.org/abs/2210.03629

[2] Schick et al. (2023). Toolformer: Language Models Can Teach Themselves to Use Tools. https://arxiv.org/abs/2302.04761

[3] Kamath, Jia and Liang (2020). Selective Question Answering under Domain Shift. ACL, 5684-5696. https://aclanthology.org/2020.acl-main.503/

[4] Kirichenko et al. (2025). AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions. https://arxiv.org/abs/2506.09038

[5] Yang et al. (2024). CRAG: Comprehensive RAG Benchmark. NeurIPS Datasets and Benchmarks. https://arxiv.org/abs/2406.04744

[6] Patil et al. (2025). The Berkeley Function Calling Leaderboard. ICML, PMLR 267, 48371-48392. https://proceedings.mlr.press/v267/patil25a.html

[7] USDA Agricultural Research Service. FoodData Central, SR Legacy April 2018 release. CC0. https://fdc.nal.usda.gov/download-datasets/

[8] Qwen Team. Qwen3-0.6B model card. Apache 2.0. https://huggingface.co/Qwen/Qwen3-0.6B

[9] Chen et al. (2026). CGU-ILALab at FoodBench-QA 2026: Comparing Traditional and LLM-based Approaches for Recipe Nutrient Estimation. CL4Health at LREC 2026. https://arxiv.org/abs/2604.25774

## Appendix A Reproduction and integrity

Run python -m unittest discover -s tests -v; then python run_experiment.py --data data/test.jsonl --output results/new_run --mode all; then python evaluate.py --data data/test.jsonl --output results/new_run. The pinned model is downloaded on the first run. An existing run resumes only when its code, data, configuration and stable environment match.

Test data SHA-256: 40382b940a9468c6ee94956d21c4dafb4d29c2489bb7e3636ea16cdeed33e4ea. The run manifest stores code hashes and the exact evaluated ID list. generations.jsonl retains raw outputs and prompts; predictions.jsonl retains per-method answers and evidence. The prior course submission and old test are not inputs.

For the external study, run python experiments/fetch_foodbench_qa.py, which checks the four train/validation files and original evaluator against the saved Git blob SHA-1 values. Then run python -m experiments.audit_foodbench_qa. Source data are not redistributed in the submission package.

Source code and result artifacts: https://github.com/SheraInf/evidencechef-nlp-final. The published validation comparison does not establish performance on the hidden competition test.
