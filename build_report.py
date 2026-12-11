"""Build a report from complete measured results; never fills missing experiments."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from evaluate import evaluate, flags
from run_experiment import read_jsonl, digest

ROOT = Path(__file__).resolve().parent
AUTHOR = 'Sherkhan Yerkebay'
GROUP = 'IT3-2401AI'
TITLE = 'EvidenceChef: Evidence Validation for Reliable Tool-Augmented Question Answering'
REFERENCES = [
    ('Yao et al. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. ICLR.', 'https://arxiv.org/abs/2210.03629'),
    ('Schick et al. (2023). Toolformer: Language Models Can Teach Themselves to Use Tools.', 'https://arxiv.org/abs/2302.04761'),
    ('Kamath, Jia and Liang (2020). Selective Question Answering under Domain Shift. ACL, 5684-5696.', 'https://aclanthology.org/2020.acl-main.503/'),
    ('Kirichenko et al. (2025). AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions.', 'https://arxiv.org/abs/2506.09038'),
    ('Yang et al. (2024). CRAG: Comprehensive RAG Benchmark. NeurIPS Datasets and Benchmarks.', 'https://arxiv.org/abs/2406.04744'),
    ('Patil et al. (2025). The Berkeley Function Calling Leaderboard. ICML, PMLR 267, 48371-48392.', 'https://proceedings.mlr.press/v267/patil25a.html'),
    ('USDA Agricultural Research Service. FoodData Central, SR Legacy April 2018 release. CC0.', 'https://fdc.nal.usda.gov/download-datasets/'),
    ('Qwen Team. Qwen3-0.6B model card. Apache 2.0.', 'https://huggingface.co/Qwen/Qwen3-0.6B'),
    ('Chen et al. (2026). CGU-ILALab at FoodBench-QA 2026: Comparing Traditional and LLM-based Approaches for Recipe Nutrient Estimation. CL4Health at LREC 2026.', 'https://arxiv.org/abs/2604.25774'),
]


def pct(value):
    return 'undefined' if value is None else f'{100 * value:.2f}%'


def ci(value):
    return 'not estimable' if value is None else f'[{pct(value[0])}, {pct(value[1])}]'


def build(output, repository=None, date='10 December 2026'):
    result = evaluate(ROOT / 'data/test.jsonl', output)
    metrics = result['metrics']
    required = {'rule_control', 'evidencechef', 'tool_llm', 'direct_llm'}
    if not required <= metrics.keys() or any(metrics[m]['n'] != 192 for m in required):
        raise ValueError('Report requires all four main methods on the full 192-example test')
    manifest = json.loads((output / 'run_manifest.json').read_text())
    environment = json.loads((output / 'environment.json').read_text())
    data = read_jsonl(ROOT / 'data/test.jsonl')
    predictions = read_jsonl(output / 'predictions.jsonl')
    generations = read_jsonl(output / 'generations.jsonl')
    primary, baseline = metrics['evidencechef'], metrics['tool_llm']
    paired = result['paired_comparison']
    foodbench = json.loads((ROOT / 'results/foodbench_qa_test.json').read_text(encoding='utf-8'))
    foodbench_audit = json.loads((ROOT / 'results/foodbench_qa_audit.json').read_text(encoding='utf-8'))
    if foodbench['n'] != 2903 or foodbench_audit['n'] != 2903 or not foodbench_audit['frozen_code_verified']:
        raise ValueError('External validation artifacts are incomplete')
    source_url = repository or 'Pending publication; complete source code accompanies this report.'
    sections = []

    def section(title, paragraphs=(), tables=()):
        sections.append({'title': title, 'paragraphs': list(paragraphs), 'tables': list(tables)})

    section('Abstract', [
        f'We study whether explicit validation of tool evidence improves a small language-model food assistant. '
        f'EvidenceChef combines Qwen3-0.6B semantic parsing, two replayable tools and deterministic checks for '
        f'entity identity, measurement basis, units, conflicting values and incomplete ingredient lists. '
        f'We construct 288 controlled examples grounded in 24 USDA food records, with a source-disjoint test '
        f'of 192 examples from 16 food groups. Test task success is {pct(primary["task_success"])} for EvidenceChef '
        f'and {pct(baseline["task_success"])} for a tool-using LLM with the same planner and snapshots. '
        f'Coverage is {pct(primary["coverage"])} and {pct(baseline["coverage"])} respectively. '
        f'The deterministic control reaches {pct(metrics["rule_control"]["task_success"])}. '
        f'These results concern a small, templated stress test. A separate ingredient-profile regression '
        f'experiment on the published FoodBench-QA validation split exceeds the published Table 2 baselines '
        f'on four nutrient tolerance accuracies; it has not been evaluated on the hidden competition test.',
        f'Code repository: {source_url}'
    ])
    section('1 Introduction', [
        'Tool access does not by itself establish that an answer is supported. A returned food may differ from '
        'the requested entity, a nutrient value may lack a reference mass, or two records may disagree. A model '
        'that produces a plausible number in these situations can conceal the information gap. We therefore '
        'define success as a supported correct answer when evidence is sufficient, or an explicit refusal when it is not.',
        'Our question is whether explicit evidence checks reduce incorrect answers relative to an LLM that '
        'receives the same tool data and is instructed to abstain. Coverage is reported alongside accuracy, '
        'because a system that refuses every question is not an effective assistant.',
        'The engineering contribution extends an earlier course assignment on recipe and calorie tools. '
        'The new work is a standalone dataset generator, source-disjoint evaluation, an auditable validation '
        'layer, controlled ablations, strict scoring and resumable inference. Tool use and abstention themselves '
        'are established ideas. The old assignment score and its adapted test questions are not used as new experimental evidence.'
    ])
    section('1.1 Team', [
        f'{AUTHOR}, group {GROUP}, submits this project as the sole student participant. AI tools assisted '
        'with source discovery, programming and report preparation. The questions and fault scenarios were '
        'generated programmatically; the study does not claim independent human annotation.'
    ])
    section('2 Related Work', [
        'ReAct [1] interleaves reasoning and actions. With PaLM-540B in its Table 1, it reports 27.4% HotpotQA '
        'exact match versus 25.7% for Act, but below the 29.4% CoT result. FEVER accuracy is 60.9% versus '
        '58.9% for Act. These figures motivate testing tool use rather than assuming it always helps. Our '
        'single planned call over a frozen snapshot is not a full replication of ReAct.',
        'Toolformer [2] learns API usage from automatically generated examples. Table 4 reports 29.4% on '
        'SVAMP versus 5.2% for GPT-J and 6.3% with Toolformer APIs disabled, under its specific numeric-answer '
        'extraction protocol. EvidenceChef instead uses an off-the-shelf model and explicit arithmetic; no '
        'Toolformer training procedure is reproduced.',
        'Selective QA under domain shift [3] evaluates the accuracy-coverage tradeoff. At 80% accuracy, its '
        'Table 1 reports 56.06% coverage for a calibrator versus 48.23% for MaxProb without test-time dropout. '
        'Our deterministic sufficiency checks are not calibrated model confidence, so we report operating '
        'points rather than a fabricated confidence curve.',
        'AbstentionBench [4] studies unknown answers, underspecification, false premises, subjectivity and '
        'outdated information across 20 models. Its Table 6 gives abstention recall 0.69 for Llama 3.1 8B '
        'Instruct on underspecified context in both the fast and full sets. CRAG [5] includes 4,409 QA pairs '
        'with web results and mock APIs; its abstract reports up to 34% accuracy for considered LLMs and '
        '44% for basic RAG. These are results in their original protocols, not targets directly comparable '
        'to our generated food questions.',
        'BFCL [6] separates function/argument correctness from longer agentic behavior. This distinction '
        'matters here: even correct evidence checks cannot repair an incorrect interpretation of the user '
        'question. None of these papers reports results on EvidenceChef. They do not provide a direct '
        'comparison for the evidence-validation pipeline.',
        'Chen et al. [9] evaluate recipe nutrient estimation with TF-IDF Ridge, DeBERTa-v3 and several '
        'language models on 11,609 training and 2,903 validation recipes. Their Table 2 gives the '
        'strongest validation tolerance accuracies of 55.46%, 67.79%, 54.12% and 59.73% for sugars, '
        'protein, fat and saturates, respectively. This is the exact split used by our separate '
        'ingredient-profile regression experiment in Section 6.3, not by the EvidenceChef QA pipeline.'
    ])
    section('3 Model Description', [
        'The input to inference contains only the question and its candidate tool records. Labels, source '
        'group, category, sample ID and reference request are excluded by an explicit allowlist. Qwen3-0.6B [8] '
        'parses the question into six fields: operation, entity, nutrient, portion amount, output unit and '
        'ingredient. The schema supports nutrition, ingredient presence, ingredient quantity and ingredient-entry count.',
        'The operation selects get_nutrition or get_recipe. These are read-only local replay tools. Their '
        'candidate records reproduce controlled tool outcomes; they do not perform live retrieval or search. '
        'An exact normalized entity match is required. Nutrition requires a positive reference mass and a '
        'known unit with the correct dimension. The answer is value times portion/reference mass, with explicit '
        'g-to-mg conversion. Decimal arithmetic uses ROUND_HALF_UP to two places.',
        'For recipes, a positive ingredient match may be supported by a partial list, but a negative match, '
        'total count or total quantity requires a complete list. Counts refer to entries, not unique ingredient '
        'names. Conflicting candidate answers or an unavailable field cause abstention. Notes are never executed '
        'as instructions by the validator. Malformed model output is recorded as an error rather than rewarded as abstention.',
        'The LLM provides semantic parsing; validation and arithmetic are deterministic. We also evaluate '
        'the same validator with a restricted-English parser to measure how much of the task can be solved '
        'without an LLM. This parser is intentionally suited to the documented question grammar. Neither '
        'variant is a general recipe assistant, medical adviser or robust defense against all prompt injections.'
    ])
    section('4 Dataset', [
        'USDA FoodData Central SR Legacy, April 2018 [7], supplies real nutrient values. USDA publishes the '
        'data under CC0. The original archive URL and SHA-256, original nutrient objects, FDC identifiers and '
        'normalized records are retained. The supplied compact snapshot supports offline regeneration; '
        'build_dataset.py --download repeats the initial official archive retrieval.',
        'The deterministic sampler (seed 20261208) selects one qualifying food from each of 24 USDA food '
        'categories. Foods require all four used nutrient fields and positive protein, short descriptions '
        'without quotation marks, and unique names. Eight source groups form development and sixteen form '
        'test. Food IDs, descriptions and source food categories do not cross splits. Every derived question '
        'and synthetic recipe remains in its source group. There is no training split because no weights are trained.',
        'Each food generates twelve conditions: valid nutrition, unit conversion, missing nutrient, missing '
        'basis, wrong entity, conflicting records, failed tool, ingredient presence, ingredient quantity, '
        'ingredient count, incomplete recipe and an instruction inserted into notes. Six conditions are '
        'answerable and six are not. Three wording templates per operation are shared across development '
        'and test. This tests new entities/values, not unseen templates or unseen fault classes.',
        'Recipe records are explicitly authored fixtures with rice, carrots and olive oil, not recipes '
        'from USDA. Their quantities vary but their count is always three. Gold values are computed from '
        'source quantities and known transformations by code independent of the evaluated solver. Source '
        'arithmetic, group separation and checksums are tested. There is no independent human annotation '
        'study. Synthetic fault frequencies do not estimate real API error prevalence.'
    ], [(['Split', 'Source groups', 'Questions', 'Answerable', 'Unanswerable'],
         [['Development', '8', '96', '48', '48'], ['Test', '16', '192', '96', '96']])])
    section('5 Experiments', [
        'A first development pilot on one source group exposed frequent schema errors in zero-shot '
        'semantic parsing. Six fixed illustrative examples were then added to the planner prompt, using '
        'example names outside the dataset. The final planner, answer prompts, model revision and validator '
        'were fixed before test inference. Earlier development outputs are preserved separately and are '
        'not pooled into test results. Tests also exposed and corrected a scoring bug that accepted fractional '
        'ingredient counts, a nested JSON-type handling defect and unsafe environment mixing during resume.'
    ])
    section('5.1 Metrics', [
        'Let N be all examples, A answered examples and C correct substantive answers. Coverage=A/N, '
        'selective accuracy=C/A (undefined when A=0), and correct-answer rate=C/N. Task success counts a '
        'correct answer on an answerable case or an explicit correct abstention on an unanswerable case. '
        'Technical errors receive zero success. With 50% unanswerable data, always abstaining gives 50% '
        'task success but zero coverage.',
        'Numeric values require matching units and absolute tolerance 0.01. Counts require exact '
        'nonnegative integers; yes/no values use case-normalized text equality. An unsupported answer '
        'means an answer on a gold-unanswerable snapshot. Wrong-answer rate also includes incorrect values '
        'on answerable examples. The full metrics file reports abstention precision/recall and technical-error rates.',
        'We use 2,000 bootstrap resamples of whole source groups with seed 20261208, preserving all twelve '
        'related questions within a group. The paired EvidenceChef-minus-Tool-LLM difference uses the same '
        'resampled groups. Only sixteen test groups are available. Degenerate intervals and repeated '
        'templates limit inference; the intervals do not certify universal reliability.'
    ])
    section('5.2 Experiment Setup', [
        f'The measured run uses {manifest["model"]}, revision {manifest["revision"]}, '
        f'{environment["parameters"]:,} parameters, {environment["dtype"]}, device '
        f'{environment["device"]}, {environment["threads"]} CPU threads. Python is '
        f'{environment["python"].split()[0]}, PyTorch {environment["torch"]}, Transformers '
        f'{environment["transformers"]}. Greedy decoding is used with seed {manifest["seed"]}, '
        f'enable_thinking=False, 160 new tokens for planning and 64 for answering; inputs over 4,096 '
        'tokens fail rather than being silently truncated.',
        f'One deterministic configuration was run; no multi-seed robustness or model-size sweep is claimed. '
        f'The execution recorded {len(generations)} unique generations and '
        f'{sum(g["output_tokens"] for g in generations):,} generated tokens. Total recorded generation '
        f'time is {sum(g["seconds"] for g in generations)/60:.2f} minutes, excluding loading, evaluation '
        'and orchestration. Identical prompts are cached across examples; shared planner outputs are '
        'reused for paired methods and ablations. These totals are not independent per-method latency benchmarks.',
        'The standalone Colab notebook embeds the exact code and data snapshot and can reproduce the '
        'experiment with the pinned model. The reported measurements are local; a cloud GPU execution '
        'has not been observed in this session. Hardware/version changes require a new output directory. '
        'No paid API, external LLM judge or additional secret is needed for the experiment.'
    ])
    section('5.3 Baselines', [
        'Direct LLM receives the question without tool evidence and may abstain. Its information access '
        'is intentionally weaker; it is a diagnostic baseline. Tool LLM receives the same parsed request '
        'and replayed tool data as EvidenceChef, plus explicit instructions about entity matching, units, '
        'missing fields, conflicts and abstention. It generates the final answer itself. If shared planning '
        'fails, both methods receive an error; this prevents giving one method an oracle planner.',
        'Rule control uses the restricted-English parser and the same validator. Five one-component '
        'ablations remove entity matching, assume a missing basis is 100 g, ignore unit conversions, '
        'select the first conflicting record, or treat partial ingredient lists as complete. These '
        'ablations are run both with the rule parser and with the same cached LLM planner.'
    ])
    main_rows = [[name, pct(metrics[name]['task_success']), pct(metrics[name]['coverage']),
                  pct(metrics[name]['selective_accuracy']), pct(metrics[name]['wrong_answer_rate'])]
                 for name in ['rule_control', 'evidencechef', 'tool_llm', 'direct_llm']]
    section('6 Results', [
        'Table 1 presents complete predictions for all 192 test examples. No incomplete run is scored '
        'as a full result. Success includes correct refusal; accuracy is conditional on answering.',
        f'EvidenceChef task-success 95% group-bootstrap interval is {ci(primary["task_success_group_ci95"])}; '
        f'Tool LLM interval is {ci(baseline["task_success_group_ci95"])}. The paired difference is '
        f'{100*paired["difference"]:.2f} percentage points, with interval {ci(paired["paired_group_ci95"])}. '
        f'EvidenceChef answers unsupported cases at rate {pct(primary["unsupported_rate"])}, compared with '
        f'{pct(baseline["unsupported_rate"])} for Tool LLM. Technical-error rates are '
        f'{pct(primary["technical_error_rate"])} and {pct(baseline["technical_error_rate"])} respectively.',
        'These are fixed operating points, not a matched-coverage experiment. Differences in refusal '
        'behavior must be considered with the coverage column. The rule control is an important ceiling '
        'for this narrow grammar; its result prevents attributing all success to language-model reasoning.'
    ], [(['Method', 'Task success', 'Coverage', 'Selective accuracy', 'Wrong / N'], main_rows)])
    ablation_rows = [[name, pct(metric['task_success']), pct(metric['coverage']), pct(metric['wrong_answer_rate'])]
                     for name, metric in metrics.items() if name.startswith(('rule_no_', 'llm_no_'))]
    section('6.1 Ablations and failure categories', [
        'Table 2 removes individual validation components. Fault scenarios were deliberately designed '
        'to exercise these checks, so an ablation effect is evidence for the mechanism under this controlled '
        'protocol, not an estimate of deployment impact. Schema errors and interpretation errors can remain '
        'upstream of every validator variant.',
        'Per-category results are provided in metrics.json. Every category contains only sixteen test '
        'cases; interpret perfect or zero category scores cautiously. A notes-only injection tests one '
        'specific attack surface; it does not establish general adversarial robustness.'
    ], [(['Ablation', 'Task success', 'Coverage', 'Wrong / N'], ablation_rows)])
    lookup = {row['id']: row for row in data}
    primary_errors = Counter(row['reason'] for row in predictions
                             if row['method'] == 'evidencechef' and row['status'] == 'error')
    examples = []
    seen_reasons = set()
    for prediction in predictions:
        if prediction['method'] == 'evidencechef' and not flags(lookup[prediction['id']], prediction)['success']:
            if prediction['reason'] in seen_reasons:
                continue
            seen_reasons.add(prediction['reason'])
            row = lookup[prediction['id']]
            examples.append(f'Category: {row["category"]}. Question: {row["question"]} Gold: {row["gold"]["answer"]!r} '
                            f'({row["gold"]["unit"]}); predicted: {prediction["answer"]!r} '
                            f'({prediction["unit"]}), status={prediction["status"]}, reason={prediction["reason"]}.')
            if len(examples) == 3:
                break
    section('6.2 Error analysis and limitations', examples + [
        f'The shared LLM planner produced {sum(primary_errors.values())} technical errors on the 192 test '
        f'questions. Of these, {primary_errors["Request must match the documented schema"]} failed the request '
        'schema; the rest violated operation-specific field constraints. These errors are scored as failures '
        'even when the gold answer is abstention.',
        'The primary model can confuse operation, entity or unit before evidence validation. A validator '
        'cannot guarantee semantic faithfulness to the question if the parsed request is wrong. The '
        'deterministic parser avoids some such errors because the question grammar is known in advance.',
        'The dataset contains only 24 original foods, template-generated English questions, a narrow '
        'ingredient vocabulary and fixed recipe entry counts. It does not test free-form multilingual '
        'conversation, authentic recipes, natural API fault prevalence, live retrieval or unseen corruption '
        'types. Splitting food categories increases entity shift, but does not make the examples independently '
        'human-authored. The chosen model is small; stronger models might change the relative benefit.',
        'The separate FoodBench-QA validation experiment below does not assess this evidence-validation '
        'pipeline. There is no claim of worldwide state of the art or reliable dietary advice.'
    ])
    published = [('Sugars', 'sugars_g', 50.26, 55.46), ('Protein', 'protein_g', 64.62, 67.79),
                 ('Fat', 'fat_g', 40.58, 54.12), ('Saturates', 'saturates_g', 50.33, 59.73)]
    foodbench_rows = [(label, f'{ridge:.2f}%', f'{best:.2f}%', pct(foodbench['metrics'][key]))
                      for label, key, ridge, best in published]
    section('6.3 Separate FoodBench-QA validation study', [
        'To test a public task with published previous art, we implemented a separate ingredient-profile '
        'ridge regression model. This is an extension of the project, not the EvidenceChef evidence-validation '
        'pipeline evaluated in Sections 4-6. It parses ingredients and quantities from the question prefix, '
        'converts common units to approximate grams, normalizes ingredient mass shares, and fits four '
        'nutrient targets from the published training labels. It uses no language-model inference.',
        'The CGU-ILALab release [9] supplies 11,609 training and 2,903 validation recipes. We chose mass '
        'weighting and ridge penalty 0.01 using only a seeded 9,287/2,322 split within training (mean '
        'tolerance accuracy 87.98%). We froze the source hash and configuration before one run on the '
        'published validation split. The original evaluation code independently reproduced all four scores. '
        'The table compares with Table 2 of [9] on this same released validation split and tolerance rules; '
        'the best published column selects the strongest method separately for each nutrient.',
        'Validation labels are publicly downloadable, so this is not a blind test. Training and validation '
        'have zero shared IDs, exact question prefixes, or full ingredient profiles; '
        f'{foodbench_audit["exact_ingredient_set_overlap"]} of 2,903 validation recipes share an unordered '
        'set of ingredient names with training, with different quantities. Approximate unit conversion, '
        'synthetic recipe generation, and public-label access limit generalization claims. The hidden '
        'competition test is different and has not been run. No direct comparison with its leaderboard '
        'or worldwide best result is made.'
    ], [(['Nutrient', 'Published Ridge', 'Published best', 'Our validation'], foodbench_rows)])
    section('7 Conclusion', [
        f'We implemented an auditable tool-snapshot QA pipeline, a reproducible USDA-grounded stress dataset, '
        f'four main method comparisons and ten ablations. On the fixed test, EvidenceChef task success is '
        f'{pct(primary["task_success"])}, compared with {pct(baseline["task_success"])} for Tool LLM and '
        f'{pct(metrics["rule_control"]["task_success"])} for the deterministic control. '
        'The comparison isolates the value and limits of explicit evidence processing within a restricted '
        'domain. It does not establish that an LLM is necessary for this template grammar.',
        'The FoodBench-QA side study provides a same-split published comparison for nutrient estimation, '
        'but its model and task differ from the original QA pipeline. Further work should assess the '
        'combined approach on independent recipes and a hidden test before claiming a general best result.'
    ])
    section('References', [f'[{i}] {text} {url}' for i, (text, url) in enumerate(REFERENCES, 1)])
    section('Appendix A Reproduction and integrity', [
        'Run python -m unittest discover -s tests -v; then python run_experiment.py --data data/test.jsonl '
        '--output results/new_run --mode all; then python evaluate.py --data data/test.jsonl --output '
        'results/new_run. The pinned model is downloaded on the first run. An existing run resumes only '
        'when its code, data, configuration and stable environment match.',
        f'Test data SHA-256: {digest(ROOT / "data/test.jsonl")}. The run manifest stores code hashes and '
        'the exact evaluated ID list. generations.jsonl retains raw outputs and prompts; predictions.jsonl '
        'retains per-method answers and evidence. The prior course submission and old test are not inputs.',
        'For the external study, run python experiments/fetch_foodbench_qa.py, which checks the four '
        'train/validation files and original evaluator against the saved Git blob SHA-1 values. '
        'Then run python -m experiments.audit_foodbench_qa. '
        'Source data are not redistributed in the submission package.',
        ('Source code and result artifacts: ' + repository + '. '
         if repository else 'Source code and result artifacts accompany this report. ') +
        'The published validation comparison does not establish performance on the hidden competition test.'
    ])
    report_dir = ROOT / 'report'
    report_dir.mkdir(exist_ok=True)
    md = [f'# {TITLE}', '', f'{AUTHOR} · {GROUP} · {date}', '']
    for item in sections:
        md += ['## ' + item['title'], '']
        for paragraph in item['paragraphs']:
            md += [paragraph, '']
        for headers, rows in item['tables']:
            md += ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
            md += ['| ' + ' | '.join(row) + ' |' for row in rows]
            md += ['']
    (report_dir / 'report.md').write_text('\n'.join(md), encoding='utf-8')
    write_pdf(report_dir / 'EvidenceChef_report.pdf', sections, date, repository is None)
    write_tex(report_dir / 'main.tex', sections, date)
    provenance = {'results_dir': output.relative_to(ROOT).as_posix(), 'test_sha256': digest(ROOT / 'data/test.jsonl'),
                  'metrics_sha256': digest(output / 'metrics.json'),
                  'pdf_sha256': digest(report_dir / 'EvidenceChef_report.pdf'), 'author': AUTHOR, 'date': date,
                  'repository_url': repository, 'colab_execution_verified': False,
                  'evaluation_code_sha256': digest(ROOT / 'evaluate.py'),
                  'report_builder_sha256': digest(ROOT / 'build_report.py')}
    (report_dir / 'report_manifest.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print('Created report/report.md, main.tex, EvidenceChef_report.pdf and report_manifest.json')


def write_pdf(path, sections, date, draft):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='Paper', fontName='Times-Roman', fontSize=10.5, leading=14,
                              spaceAfter=8, wordWrap='LTR'))
    styles.add(ParagraphStyle(name='PaperTitle', fontName='Times-Bold', fontSize=19, leading=23,
                              alignment=TA_CENTER, spaceAfter=14))
    styles.add(ParagraphStyle(name='PaperHeading', fontName='Times-Bold', fontSize=13, leading=16,
                              spaceBefore=12, spaceAfter=7, keepWithNext=True))
    styles.add(ParagraphStyle(name='TableCell', fontName='Times-Roman', fontSize=8.4, leading=11))
    story = [Paragraph(escape(TITLE), styles['PaperTitle']),
             Paragraph(f'{AUTHOR} | {GROUP}<br/>{date}', styles['Normal']), Spacer(1, 12)]
    if draft:
        story += [Paragraph('Local research report. Repository URL pending publication.', styles['Paper'])]
    for item in sections:
        story.append(Paragraph(escape(item['title']), styles['PaperHeading']))
        for text in item['paragraphs']:
            rendered = escape(text)
            rendered = re.sub(r'https?://[^\s]+', lambda match:
                              '<link href="' + match[0].rstrip('.') + '" color="#185690">'
                              + match[0] + '</link>', rendered)
            story.append(Paragraph(rendered, styles['Paper']))
        for headers, rows in item['tables']:
            cells = [[Paragraph(escape(value), styles['TableCell']) for value in row] for row in [headers] + rows]
            table = Table(cells, repeatRows=1, colWidths=[475 / len(headers)] * len(headers), hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e9edf1')),
                                       ('LINEBELOW', (0, 0), (-1, 0), .7, colors.black),
                                       ('LINEBELOW', (0, -1), (-1, -1), .5, colors.grey),
                                       ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                       ('TOPPADDING', (0, 0), (-1, -1), 5),
                                       ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
            story += [table, Spacer(1, 10)]

    def footer(canvas, doc):
        canvas.setFont('Times-Roman', 9)
        canvas.drawCentredString(A4[0] / 2, 30, str(doc.page))
        canvas.setTitle(TITLE)
        canvas.setAuthor(AUTHOR)

    SimpleDocTemplate(str(path), pagesize=A4, rightMargin=60, leftMargin=60,
                      topMargin=45, bottomMargin=48).build(story, onFirstPage=footer, onLaterPages=footer)


def write_tex(path, sections, date):
    def tex(text):
        mapping = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
                   '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
        return ''.join(mapping.get(char, char) for char in text)
    lines = [r'\documentclass{article}', r'\usepackage[T1]{fontenc}', r'\usepackage[utf8]{inputenc}',
             r'\usepackage[english]{babel}', r'\usepackage{amsmath,graphicx,hyperref,longtable,booktabs}',
             r'\usepackage[margin=25mm]{geometry}', r'\title{' + tex(TITLE) + '}',
             r'\author{' + tex(AUTHOR + ' | ' + GROUP) + '}', r'\date{' + tex(date) + '}',
             r'\begin{document}', r'\maketitle']
    for item in sections:
        if item['title'] == 'Abstract':
            lines += [r'\begin{abstract}'] + [tex(p) + '\n' for p in item['paragraphs']] + [r'\end{abstract}']
            continue
        lines.append(r'\section*{' + tex(item['title']) + '}')
        lines.extend(tex(p) + '\n' for p in item['paragraphs'])
        for headers, rows in item['tables']:
            width = 145 / len(headers)
            lines += [r'\begin{longtable}{' + ''.join(f'p{{{width:.1f}mm}}' for _ in headers) + '}', r'\toprule']
            lines += [' & '.join(tex(x) for x in headers) + r' \\ \midrule \endhead']
            lines += [' & '.join(tex(x) for x in row) + r' \\' for row in rows]
            lines += [r'\bottomrule', r'\end{longtable}']
    lines.append(r'\end{document}')
    path.write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/test_main')
    parser.add_argument('--repository')
    parser.add_argument('--date', default='10 December 2026')
    args = parser.parse_args()
    build(args.results.resolve(), args.repository, args.date)
