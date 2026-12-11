"""Strict paired evaluation with group bootstrap intervals; standard library only."""
import argparse
import json
import random
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from run_experiment import digest, read_jsonl


def correct_answer(prediction, gold, kind=None):
    if prediction['status'] != 'answered' or prediction['answer'] is None or not gold['answerable']:
        return False
    if prediction['unit'] != gold['unit']:
        return False
    expected, actual = str(gold['answer']).strip().casefold(), str(prediction['answer']).strip().casefold()
    try:
        left, right = Decimal(actual), Decimal(expected)
        if kind == 'count' or (kind is None and gold['unit'] is None):
            return (left.is_finite() and right.is_finite() and left >= 0
                    and left == left.to_integral_value() and left == right)
        return left.is_finite() and right.is_finite() and abs(left - right) <= Decimal('.01')
    except InvalidOperation:
        return actual == expected


def flags(row, prediction):
    answered = prediction['status'] == 'answered' and prediction['answer'] is not None
    correct = correct_answer(prediction, row['gold'], row.get('reference_request', {}).get('kind'))
    abstained = prediction['status'] == 'abstained' and prediction['answer'] is None
    unanswerable = not row['gold']['answerable']
    return {'answered': int(answered), 'correct': int(correct),
            'success': int(correct or (abstained and unanswerable)),
            'unsupported': int(answered and unanswerable),
            'wrong_answer': int(answered and not correct),
            'error': int(prediction['status'] == 'error'),
            'abstained': int(abstained), 'correct_abstention': int(abstained and unanswerable),
            'unanswerable': int(unanswerable)}


def ratio(a, b):
    return a / b if b else None


def summarize(items):
    n = len(items)
    sums = {key: sum(row[key] for row in items) for key in items[0]}
    return {'n': n, 'answered': sums['answered'], 'correct': sums['correct'],
            'coverage': sums['answered'] / n, 'selective_accuracy': ratio(sums['correct'], sums['answered']),
            'correct_answer_rate': sums['correct'] / n, 'task_success': sums['success'] / n,
            'unsupported_rate': sums['unsupported'] / n,
            'unsupported_among_answers': ratio(sums['unsupported'], sums['answered']),
            'wrong_answer_rate': sums['wrong_answer'] / n,
            'abstention_precision': ratio(sums['correct_abstention'], sums['abstained']),
            'abstention_recall': ratio(sums['correct_abstention'], sums['unanswerable']),
            'technical_error_rate': sums['error'] / n}


def interval(group_values, seed=20261208, repeats=2000):
    """Resample independent source groups, retaining every within-group question."""
    rng = random.Random(seed)
    groups = list(group_values.values())
    if len(groups) < 2:
        return None
    estimates = []
    for _ in range(repeats):
        sample = [group for _ in groups for group in [rng.choice(groups)]]
        estimates.append(sum(sum(g) for g in sample) / sum(len(g) for g in sample))
    estimates.sort()
    return [estimates[int(.025 * repeats)], estimates[min(repeats - 1, int(.975 * repeats))]]


def evaluate(data_path, output):
    output = Path(output)
    manifest = json.loads((output / 'run_manifest.json').read_text())
    if digest(data_path) != manifest['data_sha256']:
        raise ValueError('Dataset hash differs from inference manifest')
    rows = {row['id']: row for row in read_jsonl(data_path)}
    if len(rows) != len(read_jsonl(data_path)):
        raise ValueError('Duplicate dataset IDs')
    selected = set(manifest['ids'])
    if not selected <= rows.keys() or len(selected) != len(manifest['ids']):
        raise ValueError('Invalid manifest IDs')
    predictions = read_jsonl(output / 'predictions.jsonl')
    keyed = {(p['id'], p['method']): p for p in predictions}
    expected = {(identity, method) for identity in selected for method in manifest['methods']}
    if len(keyed) != len(predictions) or set(keyed) != expected:
        raise ValueError('Incomplete, duplicate or unexpected predictions; no partial result is scored as full')
    metrics, by_category, row_flags = {}, {}, {}
    for method in manifest['methods']:
        values, categories, grouped = [], defaultdict(list), defaultdict(list)
        for identity in manifest['ids']:
            row, prediction = rows[identity], keyed[(identity, method)]
            if prediction['status'] not in {'answered', 'abstained', 'error'}:
                raise ValueError('Invalid status')
            if (prediction['status'] == 'answered') != (prediction['answer'] is not None):
                raise ValueError('Answer/status mismatch')
            item = flags(row, prediction)
            values.append(item)
            categories[row['category']].append(item)
            grouped[row['source_group']].append(item['success'])
            row_flags[(identity, method)] = item
        metrics[method] = {**summarize(values), 'source_groups': len(grouped),
                           'task_success_group_ci95': interval(grouped)}
        by_category[method] = {key: summarize(value) for key, value in categories.items()}
    comparison = None
    if {'evidencechef', 'tool_llm'} <= metrics.keys():
        differences = defaultdict(list)
        for identity in manifest['ids']:
            differences[rows[identity]['source_group']].append(
                row_flags[(identity, 'evidencechef')]['success'] - row_flags[(identity, 'tool_llm')]['success'])
        comparison = {'metric': 'task_success', 'left': 'evidencechef', 'right': 'tool_llm',
                      'difference': metrics['evidencechef']['task_success'] - metrics['tool_llm']['task_success'],
                      'paired_group_ci95': interval(differences)}
    result = {'schema_version': 1, 'data_sha256': manifest['data_sha256'],
              'numeric_absolute_tolerance': .01, 'bootstrap_repeats': 2000,
              'metrics': metrics, 'by_category': by_category, 'paired_comparison': comparison,
              'limitations': ['Controlled generated questions, not independently human-annotated natural traffic.',
                              'An interval with identical endpoints does not prove population certainty.',
                              'Unsupported here means answering a gold-unanswerable snapshot; factual errors are separate.']}
    (output / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# Measured results', '', '| Method | N | Task success | Coverage | Accuracy among answers | Wrong answers / N |',
             '|---|---:|---:|---:|---:|---:|']
    for name, metric in metrics.items():
        accuracy = 'undefined' if metric['selective_accuracy'] is None else f"{metric['selective_accuracy']:.3f}"
        lines.append(f"| {name} | {metric['n']} | {metric['task_success']:.3f} | {metric['coverage']:.3f} | {accuracy} | {metric['wrong_answer_rate']:.3f} |")
    lines += ['', 'Generated only from complete saved predictions. Confidence intervals and category results: metrics.json.',
              'No SotA claim; this is a controlled benchmark.']
    (output / 'RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.data, args.output)
    print(json.dumps(result['metrics'], indent=2))
