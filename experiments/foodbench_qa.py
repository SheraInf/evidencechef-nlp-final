"""Ingredient-profile regression on the published CGU-ILALab FoodBench-QA split.

Data stay in tmp/foodbench_qa (excluded from the release). Select mode and alpha
on --phase dev; run --phase test once with those fixed values.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'tmp/foodbench_qa'
TARGETS = ('sugars_g', 'protein_g', 'fat_g', 'saturates_g')
UNITS = ('tablespoon', 'teaspoon', 'pound', 'ounce', 'quart', 'gallon',
         'liter', 'pinch', 'pint', 'dash', 'drop', 'scoop', 'cup', 'kg', 'ml', 'g')
GRAMS = {'g': 1, 'kg': 1000, 'ml': 1, 'liter': 1000, 'cup': 240,
         'teaspoon': 5, 'tablespoon': 15, 'ounce': 28.35, 'pound': 453.6,
         'quart': 946, 'pint': 473, 'gallon': 3785, 'pinch': .4,
         'dash': .6, 'drop': .05, 'scoop': 30}
ITEM_START = re.compile(r',\s+(?=\d+(?:/\d+)?\s)')
AMOUNT = re.compile(r'^\s*(\d+(?:\s+\d+/\d+|/\d+|\.\d+)?)\s*(.*)$')
UNIT = re.compile(r'^(' + '|'.join(UNITS) + r')(?:s|es)?\b\s*', re.I)


def quantity(raw):
    if ' ' in raw:
        whole, frac = raw.split(' ', 1)
        a, b = frac.split('/')
        return float(whole) + int(a) / int(b)
    if '/' in raw:
        a, b = raw.split('/')
        return int(a) / int(b)
    return float(raw)


def ingredients(line):
    match = re.search(r'ingredients:\s*(.*?)\s*\[/INST\]', line, re.I)
    if not match:
        raise ValueError('Missing ingredient list')
    result = []
    for item in ITEM_START.split(match.group(1)):
        amount = AMOUNT.match(item)
        count, rest = (quantity(amount[1]), amount[2]) if amount else (1., item)
        unit = UNIT.match(rest)
        mass = count * GRAMS.get(unit[1].lower(), 1.) if unit else count
        name = rest[unit.end():] if unit else rest
        name = re.sub(r'\s+', ' ', name.strip(' ,').lower())
        if name and mass > 0:
            result.append((name, mass))
    return result


def load(split):
    lines = (DATA / f'{split}.txt').read_text(encoding='utf-8').splitlines()
    labels = json.loads((DATA / f'{split}.json').read_text(encoding='utf-8'))
    if len(lines) != len(labels) or len({row['case_id'] for row in labels}) != len(labels):
        raise ValueError('Split length or IDs invalid')
    x = [ingredients(line) for line in lines]
    y = np.array([[float(row['nutrients_per_100g'][name]) for name in TARGETS]
                  for row in labels], dtype=np.float64)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError('Invalid nutrient target')
    return x, y, [row['case_id'] for row in labels]


def matrix(recipes, vocabulary, mode):
    x = np.zeros((len(recipes), len(vocabulary) + 2), dtype=np.float64)
    x[:, -1] = 1.  # intercept
    for i, recipe in enumerate(recipes):
        total = sum(mass if mode == 'mass' else 1 for _, mass in recipe)
        if not total:
            continue
        for name, mass in recipe:
            x[i, vocabulary.get(name, len(vocabulary))] += (mass if mode == 'mass' else 1) / total
    return x


def fit(x, y, alpha):
    penalty = np.eye(x.shape[1]) * alpha
    penalty[-1, -1] = 0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def score(y, prediction):
    difference = np.abs(y - prediction)
    tolerances = np.stack((np.where(y[:, 0] <= 10, 2, np.where(y[:, 0] <= 40, .2*y[:, 0], 8)),
                           np.where(y[:, 1] <= 10, 2, np.where(y[:, 1] <= 40, .2*y[:, 1], 8)),
                           np.where(y[:, 2] <= 10, 1.5, np.where(y[:, 2] <= 40, .2*y[:, 2], 8)),
                           np.where(y[:, 3] < 4, .8, .2*y[:, 3])), axis=1)
    return dict(zip(TARGETS, np.mean(difference <= tolerances, axis=0).round(6).tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('dev', 'test'), required=True)
    parser.add_argument('--mode', choices=('mass', 'equal'))
    parser.add_argument('--alpha', type=float)
    args = parser.parse_args()
    train_x, train_y, train_ids = load('train')
    if args.phase == 'dev':
        rng = np.random.default_rng(20261211)
        order = rng.permutation(len(train_x))
        fit_ids, eval_ids = order[round(.2*len(order)):], order[:round(.2*len(order))]
        vocabulary = {name: i for i, name in enumerate(sorted({name for index in fit_ids
                                                                 for name, _ in train_x[index]}))}
        results = []
        for mode in ('mass', 'equal'):
            x_fit = matrix([train_x[i] for i in fit_ids], vocabulary, mode)
            x_eval = matrix([train_x[i] for i in eval_ids], vocabulary, mode)
            for alpha in (.01, .1, 1., 10.):
                pred = np.maximum(0, x_eval @ fit(x_fit, train_y[fit_ids], alpha))
                metrics = score(train_y[eval_ids], pred)
                results.append({'mode': mode, 'alpha': alpha, 'mean_accuracy': round(np.mean(list(metrics.values())), 6),
                                'metrics': metrics})
        results.sort(key=lambda row: row['mean_accuracy'], reverse=True)
        output = {'phase': 'dev', 'seed': 20261211, 'fit_n': len(fit_ids), 'eval_n': len(eval_ids),
                  'vocabulary': len(vocabulary), 'results': results}
        (ROOT / 'results/foodbench_qa_dev.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    else:
        if args.mode is None or args.alpha is None or args.alpha <= 0:
            parser.error('--phase test requires fixed --mode and positive --alpha')
        test_x, test_y, test_ids = load('test')
        if set(train_ids) & set(test_ids):
            raise ValueError('Train/test ID overlap')
        vocabulary = {name: i for i, name in enumerate(sorted({name for row in train_x for name, _ in row}))}
        pred = np.maximum(0, matrix(test_x, vocabulary, args.mode) @
                          fit(matrix(train_x, vocabulary, args.mode), train_y, args.alpha))
        output = {'phase': 'test', 'mode': args.mode, 'alpha': args.alpha, 'n': len(test_ids),
                  'metrics': score(test_y, pred)}
        (ROOT / 'results/foodbench_qa_test.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    assert quantity('14') == 14 and quantity('1 1/2') == 1.5
    main()
