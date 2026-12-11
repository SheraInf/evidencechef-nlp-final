"""Replay the frozen external validation run with the source paper's evaluator."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

from experiments import foodbench_qa as study

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'tmp/foodbench_qa'


def blob_sha1(path):
    content = path.read_bytes()
    return hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest()


def main():
    protocol = json.loads((ROOT / 'results/foodbench_qa_protocol.json').read_text())
    assert hashlib.sha256(Path(study.__file__).read_bytes()).hexdigest() == protocol['code_sha256']
    for name, expected in protocol['git_blob_sha1'].items():
        assert blob_sha1(DATA / name) == expected, name
    assert blob_sha1(DATA / 'nutrient_utils.py') == '4dd9e3da84a66c39ebd2521db49713487c86cfd2'
    train_x, train_y, train_ids = study.load('train')
    test_x, test_y, test_ids = study.load('test')
    assert len(train_x) == 11609 and len(test_x) == 2903
    assert not set(train_ids) & set(test_ids)
    train_prompts = (DATA / 'train.txt').read_text(encoding='utf-8').splitlines()
    test_prompts = (DATA / 'test.txt').read_text(encoding='utf-8').splitlines()
    prompt_prefix = lambda line: line.split('[/INST]', 1)[0]
    train_prefixes = {prompt_prefix(line) for line in train_prompts}
    exact_prompt_overlap = sum(prompt_prefix(line) in train_prefixes for line in test_prompts)
    train_profiles = {tuple(sorted(recipe)) for recipe in train_x}
    exact_profile_overlap = sum(tuple(sorted(recipe)) in train_profiles for recipe in test_x)
    train_ingredient_sets = {frozenset(name for name, _ in recipe) for recipe in train_x}
    ingredient_set_overlap = sum(frozenset(name for name, _ in recipe) in train_ingredient_sets
                                 for recipe in test_x)
    assert study.ingredients((DATA / 'test.txt').read_text(encoding='utf-8').splitlines()[0].split('[/INST]')[0]
                             + '[/INST] deliberately changed answer') == test_x[0]
    vocabulary = {name: i for i, name in enumerate(sorted({name for row in train_x for name, _ in row}))}
    mode, alpha = protocol['selected_mode'], protocol['selected_alpha']
    predictions = np.maximum(0, study.matrix(test_x, vocabulary, mode) @
                             study.fit(study.matrix(train_x, vocabulary, mode), train_y, alpha))
    spec = importlib.util.spec_from_file_location('official_nutrient_utils', DATA / 'nutrient_utils.py')
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    measured = {target: official.evaluate_accuracy(test_y[:, j], predictions[:, j], target)
                for j, target in enumerate(study.TARGETS)}
    saved = json.loads((ROOT / 'results/foodbench_qa_test.json').read_text())
    assert all(abs(measured[target] - saved['metrics'][target]) < 1e-6 for target in study.TARGETS)
    rows = [{'case_id': case_id, 'nutrients_per_100g': dict(zip(study.TARGETS, values.round(4).tolist()))}
            for case_id, values in zip(test_ids, predictions)]
    (ROOT / 'results/foodbench_qa_predictions.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    audit = {'n': len(rows), 'official_accuracy': measured,
                      'train_test_id_overlap': 0, 'data_blobs_verified': True,
                      'frozen_code_verified': True,
                      'exact_prompt_overlap': exact_prompt_overlap,
                      'exact_ingredient_profile_overlap': exact_profile_overlap,
                      'exact_ingredient_set_overlap': ingredient_set_overlap}
    (ROOT / 'results/foodbench_qa_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
