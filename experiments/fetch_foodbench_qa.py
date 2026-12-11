"""Fetch the published FoodBench-QA split and verify the frozen source blobs."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'tmp/foodbench_qa'
BASE = 'https://raw.githubusercontent.com/ila-lab/FoodBench-QA/main/'
SOURCE = {name: f'data/dataset_training_nutrient_estimation_{name}'
          for name in ('train.txt', 'train.json', 'test.txt', 'test.json')}
SOURCE['nutrient_utils.py'] = 'utils/nutrient_utils.py'
EVALUATOR_SHA1 = '4dd9e3da84a66c39ebd2521db49713487c86cfd2'


def git_blob_sha1(content):
    return hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true', help='Check existing files without network access')
    args = parser.parse_args()
    protocol = json.loads((ROOT / 'results/foodbench_qa_protocol.json').read_text(encoding='utf-8'))
    expected = dict(protocol['git_blob_sha1'], **{'nutrient_utils.py': EVALUATOR_SHA1})
    DEST.mkdir(parents=True, exist_ok=True)
    for name, remote_path in SOURCE.items():
        path = DEST / name
        if path.is_file() and git_blob_sha1(path.read_bytes()) == expected[name]:
            print(f'OK {name} {expected[name]}')
            continue
        if args.verify_only:
            raise ValueError(f'Missing or changed source file: {path}')
        with urlopen(BASE + remote_path, timeout=30) as response:
            content = response.read()
        if git_blob_sha1(content) != expected[name]:
            raise ValueError(f'Source hash changed: {remote_path}')
        path.write_bytes(content)
        print(f'Downloaded {name} {expected[name]}')


if __name__ == '__main__':
    main()
