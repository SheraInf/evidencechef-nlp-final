"""Package explicit project artifacts; never include weights, secrets or raw archive."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent


def build():
    required = ['EvidenceChef_Colab.ipynb', 'report/EvidenceChef_report.pdf',
                'results/test_main/metrics.json']
    for name in required:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(f'Cannot package incomplete deliverables: {name}')
    paths = set()
    for pattern in ['README.md', 'DATASET_CARD.md', 'RELATED_WORK.md', 'BENCHMARK_AUDIT.md',
                    'THIRD_PARTY_NOTICES.md', '*.py', 'requirements.txt', '.gitignore', '.gitattributes',
                    'EvidenceChef_Colab.ipynb', 'tests/test_*.py', 'data/*.json', 'data/*.jsonl',
                    'report/*.pdf', 'report/*.tex', 'report/*.bib', 'report/*.md', 'report/*manifest.json',
                    'experiments/*.py', 'experiments/requirements.txt', 'results/foodbench_qa*.json']:
        paths.update(path for path in ROOT.glob(pattern) if path.is_file())
    for folder in ['dev_pilot', 'dev_pilot_v2', 'test_main']:
        for filename in ['predictions.jsonl', 'generations.jsonl', 'run_manifest.json',
                         'environment.json', 'metrics.json', 'RESULTS.md']:
            path = ROOT / 'results' / folder / filename
            if path.is_file():
                paths.add(path)
    inventory = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in sorted(paths)}
    target = ROOT / 'EvidenceChef_submission.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in inventory:
            info = zipfile.ZipInfo('EvidenceChef/' + name, date_time=(2026, 12, 10, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (ROOT / name).read_bytes())
        archive.writestr('EvidenceChef/FILE_CHECKSUMS.json', json.dumps(inventory, indent=2))
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP integrity check failed')
        for name, expected in inventory.items():
            assert hashlib.sha256(archive.read('EvidenceChef/' + name)).hexdigest() == expected
        assert all('/raw/' not in name and '/.venv' not in name and 'model_cache' not in name
                   for name in archive.namelist())
    (ROOT / 'RELEASE_MANIFEST.json').write_text(json.dumps({
        'archive': target.name, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
        'files': len(inventory) + 1, 'size_bytes': target.stat().st_size}, indent=2), encoding='utf-8', newline='\n')
    print(f'Created {target.name}: {len(inventory)+1} files, {target.stat().st_size:,} bytes')


if __name__ == '__main__':
    build()
