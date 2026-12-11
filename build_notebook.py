"""Create a standalone Colab notebook with the exact code/data snapshot embedded."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent


def build():
    filenames = ['evidencechef.py', 'run_experiment.py', 'evaluate.py', 'build_dataset.py',
                 'requirements.txt', 'data/source_foods.json', 'data/dev.jsonl',
                 'data/test.jsonl', 'data/manifest.json']
    filenames += [str(p.relative_to(ROOT)).replace('\\', '/') for p in sorted((ROOT / 'tests').glob('test_*.py'))]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in filenames:
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 8, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (ROOT / name).read_bytes())
    payload = buffer.getvalue()
    encoded = base64.b64encode(payload).decode()
    checksum = hashlib.sha256(payload).hexdigest()
    cells = []

    def markdown(text):
        cells.append(dict(cell_type='markdown', metadata={}, source=text.splitlines(keepends=True), id=f'cell-{len(cells):02}'))

    def code(text):
        cells.append(dict(cell_type='code', metadata={}, source=text.splitlines(keepends=True),
                          execution_count=None, outputs=[], id=f'cell-{len(cells):02}'))

    markdown('''# EvidenceChef — воспроизводимый эксперимент
**Sherkhan Yerkebay, IT3-2401AI**

Включите GPU: Runtime → Change runtime type → GPU. Затем Run all.
Все данные и исходники встроены в этот файл; репозиторий и ключи API не требуются.
Модель Qwen3-0.6B загружается из Hugging Face (около 1,2 ГБ весов); нужен интернет.
Архив USDA повторно не скачивается: используется небольшой сохранённый CC0-снимок.

Это контролируемый stress benchmark, не доказательство SotA. В нём 192 test-вопроса
из 16 независимых исходных групп; 50% требуют отказа. Эксперимент не является
медицинской оценкой данных USDA. Отказы, ошибки и coverage публикуются вместе.

Код проверен локально; факт выполнения этого ноутбука в Colab определяется только
выходами вашей сессии. Готовых модельных результатов в ячейках нет.
''')
    code('''import importlib.util
import subprocess
import sys
if importlib.util.find_spec("torch") is None:
    raise RuntimeError("В Colab должен быть установлен PyTorch. Выберите стандартный GPU runtime.")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "safetensors>=0.4.3"])
''')
    code(f'''import base64, hashlib, io, os, zipfile
from pathlib import Path
payload = base64.b64decode({encoded!r})
assert hashlib.sha256(payload).hexdigest() == {checksum!r}
root = Path("/content/evidencechef").resolve()
root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for entry in archive.infolist():
        target = (root / entry.filename).resolve()
        if root not in target.parents or entry.file_size > 10_000_000:
            raise ValueError("Unsafe embedded archive member")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(entry))
os.chdir(root)
print("Код и данные:", root)
''')
    code('''import torch, transformers
print("PyTorch:", torch.__version__, "Transformers:", transformers.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (медленнее)")
subprocess.check_call([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
''')
    markdown('''## Итоговый запуск
Greedy decoding, фиксированная модель/revision и prompts. Промпты не содержат gold,
category или эталонный request. Сравниваются rule control, Tool LLM, Direct LLM,
EvidenceChef и пять абляций для каждого структурированного решателя.

При прерывании повторите следующую ячейку: уже сохранённые ответы пропускаются.
При изменении кода, данных или настроек выберите новую папку результата.
Не подбирайте настройки на test; для изменения prompts используйте data/dev.jsonl.
''')
    code('''from pathlib import Path
OUTPUT = "results/colab_test"
subprocess.check_call([sys.executable, "run_experiment.py", "--data", "data/test.jsonl",
                       "--output", OUTPUT, "--mode", "all"])
subprocess.check_call([sys.executable, "evaluate.py", "--data", "data/test.jsonl", "--output", OUTPUT])
''')
    code('''from IPython.display import Markdown, display
display(Markdown((Path(OUTPUT) / "RESULTS.md").read_text(encoding="utf-8")))
''')
    markdown('''## Сохранить результаты
Скачайте архив до закрытия Colab. Он содержит все предсказания, реальные prompts,
настройки, версии, контрольные суммы, метрики и интервалы по группам.
Не заменяйте ими локальные результаты без указания нового устройства и запуска.
''')
    code('''import shutil
from google.colab import files
archive = shutil.make_archive("evidencechef_colab_results", "zip", root_dir=OUTPUT)
files.download(archive)
''')
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.10'}, 'accelerator': 'GPU',
        'evidencechef_payload_sha256': checksum}, 'cells': cells}
    target = ROOT / 'EvidenceChef_Colab.ipynb'
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    # Syntax-check every code cell without executing downloads or inference.
    for cell in cells:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), cell['id'], 'exec')
    print(f'Created {target.name}; {len(cells)} cells; payload SHA256 {checksum}')


if __name__ == '__main__':
    build()
