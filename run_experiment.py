"""Reproducible, resumable inference. Gold fields never enter a model prompt or tool."""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

from evidencechef import (ANSWER_PROMPT, DIRECT_PROMPT, PLAN_PROMPT, SnapshotTools,
                          json_object, parse_answer, rule_request, solve, validate_request)

ROOT = Path(__file__).resolve().parent
MODEL = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
ABLATIONS = ['no_entity', 'no_basis', 'no_units', 'no_conflicts', 'no_completeness']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def public_input(row):
    # Explicit allowlist: neither labels nor reference_request reach inference.
    return {'question': row['question'], 'records': row['records']}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def preserve_environment(path, metadata):
    if path.exists():
        prior = json.loads(path.read_text(encoding='utf-8'))
        stable = lambda data: {key: value for key, value in data.items() if key != 'load_seconds'}
        if stable(prior) != stable(metadata):
            raise ValueError('Inference environment changed: use a NEW output folder')
    else:
        path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')


class HFGenerator:
    def __init__(self, args, output):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        common = dict(revision=args.revision, cache_dir=args.model_cache,
                      local_files_only=args.local_only, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, **common)
        start = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            **common).to(self.device).eval()
        self.metadata = {'python': sys.version, 'platform': platform.platform(),
                         'torch': torch.__version__, 'transformers': transformers.__version__,
                         'device': self.device, 'threads': args.threads,
                         'parameters': sum(x.numel() for x in self.model.parameters()),
                         'load_seconds': time.perf_counter() - start,
                         'device_name': torch.cuda.get_device_name() if self.device == 'cuda' else platform.processor(),
                         'dtype': str(self.model.dtype), 'seed': args.seed,
                         'do_sample': False, 'enable_thinking': False, 'max_input_tokens': 4096}
        environment_path = output / 'environment.json'
        preserve_environment(environment_path, self.metadata)
        self.cache_path = output / 'generations.jsonl'
        self.cache = {row['key']: row for row in read_jsonl(self.cache_path)} if self.cache_path.exists() else {}
        print(json.dumps(self.metadata), flush=True)

    def generate(self, messages, max_tokens):
        key = hashlib.sha256(json.dumps([messages, max_tokens], sort_keys=True).encode()).hexdigest()
        if key in self.cache:
            return {**self.cache[key], 'cache_hit': True}
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors='pt').to(self.model.device)
        length = inputs['input_ids'].shape[-1]
        if length > 4096:
            raise ValueError('Input exceeds fixed context budget; no silent truncation')
        start = time.perf_counter()
        with self.torch.inference_mode():
            tokens = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                         pad_token_id=self.tokenizer.eos_token_id)
        if self.device == 'cuda':
            self.torch.cuda.synchronize()
        new_tokens = tokens[0, length:]
        row = {'key': key, 'raw': self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
               'input_tokens': length, 'output_tokens': len(new_tokens),
               'seconds': time.perf_counter() - start, 'cache_hit': False,
               'max_new_tokens': max_tokens, 'messages': messages}
        with self.cache_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        self.cache[key] = row
        return row


def error_prediction(exc):
    return {'answer': None, 'unit': None, 'status': 'error', 'reason': str(exc), 'evidence_ids': []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/test.jsonl')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['controls', 'llm', 'all'], default='all')
    parser.add_argument('--groups', type=int, help='First N source groups, for declared pilot runs only')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--revision', default=REVISION)
    parser.add_argument('--model-cache', default=str(ROOT / 'model_cache'))
    parser.add_argument('--local-only', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261208)
    args = parser.parse_args()
    if args.groups is not None and args.groups <= 0:
        parser.error('--groups must be positive')
    if args.threads <= 0:
        parser.error('--threads must be positive')
    data = read_jsonl(args.data)
    if not data or len({r['id'] for r in data}) != len(data):
        raise ValueError('Dataset empty or duplicate IDs')
    if args.groups:
        groups = list(dict.fromkeys(r['source_group'] for r in data))[:args.groups]
        data = [r for r in data if r['source_group'] in groups]
    methods = []
    if args.mode in {'controls', 'all'}:
        methods += ['rule_control'] + ['rule_' + x for x in ABLATIONS]
    if args.mode in {'llm', 'all'}:
        methods += ['evidencechef', 'tool_llm', 'direct_llm'] + ['llm_' + x for x in ABLATIONS]
    manifest = {'schema_version': 1, 'data_sha256': digest(args.data), 'ids': [r['id'] for r in data],
                'methods': methods, 'model': args.model, 'revision': args.revision,
                'seed': args.seed, 'threads': args.threads,
                'code_sha256': {p: digest(ROOT / p) for p in ['evidencechef.py', 'run_experiment.py']},
                'plan_max_tokens': 160, 'answer_max_tokens': 64, 'data_name': args.data.name}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'run_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Configuration/code/data changed: use a NEW output folder')
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    prediction_path = args.output / 'predictions.jsonl'
    previous = read_jsonl(prediction_path) if prediction_path.exists() else []
    done = {(r['id'], r['method']) for r in previous}
    if len(done) != len(previous):
        raise ValueError('Duplicate saved predictions')
    need_llm = any((r['id'], m) not in done for r in data for m in methods if not m.startswith('rule_'))
    model = HFGenerator(args, args.output) if need_llm else None

    def save(row, method, result, **trace):
        if (row['id'], method) in done:
            return
        record = {'id': row['id'], 'method': method, **result, **trace}
        with prediction_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        done.add((row['id'], method))

    start = time.perf_counter()
    for index, row in enumerate(data):
        inputs = public_input(row)
        question, records = inputs['question'], inputs['records']
        for method in [m for m in methods if m.startswith('rule_')]:
            if (row['id'], method) in done:
                continue
            try:
                request = rule_request(question)
                result = solve(request, records, None if method == 'rule_control' else method[5:])
                save(row, method, result, request=request)
            except ValueError as exc:
                save(row, method, error_prediction(exc))
        pending = [m for m in methods if not m.startswith('rule_') and (row['id'], m) not in done]
        if pending:
            request = None
            planning = None
            if any(m != 'direct_llm' for m in pending):
                planning = model.generate([{'role': 'system', 'content': PLAN_PROMPT},
                                           {'role': 'user', 'content': question}], 160)
                try:
                    request = validate_request(json_object(planning['raw']))
                except (ValueError, TypeError) as exc:
                    for method in [m for m in pending if m != 'direct_llm']:
                        save(row, method, error_prediction(exc), planning=planning)
                if request is not None:
                    payload = SnapshotTools(records).call(request)
                    for method in [m for m in pending if m == 'evidencechef' or m.startswith('llm_')]:
                        ablation = None if method == 'evidencechef' else method[4:]
                        save(row, method, solve(request, records, ablation), request=request,
                             planning=planning, tool_call=payload)
                    if 'tool_llm' in pending:
                        generation = model.generate([
                            {'role': 'system', 'content': ANSWER_PROMPT},
                            {'role': 'user', 'content': json.dumps({'question': question, 'tool_response': payload},
                                                                 ensure_ascii=False)}], 64)
                        try:
                            result = parse_answer(generation['raw'])
                        except ValueError as exc:
                            result = error_prediction(exc)
                        save(row, 'tool_llm', result, request=request, planning=planning,
                             generation=generation, tool_call=payload)
            if 'direct_llm' in pending:
                generation = model.generate([{'role': 'system', 'content': DIRECT_PROMPT},
                                             {'role': 'user', 'content': question}], 64)
                try:
                    result = parse_answer(generation['raw'])
                except ValueError as exc:
                    result = error_prediction(exc)
                save(row, 'direct_llm', result, generation=generation)
        print(f'{index + 1}/{len(data)} examples; {len(done)} predictions; {time.perf_counter()-start:.1f}s', flush=True)
    print('Complete. Evaluate with evaluate.py using the same data path.', flush=True)


if __name__ == '__main__':
    main()
