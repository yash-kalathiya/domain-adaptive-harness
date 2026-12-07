"""Development-only smoke. Public reference labels stay in this process."""

import argparse
import csv
import hashlib
import json
import os
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import ZipFile

PINS = {
    'finqa-dev.json': 'a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51',
    'learned-hands-housing-train.tsv': 'd52209b99172d18d273f3bc2a03ecb9c43a8eb15e82002b6377f9b5b58a94d5c',
    'cuad.zip': 'f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a',
}
INSTRUCTIONS = {
    'finqa': 'Use only the report. Return only one number, with a percent sign if applicable.',
    'learned_hands': 'Does this narrative raise a housing issue? Respond only Yes or No.',
    'cuad': 'Copy one exact clause span that answers the question, or respond only NO CLAUSE.',
}


@dataclass(frozen=True)
class Case:
    track: str
    id: str
    group: str
    input: str
    gold: tuple[str, ...]

    def request(self, model: str) -> dict[str, Any]:
        return {
            'model': model,
            'messages': [
                {'role': 'system', 'content': INSTRUCTIONS[self.track]},
                {'role': 'user', 'content': self.input},
            ],
            'temperature': 0,
            'seed': 42,
            'max_tokens': 256,
        }


def number(text: str) -> Decimal | None:
    text = text.strip().replace(',', '')
    percent = text.endswith('%')
    try:
        value = Decimal(text.removesuffix('%'))
        if value.is_finite() and abs(value.adjusted()) < 100:
            return value / 100 if percent else value
    except InvalidOperation:
        pass
    return None


def grade(case: Case, answer: str) -> bool:
    if case.track == 'finqa':
        actual = number(answer)
        expected = number(case.gold[0])
        return actual is not None and expected is not None and abs(actual - expected) <= Decimal('0.00001')
    if case.track == 'learned_hands':
        return answer.strip().casefold() == case.gold[0].casefold()
    if not case.gold:
        return answer.strip().casefold() == 'no clause'
    return ' '.join(answer.split()) in {' '.join(item.split()) for item in case.gold}


def load_cases(directory: Path) -> list[Case]:
    for name, expected in PINS.items():
        with (directory / name).open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != expected:
                raise ValueError(f'Unexpected dataset digest: {name}')

    cases: list[Case] = []
    groups: set[str] = set()
    finqa = json.loads((directory / 'finqa-dev.json').read_bytes())
    for row in finqa:
        qa = row['qa']
        group = row['id'].split('/page_', 1)[0]
        if group in groups or number(str(qa['exe_ans'])) is None:
            continue
        table = '\n'.join(' | '.join(cells) for cells in row['table'])
        text = '\n'.join([*row['pre_text'], table, *row['post_text'], qa['question']])
        if len(text) > 12_000:
            continue
        groups.add(group)
        cases.append(Case('finqa', row['id'], group, text, (str(qa['exe_ans']),)))
        if len(cases) == 3:
            break
    if len(cases) != 3:
        raise ValueError('Need three FinQA development reports')

    with (directory / 'learned-hands-housing-train.tsv').open(newline='', encoding='utf-8') as source:
        housing = list(csv.DictReader(source, delimiter='\t'))
    groups.clear()
    for label in ('Yes', 'No'):
        for row in housing:
            group = hashlib.sha256(' '.join(row['text'].casefold().split()).encode()).hexdigest()
            if row['answer'] == label and group not in groups:
                groups.add(group)
                cases.append(Case('learned_hands', row['index'], group, row['text'], (label,)))
                break
        else:
            raise ValueError(f'No distinct housing narrative for {label}')

    with ZipFile(directory / 'cuad.zip') as archive, archive.open('train_separate_questions.json') as source:
        contracts = json.load(source)['data']
    groups.clear()
    for has_answer in (True, False):
        for contract in contracts:
            group = contract['title']
            # Keep whole contracts; the size cap is only for the smoke budget.
            if group in groups or len(contract['paragraphs']) != 1:
                continue
            page = contract['paragraphs'][0]
            context = page['context']
            if len(context) > 7500:
                continue
            for qa in page['qas']:
                gold = tuple(item['text'] for item in qa['answers'] if item['text'])
                if bool(gold) == has_answer and all(span in context for span in gold):
                    groups.add(group)
                    cases.append(Case('cuad', qa['id'], group, context + '\n\n' + qa['question'], gold))
                    break
            else:
                continue
            break
        else:
            raise ValueError(f'No distinct short CUAD training contract for has_answer={has_answer}')
    return cases


def run(directory: Path, port: int, model: str, output: Path) -> int:
    cases = load_cases(directory)
    opener = build_opener(ProxyHandler({}))
    rows = []
    for case in cases:
        request = Request(
            f'http://127.0.0.1:{port}/v1/chat/completions',
            data=json.dumps(case.request(model)).encode(),
            headers={'Content-Type': 'application/json'},
        )
        start = time.perf_counter()
        try:
            with opener.open(request, timeout=180) as response:
                result = json.load(response)
            choice = result['choices'][0]
            answer = choice['message']['content']
            status = ('correct' if grade(case, answer) else 'incorrect') if (
                isinstance(answer, str) and answer.strip() and choice.get('finish_reason') == 'stop'
            ) else 'unresolved'
            usage = {name: result.get('usage', {}).get(name) for name in ('prompt_tokens', 'completion_tokens')}
        except (URLError, TimeoutError, ValueError, KeyError, IndexError, TypeError) as exc:
            status = f'error:{type(exc).__name__}'
            usage = {'prompt_tokens': None, 'completion_tokens': None}
        rows.append({
            'track': case.track, 'id': case.id, 'group': case.group, 'status': status,
            'elapsed_ms': round((time.perf_counter() - start) * 1000), **usage,
        })
        print(case.track, status, flush=True)
    with open(output, 'x', encoding='utf-8', opener=lambda path, flags: os.open(path, flags, 0o600)) as file:
        json.dump({'purpose': 'development_smoke_only', 'model_alias': model, 'inputs': PINS, 'cases': rows}, file, indent=2)
        file.write('\n')
    return int(any(row['status'].startswith('error:') for row in rows))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--model', default='qwen3-4b')
    args = parser.parse_args()
    if args.report.exists():
        parser.error('report path already exists')
    return run(args.data, args.port, args.model, args.report)


if __name__ == '__main__':
    raise SystemExit(main())
