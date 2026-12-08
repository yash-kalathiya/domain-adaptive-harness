"""Native submission validation and calls to unmodified upstream evaluators."""

import contextlib
import io
import json
import math
import os
import re
import runpy
import sys
from pathlib import Path
from typing import Any

from dah.official import load_json

OPS = ('add', 'subtract', 'multiply', 'divide', 'exp', 'greater', 'table_max',
       'table_min', 'table_sum', 'table_average')


def keyed(rows: Any) -> dict[str, Any]:
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected nonempty row list')
    result: dict[str, Any] = {}
    for row in rows:
        key = row['id']
        if not isinstance(key, str) or not key or key in result:
            raise ValueError('Invalid or duplicate case ID')
        result[key] = row
    return result


def same_cases(refs: Any, preds: Any) -> None:
    if not isinstance(preds, dict) or not refs or refs.keys() != preds.keys():
        raise ValueError('Submission must cover exactly the reference case IDs')


def finqa_tokens(tokens: Any) -> None:
    if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
        raise ValueError('Expected native FinQA program tokens')
    if not tokens or tokens[-1] != 'EOF' or (len(tokens) - 1) % 4 or len(tokens) > 33:
        raise ValueError('Invalid or oversized FinQA program')
    for offset in range(0, len(tokens) - 1, 4):
        op, a, b, end = tokens[offset:offset + 4]
        if op not in {name + '(' for name in OPS} or end != ')':
            raise ValueError('Invalid FinQA operation')
        for arg in (a, b):
            if not arg or len(arg) > 256 or any(c in arg for c in '()|\r\n'):
                raise ValueError('Invalid FinQA operand')
            if '#' in arg and (not re.fullmatch(r'#[0-7]', arg) or int(arg[1:]) >= offset // 4):
                raise ValueError('Invalid FinQA step reference')


def score(track: str, refs: Any, preds: Any, paths: dict[str, Path]) -> dict[str, float]:
    scorer = runpy.run_path(str(paths['scorer']))
    if track == 'finqa':
        gold, guesses = keyed(refs), keyed(preds)
        same_cases(gold, guesses)
        for row in guesses.values():
            finqa_tokens(row['predicted'])
        # Upstream prints reference answers when equivalent tokenizations differ.
        with contextlib.redirect_stdout(io.StringIO()):
            execution, program = scorer['evaluate_result'](paths['submission'], paths['reference'])
        return {'execution_accuracy': float(execution), 'program_accuracy': float(program)}
    if track == 'learned-hands-housing':
        same_cases(refs, preds)
        if set(refs.values()) != {'Yes', 'No'} or not all(isinstance(x, str) for x in preds.values()):
            raise ValueError('Housing requires Yes/No references with both classes')
        value = scorer['evaluate']('learned_hands_housing', [preds[i] for i in refs], list(refs.values()))
        return {'balanced_accuracy': float(value)}
    questions = [q for d in refs['data'] for p in d['paragraphs'] for q in p['qas']]
    keyed(questions)
    answers = scorer['get_answers'](refs)
    same_cases(answers, preds)
    if not any(answers.values()):
        raise ValueError('CUAD recall needs at least one reference span')
    for candidates in preds.values():
        if not isinstance(candidates, list):
            raise TypeError('Expected CUAD n-best list')
        texts: set[str] = set()
        for entry in candidates:
            text, p = entry['text'], entry['probability']
            if not isinstance(text, str) or text in texts or not isinstance(p, (int, float)) or isinstance(p, bool) or not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError('Invalid CUAD span or confidence')
            texts.add(text)
    precision, recall, thresholds = scorer['get_precisions_recalls'](preds, answers)
    return {
        'aupr': float(scorer['get_aupr'](precision, recall)),
        'prec_at_80_recall': float(scorer['get_prec_at_recall'](precision, recall, thresholds, recall_thresh=.8)[0]),
        'prec_at_90_recall': float(scorer['get_prec_at_recall'](precision, recall, thresholds, recall_thresh=.9)[0]),
    }


def main() -> int:
    track, reference, submission, scorer = sys.argv[1:]
    paths = {key: Path(value) for key, value in zip(
        ('reference', 'submission', 'scorer'), (reference, submission, scorer), strict=True,
    )}
    try:
        os.chdir(paths['scorer'].parent)
        result = score(track, load_json(paths['reference']), load_json(paths['submission']), paths)
        print(json.dumps(result, allow_nan=False))
    except ImportError:
        return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
