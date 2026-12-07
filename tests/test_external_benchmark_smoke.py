import pytest

from scripts.external_benchmark_smoke import Case, grade


@pytest.mark.parametrize(
    ('track', 'gold', 'answer', 'expected'),
    [
        ('finqa', ('0.15',), '15%', True),
        ('finqa', ('0.15',), '15', False),
        ('learned_hands', ('Yes',), ' yes ', True),
        ('learned_hands', ('Yes',), 'No', False),
        ('cuad', ('a clause',), 'a clause', True),
        ('cuad', ('a clause',), 'No clause', False),
        ('cuad', (), 'NO CLAUSE', True),
    ],
)
def test_smoke_grade(track: str, gold: tuple[str, ...], answer: str, expected: bool) -> None:
    assert grade(Case(track, 'id', 'group', 'input', gold), answer) is expected


def test_reference_not_sent() -> None:
    case = Case('cuad', 'id', 'group', 'input', ('hidden-label',))
    assert case.request('model')['messages'][-1]['content'] == 'input'
    assert 'hidden-label' not in str(case.request('model'))
