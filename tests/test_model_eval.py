from collections import Counter

from research.model_eval import generations, prediction, summarize
from research.model_eval_cases import CASES, EXTRACTION, LABELS
from research.model_eval_holdout import HOLDOUT
from research.model_eval_relations import relation_cases, relation_judge_groups, relation_selection_cases
from research.model_eval_report import comparison


def test_reference_cases_have_unique_ids_and_balanced_evidence():
    cases = list(generations(CASES))
    assert len({case["id"] for case in cases}) == len(cases) == 106
    assert Counter(case.label for case in CASES) == dict.fromkeys(LABELS, 30)
    assert all(1 <= i <= len(case.sentences) for case in EXTRACTION for i in case.relevant)
    assert not {c.id for c in CASES} & {c.id for c in HOLDOUT}
    assert Counter(case.label for case in HOLDOUT) == dict.fromkeys(LABELS, 18)


def test_exact_schema_requires_expected_keys_labels_and_ids():
    assert prediction("evidence", '{"label":"supported"}') == "supported"
    assert prediction("evidence", '{"label":"supported","extra":0}') is None
    assert prediction("evidence", '{"label":"supported","label":"contradicted"}') is None
    assert prediction("evidence", '{"label":[]}') is None
    assert prediction("evidence", 'Here is the result: {"label":"supported"}') is None
    assert prediction("extraction", '{"ids":[3,1]}') == [1, 3]
    assert prediction("extraction", '{"ids":[]}') == []
    for raw in ('{"ids":[true]}', '{"ids":[1,1]}', '{"ids":[5]}', '{"ids":"1"}'):
        assert prediction("extraction", raw) is None
    assert prediction("answer", "No evidence was provided.") == []
    assert prediction("answer", "Both [2] and [1] apply. See [2] again.") == [1, 2]


def test_relations_require_typed_attributed_nonreflexive_edges():
    cases = list(relation_cases(fewshot=True))
    assert len({case["id"] for case in cases}) == len(cases) == 16
    valid = '{"edges":[{"source":"A","target":"B","relation":"depends_on","evidence":2}]}'
    assert prediction("relations", valid) == [["A", "depends_on", "B", 2]]
    for bad in (
        valid.replace('"target":"B"', '"target":"A"'),
        valid.replace('"evidence":2', '"evidence":true'),
        valid.replace('"source":"A"', '"source":"C"').replace("depends_on", "alias_of"),
    ):
        assert prediction("relations", bad) is None


def test_candidate_expansion_preserves_labels_and_does_not_drop_gold():
    compact = list(relation_selection_cases())
    expanded = list(relation_selection_cases(expanded=True))
    gold = list(relation_cases())
    groups = list(relation_judge_groups())
    for source, normal, verbose, questions in zip(gold, compact, expanded, groups, strict=True):
        assert normal["expected"] == verbose["expected"]
        assert len(normal["expected"]) == len(source["expected"])
        assert [i for i, case in enumerate(questions, 1) if case.label == "supported"] == normal["expected"]


def test_false_support_is_separate_from_accuracy_and_agreement():
    rows = {
        "true": {"task": "evidence", "actual": "supported", "expected": "supported", "seconds": 1},
        "false": {"task": "evidence", "actual": "supported", "expected": "insufficient", "seconds": 1},
        "miss": {"task": "evidence", "actual": "insufficient", "expected": "supported", "seconds": 1},
    }
    stats = summarize(list(rows.values()))["evidence"]
    assert (stats["exact"], stats["false_support"], stats["missed_support"]) == (1, 1, 1)
    argmax = {
        key: {**row, "probabilities": {"supported": p}}
        for (key, row), p in zip(rows.items(), (0.95, 0.75, 0.05), strict=True)
    }
    stats = comparison(("generator", {}, rows, None), ("judge", {}, argmax, None), (0, 0.9))
    assert stats["accepted_true_support"] == 1
    assert stats["accepted_false_support"] == 0
    assert stats["label_disagreements"] == 0
