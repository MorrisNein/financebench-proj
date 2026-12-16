"""Deterministic metrics for the FinanceBench document-reading experiment."""

import re
from collections import Counter
from math import comb

import pandas as pd
from sklearn.model_selection import train_test_split

from .data import load_questions
from .schema import FinanceBenchQuestion

NUMBER = re.compile(r"\(\s*\d[\d,]*(?:\.\d+)?\s*\)|[+−-]?\d[\d,]*(?:\.\d+)?")
SCALE = re.compile(r"\b(?:thousands?|millions?|billions?|trillions?|percent)\b|[%$€£]", re.I)


def development_questions() -> list[FinanceBenchQuestion]:
    """Recreate the 100-question development split from notebook 2."""
    questions = pd.DataFrame(load_questions())
    strata = questions[["question_type", "question_reasoning"]].fillna("<missing>").agg(" | ".join, axis=1)
    singleton = strata.map(strata.value_counts()).lt(2)
    dev, _ = train_test_split(
        questions.loc[~singleton], test_size=50,
        stratify=strata.loc[~singleton], random_state=20261209,
    )
    return [
        FinanceBenchQuestion.model_validate(row)
        for row in pd.concat([dev, questions.loc[singleton]]).sort_index().to_dict("records")
    ]


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def numbered_tokens(text: str) -> Counter:
    tokens = []
    for raw in NUMBER.findall(text):
        token = raw.replace(",", "").replace("−", "-").strip("+")
        if token.startswith("("):
            token = "-" + token[1:-1].strip()
        tokens.append(token)
    return Counter(tokens)


def coverage(expected: Counter, observed: Counter) -> float | None:
    return (expected & observed).total() / expected.total() if expected else None


def extraction_scores(reference: str, full_reference: str, extracted: str) -> dict:
    """Score coarse signals, leaving metric-to-column alignment for source review."""
    reference_scales = Counter(SCALE.findall(full_reference.casefold()))
    return {
        "nonempty": bool(extracted.strip()),
        "span_found": normalized(reference) in normalized(extracted),
        "number_recall": coverage(numbered_tokens(reference), numbered_tokens(extracted)),
        "scale_recall": coverage(reference_scales, Counter(SCALE.findall(extracted.casefold()))),
    }


def paired_binary(control, candidate) -> dict:
    pairs = list(zip(control, candidate, strict=True))
    gains = sum(not a and b for a, b in pairs)
    losses = sum(a and not b for a, b in pairs)
    discordant = gains + losses
    return {
        "n": len(pairs), "gains": gains, "losses": losses,
        "exact_p": min(1.0, 2 * sum(comb(discordant, k) for k in range(min(gains, losses) + 1)) / 2**discordant),
    }
