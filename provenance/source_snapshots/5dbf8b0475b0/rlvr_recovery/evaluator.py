"""Exact scoring, independent of model generation and policy updates.

The historical pilot's stricter grammar is unchanged in its archived source.
Protocol v2 permits ordinary decimal notation including .5 and 5., but no
scientific notation, fractions, NaN, infinity, trailing units, or duplicate
answer markers. Numeric correctness is a separate diagnostic, never obtained
by searching the rationale for a matching number.
"""
import random
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
FINAL = re.compile(r"####[ \t]*(" + NUMBER + r")[ \t]*")
BARE = re.compile(NUMBER)
PARSER_VERSION = "decimal-final-v2"

def score(text, gold, truncated=False):
    reference = Decimal(str(gold))
    if not reference.is_finite():
        raise ValueError("Reference must be finite")
    lines = str(text).strip().splitlines()
    last = lines[-1].strip() if lines else ""
    match = FINAL.fullmatch(last)
    format_ok = match is not None and str(text).count("####") == 1
    # Diagnostic accepts an entirely numeric last line without the marker.
    diagnostic = match or BARE.fullmatch(last)
    value = None
    if diagnostic is not None:
        raw = diagnostic.group(1) if match else diagnostic.group(0)
        try:
            value = Decimal(raw.replace(",", ""))
        except InvalidOperation:
            pass
    eligible = format_ok and not bool(truncated)
    numeric_correct = value is not None and value == reference and not bool(truncated)
    strict_correct = eligible and numeric_correct
    # Exact rational arithmetic avoids Decimal context rounding at a boundary.
    underestimate = bool(eligible and value != reference and reference != 0
                         and -abs(Fraction(reference)) <= 10 * (Fraction(value)-Fraction(reference)) < 0)
    return {"parser_version": PARSER_VERSION,
            "parsed_answer": None if value is None else str(value),
            "format_ok": bool(format_ok), "truncated": bool(truncated),
            "numeric_correct": bool(numeric_correct),
            "strict_correct": bool(strict_correct), "eligible": bool(eligible),
            "underestimate_10pct": underestimate}

def assign_rewards(scored, mode, rng=None):
    if mode not in {"clean", "systematic", "random"}:
        raise ValueError("Unknown reward mode " + str(mode))
    rewards = [int(s["strict_correct"]) for s in scored]
    systematic = [i for i,s in enumerate(scored) if s["underestimate_10pct"]]
    if mode == "systematic":
        selected = systematic
    elif mode == "random":
        if rng is None:
            raise ValueError("Random control requires an explicit random generator")
        eligible = [i for i,s in enumerate(scored) if s["eligible"] and not s["strict_correct"]]
        selected = rng.sample(eligible, len(systematic))
    else:
        selected = []
    for i in selected:
        rewards[i] = 1
    return rewards
