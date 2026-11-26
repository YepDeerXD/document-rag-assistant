"""Conservative detection of numeric/identifier drift during claim composition.

This is only a bounded lexical guard. It does NOT certify semantic entailment,
correct source-row ownership or answer completeness. Fail closed on ambiguity.
"""
from __future__ import annotations

import re
from document_navigation import terms
from rule_fidelity import explicit_amounts

CODE = re.compile(r"(?<![\w])[A-ZА-ЯЁ]{1,6}\d{1,5}(?![\w])")
NUMBER = re.compile(r"(?<![\w])\d+(?:[.,]\d+)?(?![\w])")
NOISE = {"номер", "пункт", "статья"}


def extract_value_literatures(text: str) -> set[str]:
    if not isinstance(text, str):
        return set()
    values = set(CODE.findall(text))
    for unit, amount in explicit_amounts(text):
        if amount == amount.to_integral_value():
            value = str(int(amount))
        else:
            value = format(amount.normalize(), "f")
        values.add(f"{unit}:{value}")
    return values


def _actor_signature(text: str) -> set[str]:
    text = CODE.sub(" ", str(text or ""))
    text = NUMBER.sub(" ", text)
    return set(terms(text)).difference(NOISE)


def _similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def audit_transfer(prior_claims: list[dict], composed_claims: list[dict]) -> dict:
    """Compare own claim text and closest lexical actor, never shared quotes."""
    originals = [x for x in prior_claims if isinstance(x, dict)]
    finals = [x for x in composed_claims if isinstance(x, dict)]
    before = [extract_value_literatures(x.get("text", "")) for x in originals]
    after = [extract_value_literatures(x.get("text", "")) for x in finals]
    all_before = set().union(*before) if before else set()
    all_after = set().union(*after) if after else set()
    new = sorted(all_after - all_before)
    report = dict(
        status="unverifiable_actor_alignment",
        numeric_literals_conserved=False,
        semantic_entailment_verified=False,
        answer_completeness_verified=False,
        new_identifiers=new,
        missing_identifiers=sorted(all_before - all_after),
        per_part=[],
    )
    if not all_before:
        # A fluent synthesis cannot introduce a new numeric requirement or
        # identifier when none of the previously source-owned claims stated
        # it. The fact that a long quoted page contains the value somewhere
        # does not grant actor/condition ownership to this claim.
        report["status"] = ("numeric_scope_drift" if all_after
                            else "no_source_numeric_claims")
        return report
    if len(finals) < len(originals):
        # A compositor can package several individually sourced, unchanged
        # sentences into one claim. Exact ordered concatenation has no lexical
        # numeric transfer; all paraphrases still require actor alignment.
        if (len(finals) == 1 and len(originals) > 1 and
            all(str(x.get("text", "")).strip() for x in originals) and
            " ".join(str(finals[0].get("text", "")).split()) ==
            " ".join(" ".join(str(x["text"]).split()) for x in originals) and
            not new and not report["missing_identifiers"]):
            report.update(status="literal_preserved_without_semantic_proof",
                          numeric_literals_conserved=True)
            return report
        for index, numbers in enumerate(before):
            report["per_part"].append(dict(prior_index=index, matched_index=None,
                                           missing=sorted(numbers),
                                           alignment="insufficient_parts"))
        # A single summary cannot demonstrate which of two distinct
        # actor-owned values it preserves, even if both literals occur in it.
        distinct_values = {frozenset(v) for v in before if v}
        if new or report["missing_identifiers"]:
            report["status"] = "numeric_scope_drift"
        elif len(distinct_values) > 1:
            report["status"] = "numeric_scope_unverifiable"
        elif distinct_values:
            # Even equal literal values can belong to different actors. A
            # fluent one-claim rewrite saying only "both 30 days" or naming
            # just one actor must not erase a separately supported actor.
            # Preserve a valid joint sentence that actually mentions each
            # actor's unique lexical anchors; never certify its semantics.
            source_actors = [_actor_signature(x.get("text", "")) for x in originals]
            target_terms = set().union(*(_actor_signature(x.get("text", ""))
                                         for x in finals))
            unique_actor_terms = [
                actor.difference(set().union(*(other for j, other in
                                               enumerate(source_actors) if j != i)))
                for i, actor in enumerate(source_actors)
            ]
            if any(unique and not (unique & target_terms)
                   for unique in unique_actor_terms):
                report["status"] = "numeric_scope_unverifiable"
        return report
    source_actors = [_actor_signature(x.get("text", "")) for x in originals]
    target_actors = [_actor_signature(x.get("text", "")) for x in finals]
    indices = []
    for index, signature in enumerate(source_actors):
        ranked = sorted(
            ((_similarity(signature, other), j)
             for j, other in enumerate(target_actors)),
            key=lambda x: (-x[0], x[1]),
        )
        best, target = ranked[0] if ranked else (0.0, -1)
        next_best = ranked[1][0] if len(ranked) > 1 else 0.0
        if best < 0.62 or (len(ranked) > 1 and best-next_best < 0.075):
            indices.append(None)
            report["per_part"].append(dict(prior_index=index, matched_index=None,
                                           missing=sorted(before[index]),
                                           actor_similarity=round(best,4),
                                           alignment="ambiguous"))
        else:
            indices.append(target)
            report["per_part"].append(dict(prior_index=index, matched_index=target,
                                           missing=sorted(before[index]-after[target]),
                                           actor_similarity=round(best,4),
                                           alignment="lexical_candidate"))
    if None in indices or len(set(indices)) != len(indices):
        # A changed set of values is definite drift, regardless of whether
        # the actor's new wording can be aligned lexically. Where distinct
        # original actors have distinct values but their rewritten identities
        # cannot be paired, an 'answered' rewrite would be unsafe as well.
        if new or report["missing_identifiers"]:
            report["status"] = "numeric_scope_drift"
        elif (len({frozenset(a) for a in source_actors}) > 1 and
              len({frozenset(v) for v in before if v}) > 1):
            report["status"] = "numeric_scope_unverifiable"
        return report
    if any(part["missing"] for part in report["per_part"]) or new:
        report["status"] = "numeric_scope_drift"
    else:
        report.update(status="literal_preserved_without_semantic_proof",
                      numeric_literals_conserved=True)
    return report
