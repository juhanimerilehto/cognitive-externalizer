"""Vary wording and layout, then compare prose discovery with an exhaustive oracle."""

import argparse
import json
from random import Random
from time import perf_counter

from engine.admission import Source, digest
from engine.prose_discovery import compile_prose
from research.discovery_stress import oracle


NAMES = ("parcel intake", "ledger check", "bin label", "drawer code",
         "shelf tag", "stamp card", "marker tile", "frame clip")
RENDER_EDGE = (
    "{a} needs a {b}.", "The {a} requires the {b}.", "{a} depends on a {b}.",
    "{a} cannot proceed without a {b}.", "A {b} is required for {a}.",
    "The {b} must be completed before {a}.", "{a} can proceed only after the {b}.",
)
RENDER_DENIAL = ("{a} does not need a {b}.", "{a} can proceed without a {b}.", "{a} does not depend on the {b}.")


def snapshot(path, text):
    return Source(digest(path + "\0" + text), path, text)


def check(seed, trials):
    rng = Random(seed)
    stats = {"seed": seed, "corpora": trials, "query_depth_pairs": 0, "derived_proofs": 0,
             "adversarial_rechecks": 0}
    for number in range(trials):
        positive = {(a, b) for a in NAMES for b in NAMES if a != b and rng.random() < 0.27}
        negative = {(a, b) for a in NAMES for b in NAMES if a != b and rng.random() < 0.09}
        availability = {entity: {state for state in ("available", "unavailable") if rng.random() < 0.28} for entity in NAMES}
        rows = [rng.choice(RENDER_EDGE).format(a=a, b=b).capitalize() for a, b in sorted(positive)]
        rows += [rng.choice(RENDER_DENIAL).format(a=a, b=b).capitalize() for a, b in sorted(negative)]
        rows += [f"The {item} remains {state}." for item in NAMES for state in sorted(availability[item])]
        rng.shuffle(rows)
        line = rng.choice(("\n", "\r\n"))
        body = line.join(" ".join(rows[i:i + 3]) for i in range(0, len(rows), 3))
        main = snapshot("archive-handbook.txt", f"# Archive handbook{line}{line}The binder sits near the desk.{line}{line}{body}")
        off_scope = snapshot("courier-procedure.txt", "Parcel intake requires a travel case. The travel case needs a cart.")
        corpus = [off_scope, main] if number % 2 else [main, off_scope]
        premises = compile_prose(corpus)
        for root in rng.sample(NAMES, 3):
            query = f"What could block {root} in archive handbook?"
            for depth in (1, 2, 3):
                expected = oracle(NAMES, positive, negative, availability, root, depth)
                proofs = [item for level in premises.discover(query, depth).values() for item in level]
                found = {(item.rule, item.chain[-1]): item.depth for item in proofs}
                if expected != found or not all(premises.verify(proof) for proof in proofs):
                    raise AssertionError(f"Corpus {number} {query} depth {depth}: {expected=} {found=}")
                stats["query_depth_pairs"] += 1
                stats["derived_proofs"] += len(proofs)
            for control in (query.replace("archive handbook", "archive handbook annex"), query.removesuffix("?") + " yesterday?"):
                if premises.discover(control, 3):
                    raise AssertionError(f"Unjustified admission for {control}")
                stats["adversarial_rechecks"] += 1
        if any(main.text[row.excerpt.start:row.excerpt.end] != row.excerpt.text
               for row in premises.records.values() if row.excerpt.source_id == main.id):
            raise AssertionError("Wrong prose character offsets")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    start = perf_counter()
    result = check(args.seed, args.trials)
    result["seconds"] = round(perf_counter() - start, 3)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
