"""Compare checked discovery against an exhaustive reference over generated graphs."""

import argparse
from itertools import combinations, permutations
import json
from random import Random
from time import perf_counter

from engine.admission import Source, digest
from engine.checked_discovery import HEADER, Premises, parse


NAMES = ("intake", "binder", "certification", "docket", "envelope", "fixture", "gauge", "harness")
SCOPE = "reference lab"


def oracle(names, positive, negative, availability, root, depth):
    results = {}
    # Enumerate node permutations rather than growing the engine's graph frontier.
    for edges in range(1, depth + 2):
        for tail in permutations(set(names) - {root}, edges):
            route = (root, *tail)
            if not set(zip(route, route[1:])).issubset(positive) or any(
                pair in negative for pair in combinations(route, 2)
            ):
                continue
            target = tail[-1]
            if 1 < edges and (root, target) not in positive:
                results.setdefault(("requires", target), edges - 1)
            if (edges <= depth and availability[target] == {"unavailable"}
                    and not any("available" in availability[node] for node in route[:-1])):
                results.setdefault(("blocked", target), edges)
    return results


def graph(rng):
    positive = {(one, two) for one in NAMES for two in NAMES if rng.random() < 0.30}
    negative = {(one, two) for one in NAMES for two in NAMES if rng.random() < 0.095}
    availability = {name: {status for status in ("available", "unavailable") if rng.random() < 0.28} for name in NAMES}
    rows = ([f"{a} requires {b}." for a, b in sorted(positive)]
            + [f"{a} does not require {b}." for a, b in sorted(negative)]
            + [f"{name} is {state}." for name in NAMES for state in sorted(availability[name])])
    rng.shuffle(rows)
    newline = rng.choice(("\r\n", "\n"))
    content = newline.join([HEADER, "Scope: Reference lab", *rows, ""])
    path = "reference-lab.txt"
    records = parse([Source(digest(path + "\0" + content), path, content)])
    if any(content[row.excerpt.start:row.excerpt.end] != row.excerpt.text for row in records):
        raise AssertionError("Wrong snapshot offsets")
    return Premises(records), positive, negative, availability


def check(seed, trials):
    rng = Random(seed)
    summary = {"seed": seed, "graphs": trials, "query_depth_pairs": 0, "derived_proofs": 0, "abstentions": 0}
    for i in range(trials):
        premises, positive, negative, availability = graph(rng)
        for root in rng.sample(NAMES, 3):
            for depth in (1, 2, 3):
                expected = oracle(NAMES, positive, negative, availability, root, depth)
                query = f"What could block {root} in {SCOPE}?"
                levels, limited = premises.scan(query, depth)
                checked = [item for level in levels.values() for item in level]
                found = {(item.rule, item.chain[-1]): item.depth for item in checked}
                if limited or expected != found or len(checked) != len(found) or not all(
                    premises.verify(item) for item in checked
                ):
                    raise AssertionError(f"Graph {i} {query} depth {depth}: expected {expected}, found {found}")
                summary["query_depth_pairs"] += 1
                summary["derived_proofs"] += len(checked)
                summary["abstentions"] += not checked
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    started = perf_counter()
    result = check(args.seed, args.trials)
    result["seconds"] = round(perf_counter() - started, 3)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
