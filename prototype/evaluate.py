"""Compute the metrics in Tables 3 and 4 from the saved verdicts."""
import csv
from collections import Counter
from pathlib import Path


def f1(rows, column, gold, label):
    correct = sum(r['gold'] == gold and r[column] == label for r in rows)
    actual = sum(r['gold'] == gold for r in rows)
    predicted = sum(r[column] == label for r in rows)
    return 2 * correct / (actual + predicted) if actual + predicted else 0.0


def main():
    with Path(__file__).with_name('results.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 200 or len({r['claim_id'] for r in rows}) != 200:
        raise ValueError('Expected 200 unique claims.')
    if Counter(r['gold'] for r in rows) != {'true': 150, 'false': 50}:
        raise ValueError('Expected 150 true and 50 false gold labels.')
    print('version    SUPPORTED REFUTED NEI  coverage macro-F1')
    for column in ('v1', 'v2', 'v3', 'v3_repeat', 'v4', 'v4_repeat'):
        counts = Counter(r[column] for r in rows)
        if set(counts) - {'SUPPORTED', 'REFUTED', 'NEI'}:
            raise ValueError(f'Unknown verdict in {column}')
        pos, neg = counts['SUPPORTED'], counts['REFUTED']
        coverage = (pos + neg) / len(rows)
        macro = (f1(rows, column, 'true', 'SUPPORTED') +
                 f1(rows, column, 'false', 'REFUTED')) / 2
        print(f"{column:10} {pos:9} {neg:7} {counts['NEI']:3} {coverage:9.1%} {macro:8.5f}")
    print('version    no_property linking no_match')
    for version in ('v3', 'v4'):
        reasons = Counter(r[version + '_reason'] for r in rows if r[version] == 'NEI')
        print(f"{version:10} {reasons['no_property']:11} {reasons['linking']:7} {reasons['no_match']:8}")


if __name__ == '__main__':
    main()

