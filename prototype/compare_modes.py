"""Replay decisions from matched held-out routes and cached, independent branch results."""
import csv
from collections import Counter
from pathlib import Path
from factcheck_research.pipeline import use_graph, needs_web

ROOT = Path(__file__).resolve().parent
MODES = ('graph-only','web-only','hybrid','routed')
COSTS = ('web_search_requests','wikidata_requests','llm_requests','input_tokens','output_tokens','seconds')
LABELS = ('SUPPORTED','REFUTED','NEI')


def score(row, mode):
    graph = use_graph(mode,row['route'])
    label = row['graph_label'] if graph else None
    web = needs_web(mode,label)
    if web:
        label = row['web_label']
    r = dict(claim_id=row['claim_id'],answer_id=row['answer_id'],gold=row['gold'],mode=mode,
             route=row['route'],graph=int(graph),web=int(web),label=label)
    for field in COSTS:
        cast = float if field=='seconds' else int
        r[field] = sum(cast(row[b+'_'+field]) for b,active in [('graph',graph),('web',web)] if active)
    if mode=='routed':
        r['seconds'] += float(row['route_seconds'])
    return r


def metrics(rows):
    counts = Counter(r['label'] for r in rows)
    def f1(label):
        tp = sum(r['label']==r['gold']==label for r in rows)
        denom = sum(r['gold']==label for r in rows)+counts[label]
        return 2*tp/denom if denom else 0
    pos,neg = f1('SUPPORTED'),f1('REFUTED')
    resolved = len(rows)-counts['NEI']
    correct = sum(r['label']==r['gold'] for r in rows)
    return dict(mode=rows[0]['mode'], n=len(rows), **{k:counts[k] for k in LABELS},
                correct=correct,wrong=resolved-correct,coverage=resolved/len(rows),
                f1_true=pos,f1_false=neg,macro_f1=(pos+neg)/2,
                graph_attempts=sum(r['graph'] for r in rows),
                **{k:sum(r[k] for r in rows) for k in COSTS})


def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def replay(source):
    gold = {r['claim_id']:r['gold'] for r in load(ROOT/'results.csv')}
    if len(source)!=200 or {r['claim_id'] for r in source}!=set(gold):
        raise ValueError('Need the exact 200 pilot IDs.')
    groups = {}
    for r in source:
        expected = 'SUPPORTED' if gold[r['claim_id']]=='true' else 'REFUTED'
        if r['gold']!=expected or any(r[b+'_label'] not in LABELS for b in ('graph','web')):
            raise ValueError(r['claim_id'])
        if groups.setdefault(r['answer_id'],r['fold'])!=r['fold']:
            raise ValueError('Group leakage')
    if len(groups)!=79 or len(set(groups.values()))!=5:
        raise ValueError('Unexpected groups or folds')
    return {m:[score(r,m) for r in source] for m in MODES}


if __name__=='__main__':
    runs = replay(load(ROOT/'comparison.csv'))
    print('mode         resolved  macro-F1   web  Wikidata  Qwen  tokens   service-s')
    for mode,rows in runs.items():
        s = metrics(rows)
        print(f"{mode:12} {s['n']-s['NEI']:8d} {s['macro_f1']:9.5f} "
              f"{s['web_search_requests']:5d} {s['wikidata_requests']:9d} {s['llm_requests']:5d} "
              f"{s['input_tokens']+s['output_tokens']:7d} {s['seconds']:10.2f}")
