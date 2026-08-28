import csv, json, os, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import polars as pl
import tracksdata as td

SCORER = next(Path(dp) for dp, dn, fn in os.walk('/kaggle/input')
              if 'tracking_cellmot' in dn and (Path(dp) / 'tracking_cellmot' / 'metrics.py').is_file()
              and 'support-pack' not in dp)
import sys
sys.path.insert(0, str(SCORER))
from tracking_cellmot.metrics import evaluate, node_recall, per_sample_metrics, summarise

SCALE = (1.625, 0.40625, 0.40625)
DENY = {"44b6_0113de3b", "44b6_0b24845f", "6bba_05b6850b", "6bba_05db0fb1"}
TRAIN = next(Path(dp) / 'train' for dp, dn, fn in os.walk('/kaggle/input')
             if 'train' in dn and 'test' in dn)
CSV = Path('/kaggle/working/submission.csv')

def graph_for(rows):
    g = td.graph.IndexedRXGraph()
    for k in ('t','z','y','x'):
        g.add_node_attr_key(k, pl.Int64)
    ids = {}
    nodes = rows['nodes']
    for r in nodes:
        ids[int(r['node_id'])] = g.add_node({k:int(r[k]) for k in ('t','z','y','x')})
    for r in rows['edges']:
        g.add_edge(ids[int(r['source_id'])], ids[int(r['target_id'])], {})
    return g

groups = defaultdict(lambda: {'nodes': [], 'edges': []})
with CSV.open(newline='') as fh:
    for r in csv.DictReader(fh):
        if r['row_type'] == 'node':
            groups[r['dataset']]['nodes'].append(r)
        elif r['row_type'] == 'edge':
            groups[r['dataset']]['edges'].append(r)

by_prefix = {'44b6': [], '6bba': []}
for name in sorted(groups):
    pfx = name.split('_')[0]
    if pfx in by_prefix: by_prefix[pfx].append(name)
if {k:len(v) for k,v in by_prefix.items()} != {'44b6':69, '6bba':126}:
    raise RuntimeError({k:len(v) for k,v in by_prefix.items()})

def gt(name):
    res = td.graph.IndexedRXGraph.from_geff(TRAIN / f'{name}.geff')
    return res[0] if isinstance(res, tuple) else res
def n_total(name):
    m = json.loads((TRAIN / f'{name}.geff' / 'zarr.json').read_text())
    return float(m['attributes']['geff']['extra']['estimated_number_of_nodes'])
def one_pass():
    out = {}
    for pfx in ('44b6','6bba'):
        rows = []
        for name in by_prefix[pfx]:
            pred = graph_for(groups[name]); truth = gt(name)
            er = evaluate(pred, truth, scale=SCALE, max_distance=7.0)
            rec = node_recall(pred, truth) if pred.num_nodes() and pred.num_edges() else 0.0
            rows.append(per_sample_metrics(er, n_total(name), rec))
        out[pfx] = summarise(rows)
    return out

first = one_pass(); second = one_pass()
cv1 = (first['44b6']['score'] + first['6bba']['score']) / 2
cv2 = (second['44b6']['score'] + second['6bba']['score']) / 2
report = {'fork': {'fold_A_44b6': first['44b6'], 'fold_B_6bba': first['6bba'], 'cv': cv1},
          'scorer_repeat': {'fold_A_44b6': second['44b6'], 'fold_B_6bba': second['6bba'], 'cv': cv2},
          'noise': {'fold_A': abs(first['44b6']['score']-second['44b6']['score']),
                    'fold_B': abs(first['6bba']['score']-second['6bba']['score']),
                    'cv': abs(cv1-cv2)},
          'scorer_source': str(SCORER), 'datasets': {k:len(v) for k,v in by_prefix.items()},
          'submission_is_measurement_only': True}
Path('/kaggle/working/fork_cv_report.json').write_text(json.dumps(report, indent=2, default=str))
print('FORK_FOLD_A_44B6', first['44b6']['score'])
print('FORK_FOLD_B_6BBA', first['6bba']['score'])
print('FORK_EQUAL_WEIGHT_CV', cv1)
print('SCORER_REPEAT_NOISE', report['noise'])
print('wrote /kaggle/working/fork_cv_report.json')
