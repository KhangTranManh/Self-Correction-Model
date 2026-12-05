"""Fit linear probes per layer on the scope decision-point residuals (CPU, no model calls).

Input: outputs/phase18/layer_probe_v1/result/{features_fp16.pt, probe_meta.json}.
Targets come from the model itself at the final layer, without any sampling penalty:
  delta  = logit(' -(') - logit(' (')        ridge regression, out-of-fold Spearman / R^2
  prefer = delta > 0                         logistic regression, out-of-fold AUC
Folds leave one configuration out (prompts are shared within a configuration).
Controls: the embedding layer (index 0), label permutation, and a probe for the level
(L1 vs L2), which is a possible confound because L2 prefers ' -(' more often.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'outputs/phase18/layer_probe_v1'


def folds(groups):
    for g in sorted(set(groups)):
        yield np.where(groups != g)[0], np.where(groups == g)[0]


def out_of_fold(X, y, groups, kind):
    pred = np.zeros(len(y))
    for train, test in folds(groups):
        scaler = StandardScaler().fit(X[train])
        a, b = scaler.transform(X[train]), scaler.transform(X[test])
        if kind == 'ridge':
            pred[test] = Ridge(alpha=1000.0).fit(a, y[train]).predict(b)
        else:
            if len(set(y[train])) < 2:
                pred[test] = y[train].mean()
                continue
            pred[test] = LogisticRegression(C=0.01, max_iter=2000).fit(a, y[train]).predict_proba(b)[:, 1]
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--permutations', type=int, default=5)
    parser.add_argument('--only-fee', action='store_true',
                        help='keep only `fee = ...` decision lines (after `return` the two tokens are both off-path)')
    parser.add_argument('--output', default='probe_results.json')
    args = parser.parse_args()
    meta = json.loads((RUN / 'result/probe_meta.json').read_text(encoding='utf-8'))
    rows = [m for m in meta['samples'] if 'feature_row' in m]
    if args.only_fee:
        rows = [m for m in rows if re.match(r'fee\s*=', m['line'])]
    seen, unique = set(), []
    for m in rows:  # identical teacher-forced prefixes (e.g. greedy seeds) give identical delta
        key = (m['task_id'], m['line'], m['delta'], m['p_bug'])
        if key not in seen:
            seen.add(key)
            unique.append(m)
    rows = unique
    feats = torch.load(RUN / 'result/features_fp16.pt').float().numpy()
    index = np.array([m['feature_row'] for m in rows])
    X_all = feats[index]
    delta = np.array([m['delta'] for m in rows])
    prefer = (delta > 0).astype(int)
    level = np.array([m['level'] == 2 for m in rows]).astype(int)
    groups = np.array([m['configuration'] for m in rows])
    rng = np.random.default_rng(18)
    results = []
    for layer in range(X_all.shape[1]):
        X = X_all[:, layer, :]
        reg = out_of_fold(X, delta, groups, 'ridge')
        cls = out_of_fold(X, prefer, groups, 'logistic')
        lvl = out_of_fold(X, level, groups, 'logistic')
        perm = []
        for _ in range(args.permutations):
            shuffled = rng.permutation(prefer)
            perm.append(roc_auc_score(shuffled, out_of_fold(X, shuffled, groups, 'logistic')))
        within = {}
        for lv in (1, 2):
            mask = np.array([m['level'] == lv for m in rows])
            if len(set(prefer[mask])) == 2:
                within['L%d' % lv] = round(roc_auc_score(prefer[mask], cls[mask]), 3)
        results.append({'layer': layer, 'delta_spearman': round(spearmanr(reg, delta).statistic, 3),
                        'delta_r2': round(r2_score(delta, reg), 3), 'prefer_auc': round(roc_auc_score(prefer, cls), 3),
                        'prefer_auc_within_level': within, 'permuted_auc_mean': round(float(np.mean(perm)), 3),
                        'level_auc': round(roc_auc_score(level, lvl), 3)})
        print(json.dumps(results[-1]), flush=True)
    summary = {'schema_version': 'p18_layer_probe_v1', 'subset': 'fee lines only' if args.only_fee else 'all',
               'deduplicated': True, 'samples': len(rows), 'prefer_bug_final': int(prefer.sum()),
               'by_source': {s: sum(1 for m in rows if m['source'] == s) for s in sorted({m['source'] for m in rows})},
               'folds': 'leave one configuration out (5)', 'ridge_alpha': 1000.0, 'logistic_C': 0.01,
               'layers': results}
    with (RUN / args.output).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(summary, stream, indent=1)
        stream.write('\n')


if __name__ == '__main__':
    main()
