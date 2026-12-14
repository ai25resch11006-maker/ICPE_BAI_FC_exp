"""
Prop. B.12 / B.13 stopping vs. p_hat stopping: one test-results table as an image (NEW CODE, not from the ICPE
repository).

For every delta' in --deltas it puts side by side, on the same fixed instance and the same 500 seeded
trajectories (eval_fixed_instance.py), the ICPE model of
  approach 2  runs_certify/   training stopped by the Prop. B.12 / B.13 test (or its 60,000-step budget)
  approach 3  runs_phatstop/  training stopped as soon as the pooled p_hat exceeded 1 - delta'
with the training stopping step, whether it was certified, p_hat at that step, and the test results: empirical
error (wrong / total), average stopping time (+- 95 % CI), maximum stopping time and wall-clock time per
trajectory. TaS at the same delta is added as a reference row (--no_tas to drop it).
  red  : empirical error > delta'  (not delta'-correct on this instance)
  bold : the smaller average stopping time of the two ICPE models at that delta'

Saves <out>.png, <out>.csv and <out>.md.
Usage: python make_compare_b12_phat.py [--deltas 0.1 0.05 0.01] [--out runs_phatstop/compare_b12_vs_phat]
"""
import argparse
import glob
import json
import math
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RED, GREY, REF = '#f8d0d0', '#f2f2f2', '#fafafa'


def model_dir(root, dp):
    d = glob.glob(os.path.join(root, f'dp{dp:g}', 'models', 'sequential', '*'))
    return d[0] if d else None


def p_hat_at(mdir, step):
    """Pooled p_hat (p_hat_used) logged at training step `step`."""
    f = os.path.join(mdir, 'training_log_1.csv')
    if not os.path.exists(f):
        return float('nan')
    lg = pd.read_csv(f)
    r = lg[lg.training_step == step]
    return float(r.p_hat_used.iloc[0]) if len(r) else float('nan')


def test_row(summary, dp, algo):
    if summary is None:
        return None
    x = round(math.log(1 / dp), 6)
    s = summary[(summary.log_inv_delta.round(6) == x) & (summary.algo == algo)]
    return s.iloc[0] if len(s) else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--deltas', nargs='+', type=float, default=[0.1, 0.05, 0.01])
    p.add_argument('--certify_root', default='runs_certify')
    p.add_argument('--phat_root', default='runs_phatstop')
    p.add_argument('--out', default='runs_phatstop/compare_b12_vs_phat')
    p.add_argument('--no_tas', action='store_true', help='leave out the TaS reference rows')
    a = p.parse_args()

    def read(root):
        f = os.path.join(root, 'fixed_instance', 'summary.csv')
        return pd.read_csv(f) if os.path.exists(f) else None
    cert_sum, phat_sum = read(a.certify_root), read(a.phat_root)
    env_f = os.path.join(a.phat_root, 'fixed_instance', 'environment.json')
    env = json.load(open(env_f)) if os.path.exists(env_f) else None

    recs = []
    for dp in a.deltas:
        # approach 2: Prop. B.12 / B.13
        md = model_dir(a.certify_root, dp)
        cj = glob.glob(os.path.join(md, 'certificate_1.json')) if md else []
        if cj:
            c = json.load(open(cj[0]))
            step = c['stopping_training_step']
            recs.append({'delta_prime': dp, 'method': 'Prop. B.12 / B.13 test', 'stop_step': step,
                         'stopped_by_rule': 'certified (T = %d)' % c['T'] if c['certified'] else 'NOT certified (budget)',
                         'p_hat_at_stop': p_hat_at(md, step), 'test': test_row(cert_sum, dp, 'ICPE')})
        # approach 3: p_hat > 1 - delta'
        md = model_dir(a.phat_root, dp)
        pj = glob.glob(os.path.join(md, 'phat_stop_1.json')) if md else []
        if pj:
            j = json.load(open(pj[0]))
            recs.append({'delta_prime': dp, 'method': "p̂ > 1 − δ′ (p̂ only)", 'stop_step': j['stopping_step'],
                         'stopped_by_rule': 'p̂ crossed' if j['stopped'] else 'never crossed (budget)',
                         'p_hat_at_stop': j.get('p_hat_at_stop', p_hat_at(md, j['stopping_step'])),
                         'test': test_row(phat_sum, dp, 'ICPE')})
        if not a.no_tas:
            t = test_row(phat_sum, dp, 'TaS')
            if t is None:
                t = test_row(cert_sum, dp, 'TaS')
            if t is not None:
                recs.append({'delta_prime': dp, 'method': 'TaS (reference, no training)', 'stop_step': None,
                             'stopped_by_rule': '—', 'p_hat_at_stop': float('nan'), 'test': t})

    head = ["δ′", 'Training stop rule', 'Training\nstop step', 'Stopped by', 'p̂ at stop',
            'Test error\n(wrong / total)', 'Avg stopping\ntime (± 95% CI)', 'Max stopping\ntime',
            'Avg wall-clock\n(ms / trajectory)']
    rows, colors, bold_tau, ref_rows, csv = [], [], [], [], []
    best_tau = {}
    for r in recs:
        if r['test'] is not None and not r['method'].startswith('TaS'):
            best_tau[r['delta_prime']] = min(best_tau.get(r['delta_prime'], np.inf), r['test'].avg_tau)
    for k, r in enumerate(recs):
        dp, t = r['delta_prime'], r['test']
        shade = 'white' if a.deltas.index(dp) % 2 == 0 else GREY
        is_ref = r['method'].startswith('TaS')
        c = [REF if is_ref else shade] * len(head)
        if t is not None:
            n = int(t.num_traj)
            wrong = int(round(t.error_prob * n))
            err = f'{wrong} / {n} = {t.error_prob:.4f}'
            tau = f'{t.avg_tau:.2f} ± {t.tau_ci95:.2f}'
            mx, ms = f'{int(t.max_tau)}', f'{t.avg_wall_ms:.1f}'
            if t.error_prob > dp:
                c[5] = RED
        else:
            err = tau = mx = ms = 'not evaluated'
        rows.append([f'{dp:g}', r['method'], '—' if r['stop_step'] is None else f"{r['stop_step']:,}",
                     r['stopped_by_rule'], '—' if np.isnan(r['p_hat_at_stop']) else f"{r['p_hat_at_stop']:.4f}",
                     err, tau, mx, ms])
        colors.append(c)
        bold_tau.append(t is not None and not is_ref and np.isclose(t.avg_tau, best_tau.get(dp, np.nan)))
        ref_rows.append(is_ref)
        csv.append({'delta_prime': dp, 'method': r['method'], 'training_stop_step': r['stop_step'],
                    'stopped_by': r['stopped_by_rule'], 'p_hat_at_stop': r['p_hat_at_stop'],
                    'test_error': None if t is None else t.error_prob,
                    'test_wrong': None if t is None else int(round(t.error_prob * t.num_traj)),
                    'test_trajectories': None if t is None else int(t.num_traj),
                    'test_avg_tau': None if t is None else t.avg_tau,
                    'test_tau_ci95': None if t is None else t.tau_ci95,
                    'test_max_tau': None if t is None else int(t.max_tau),
                    'test_ms_per_traj': None if t is None else t.avg_wall_ms})

    fig, ax = plt.subplots(figsize=(15, 0.36 * (len(rows) + 2)))
    ax.axis('off')
    tb = ax.table(cellText=rows, colLabels=head, cellColours=colors, colColours=['#dfe7f1'] * len(head),
                  cellLoc='center', loc='center', colWidths=[0.05, 0.19, 0.08, 0.14, 0.07, 0.13, 0.13, 0.09, 0.11])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.5)
    for (i, j), cell in tb.get_celld().items():
        cell.set_edgecolor('#b8c2cc')
        if i == 0:
            cell.set_text_props(weight='bold')
            cell.set_height(cell.get_height() * 1.6)
            continue
        if ref_rows[i - 1]:
            cell.set_text_props(color='#666666', style='italic')
        if j == 5 and colors[i - 1][5] == RED:
            cell.set_text_props(color='#b00000', weight='bold')
        if j == 6 and bold_tau[i - 1]:
            cell.set_text_props(weight='bold')
        if j == 3 and 'NOT' in rows[i - 1][3]:
            cell.set_text_props(color='#b35900', weight='bold')
    title = 'Test on the fixed instance: training stopped by Prop. B.12 / B.13 vs. by p̂ alone'
    if env is not None:
        title += (f'\nμ = {np.round(env["means"], 3).tolist()} (K = {env["num_arms"]}), best arm {env["best_arm"]}; '
                  f'500 trajectories, trajectory j uses seed j for every model')
    ax.set_title(title, fontsize=10, pad=14)
    fig.text(0.5, 0.01, "red: test error > δ′ (not δ′-correct on this instance)     bold: smaller ICPE average "
             "stopping time at that δ′     orange: B.12 test not passed within the training budget",
             ha='center', fontsize=8, color='#444')
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    fig.savefig(a.out + '.png', dpi=170, bbox_inches='tight')

    df = pd.DataFrame(csv)
    df.to_csv(a.out + '.csv', index=False)
    with open(a.out + '.md', 'w') as f:
        f.write('| ' + ' | '.join(h.replace('\n', ' ') for h in head) + ' |\n|' + '---|' * len(head) + '\n')
        for r in rows:
            f.write('| ' + ' | '.join(r) + ' |\n')
    print(open(a.out + '.md').read())
    print(f'Saved {a.out}.png, .csv, .md')


if __name__ == '__main__':
    main()
