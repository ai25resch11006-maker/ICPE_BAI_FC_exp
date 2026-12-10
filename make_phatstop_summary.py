"""
Approach 3 summary (NEW CODE, not from the ICPE repository): training stopped as soon as the pooled p_hat
exceeded 1 - delta' (no Prop. B.12 test, no held-out rollouts).

For every run runs_phatstop/dp<delta'>/ it collects
  training  : stopping step, p_hat / p_hat of that step / cost c at the stop, average and maximum stopping time
              of the training episodes at the stop, training time; for comparison the stopping step of
              approach 2 (runs_certify, Prop. B.12) when available
  inference : ICPE on the fixed instance at delta = delta' (runs_phatstop/fixed_instance/summary.csv): error,
              average / maximum stopping time, ms per trajectory, and TaS's average stopping time
and saves runs_phatstop/phatstop_summary.csv / .md and runs_phatstop/phatstop_training.png (p_hat vs step).

Usage: python make_phatstop_summary.py [--root runs_phatstop] [--certify_root runs_certify]
"""
import argparse
import glob
import json
import math
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='runs_phatstop')
    p.add_argument('--certify_root', default='runs_certify')
    a = p.parse_args()
    fi_path = os.path.join(a.root, 'fixed_instance', 'summary.csv')
    fi = pd.read_csv(fi_path) if os.path.exists(fi_path) else None

    rows, logs = [], {}
    for js in sorted(glob.glob(os.path.join(a.root, 'dp*', 'models', 'sequential', '*', 'phat_stop_1.json'))):
        j = json.load(open(js))
        mdir = os.path.dirname(js)
        dp = float(js.split(os.sep + 'dp')[1].split(os.sep)[0])
        N = int(os.path.basename(mdir).rsplit('_', 2)[1])
        r = {"delta'": dp, 'target 1-delta\'': 1 - dp, 'N': N, 'stopped by p_hat': j['stopped'],
             'stopping step': j['stopping_step'], 'p_hat at stop': j.get('p_hat_at_stop'),
             'p_hat (step) at stop': j.get('p_hat_step_at_stop'), 'c at stop': j.get('cost_c_at_stop'),
             'train avg tau at stop': j.get('train_avg_tau_at_stop'),
             'train max tau at stop': j.get('train_max_tau_at_stop'),
             'training minutes': round(j['training_seconds'] / 60, 1)}
        cert = glob.glob(os.path.join(a.certify_root, f'dp{dp:g}', 'models', 'sequential', '*', 'certificate_1.json'))
        if cert:
            c = json.load(open(cert[0]))
            r['approach 2 step (B.12)'] = c['stopping_training_step'] if c['certified'] else f"not certified ({c['stopping_training_step']})"
        if fi is not None:
            x = round(math.log(1 / dp), 6)
            sel = fi[(fi.log_inv_delta.round(6) == x)]
            for algo in ['ICPE', 'TaS']:
                s = sel[sel.algo == algo]
                if len(s):
                    s = s.iloc[0]
                    if algo == 'ICPE':
                        r['ICPE error'] = s.error_prob
                        r['ICPE avg tau'] = f'{s.avg_tau:.2f} +- {s.tau_ci95:.2f}'
                        r['ICPE max tau'] = int(s.max_tau)
                        r['ICPE ms/traj'] = round(s.avg_wall_ms, 1)
                    else:
                        r['TaS avg tau'] = f'{s.avg_tau:.2f} +- {s.tau_ci95:.2f}'
        rows.append(r)
        tl = os.path.join(mdir, 'training_log_1.csv')
        if os.path.exists(tl):
            logs[dp] = (pd.read_csv(tl), j)

    if not rows:
        print('no runs found'); return
    df = pd.DataFrame(rows).sort_values("delta'", ascending=False)
    df.to_csv(os.path.join(a.root, 'phatstop_summary.csv'), index=False)
    with open(os.path.join(a.root, 'phatstop_summary.md'), 'w') as f:
        cols = list(df.columns)
        f.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
        for _, r in df.iterrows():
            f.write('| ' + ' | '.join('' if (isinstance(v, float) and math.isnan(v)) else
                                      (f'{v:.4f}' if isinstance(v, float) else str(v)) for v in r) + ' |\n')
    print(df.to_string(index=False))

    if logs:
        fig, axes = plt.subplots(2, len(logs), figsize=(5 * len(logs), 6.5), squeeze=False)
        for i, (dp, (lg, j)) in enumerate(sorted(logs.items(), reverse=True)):
            ax = axes[0, i]
            ax.plot(lg.training_step, lg.p_hat_used, lw=0.8, label='p_hat (pooled)')
            ax.axhline(1 - dp, color='r', ls='--', lw=1, label=f"1 - delta' = {1 - dp:g}")
            ax.axvline(j['stopping_step'], color='k', ls=':', lw=1, label=f"stop: step {j['stopping_step']}")
            ax.set_title(f"delta' = {dp:g}"); ax.set_xlabel('training step'); ax.set_ylabel('p_hat'); ax.legend(fontsize=8)
            ax = axes[1, i]
            ax.plot(lg.training_step, lg.avg_tau, lw=0.8, label='avg tau (training episodes)')
            ax.plot(lg.training_step, lg.max_tau, lw=0.5, alpha=0.6, label='max tau')
            ax.axvline(j['stopping_step'], color='k', ls=':', lw=1)
            ax.set_xlabel('training step'); ax.set_ylabel('stopping time'); ax.legend(fontsize=8)
        fig.suptitle("Approach 3: stop training when p_hat > 1 - delta'")
        fig.tight_layout()
        fig.savefig(os.path.join(a.root, 'phatstop_training.png'), dpi=150)
    print(f'Saved {a.root}/phatstop_summary.csv, .md, phatstop_training.png')


if __name__ == '__main__':
    main()
