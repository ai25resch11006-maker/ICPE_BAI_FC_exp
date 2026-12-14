"""
Naive early stopping applied retrospectively to the certified-training runs (NEW CODE, not from the ICPE repo).

Rule: stop at the first training step whose p_hat >= 1 - delta' (p_hat = the pooled training accuracy that drives
the lambda update, column p_hat_used of training_log_1.csv). The certified runs logged p_hat at every step, so the
stopping step of this rule can be read off without retraining. Up to that step the training is the same as a run that
uses this rule (same seed, delta, N, p_hat window; the Prop. B.12 test only starts at step 10,000).

Models were saved only every save_frequency (1,000) steps, so the model used is the first saved checkpoint whose
logged p_hat >= 1 - delta' -- i.e. the same rule checked every 1,000 steps. With --heldout K (needs torch/GPU) that
model is checked on K fresh bandits (frozen networks), like the X_t of Prop. B.12.

Writes <root>/retro_earlystop/summary.{csv,md}, one json per run, and retro_earlystop.png (p_hat vs step).
Prints the eval_fixed_instance.py commands for the chosen checkpoints.

Usage: python retro_earlystop.py [--root runs_certify] [--heldout 10000]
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
    p.add_argument('--root', default='runs_certify')
    p.add_argument('--heldout', type=int, default=0, help='fresh bandits for the held-out check (0 = skip)')
    p.add_argument('--save_frequency', type=int, default=1000)
    a = p.parse_args()
    out = os.path.join(a.root, 'retro_earlystop')
    os.makedirs(out, exist_ok=True)

    rows, logs = [], {}
    for cj in sorted(glob.glob(os.path.join(a.root, 'dp*', 'models', 'sequential', '*', 'certificate_1.json')),
                     key=lambda f: -json.load(open(f))['delta_prime']):
        mdir = os.path.dirname(cj)
        c = json.load(open(cj))
        dp, target = c['delta_prime'], 1 - c['delta_prime']
        N = int(mdir.rstrip('/').split('_')[-2])
        t = pd.read_csv(os.path.join(mdir, 'training_log_1.csv'))
        logs[dp] = (t, target)
        hit = t[t.p_hat_used >= target - 1e-12]
        row = {'delta_prime': dp, 'delta_train': round(c['delta_train'], 6), 'N': N, 'target_accuracy': target,
               'steps_logged': int(t.training_step.max()), 'crossings': len(hit),
               'certified_run_stop': c['stopping_training_step'], 'certified': c['certified']}
        if len(hit):
            r = hit.iloc[0]
            row.update({'first_step_phat_ge_target': int(r.training_step), 'phat_at_first_step': r.p_hat_used,
                        'train_avg_tau_at_first_step': r.avg_tau, 'cost_c_at_first_step': r.cost_c})
            ck = None
            for k in range(a.save_frequency, int(t.training_step.max()) + 1, a.save_frequency):
                rr = t[t.training_step == k]
                f = os.path.join(mdir, f'icpe_{k}_1.pkl')
                if len(rr) and rr.p_hat_used.iloc[0] >= target - 1e-12 and os.path.exists(f):
                    ck = (k, rr.iloc[0], f)
                    break
            if ck:
                k, rr, f = ck
                row.update({'checkpoint_step': k, 'phat_at_checkpoint': rr.p_hat_used, 'train_avg_tau_at_checkpoint': rr.avg_tau,
                            'cost_c_at_checkpoint': rr.cost_c, 'checkpoint_file': f})
                if a.heldout:
                    import torch
                    from icpe_inference import load
                    from icpe_certify import evaluate_accuracy
                    agent = load(f, 'cuda' if torch.cuda.is_available() else 'cpu')
                    res = evaluate_accuracy(agent, a.heldout)
                    acc = res['accuracy']
                    half = 1.96 * math.sqrt(max(acc * (1 - acc), 1e-12) / a.heldout)
                    row.update({'heldout_rollouts': a.heldout, 'heldout_accuracy': acc, 'heldout_ci_low': acc - half,
                                'heldout_ci_high': acc + half, 'heldout_meets_target': bool(acc >= target),
                                'heldout_avg_tau': res['avg_tau'], 'heldout_max_tau': res['max_tau']})
                    print(f"delta'={dp}: checkpoint {k}: held-out accuracy {acc:.4f} +- {half:.4f} "
                          f"(target {target}), avg tau {res['avg_tau']:.2f}", flush=True)
        with open(os.path.join(out, f'dp{dp:g}.json'), 'w') as fh:
            json.dump({k: (v.item() if hasattr(v, 'item') else v) for k, v in row.items()}, fh, indent=2)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'summary.csv'), index=False)
    g = lambda r, k, fmt: '—' if k not in r or pd.isna(r[k]) else format(r[k], fmt)
    head = ["δ′ (train δ)", 'N', "first step p̂ ≥ 1−δ′", 'p̂ / avg τ / c there', 'checkpoint used', 'p̂ / avg τ / c there',
            'held-out accuracy (95% CI)', 'held-out avg τ', 'Prop. B.12 run']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for _, r in df.iterrows():
        ho = '—' if 'heldout_accuracy' not in r or pd.isna(r.get('heldout_accuracy')) else \
            f"{r.heldout_accuracy:.4f} [{r.heldout_ci_low:.4f}, {r.heldout_ci_high:.4f}]" + ('' if r.heldout_meets_target else ' ✗')
        b12 = (f"certified, step {int(r.certified_run_stop):,}" if r.certified else f"not certified ({int(r.certified_run_stop):,})")
        lines.append('| ' + ' | '.join([
            f"{r.delta_prime:g} ({r.delta_train:g})", str(int(r.N)), g(r, 'first_step_phat_ge_target', ',.0f'),
            f"{g(r, 'phat_at_first_step', '.4f')} / {g(r, 'train_avg_tau_at_first_step', '.1f')} / {g(r, 'cost_c_at_first_step', '.4f')}",
            g(r, 'checkpoint_step', ',.0f'),
            f"{g(r, 'phat_at_checkpoint', '.4f')} / {g(r, 'train_avg_tau_at_checkpoint', '.1f')} / {g(r, 'cost_c_at_checkpoint', '.4f')}",
            ho, g(r, 'heldout_avg_tau', '.1f'), b12]) + ' |')
    with open(os.path.join(out, 'summary.md'), 'w') as fh:
        fh.write("Naive early stopping read off the certified runs' logs: first step with p_hat >= 1 - delta' "
                 "(p_hat = pooled training accuracy), and the first saved checkpoint (every 1,000 steps) with p_hat >= 1 - delta'.\n\n"
                 + '\n'.join(lines) + '\n')
    print('\n'.join(lines))

    fig, axs = plt.subplots(1, len(logs), figsize=(5.2 * len(logs), 3.6), squeeze=False)
    for ax, (_, r) in zip(axs[0], df.iterrows()):
        t, target = logs[r.delta_prime]
        ax.plot(t.training_step, t.p_hat_used.rolling(50, min_periods=1).mean(), lw=1.2, label=r'$\hat p$ (50-step moving avg.)')
        ax.axhline(target, color='r', ls='--', lw=1, label=r"$1-\delta'$")
        if 'first_step_phat_ge_target' in r and not pd.isna(r.get('first_step_phat_ge_target')):
            ax.axvline(r.first_step_phat_ge_target, color='k', ls=':', lw=1.2, label=f"first $\\hat p\\geq1-\\delta'$: {int(r.first_step_phat_ge_target):,}")
        if 'checkpoint_step' in r and not pd.isna(r.get('checkpoint_step')):
            ax.axvline(r.checkpoint_step, color='g', ls='-.', lw=1.2, label=f"checkpoint used: {int(r.checkpoint_step):,}")
        if r.certified:
            ax.axvline(r.certified_run_stop, color='tab:purple', ls='-', lw=1, alpha=0.6, label=f"Prop. B.12 stop: {int(r.certified_run_stop):,}")
        ax.set_ylim(max(0.2, target - 0.3), 1.005)
        ax.set_title(f"δ′ = {r.delta_prime:g} (train δ = {r.delta_train:g}, N = {int(r.N)})", fontsize=10)
        ax.set_xlabel('training step'); ax.grid(True, ls='--', alpha=0.3); ax.legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'retro_earlystop.png'), dpi=150)

    print('\nFixed-instance evaluation of the chosen checkpoints (same seeds 1-500):')
    for _, r in df.iterrows():
        if 'checkpoint_step' in r and not pd.isna(r.get('checkpoint_step')):
            x = round(math.log(1 / r.delta_prime), 6)
            path = os.path.join(a.root, f'dp{r.delta_prime:g}', 'models', 'sequential',
                                'StochasticGaussianBanditFixedConfidenceSequential_{N}_{K}', 'icpe_{steps}_{seed}.pkl')
            print(f"python eval_fixed_instance.py --algos TaS TTPS Uniform ICPE --logs {x} --icpe_N {int(r.N)} "
                  f"--steps {int(r.checkpoint_step)} --icpe_path '{path}' --out {out}/fixed_instance")
    print(f"\nSaved {out}/summary.csv, summary.md, retro_earlystop.png and one json per run")


if __name__ == '__main__':
    main()
