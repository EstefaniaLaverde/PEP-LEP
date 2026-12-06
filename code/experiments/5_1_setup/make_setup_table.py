"""
make_setup_table.py  (code/experiments/5_1_setup/)

Section 5.1 TODOs that can be generated rather than typed:
  - table of d_GV and w = round(1.1 d_GV) for every code length and field size used;
  - the machine and software actually used (run it on the machine that runs the
    experiments, with the same Python/Sage that runs them).

Outputs in figures/: gv_weight_table.tex/.csv and environment.txt.
Needs only the standard library (works with Sage's own Python, which has no pandas).

Usage: sage -python make_setup_table.py      (plain python3 also works; Sage version is then 'not found')
"""
import os
import platform
import subprocess
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'common'))

from cost_formulas import gilbert_varshamov_bound  # noqa: E402

FIG = os.path.join(_THIS_DIR, 'figures')
N_VALUES = [16, 32, 64, 124, 252, 256]
Q_VALUES = [5, 11, 31, 127]


def environment():
    lines = [f"platform: {platform.platform()}", f"machine: {platform.machine()}",
             f"processor: {platform.processor()}", f"python: {sys.version.split()[0]}"]
    try:
        import sage.version
        lines.append(f"sage: {sage.version.version}")
    except Exception:
        lines.append("sage: not found in this interpreter")
    if sys.platform == 'darwin':
        for key in ['machdep.cpu.brand_string', 'hw.memsize', 'hw.ncpu']:
            try:
                val = subprocess.run(['sysctl', '-n', key], capture_output=True, text=True).stdout.strip()
                if key == 'hw.memsize':
                    val = f"{int(val) / 2 ** 30:.0f} GB"
                lines.append(f"{key}: {val}")
            except Exception:
                pass
        try:
            lines.append("macOS: " + subprocess.run(['sw_vers', '-productVersion'], capture_output=True,
                                                    text=True).stdout.strip())
        except Exception:
            pass
    return '\n'.join(lines)


def main():
    rows = []
    for n in N_VALUES:
        k = n // 2
        rec = {'n': n, 'k': k}
        for q in Q_VALUES:
            d = gilbert_varshamov_bound(n, k, q)
            rec[f'd_GV (q={q})'] = d
            rec[f'w (q={q})'] = round(1.1 * d)
        rows.append(rec)
    os.makedirs(FIG, exist_ok=True)
    cols = list(rows[0].keys())
    with open(os.path.join(FIG, 'gv_weight_table.csv'), 'w') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join(str(r[c]) for c in cols) + '\n')
    with open(os.path.join(FIG, 'gv_weight_table.tex'), 'w') as f:
        f.write('\\begin{tabular}{' + 'r' * len(cols) + '}\n\\toprule\n')
        f.write(' & '.join(c.replace('_', '\\_') for c in cols) + ' \\\\\n\\midrule\n')
        for r in rows:
            f.write(' & '.join(str(r[c]) for c in cols) + ' \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
    print(f"  table:  {os.path.join(FIG, 'gv_weight_table')}.tex")
    env = environment()
    with open(os.path.join(FIG, 'environment.txt'), 'w') as f:
        f.write(env + '\n')
    print(env)


if __name__ == '__main__':
    main()
