"""在仓库根目录执行 python week11/run_all.py；保存图片和日志，不弹出窗口。"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
env = os.environ.copy()
env['MPLBACKEND'] = 'Agg'
env['MPLCONFIGDIR'] = str(ROOT / '.mpl-cache')


def main():
    for name in ('common', 'logistic_regression', 'svm_experiment', 'knn_experiment', 'complete_assignment'):
        completed = subprocess.run([sys.executable, str(ROOT / f'{name}.py')], env=env, capture_output=True, text=True)
        (OUT / f'{name}_output.txt').write_text(completed.stdout + completed.stderr, encoding='utf-8')
        if completed.returncode:
            print(completed.stdout + completed.stderr)
            raise SystemExit(completed.returncode)
        print(f'{name}: 完成，日志位于 results/{name}_output.txt')


if __name__ == '__main__':
    main()
