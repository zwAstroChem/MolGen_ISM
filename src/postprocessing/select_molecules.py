#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分子选择：从生成分片中得到覆盖 80% 生成事件的分子集合。

选择口径：
  1) 生成分片每行对应一次采样事件；按分片序号（即生成顺序）取前 max_events 次事件；
  2) 按 SMILES 统计出现次数，得到目录表（rank, SMILES, generation_count），按次数降序；
  3) 沿累计次数由高到低累计，覆盖全部事件的 80% 时停止，该前缀即选中的分子集合；
  4) summary.json 给出该源的核心指标。

输出（默认 output/selected_molecules/<source>/）：
  catalog_<events>.csv          每分子一行（rank, SMILES, generation_count）
  molecules_smiles.txt          全部唯一分子（按生成次数降序）
  top80_molecules_smiles.txt    选中的分子（覆盖 80% 生成事件的前缀）
  summary.json                  该源核心指标（unique / k80 / top1% / top10% ...）

用法：
  python src/postprocessing/select_molecules.py --source irc
  python src/postprocessing/select_molecules.py --source tmc1 --max-events 1200000 \\
         --src-dir output/generated_1200000_tmc1 --out output/selected_molecules/tmc1
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
_PKG = _SRC.parent

PART_RE = re.compile(r"part_(\d+)\.csv$")


def part_files(src_dir: Path):
    """按分片序号（即生成顺序）排好生成分片。"""
    fs = [f for f in src_dir.glob("*part_*.csv") if PART_RE.search(f.name)]
    fs.sort(key=lambda f: int(PART_RE.search(f.name).group(1)))
    return fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True, choices=['irc', 'tmc1', 'l483'])
    ap.add_argument('--src-dir', type=Path, default=None,
                    help='生成分片目录；默认 output/generated_<num>_<source>')
    ap.add_argument('--out', type=Path, default=None,
                    help='输出目录；默认 output/selected_molecules/<source>')
    ap.add_argument('--num', type=int, default=1200000,
                    help='生成脚本使用的总采样事件数（仅用于推导默认目录名）')
    ap.add_argument('--max-events', type=int, default=1000000,
                    help='统计窗口：按生成顺序取前多少次采样事件（默认口径 = 1,000,000）')
    ap.add_argument('--batch-label', default='main 1->2->3')
    a = ap.parse_args()

    src_dir = a.src_dir or (_PKG / 'output' / ('generated_%d_%s' % (a.num, a.source)))
    out = a.out or (_PKG / 'output' / 'selected_molecules' / a.source)
    if not src_dir.is_dir():
        raise SystemExit('[错误] 找不到生成分片目录: %s' % src_dir)

    parts = part_files(src_dir)
    if not parts:
        raise SystemExit('[错误] %s 下没有 *part_*.csv 生成分片' % src_dir)

    counts = Counter()
    used = 0
    for f in parts:
        if used >= a.max_events:
            break
        df = pd.read_csv(f, usecols=lambda c: c in ('SMILES', 'generation_index'))
        if 'generation_index' in df.columns:
            df = df.sort_values('generation_index')
        if used + len(df) > a.max_events:
            df = df.iloc[:a.max_events - used]
        used += len(df)
        counts.update(df['SMILES'].astype(str).tolist())

    if not counts:
        raise SystemExit('[错误] 统计窗口内没有任何采样事件')

    rows = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    total = int(sum(counts.values()))
    cat = pd.DataFrame({
        'rank': range(1, len(rows) + 1),
        'SMILES': [s for s, _ in rows],
        'generation_count': [c for _, c in rows],
    })

    cum = cat['generation_count'].cumsum()
    n80 = int((cum < total * 0.80).sum()) + 1
    top80 = cat.iloc[:n80]

    summary = {
        'batch': 'main',
        'batch_label': a.batch_label,
        'source': a.source,
        'events': total,
        'n_unique_molecules': int(len(cat)),
        'max_generation_count': int(cat['generation_count'].max()),
        'mean_generation_count': float(cat['generation_count'].mean()),
        'median_generation_count': float(cat['generation_count'].median()),
        'top80pct_n_molecules': int(n80),
        'top80pct_share': float(cum.iloc[n80 - 1] / total * 100),
        'top1_share_pct': float(cat['generation_count'].iloc[0] / total * 100),
        'top10_share_pct': float(cat['generation_count'].iloc[:10].sum() / total * 100),
        'unique_per_1k_events': float(len(cat) / total * 1000),
        'top1_smiles': cat['SMILES'].iloc[0],
        'top10_smiles': cat['SMILES'].iloc[:10].tolist(),
    }

    out.mkdir(parents=True, exist_ok=True)
    cat.to_csv(out / ('catalog_%d.csv' % total), index=False)
    (out / 'molecules_smiles.txt').write_text(
        '\n'.join(cat['SMILES']) + '\n', encoding='utf-8')
    (out / 'top80_molecules_smiles.txt').write_text(
        '\n'.join(top80['SMILES']) + '\n', encoding='utf-8')
    (out / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    print('%-6s events=%d unique=%d top80_n=%d (share %.2f%%) top1=%s'
          % (a.source, total, len(cat), n80, summary['top80pct_share'],
             summary['top1_smiles']))
    print('  输出目录: %s' % out)


if __name__ == '__main__':
    main()
