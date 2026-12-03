#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""由 input/ 生成 training_data/ 里的 Stage-2 / Stage-3 数据集。

生成规则：
  - Stage-2：从主表中原样保留不属于目标源的行，包括 molecule 和 SMILES 列；
  - Stage-3：原样复制目标源文件，保留 Formula、Column Density 等元数据；
  - --check-only：逐字节比较派生结果，任何差异都返回非零退出码。

数据流向：
  input/all_detected_master.txt  全探测清单（主表）
  input/{IRC_Detected,TMC_1,L483}.txt  各源已探测分子
        │
        │  Stage-2 训练集 = 全探测清单 − 目标源  （leave-one-out，避免见到目标源分子）
        │  Stage-3 训练集 = 目标源清单本身
        ▼
  training_data/stage2_astro/all_detected_no{IRC,TMC,L483}.txt
  training_data/stage3_targets/{IRC_Detected,TMC_1,L483}.txt

用法（在包根目录）：
  python src/preprocessing/build_training_data.py
  python src/preprocessing/build_training_data.py --check-only   # 只校验，不写文件
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
_PKG = _SRC.parent
for _p in (str(_HERE), str(_SRC / 'train'), str(_SRC / 'preprocessing'),
           str(_SRC / 'postprocessing')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SOURCES = [('IRC', 'IRC_Detected.txt'), ('TMC', 'TMC_1.txt'), ('L483', 'L483.txt')]
SMILES_HEADERS = {'smiles', 'canonical_smiles', 'isosmiles'}


def _split_fields(line, delimiter):
    if delimiter is None:
        return [line]
    try:
        return next(csv.reader([line], delimiter=delimiter))
    except csv.Error:
        return line.split(delimiter)


def read_smiles_records(path):
    """读取 SMILES、canonical 化并去重，同时保留原始数据行。

    Returns:
        (records, header_line)
        records 中每项为 (canonical_smiles, original_line)。
    """
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')

    lines = Path(path).read_text(encoding='utf-8-sig').splitlines()
    header_line = None
    delimiter = None
    smiles_index = 0
    data_start = 0

    for line_no, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue

        candidate_delimiter = '\t' if '\t' in line else (',' if ',' in line else None)
        fields = _split_fields(line, candidate_delimiter)
        candidate_indexes = [
            i for i, value in enumerate(fields)
            if value.strip().lower() in SMILES_HEADERS
        ]
        if candidate_indexes:
            header_line = line
            delimiter = candidate_delimiter
            smiles_index = candidate_indexes[0]
            data_start = line_no + 1
        else:
            delimiter = candidate_delimiter
            data_start = line_no
        break

    out, seen = [], set()
    for line in lines[data_start:]:
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        fields = _split_fields(line, delimiter)
        if smiles_index >= len(fields):
            continue
        smi = fields[smiles_index].strip()
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        canon = Chem.MolToSmiles(mol, canonical=True)
        if canon in seen:
            continue
        seen.add(canon)
        out.append((canon, line))
    return out, header_line


def read_smiles_with_canonical(path):
    """返回 canonical SMILES 列表（保持首次出现顺序）。"""
    records, _ = read_smiles_records(path)
    return [canonical for canonical, _ in records]


def serialize_records(header_line, records):
    """按项目现有格式序列化：表头一行，随后保留原始数据行。"""
    output_lines = []
    if header_line is not None:
        output_lines.append(header_line)
    output_lines.extend(original_line for _, original_line in records)
    return ('\n'.join(output_lines) + '\n').encode('utf-8')


def write_bytes_atomic(path, content):
    """先写同目录临时文件再替换，避免中途失败留下半成品。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + '.tmp')
    tmp_path.write_bytes(content)
    os.replace(tmp_path, path)


def compare_bytes(path, expected):
    """返回输出文件是否存在且与预期字节完全相同。"""
    return path.is_file() and path.read_bytes() == expected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg-root', default=str(_PKG))
    ap.add_argument('--check-only', action='store_true',
                    help='逐字节比较派生结果与现有文件，不写盘')
    args = ap.parse_args()

    pkg = Path(args.pkg_root)
    inp = pkg / 'input'
    out_root = pkg / 'training_data'

    master_path = inp / 'all_detected_master.txt'
    if not master_path.is_file():
        sys.exit('[错误] 缺少 %s（全探测清单主表）' % master_path)

    master_records, master_header = read_smiles_records(master_path)
    master = [canonical for canonical, _ in master_records]
    master_set = set(master)
    print('主表 %s：%d 个唯一分子' % (master_path.name, len(master)))

    per_source = {}
    for tag, fname in SOURCES:
        path = inp / fname
        if not path.is_file():
            sys.exit('[错误] 缺少 %s' % path)
        lst = read_smiles_with_canonical(path)
        per_source[tag] = lst
        missing = [s for s in lst if s not in master_set]
        print('  %-5s %-22s %3d 个分子%s'
              % (tag, fname, len(lst),
                 '' if not missing else '  ⚠ 有 %d 个不在主表里' % len(missing)))

    ok = True
    for tag, _ in SOURCES:
        target_set = set(per_source[tag])
        loo_records = [
            (canonical, original_line)
            for canonical, original_line in master_records
            if canonical not in target_set
        ]
        expected = serialize_records(master_header, loo_records)
        out_path = out_root / 'stage2_astro' / ('all_detected_no%s.txt' % tag)
        if args.check_only:
            same = compare_bytes(out_path, expected)
            status = '与现有文件逐字节一致 ✓' if same else '与现有文件不一致 ✗'
            ok = ok and same
        else:
            write_bytes_atomic(out_path, expected)
            status = '已写入（保留主表列）'
        print('  Stage-2 no%-5s → %d 个分子  %s'
              % (tag, len(loo_records), status))

    for tag, fname in SOURCES:
        src = inp / fname
        dst = out_root / 'stage3_targets' / fname
        expected = src.read_bytes()
        if args.check_only:
            same = compare_bytes(dst, expected)
            status = '与源文件逐字节一致 ✓' if same else '与源文件不一致 ✗'
            ok = ok and same
        else:
            write_bytes_atomic(dst, expected)
            status = '已原样复制（保留全部列）'
        print('  Stage-3 %-22s → %d 个分子  %s'
              % (fname, len(per_source[tag]), status))

    if args.check_only:
        print('\n结论: %s' % (
            '6 个派生文件均与现有 training_data 逐字节一致 ✓' if ok
            else '存在字节级差异，需要人工检查'
        ))
        return 0 if ok else 1

    print('\n结论: 已写入 training_data（Stage-2 保留主表列，Stage-3 原样复制）')
    return 0


if __name__ == '__main__':
    sys.exit(main())
