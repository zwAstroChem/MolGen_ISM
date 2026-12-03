#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三个阶段共用的训练入口。

本文件为薄封装：只设定本阶段的默认数据、初始化权重与输出目录，训练逻辑在
src/train/trainer.py。各阶段的默认值集中在 stage_defaults() 中，命令行显式传入的参数
覆盖同名默认值。

用法：
  python src/train/run_stage.py --stage 1                # Stage-1 通用预训练（不分源）
  python src/train/run_stage.py --stage 2 --source tmc1  # Stage-2 域适配
  python src/train/run_stage.py --stage 3 --source l483  # Stage-3 目标源精调
  python src/train/run_stage.py --stage 2 --help         # 透传训练器的全部参数
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
_PKG = _SRC.parent
for _p in (str(_HERE), str(_SRC / 'train'), str(_SRC / 'preprocessing'),
           str(_SRC / 'postprocessing')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sources import (  # noqa: E402
    SOURCE_TAGS,
    STAGE1_DATA_FILE,
    STAGE1_DATA_SUBDIR,
    STAGE1_TRAINING_STAGE,
    STAGE2_DATA,
    STAGE2_DATA_SUBDIR,
    STAGE2_TRAINING_STAGE,
    STAGE3_DATA,
    STAGE3_DATA_SUBDIR,
    STAGE3_TRAINING_STAGE,
    check_source,
)

STAGES = ('1', '2', '3')

# Stage-2 / Stage-3 固定附带的两个开关（原三个入口脚本里 stage2/3 的 flags）
REUSE_FLAGS = ['--reuse_vocab_from_checkpoint', '--freeze_embeddings']


def _has(argv, flag):
    return any(a == flag or a.startswith(flag + '=') for a in argv)


def _pop_value(argv, flag, default):
    """取出 --flag X / --flag=X，不传给训练器（训练器不认识它们）。"""
    out, value = [], default
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == flag:
            value = argv[i + 1] if i + 1 < len(argv) else value
            i += 2
            continue
        if a.startswith(flag + '='):
            value = a.split('=', 1)[1]
            i += 1
            continue
        out.append(a)
        i += 1
    return out, value


def stage_defaults(stage, source, pkg):
    """本阶段的默认参数（按传入顺序排好，保证 argv 与旧入口脚本一致）。"""
    if stage == '1':
        return [
            ('--data_path', str(pkg / 'training_data' / STAGE1_DATA_SUBDIR
                                / STAGE1_DATA_FILE)),
            ('--output_dir', str(pkg / 'output' / 'stage1_pretrain')),
            ('--training_stage', STAGE1_TRAINING_STAGE),
            ('--model_type', 'transformer'),
            ('--embedding_dim', '128'),
            ('--hidden_dim', '256'),
            ('--num_layers', '4'),
            ('--num_heads', '4'),
            ('--max_length', '150'),
            ('--batch_size', '16'),
            ('--epochs', '200'),
        ]
    tag = SOURCE_TAGS[source]
    if stage == '2':
        return [
            ('--data_path', str(pkg / 'training_data' / STAGE2_DATA_SUBDIR
                                / STAGE2_DATA[source])),
            ('--init_checkpoint', str(pkg / 'output' / 'stage1_pretrain'
                                      / 'best_model.pt')),
            ('--output_dir', str(pkg / 'output' / ('stage2_%s' % tag))),
            ('--training_stage', STAGE2_TRAINING_STAGE),
            ('--model_type', 'transformer'),
            ('--embedding_dim', '128'),
            ('--hidden_dim', '256'),
            ('--num_layers', '4'),
            ('--num_heads', '4'),
            ('--max_length', '150'),
            ('--device', 'cuda'),
        ]
    return [
        ('--data_path', str(pkg / 'training_data' / STAGE3_DATA_SUBDIR
                            / STAGE3_DATA[source])),
        ('--init_checkpoint', str(pkg / 'output' / ('stage2_%s' % tag)
                                  / 'best_model.pt')),
        ('--output_dir', str(pkg / 'output' / ('stage3_%s' % tag))),
        ('--training_stage', STAGE3_TRAINING_STAGE[source]),
        ('--model_type', 'transformer'),
        ('--embedding_dim', '128'),
        ('--hidden_dim', '256'),
        ('--num_layers', '4'),
        ('--num_heads', '4'),
        ('--max_length', '150'),
        ('--device', 'cuda'),
    ]


def build_argv(stage, source, argv, script=''):
    """把阶段默认值插到用户参数之前：用户显式给过的参数仍然覆盖默认值。"""
    defaults = stage_defaults(stage, source, _PKG)
    flags = [] if stage == '1' else REUSE_FLAGS
    final = [script or sys.argv[0]]
    for k, v in defaults:
        if not _has(argv, k):
            final += [k, str(v)]
    final += [f for f in flags if not _has(argv, f)]
    final += argv
    return final


def main(argv=None):
    from trainer import main as trainer_main

    argv = list(sys.argv[1:] if argv is None else argv)
    argv, stage = _pop_value(argv, '--stage', '1')
    if stage not in STAGES:
        raise SystemExit('[错误] --stage 只支持 1 / 2 / 3，收到: %s' % stage)
    source = 'irc'
    if stage != '1':
        # Stage-1 不分源：保持与旧入口脚本一致，--source 不在 Stage-1 被消费
        argv, source = _pop_value(argv, '--source', 'irc')
        check_source(source)
    sys.argv = build_argv(stage, source, argv)
    return trainer_main()


if __name__ == '__main__':
    main()
