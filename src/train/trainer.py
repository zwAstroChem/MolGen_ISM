from __future__ import annotations


import argparse
import json
import os
import random
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in (str(_HERE), str(_SRC / 'train'), str(_SRC / 'preprocessing'),
            str(_SRC / 'postprocessing')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import selfies as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    from data_processor import MoleculeDataProcessor
    from model import LSTMGenerator, SELFIESTokenizer, TransformerGenerator
    from structure_tokens import (
        DEFAULT_GROUP_PATTERNS,
        build_group_conditioned_sequence,
        detect_group_tokens,
        tokenize_mixed_sequence,
    )
except ImportError:
    from .data_processor import MoleculeDataProcessor
    from .model import LSTMGenerator, SELFIESTokenizer, TransformerGenerator
    from .structure_tokens import (
        DEFAULT_GROUP_PATTERNS,
        build_group_conditioned_sequence,
        detect_group_tokens,
        tokenize_mixed_sequence,
    )

SPECIAL_TOKENS = ['<PAD>', '<START>', '<END>']

METAL_ELEMENTS = {
    'Li', 'Be', 'Na', 'Mg', 'Al', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn',
    'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo',
    'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Cs', 'Ba', 'La',
    'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm',
    'Yb', 'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl',
    'Pb', 'Bi', 'Po', 'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am',
    'Cm', 'Bk', 'Cf', 'Es', 'Fm', 'Md', 'No', 'Lr',
}


def resolve_existing_path(path_value: str, script_dir: Path, project_root: Path) -> str:
    """解析输入路径，兼容从项目根目录或 src 目录启动。"""
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return str(p)

    candidates = [
        Path.cwd() / p,
        script_dir / p,
        project_root / p,
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())
    return str((project_root / p).resolve())


def resolve_output_path(path_value: str, script_dir: Path, project_root: Path) -> str:
    """解析输出目录路径，默认锚定到项目根目录。"""
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return str(p)

    if str(p).startswith('src' + os.sep):
        return str((project_root / p).resolve())
    return str((project_root / p).resolve())


@dataclass
class SequencePack:
    smiles: List[str]
    sequences: List[str]


class SelfiesDataset(Dataset):
    def __init__(self, sequences: Sequence[str], tokenizer: SELFIESTokenizer, max_length: int = 150):
        self.sequences = list(sequences)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sequence = self.sequences[idx]
        indices = self.tokenizer.encode(sequence)

        start_token = self.tokenizer.vocab['<START>']
        end_token = self.tokenizer.vocab['<END>']
        pad_token = self.tokenizer.vocab['<PAD>']

        indices = [start_token] + indices + [end_token]
        true_len = min(len(indices), self.max_length)

        if len(indices) > self.max_length:
            indices = indices[: self.max_length]
        else:
            indices = indices + [pad_token] * (self.max_length - len(indices))

        return torch.tensor(indices, dtype=torch.long), true_len


def collate_fn(batch: Sequence[Tuple[torch.Tensor, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    seqs, lengths = zip(*batch)
    return torch.stack(seqs), torch.tensor(lengths, dtype=torch.long)


def set_seed(seed: int, deterministic: bool = True) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def canonical_selfies_from_smiles(smiles: str) -> Tuple[str, str, Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f'无效 SMILES: {smiles}')
    canonical_smi = Chem.MolToSmiles(mol, canonical=True)
    selfies_str = sf.encoder(canonical_smi)
    return canonical_smi, selfies_str, mol


def build_sequence(selfies_str: str, mol: Chem.Mol, use_group_tokens: bool) -> str:
    if not use_group_tokens:
        return selfies_str
    group_tokens = detect_group_tokens(mol, DEFAULT_GROUP_PATTERNS)
    return build_group_conditioned_sequence(selfies_str, group_tokens)


def build_train_sequences(
    smiles_list: Sequence[str],
    augment_factor: int,
    use_group_tokens: bool,
    dynamic_augment: bool,
    augment_min: int,
    augment_max: int,
    diversity_sample_size: int,
    random_seed: Optional[int] = None,
) -> SequencePack:
    processor = MoleculeDataProcessor('__in_memory__')
    processor.valid_smiles = list(smiles_list)
    aug_smiles, aug_selfies, aug_sequences, _ = processor.augment_data(
        augment_factor=augment_factor,
        use_group_tokens=use_group_tokens,
        dynamic_augment=dynamic_augment,
        augment_min=augment_min,
        augment_max=augment_max,
        diversity_sample_size=diversity_sample_size,
        random_seed=random_seed,
    )
    sequences = aug_sequences if use_group_tokens else aug_selfies
    return SequencePack(smiles=aug_smiles, sequences=sequences)


def build_val_sequences(
    smiles_list: Sequence[str],
    use_group_tokens: bool,
    val_augment: int = 1,
    random_seed: int = 42,
) -> SequencePack:
    """验证集序列。

    val_augment=1（默认）时只保留 canonical 序列（与旧口径一致）；
    val_augment>1 时每个验证分子额外生成确定性的 rooted-atom 变体，
    用于压低小验证集上的评估噪声（不改变分子集合本身）。
    """
    val_augment = max(1, int(val_augment))
    canonical_smiles: List[str] = []
    sequences: List[str] = []
    for smi in smiles_list:
        canonical_smi, selfies_str, mol = canonical_selfies_from_smiles(smi)
        seqs = [build_sequence(selfies_str, mol, use_group_tokens)]
        n_atoms = max(1, mol.GetNumAtoms())
        for k in range(1, val_augment):
            root = int((random_seed + k * 7919) % n_atoms)
            try:
                alt_smi = Chem.MolToSmiles(
                    mol, canonical=False, doRandom=False, rootedAtAtom=root
                )
                alt_seq = build_sequence(
                    sf.encoder(alt_smi), mol, use_group_tokens
                )
                if alt_seq not in seqs:
                    seqs.append(alt_seq)
            except Exception:
                continue
        for seq in seqs:
            canonical_smiles.append(canonical_smi)
            sequences.append(seq)
    return SequencePack(smiles=canonical_smiles, sequences=sequences)


def extract_sequence_tokens(sequence: str) -> List[str]:
    tokens = tokenize_mixed_sequence(sequence)
    if not tokens:
        tokens = list(sf.split_selfies(sequence))
    return list(tokens)


def sequence_has_oov_token(sequence: str, vocab: Dict[str, int]) -> bool:
    return any(tok not in vocab for tok in extract_sequence_tokens(sequence))


def filter_oov_sequences(pack: SequencePack, vocab: Dict[str, int]) -> Tuple[SequencePack, int]:
    kept_smiles: List[str] = []
    kept_sequences: List[str] = []
    removed = 0
    for smi, seq in zip(pack.smiles, pack.sequences):
        if sequence_has_oov_token(seq, vocab):
            removed += 1
            continue
        kept_smiles.append(smi)
        kept_sequences.append(seq)
    return SequencePack(smiles=kept_smiles, sequences=kept_sequences), removed


def collect_new_tokens_from_packs(packs: Sequence[SequencePack], base_vocab: Dict[str, int]) -> List[str]:
    new_tokens = set()
    for pack in packs:
        for seq in pack.sequences:
            for tok in extract_sequence_tokens(seq):
                if tok not in base_vocab:
                    new_tokens.add(tok)
    return sorted(new_tokens)


def build_expanded_vocab_from_checkpoint(
    checkpoint_vocab: Dict[str, int],
    train_pack: SequencePack,
    val_pack: SequencePack,
) -> Tuple[Dict[str, int], List[str]]:
    vocab = dict(checkpoint_vocab)
    new_tokens = collect_new_tokens_from_packs([train_pack, val_pack], checkpoint_vocab)

    next_idx = max(vocab.values()) + 1 if vocab else 0
    for token in new_tokens:
        if token in vocab:
            continue
        vocab[token] = next_idx
        next_idx += 1

    for token in SPECIAL_TOKENS:
        if token not in vocab:
            vocab[token] = next_idx
            next_idx += 1

    return vocab, new_tokens


def summarize_new_tokens(new_tokens: Sequence[str], max_show: int = 20) -> str:
    if not new_tokens:
        return '无新增 token'
    if len(new_tokens) <= max_show:
        return ', '.join(new_tokens)
    shown = ', '.join(new_tokens[:max_show])
    return f'{shown} ... 共 {len(new_tokens)} 个'


def build_vocab_from_sequences(sequences: Sequence[str]) -> Dict[str, int]:
    all_tokens = set()
    for seq in sequences:
        all_tokens.update(extract_sequence_tokens(seq))
    vocab = {token: idx for idx, token in enumerate(sorted(all_tokens))}
    for token in SPECIAL_TOKENS:
        vocab[token] = len(vocab)
    return vocab


def split_molecules(valid_smiles: Sequence[str], val_ratio: float, seed: int) -> Tuple[List[str], List[str]]:
    indices = np.random.RandomState(seed).permutation(len(valid_smiles))
    split = max(1, int((1.0 - val_ratio) * len(valid_smiles)))
    if split >= len(valid_smiles):
        split = len(valid_smiles) - 1
    train_idx = indices[:split]
    val_idx = indices[split:]
    return [valid_smiles[i] for i in train_idx], [valid_smiles[i] for i in val_idx]


def kfold_split(data: list, k: int = 5, seed: int = 42
                ) -> List[Tuple[List[int], List[int]]]:
    """
    生成K折交叉验证的训练/验证集索引。

    Args:
        data: 数据列表（只用长度信息）
        k: 折数（≥2）
        seed: 随机种子

    Returns:
        长度为k的列表，每个元素为 (train_indices, val_indices)
    """
    n = len(data)
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n)

    sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
    folds: List[Tuple[List[int], List[int]]] = []
    start = 0
    for size in sizes:
        val_idx = indices[start:start + size].tolist()
        train_idx = np.concatenate([indices[:start], indices[start + size:]]).tolist()
        folds.append((train_idx, val_idx))
        start += size

    return folds


def save_split_records(train_smiles: Sequence[str], val_smiles: Sequence[str], output_dir: str, suffix: str = '') -> None:
    os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame({'smiles': list(train_smiles), 'split': 'train'}).to_csv(
        os.path.join(output_dir, f'train_split{suffix}.csv'), index=False
    )
    pd.DataFrame({'smiles': list(val_smiles), 'split': 'val'}).to_csv(
        os.path.join(output_dir, f'val_split{suffix}.csv'), index=False
    )


def save_loss_history(
    history: Dict[str, List[float]],
    output_dir: str,
    suffix: str = '',
) -> None:
    """把逐轮损失明细写成 CSV。"""
    epochs = list(range(1, len(history['train_loss']) + 1))
    if not epochs:
        return

    os.makedirs(output_dir, exist_ok=True)
    loss_data: Dict[str, List[float]] = {
        'epoch': epochs,
        'train_loss': history['train_loss'],
        'val_loss': history['val_loss'],
    }
    if 'train_eval_loss' in history and len(history['train_eval_loss']) == len(epochs):
        loss_data['train_eval_loss'] = history['train_eval_loss']
    if 'train_objective' in history and len(history['train_objective']) == len(epochs):
        loss_data['train_objective'] = history['train_objective']

    loss_df = pd.DataFrame(loss_data)
    csv_path = os.path.join(output_dir, f'loss_history{suffix}.csv')
    loss_df.to_csv(csv_path, index=False)
    print(f'✓ 损失明细已保存: {csv_path}')


def save_training_summary(
    output_dir: str,
    summary: Dict[str, object],
    suffix: str = '',
) -> str:
    """保存训练结束后的可读汇总，便于快速确认是否跑完及最终指标。"""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f'training_summary{suffix}.csv')
    pd.DataFrame([summary]).to_csv(csv_path, index=False)
    print(f'✓ 训练汇总已保存: {csv_path}')
    return csv_path


def build_model(
    model_type: str,
    vocab_size: int,
    embedding_dim: int,
    hidden_dim: int,
    dropout: float,
    vocab: Dict[str, int],
    num_layers: int = 4,
    num_heads: int = 4,
) -> nn.Module:
    if model_type == 'lstm':
        return LSTMGenerator(
            vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=vocab['<PAD>'],
        )
    return TransformerGenerator(
        vocab_size,
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        dropout=dropout,
        pad_idx=vocab['<PAD>'],
    )


def load_checkpoint_with_vocab_expansion(
    model: nn.Module,
    checkpoint_state_dict: Dict[str, torch.Tensor],
    old_vocab: Dict[str, int],
    new_vocab: Dict[str, int],
) -> None:
    """把 checkpoint 中的参数张量按词表对应关系迁移到扩展后的模型。"""
    model_state = model.state_dict()
    copied_keys = []
    skipped_keys = []

    for key, ckpt_tensor in checkpoint_state_dict.items():
        if key not in model_state:
            skipped_keys.append(key)
            continue

        target_tensor = model_state[key]
        if ckpt_tensor.shape == target_tensor.shape:
            target_tensor.copy_(ckpt_tensor)
            copied_keys.append(key)
            continue

        if key in {'embedding.weight', 'fc.weight', 'fc.bias'}:
            if key == 'embedding.weight':
                rows_to_copy = min(ckpt_tensor.size(0), target_tensor.size(0))
                target_tensor[:rows_to_copy].copy_(ckpt_tensor[:rows_to_copy])
            elif key == 'fc.weight':
                rows_to_copy = min(ckpt_tensor.size(0), target_tensor.size(0))
                cols_to_copy = min(ckpt_tensor.size(1), target_tensor.size(1))
                target_tensor[:rows_to_copy, :cols_to_copy].copy_(ckpt_tensor[:rows_to_copy, :cols_to_copy])
            elif key == 'fc.bias':
                rows_to_copy = min(ckpt_tensor.size(0), target_tensor.size(0))
                target_tensor[:rows_to_copy].copy_(ckpt_tensor[:rows_to_copy])
            copied_keys.append(key)
            continue

        skipped_keys.append(key)

    old_indices = sorted({idx for idx in old_vocab.values() if 0 <= idx < model_state['embedding.weight'].size(0)})
    new_indices = sorted(
        {
            idx
            for tok, idx in new_vocab.items()
            if tok not in old_vocab and 0 <= idx < model_state['embedding.weight'].size(0)
        }
    )

    def _scaled_init_rows(param_name: str, minimum_std: float = 1e-3) -> None:
        if not new_indices or param_name not in model_state:
            return

        tensor = model_state[param_name]
        valid_old = [i for i in old_indices if i < tensor.size(0)]
        valid_new = [i for i in new_indices if i < tensor.size(0)]
        if not valid_new:
            return

        if valid_old:
            ref = tensor[valid_old]
            if ref.dim() == 1:
                mean = ref.mean()
                std = ref.std(unbiased=False).clamp_min(minimum_std)
                tensor[valid_new].normal_(mean=float(mean.item()), std=float(std.item()))
            else:
                mean = ref.mean(dim=0, keepdim=True)
                std = ref.std(dim=0, unbiased=False, keepdim=True).clamp_min(minimum_std)
                noise = torch.randn((len(valid_new),) + tuple(ref.shape[1:]), device=tensor.device, dtype=tensor.dtype)
                tensor[valid_new] = noise * std + mean
            return

        if tensor.dim() == 1:
            tensor[valid_new].normal_(mean=0.0, std=0.02)
        else:
            tensor[valid_new].normal_(mean=0.0, std=0.02)

    _scaled_init_rows('embedding.weight')
    _scaled_init_rows('fc.weight')
    _scaled_init_rows('fc.bias')

    model.load_state_dict(model_state, strict=False)
    print(f'✓ 已迁移 checkpoint 权重: {len(copied_keys)} 个参数张量')
    if skipped_keys:
        print(f'⚠ 未直接迁移的参数张量: {len(skipped_keys)} 个')

    added_tokens = [tok for tok in new_vocab if tok not in old_vocab]
    if added_tokens:
        print(f'✓ 新增 token 已使用旧权重统计量缩放初始化: {len(added_tokens)} 个')
        print(f'  新增 token: {summarize_new_tokens(sorted(added_tokens))}')


def forward_with_model_type(model: nn.Module, input_ids: torch.Tensor, lengths: torch.Tensor, pad_idx: int) -> torch.Tensor:
    if isinstance(model, TransformerGenerator):
        src_key_padding_mask = input_ids == pad_idx
        return model(input_ids, src_key_padding_mask=src_key_padding_mask)
    return model(input_ids, lengths)


def get_l2_regularization_loss(model: nn.Module, lambda_l2: float = 1.0) -> torch.Tensor:
    """
    计算模型所有可训练参数的L2正则化损失（Frobenius范数平方）。

    注意：AdamW已内置weight_decay（即L2正则化），此函数用于在损失函数中
    额外增加L2惩罚项（通常 lambda_l2 设为很小的值，如1e-4）。

    Args:
        model: PyTorch模型
        lambda_l2: L2正则化系数

    Returns:
        L2正则化损失（标量张量）
    """
    l2_loss = 0.0
    for param in model.parameters():
        if param.requires_grad:
            l2_loss = l2_loss + param.pow(2).sum()
    return lambda_l2 * l2_loss


def compute_language_model_loss(
    model: nn.Module,
    seqs: torch.Tensor,
    lengths: torch.Tensor,
    pad_idx: int,
    label_smoothing: float,
    l2_lambda: float = 0.0,
) -> Tuple[torch.Tensor, float, int]:
    input_ids = seqs[:, :-1]
    target_ids = seqs[:, 1:]
    input_lengths = torch.clamp(lengths - 1, min=1)

    output = forward_with_model_type(model, input_ids, input_lengths, pad_idx)
    logits_flat = output.reshape(-1, output.size(-1))
    targets_flat = target_ids.reshape(-1)
    ce_sum = F.cross_entropy(
        logits_flat,
        targets_flat,
        ignore_index=pad_idx,
        reduction='sum',
        label_smoothing=label_smoothing,
    )

    valid_tokens = int((targets_flat != pad_idx).sum().item())
    valid_tokens = max(1, valid_tokens)
    ce_loss = ce_sum / valid_tokens
    objective = ce_loss

    if l2_lambda > 0.0:
        objective = objective + l2_lambda * get_l2_regularization_loss(model)

    return objective, float(ce_sum.detach().item()), valid_tokens


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    pad_idx: int,
    label_smoothing: float,
    device: torch.device,
    grad_accum_steps: int = 1,
    l2_lambda: float = 0.0,
) -> Tuple[float, float]:
    model.train()
    total_ce_sum = 0.0
    total_tokens = 0
    total_objective = 0.0
    total_steps = 0

    grad_accum_steps = max(1, int(grad_accum_steps))
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(train_loader, desc='Training', leave=False)
    for step_idx, (seqs, lengths) in enumerate(pbar):
        seqs = seqs.to(device)
        lengths = lengths.to(device)
        objective, ce_sum, token_count = compute_language_model_loss(
            model,
            seqs,
            lengths,
            pad_idx=pad_idx,
            label_smoothing=label_smoothing,
            l2_lambda=l2_lambda,
        )
        (objective / grad_accum_steps).backward()

        should_step = ((step_idx + 1) % grad_accum_steps == 0) or ((step_idx + 1) == len(train_loader))
        if should_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_ce_sum += ce_sum
        total_tokens += token_count
        total_objective += float(objective.item())
        total_steps += 1
        pbar.set_postfix(
            {
                'train_ce': total_ce_sum / max(1, total_tokens),
                'objective': total_objective / max(1, total_steps),
            }
        )

    train_ce = total_ce_sum / max(1, total_tokens)
    train_objective = total_objective / max(1, total_steps)
    return train_ce, train_objective


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    pad_idx: int,
    label_smoothing: float,
    device: torch.device,
) -> float:
    model.eval()
    total_ce_sum = 0.0
    total_tokens = 0

    with torch.no_grad():
        for seqs, lengths in val_loader:
            seqs = seqs.to(device)
            lengths = lengths.to(device)
            _, ce_sum, token_count = compute_language_model_loss(
                model,
                seqs,
                lengths,
                pad_idx=pad_idx,
                label_smoothing=label_smoothing,
                l2_lambda=0.0,
            )
            total_ce_sum += ce_sum
            total_tokens += token_count

    return total_ce_sum / max(1, total_tokens)


def set_backbone_trainability(model: nn.Module, freeze_backbone: bool, freeze_embeddings: bool = True) -> None:
    for param in model.parameters():
        param.requires_grad = True

    if not freeze_backbone:
        return

    if isinstance(model, TransformerGenerator):
        if freeze_embeddings:
            for param in model.embedding.parameters():
                param.requires_grad = False
        transformer_layers = list(model.transformer.layers)
        if len(transformer_layers) > 1:
            for layer in transformer_layers[:-1]:
                for param in layer.parameters():
                    param.requires_grad = False
        return

    if isinstance(model, LSTMGenerator):
        if freeze_embeddings:
            for param in model.embedding.parameters():
                param.requires_grad = False
        for param in model.lstm.parameters():
            param.requires_grad = False
        return


def build_optimizer(model: nn.Module, args: argparse.Namespace, lr: Optional[float] = None) -> torch.optim.Optimizer:
    effective_lr = float(args.learning_rate if lr is None else lr)
    all_params = list(model.parameters())
    if not all_params:
        raise ValueError('模型参数为空，无法构建优化器。')
    return AdamW(all_params, lr=effective_lr, weight_decay=args.weight_decay)


def warmup_adamw_second_moment(
    optimizer: torch.optim.Optimizer,
    params: Sequence[torch.nn.Parameter],
    exp_avg_sq_init: float,
) -> int:
    """为新解冻参数预热 AdamW 二阶动量，降低解冻瞬间更新震荡。"""
    warmed = 0
    exp_avg_sq_init = float(max(exp_avg_sq_init, 1e-8))

    for p in params:
        if p not in optimizer.state:
            optimizer.state[p] = {}
        state = optimizer.state[p]

        if 'step' not in state:
            state['step'] = torch.zeros((), dtype=torch.float32, device=p.device)
        if 'exp_avg' not in state:
            state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
        if 'exp_avg_sq' not in state:
            state['exp_avg_sq'] = torch.full_like(p, exp_avg_sq_init, memory_format=torch.preserve_format)
            warmed += 1
        else:
            state['exp_avg_sq'].clamp_(min=exp_avg_sq_init)
            warmed += 1

        if optimizer.defaults.get('amsgrad', False):
            if 'max_exp_avg_sq' not in state:
                state['max_exp_avg_sq'] = torch.full_like(p, exp_avg_sq_init, memory_format=torch.preserve_format)
            else:
                state['max_exp_avg_sq'].clamp_(min=exp_avg_sq_init)

    return warmed


def build_scheduler(optimizer: torch.optim.Optimizer, total_epochs: int, base_lr: float) -> CosineAnnealingLR:
    return CosineAnnealingLR(optimizer, T_max=max(1, total_epochs), eta_min=base_lr * 0.01)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    tokenizer: SELFIESTokenizer,
    args: argparse.Namespace,
    path: str,
    epoch: int,
    train_loss: float,
    val_loss: float,
) -> None:
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'vocab': tokenizer.vocab,
        'model_type': args.model_type,
        'args': vars(args),
        'val_loss': val_loss,
        'train_loss': train_loss,
        'training_stage': getattr(args, 'training_stage', ''),
        'init_checkpoint': getattr(args, 'init_checkpoint', ''),
        'feature_flags': {
            'use_group_tokens': bool(getattr(args, 'use_group_tokens', False)),
            'dynamic_augment': bool(getattr(args, 'dynamic_augment', False)),
        },
    }
    torch.save(checkpoint, path)


def train_single_fold(
    model: nn.Module,
    train_sequences: Sequence[str],
    val_sequences: Sequence[str],
    tokenizer: SELFIESTokenizer,
    args: argparse.Namespace,
    device: torch.device,
    run_seed: int,
    fold_idx: Optional[int] = None,
) -> Tuple[float, Dict[str, List[float]]]:
    fold_label = f'Fold {fold_idx}' if fold_idx is not None else '训练'

    train_dataset = SelfiesDataset(train_sequences, tokenizer, args.max_length)
    val_dataset = SelfiesDataset(val_sequences, tokenizer, args.max_length)

    train_generator = torch.Generator()
    train_generator.manual_seed(run_seed)
    eval_generator = torch.Generator()
    eval_generator.manual_seed(run_seed + 1)
    pin_memory = device.type == 'cuda'

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=train_generator,
        persistent_workers=args.num_workers > 0,
    )
    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=eval_generator,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=eval_generator,
        persistent_workers=args.num_workers > 0,
    )

    pad_idx = tokenizer.vocab['<PAD>']

    current_lr = args.learning_rate
    frozen_phase_active = args.freeze_backbone_epochs > 0
    set_backbone_trainability(model, freeze_backbone=frozen_phase_active, freeze_embeddings=args.freeze_embeddings)
    scheduler_total_epochs = args.epochs
    if frozen_phase_active:
        current_lr = args.learning_rate * args.frozen_phase_lr_scale
        scheduler_total_epochs = max(1, args.freeze_backbone_epochs)
        print(f'✓ 启用保守微调：前 {args.freeze_backbone_epochs} 个 epoch 冻结 backbone，当前 LR={current_lr:.2e}')

    optimizer = build_optimizer(model, args, lr=current_lr)
    scheduler = build_scheduler(optimizer, scheduler_total_epochs, current_lr)

    best_val_loss = float('inf')
    best_epoch = -1
    best_train_loss = None
    best_train_objective = None
    best_train_eval_loss = None
    history: Dict[str, List[float]] = {'train_loss': [], 'val_loss': [], 'train_objective': []}
    if args.track_train_eval_loss:
        history['train_eval_loss'] = []

    no_improve_count = 0
    last_train_loss = None
    last_val_loss = None
    unfreeze_epoch = -1
    in_unfreeze_transition = False

    for epoch in range(args.epochs):
        if frozen_phase_active and epoch == args.freeze_backbone_epochs:
            frozen_phase_active = False
            prev_trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
            set_backbone_trainability(model, freeze_backbone=False, freeze_embeddings=False)
            newly_unfrozen = [p for p in model.parameters() if p.requires_grad and id(p) not in prev_trainable_ids]
            warmed = warmup_adamw_second_moment(
                optimizer,
                newly_unfrozen,
                exp_avg_sq_init=args.unfreeze_exp_avg_sq_init,
            )

            unfreeze_epoch = epoch
            in_unfreeze_transition = args.unfreeze_transition_epochs > 0
            transition_lr = args.learning_rate
            if in_unfreeze_transition:
                transition_lr = args.learning_rate * args.unfreeze_transition_lr_scale
            for param_group in optimizer.param_groups:
                param_group['lr'] = transition_lr
            remaining_epochs = max(1, args.epochs - epoch)
            scheduler = build_scheduler(optimizer, remaining_epochs, transition_lr)
            print(
                f'✓ Epoch {epoch + 1}: 解冻全部参数，预热 AdamW 二阶动量参数 {warmed} 个，'
                f'当前 LR={transition_lr:.2e}'
            )

        train_loss, train_objective = train_epoch(
            model,
            train_loader,
            optimizer,
            pad_idx=pad_idx,
            label_smoothing=args.label_smoothing,
            device=device,
            grad_accum_steps=args.grad_accum_steps,
            l2_lambda=args.l2_lambda,
        )
        val_loss = validate(
            model,
            val_loader,
            pad_idx=pad_idx,
            label_smoothing=args.eval_label_smoothing,
            device=device,
        )
        train_eval_loss = None
        if args.track_train_eval_loss:
            train_eval_loss = validate(
                model,
                train_eval_loader,
                pad_idx=pad_idx,
                label_smoothing=args.eval_label_smoothing,
                device=device,
            )

        scheduler.step()

        if in_unfreeze_transition and unfreeze_epoch >= 0:
            transition_done = (epoch - unfreeze_epoch + 1) >= args.unfreeze_transition_epochs
            if transition_done:
                in_unfreeze_transition = False
                for param_group in optimizer.param_groups:
                    param_group['lr'] = args.learning_rate
                remaining_epochs = max(1, args.epochs - (epoch + 1))
                scheduler = build_scheduler(optimizer, remaining_epochs, args.learning_rate)
                print(f'✓ Epoch {epoch + 1}: 解冻过渡期结束，LR 恢复为 {args.learning_rate:.2e}')

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_objective'].append(train_objective)
        if args.track_train_eval_loss and train_eval_loss is not None:
            history['train_eval_loss'].append(train_eval_loss)

        last_train_loss = train_loss
        last_val_loss = val_loss

        gap = (train_eval_loss - val_loss) if train_eval_loss is not None else (train_loss - val_loss)
        eval_gap_text = ''
        if train_eval_loss is not None:
            eval_gap = train_eval_loss - val_loss
            eval_gap_text = f', TrainEval: {train_eval_loss:.4f}, EvalGap: {eval_gap:.4f}'

        print(
            f'\n{fold_label} Epoch {epoch + 1}/{args.epochs} - '
            f'Train: {train_loss:.4f}, Val: {val_loss:.4f}, '
            f'Gap: {gap:.4f}, Obj: {train_objective:.4f}{eval_gap_text}, '
            f'LR: {scheduler.get_last_lr()[0]:.6e}'
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_train_loss = train_loss
            best_train_objective = train_objective
            if train_eval_loss is not None:
                best_train_eval_loss = train_eval_loss
            no_improve_count = 0
            suffix = f'_fold{fold_idx}' if fold_idx is not None else ''
            checkpoint_path = os.path.join(args.output_dir, f'best_model{suffix}.pt')
            save_checkpoint(model, optimizer, tokenizer, args, checkpoint_path, epoch, train_loss, val_loss)
            print(f'✓ 保存最佳模型 (val_loss={val_loss:.4f}) → {checkpoint_path}')
        else:
            no_improve_count += 1

        if args.patience > 0 and no_improve_count >= args.patience:
            print(f'\n早停: 验证集连续 {args.patience} 个 epoch 没有改进')
            break

    if last_val_loss is not None:
        suffix = f'_fold{fold_idx}' if fold_idx is not None else ''
        last_path = os.path.join(args.output_dir, f'last_model{suffix}.pt')
        save_checkpoint(model, optimizer, tokenizer, args, last_path, len(history['train_loss']) - 1, last_train_loss, last_val_loss)
        print(f'✓ 保存最后一轮模型 (val_loss={last_val_loss:.4f}) → {last_path}')

        if getattr(args, 'full_data', False):
            full_best_path = os.path.join(args.output_dir, f'best_model{suffix}.pt')
            save_checkpoint(model, optimizer, tokenizer, args, full_best_path,
                            len(history['train_loss']) - 1, last_train_loss, last_val_loss)
            checkpoint_path = full_best_path
            best_epoch = len(history['train_loss'])
            best_val_loss = float(last_val_loss)
            best_train_loss = last_train_loss
            best_train_objective = train_objective
            best_train_eval_loss = train_eval_loss if args.track_train_eval_loss else None
            selection_rule = 'full_data_last_epoch'
            print(f'✓ [full_data] best_model 取最后一轮 → {full_best_path}')
        else:
            selection_rule = 'argmin_val_loss'

        summary = {
            'stage': args.training_stage or '',
            'fold': fold_idx if fold_idx is not None else 0,
            'seed': int(getattr(args, 'seed', 42)),
            'epochs_ran': len(history['train_loss']),
            'best_epoch': best_epoch,
            'best_val_loss': float(best_val_loss),
            'best_train_loss': float(best_train_loss) if best_train_loss is not None else None,
            'best_train_objective': float(best_train_objective) if best_train_objective is not None else None,
            'best_train_eval_loss': float(best_train_eval_loss) if best_train_eval_loss is not None else None,
            'last_train_loss': float(last_train_loss) if last_train_loss is not None else None,
            'last_val_loss': float(last_val_loss) if last_val_loss is not None else None,
            'output_dir': args.output_dir,
            'best_model_path': checkpoint_path if best_epoch > 0 else '',
            'last_model_path': last_path,
            'train_sequences': len(train_sequences),
            'val_sequences': len(val_sequences),
            'selection_rule': selection_rule,
            'min_val_loss_seen': float(np.min(history['val_loss'])),
        }
        summary_path = save_training_summary(args.output_dir, summary, suffix=suffix)
        print(f'✓ 本次训练评估汇总路径: {summary_path}')

    return best_val_loss, history


def load_valid_smiles_deduped(data_path: str) -> Tuple[List[str], List[Chem.Mol], int]:
    """Load + validate, then deduplicate at canonical-SMILES level.

    Deduplicating before the train/val split prevents the same molecule from
    appearing in both sets through different SMILES strings.
    """
    processor = MoleculeDataProcessor(data_path)
    smiles_list = processor.load_smiles()
    valid_smiles = processor.validate_smiles(smiles_list)
    mols = list(processor.mols)
    seen_canonical = set()
    kept_smiles: List[str] = []
    kept_mols: List[Chem.Mol] = []
    removed = 0
    for smi, mol in zip(valid_smiles, mols):
        canon = Chem.MolToSmiles(mol, canonical=True)
        if canon in seen_canonical:
            removed += 1
            continue
        seen_canonical.add(canon)
        kept_smiles.append(smi)
        kept_mols.append(mol)
    if removed > 0:
        print(f'[dedup] removed {removed} canonical-duplicate rows, kept {len(kept_smiles)}')
    if len(kept_smiles) < 2:
        raise ValueError('not enough valid molecules after canonical dedup (need >= 2)')
    return kept_smiles, kept_mols, removed


def save_data_profile(
    mols: Sequence[Chem.Mol],
    output_dir: str,
) -> str:
    """Save a small chemistry profile of the loaded data for distribution checks."""
    n = len(mols)
    heavy_counts = np.array([m.GetNumHeavyAtoms() for m in mols], dtype=np.int64)
    cyclic = 0
    charged = 0
    metal = 0
    si = 0
    element_row_hits = Counter()
    for m in mols:
        if m.GetRingInfo().NumRings() > 0:
            cyclic += 1
        if Chem.GetFormalCharge(m) != 0:
            charged += 1
        symbols = {a.GetSymbol() for a in m.GetAtoms()}
        if symbols & METAL_ELEMENTS:
            metal += 1
        if 'Si' in symbols:
            si += 1
        for e in symbols:
            element_row_hits[e] += 1

    heavy_hist = Counter(int(x) for x in heavy_counts.tolist())
    profile = {
        'n_molecules': n,
        'heavy_atoms': {
            'mean': round(float(np.mean(heavy_counts)), 3) if n else 0.0,
            'median': float(np.median(heavy_counts)) if n else 0.0,
            'min': int(np.min(heavy_counts)) if n else 0,
            'max': int(np.max(heavy_counts)) if n else 0,
            'histogram': {str(k): int(heavy_hist[k]) for k in sorted(heavy_hist)},
        },
        'topology': {
            'linear': int(n - cyclic),
            'linear_pct': round(100.0 * (n - cyclic) / n, 2) if n else 0.0,
            'cyclic': int(cyclic),
            'cyclic_pct': round(100.0 * cyclic / n, 2) if n else 0.0,
        },
        'charge': {
            'neutral': int(n - charged),
            'neutral_pct': round(100.0 * (n - charged) / n, 2) if n else 0.0,
            'charged': int(charged),
            'charged_pct': round(100.0 * charged / n, 2) if n else 0.0,
        },
        'elements': {
            'contains_metal': int(metal),
            'contains_si': int(si),
            'row_hits': {k: int(element_row_hits[k]) for k in sorted(element_row_hits)},
        },
    }
    os.makedirs(output_dir, exist_ok=True)
    profile_path = os.path.join(output_dir, 'data_profile.json')
    with open(profile_path, 'w', encoding='utf-8') as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)

    print('[data profile] n={} heavy_mean={} heavy_median={} heavy_range=[{},{}]'.format(
        n,
        profile['heavy_atoms']['mean'],
        profile['heavy_atoms']['median'],
        profile['heavy_atoms']['min'],
        profile['heavy_atoms']['max'],
    ))
    print('[data profile] linear={} ({:.2f}%) cyclic={} ({:.2f}%) charged={} ({:.2f}%) metal={} si={}'.format(
        profile['topology']['linear'],
        profile['topology']['linear_pct'],
        profile['topology']['cyclic'],
        profile['topology']['cyclic_pct'],
        profile['charge']['charged'],
        profile['charge']['charged_pct'],
        profile['elements']['contains_metal'],
        profile['elements']['contains_si'],
    ))
    print('[data profile] saved: {}'.format(profile_path))
    return profile_path


def load_valid_smiles(data_path: str) -> List[str]:
    processor = MoleculeDataProcessor(data_path)
    smiles_list = processor.load_smiles()
    valid_smiles = processor.validate_smiles(smiles_list)
    if len(valid_smiles) < 2:
        raise ValueError('有效分子数量不足，至少需要 2 个分子才能切分训练/验证集。')
    return valid_smiles


def apply_base_vocab(
    base_vocab: Dict[str, int],
    train_pack: SequencePack,
    val_pack: SequencePack,
    disable_vocab_expansion: bool,
    strict_msg: str,
    expand_msg: str,
) -> Tuple[SequencePack, SequencePack, Dict[str, int], List[str]]:
    """按给定基础词表确定词表：严格复用（过滤 OOV）或自动扩展。

    strict_msg 与 expand_msg 分别为两种模式的提示文案，由调用方传入。
    """
    added_tokens: List[str] = []
    if disable_vocab_expansion:
        vocab = base_vocab
        train_pack, train_removed = filter_oov_sequences(train_pack, vocab)
        val_pack, val_removed = filter_oov_sequences(val_pack, vocab)
        print(strict_msg.format(train=train_removed, val=val_removed))
    else:
        vocab, added_tokens = build_expanded_vocab_from_checkpoint(
            base_vocab, train_pack, val_pack)
        print(expand_msg.format(added=len(added_tokens)))
        if added_tokens:
            print(f'  新增 token: {summarize_new_tokens(added_tokens)}')
    return train_pack, val_pack, vocab, added_tokens


def prepare_fold_data(
    train_smiles: Sequence[str],
    val_smiles: Sequence[str],
    args: argparse.Namespace,
    init_ckpt: Optional[Dict],
    random_seed: Optional[int] = None,
    vocab_src_ckpt: Optional[Dict] = None,
) -> Tuple[SequencePack, SequencePack, Dict[str, int], List[str]]:
    train_pack = build_train_sequences(
        train_smiles,
        augment_factor=args.augment,
        use_group_tokens=args.use_group_tokens,
        dynamic_augment=args.dynamic_augment,
        augment_min=args.augment_min,
        augment_max=args.augment_max,
        diversity_sample_size=args.diversity_sample_size,
        random_seed=random_seed,
    )
    val_pack = build_val_sequences(
        val_smiles,
        use_group_tokens=args.use_group_tokens,
        val_augment=int(getattr(args, 'val_augment', 1)),
        random_seed=int(random_seed or 42),
    )

    added_tokens: List[str] = []
    if args.reuse_vocab_from_checkpoint:
        if init_ckpt is None:
            raise ValueError('--reuse_vocab_from_checkpoint 需要同时提供 --init_checkpoint')
        train_pack, val_pack, vocab, added_tokens = apply_base_vocab(
            init_ckpt['vocab'], train_pack, val_pack, args.disable_vocab_expansion,
            '✓ 严格复用 checkpoint 词表，训练集移除 {train} 条 OOV，验证集移除 {val} 条 OOV',
            '✓ 基于 checkpoint 词表自动扩展: 新增 {added} 个 token')
    elif vocab_src_ckpt is not None:
        train_pack, val_pack, vocab, added_tokens = apply_base_vocab(
            vocab_src_ckpt['vocab'], train_pack, val_pack, args.disable_vocab_expansion,
            '✓ 严格使用指定 checkpoint 词表（权重随机初始化），'
            '训练集移除 {train} 条 OOV，验证集移除 {val} 条 OOV',
            '✓ 以指定 checkpoint 词表为基准（权重随机初始化），自动扩展: 新增 {added} 个 token')
    else:
        vocab = build_vocab_from_sequences(train_pack.sequences)
        val_pack, val_removed = filter_oov_sequences(val_pack, vocab)
        if val_removed > 0:
            print(f'⚠ 验证集因训练词表 OOV 移除了 {val_removed} 条序列')

    if len(train_pack.sequences) == 0:
        raise ValueError('训练集在词表处理后为空，请检查数据或 checkpoint 词表。')
    if len(val_pack.sequences) == 0:
        raise ValueError('验证集在词表处理后为空，请检查切分或词表覆盖。')

    return train_pack, val_pack, vocab, added_tokens


def run_one_training(
    train_pack: SequencePack,
    val_pack: SequencePack,
    vocab: Dict[str, int],
    args: argparse.Namespace,
    init_ckpt: Optional[Dict],
    device: torch.device,
    run_seed: int,
    fold_idx: Optional[int] = None,
    announce_before_train: str = '',
) -> Tuple[float, Dict[str, List[float]]]:
    """构建模型、载入初始化权重、训练一个折（或单次训练），并保存损失明细。

    announce_before_train 非空时，在训练前打印该提示。
    """
    tokenizer = SELFIESTokenizer(vocab)
    model = build_model(args.model_type, len(vocab), args.embedding_dim,
                        args.hidden_dim, args.dropout, vocab,
                        num_layers=args.num_layers,
                        num_heads=args.num_heads).to(device)
    print(f'模型参数数量: {sum(p.numel() for p in model.parameters()):,}')
    if init_ckpt is not None:
        load_checkpoint_with_vocab_expansion(model, init_ckpt['model_state_dict'],
                                             init_ckpt['vocab'], vocab)

    if announce_before_train:
        print(announce_before_train)

    best_val_loss, history = train_single_fold(
        model,
        train_pack.sequences,
        val_pack.sequences,
        tokenizer,
        args,
        device,
        run_seed=run_seed,
        fold_idx=fold_idx,
    )
    save_loss_history(
        history,
        args.output_dir,
        suffix='' if fold_idx is None else f'_fold{fold_idx}',
    )
    return best_val_loss, history


def build_parser() -> argparse.ArgumentParser:
    """训练器的全部命令行参数（52 项）。"""
    parser = argparse.ArgumentParser(description='Train molecule generator (checkpoint vocab expansion enabled)')
    parser.add_argument('--data_path', default='data/qm9_dataset.csv', help='SMILES data path')
    parser.add_argument('--model_type', default='transformer', choices=['lstm', 'transformer'])
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-3)
    parser.add_argument('--l2_lambda', type=float, default=0.0)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--label_smoothing', type=float, default=0.05)
    parser.add_argument('--eval_label_smoothing', type=float, default=0.0,
                        help='验证/早停/选模用的交叉熵平滑系数（默认 0）：训练仍用 --label_smoothing，'
                             '但评估用纯 CE，使不同 label_smoothing 的试验之间可以直接比较')
    parser.add_argument('--augment', type=int, default=5)
    parser.add_argument('--use_group_tokens', action='store_true')
    parser.add_argument('--dynamic_augment', action='store_true')
    parser.add_argument('--augment_min', type=int, default=1)
    parser.add_argument('--augment_max', type=int, default=12)
    parser.add_argument('--val_augment', type=int, default=1,
                        help='验证集每分子视图数（1=仅 canonical，不增强）')
    parser.add_argument('--full_data', action='store_true',
                        help='全量重训：不切分验证集，使用全部唯一分子训练 '
                             '（val 仅作 in-sample canonical 监控；请用固定 epochs+patience 0）')
    parser.add_argument('--diversity_sample_size', type=int, default=32)
    parser.add_argument('--embedding_dim', type=int, default=128)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--max_length', type=int, default=150)
    parser.add_argument('--patience', type=int, default=8, help='<=0 时禁用早停')
    parser.add_argument('--no_mixup', action='store_true', help='仅为兼容旧命令行保留')
    parser.add_argument('--mixup_alpha', type=float, default=0.2, help='已弃用')
    parser.add_argument('--kfold', type=int, default=0)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fold_seed_stride', type=int, default=1000)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--deterministic', dest='deterministic', action='store_true')
    parser.add_argument('--no_deterministic', dest='deterministic', action='store_false')
    parser.set_defaults(deterministic=True)
    parser.add_argument('--track_train_eval_loss', dest='track_train_eval_loss', action='store_true')
    parser.add_argument('--no_track_train_eval_loss', dest='track_train_eval_loss', action='store_false')
    parser.set_defaults(track_train_eval_loss=True)
    parser.add_argument('--init_checkpoint', default='')
    parser.add_argument('--reuse_vocab_from_checkpoint', action='store_true')
    parser.add_argument('--vocab_from_checkpoint', default='',
                        help='只借用该 checkpoint 的词表（权重仍随机初始化），'
                             '用于参数量对齐的无预训练对照；与 --init_checkpoint 互斥')
    parser.add_argument('--disable_vocab_expansion', action='store_true', help='使用旧行为：直接过滤 OOV，不自动扩展词表')
    parser.add_argument('--cv_allow_vocab_expansion', action='store_true',
                        help='K 折模式下不强制固定词表：改用"checkpoint 词表 ∪ 本折数据全部 token"，'
                             '含 OOV 的分子不再被剔除')
    parser.add_argument('--training_stage', default='')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output_dir', default='checkpoints')
    parser.add_argument('--freeze_backbone_epochs', type=int, default=0)
    parser.add_argument('--freeze_embeddings', dest='freeze_embeddings', action='store_true')
    parser.add_argument('--no_freeze_embeddings', dest='freeze_embeddings', action='store_false')
    parser.set_defaults(freeze_embeddings=True)
    parser.add_argument('--frozen_phase_lr_scale', type=float, default=0.5)
    parser.add_argument('--grad_accum_steps', type=int, default=1)
    parser.add_argument('--unfreeze_transition_epochs', type=int, default=1)
    parser.add_argument('--unfreeze_transition_lr_scale', type=float, default=0.5)
    parser.add_argument('--unfreeze_exp_avg_sq_init', type=float, default=1.0)

    return parser


def main() -> None:
    args = build_parser().parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    args.data_path = resolve_existing_path(args.data_path, script_dir=script_dir, project_root=project_root)
    args.output_dir = resolve_output_path(args.output_dir, script_dir=script_dir, project_root=project_root)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.kfold > 1:
        if args.cv_allow_vocab_expansion:
            # 词表 = checkpoint 词表 ∪ 本折数据全部 token（train+val 合起来覆盖全部分子），
            # 因此不会再有分子因 OOV 被剔除；各折词表仅因数据增强产生的
            # 不同 SMILES 编码而有极少量 token 差异。
            args.disable_vocab_expansion = False
            print('✓ [CV] 全数据词表模式：不剔除 OOV 分子，词表 = checkpoint 词表 ∪ 本折数据全部 token')
        elif not args.disable_vocab_expansion:
            args.disable_vocab_expansion = True
            print('✓ [CV] 自动固定词表（等价 --disable_vocab_expansion），保证各折标签空间一致')
        if args.val_augment > 1:
            args.val_augment = 1
            print('✓ [CV] 自动将 val_augment 置为 1，保证各阶段 CV 口径一致')

    train_config = build_train_config(args, project_root)
    config_path = os.path.join(args.output_dir, 'train_config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(train_config, f, indent=2, ensure_ascii=False)
    print(f'✓ 训练配置已保存: {config_path}')

    set_seed(args.seed, deterministic=args.deterministic)
    device = torch.device(args.device)

    print('=' * 60)
    print('分子生成模型训练（checkpoint 词表扩展版）')
    print(f'模型类型: {args.model_type}')
    print(f'设备: {device}')
    print('Mixup: 已禁用（旧参数仅保留兼容性）')
    print(f'功能基团 token: {"开启" if args.use_group_tokens else "关闭"}')
    print(f'动态增强: {"开启" if args.dynamic_augment else "关闭"}')
    print(f'K 折验证: {args.kfold if args.kfold > 1 else "关闭"}')
    print(f'确定性模式: {"开启" if args.deterministic else "关闭"}')
    print(f'DataLoader workers: {args.num_workers}')
    print(f'训练阶段标记: {args.training_stage if args.training_stage else "未设置"}')
    print(f'checkpoint 词表扩展: {"关闭" if args.disable_vocab_expansion else "开启"}')
    print('=' * 60)

    init_ckpt = None
    ckpt_args: Dict[str, object] = {}
    if args.init_checkpoint:
        if not os.path.isabs(args.init_checkpoint):
            args.init_checkpoint = resolve_existing_path(
                args.init_checkpoint, script_dir=script_dir, project_root=project_root
            )
        if not os.path.exists(args.init_checkpoint):
            raise FileNotFoundError(f'init checkpoint 不存在: {args.init_checkpoint}')
        init_ckpt = torch.load(args.init_checkpoint, map_location='cpu')
        ckpt_args = init_ckpt.get('args', {})
        ckpt_model_type = init_ckpt.get('model_type', args.model_type)
        if ckpt_model_type != args.model_type:
            print(f'⚠ 模型类型从 {args.model_type} 自动切换为 checkpoint 类型 {ckpt_model_type}')
            args.model_type = ckpt_model_type
        print(f'✓ 从 checkpoint 继续训练: {args.init_checkpoint}')

    vocab_src_ckpt: Optional[Dict] = None
    if args.vocab_from_checkpoint:
        if args.init_checkpoint:
            raise ValueError('--vocab_from_checkpoint 与 --init_checkpoint 互斥：前者只借词表、权重保持随机初始化')
        if args.reuse_vocab_from_checkpoint:
            raise ValueError('--vocab_from_checkpoint 与 --reuse_vocab_from_checkpoint 互斥：前者无需续训权重')
        if not os.path.isabs(args.vocab_from_checkpoint):
            args.vocab_from_checkpoint = resolve_existing_path(
                args.vocab_from_checkpoint, script_dir=script_dir, project_root=project_root
            )
        if not os.path.exists(args.vocab_from_checkpoint):
            raise FileNotFoundError(f'词表 checkpoint 不存在: {args.vocab_from_checkpoint}')
        vocab_src_ckpt = torch.load(args.vocab_from_checkpoint, map_location='cpu')
        if 'vocab' not in vocab_src_ckpt:
            raise ValueError(f'该 checkpoint 内没有 vocab 字段: {args.vocab_from_checkpoint}')
        train_config['resolved_paths']['vocab_from_checkpoint'] = args.vocab_from_checkpoint
        print(f'✓ 只借用词表（权重随机初始化）: {args.vocab_from_checkpoint}')
        print(f'  借用词表大小: {len(vocab_src_ckpt["vocab"])}')

    print('\n[1/4] 加载并验证原始分子...')
    valid_smiles, valid_mols, removed_canon = load_valid_smiles_deduped(args.data_path)
    data_profile_path = save_data_profile(valid_mols, args.output_dir)
    print(f'  原始有效分子数: {len(valid_smiles)}')

    effective_embedding_dim = args.embedding_dim
    effective_hidden_dim = args.hidden_dim
    effective_num_layers = args.num_layers
    effective_num_heads = args.num_heads
    effective_dropout = args.dropout
    if init_ckpt is not None:
        effective_embedding_dim = int(ckpt_args.get('embedding_dim', args.embedding_dim))
        effective_hidden_dim = int(ckpt_args.get('hidden_dim', args.hidden_dim))
        effective_num_layers = int(ckpt_args.get('num_layers', args.num_layers))
        effective_num_heads = int(ckpt_args.get('num_heads', args.num_heads))
        print('✓ 继续训练时复用 checkpoint 结构参数，并允许覆盖 Dropout:')
        print(
            f'  model_type={args.model_type}, embedding_dim={effective_embedding_dim}, '
            f'hidden_dim={effective_hidden_dim}, num_layers={effective_num_layers}, '
            f'num_heads={effective_num_heads}, dropout={effective_dropout}'
        )

    args.embedding_dim = effective_embedding_dim
    args.hidden_dim = effective_hidden_dim
    args.num_layers = effective_num_layers
    args.num_heads = effective_num_heads
    args.dropout = effective_dropout

    train_config['model'].update({
        'model_type': args.model_type,
        'embedding_dim': effective_embedding_dim,
        'hidden_dim': effective_hidden_dim,
        'num_layers': effective_num_layers,
        'num_heads': effective_num_heads,
        'max_length': args.max_length,
        'dropout': effective_dropout,
    })
    train_config['canonical_duplicates_removed'] = int(removed_canon)
    train_config['data_profile'] = data_profile_path
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(train_config, f, indent=2, ensure_ascii=False)
    print('updated train_config.json with effective architecture and data profile')

    if args.kfold > 1:
        print(f'\n[2/4] 在原始分子级别执行 K 折切分 (k={args.kfold})...')
        fold_results: List[float] = []
        folds = kfold_split(list(valid_smiles), k=args.kfold, seed=args.seed)

        for fold_idx, (train_idx, val_idx) in enumerate(folds, start=1):
            fold_seed = int(args.seed + fold_idx * args.fold_seed_stride)
            set_seed(fold_seed, deterministic=args.deterministic)
            print(f'\n--- Fold {fold_idx}/{args.kfold} ---')
            print(f'Fold seed: {fold_seed}')
            train_smiles = [valid_smiles[i] for i in train_idx]
            val_smiles = [valid_smiles[i] for i in val_idx]
            print(f'分子级切分: train={len(train_smiles)}, val={len(val_smiles)}')
            save_split_records(train_smiles, val_smiles, args.output_dir, suffix=f'_fold{fold_idx}')

            train_pack, val_pack, vocab, added_tokens = prepare_fold_data(
                train_smiles,
                val_smiles,
                args,
                init_ckpt,
                random_seed=args.seed,
                vocab_src_ckpt=vocab_src_ckpt,
            )
            print(f'增强后训练序列: {len(train_pack.sequences)}, 验证序列: {len(val_pack.sequences)}')
            print(f'词表大小: {len(vocab)}')

            best_val_loss, history = run_one_training(
                train_pack, val_pack, vocab, args, init_ckpt, device,
                run_seed=fold_seed, fold_idx=fold_idx,
            )
            fold_results.append(best_val_loss)
            print(f'Fold {fold_idx} 最佳验证损失: {best_val_loss:.4f}')

        mean_loss = float(np.mean(fold_results))
        std_loss = float(np.std(fold_results))
        print(f'\n[4/4] K 折验证结果: {mean_loss:.4f} ± {std_loss:.4f}')

        fold_csvs = [
            os.path.join(args.output_dir, f'training_summary_fold{i}.csv')
            for i in range(1, args.kfold + 1)
        ]
        fold_rows = []
        for p in fold_csvs:
            if os.path.isfile(p):
                fold_rows.append(pd.read_csv(p).iloc[0].to_dict())
        if fold_rows:
            fold_df = pd.DataFrame(fold_rows)
            best_fold_idx = int(np.argmin(fold_results)) + 1
            agg = {
                'stage': args.training_stage or '',
                'fold': 0,
                'seed': args.seed,
                'epochs_ran': int(round(float(fold_df['epochs_ran'].mean()))),
                'best_epoch': int(round(float(fold_df['best_epoch'].mean()))),
                'best_val_loss': mean_loss,
                'best_train_loss': float(fold_df['best_train_loss'].mean()),
                'best_train_objective': float(
                    fold_df['best_train_objective'].mean()
                ),
                'best_train_eval_loss': float(
                    fold_df['best_train_eval_loss'].mean()
                ),
                'last_train_loss': float(fold_df['last_train_loss'].mean()),
                'last_val_loss': float(fold_df['last_val_loss'].mean()),
                'output_dir': args.output_dir,
                'best_model_path': os.path.join(
                    args.output_dir, f'best_model_fold{best_fold_idx}.pt'
                ),
                'last_model_path': os.path.join(
                    args.output_dir, f'last_model_fold{best_fold_idx}.pt'
                ),
                'train_sequences': int(round(float(fold_df['train_sequences'].mean()))),
                'val_sequences': int(round(float(fold_df['val_sequences'].mean()))),
                'cv_kfold': args.kfold,
                'cv_best_val_std': std_loss,
                'cv_best_val_min': float(np.min(fold_results)),
                'cv_best_val_max': float(np.max(fold_results)),
                'cv_best_fold': best_fold_idx,
            }
            agg_path = os.path.join(args.output_dir, 'training_summary.csv')
            pd.DataFrame([agg]).to_csv(agg_path, index=False)
            fold_df.to_csv(
                os.path.join(args.output_dir, 'kfold_fold_results.csv'),
                index=False,
            )
            kfold_json = {
                'kfold': args.kfold,
                'seed': args.seed,
                'mean_best_val_loss': mean_loss,
                'std_best_val_loss': std_loss,
                'min_best_val_loss': float(np.min(fold_results)),
                'max_best_val_loss': float(np.max(fold_results)),
                'best_fold': best_fold_idx,
                'fold_results': [
                    {'fold': int(i), 'best_val_loss': float(v)}
                    for i, v in enumerate(fold_results, start=1)
                ],
            }
            with open(
                os.path.join(args.output_dir, 'kfold_summary.json'),
                'w',
                encoding='utf-8',
            ) as fh:
                json.dump(kfold_json, fh, ensure_ascii=False, indent=2)
            print(f'✓ K 折聚合汇总已保存: {agg_path}')
            print(
                f'  best_fold={best_fold_idx}, '
                f'mean={mean_loss:.4f} ± {std_loss:.4f}'
            )
    else:
        if args.full_data:
            print('\n[2/4] 全量重训模式（--full_data）：使用全部唯一分子...')
            train_smiles = list(valid_smiles)
            val_smiles = list(valid_smiles)
            print(
                f'全量分子: train={len(train_smiles)}（val 仅作 in-sample '
                'canonical 监控，不用于模型选择）'
            )
            print('[注意] 请使用固定 epochs 并设置 --patience 0')
        else:
            print('\n[2/4] 在原始分子级别切分训练/验证集...')
            train_smiles, val_smiles = split_molecules(
                valid_smiles, val_ratio=args.val_ratio, seed=args.seed
            )
            print(f'分子级切分: train={len(train_smiles)}, val={len(val_smiles)}')
            save_split_records(train_smiles, val_smiles, args.output_dir)

        print('\n[3/4] 仅对训练集增强，验证集使用 canonical 序列...')
        train_pack, val_pack, vocab, added_tokens = prepare_fold_data(
            train_smiles,
            val_smiles,
            args,
            init_ckpt,
            random_seed=args.seed,
            vocab_src_ckpt=vocab_src_ckpt,
        )
        print(f'增强后训练序列: {len(train_pack.sequences)}')
        print(f'验证序列: {len(val_pack.sequences)} '
              f'(canonical × val_augment={args.val_augment})')
        print(f'词表大小: {len(vocab)}')

        best_val_loss, history = run_one_training(
            train_pack, val_pack, vocab, args, init_ckpt, device,
            run_seed=args.seed,
            announce_before_train='\n[4/4] 开始训练...\n',
        )
        print(f'\n最佳验证损失: {best_val_loss:.4f}')

    print('\n' + '=' * 60)
    print('训练完成！')
    print('=' * 60)


def build_train_config(args: argparse.Namespace, project_root: Path) -> dict:
    """把本次训练的配置整理成 train_config.json 的内容（键顺序与旧实现一致）。"""
    train_config = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'script': os.path.abspath(__file__),
        'project_root': str(project_root),
        'python_version': sys.version,
        'resolved_paths': {
            'data_path': args.data_path,
            'output_dir': args.output_dir,
            'init_checkpoint': args.init_checkpoint if args.init_checkpoint else None,
        },
        'model': {
            'model_type': args.model_type,
            'embedding_dim': args.embedding_dim,
            'hidden_dim': args.hidden_dim,
            'num_layers': args.num_layers,
            'num_heads': args.num_heads,
            'max_length': args.max_length,
            'dropout': args.dropout,
        },
        'training': {
            'epochs': args.epochs,
            'patience': args.patience,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate,
            'weight_decay': args.weight_decay,
            'l2_lambda': args.l2_lambda,
            'label_smoothing': args.label_smoothing,
            'eval_label_smoothing': args.eval_label_smoothing,
            'val_ratio': args.val_ratio,
            'kfold': args.kfold,
            'seed': args.seed,
            'deterministic': args.deterministic,
            'device': args.device,
            'num_workers': args.num_workers,
            'grad_accum_steps': args.grad_accum_steps,
        },
        'augmentation': {
            'augment': args.augment,
            'val_augment': args.val_augment,
            'use_group_tokens': args.use_group_tokens,
            'dynamic_augment': args.dynamic_augment,
            'augment_min': args.augment_min,
            'augment_max': args.augment_max,
            'diversity_sample_size': args.diversity_sample_size,
        },
        'freezing': {
            'freeze_backbone_epochs': args.freeze_backbone_epochs,
            'freeze_embeddings': args.freeze_embeddings,
            'frozen_phase_lr_scale': args.frozen_phase_lr_scale,
            'unfreeze_transition_epochs': args.unfreeze_transition_epochs,
            'unfreeze_transition_lr_scale': args.unfreeze_transition_lr_scale,
            'unfreeze_exp_avg_sq_init': args.unfreeze_exp_avg_sq_init,
        },
        'features': {
            'training_stage': args.training_stage,
            'reuse_vocab_from_checkpoint': args.reuse_vocab_from_checkpoint,
            'vocab_from_checkpoint': args.vocab_from_checkpoint or None,
            'disable_vocab_expansion': args.disable_vocab_expansion,
            'track_train_eval_loss': args.track_train_eval_loss,
            'full_data': bool(getattr(args, 'full_data', False)),
        },
    }
    return train_config


if __name__ == '__main__':
    main()
