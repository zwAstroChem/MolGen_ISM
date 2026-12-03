from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_HERE = _Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in (str(_HERE), str(_SRC / 'train'), str(_SRC / 'preprocessing'),
            str(_SRC / 'postprocessing')):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
del _Path, _sys, _HERE, _SRC, _p


from collections import Counter
from typing import Dict, List, Optional, Tuple, Union

import selfies as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from structure_tokens import CONTEXT_TOKEN, strip_control_tokens, tokenize_mixed_sequence


class SELFIESTokenizer:
    """SELFIES 分词器。"""

    def __init__(self, vocab: Dict[str, int]):
        self.vocab = vocab
        self.idx2token = {idx: token for token, idx in vocab.items()}

    def encode(self, selfies_str: str) -> List[int]:
        tokens = tokenize_mixed_sequence(selfies_str)
        if not tokens:
            tokens = list(sf.split_selfies(selfies_str))
        return [self.vocab.get(token, self.vocab.get('<PAD>')) for token in tokens]

    def decode(self, indices: List[int]) -> str:
        tokens = [self.idx2token.get(idx, '<PAD>') for idx in indices]
        tokens = [t for t in tokens if t not in ['<PAD>', '<START>', '<END>']]
        tokens = strip_control_tokens(tokens)
        return ''.join(tokens)

    def __len__(self) -> int:
        return len(self.vocab)


class LSTMGenerator(nn.Module):
    """基于 LSTM 的分子生成器。"""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.5,
        pad_idx: Optional[int] = None,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        if pad_idx is None:
            pad_idx = max(0, vocab_size - 3)

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        embedded = self.dropout(self.embedding(x))

        if lengths is not None:
            packed = pack_padded_sequence(
                embedded,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            lstm_out, _ = self.lstm(packed)
            lstm_out, _ = pad_packed_sequence(
                lstm_out,
                batch_first=True,
                total_length=x.size(1),
            )
        else:
            lstm_out, _ = self.lstm(embedded)

        lstm_out = self.layer_norm(lstm_out)
        lstm_out = self.dropout(lstm_out)
        return self.fc(lstm_out)


class TransformerGenerator(nn.Module):
    """基于 TransformerEncoder 的自回归分子生成器。"""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        hidden_dim: int = 128,
        dropout: float = 0.5,
        max_seq_len: int = 200,
        pad_idx: Optional[int] = None,
        use_causal_mask: bool = True,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.use_causal_mask = use_causal_mask

        if pad_idx is None:
            pad_idx = max(0, vocab_size - 3)
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        pos_encoding = self._create_positional_encoding(max_seq_len, embedding_dim)
        self.register_buffer('pos_encoding', pos_encoding, persistent=False)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embedding_dim, vocab_size)

    @staticmethod
    def _create_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        i = torch.arange(0, d_model, 2, dtype=torch.float32)

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos / (10000 ** (i / d_model)))
        pe[:, 1::2] = torch.cos(pos / (10000 ** ((i + 1) / d_model)))
        return pe.unsqueeze(0)

    @staticmethod
    def _generate_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        causal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = x.size(1)

        embedded = self.embedding(x)
        embedded = embedded + self.pos_encoding[:, :seq_len, :].to(x.device)
        embedded = self.dropout(embedded)

        if causal_mask is None and self.use_causal_mask:
            causal_mask = self._generate_causal_mask(seq_len, x.device)

        output = self.transformer(
            embedded,
            mask=causal_mask,
            src_key_padding_mask=src_key_padding_mask,
        )
        return self.fc(output)


class MoleculeGenerator:
    """推理阶段分子生成器。"""

    def __init__(self, model: nn.Module, tokenizer: SELFIESTokenizer, device: str = 'cpu'):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()

    def _guided_logits(
        self,
        logits: torch.Tensor,
        current_tokens: List[int],
        step: int,
        max_length: int,
        guidance_config: Optional[Dict],
    ) -> torch.Tensor:
        if not guidance_config or not guidance_config.get('enabled', False):
            return logits

        base_weight = float(guidance_config.get('weight', 0.0))
        min_weight = float(guidance_config.get('min_weight', 0.0))
        if base_weight <= 0.0:
            return logits

        ratio = min(1.0, float(step) / max(1, max_length - 1))
        step_weight = base_weight - (base_weight - min_weight) * ratio
        if step_weight <= 0.0:
            return logits

        current_token_names = [self.tokenizer.idx2token.get(i, '<PAD>') for i in current_tokens]
        has_context_token = CONTEXT_TOKEN in current_token_names

        boost_tokens: List[str] = []
        if not has_context_token:
            boost_tokens.extend(guidance_config.get('group_tokens', []))
        else:
            boost_tokens.extend(guidance_config.get('stable_selfies_tokens', []))

        if guidance_config.get('contextual', True) and current_token_names:
            last_name = current_token_names[-1]
            context_rules = guidance_config.get('context_rules', {})
            boost_tokens.extend(context_rules.get(last_name, []))

        for token_name in boost_tokens:
            idx = self.tokenizer.vocab.get(token_name)
            if idx is not None:
                logits[idx] = logits[idx] + step_weight

        return logits

    @staticmethod
    def _apply_sampling_filter(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
        filtered = logits.clone()

        if top_k > 0:
            top_k = min(int(top_k), filtered.size(-1))
            values, _ = torch.topk(filtered, top_k)
            min_topk = values[-1]
            filtered[filtered < min_topk] = float('-inf')

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
            sorted_indices_to_remove[0] = False
            remove_indices = sorted_indices[sorted_indices_to_remove]
            filtered[remove_indices] = float('-inf')

        return filtered

    @staticmethod
    def _apply_repetition_penalty(
        logits: torch.Tensor,
        current_tokens: List[int],
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        if repetition_penalty <= 1.0 or len(current_tokens) <= 1:
            return logits

        adjusted = logits.clone()
        seen = set(current_tokens[1:])
        for token_id in seen:
            if adjusted[token_id] > 0:
                adjusted[token_id] = adjusted[token_id] / repetition_penalty
            else:
                adjusted[token_id] = adjusted[token_id] * repetition_penalty
        return adjusted

    @staticmethod
    def _apply_frequency_penalty(
        logits: torch.Tensor,
        current_tokens: List[int],
        frequency_penalty: float = 0.0,
    ) -> torch.Tensor:
        if frequency_penalty <= 0.0 or len(current_tokens) <= 1:
            return logits

        adjusted = logits.clone()
        counts = Counter(current_tokens[1:])
        for token_id, cnt in counts.items():
            adjusted[token_id] = adjusted[token_id] - frequency_penalty * float(cnt)
        return adjusted

    @staticmethod
    def _apply_no_repeat_ngram(
        logits: torch.Tensor,
        current_tokens: List[int],
        no_repeat_ngram_size: int = 0,
    ) -> torch.Tensor:
        if no_repeat_ngram_size <= 1:
            return logits

        seq = current_tokens[1:]
        n = no_repeat_ngram_size
        if len(seq) < n - 1:
            return logits

        prefix = tuple(seq[-(n - 1):])
        banned = set()
        for i in range(len(seq) - (n - 1)):
            if tuple(seq[i:i + n - 1]) == prefix:
                banned.add(seq[i + n - 1])

        if not banned:
            return logits

        adjusted = logits.clone()
        for token_id in banned:
            adjusted[token_id] = float('-inf')
        return adjusted

    def generate_parallel_fast(
        self,
        max_length: int = 150,
        temperature: float = 1.0,
        num_molecules: int = 1,
        parallel_batch: int = 128,
        guidance_config: Optional[Dict] = None,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        no_repeat_ngram_size: int = 0,
        return_nll: bool = True,
        return_token_probs: bool = False,
        use_amp: bool = False,
    ) -> List:
        """向量化采样：逐步对整批做张量运算，去掉逐行 Python 循环与 GPU 同步。

        与 generate_parallel 的【逐序列采样分布完全一致】：
        温度缩放、重复惩罚（>0 除 / <0 乘）、频率惩罚、no-repeat n-gram、
        top-k（保留并列）、top-p（排序后右移一位）语义逐条对齐；NLL 同样取自
        未加惩罚的原始分布 softmax。

        唯一区别是随机数的消耗方式：这里是每步一次整批 multinomial，
        逐行版是每步逐行调用。因此同一 seed 下两者都可复现，但【具体生成的分子不同】，
        属于同一分布的两次独立采样，不能逐分子对比。

        引导（guidance_config.weight > 0）是逐行实现，启用时自动回退到 generate_parallel。
        """
        if guidance_config and float(guidance_config.get('weight', 0.0)) > 0:
            return self.generate_parallel(
                max_length=max_length, temperature=temperature,
                num_molecules=num_molecules, parallel_batch=parallel_batch,
                guidance_config=guidance_config, top_k=top_k, top_p=top_p,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                return_nll=return_nll, return_token_probs=return_token_probs,
                use_amp=use_amp,
            )
        if num_molecules <= 0:
            return []

        device = self.device
        vocab = self.tokenizer.vocab
        start_id = vocab['<START>']
        end_id = vocab['<END>']
        pad_id = vocab['<PAD>']
        vocab_size = len(vocab)
        ng = int(no_repeat_ngram_size)
        neg_inf = float('-inf')

        batch = min(int(parallel_batch), int(num_molecules))
        toks = torch.full((batch, max_length + 1), pad_id, dtype=torch.long, device=device)
        toks[:, 0] = start_id
        lens = torch.ones(batch, dtype=torch.long, device=device)
        seq_lp = torch.zeros(batch, dtype=torch.float32, device=device)
        steps = torch.zeros(batch, dtype=torch.long, device=device)
        tok_probs: List[List[float]] = [[] for _ in range(batch)]
        active = torch.arange(batch, device=device)
        finished: List[Tuple[str, float, List[float]]] = []
        started = batch
        amp_enabled = bool(use_amp) and device.type == 'cuda'

        for _ in range(int(max_length)):
            if active.numel() == 0:
                break
            cur_len = int(lens[active].max().item())
            x = toks.index_select(0, active)[:, :cur_len]
            lengths_t = lens.index_select(0, active)

            if amp_enabled:
                with torch.cuda.amp.autocast():
                    out = self._forward_for_generation(x, lengths=lengths_t)
            else:
                out = self._forward_for_generation(x, lengths=lengths_t)

            n = x.size(0)
            rows = torch.arange(n, device=device)
            raw_logits = out[rows, lengths_t - 1, :]
            raw_probs = torch.softmax(raw_logits, dim=-1)
            logits = raw_logits / temperature

            # ---- 重复/频率惩罚：用 (n, V) 计数矩阵一次算完 ----
            pos = torch.arange(cur_len, device=device)[None, :]
            valid = pos < lengths_t[:, None]
            idx = x.masked_fill(~valid, pad_id)
            counts = torch.zeros((n, vocab_size), dtype=logits.dtype, device=device)
            counts.scatter_add_(1, idx, valid.to(logits.dtype))
            counts[:, pad_id] = 0.0
            counts[:, start_id] = 0.0
            if repetition_penalty > 1.0:
                seen = counts > 0
                positive = logits > 0
                logits = torch.where(seen & positive, logits / repetition_penalty, logits)
                logits = torch.where(seen & (~positive), logits * repetition_penalty, logits)
            if frequency_penalty > 0.0:
                logits = logits - frequency_penalty * counts

            # ---- no-repeat n-gram（只看生成出来的 token，不含 <START>）----
            seq_len = cur_len - 1
            if ng > 1 and seq_len >= ng - 1:
                seq = x[:, 1:cur_len]
                if seq_len >= ng:
                    m = seq_len - ng + 1
                    prefix = seq[:, seq_len - (ng - 1):]
                    mm = torch.ones((n, m), dtype=torch.bool, device=device)
                    for j in range(ng - 1):
                        mm &= (seq[:, j:j + m] == prefix[:, j:j + 1])
                    if bool(mm.any()):
                        nxt = seq[:, ng - 1:]
                        banf = torch.zeros((n, vocab_size), dtype=logits.dtype, device=device)
                        banf.scatter_add_(1, nxt, mm.to(logits.dtype))
                        logits = logits.masked_fill(banf > 0, neg_inf)

            # ---- top-k：保留 >= 第 k 大者（并列保留）----
            if top_k and int(top_k) > 0:
                k = min(int(top_k), vocab_size)
                kth = torch.topk(logits, k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, neg_inf)

            # ---- top-p：排序 -> softmax -> cumsum -> 右移一位 ----
            if 0.0 < float(top_p) < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                sorted_probs = torch.softmax(sorted_logits, dim=-1)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative > float(top_p)
                remove = torch.roll(remove, shifts=1, dims=-1)
                remove[:, 0] = False
                sorted_logits = sorted_logits.masked_fill(remove, neg_inf)
                logits = torch.empty_like(sorted_logits).scatter_(1, sorted_idx, sorted_logits)

            # ---- 采样：<PAD> 不作为结束符，抽到就重抽 ----
            probs = torch.softmax(logits, dim=-1)
            bad = (~torch.isfinite(probs)).any(dim=-1) | (probs.sum(dim=-1) <= 0)
            if bool(bad.any()):
                probs[bad] = 1.0 / vocab_size
            next_tok = torch.multinomial(probs, 1).squeeze(1)
            is_pad = next_tok == pad_id
            if bool(is_pad.any()):
                logits[is_pad, pad_id] = neg_inf
                probs2 = torch.softmax(logits[is_pad], dim=-1)
                next_tok[is_pad] = torch.multinomial(probs2, 1).squeeze(1)

            # ---- NLL：来自未加惩罚的原始分布 ----
            step_lp = torch.log(raw_probs.gather(1, next_tok.unsqueeze(1)).squeeze(1) + 1e-10)
            seq_lp[active] = seq_lp[active] + step_lp
            steps[active] = steps[active] + 1
            if return_token_probs:
                lp_list = step_lp.tolist()
                for j, arow in enumerate(active.tolist()):
                    tok_probs[arow].append(lp_list[j])

            toks[active, lengths_t] = next_tok
            lens[active] = lengths_t + 1

            # ---- <END>：收尾并补位 ----
            is_end = next_tok == end_id
            if bool(is_end.any()):
                done_rows = active[is_end].tolist()
                for arow in done_rows:
                    l = int(lens[arow].item())
                    text = self.tokenizer.decode(toks[arow, 1:l].tolist())
                    st = int(steps[arow].item())
                    avg_nll = -(float(seq_lp[arow].item()) / st) if st > 0 else 0.0
                    finished.append((text, avg_nll,
                                     list(tok_probs[arow]) if return_token_probs else []))
                rest = active[~is_end]
                refill = []
                for arow in done_rows:
                    if started < int(num_molecules):
                        toks[arow, 0] = start_id
                        toks[arow, 1:] = pad_id
                        lens[arow] = 1
                        seq_lp[arow] = 0.0
                        steps[arow] = 0
                        tok_probs[arow] = []
                        started += 1
                        refill.append(arow)
                active = (torch.cat([rest, torch.tensor(refill, dtype=torch.long, device=device)])
                          if refill else rest)

        # 达到 max_length 仍未结束的序列：与逐行版行为一致，照原样输出（截断）
        for arow in active.tolist():
            l = int(lens[arow].item())
            text = self.tokenizer.decode(toks[arow, 1:l].tolist())
            st = int(steps[arow].item())
            avg_nll = -(float(seq_lp[arow].item()) / st) if st > 0 else 0.0
            finished.append((text, avg_nll, list(tok_probs[arow]) if return_token_probs else []))

        if return_nll:
            if return_token_probs:
                return [(s, nll, probs) for s, nll, probs in finished]
            return [(s, nll) for s, nll, _ in finished]
        return [s for s, _, _ in finished]

    def _forward_for_generation(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """统一的前向接口，支持单条和批量序列。
        
        Args:
            x: [batch_size, seq_len] token indices
            lengths: [batch_size] 每条序列的实际长度（不含 padding），LSTM 必需
        """
        if isinstance(self.model, TransformerGenerator):
            pad_mask = (x == self.tokenizer.vocab['<PAD>'])
            return self.model(x, src_key_padding_mask=pad_mask)
        if lengths is None:
            lengths = torch.full((x.size(0),), x.size(1), dtype=torch.long, device=x.device)
        return self.model(x, lengths)

    def generate(
        self,
        max_length: int = 100,
        temperature: float = 1.0,
        num_molecules: int = 10,
        guidance_config: Optional[Dict] = None,
        return_raw_sequence: bool = False,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        no_repeat_ngram_size: int = 0,
        return_nll: bool = True,
        return_token_probs: bool = False,
    ) -> List[Union[str, Tuple[str, float], Tuple[str, float, List[float]]]]:
        """[兼容旧接口] 逐分子生成，适合小批量调试。大批量请用 generate_parallel。"""
        generated_results = []

        with torch.inference_mode():
            for _ in range(num_molecules):
                start_token = self.tokenizer.vocab['<START>']
                current_tokens = [start_token]
                
                sequence_log_prob = 0.0
                step_count = 0
                token_log_probs: List[float] = []

                for step in range(max_length):
                    x = torch.tensor([current_tokens], dtype=torch.long, device=self.device)
                    output = self._forward_for_generation(x)
                    
                    raw_logits = output[0, -1, :]
                    raw_probs = torch.softmax(raw_logits, dim=-1)

                    last_logits = raw_logits / temperature
                    last_logits = self._guided_logits(
                        last_logits, current_tokens=current_tokens,
                        step=step, max_length=max_length, guidance_config=guidance_config,
                    )
                    last_logits = self._apply_repetition_penalty(
                        last_logits, current_tokens=current_tokens,
                        repetition_penalty=repetition_penalty,
                    )
                    last_logits = self._apply_frequency_penalty(
                        last_logits, current_tokens=current_tokens,
                        frequency_penalty=frequency_penalty,
                    )
                    last_logits = self._apply_no_repeat_ngram(
                        last_logits, current_tokens=current_tokens,
                        no_repeat_ngram_size=no_repeat_ngram_size,
                    )
                    last_logits = self._apply_sampling_filter(
                        last_logits, top_k=top_k, top_p=top_p,
                    )

                    sampling_probs = torch.softmax(last_logits, dim=-1)
                    next_token = torch.multinomial(sampling_probs, 1).item()

                    if next_token == self.tokenizer.vocab['<PAD>']:
                        last_logits[self.tokenizer.vocab['<PAD>']] = float('-inf')
                        sampling_probs = torch.softmax(last_logits, dim=-1)
                        next_token = torch.multinomial(sampling_probs, 1).item()
                    if next_token == self.tokenizer.vocab['<END>']:
                        break
                        
                    step_log_prob = torch.log(raw_probs[next_token] + 1e-10).item()
                    sequence_log_prob += step_log_prob
                    step_count += 1
                    if return_token_probs:
                        token_log_probs.append(step_log_prob)

                    current_tokens.append(next_token)

                if return_raw_sequence:
                    raw_tokens = [self.tokenizer.idx2token.get(i, '<PAD>') for i in current_tokens[1:]]
                    selfies_str = ''.join([t for t in raw_tokens if t not in ['<PAD>', '<END>']])
                else:
                    selfies_str = self.tokenizer.decode(current_tokens[1:])
                
                if return_nll:
                    avg_nll = -(sequence_log_prob / step_count) if step_count > 0 else 0.0
                    if return_token_probs:
                        generated_results.append((selfies_str, avg_nll, token_log_probs))
                    else:
                        generated_results.append((selfies_str, avg_nll))
                else:
                    generated_results.append(selfies_str)

        return generated_results

    def generate_parallel(
        self,
        max_length: int = 100,
        temperature: float = 1.0,
        num_molecules: int = 10,
        parallel_batch: int = 64,
        guidance_config: Optional[Dict] = None,
        return_raw_sequence: bool = False,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        no_repeat_ngram_size: int = 0,
        return_nll: bool = True,
        return_token_probs: bool = False,
        use_amp: bool = False,
    ) -> List[Union[str, Tuple[str, float], Tuple[str, float, List[float]]]]:
        """并行批量分子生成 —— 大幅提升 GPU 利用率。
        
        核心思想：维护一个活跃批次（最多 parallel_batch 条序列），
        每一步对所有活跃序列做一次批量前向传播，然后逐序列采样。
        当分子生成完毕（遇到 <END>），从结果队列中取新分子补位。
        
        Args:
            parallel_batch: 真正的并行批次大小，越大 GPU 利用率越高（受显存限制）
            use_amp: 是否启用自动混合精度（仅在 CUDA 上有效）
        """
        if num_molecules <= 0:
            return []

        start_id = self.tokenizer.vocab['<START>']
        end_id = self.tokenizer.vocab['<END>']
        pad_id = self.tokenizer.vocab['<PAD>']
        effective_batch = min(parallel_batch, num_molecules)
        
        finished: List[Tuple[str, float, List[float]]] = []
        molecules_started = 0
        
        active_tokens: List[List[int]] = []
        active_seq_lp: List[float] = []
        active_steps: List[int] = []
        active_tok_probs: List[List[float]] = []
        
        for _ in range(effective_batch):
            active_tokens.append([start_id])
            active_seq_lp.append(0.0)
            active_steps.append(0)
            active_tok_probs.append([])
        molecules_started = effective_batch
        
        amp_enabled = use_amp and (self.device.type == 'cuda')
        
        with torch.inference_mode():
            for step in range(max_length):
                num_active = len(active_tokens)
                if num_active == 0:
                    break
                
                seq_lens = [len(tokens) for tokens in active_tokens]
                max_len = max(seq_lens)
                x = torch.full((num_active, max_len), pad_id, dtype=torch.long, device=self.device)
                for i, tokens in enumerate(active_tokens):
                    x[i, :len(tokens)] = torch.tensor(tokens, dtype=torch.long, device=self.device)
                
                if amp_enabled:
                    with torch.cuda.amp.autocast():
                        lengths_tensor = torch.tensor(seq_lens, dtype=torch.long, device=self.device)
                        output = self._forward_for_generation(x, lengths=lengths_tensor)
                else:
                    lengths_tensor = torch.tensor(seq_lens, dtype=torch.long, device=self.device)
                    output = self._forward_for_generation(x, lengths=lengths_tensor)
                
                last_indices = torch.tensor([l - 1 for l in seq_lens], dtype=torch.long, device=self.device)
                raw_logits = output[torch.arange(num_active, device=self.device), last_indices, :]
                raw_probs = torch.softmax(raw_logits, dim=-1)
                
                new_active_tokens = []
                new_active_seq_lp = []
                new_active_steps = []
                new_active_tok_probs = []
                
                for i in range(num_active):
                    logits_i = raw_logits[i] / temperature
                    current_tokens = active_tokens[i]
                    
                    logits_i = self._guided_logits(
                        logits_i, current_tokens=current_tokens,
                        step=active_steps[i], max_length=max_length,
                        guidance_config=guidance_config,
                    )
                    logits_i = self._apply_repetition_penalty(
                        logits_i, current_tokens=current_tokens,
                        repetition_penalty=repetition_penalty,
                    )
                    logits_i = self._apply_frequency_penalty(
                        logits_i, current_tokens=current_tokens,
                        frequency_penalty=frequency_penalty,
                    )
                    logits_i = self._apply_no_repeat_ngram(
                        logits_i, current_tokens=current_tokens,
                        no_repeat_ngram_size=no_repeat_ngram_size,
                    )
                    logits_i = self._apply_sampling_filter(
                        logits_i, top_k=top_k, top_p=top_p,
                    )
                    
                    sampling_probs = torch.softmax(logits_i, dim=-1)
                    next_token = torch.multinomial(sampling_probs, 1).item()
                    
                    if next_token == pad_id:
                        logits_i[pad_id] = float('-inf')
                        sampling_probs = torch.softmax(logits_i, dim=-1)
                        next_token = torch.multinomial(sampling_probs, 1).item()
                    if next_token == end_id:
                        if return_nll:
                            avg_nll = -(active_seq_lp[i] / active_steps[i]) if active_steps[i] > 0 else 0.0
                            finished.append((
                                self.tokenizer.decode(current_tokens[1:]),
                                avg_nll,
                                active_tok_probs[i] if return_token_probs else [],
                            ))
                        else:
                            finished.append((
                                self.tokenizer.decode(current_tokens[1:]),
                                0.0, [],
                            ))
                        
                        if molecules_started < num_molecules:
                            new_active_tokens.append([start_id])
                            new_active_seq_lp.append(0.0)
                            new_active_steps.append(0)
                            new_active_tok_probs.append([])
                            molecules_started += 1
                    else:
                        step_lp = torch.log(raw_probs[i, next_token] + 1e-10).item()
                        current_tokens.append(next_token)
                        new_active_tokens.append(current_tokens)
                        new_active_seq_lp.append(active_seq_lp[i] + step_lp)
                        new_active_steps.append(active_steps[i] + 1)
                        if return_token_probs:
                            active_tok_probs[i].append(step_lp)
                            new_active_tok_probs.append(active_tok_probs[i])
                        else:
                            new_active_tok_probs.append([])
                
                active_tokens = new_active_tokens
                active_seq_lp = new_active_seq_lp
                active_steps = new_active_steps
                active_tok_probs = new_active_tok_probs
                
                if molecules_started >= num_molecules and len(active_tokens) == 0:
                    break
        
        for i in range(len(active_tokens)):
            if return_nll:
                avg_nll = -(active_seq_lp[i] / max(1, active_steps[i]))
                finished.append((
                    self.tokenizer.decode(active_tokens[i][1:]),
                    avg_nll,
                    active_tok_probs[i] if return_token_probs else [],
                ))
            else:
                finished.append((self.tokenizer.decode(active_tokens[i][1:]), 0.0, []))
        
        if return_nll:
            if return_token_probs:
                return [(s, nll, probs) for s, nll, probs in finished]
            else:
                return [(s, nll) for s, nll, _ in finished]
        else:
            return [s for s, _, _ in finished]
