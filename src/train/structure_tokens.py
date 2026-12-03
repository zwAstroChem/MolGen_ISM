from dataclasses import dataclass
from typing import Dict, List, Sequence

from rdkit import Chem

GROUP_PREFIX = "[FG_"
CONTEXT_TOKEN = "[CTX]"


@dataclass(frozen=True)
class GroupPattern:
    """功能基团匹配规则。"""

    token: str
    smarts: str
    priority: int = 100


DEFAULT_GROUP_PATTERNS: List[GroupPattern] = [
    GroupPattern(token="[FG_CYANO]", smarts="[CX2]#[NX1]", priority=1),
    GroupPattern(token="[FG_TERMINAL_ALKYNE]", smarts="[CX2]#[CH1]", priority=2),
    GroupPattern(token="[FG_ALKYNE_LINK]", smarts="[CX2]#[CX2]", priority=3),
    GroupPattern(token="[FG_CARBONYL]", smarts="[CX3]=[OX1]", priority=4),
    GroupPattern(token="[FG_C_N_SINGLE]", smarts="[CX4]-[NX3]", priority=5),
    GroupPattern(token="[FG_C_N_DOUBLE]", smarts="[CX3]=[NX2]", priority=6),
    GroupPattern(token="[FG_S_LINK]", smarts="[#6]-[SX2]-[#6]", priority=7),
    GroupPattern(token="[FG_C_S_LINK]", smarts="[#6]-[SX2]", priority=8),
    GroupPattern(token="[FG_SI_C_LINK]", smarts="[Si]-[#6]", priority=9),
]


def tokenize_mixed_sequence(sequence: str) -> List[str]:
    """
    将序列切分为方括号token列表。

    兼容：
    - 标准SELFIES: [C][=C][N]
    - 混合序列: [FG_CYANO][CTX][C][=C][N]
    """
    tokens: List[str] = []
    i = 0
    n = len(sequence)

    while i < n:
        if sequence[i] != "[":
            i += 1
            continue
        j = sequence.find("]", i + 1)
        if j == -1:
            break
        tokens.append(sequence[i:j + 1])
        i = j + 1

    return tokens


def is_group_token(token: str) -> bool:
    """是否为功能基团token。"""
    return token.startswith(GROUP_PREFIX)


def strip_control_tokens(tokens: Sequence[str]) -> List[str]:
    """移除功能基团和上下文控制token，保留可解码SELFIES token。"""
    return [t for t in tokens if t != CONTEXT_TOKEN and not is_group_token(t)]


def detect_group_tokens(mol: Chem.Mol,
                        group_patterns: Sequence[GroupPattern] = DEFAULT_GROUP_PATTERNS) -> List[str]:
    """
    基于SMARTS识别功能基团token（按priority排序，去重后返回）。
    """
    matched: List[tuple] = []

    for pattern in group_patterns:
        query = Chem.MolFromSmarts(pattern.smarts)
        if query is None:
            continue
        if mol.HasSubstructMatch(query):
            matched.append((pattern.priority, pattern.token))

    matched.sort(key=lambda x: x[0])

    ordered_tokens: List[str] = []
    seen = set()
    for _, token in matched:
        if token not in seen:
            seen.add(token)
            ordered_tokens.append(token)

    return ordered_tokens


def build_group_conditioned_sequence(selfies_str: str,
                                     group_tokens: Sequence[str],
                                     always_add_context: bool = True) -> str:
    """
    构造条件序列：group前缀 + [CTX] + SELFIES。

    若group为空且always_add_context=False，返回原SELFIES。
    """
    if not group_tokens and not always_add_context:
        return selfies_str

    prefix = "".join(group_tokens)
    if prefix:
        return f"{prefix}{CONTEXT_TOKEN}{selfies_str}"
    return f"{CONTEXT_TOKEN}{selfies_str}"


def default_group_tokens() -> List[str]:
    """返回默认功能基团token列表。"""
    return [p.token for p in sorted(DEFAULT_GROUP_PATTERNS, key=lambda x: x.priority)]


def summarize_group_hits(group_hit_counter: Dict[str, int]) -> str:
    """格式化输出功能基团命中统计。"""
    if not group_hit_counter:
        return "未检测到功能基团命中"

    items = sorted(group_hit_counter.items(), key=lambda x: (-x[1], x[0]))
    lines = ["功能基团命中统计:"]
    for token, count in items:
        lines.append(f"  {token}: {count}")
    return "\n".join(lines)
