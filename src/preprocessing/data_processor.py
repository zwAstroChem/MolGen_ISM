from pathlib import Path as _Path
import sys as _sys
_HERE = _Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in (str(_HERE), str(_SRC / 'train'), str(_SRC / 'preprocessing'),
            str(_SRC / 'postprocessing')):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
del _Path, _sys, _HERE, _SRC, _p


import os
from typing import List, Tuple, Dict, Any, Optional
from pathlib import Path
import pandas as pd
import numpy as np
from collections import Counter

from structure_tokens import (
    DEFAULT_GROUP_PATTERNS,
    build_group_conditioned_sequence,
    detect_group_tokens,
    summarize_group_hits,
    tokenize_mixed_sequence,
)

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen
    import selfies as sf
except ImportError:
    raise ImportError("请安装必要的依赖: pip install rdkit selfies pandas numpy")


class MoleculeDataProcessor:
    """分子数据处理器"""
    
    def __init__(self, data_path: str):
        """
        初始化数据处理器
        
        Args:
            data_path: SMILES文件路径或包含SMILES文件的目录
        """
        self.data_path = data_path
        self.valid_smiles = []
        self.selfies_list = []
        self.mols = []
        self.descriptors = []
        self.augmentation_audit = []
        self.group_hit_counter = Counter()
        
    def load_smiles(self) -> List[str]:
        """
        从文本/CSV文件或目录加载SMILES字符串。
        若 data_path 为目录，则递归加载其中所有文本/CSV文件。
        
        Returns:
            SMILES列表（已去重）
        """
        data_path = Path(self.data_path)
        
        if data_path.is_dir():
            smiles_list = self._load_smiles_from_dir(data_path)
        else:
            smiles_list = self._load_smiles_from_file(data_path)
        
        seen = set()
        unique_smiles = []
        for smi in smiles_list:
            if smi not in seen:
                seen.add(smi)
                unique_smiles.append(smi)
        
        if len(unique_smiles) < len(smiles_list):
            print(f"✓ 去重后: {len(unique_smiles)} 个SMILES（移除了 {len(smiles_list) - len(unique_smiles)} 个重复）")
        else:
            print(f"✓ 加载了 {len(unique_smiles)} 个SMILES")
        return unique_smiles
    
    def _load_smiles_from_file(self, file_path: Path) -> List[str]:
        """从单个文件加载SMILES（支持 txt/csv/tsv）。"""
        suffix = file_path.suffix.lower()
        if suffix == '.txt':
            try:
                tabular_smiles = self._load_smiles_from_tabular_file(
                    file_path, allow_first_column_fallback=False)
                if tabular_smiles:
                    return tabular_smiles
            except Exception:
                pass
            return self._load_smiles_from_text_file(file_path)

        if suffix in {'.csv', '.tsv'}:
            return self._load_smiles_from_tabular_file(file_path)

        try:
            tabular_smiles = self._load_smiles_from_tabular_file(file_path, allow_first_column_fallback=False)
            if tabular_smiles:
                return tabular_smiles
        except Exception:
            pass

        return self._load_smiles_from_text_file(file_path)

    def _load_smiles_from_text_file(self, file_path: Path) -> List[str]:
        """从纯文本文件加载SMILES，自动跳过注释行和常见列标题。"""
        header_keywords = {'smiles', 'molecule', 'mol', 'structure', 'name', 'id'}
        smiles_list = []
        with open(file_path, 'r') as f:
            for line in f:
                smi = line.strip()
                if smi and not smi.startswith('#') and smi.lower() not in header_keywords:
                    smiles_list.append(smi)
        return smiles_list

    def _load_smiles_from_tabular_file(self, file_path: Path, allow_first_column_fallback: bool = True) -> List[str]:
        """从 CSV/TSV 或类似分隔文件加载 SMILES 列。"""
        df = pd.read_csv(file_path, sep=None, engine='python')
        if df.empty:
            return []

        column_map = {str(col).strip().lower(): col for col in df.columns}
        smiles_col = None
        for candidate in ('smiles', 'canonical_smiles', 'isosmiles'):
            if candidate in column_map:
                smiles_col = column_map[candidate]
                break

        if smiles_col is None and allow_first_column_fallback and len(df.columns) >= 1:
            smiles_col = df.columns[0]

        if smiles_col is None:
            return []

        smiles_series = df[smiles_col].fillna('').astype(str).str.strip()
        return [s for s in smiles_series.tolist() if s]
    
    def _load_smiles_from_dir(self, dir_path: Path) -> List[str]:
        """从目录中所有常见文件加载SMILES。"""
        smiles_list = []
        candidate_files = []
        for ext in ('*.txt', '*.csv', '*.tsv'):
            candidate_files.extend(sorted(dir_path.glob(ext)))
        seen_files = set(candidate_files)

        for p in sorted(dir_path.iterdir()):
            if p.is_file() and p not in seen_files:
                candidate_files.append(p)
        
        for txt_file in candidate_files:
            file_smiles = self._load_smiles_from_file(txt_file)
            smiles_list.extend(file_smiles)
            print(f"  ↳ {txt_file.name}: {len(file_smiles)} 个SMILES")
        
        print(f"✓ 从 {len(candidate_files)} 个文件共加载 {len(smiles_list)} 个SMILES")
        return smiles_list
    
    def validate_smiles(self, smiles_list: List[str]) -> List[str]:
        """
        验证SMILES有效性
        
        Args:
            smiles_list: SMILES列表
            
        Returns:
            有效的SMILES列表
        """
        valid_smiles = []
        invalid_count = 0
        
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                valid_smiles.append(smi)
                self.mols.append(mol)
            else:
                invalid_count += 1
                print(f"⚠ 无效SMILES: {smi}")
        
        print(f"✓ 有效SMILES: {len(valid_smiles)}/{len(smiles_list)} ({invalid_count}个无效)")
        self.valid_smiles = valid_smiles
        return valid_smiles
    
    def smiles_to_selfies(self) -> List[str]:
        """
        将SMILES转换为SELFIES
        
        Returns:
            SELFIES列表
        """
        selfies_list = []
        
        for i, smi in enumerate(self.valid_smiles):
            try:
                mol = Chem.MolFromSmiles(smi)
                canonical_smi = Chem.MolToSmiles(mol)
                
                selfies_str = sf.encoder(canonical_smi)
                selfies_list.append(selfies_str)
                
            except Exception as e:
                print(f"⚠ 转换失败 {smi}: {e}")
                continue
        
        print(f"✓ 成功转换 {len(selfies_list)} 个分子到SELFIES")
        self.selfies_list = selfies_list
        return selfies_list
    
    def _estimate_smiles_diversity(self, mol, sample_size: int = 32) -> float:
        """估计单个分子的字符串多样性（随机SMILES唯一率）。"""
        if sample_size <= 1:
            return 1.0

        samples = []
        for _ in range(sample_size):
            try:
                samples.append(Chem.MolToSmiles(mol, canonical=False, doRandom=True))
            except Exception:
                continue

        if not samples:
            return 1.0
        return len(set(samples)) / max(1, len(samples))

    @staticmethod
    def _make_augmented_smiles(
        mol,
        rng: Optional[np.random.RandomState] = None,
        rooted_atom: Optional[int] = None,
    ) -> str:
        """生成增强 SMILES。

        - 未提供 rng：使用 RDKit 默认随机路径（doRandom=True）。
        - 提供 rng：使用确定性 rootedAtAtom 路径，同一 seed 下可复现。
        """
        if rng is None:
            return Chem.MolToSmiles(mol, canonical=False, doRandom=True)

        if rooted_atom is None:
            rooted_atom = 0
        return Chem.MolToSmiles(mol, canonical=False, doRandom=False, rootedAtAtom=int(rooted_atom))

    @staticmethod
    def _build_root_schedule(mol, sample_size: int, rng: Optional[np.random.RandomState]) -> List[int]:
        atom_count = max(1, int(mol.GetNumAtoms()))
        if rng is None:
            return [0] * max(1, sample_size)

        roots = [int(i) for i in rng.permutation(atom_count).tolist()]
        if not roots:
            roots = [0]

        reps = max(1, int(np.ceil(max(1, sample_size) / len(roots))))
        return (roots * reps)[: max(1, sample_size)]

    def _estimate_smiles_diversity_with_rng(self, mol, sample_size: int = 32, rng: Optional[np.random.RandomState] = None) -> float:
        """估计单个分子的字符串多样性；支持可复现随机源。"""
        if sample_size <= 1:
            return 1.0

        root_schedule = self._build_root_schedule(mol, sample_size=sample_size, rng=rng)
        samples = []
        for rooted_atom in root_schedule:
            try:
                samples.append(self._make_augmented_smiles(mol, rng=rng, rooted_atom=rooted_atom))
            except Exception:
                continue

        if not samples:
            return 1.0
        return len(set(samples)) / max(1, len(samples))

    def _complexity_factor(self, mol) -> float:
        """分子复杂度修正：复杂结构降低增强倍数，简单结构提高增强倍数。"""
        atom_count = mol.GetNumAtoms()
        ring_count = mol.GetRingInfo().NumRings()
        aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())

        score = atom_count + 4 * ring_count + 0.5 * aromatic_atoms
        if score <= 12:
            return 1.3
        if score <= 24:
            return 1.0
        return 0.8

    def _compute_target_augment_count(self,
                                      mol,
                                      base_augment_factor: int,
                                      dynamic_augment: bool,
                                      augment_min: int,
                                      augment_max: int,
                                      diversity_sample_size: int,
                                      rng: Optional[np.random.RandomState] = None) -> Tuple[int, Dict[str, float]]:
        """计算单分子动态增强目标次数。"""
        if not dynamic_augment:
            return max(1, base_augment_factor), {
                'diversity_rate': 1.0,
                'complexity_factor': 1.0,
                'raw_factor': float(base_augment_factor),
            }

        diversity_rate = self._estimate_smiles_diversity_with_rng(mol, sample_size=diversity_sample_size, rng=rng)
        complexity = self._complexity_factor(mol)
        raw_factor = base_augment_factor * complexity / max(diversity_rate, 0.05)
        dynamic_factor = int(round(raw_factor))
        dynamic_factor = max(augment_min, min(augment_max, dynamic_factor))

        return dynamic_factor, {
            'diversity_rate': float(diversity_rate),
            'complexity_factor': float(complexity),
            'raw_factor': float(raw_factor),
        }

    def augment_data(self,
                     augment_factor: int = 3,
                     use_group_tokens: bool = False,
                     dynamic_augment: bool = False,
                     augment_min: int = 1,
                     augment_max: int = 12,
                     diversity_sample_size: int = 32,
                     random_seed: Optional[int] = None) -> Tuple[List[str], List[str], List[str], List[Dict[str, Any]]]:
        """
        数据增强：为每个分子生成多个SMILES表示
        
        Args:
            augment_factor: 增强倍数
            use_group_tokens: 是否构建功能基团条件序列
            dynamic_augment: 是否启用单分子动态增强
            augment_min: 动态增强下限
            augment_max: 动态增强上限
            diversity_sample_size: 单分子字符串多样性估计采样次数
            random_seed: 随机种子（提供后增强流程可复现）
            
        Returns:
            (增强SMILES列表, 增强SELFIES列表, 增强训练序列列表, 增强审计)
        """
        if augment_factor < 1:
            augment_factor = 1

        rng = np.random.RandomState(random_seed) if random_seed is not None else None

        augmented_selfies = []
        augmented_smiles = []
        augmented_sequences = []
        augment_fail_count = 0
        self.augmentation_audit = []
        self.group_hit_counter = Counter()
        
        for smi in self.valid_smiles:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                target_count, dynamic_meta = self._compute_target_augment_count(
                    mol,
                    base_augment_factor=augment_factor,
                    dynamic_augment=dynamic_augment,
                    augment_min=augment_min,
                    augment_max=augment_max,
                    diversity_sample_size=diversity_sample_size,
                    rng=rng,
                )

                local_smiles = []
                local_seen = set()
                local_group_tokens = detect_group_tokens(mol, DEFAULT_GROUP_PATTERNS) if use_group_tokens else []
                for tok in local_group_tokens:
                    self.group_hit_counter[tok] += 1

                try:
                    canonical_smi = Chem.MolToSmiles(mol, canonical=True)
                    canonical_selfies = sf.encoder(canonical_smi)
                    local_smiles.append(canonical_smi)
                    local_seen.add(canonical_smi)
                    augmented_smiles.append(canonical_smi)
                    augmented_selfies.append(canonical_selfies)

                    sequence = canonical_selfies
                    if use_group_tokens:
                        sequence = build_group_conditioned_sequence(canonical_selfies, local_group_tokens)
                    augmented_sequences.append(sequence)
                except Exception:
                    augment_fail_count += 1
                    continue

                max_tries = max(target_count * 8, 8)
                tries = 0
                root_schedule = self._build_root_schedule(
                    mol,
                    sample_size=max_tries,
                    rng=rng,
                )

                while len(local_smiles) < target_count and tries < max_tries:
                    rooted_atom = root_schedule[tries] if tries < len(root_schedule) else 0
                    tries += 1
                    try:
                        aug_smi = self._make_augmented_smiles(mol, rng=rng, rooted_atom=rooted_atom)
                        if aug_smi in local_seen:
                            continue
                        aug_selfies = sf.encoder(aug_smi)
                        local_seen.add(aug_smi)
                        local_smiles.append(aug_smi)
                        augmented_smiles.append(aug_smi)
                        augmented_selfies.append(aug_selfies)

                        sequence = aug_selfies
                        if use_group_tokens:
                            sequence = build_group_conditioned_sequence(aug_selfies, local_group_tokens)
                        augmented_sequences.append(sequence)
                    except Exception:
                        augment_fail_count += 1

                self.augmentation_audit.append({
                    'SMILES': Chem.MolToSmiles(mol, canonical=True),
                    'target_augment': target_count,
                    'generated_unique': len(local_smiles),
                    'diversity_rate': dynamic_meta['diversity_rate'],
                    'complexity_factor': dynamic_meta['complexity_factor'],
                    'raw_factor': dynamic_meta['raw_factor'],
                    'group_tokens': ';'.join(local_group_tokens),
                })

        unique_aug_smiles = len(set(augmented_smiles))
        print(f"✓ 数据增强: {len(self.valid_smiles)} → {len(augmented_smiles)} 分子")
        print(f"  唯一增强SMILES: {unique_aug_smiles}, 增强失败次数: {augment_fail_count}")
        if dynamic_augment:
            mean_factor = np.mean([r['target_augment'] for r in self.augmentation_audit]) if self.augmentation_audit else 0.0
            print(f"  动态增强已启用: 平均增强倍数={mean_factor:.2f}, 区间=[{augment_min}, {augment_max}]")
        else:
            print(f"  固定增强倍数: {augment_factor}x")

        if use_group_tokens:
            print(summarize_group_hits(dict(self.group_hit_counter)))

        return augmented_smiles, augmented_selfies, augmented_sequences, self.augmentation_audit
    
    def calculate_descriptors(self) -> List[Dict]:
        """
        计算分子描述符
        
        Returns:
            描述符字典列表
        """
        descriptors = []
        
        for mol, smi in zip(self.mols, self.valid_smiles):
            desc = {
                'SMILES': smi,
                'MolWeight': Descriptors.MolWt(mol),
                'LogP': Crippen.MolLogP(mol),
                'HBD': Descriptors.NumHDonors(mol),
                'HBA': Descriptors.NumHAcceptors(mol),
                'RotBonds': Descriptors.NumRotatableBonds(mol),
                'AromaticRings': Descriptors.NumAromaticRings(mol),
            }
            descriptors.append(desc)
        
        self.descriptors = descriptors
        print(f"✓ 计算了 {len(descriptors)} 个分子的描述符")
        return descriptors
    
    def save_processed_data(self, output_dir: str = 'data/processed'):
        """
        保存处理后的数据
        
        Args:
            output_dir: 输出目录
        """
        os.makedirs(output_dir, exist_ok=True)
        
        selfies_df = pd.DataFrame({
            'SMILES': self.valid_smiles,
            'SELFIES': self.selfies_list
        })
        selfies_df.to_csv(f'{output_dir}/molecules_selfies.csv', index=False)
        print(f"✓ 保存到 {output_dir}/molecules_selfies.csv")
        
        if self.descriptors:
            desc_df = pd.DataFrame(self.descriptors)
            desc_df.to_csv(f'{output_dir}/molecule_descriptors.csv', index=False)
            print(f"✓ 保存到 {output_dir}/molecule_descriptors.csv")

        if self.augmentation_audit:
            audit_df = pd.DataFrame(self.augmentation_audit)
            audit_df.to_csv(f'{output_dir}/augmentation_audit.csv', index=False)
            print(f"✓ 保存到 {output_dir}/augmentation_audit.csv")
    
    def get_selfies_vocab(self, selfies_list: List[str]) -> Dict[str, int]:
        """
        获取SELFIES词表
        
        Args:
            selfies_list: SELFIES列表
            
        Returns:
            字符到索引的映射
        """
        all_tokens = set()
        
        for selfies_str in selfies_list:
            tokens = tokenize_mixed_sequence(selfies_str)
            all_tokens.update(tokens)
        
        all_tokens = sorted(list(all_tokens))
        vocab = {token: idx for idx, token in enumerate(all_tokens)}
        
        vocab['<PAD>'] = len(vocab)
        vocab['<START>'] = len(vocab)
        vocab['<END>'] = len(vocab)
        
        print(f"✓ SELFIES词表大小: {len(vocab)}")
        return vocab


def process_molecule_data(smiles_file: str,
                          augment_factor: int = 3,
                          output_dir: str = 'data/processed',
                          use_group_tokens: bool = False,
                          dynamic_augment: bool = False,
                          augment_min: int = 1,
                          augment_max: int = 12,
                          diversity_sample_size: int = 32,
                          random_seed: Optional[int] = None):
    """
    完整的数据处理流程
    
    Args:
        smiles_file: SMILES文件路径
        augment_factor: 数据增强倍数
        output_dir: 输出目录
        use_group_tokens: 是否启用功能基团级前缀序列
        dynamic_augment: 是否启用单分子动态增强
        augment_min: 动态增强下限
        augment_max: 动态增强上限
        diversity_sample_size: 多样性估计采样数
        random_seed: 数据增强随机种子（可复现）
        
    Returns:
        处理后的数据和词表
    """
    print("=" * 50)
    print("开始处理分子数据...")
    print("=" * 50)
    
    processor = MoleculeDataProcessor(smiles_file)
    
    smiles_list = processor.load_smiles()
    valid_smiles = processor.validate_smiles(smiles_list)
    
    selfies_list = processor.smiles_to_selfies()
    
    aug_smiles, aug_selfies, aug_sequences, augmentation_audit = processor.augment_data(
        augment_factor=augment_factor,
        use_group_tokens=use_group_tokens,
        dynamic_augment=dynamic_augment,
        augment_min=augment_min,
        augment_max=augment_max,
        diversity_sample_size=diversity_sample_size,
        random_seed=random_seed,
    )
    
    processor.calculate_descriptors()
    
    processor.save_processed_data(output_dir)
    
    training_sequences = aug_sequences if use_group_tokens else aug_selfies
    vocab = processor.get_selfies_vocab(training_sequences)
    
    print("=" * 50)
    print("数据处理完成！")
    print("=" * 50)
    
    return {
        'aug_smiles': aug_smiles,
        'aug_selfies': aug_selfies,
        'aug_sequences': training_sequences,
        'vocab': vocab,
        'processor': processor,
        'group_tokens': list(processor.group_hit_counter.keys()),
        'augmentation_audit': augmentation_audit,
    }


if __name__ == '__main__':
    result = process_molecule_data('data/molecules.txt', augment_factor=3)
    print(f"\n词表大小: {len(result['vocab'])}")
    print(f"增强后的SELFIES数量: {len(result['aug_selfies'])}")
