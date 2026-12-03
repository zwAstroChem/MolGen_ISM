import os
import pandas as pd
from typing import List, Dict, Tuple
from pathlib import Path
import numpy as np
from collections import defaultdict

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError:
    raise ImportError("请安装RDKit: pip install rdkit")


class NoveltyAnalyzer:
    """分子新颖性分析器"""
    
    def __init__(self, training_smiles: List[str]):
        """
        初始化新颖性分析器
        
        Args:
            training_smiles: 训练集SMILES列表
        """
        self.training_smiles = training_smiles
        self.training_fps = []
        self.training_smiles_canonical = []
        
        print(f"初始化新颖性分析器...")
        print(f"训练集分子数: {len(training_smiles)}")
        
        self._compute_training_fingerprints()
    
    def _compute_training_fingerprints(self):
        """计算训练集所有分子的Morgan指纹"""
        print("计算训练集分子指纹...")
        
        for smiles in self.training_smiles:
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol is not None:
                    canonical_smiles = Chem.MolToSmiles(mol)
                    self.training_smiles_canonical.append(canonical_smiles)
                    
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                    self.training_fps.append(fp)
            except:
                pass
        
        print(f"✓ 计算了 {len(self.training_fps)} 个训练分子指纹\n")
    
    def _tanimoto_similarity(self, fp1, fp2) -> float:
        """
        计算Tanimoto相似性
        范围: [0, 1]，1表示完全相同，0表示完全不同
        
        Args:
            fp1: 指纹1
            fp2: 指纹2
            
        Returns:
            相似性分数 (0-1)
        """
        return AllChem.DataStructs.TanimotoSimilarity(fp1, fp2)
    
    def _get_fingerprint(self, smiles: str):
        """获取单个分子的Morgan指纹"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        except:
            pass
        return None
    
    def is_duplicate(self, smiles: str, similarity_threshold: float = 0.99) -> bool:
        """
        检查是否为训练集中的重复分子
        
        Args:
            smiles: 要检查的SMILES
            similarity_threshold: 相似性阈值（>=此值视为重复）
            
        Returns:
            是否为重复
        """
        canonical_smiles = None
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                canonical_smiles = Chem.MolToSmiles(mol)
        except:
            pass
        
        if canonical_smiles is None:
            return False
        
        if canonical_smiles in self.training_smiles_canonical:
            return True
        
        fp = self._get_fingerprint(smiles)
        if fp is None:
            return False
        
        for train_fp in self.training_fps:
            similarity = self._tanimoto_similarity(fp, train_fp)
            if similarity >= similarity_threshold:
                return True
        
        return False
    
    def get_similarity_to_training_set(self, smiles: str) -> Dict[str, float]:
        """
        计算分子与训练集的相似性
        
        Args:
            smiles: 要分析的SMILES
            
        Returns:
            {'max_similarity': float, 'mean_similarity': float, 
             'min_similarity': float, 'closest_training_idx': int}
        """
        fp = self._get_fingerprint(smiles)
        if fp is None:
            return {
                'max_similarity': 0.0,
                'mean_similarity': 0.0,
                'min_similarity': 0.0,
                'closest_training_idx': -1,
                'closest_training_smiles': 'N/A'
            }
        
        similarities = []
        closest_idx = -1
        max_sim = -1
        
        for idx, train_fp in enumerate(self.training_fps):
            sim = self._tanimoto_similarity(fp, train_fp)
            similarities.append(sim)
            
            if sim > max_sim:
                max_sim = sim
                closest_idx = idx
        
        similarities = np.array(similarities)
        
        return {
            'max_similarity': float(similarities.max()),
            'mean_similarity': float(similarities.mean()),
            'min_similarity': float(similarities.min()),
            'closest_training_idx': closest_idx,
            'closest_training_smiles': self.training_smiles_canonical[closest_idx] if closest_idx >= 0 else 'N/A'
        }
    
    def classify_novelty(self, smiles: str, 
                        duplicate_threshold: float = 0.99,
                        novel_threshold: float = 0.75) -> Dict:
        """
        分类分子的新颖性等级
        
        Args:
            smiles: 要分析的SMILES
            duplicate_threshold: 重复分子阈值 (>= 此值为重复)
            novel_threshold: 新颖分子阈值 (< 此值为新颖)
            
        Returns:
            {
                'novelty_level': 'duplicate' | 'similar' | 'novel',
                'max_similarity': float,
                'explanation': str
            }
        """
        similarities = self.get_similarity_to_training_set(smiles)
        max_sim = similarities['max_similarity']
        
        if max_sim >= duplicate_threshold:
            level = 'duplicate'
            explanation = f"与训练集高度相似 (相似性={max_sim:.4f})"
        elif max_sim >= novel_threshold:
            level = 'similar'
            explanation = f"与训练集部分相似 (相似性={max_sim:.4f})"
        else:
            level = 'novel'
            explanation = f"新颖分子 (相似性={max_sim:.4f})"
        
        similarities['novelty_level'] = level
        similarities['explanation'] = explanation
        
        return similarities
    
    def analyze_batch(self, smiles_list: List[str], 
                     duplicate_threshold: float = 0.99,
                     novel_threshold: float = 0.75) -> pd.DataFrame:
        """
        批量分析分子新颖性
        
        Args:
            smiles_list: SMILES列表
            duplicate_threshold: 重复阈值
            novel_threshold: 新颖阈值
            
        Returns:
            分析结果DataFrame
        """
        results = []
        
        print(f"\n分析 {len(smiles_list)} 个分子的新颖性...")
        
        from tqdm import tqdm
        for smiles in tqdm(smiles_list):
            analysis = self.classify_novelty(smiles, duplicate_threshold, novel_threshold)
            analysis['SMILES'] = smiles
            results.append(analysis)
        
        df = pd.DataFrame(results)
        
        print("\n" + "="*70)
        print("🔬 新颖性分析统计")
        print("="*70)
        
        novelty_counts = df['novelty_level'].value_counts()
        print("\n分子分类:")
        for level in ['novel', 'similar', 'duplicate']:
            count = novelty_counts.get(level, 0)
            percentage = 100 * count / len(df) if len(df) > 0 else 0
            print(f"  {level.upper():12} : {count:4d} ({percentage:6.2f}%)")
        
        print(f"\n相似性统计:")
        print(f"  最大相似性 : {df['max_similarity'].max():.4f}")
        print(f"  平均相似性 : {df['max_similarity'].mean():.4f}")
        print(f"  最小相似性 : {df['max_similarity'].min():.4f}")
        
        return df
    
    def get_novelty_summary(self, df: pd.DataFrame) -> Dict:
        """
        获取新颖性汇总统计
        
        Args:
            df: 分析结果DataFrame
            
        Returns:
            汇总统计字典
        """
        novelty_counts = df['novelty_level'].value_counts()
        total = len(df)
        
        return {
            'total': total,
            'novel_count': novelty_counts.get('novel', 0),
            'similar_count': novelty_counts.get('similar', 0),
            'duplicate_count': novelty_counts.get('duplicate', 0),
            'novel_rate': 100 * novelty_counts.get('novel', 0) / total if total > 0 else 0,
            'similar_rate': 100 * novelty_counts.get('similar', 0) / total if total > 0 else 0,
            'duplicate_rate': 100 * novelty_counts.get('duplicate', 0) / total if total > 0 else 0,
            'avg_max_similarity': df['max_similarity'].mean(),
            'mean_max_similarity_novel': df[df['novelty_level']=='novel']['max_similarity'].mean() if (df['novelty_level']=='novel').any() else np.nan,
            'mean_max_similarity_similar': df[df['novelty_level']=='similar']['max_similarity'].mean() if (df['novelty_level']=='similar').any() else np.nan,
        }


def _resolve_existing_path(path_value: str) -> str:
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return str(p)

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    for cand in (Path.cwd() / p, script_dir / p, project_root / p):
        if cand.exists():
            return str(cand.resolve())
    return str((project_root / p).resolve())


def load_training_smiles(data_path: str = 'data/qm9_dataset.csv') -> List[str]:
    """加载训练集SMILES，支持 txt/csv/tsv。

    - csv/tsv：按表头 SMILES 列读取（无表头时回退第一列）。
    - txt：若为带表头/列名的表格（如 Formula\\tSMILES\\tColumn Density），按
      SMILES 列读取；否则回退“一行一条 SMILES”的旧格式。
    """
    resolved_path = _resolve_existing_path(data_path)
    suffix = Path(resolved_path).suffix.lower()

    if suffix in {'.csv', '.tsv', '.txt'}:
        try:
            df = pd.read_csv(resolved_path, sep=None, engine='python',
                             encoding='utf-8-sig')
        except Exception:
            df = None
        if df is not None and len(df) > 0:
            column_map = {str(col).strip().lower(): col for col in df.columns}
            smiles_col = None
            for candidate in ('smiles', 'canonical_smiles', 'isosmiles'):
                if candidate in column_map:
                    smiles_col = column_map[candidate]
                    break
            if smiles_col is None and suffix != '.txt' and len(df.columns) >= 1:
                smiles_col = df.columns[0]
            if smiles_col is not None:
                smiles_series = df[smiles_col].fillna('').astype(str).str.strip()
                return [s for s in smiles_series.tolist() if s]

    smiles_list = []
    header_keywords = {'smiles', 'molecule', 'mol', 'structure', 'name', 'id'}
    with open(resolved_path, 'r', encoding='utf-8-sig', errors='replace') as f:
        for line in f:
            smi = line.strip()
            if smi and not smi.startswith('#') and smi.lower() not in header_keywords:
                smiles_list.append(smi)
    return smiles_list


if __name__ == '__main__':
    training_smiles = load_training_smiles()
    analyzer = NoveltyAnalyzer(training_smiles)
    
    test_smiles = [
        'CCO',
        'CC(C)O',
        'c1ccccc1C(=O)O',
    ]
    
    print("\n单个分子分析:")
    for smiles in test_smiles:
        result = analyzer.classify_novelty(smiles)
        print(f"\nSMILES: {smiles}")
        print(f"  新颖性: {result['novelty_level']}")
        print(f"  最大相似性: {result['max_similarity']:.4f}")
        print(f"  说明: {result['explanation']}")
