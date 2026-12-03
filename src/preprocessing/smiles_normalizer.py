from rdkit import Chem
from rdkit.Chem import AllChem
from typing import Tuple, Optional


class SMILESNormalizer:
    """SMILES规范化器"""
    
    @staticmethod
    def normalize(smiles: str, 
                 canonical: bool = True,
                 remove_stereo: bool = False,
                 check_validity: bool = True) -> Optional[str]:
        """
        规范化SMILES字符串
        
        Args:
            smiles: 原始SMILES（可能来自SELFIES）
            canonical: 是否转换为规范形式
            remove_stereo: 是否移除立体化学信息
            check_validity: 是否检查有效性
            
        Returns:
            规范化的SMILES，如果失败返回None
            
        Examples:
            >>> normalizer = SMILESNormalizer()
            >>> normalizer.normalize('N=C=[CH1+1]')
            'N=C=[CH+]'
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            
            if mol is None:
                if check_validity:
                    return None
                return smiles
            
            if remove_stereo:
                Chem.RemoveStereochemistry(mol)
            
            if canonical:
                normalized_smiles = Chem.MolToSmiles(mol, canonical=True)
            else:
                normalized_smiles = Chem.MolToSmiles(mol, canonical=False)
            
            return normalized_smiles
            
        except Exception as e:
            print(f"⚠️  规范化失败 ({smiles}): {str(e)}")
            return None
    
    @staticmethod
    def normalize_charges(smiles: str) -> Optional[str]:
        """
        特别处理：规范化电荷表示
        将 [CH1+1] 转换为 [CH+]
        
        Args:
            smiles: SMILES字符串
            
        Returns:
            电荷规范化后的SMILES
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            
            return Chem.MolToSmiles(mol, canonical=True)
            
        except:
            return None
    
    @staticmethod
    def compare_smiles(smiles1: str, smiles2: str) -> bool:
        """
        比较两个SMILES是否代表相同分子
        （即使写法不同）
        
        Args:
            smiles1: SMILES 1
            smiles2: SMILES 2
            
        Returns:
            是否为相同分子
        """
        try:
            mol1 = Chem.MolFromSmiles(smiles1)
            mol2 = Chem.MolFromSmiles(smiles2)
            
            if mol1 is None or mol2 is None:
                return False
            
            canonical1 = Chem.MolToSmiles(mol1, canonical=True)
            canonical2 = Chem.MolToSmiles(mol2, canonical=True)
            
            return canonical1 == canonical2
            
        except:
            return False
    
    @staticmethod
    def get_canonical_form(smiles: str) -> Optional[str]:
        """
        获取规范形式（唯一确定的写法）
        
        Args:
            smiles: SMILES字符串
            
        Returns:
            规范SMILES
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return Chem.MolToSmiles(mol, canonical=True)
        except:
            return None


if __name__ == '__main__':
    normalizer = SMILESNormalizer()
    
    test_cases = [
        ('N=C=[CH1+1]', 'N=C=[CH+]'),
        ('N=C=[CH+]', 'N=C=[CH+]'),
        ('[C-1]#[N+1]', '[C-]#[N+]'),
        ('CCO', 'CCO'),
        ('c1ccc([N+](=O)[O-])cc1', 'c1ccc([N+](=O)[O-])cc1'),
    ]
    
    print("SMILES规范化测试:")
    print("="*70)
    
    for input_smi, expected in test_cases:
        normalized = normalizer.normalize(input_smi)
        matches = normalized == expected
        status = "✓" if matches else "❌"
        
        print(f"\n{status} 输入:     {input_smi}")
        print(f"  期望:     {expected}")
        print(f"  结果:     {normalized}")
        print(f"  是否相同: {normalizer.compare_smiles(input_smi, expected)}")