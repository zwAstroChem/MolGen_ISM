from pathlib import Path as _Path
import sys as _sys
_HERE = _Path(__file__).resolve().parent
_SRC = _HERE.parent
for _p in (str(_HERE), str(_SRC / 'train'), str(_SRC / 'preprocessing'),
            str(_SRC / 'postprocessing')):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
del _Path, _sys, _HERE, _SRC, _p


import argparse
import gc
import os
import random
import time
from collections import defaultdict
from pathlib import Path
import torch
import pandas as pd
import selfies as sf
import numpy as np
import scipy.stats
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors
try:
    from rdkit.Chem import Draw
except ImportError:
    Draw = None
from tqdm import tqdm
from typing import Tuple, Dict, Set, List, Optional

from model import SELFIESTokenizer, LSTMGenerator, TransformerGenerator, MoleculeGenerator
from evaluate_novelty import NoveltyAnalyzer, load_training_smiles
from smiles_normalizer import SMILESNormalizer
from structure_tokens import CONTEXT_TOKEN, default_group_tokens


METALS_OF_INTEREST = {"Mg", "Na", "K", "Fe", "Ca", "Al"}
HALOGENS_OF_INTEREST = {"F", "Cl", "Br", "I"}
SUPPORTED_METAL_FAMILIES = {
    "metal_halide_ionic_pair",
    "metal_halide_bound",
    "metal_cyanide_frag_pair",
    "metal_cyanide_bound",
    "metal_chain_frag_pair",
    "metal_terminal_carbon_bound",
}


def resolve_existing_path(path_value: str) -> str:
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return str(p)
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    for cand in (Path.cwd() / p, script_dir / p, project_root / p):
        if cand.exists():
            return str(cand.resolve())
    return str((project_root / p).resolve())


def resolve_output_path(path_value: str, base_dir: str = '') -> str:
    """解析输出路径，支持通过 --output_dir 统一指定输出目录。

    Args:
        path_value: 文件名或相对/绝对路径
        base_dir: 输出根目录（来自 --output_dir），为空则默认项目根目录
    """
    p = Path(path_value).expanduser()
    if p.is_absolute():
        resolved = p
    else:
        if base_dir:
            root = Path(base_dir).expanduser()
            if not root.is_absolute():
                project_root = Path(__file__).resolve().parent.parent
                root = project_root / root
        else:
            root = Path(__file__).resolve().parent.parent
        resolved = (root / p)
    os.makedirs(str(resolved.parent), exist_ok=True)
    return str(resolved)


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
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        try:
            torch.use_deterministic_algorithms(False)
        except TypeError:
            pass


def selfies_to_smiles(selfies_str: str) -> Optional[str]:
    try:
        return sf.decoder(selfies_str)
    except:
        return None


def validate_molecule_chemistry(smiles: str) -> dict:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {'valid': False, 'reason': 'Invalid SMILES structure', 'mol': None}
        Chem.SanitizeMol(mol)
        try:
            AllChem.EmbedMolecule(mol, randomSeed=42)
        except:
            pass
        return {'valid': True, 'reason': 'OK', 'mol': mol}
    except ValueError as e:
        return {'valid': False, 'reason': f'Chemical error: {str(e)}', 'mol': None}
    except Exception as e:
        return {'valid': False, 'reason': f'Validation error: {str(e)}', 'mol': None}


def is_bare_atom_mol(mol: Chem.Mol) -> bool:
    """裸原子：重原子数=1 且无隐氢（与候选清洗 clean_ablation_catalogs.py 口径一致）。"""
    return mol.GetNumAtoms() == 1 and Chem.AddHs(mol).GetNumAtoms() == 1


def longest_carbon_chain_length(mol: Chem.Mol) -> int:
    carbon_ids = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == 'C']
    if not carbon_ids:
        return 0
    carbon_set = set(carbon_ids)
    neighbors = {idx: [] for idx in carbon_ids}
    for idx in carbon_ids:
        atom = mol.GetAtomWithIdx(idx)
        for nb in atom.GetNeighbors():
            nb_idx = nb.GetIdx()
            if nb_idx in carbon_set:
                neighbors[idx].append(nb_idx)
    best = 1

    def dfs(cur: int, visited: set):
        nonlocal best
        best = max(best, len(visited))
        for nx in neighbors[cur]:
            if nx in visited:
                continue
            visited.add(nx)
            dfs(nx, visited)
            visited.remove(nx)

    for start in carbon_ids:
        dfs(start, {start})
    return best


def get_smiles_carbon_chain_length(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return longest_carbon_chain_length(mol)


def infer_training_carbon_chain_max(training_smiles: list) -> int:
    max_len = 0
    for smi in training_smiles:
        chain_len = get_smiles_carbon_chain_length(smi)
        if chain_len > max_len:
            max_len = chain_len
    return max_len


def collect_metal_symbols(mol: Chem.Mol) -> Set[str]:
    return {a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() in METALS_OF_INTEREST}


def count_charged_atoms(mol: Chem.Mol) -> int:
    return sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() != 0)


def _has_substructure(mol: Chem.Mol, smarts: str) -> bool:
    query = Chem.MolFromSmarts(smarts)
    if query is None:
        return False
    return mol.HasSubstructMatch(query)


def _is_halide_bound_to_metal(mol: Chem.Mol) -> bool:
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in METALS_OF_INTEREST:
            continue
        for nb in atom.GetNeighbors():
            if nb.GetSymbol() in HALOGENS_OF_INTEREST:
                return True
    return False


def _is_terminal_carbon_bound_to_metal(mol: Chem.Mol) -> bool:
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in METALS_OF_INTEREST:
            continue
        for nb in atom.GetNeighbors():
            if nb.GetSymbol() != "C":
                continue
            if nb.IsInRing():
                continue
            heavy_degree = sum(1 for x in nb.GetNeighbors() if x.GetAtomicNum() > 1)
            if heavy_degree <= 2:
                return True
    return False


def detect_family_tag(mol: Chem.Mol) -> str:
    symbols = {a.GetSymbol() for a in mol.GetAtoms()}
    has_metal = any(s in METALS_OF_INTEREST for s in symbols)
    has_halogen = any(s in HALOGENS_OF_INTEREST for s in symbols)
    has_si = "Si" in symbols
    has_s = "S" in symbols
    fragment_count = len(Chem.GetMolFrags(mol, asMols=False))
    has_cyano = _has_substructure(mol, "[CX2]#[NX1]")
    has_alkyne_chain = _has_substructure(mol, "[CX2]#[CX2]")
    halide_bound = _is_halide_bound_to_metal(mol)
    terminal_carbon_bound = _is_terminal_carbon_bound_to_metal(mol)

    if has_metal:
        if has_halogen and fragment_count > 1:
            return "metal_halide_ionic_pair"
        if halide_bound:
            return "metal_halide_bound"
        if has_cyano and fragment_count > 1:
            return "metal_cyanide_frag_pair"
        if has_cyano:
            return "metal_cyanide_bound"
        if fragment_count > 1 and has_alkyne_chain:
            return "metal_chain_frag_pair"
        if fragment_count > 1 and "C" in symbols:
            return "metal_chain_frag_pair"
        if terminal_carbon_bound:
            return "metal_terminal_carbon_bound"
        return "unsupported_mixed_family"
    if has_cyano:
        return "cyanide_family"
    if has_si:
        return "silicon_family"
    if has_s:
        return "sulfur_family"
    if symbols.issubset({"C", "H"}):
        return "carbon_chain"
    return "unsupported_mixed_family"


def organometallic_risk_score(mol: Chem.Mol) -> int:
    score = 0
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in METALS_OF_INTEREST:
            continue
        if atom.IsInRing():
            score += 3
        heavy_neighbors = [nb for nb in atom.GetNeighbors() if nb.GetSymbol() != "H"]
        heavy_degree = len(heavy_neighbors)
        if heavy_degree >= 3:
            score += 3
        elif heavy_degree == 2:
            score += 1
        nb_symbols = {nb.GetSymbol() for nb in heavy_neighbors}
        if len(nb_symbols) >= 3:
            score += 2
        if any(nb.IsInRing() for nb in heavy_neighbors):
            score += 1
        carbon_neighbors = [nb for nb in heavy_neighbors if nb.GetSymbol() == "C"]
        if len(carbon_neighbors) >= 2:
            score += 1
    return score


def is_rejected_bis_cyano_mg_like(mol: Chem.Mol) -> bool:
    if len(Chem.GetMolFrags(mol, asMols=False)) != 1:
        return False
    mg_atoms = [a for a in mol.GetAtoms() if a.GetSymbol() == "Mg"]
    if len(mg_atoms) != 1:
        return False
    mg = mg_atoms[0]
    heavy_neighbors = [nb for nb in mg.GetNeighbors() if nb.GetAtomicNum() > 1]
    if len(heavy_neighbors) != 2:
        return False
    if not all(nb.GetSymbol() == "C" for nb in heavy_neighbors):
        return False

    def is_terminal_triple_carbon(c_atom: Chem.Atom, mg_idx: int) -> bool:
        for nb in c_atom.GetNeighbors():
            if nb.GetIdx() == mg_idx:
                continue
            bond = mol.GetBondBetweenAtoms(c_atom.GetIdx(), nb.GetIdx())
            if bond is not None and bond.GetBondType() == Chem.BondType.TRIPLE and nb.GetSymbol() in {"C", "N"}:
                return True
        return False

    return all(is_terminal_triple_carbon(c, mg.GetIdx()) for c in heavy_neighbors)


def compute_filter_features(mol: Chem.Mol) -> Dict[str, object]:
    atoms = list(mol.GetAtoms())
    symbols = [a.GetSymbol() for a in atoms]
    element_set = set(symbols)
    hetero_species = {s for s in element_set if s not in {"C", "H"}}
    net_charge = Chem.GetFormalCharge(mol)
    charged_atom_count = count_charged_atoms(mol)
    positive_count = sum(1 for a in atoms if a.GetFormalCharge() > 0)
    negative_count = sum(1 for a in atoms if a.GetFormalCharge() < 0)
    radical_electrons = sum(int(a.GetNumRadicalElectrons()) for a in atoms)
    fragment_count = len(Chem.GetMolFrags(mol, asMols=False))
    family_tag = detect_family_tag(mol)
    mg_rule = assess_mg_terminal_rule(mol)
    metal_rule = assess_all_metal_terminal_rule(mol)

    return {
        "RDKit_Parse_OK": True,
        "Valence_OK": True,
        "Net_Charge": int(net_charge),
        "Abs_Net_Charge": int(abs(net_charge)),
        "Charged_Atom_Count": int(charged_atom_count),
        "Charge_Separated": bool(positive_count > 0 and negative_count > 0),
        "Radical_Electron_Count": int(radical_electrons),
        "Fragment_Count": int(fragment_count),
        "Hetero_Species_Count": int(len(hetero_species)),
        "Heteroatom_Count": int(sum(1 for s in symbols if s not in {"C", "H"})),
        "Element_Set": ";".join(sorted(element_set)),
        "Family_Tag": family_tag,
        "Has_Metal": bool(any(s in METALS_OF_INTEREST for s in element_set)),
        "Has_P": bool("P" in element_set),
        "Has_Si": bool("Si" in element_set),
        "Organometallic_Risk_Score": int(organometallic_risk_score(mol)),
        "Bis_Cyano_Mg_Like": bool(is_rejected_bis_cyano_mg_like(mol)),
        "Has_Mg": bool("Mg" in element_set),
        "Mg_Terminal_Rule_Passed": bool(mg_rule["passed"]),
        "Mg_Terminal_Rule_Reason": str(mg_rule["reason"]),
        "All_Metal_Terminal_Rule_Passed": bool(metal_rule["passed"]),
        "All_Metal_Terminal_Rule_Reason": str(metal_rule["reason"]),
    }



def build_reference_thresholds(training_smiles: List[str], buffer: int = 0) -> Dict[str, int]:
    feature_rows = []
    for smi in training_smiles:
        val = validate_molecule_chemistry(smi)
        if not val.get("valid"):
            continue
        feature_rows.append(compute_filter_features(val["mol"]))
    if not feature_rows:
        return {"abs_charge_max": 1, "charged_atom_max": 2, "radical_electron_max": 4,
                "fragment_count_max": 2, "organometal_risk_max": 3}
    abs_charge_max = max(r["Abs_Net_Charge"] for r in feature_rows)
    charged_atom_max = max(r["Charged_Atom_Count"] for r in feature_rows)
    radical_electron_max = max(r["Radical_Electron_Count"] for r in feature_rows)
    fragment_count_max = max(r["Fragment_Count"] for r in feature_rows)
    organometal_risk_max = max(r["Organometallic_Risk_Score"] for r in feature_rows)
    return {
        "abs_charge_max": max(1, int(abs_charge_max) + max(0, buffer)),
        "charged_atom_max": max(2, int(charged_atom_max) + max(0, buffer)),
        "radical_electron_max": max(4, int(radical_electron_max) + max(0, buffer)),
        "fragment_count_max": max(2, int(fragment_count_max) + max(0, buffer)),
        "organometal_risk_max": max(3, int(organometal_risk_max) + max(0, buffer)),
    }


def apply_hard_filter(features: Dict[str, object], thresholds: Dict[str, int]) -> Dict[str, str]:
    reject_reasons: List[str] = []
    explore_reasons: List[str] = []

    if int(features["Abs_Net_Charge"]) > int(thresholds["abs_charge_max"]):
        reject_reasons.append("abs_net_charge_exceed")
    if int(features["Charged_Atom_Count"]) > int(thresholds["charged_atom_max"]):
        reject_reasons.append("too_many_charge_centers")
    if int(features["Radical_Electron_Count"]) > int(thresholds["radical_electron_max"]):
        reject_reasons.append("radical_electrons_exceed")
    if int(features["Fragment_Count"]) > int(thresholds["fragment_count_max"]):
        reject_reasons.append("too_many_fragments")
    if int(features["Organometallic_Risk_Score"]) > int(thresholds["organometal_risk_max"]):
        reject_reasons.append("complex_organometallic")
    if bool(features.get("Bis_Cyano_Mg_Like", False)):
        reject_reasons.append("bis_cyano_mg_like")
    if bool(features.get("Has_Mg", False)) and not bool(features.get("Mg_Terminal_Rule_Passed", True)):
        reject_reasons.append(str(features.get("Mg_Terminal_Rule_Reason", "mg_terminal_rule_failed")))
    if bool(features.get("Has_Metal", False)) and not bool(features.get("All_Metal_Terminal_Rule_Passed", True)):
        reject_reasons.append(str(features.get("All_Metal_Terminal_Rule_Reason", "all_metal_terminal_rule_failed")))
    if bool(features["Has_Metal"]) and bool(features["Has_P"]):
        reject_reasons.append("metal_with_p")
    if int(features["Hetero_Species_Count"]) >= 3 and int(features["Charged_Atom_Count"]) >= 2:
        reject_reasons.append("charged_multi_hetero_species")
    if (int(features["Hetero_Species_Count"]) >= 3 and features["Family_Tag"] == "unsupported_mixed_family" and
            (int(features["Charged_Atom_Count"]) >= 2 or (bool(features["Has_Metal"]) and bool(features["Has_P"])))):
        reject_reasons.append("unsupported_multi_hetero_family")
    if bool(features["Has_Metal"]) and features["Family_Tag"] not in SUPPORTED_METAL_FAMILIES:
        reject_reasons.append("metal_family_not_whitelisted")

    if int(features["Radical_Electron_Count"]) in {3, 4}:
        explore_reasons.append("high_radical_electrons")
    if int(features["Fragment_Count"]) == 1 and int(features["Net_Charge"]) != 0:
        if int(features["Charged_Atom_Count"]) >= 2 or int(features["Hetero_Species_Count"]) >= 3:
            explore_reasons.append("charged_single_fragment_complex")
    if int(features["Hetero_Species_Count"]) == 3:
        explore_reasons.append("three_hetero_species")
    if int(features["Hetero_Species_Count"]) >= 3 and features["Family_Tag"] == "unsupported_mixed_family":
        explore_reasons.append("unsupported_multi_hetero_family")
    if bool(features["Has_P"]) and not bool(features["Has_Metal"]):
        if int(features["Charged_Atom_Count"]) >= 2 or features["Family_Tag"] == "unsupported_mixed_family":
            explore_reasons.append("p_without_metal_complex")
    if bool(features["Has_Si"]) and bool(features["Charge_Separated"]):
        explore_reasons.append("si_charge_separated")

    if reject_reasons:
        return {"Filter_Action": "reject", "Risk_Level": "reject", "Forbidden_Element_Combo": True,
                "Hard_Filter_Reason": ";".join(reject_reasons)}
    if explore_reasons:
        return {"Filter_Action": "explore", "Risk_Level": "high", "Forbidden_Element_Combo": False,
                "Hard_Filter_Reason": ";".join(explore_reasons)}
    return {"Filter_Action": "keep", "Risk_Level": "low", "Forbidden_Element_Combo": False, "Hard_Filter_Reason": "pass"}


def _is_linear_cn_fragment(mol: Chem.Mol, frag_atom_ids: Set[int]) -> bool:
    cn_ids = {idx for idx in frag_atom_ids if mol.GetAtomWithIdx(idx).GetSymbol() in {"C", "N"}}
    if not cn_ids:
        return False
    for idx in cn_ids:
        atom = mol.GetAtomWithIdx(idx)
        cn_degree = sum(1 for nb in atom.GetNeighbors() if nb.GetIdx() in cn_ids)
        if cn_degree > 2:
            return False
    for bond in mol.GetBonds():
        b, e = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if b in frag_atom_ids and e in frag_atom_ids and bond.IsInRing():
            return False
    return True


def assess_mg_terminal_rule(mol: Chem.Mol) -> Dict[str, str]:
    metal_symbols = collect_metal_symbols(mol)
    if 'Mg' not in metal_symbols:
        return {'passed': True, 'reason': 'no_mg'}
    if len(metal_symbols) > 1:
        return {'passed': False, 'reason': 'mg_with_other_metals'}
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    forbidden = sorted({s for s in symbols if s not in {'C', 'N', 'H', 'Mg'}})
    if forbidden:
        return {'passed': False, 'reason': f'mg_forbidden_hetero({"/".join(forbidden)})'}
    mg_ids = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == 'Mg']
    if not mg_ids:
        return {'passed': False, 'reason': 'mg_not_found_after_parse'}
    frag_ids = [set(frag) for frag in Chem.GetMolFrags(mol, asMols=False)]
    for mg_idx in mg_ids:
        mg_atom = mol.GetAtomWithIdx(mg_idx)
        if mg_atom.IsInRing():
            return {'passed': False, 'reason': 'mg_in_ring'}
        heavy_neighbors = [nb for nb in mg_atom.GetNeighbors() if nb.GetSymbol() != 'H']
        if len(heavy_neighbors) != 1:
            return {'passed': False, 'reason': f'mg_not_terminal(deg={len(heavy_neighbors)})'}
        if any(nb.GetSymbol() not in {'C', 'N'} for nb in heavy_neighbors):
            return {'passed': False, 'reason': 'mg_neighbor_not_cn'}
        mg_frag = next((frag for frag in frag_ids if mg_idx in frag), None)
        if mg_frag is None:
            return {'passed': False, 'reason': 'mg_fragment_not_found'}
        if not _is_linear_cn_fragment(mol, mg_frag):
            return {'passed': False, 'reason': 'mg_cn_fragment_not_linear'}
        frag_has_n = any(mol.GetAtomWithIdx(i).GetSymbol() == 'N' for i in mg_frag)
        frag_has_cn_triple = False
        for bond in mol.GetBonds():
            if bond.GetBeginAtomIdx() in mg_frag and bond.GetEndAtomIdx() in mg_frag and bond.GetBondType() == Chem.BondType.TRIPLE:
                s1 = mol.GetAtomWithIdx(bond.GetBeginAtomIdx()).GetSymbol()
                s2 = mol.GetAtomWithIdx(bond.GetEndAtomIdx()).GetSymbol()
                if s1 in {'C', 'N'} and s2 in {'C', 'N'}:
                    frag_has_cn_triple = True
                    break
        if not (frag_has_n or frag_has_cn_triple):
            return {'passed': False, 'reason': 'mg_not_in_chain_or_cyano_family'}
    return {'passed': True, 'reason': 'mg_chain_family_supported'}


def assess_all_metal_terminal_rule(mol: Chem.Mol) -> Dict[str, str]:
    metal_atoms = [a for a in mol.GetAtoms() if a.GetSymbol() in METALS_OF_INTEREST]
    if not metal_atoms:
        return {'passed': True, 'reason': 'no_metal'}
    for atom in metal_atoms:
        if atom.IsInRing():
            return {'passed': False, 'reason': f'metal_in_ring({atom.GetSymbol()})'}
        heavy_nb = [nb for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1]
        if len(heavy_nb) >= 2:
            return {'passed': False, 'reason': f'metal_not_terminal({atom.GetSymbol()})'}
    return {'passed': True, 'reason': 'all_metals_terminal'}


def review_metal_candidate(mol: Chem.Mol, allow_non_mg_metals: bool = True) -> Dict[str, str]:
    metal_symbols = collect_metal_symbols(mol)
    metal_joined = ";".join(sorted(metal_symbols))
    if not metal_symbols:
        return {'passed': True, 'status': 'pass', 'reason': 'no_metal', 'metal_symbols': metal_joined}
    if 'Mg' not in metal_symbols:
        if allow_non_mg_metals:
            return {'passed': True, 'status': 'pass', 'reason': 'non_mg_temporarily_allowed',
                    'metal_symbols': metal_joined}
        return {'passed': False, 'status': 'reject', 'reason': 'non_mg_blocked', 'metal_symbols': metal_joined}
    if len(metal_symbols) > 1:
        return {'passed': False, 'status': 'reject', 'reason': 'mg_with_other_metals', 'metal_symbols': metal_joined}
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    if [s for s in symbols if s not in {'C', 'N', 'H', 'Mg'}]:
        return {'passed': False, 'status': 'reject', 'reason': 'mg_forbidden_hetero', 'metal_symbols': metal_joined}
    if abs(Chem.GetFormalCharge(mol)) > 1:
        return {'passed': False, 'status': 'reject', 'reason': 'mg_total_charge_too_high',
                'metal_symbols': metal_joined}
    if count_charged_atoms(mol) > 2:
        return {'passed': False, 'status': 'reject', 'reason': 'mg_too_many_charge_centers',
                'metal_symbols': metal_joined}
    return {'passed': True, 'status': 'pass', 'reason': 'mg_chain_family_supported', 'metal_symbols': metal_joined}


def build_guidance_config(args, vocab: dict, checkpoint: dict) -> dict:
    if not bool(args.enable_guidance):
        return {'enabled': False}
    feature_flags = checkpoint.get('feature_flags', {})
    group_tokens = [t for t in default_group_tokens() if t in vocab]
    stable_selfies_tokens = [t for t in ['[C]', '[=C]', '[#C]', '[N]', '[=N]', '[S]', '[Si]'] if t in vocab]
    context_rules = {
        '[#C]': [t for t in ['[N]', '[#C]', '[=C]'] if t in vocab],
        '[N]': [t for t in ['[C]', '[=C]'] if t in vocab],
        '[S]': [t for t in ['[C]'] if t in vocab],
        '[Si]': [t for t in ['[C]'] if t in vocab],
        CONTEXT_TOKEN: group_tokens,
    }
    return {
        'enabled': True, 'weight': args.guidance_weight, 'min_weight': args.guidance_min_weight,
        'contextual': not args.disable_contextual_guidance,
        'group_tokens': group_tokens if feature_flags.get('use_group_tokens', False) else [],
        'stable_selfies_tokens': stable_selfies_tokens, 'context_rules': context_rules,
    }


def morgan_fp_from_mol(mol: Chem.Mol, radius: int = 2, n_bits: int = 2048):
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)


def update_sphere_exclusion_centers(center_fps: List, fp, similarity_threshold: float) -> bool:
    if not center_fps:
        center_fps.append(fp)
        return True
    sims = DataStructs.BulkTanimotoSimilarity(fp, center_fps)
    if sims and max(sims) >= similarity_threshold:
        return False
    center_fps.append(fp)
    return True


def descriptor_vector_from_mol(mol: Chem.Mol) -> np.ndarray:
    return np.asarray([
        float(Descriptors.MolWt(mol)), float(Descriptors.HeavyAtomCount(mol)),
        float(Descriptors.NumValenceElectrons(mol)), float(Descriptors.NumRadicalElectrons(mol)),
        float(Descriptors.NumHDonors(mol)), float(Descriptors.NumHAcceptors(mol)),
        float(Descriptors.TPSA(mol)), float(Descriptors.MolLogP(mol)),
        float(Descriptors.NumRotatableBonds(mol)), float(Descriptors.RingCount(mol)),
        float(Descriptors.FractionCSP3(mol)),
    ], dtype=np.float64)


def _covariance(mat: np.ndarray) -> np.ndarray:
    cov = np.cov(mat, rowvar=False)
    if np.ndim(cov) == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    return np.asarray(cov, dtype=np.float64)


def compute_macro_density_stats(vec: np.ndarray, mu: np.ndarray, cov: np.ndarray,
                                 eps: float = 1e-6) -> Tuple[float, float]:
    """参考分布下的对数密度与马氏距离（标准化 + 收缩相关矩阵，数值稳定）。

    原实现直接用未标准化的 11 维描述符协方差、仅加 1e-6 岭，并用卡方分布给出
    “p 值”——既病态（各描述符量纲差几个数量级），又把参考均值/协方差当作已知量，
    使 p 值系统性偏小。现改为：
      1) 用参考分布的标准差逐维标准化（等价于用相关矩阵，而非协方差）；
      2) 相关矩阵向单位阵收缩（λ=0.1）保证良态；
     3) 只输出对数密度与马氏距离，不再输出伪 p 值。
    """
    d = mu.shape[0]
    std = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = cov / np.outer(std, std)
    lam = 0.1
    corr = (1.0 - lam) * corr + lam * np.eye(d, dtype=np.float64)

    z = (np.asarray(vec, dtype=np.float64) - mu) / std
    maha = float(z @ np.linalg.solve(corr, z))
    sign, logdet_corr = np.linalg.slogdet(corr)
    log_pdf = -0.5 * (d * np.log(2 * np.pi) + 2.0 * np.sum(np.log(std)) + logdet_corr + maha)
    return float(log_pdf), float(maha)


def build_reference_fcd_proxy_stats(training_smiles: List[str]) -> Tuple[np.ndarray, np.ndarray, int]:
    vecs = [descriptor_vector_from_mol(Chem.MolFromSmiles(s))
            for s in training_smiles if Chem.MolFromSmiles(s) is not None]
    if not vecs:
        return np.zeros(11, dtype=np.float64), np.eye(11, dtype=np.float64), 0
    mat = np.asarray(vecs, dtype=np.float64)
    return mat.mean(axis=0), _covariance(mat), int(mat.shape[0])



class DuplicateCounter:
    """
    不丢弃重复分子，而是记录每个分子的生成次数及最优指标。

    与 DuplicateFilter 的关键区别：
    - 训练集分子仍然跳过（不纳入生成候选）
    - 所有通过化学验证的非训练集分子均被记录
    - 维护 SMILES → {metrics, count, first_nll, best_nll} 映射
    """

    def __init__(self, training_smiles: List[str]):
        self.training_smiles_set = set(training_smiles)
        self.molecules: Dict[str, dict] = {}
        self.total_attempts = 0
        self.training_hits = 0

    def record(self, smiles: str, metrics: dict) -> str:
        """
        记录一个分子生成事件。

        Args:
            smiles: 规范化 SMILES
            metrics: 该次生成的所有指标字典

        Returns:
            'training'  - 命中训练集，不记录
            'new'       - 首次见到的新分子
            'repeat'    - 已出现过的分子
        """
        self.total_attempts += 1

        if smiles in self.training_smiles_set:
            self.training_hits += 1
            return 'training'

        _MAX_NLL_HISTORY = 200

        if smiles not in self.molecules:
            entry = dict(metrics)
            entry['generation_count'] = 1
            entry['first_occurrence_attempt'] = self.total_attempts
            entry['_all_nlls'] = [metrics.get('Generative_NLL', None)]
            entry['_best_nll'] = metrics.get('Generative_NLL', None)
            self.molecules[smiles] = entry
            return 'new'
        else:
            entry = self.molecules[smiles]
            entry['generation_count'] += 1
            current_nll = metrics.get('Generative_NLL', None)
            if len(entry['_all_nlls']) < _MAX_NLL_HISTORY:
                entry['_all_nlls'].append(current_nll)

            if current_nll is not None:
                best = entry['_best_nll']
                if best is None or current_nll < best:
                    entry['_best_nll'] = current_nll
                    for key in ['Generative_NLL', 'Perplexity', 'Micro_Prob_Score',
                                'Token_Conf_Mean', 'Token_Conf_Std', 'Token_Conf_CV']:
                        if key in metrics:
                            entry[key] = metrics[key]
                    if 'SELFIES' in metrics:
                        entry['SELFIES'] = metrics['SELFIES']
            return 'repeat'

    @property
    def unique_count(self) -> int:
        return len(self.molecules)

    @property
    def total_generated(self) -> int:
        """所有非训练集分子的总生成次数（含重复）"""
        return sum(entry['generation_count'] for entry in self.molecules.values())

    def get_duplicate_rate(self) -> float:
        if self.total_generated == 0:
            return 0.0
        return 100.0 * (self.total_generated - self.unique_count) / self.total_generated

    def get_statistics(self) -> dict:
        return {
            'total_attempts': self.total_attempts,
            'training_hits': self.training_hits,
            'unique_molecules': self.unique_count,
            'total_generated': self.total_generated,
            'duplicate_rate': self.get_duplicate_rate(),
            'avg_repetitions': self.total_generated / max(1, self.unique_count),
        }

    def _items_to_dataframe(self, items) -> pd.DataFrame:
        """将 (smiles, entry) 列表转为 DataFrame（内部方法，供增量保存使用）。"""
        rows = []
        for smiles, entry in items:
            row = {k: v for k, v in entry.items() if not k.startswith('_')}
            row['SMILES'] = smiles
            nlls = [x for x in entry.get('_all_nlls', []) if x is not None and np.isfinite(x)]
            if len(nlls) >= 2:
                row['NLL_Repeat_Std'] = float(np.std(nlls))
                row['NLL_Repeat_CV'] = float(np.std(nlls) / (abs(np.mean(nlls)) + 1e-8))
            else:
                row['NLL_Repeat_Std'] = None
                row['NLL_Repeat_CV'] = None
            rows.append(row)
        return pd.DataFrame(rows)

    def to_dataframe(self) -> pd.DataFrame:
        """将聚合后的分子数据转为 DataFrame，移除内部字段。"""
        return self._items_to_dataframe(self.molecules.items())



def compare_rankings(df: pd.DataFrame, top_n_list: List[int] = None) -> dict:
    """
    比较两种排序方式的差异。

    排序1: Micro_Prob_Score 降序（NLL 最优）
    排序2: generation_count 降序（被生成次数最多）

    Returns:
        包含重叠率、秩相关性等指标的字典
    """
    if top_n_list is None:
        top_n_list = [10, 20, 50, 100, 200, 500]

    df = df.dropna(subset=['Micro_Prob_Score', 'generation_count']).copy()
    if len(df) < 2:
        return {'error': '分子数量不足，无法比较'}

    n_total = len(df)

    df_micro = df.sort_values('Micro_Prob_Score', ascending=False).reset_index(drop=True)
    df_micro['rank_micro'] = range(1, n_total + 1)
    df_count = df.sort_values('generation_count', ascending=False).reset_index(drop=True)
    df_count['rank_count'] = range(1, n_total + 1)

    spearman_r, spearman_p = scipy.stats.spearmanr(df['Micro_Prob_Score'], df['generation_count'])
    kendall_tau, kendall_p = scipy.stats.kendalltau(df['Micro_Prob_Score'], df['generation_count'])

    overlap_results = {}
    for top_n in top_n_list:
        if top_n > n_total:
            continue
        micro_top_smiles = set(df_micro.head(top_n)['SMILES'])
        count_top_smiles = set(df_count.head(top_n)['SMILES'])
        intersection = micro_top_smiles & count_top_smiles
        overlap_results[f'Top{top_n}'] = {
            'intersection': len(intersection),
            'overlap_rate': len(intersection) / top_n,
            'jaccard': len(intersection) / len(micro_top_smiles | count_top_smiles),
        }

    top10_micro = df_micro.head(10)[['SMILES', 'Micro_Prob_Score', 'generation_count', 'Family_Tag']].to_dict('records')
    top10_count = df_count.head(10)[['SMILES', 'Micro_Prob_Score', 'generation_count', 'Family_Tag']].to_dict('records')

    if n_total >= 3:
        pearson_r, pearson_p = scipy.stats.pearsonr(df['generation_count'].astype(float),
                                                     df['Micro_Prob_Score'].astype(float))
    else:
        pearson_r, pearson_p = None, None

    return {
        'n_total': n_total,
        'spearman_r': float(spearman_r),
        'spearman_p': float(spearman_p),
        'kendall_tau': float(kendall_tau),
        'kendall_p': float(kendall_p),
        'pearson_r': float(pearson_r) if pearson_r is not None else None,
        'pearson_p': float(pearson_p) if pearson_p is not None else None,
        'overlap': overlap_results,
        'top10_micro_rank': top10_micro,
        'top10_count_rank': top10_count,
    }



def main():
    parser = argparse.ArgumentParser(
        description='分子生成对比实验：关掉去重，记录重复次数，比较两种优先级排序'
    )
    parser.add_argument('--checkpoint',
                        default='checkpoints/three_stage_vocab_expand_v1/stage3_irc_finetune/best_model.pt')
    parser.add_argument('--data_path', default='data/IRC_Detected.txt')
    parser.add_argument('--num_molecules', type=int, default=5000,
                        help='目标总生成次数（含重复，每次生成均保存；默认5000）')
    parser.add_argument('--max_attempts', type=int, default=50000000,
                        help='最大生成尝试次数上限')
    parser.add_argument('--temperature', type=float, default=0.95)
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--top_p', type=float, default=0.95)
    parser.add_argument('--repetition_penalty', type=float, default=1.25)
    parser.add_argument('--frequency_penalty', type=float, default=0.35)
    parser.add_argument('--no_repeat_ngram_size', type=int, default=3)
    parser.add_argument('--max_length', type=int, default=150)
    parser.add_argument('--parallel_batch', type=int, default=128)
    parser.add_argument('--use_amp', action='store_true')
    parser.add_argument('--fast_sampler', action='store_true',
                        help='使用向量化采样器（generate_parallel_fast）：逐序列采样分布与'
                             '默认实现一致，但随机数交错顺序不同，因此生成的具体分子不同')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--deterministic', dest='deterministic', action='store_true')
    parser.add_argument('--no_deterministic', dest='deterministic', action='store_false')
    parser.set_defaults(deterministic=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', default='generated_molecules_compare.csv')
    parser.add_argument('--output_comparison', default='comparison_report.txt')
    parser.add_argument('--output_dir', default='',
                        help='输出目录。所有输出文件（主数据/分片/报告/图片）均保存到此目录下。'
                             '如 --output_dir results_compare，默认为项目根目录')
    parser.add_argument('--chunk_size', type=int, default=2000,
                        help='每N次生成保存一个分片文件（默认2000，0=禁用分片保存）')
    parser.add_argument('--force_overwrite', action='store_true',
                        help='如果输出文件已存在则覆盖，否则自动添加时间戳避免覆盖')
    parser.add_argument('--disable_carbon_chain_limit', action='store_true')
    parser.add_argument('--carbon_chain_margin', type=int, default=1)
    parser.add_argument('--carbon_chain_max', type=int, default=0)
    parser.add_argument('--disable_metal_filter', action='store_true')
    parser.add_argument('--block_non_mg_metals', action='store_true')
    parser.add_argument('--disable_hard_filter', action='store_true')
    parser.add_argument('--hard_filter_buffer', type=int, default=0)
    parser.add_argument('--no_bare_atom_filter', action='store_true',
                        help='关闭裸原子过滤（裸原子=重原子数1且无隐氢，如 [C]、[C+]）')
    parser.add_argument('--no_detected_exact_filter', action='store_true',
                        help='关闭与已探测清单 canonical SMILES 精确重合过滤')
    parser.add_argument('--enable_guidance', action='store_true')
    parser.add_argument('--guidance_weight', type=float, default=1.0)
    parser.add_argument('--guidance_min_weight', type=float, default=0.2)
    parser.add_argument('--disable_contextual_guidance', action='store_true')

    args = parser.parse_args()

    args.checkpoint = resolve_existing_path(args.checkpoint)
    args.data_path = resolve_existing_path(args.data_path)
    args.output = resolve_output_path(args.output, base_dir=args.output_dir)
    args.output_comparison = resolve_output_path(args.output_comparison, base_dir=args.output_dir)
    set_seed(args.seed, deterministic=args.deterministic)
    device = torch.device(args.device)

    def _safe_output_path(path: str, force: bool) -> str:
        p = Path(path)
        if p.exists() and not force:
            timestamp = time.strftime('%Y%m%d_%H%M%S')
            new_path = str(p.parent / f"{p.stem}_{timestamp}{p.suffix}")
            print(f"  ⚠ 文件已存在: {path}")
            print(f"  → 自动重命名为: {new_path}")
            return new_path
        elif p.exists() and force:
            print(f"  ⚠ 文件已存在，--force_overwrite 已指定，将覆盖: {path}")
        return path

    args.output = _safe_output_path(args.output, args.force_overwrite)
    args.output_comparison = _safe_output_path(args.output_comparison, args.force_overwrite)

    print("\n" + "=" * 70)
    print("  分子生成 —— 每次生成均保存为独立行（含重复）")
    print("=" * 70)
    print(f"  目标总生成次数: {args.num_molecules}")
    print(f"  最大尝试次数:   {args.max_attempts}")
    print(f"  采样温度:       {args.temperature}")
    print(f"  确定性模式:     {'开' if args.deterministic else '关'}")
    print(f"  分片保存间隔:   {args.chunk_size} 次生成" if args.chunk_size > 0 else "  分片保存:     已禁用")
    print(f"  输出目录:       {args.output_dir or '(项目根目录)'}")
    print(f"  主输出文件:     {args.output}")
    print(f"  对比报告:       {args.output_comparison}")
    print("=" * 70)

    print("\n[1/8] 初始化SMILES规范化器...")
    normalizer = SMILESNormalizer()

    print("\n[2/8] 加载训练数据...")
    training_smiles = [s for s in (normalizer.normalize(s) for s in load_training_smiles(args.data_path)) if s]
    print(f"  训练集分子数: {len(training_smiles)}")

    detected_canonical = set()
    for _smi in training_smiles:
        _mol = Chem.MolFromSmiles(_smi)
        if _mol is not None:
            detected_canonical.add(Chem.MolToSmiles(_mol))
    filtered_bare_atom = 0
    filtered_detected_exact = 0

    print("\n[3/8] 构建宏观空间密度模型(基于训练集物理化学描述符)...")
    reference_mu, reference_cov, reference_count = build_reference_fcd_proxy_stats(training_smiles)

    hard_filter_enabled = not args.disable_hard_filter
    hard_filter_thresholds = build_reference_thresholds(training_smiles,
                                                        buffer=max(0, args.hard_filter_buffer))

    carbon_chain_limit_enabled = not args.disable_carbon_chain_limit
    carbon_chain_max_allowed = (args.carbon_chain_max if args.carbon_chain_max > 0
                                else infer_training_carbon_chain_max(training_smiles) + max(0, args.carbon_chain_margin))

    metal_filter_enabled = not args.disable_metal_filter
    allow_non_mg_metals = not args.block_non_mg_metals

    dup_counter = DuplicateCounter(training_smiles)
    evaluate_novelty = NoveltyAnalyzer(training_smiles)

    print("\n[4/8] 加载生成模型...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    vocab = checkpoint['vocab']
    model_type = checkpoint['model_type']
    model_args = checkpoint['args']

    sd = checkpoint['model_state_dict']
    real_embedding_dim = sd['embedding.weight'].shape[1]
    vocab_size = len(vocab)
    if model_type == 'transformer':
        real_hidden_dim = sd['transformer.layers.0.linear1.weight'].shape[0]
        real_num_layers = sum(1 for k in sd if k.startswith('transformer.layers.') and k.endswith('.linear1.weight'))
        real_num_heads = model_args.get('num_heads', 4)
        print(f"  ✓ 从权重推断: embedding_dim={real_embedding_dim}, hidden_dim={real_hidden_dim}, "
              f"num_layers={real_num_layers}, num_heads={real_num_heads}")
        model = TransformerGenerator(vocab_size,
                                     embedding_dim=real_embedding_dim,
                                     hidden_dim=real_hidden_dim,
                                     num_layers=real_num_layers,
                                     num_heads=real_num_heads,
                                     pad_idx=vocab['<PAD>'])
    else:
        real_hidden_dim = sd['lstm.layers.0.weight_hh_l0'].shape[1]
        print(f"  ✓ 从权重推断: embedding_dim={real_embedding_dim}, hidden_dim={real_hidden_dim}")
        model = LSTMGenerator(vocab_size,
                              embedding_dim=real_embedding_dim,
                              hidden_dim=real_hidden_dim,
                              pad_idx=vocab['<PAD>'])

    model.load_state_dict(sd)
    model = model.to(device)
    tokenizer = SELFIESTokenizer(vocab)
    generator = MoleculeGenerator(model, tokenizer, device=device)
    guidance_config = build_guidance_config(args, vocab=vocab, checkpoint=checkpoint)

    print(f"\n[5/8] 开始生成 (并行批次={args.parallel_batch}, AMP={'开' if args.use_amp else '关'})...")
    print(f"  ★ 每次生成均保存为独立行（含重复），目标总生成次数: {args.num_molecules}")

    gen_start_time = time.time()
    last_report_time = gen_start_time
    last_report_saved = 0

    pbar = tqdm(total=args.num_molecules, desc="Total generations")
    chunk_idx = 0
    generations_saved = 0
    pending_rows: list = []

    raw_samples = 0
    while generations_saved < args.num_molecules and raw_samples < args.max_attempts:
        batch_size = min(args.parallel_batch,
                         args.num_molecules - generations_saved + args.parallel_batch // 4)

        _gen_fn = (generator.generate_parallel_fast if args.fast_sampler
                   else generator.generate_parallel)
        generation_output = _gen_fn(
            max_length=args.max_length, temperature=args.temperature,
            num_molecules=batch_size, parallel_batch=args.parallel_batch,
            guidance_config=guidance_config, top_k=args.top_k, top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            frequency_penalty=args.frequency_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            return_token_probs=True, use_amp=args.use_amp,
        )

        for item in generation_output:
            if generations_saved >= args.num_molecules:
                break
            if raw_samples >= args.max_attempts:
                break
            raw_samples += 1

            if isinstance(item, tuple) and len(item) == 3:
                selfies_str, seq_nll, token_log_probs = item
            elif isinstance(item, tuple) and len(item) == 2:
                selfies_str, seq_nll = item
                token_log_probs = []
            else:
                selfies_str, seq_nll = item, None
                token_log_probs = []

            smiles_raw = selfies_to_smiles(selfies_str)
            if not smiles_raw:
                continue

            smiles_normalized = normalizer.normalize(smiles_raw)
            if not smiles_normalized:
                continue

            validation = validate_molecule_chemistry(smiles_normalized)
            if not validation['valid']:
                continue

            mol = validation['mol']

            if (not args.no_bare_atom_filter) and is_bare_atom_mol(mol):
                filtered_bare_atom += 1
                continue
            if (not args.no_detected_exact_filter) and Chem.MolToSmiles(mol) in detected_canonical:
                filtered_detected_exact += 1
                continue

            chain_len = get_smiles_carbon_chain_length(smiles_normalized)
            if carbon_chain_limit_enabled and chain_len > carbon_chain_max_allowed:
                continue

            base_features = compute_filter_features(mol)
            if hard_filter_enabled:
                hard_filter_result = apply_hard_filter(base_features, hard_filter_thresholds)
                base_features.update(hard_filter_result)
                if hard_filter_result['Filter_Action'] == 'reject':
                    continue
            else:
                base_features.update(
                    {'Filter_Action': 'keep', 'Risk_Level': 'low', 'Forbidden_Element_Combo': False})

            metal_review = (review_metal_candidate(mol, allow_non_mg_metals=allow_non_mg_metals)
                            if metal_filter_enabled
                            else {'passed': True, 'status': 'skip', 'reason': '', 'metal_symbols': ''})
            if not metal_review['passed']:
                continue

            mol_vec = descriptor_vector_from_mol(mol)
            macro_density_score, macro_maha = compute_macro_density_stats(mol_vec, reference_mu, reference_cov)

            if seq_nll is not None and np.isfinite(seq_nll):
                safe_nll = float(np.clip(max(seq_nll, 0.0), 0.0, 50.0))
                micro_prob_score = float(np.exp(-safe_nll))
                perplexity = float(np.exp(safe_nll))
                if token_log_probs and len(token_log_probs) >= 2:
                    token_probs = [float(np.exp(lp)) for lp in token_log_probs]
                    token_conf_std = float(np.std(token_probs))
                    token_conf_cv = float(token_conf_std / (np.mean(token_probs) + 1e-8))
                    token_conf_mean = float(np.mean(token_probs))
                else:
                    token_conf_std = None
                    token_conf_cv = None
                    token_conf_mean = None
            else:
                micro_prob_score = None
                perplexity = None
                token_conf_std = None
                token_conf_cv = None
                token_conf_mean = None

            current_metrics = {
                'SELFIES': selfies_str,
                'Carbon_Chain_Length': chain_len,
                'Metal_Symbols': metal_review['metal_symbols'],
                **base_features,
                'Macro_Density_Score': macro_density_score,
                'Macro_Mahalanobis_Distance': macro_maha,
                'Generative_NLL': seq_nll,
                'Perplexity': perplexity,
                'Micro_Prob_Score': micro_prob_score,
                'Token_Conf_Mean': token_conf_mean,
                'Token_Conf_Std': token_conf_std,
                'Token_Conf_CV': token_conf_cv,
                'Valid': True,
                'Reason': 'OK',
            }

            dup_counter.record(smiles_normalized, current_metrics)

            row = dict(current_metrics)
            row['SMILES'] = smiles_normalized
            row['generation_index'] = generations_saved + 1
            pending_rows.append(row)
            generations_saved += 1
            pbar.update(1)

            if args.chunk_size > 0 and len(pending_rows) >= args.chunk_size:
                chunk_idx += 1
                chunk_start = generations_saved - len(pending_rows) + 1
                chunk_end = generations_saved
                chunk_file = str(args.output).replace('.csv', f'_part_{chunk_idx:04d}.csv')
                os.makedirs(os.path.dirname(chunk_file) or '.', exist_ok=True)

                chunk_df = pd.DataFrame(pending_rows)
                chunk_df.to_csv(chunk_file, index=False)

                pbar.write(
                    f"  💾 分片保存: {chunk_file} "
                    f"(生成 #{chunk_start}–#{chunk_end}, 共 {len(chunk_df)} 行)"
                )
                pending_rows.clear()
                gc.collect()

        if generations_saved - last_report_saved >= 500:
            now = time.time()
            elapsed = now - last_report_time
            speed = (generations_saved - last_report_saved) / elapsed if elapsed > 0 else 0
            stats = dup_counter.get_statistics()
            pbar.write(
                f"\n[进度] 已保存: {generations_saved}/{args.num_molecules} | "
                f"唯一分子: {stats['unique_molecules']} | "
                f"重复率: {stats['duplicate_rate']:.1f}% | "
                f"速度: {speed:.1f} gen/s"
            )
            last_report_time = now
            last_report_saved = generations_saved

    if pending_rows:
        chunk_idx += 1
        chunk_start = generations_saved - len(pending_rows) + 1
        chunk_end = generations_saved
        chunk_file = str(args.output).replace('.csv', f'_part_{chunk_idx:04d}.csv')
        os.makedirs(os.path.dirname(chunk_file) or '.', exist_ok=True)
        chunk_df = pd.DataFrame(pending_rows)
        chunk_df.to_csv(chunk_file, index=False)
        print(f"  💾 残余批次保存: {chunk_file} (生成 #{chunk_start}–#{chunk_end}, 共 {len(chunk_df)} 行)")
        pending_rows.clear()

    pbar.close()

    total_elapsed = time.time() - gen_start_time
    stats = dup_counter.get_statistics()
    print(f"\n{'=' * 70}")
    print(f"  生成完成!")
    print(f"  总耗时:            {total_elapsed / 60:.1f} min")
    print(f"  实际保存行数:      {generations_saved}")
    print(f"  唯一分子数:        {stats['unique_molecules']}")
    print(f"  总生成(含重复):    {stats['total_generated']}")
    print(f"  重复率:            {stats['duplicate_rate']:.2f}%")
    print(f"  平均重复次数:      {stats['avg_repetitions']:.2f}x")
    print(f"  过滤-裸原子:        {filtered_bare_atom}")
    print(f"  过滤-已探测精确重合: {filtered_detected_exact}")
    print(f"{'=' * 70}")

    print(f"\n[6/8] 构建结果数据 & 新颖性分析...")
    result_df = dup_counter.to_dataframe()

    valid_smiles = result_df['SMILES'].tolist()
    novelty_df = evaluate_novelty.analyze_batch(valid_smiles)
    result_df = result_df.merge(
        novelty_df[['SMILES', 'novelty_level', 'max_similarity', 'mean_similarity']],
        on='SMILES', how='left'
    )

    print(f"\n[7/8] 对比两种排序方式...")

    comparison = compare_rankings(result_df)

    df_by_micro = result_df.sort_values('Micro_Prob_Score', ascending=False).reset_index(drop=True)
    df_by_count = result_df.sort_values('generation_count', ascending=False).reset_index(drop=True)

    base_cols = ['SMILES', 'SELFIES', 'generation_count', 'novelty_level',
                 'Generative_NLL', 'Perplexity', 'Micro_Prob_Score',
                 'Token_Conf_Mean', 'Token_Conf_Std', 'Token_Conf_CV',
                 'Macro_Density_Score', 'Macro_Mahalanobis_Distance',
                 'max_similarity', 'mean_similarity', 'Carbon_Chain_Length',
                 'Family_Tag']
    extra_cols = ['NLL_Repeat_Std', 'NLL_Repeat_CV',
                  'Net_Charge', 'Abs_Net_Charge', 'Charged_Atom_Count',
                  'Fragment_Count', 'Filter_Action', 'Risk_Level']
    all_cols = base_cols + [c for c in extra_cols if c in result_df.columns]

    result_df_sorted = result_df.sort_values('generation_count', ascending=False)
    result_df_sorted[all_cols].to_csv(args.output, index=False)
    print(f"  ✓ 完整数据已保存 → {args.output}")

    top100_micro_path = str(args.output).replace('.csv', '_top100_by_micro.csv')
    df_by_micro.head(100)[all_cols].to_csv(top100_micro_path, index=False)
    print(f"  ✓ Micro_Prob_Score Top100 → {top100_micro_path}")

    top100_count_path = str(args.output).replace('.csv', '_top100_by_count.csv')
    df_by_count.head(100)[all_cols].to_csv(top100_count_path, index=False)
    print(f"  ✓ generation_count Top100 → {top100_count_path}")

    print(f"\n[8/8] 生成对比报告...")

    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("  分子生成优先级排序对比报告")
    report_lines.append("=" * 70)
    report_lines.append(f"  生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"  唯一分子总数: {comparison.get('n_total', 'N/A')}")
    report_lines.append("")

    report_lines.append("─" * 70)
    report_lines.append("  1. 秩相关性分析")
    report_lines.append("─" * 70)
    report_lines.append(f"  Spearman ρ = {comparison.get('spearman_r', 'N/A'):.4f}  "
                        f"(p = {comparison.get('spearman_p', 'N/A'):.2e})")
    report_lines.append(f"  Kendall τ  = {comparison.get('kendall_tau', 'N/A'):.4f}  "
                        f"(p = {comparison.get('kendall_p', 'N/A'):.2e})")
    if comparison.get('pearson_r') is not None:
        report_lines.append(f"  Pearson r  = {comparison['pearson_r']:.4f}  "
                            f"(p = {comparison['pearson_p']:.2e})")
    report_lines.append("")

    r = comparison.get('spearman_r', 1.0)
    if r is not None and r > 0.9:
        report_lines.append("  ★ 解读: 两种排序高度一致 (ρ > 0.9)，重复率排序与 NLL 排序几乎等价。")
    elif r is not None and r > 0.7:
        report_lines.append("  ★ 解读: 两种排序强相关 (ρ > 0.7)，重复率可粗略替代 NLL。")
    elif r is not None and r > 0.4:
        report_lines.append("  ★ 解读: 两种排序中等相关 (ρ > 0.4)，存在不可忽略的排序分歧。")
    elif r is not None:
        report_lines.append("  ★ 解读: 两种排序相关性较弱 (ρ < 0.4)，重复率与 NLL 给出显著不同的优先级。")
    report_lines.append("")

    report_lines.append("─" * 70)
    report_lines.append("  2. Top-N 重叠分析")
    report_lines.append("─" * 70)
    report_lines.append(f"  {'Top-N':<10} {'交集':<8} {'重叠率':<10} {'Jaccard':<10}")
    report_lines.append("  " + "-" * 38)
    for name, val in comparison.get('overlap', {}).items():
        report_lines.append(
            f"  {name:<10} {val['intersection']:<8} {val['overlap_rate']:.3f}     {val['jaccard']:.3f}"
        )
    report_lines.append("")

    report_lines.append("─" * 70)
    report_lines.append("  3. Micro_Prob_Score 排序 Top 10")
    report_lines.append("─" * 70)
    for i, m in enumerate(comparison.get('top10_micro_rank', []), 1):
        report_lines.append(
            f"  #{i:<2} {m['SMILES'][:50]:<52} "
            f"Micro={m['Micro_Prob_Score']:.6f}  count={m['generation_count']}"
        )

    report_lines.append("")
    report_lines.append("─" * 70)
    report_lines.append("  4. generation_count 排序 Top 10")
    report_lines.append("─" * 70)
    for i, m in enumerate(comparison.get('top10_count_rank', []), 1):
        report_lines.append(
            f"  #{i:<2} {m['SMILES'][:50]:<52} "
            f"count={m['generation_count']}  Micro={m['Micro_Prob_Score']:.6f}"
        )

    report_lines.append("")
    report_lines.append("─" * 70)
    report_lines.append("  5. 重复率分布统计")
    report_lines.append("─" * 70)
    if 'generation_count' in result_df.columns:
        counts = result_df['generation_count']
        report_lines.append(f"  生成次数范围: {counts.min()} – {counts.max()}")
        report_lines.append(f"  均值: {counts.mean():.2f}  |  中位数: {counts.median():.0f}")
        report_lines.append(f"  只生成1次的分子: {(counts == 1).sum()} "
                            f"({100 * (counts == 1).sum() / len(counts):.1f}%)")
        report_lines.append(f"  生成≥5次的分子:  {(counts >= 5).sum()} "
                            f"({100 * (counts >= 5).sum() / len(counts):.1f}%)")
        report_lines.append(f"  生成≥10次的分子: {(counts >= 10).sum()} "
                            f"({100 * (counts >= 10).sum() / len(counts):.1f}%)")

    report_lines.append("")
    report_lines.append("=" * 70)
    report_lines.append("  报告结束")
    report_lines.append("=" * 70)

    report_text = "\n".join(report_lines)
    print(report_text)

    with open(args.output_comparison, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"\n✓ 对比报告已保存 → {args.output_comparison}")

    print("\n生成 Top 分子结构可视化...")
    try:
        top_vis_n = min(24, len(df_by_micro))
        top_df_vis = df_by_micro.head(top_vis_n)

        mols_to_draw = []
        legends = []
        for _, row in top_df_vis.iterrows():
            try:
                mol = Chem.MolFromSmiles(row['SMILES'])
                if mol is None:
                    continue
                AllChem.Compute2DCoords(mol)
                mols_to_draw.append(mol)
                legends.append(
                    f"cnt={row['generation_count']} | "
                    f"μ={row['Micro_Prob_Score']:.4f}"
                )
            except:
                continue

        if mols_to_draw:
            img = Draw.MolsToGridImage(mols_to_draw, molsPerRow=6, subImgSize=(250, 250),
                                       legends=legends)
            img_path = resolve_output_path('compare_molecules_visualization.png', base_dir=args.output_dir)
            img.save(img_path)
            print(f"✓ 分子结构网格图已生成 → {img_path}")
    except Exception as e:
        print(f"⚠ 可视化跳过: {e}")

    print("\n" + "=" * 70)
    print("  生成全部完成！")
    print(f"  聚合数据文件:  {args.output}")
    print(f"  对比报告:      {args.output_comparison}")
    if args.chunk_size > 0:
        chunk_pattern = str(args.output).replace('.csv', '_part_*.csv')
        print(f"  分片文件:      {chunk_pattern}")
        print(f"  (共 {chunk_idx} 个分片，每 {args.chunk_size} 次生成保存一个)")
    print("=" * 70)


if __name__ == '__main__':
    main()
