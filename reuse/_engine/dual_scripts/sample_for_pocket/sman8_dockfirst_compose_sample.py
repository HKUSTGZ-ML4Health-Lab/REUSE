import argparse
import ctypes
import faulthandler
import glob
import itertools
import json
import math
import os
import pickle
import shutil
import sys
import time
from copy import deepcopy

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
faulthandler.enable()



from torch_geometric.data import Batch
from torch_geometric.transforms import Compose

import utils.misc as misc
import utils.transforms as trans
from datasets.pl_data import ProteinLigandData, torchify_dict, FOLLOW_BATCH
from models.molopt_score_model_v12q2 import ScorePosNet3D
from scripts.sample_diffusion_v12q2 import sman_compose_sample_diffusion_ligand
from utils.data import PDBProtein
from utils import reconstruct
from utils.project_paths import case_for_idx, shared_path
from utils.evaluation import scoring_func
from utils.evaluation.docking_vina import VinaDockingTask
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from llm_prior.family_policy import build_pair_summary, family_fields_to_latent_dims
from llm_prior.schemas import PROGRAM_FIELD_NAMES
from llm_prior.local_edit_policy import (
    apply_edit_directive,
    build_exploit_edit_payload,
    build_local_edit_payload,
    build_molecule_exploit_payload,
    build_v10_molecule_mutation_payload,
    build_v10_1_molecule_action_payload,
    build_v10_2_action_rank_payload,
    build_teacher_edit_payload,
    build_v9_molecule_mutation_payload,
    call_exploit_edit,
    call_local_edit,
    call_molecule_exploit,
    call_v10_molecule_mutation,
    call_v10_1_molecule_action,
    call_v10_2_action_rank,
    call_teacher_edit,
    call_v9_molecule_mutation,
    default_mutation_scale_for_fields,
    directive_fields,
    directive_freeze_fields,
    filter_local_edit_candidate,
)
from llm_prior.molecule_edit_factory import (
    build_action_catalog,
    build_rankable_action_catalog,
    build_rule_action_proposals,
    generate_products_from_action,
)
from llm_prior.challenger_surrogate import (
    fit_surrogate_from_history,
    score_candidate_record,
)
from llm_prior.challenger_delta_surrogate import (
    fit_delta_surrogate_from_history,
    score_delta_candidate_record,
)
from llm_prior.edit_memory import append_edit_memory_records, retrieve_edit_memory
from scripts.sman9_memory_bias import rank_lane_proposals


V4_PROGRAM_DELTA_LIMITS = {
    'start_t': 6.0,
    'prior_blend': 0.015,
    'temporal_noise_scale': 0.004,
    'temporal_noise_mid': 0.06,
    'temporal_noise_late': 0.03,
    'temporal_noise_conflict_mid': 0.05,
    'temporal_noise_conflict_late': 0.03,
    'temporal_noise_anchor_early': 0.08,
}

V6_MAIN_ELITE_DEFAULT_TOPK = 3



def pdb_to_pocket_data(pdb_path):
    pocket_dict = PDBProtein(pdb_path).to_dict_atom()
    data = ProteinLigandData.from_protein_ligand_dicts(
        protein_dict=torchify_dict(pocket_dict),
        ligand_dict={
            'element': torch.empty([0], dtype=torch.long),
            'pos': torch.empty([0, 3], dtype=torch.float),
            'atom_feature': torch.empty([0, 8], dtype=torch.float),
            'bond_index': torch.empty([2, 0], dtype=torch.long),
            'bond_type': torch.empty([0], dtype=torch.long),
        }
    )
    return data


def load_alignment_transform(save_dir, device):
    del save_dir
    return torch.eye(3, device=device), torch.zeros(3, device=device)


def summarize_sman_logs(logs):
    if not logs:
        return
    sample_log = logs[0] if isinstance(logs, list) else logs
    authority = sample_log.get('authority', [])
    align = sample_log.get('align', [])
    prewarm = sample_log.get('prewarm_conflict', [])

    if prewarm:
        print('[SMAN Summary] prewarm conflict head:', [round(x, 6) for x in prewarm[:5]])
        print('[SMAN Summary] prewarm conflict tail:', [round(x, 6) for x in prewarm[-5:]])
    if authority:
        preview = authority[:3] + authority[-3:] if len(authority) > 6 else authority
        print('[SMAN Summary] authority preview:')
        for item in preview:
            print(
                f"  t={item['t']:04d} wA={item['w_a']:.4f} wB={item['w_b']:.4f} "
                f"tau={item['tau']:.5f} beta={item.get('authority_blend_beta', 0.0):.4f} "
                f"normA={item['norm_a']:.4f} normB={item['norm_b']:.4f} fallback={item.get('fallback_triggered', False)}"
            )
    if align:
        preview = align[:3] + align[-3:] if len(align) > 6 else align
        print('[SMAN Summary] align preview:')
        for item in preview:
            print(
                f"  t={item['t']:04d} loss={item['loss']:.6f} "
                f"rot_norm={item['rot_norm']:.4f} shift_norm={item['shift_norm']:.4f} "
                f"accepted={item.get('pose_accepted', False)}"
            )


def rank_sman_candidates(model, data_1, data_2, pred_pos_list, pred_v_list, mol_list, device, batch_size=8,
                         target_atom_count=None, chem_balance=None):
    valid_entries = []
    for idx, (pred_pos, pred_v, mol) in enumerate(zip(pred_pos_list, pred_v_list, mol_list)):
        if mol is None:
            continue
        valid_entries.append((idx, pred_pos, pred_v, mol))
    if not valid_entries:
        return []

    scores = {}
    for start in range(0, len(valid_entries), batch_size):
        chunk = valid_entries[start:start + batch_size]
        n_data = len(chunk)
        batch_1 = Batch.from_data_list([data_1.clone() for _ in range(n_data)], follow_batch=FOLLOW_BATCH).to(device)
        batch_2 = Batch.from_data_list([data_2.clone() for _ in range(n_data)], follow_batch=FOLLOW_BATCH).to(device)
        ligand_num_atoms = [entry[1].shape[0] for entry in chunk]
        batch_ligand = torch.repeat_interleave(torch.arange(n_data, device=device), torch.tensor(ligand_num_atoms, device=device))
        ligand_pos = torch.cat([torch.as_tensor(entry[1], device=device, dtype=batch_1.protein_pos.dtype) for entry in chunk], dim=0)
        ligand_v = torch.cat([torch.as_tensor(entry[2], device=device, dtype=torch.long) for entry in chunk], dim=0)
        t = torch.zeros(n_data, dtype=torch.long, device=device)
        with torch.no_grad():
            preds_1 = model(
                protein_pos=batch_1.protein_pos,
                protein_v=batch_1.protein_atom_feature.float(),
                batch_protein=batch_1.protein_element_batch,
                init_ligand_pos=ligand_pos,
                init_ligand_v=ligand_v,
                batch_ligand=batch_ligand,
                time_step=t,
            )
            preds_2 = model(
                protein_pos=batch_2.protein_pos,
                protein_v=batch_2.protein_atom_feature.float(),
                batch_protein=batch_2.protein_element_batch,
                init_ligand_pos=ligand_pos,
                init_ligand_v=ligand_v,
                batch_ligand=batch_ligand,
                time_step=t,
            )
        offset = 0
        for local_idx, (global_idx, pred_pos_i, _, mol) in enumerate(chunk):
            n_atoms = ligand_num_atoms[local_idx]
            pos_slice = slice(offset, offset + n_atoms)
            offset += n_atoms
            pos_tensor = ligand_pos[pos_slice]
            pred1 = preds_1['pred_ligand_pos'][pos_slice]
            pred2 = preds_2['pred_ligand_pos'][pos_slice]
            delta_a = float((pred1 - pos_tensor).pow(2).sum(dim=-1).sqrt().mean().detach().cpu())
            delta_b = float((pred2 - pos_tensor).pow(2).sum(dim=-1).sqrt().mean().detach().cpu())
            disagreement = float((pred1 - pred2).pow(2).sum(dim=-1).sqrt().mean().detach().cpu())
            balance_gap = abs(delta_a - delta_b)
            worst_delta = max(delta_a, delta_b)
            chem_stats = summarize_molecule_desirability(mol, chem_balance)
            score = (
                -(worst_delta + 0.50 * disagreement + 0.30 * chem_stats['atom_penalty'])
                + 0.28 * float(chem_stats['qed'])
                + 0.18 * float(chem_stats['sa'])
                + float(chem_balance.get('rank_weight', 0.0)) * float(chem_stats['chem_balance_score'])
            )
            scores[global_idx] = {
                'selection_score': score,
                'delta_a': delta_a,
                'delta_b': delta_b,
                'worst_delta': worst_delta,
                'balance_gap': balance_gap,
                'disagreement': disagreement,
                'atom_penalty': float(chem_stats['atom_penalty']),
                'qed': float(chem_stats['qed']),
                'sa': float(chem_stats['sa']),
                'lipinski': int(chem_stats['lipinski']),
                'mw': float(chem_stats['mw']),
                'tpsa': float(chem_stats['tpsa']),
                'largest_ring': int(chem_stats['largest_ring']),
                'macrocycle_count': int(chem_stats['macrocycle_count']),
                'bridgehead_count': int(chem_stats['bridgehead_count']),
                'spiro_count': int(chem_stats['spiro_count']),
                'chem_balance_score': float(chem_stats['chem_balance_score']),
            }
    ranked = sorted(scores.items(), key=lambda kv: kv[1]['selection_score'], reverse=True)
    return ranked


def load_anchor_prior(save_dir, device):
    anchor_path = os.path.join(save_dir, 'anchor_mol_1_transformed.sdf')
    if not os.path.exists(anchor_path):
        return None
    mol = Chem.SDMolSupplier(anchor_path, removeHs=False)[0]
    if mol is None:
        return None
    conf = mol.GetConformer()
    pos = np.asarray(conf.GetPositions(), dtype=np.float32)
    return torch.as_tensor(pos, device=device, dtype=torch.float32)


def _percentile_or_none(values, q):
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def load_sdf_reference_stats(sdf_dir):
    sdf_paths = sorted(glob.glob(os.path.join(sdf_dir, '*.sdf')))
    if not sdf_paths:
        return None

    atom_counts = []
    heavy_atoms = []
    mol_weights = []
    tpsa_values = []
    largest_rings = []
    logp_values = []
    hetero_ratios = []
    element_counter = {}

    for sdf_path in sdf_paths:
        mol = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            continue
        ring_sizes = [len(ring) for ring in mol.GetRingInfo().AtomRings()]
        atom_counts.append(int(mol.GetNumAtoms()))
        heavy_atoms.append(int(mol.GetNumHeavyAtoms()))
        mol_weights.append(float(Descriptors.ExactMolWt(mol)))
        tpsa_values.append(float(rdMolDescriptors.CalcTPSA(mol)))
        logp_values.append(float(Descriptors.MolLogP(mol)))
        largest_rings.append(int(max(ring_sizes) if ring_sizes else 0))
        atoms = list(mol.GetAtoms())
        hetero_atoms = sum(1 for atom in atoms if atom.GetAtomicNum() not in (1, 6))
        hetero_ratios.append(float(hetero_atoms / max(len(atoms), 1)))
        for atom in atoms:
            symbol = atom.GetSymbol()
            element_counter[symbol] = element_counter.get(symbol, 0) + 1

    if not atom_counts:
        return None

    atom_counts_sorted = sorted(atom_counts)
    heavy_atoms_sorted = sorted(heavy_atoms)
    mid_idx = len(atom_counts_sorted) // 2
    total_atoms = max(sum(element_counter.values()), 1)
    return {
        'count': int(len(atom_counts_sorted)),
        'atom_mean': float(np.mean(atom_counts_sorted)),
        'atom_median': int(atom_counts_sorted[mid_idx]),
        'atom_p25': int(round(_percentile_or_none(atom_counts_sorted, 25) or atom_counts_sorted[mid_idx])),
        'atom_p75': int(round(_percentile_or_none(atom_counts_sorted, 75) or atom_counts_sorted[mid_idx])),
        'heavy_mean': float(np.mean(heavy_atoms_sorted)),
        'heavy_median': int(heavy_atoms_sorted[len(heavy_atoms_sorted) // 2]),
        'mw_mean': float(np.mean(mol_weights)),
        'mw_p25': float(_percentile_or_none(mol_weights, 25) or np.mean(mol_weights)),
        'mw_p75': float(_percentile_or_none(mol_weights, 75) or np.mean(mol_weights)),
        'tpsa_mean': float(np.mean(tpsa_values)),
        'tpsa_p25': float(_percentile_or_none(tpsa_values, 25) or np.mean(tpsa_values)),
        'tpsa_p75': float(_percentile_or_none(tpsa_values, 75) or np.mean(tpsa_values)),
        'largest_ring_mean': float(np.mean(largest_rings)),
        'largest_ring_p25': float(_percentile_or_none(largest_rings, 25) or np.mean(largest_rings)),
        'largest_ring_p75': float(_percentile_or_none(largest_rings, 75) or np.mean(largest_rings)),
        'logp_mean': float(np.mean(logp_values)),
        'logp_p25': float(_percentile_or_none(logp_values, 25) or np.mean(logp_values)),
        'logp_p75': float(_percentile_or_none(logp_values, 75) or np.mean(logp_values)),
        'hetero_ratio_p25': float(_percentile_or_none(hetero_ratios, 25) or np.mean(hetero_ratios)),
        'hetero_ratio_mean': float(np.mean(hetero_ratios)),
        'hetero_ratio_p75': float(_percentile_or_none(hetero_ratios, 75) or np.mean(hetero_ratios)),
        'carbon_ratio': float(element_counter.get('C', 0) / total_atoms),
        'nitrogen_ratio': float(element_counter.get('N', 0) / total_atoms),
        'oxygen_ratio': float(element_counter.get('O', 0) / total_atoms),
        'sulfur_ratio': float(element_counter.get('S', 0) / total_atoms),
        'source_dir': os.path.abspath(sdf_dir),
    }


def load_anchor_intrinsic_summary(sdf_path):
    if not os.path.exists(sdf_path):
        return None
    mol = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    atoms = list(mol.GetAtoms())
    ring_sizes = [len(ring) for ring in mol.GetRingInfo().AtomRings()]
    hetero_atoms = sum(1 for atom in atoms if atom.GetAtomicNum() not in (1, 6))
    return {
        'anchor_atom_count': int(mol.GetNumAtoms()),
        'anchor_heavy_atom_count': int(mol.GetNumHeavyAtoms()),
        'anchor_mw': float(Descriptors.ExactMolWt(mol)),
        'anchor_tpsa': float(rdMolDescriptors.CalcTPSA(mol)),
        'anchor_logp': float(Descriptors.MolLogP(mol)),
        'anchor_largest_ring': int(max(ring_sizes) if ring_sizes else 0),
        'anchor_hetero_ratio': float(hetero_atoms / max(len(atoms), 1)),
    }


def count_pdb_atoms(pdb_path):
    if not os.path.exists(pdb_path):
        return 0
    count = 0
    with open(pdb_path, 'r', encoding='utf-8', errors='ignore') as handle:
        for line in handle:
            if line.startswith(('ATOM', 'HETATM')):
                count += 1
    return int(count)


def infer_pair_intrinsic_features_from_save_dir(save_dir):
    anchor_1 = load_anchor_intrinsic_summary(os.path.join(save_dir, 'anchor_mol_1.sdf'))
    anchor_2 = load_anchor_intrinsic_summary(os.path.join(save_dir, 'anchor_mol_2.sdf'))
    if anchor_1 is None or anchor_2 is None:
        return None
    anchors = [anchor_1, anchor_2]
    atom_values = [item['anchor_atom_count'] for item in anchors]
    heavy_values = [item['anchor_heavy_atom_count'] for item in anchors]
    mw_values = [item['anchor_mw'] for item in anchors]
    tpsa_values = [item['anchor_tpsa'] for item in anchors]
    logp_values = [item['anchor_logp'] for item in anchors]
    ring_values = [item['anchor_largest_ring'] for item in anchors]
    hetero_values = [item['anchor_hetero_ratio'] for item in anchors]
    pocket_atom_count_1 = count_pdb_atoms(os.path.join(save_dir, 'pocket_10A_1_transformed.pdb'))
    pocket_atom_count_2 = count_pdb_atoms(os.path.join(save_dir, 'pocket_10A_2.pdb'))
    atom_max = int(max(atom_values))
    atom_min = int(min(atom_values))
    ring_max = int(max(ring_values))
    tpsa_max = float(max(tpsa_values))
    tpsa_min = float(min(tpsa_values))
    mw_max = float(max(mw_values))
    logp_max = float(max(logp_values))
    hetero_ratio_max = float(max(hetero_values))
    hetero_ratio_min = float(min(hetero_values))
    return {
        'count': 2,
        'feature_source': 'pair_intrinsic_assets',
        'source_dir': os.path.abspath(save_dir),
        'anchor_summaries': [
            dict(anchor_1, anchor_name='anchor_mol_1.sdf'),
            dict(anchor_2, anchor_name='anchor_mol_2.sdf'),
        ],
        'anchor_atom_count': atom_max,
        'anchor_heavy_atom_count': int(max(heavy_values)),
        'anchor_mw': mw_max,
        'anchor_tpsa': tpsa_max,
        'anchor_logp': logp_max,
        'anchor_largest_ring': ring_max,
        'anchor_hetero_ratio': hetero_ratio_max,
        'atom_mean': float(np.mean(atom_values)),
        'atom_median': atom_max,
        'atom_p25': atom_min,
        'atom_p75': atom_max,
        'heavy_mean': float(np.mean(heavy_values)),
        'heavy_median': int(max(heavy_values)),
        'mw_mean': float(np.mean(mw_values)),
        'mw_p25': float(min(mw_values)),
        'mw_p75': mw_max,
        'tpsa_mean': float(np.mean(tpsa_values)),
        'tpsa_p25': tpsa_min,
        'tpsa_p75': tpsa_max,
        'largest_ring_mean': float(np.mean(ring_values)),
        'largest_ring_p25': float(min(ring_values)),
        'largest_ring_p75': float(ring_max),
        'logp_mean': float(np.mean(logp_values)),
        'logp_p25': float(min(logp_values)),
        'logp_p75': logp_max,
        'hetero_ratio_p25': hetero_ratio_min,
        'hetero_ratio_mean': hetero_ratio_max,
        'hetero_ratio_p75': hetero_ratio_max,
        'atom_max': atom_max,
        'mw_max': mw_max,
        'tpsa_max': tpsa_max,
        'tpsa_min': tpsa_min,
        'logp_max': logp_max,
        'ring_max': ring_max,
        'hetero_ratio_min': hetero_ratio_min,
        'hetero_ratio_max': hetero_ratio_max,
        'pocket_atom_count_1': pocket_atom_count_1,
        'pocket_atom_count_2': pocket_atom_count_2,
        'pocket_atom_max': int(max(pocket_atom_count_1, pocket_atom_count_2)),
        'pocket_atom_min': int(min(pocket_atom_count_1, pocket_atom_count_2)),
        'pocket_atom_gap': int(abs(pocket_atom_count_1 - pocket_atom_count_2)),
    }


def infer_intrinsic_profile(intrinsic_features):
    if intrinsic_features is None:
        return 'mix'
    hetero_ratio = float(intrinsic_features.get('hetero_ratio_max', intrinsic_features.get('hetero_ratio_mean', 0.0)))
    tpsa_max = float(intrinsic_features.get('tpsa_max', intrinsic_features.get('tpsa_p75', 0.0)))
    logp_max = float(intrinsic_features.get('logp_max', intrinsic_features.get('logp_p75', 0.0)))
    low_polarity = tpsa_max < 85.0
    low_hetero = hetero_ratio < 0.18
    very_low_hetero = hetero_ratio < 0.14
    hydrophobic = logp_max > 6.0
    polar_heavy = tpsa_max > 135.0 and hetero_ratio > 0.26
    if polar_heavy:
        return 'polar_mix'
    if low_polarity and very_low_hetero and hydrophobic:
        return 'hydro_midmix'
    if low_polarity and low_hetero:
        return 'lowmix'
    return 'mix'


def apply_intrinsic_guidance(args, intrinsic_features):
    if intrinsic_features is None:
        return None
    args.use_dualdiff_reference_size_prior = False
    args.use_dualdiff_reference_softcaps = False
    args.use_dualdiff_reference_atom_prior = False
    args.use_dualdiff_adaptive_guidance = False
    args.chem_mw_softcap = float(intrinsic_features.get('mw_max', args.chem_mw_softcap)) * 1.16
    args.chem_tpsa_softcap = float(intrinsic_features.get('tpsa_max', args.chem_tpsa_softcap)) * 1.18 + 7.0
    args.chem_logp_softcap = float(intrinsic_features.get('logp_max', args.chem_logp_softcap)) * 1.11 + 0.33
    args.chem_largest_ring_softcap = float(intrinsic_features.get('ring_max', args.chem_largest_ring_softcap)) + 1.0
    return {
        'profile': infer_intrinsic_profile(intrinsic_features),
        'mw_softcap': float(args.chem_mw_softcap),
        'tpsa_softcap': float(args.chem_tpsa_softcap),
        'logp_softcap': float(args.chem_logp_softcap),
        'largest_ring_softcap': float(args.chem_largest_ring_softcap),
    }


def get_reference_sdf_dirs(project_root, idx1, idx2):
    return [
        os.path.join(project_root, '..', 'official_idx0_repro', 'outputs', 'composition_score_sample', str(idx1), str(idx2), 'sdf'),
        os.path.join(project_root, 'outputs', 'composition_score', str(idx1), str(idx2), 'sdf'),
    ]


def infer_dualdiff_reference_stats(project_root, idx1, idx2):
    for sdf_dir in get_reference_sdf_dirs(project_root, idx1, idx2):
        stats = load_sdf_reference_stats(sdf_dir)
        if stats is not None:
            return stats
    return None


def infer_sampling_prior_num_atoms(anchor_atom_count, reference_stats, args):
    if anchor_atom_count is None or anchor_atom_count <= 0:
        return None
    if not args.use_dualdiff_reference_size_prior or reference_stats is None:
        return int(anchor_atom_count)

    mode = str(args.dualdiff_ref_size_mode)
    if mode == 'p25':
        base_count = int(reference_stats.get('atom_p25', reference_stats.get('atom_median', anchor_atom_count)))
    elif mode == 'p75':
        base_count = int(reference_stats.get('atom_p75', reference_stats.get('atom_median', anchor_atom_count)))
    elif mode == 'mean':
        base_count = int(round(reference_stats.get('atom_mean', anchor_atom_count)))
    else:
        base_count = int(reference_stats.get('atom_median', anchor_atom_count))

    adjusted = int(round(base_count * float(args.dualdiff_ref_atom_count_scale) + float(args.dualdiff_ref_atom_count_offset)))
    adjusted = max(int(args.dualdiff_ref_atom_count_min), adjusted)
    return int(min(int(anchor_atom_count), adjusted))


def apply_adaptive_dualdiff_guidance(args, reference_stats):
    if reference_stats is None or not bool(getattr(args, 'use_dualdiff_adaptive_guidance', False)):
        return None

    hetero_ratio = float(reference_stats.get('hetero_ratio_mean', 0.0))
    tpsa_p75 = float(reference_stats.get('tpsa_p75', 0.0))
    logp_p75 = float(reference_stats.get('logp_p75', 0.0))
    low_polarity = tpsa_p75 < 85.0
    low_hetero = hetero_ratio < 0.18
    very_low_hetero = hetero_ratio < 0.14
    hydrophobic = logp_p75 > 6.0
    polar_heavy = tpsa_p75 > 135.0 and hetero_ratio > 0.26

    profile = 'balanced'
    if polar_heavy:
        profile = 'polar_mix'
        args.dualdiff_ref_atom_prior_mode = 'closest_mol'
        args.dualdiff_ref_atom_prior_fraction = max(float(args.dualdiff_ref_atom_prior_fraction), 0.45)
        args.dualdiff_ref_tpsa_softcap_scale = max(float(args.dualdiff_ref_tpsa_softcap_scale), 1.32)
        args.dualdiff_ref_tpsa_softcap_bias = max(float(args.dualdiff_ref_tpsa_softcap_bias), 16.0)
        args.dualdiff_ref_logp_softcap_scale = min(float(args.dualdiff_ref_logp_softcap_scale), 1.02)
        args.dualdiff_ref_logp_softcap_bias = min(float(args.dualdiff_ref_logp_softcap_bias), 0.10)
        args.dualdiff_ref_ring_softcap_bias = min(float(args.dualdiff_ref_ring_softcap_bias), 0.8)
        args.rank_chem_balance_weight = max(float(args.rank_chem_balance_weight), 0.92)
        args.search_chem_balance_weight = max(float(args.search_chem_balance_weight), 0.52)
        args.final_rerank_chem_weight = max(float(args.final_rerank_chem_weight), 1.05)
        args.final_rerank_dock_weight = max(float(args.final_rerank_dock_weight), 0.18)
        args.chem_tpsa_softcap = max(float(args.chem_tpsa_softcap), 155.0)
        args.chem_qed_floor = max(float(args.chem_qed_floor), 0.42)
        args.chem_sa_floor = max(float(args.chem_sa_floor), 0.52)
    elif low_polarity and very_low_hetero and hydrophobic:
        profile = 'hydro_midmix'
        args.dualdiff_ref_atom_prior_fraction = 0.24
        args.dualdiff_ref_tpsa_softcap_scale = 1.22
        args.dualdiff_ref_tpsa_softcap_bias = 8.0
        args.dualdiff_ref_ring_softcap_bias = min(float(args.dualdiff_ref_ring_softcap_bias), 0.6)
        args.dualdiff_ref_atom_count_scale = min(float(args.dualdiff_ref_atom_count_scale), 0.97)
        args.rank_chem_balance_weight = min(float(args.rank_chem_balance_weight), 0.80)
        args.search_chem_balance_weight = min(float(args.search_chem_balance_weight), 0.40)
        args.final_rerank_chem_weight = min(float(args.final_rerank_chem_weight), 0.88)
        args.final_rerank_dock_weight = max(float(args.final_rerank_dock_weight), 0.10)
        args.chem_qed_floor = max(float(args.chem_qed_floor), 0.32)
        args.chem_sa_floor = max(float(args.chem_sa_floor), 0.45)
    elif low_polarity and low_hetero:
        profile = 'lowmix'
        args.dualdiff_ref_atom_prior_fraction = min(float(args.dualdiff_ref_atom_prior_fraction), 0.20)
        args.dualdiff_ref_tpsa_softcap_scale = max(float(args.dualdiff_ref_tpsa_softcap_scale), 1.30)
        args.dualdiff_ref_tpsa_softcap_bias = max(float(args.dualdiff_ref_tpsa_softcap_bias), 10.0)
        args.chem_qed_floor = max(float(args.chem_qed_floor), 0.30)
        args.chem_sa_floor = max(float(args.chem_sa_floor), 0.44)
    else:
        profile = 'mix'
        args.dualdiff_ref_atom_prior_fraction = max(float(args.dualdiff_ref_atom_prior_fraction), 0.35)
        args.dualdiff_ref_tpsa_softcap_scale = min(float(args.dualdiff_ref_tpsa_softcap_scale), 1.12)
        args.dualdiff_ref_tpsa_softcap_bias = min(float(args.dualdiff_ref_tpsa_softcap_bias), 5.0)
        args.chem_qed_floor = max(float(args.chem_qed_floor), 0.38)
        args.chem_sa_floor = max(float(args.chem_sa_floor), 0.48)

    return {
        'profile': profile,
        'hetero_ratio_mean': hetero_ratio,
        'tpsa_p75': tpsa_p75,
        'logp_p75': logp_p75,
        'atom_prior_fraction': float(args.dualdiff_ref_atom_prior_fraction),
        'atom_count_scale': float(args.dualdiff_ref_atom_count_scale),
        'tpsa_softcap_scale': float(args.dualdiff_ref_tpsa_softcap_scale),
        'tpsa_softcap_bias': float(args.dualdiff_ref_tpsa_softcap_bias),
        'ring_softcap_bias': float(args.dualdiff_ref_ring_softcap_bias),
        'rank_weight': float(args.rank_chem_balance_weight),
        'search_weight': float(args.search_chem_balance_weight),
        'rerank_weight': float(args.final_rerank_chem_weight),
        'rerank_dock_weight': float(args.final_rerank_dock_weight),
        'qed_floor': float(args.chem_qed_floor),
        'sa_floor': float(args.chem_sa_floor),
    }


def build_dualdiff_reference_atom_prior(project_root, idx1, idx2, ligand_atom_mode, target_atom_count, args, reference_stats=None):
    if target_atom_count is None or target_atom_count <= 0:
        return None

    mode = str(args.dualdiff_ref_atom_prior_mode)
    rng = np.random.RandomState(int(args.synergy_idx) * 31 + int(target_atom_count) * 7 + 2021)

    if mode == 'histogram':
        atom_pool = []
        source_paths = []
        for sdf_dir in get_reference_sdf_dirs(project_root, idx1, idx2):
            sdf_paths = sorted(glob.glob(os.path.join(sdf_dir, '*.sdf')))
            for sdf_path in sdf_paths:
                mol = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
                if mol is None:
                    continue
                try:
                    Chem.SanitizeMol(mol)
                except Exception:
                    continue
                for atom in mol.GetAtoms():
                    try:
                        atom_pool.append(
                            trans.get_index(
                                atom.GetAtomicNum(),
                                str(atom.GetHybridization()),
                                bool(atom.GetIsAromatic()),
                                ligand_atom_mode,
                            )
                        )
                    except Exception:
                        continue
                source_paths.append(os.path.abspath(sdf_path))
        if not atom_pool:
            return None
        prefix_len = max(1, int(round(float(target_atom_count) * float(args.dualdiff_ref_atom_prior_fraction))))
        sampled = rng.choice(np.asarray(atom_pool, dtype=np.int64), size=prefix_len, replace=True)
        return {
            'prior_v': torch.as_tensor(sampled.tolist(), dtype=torch.long),
            'source_path': source_paths[0],
            'num_atoms': int(prefix_len),
            'score': float(prefix_len),
            'mode': mode,
        }

    best = None
    for sdf_dir in get_reference_sdf_dirs(project_root, idx1, idx2):
        sdf_paths = sorted(glob.glob(os.path.join(sdf_dir, '*.sdf')))
        for sdf_path in sdf_paths:
            mol = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
            if mol is None:
                continue
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                continue

            atom_types = []
            for atom in mol.GetAtoms():
                try:
                    atom_types.append(
                        trans.get_index(
                            atom.GetAtomicNum(),
                            str(atom.GetHybridization()),
                            bool(atom.GetIsAromatic()),
                            ligand_atom_mode,
                        )
                    )
                except Exception:
                    atom_types = []
                    break
            if not atom_types:
                continue

            chem = scoring_func.get_chem(mol)
            mw = float(Descriptors.ExactMolWt(mol))
            tpsa = float(rdMolDescriptors.CalcTPSA(mol))
            logp = float(Descriptors.MolLogP(mol))
            atoms = list(mol.GetAtoms())
            hetero_ratio = float(sum(1 for atom in atoms if atom.GetAtomicNum() not in (1, 6)) / max(len(atoms), 1))
            ref_penalty = 0.0
            if reference_stats is not None:
                ref_penalty += compute_reference_band_penalty(
                    mw, reference_stats.get('mw_p25'), reference_stats.get('mw_p75'),
                    tolerance=0.18, min_span=40.0,
                )
                ref_penalty += compute_reference_band_penalty(
                    tpsa, reference_stats.get('tpsa_p25'), reference_stats.get('tpsa_p75'),
                    tolerance=0.18, min_span=12.0,
                )
                ref_penalty += compute_reference_band_penalty(
                    logp, reference_stats.get('logp_p25'), reference_stats.get('logp_p75'),
                    tolerance=0.18, min_span=0.8,
                )
                ref_penalty += compute_reference_band_penalty(
                    hetero_ratio, reference_stats.get('hetero_ratio_p25'), reference_stats.get('hetero_ratio_p75'),
                    tolerance=0.18, min_span=0.05,
                )
            score = (
                -abs(len(atom_types) - int(target_atom_count))
                + 0.70 * float(chem.get('qed', 0.0))
                + 0.55 * float(chem.get('sa', 0.0))
                - 0.0015 * float(tpsa)
                - 0.10 * ref_penalty
            )
            candidate = {
                'score': float(score),
                'atom_types': atom_types,
                'source_path': os.path.abspath(sdf_path),
                'num_atoms': int(len(atom_types)),
            }
            if best is None or candidate['score'] > best['score']:
                best = candidate

    if best is None:
        return None
    return {
        'prior_v': torch.as_tensor(best['atom_types'], dtype=torch.long),
        'source_path': best['source_path'],
        'num_atoms': best['num_atoms'],
        'score': best['score'],
        'mode': mode,
    }


def load_sdf_center(sdf_path):
    mol = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
    if mol is None:
        raise ValueError(f'Failed to load {sdf_path}')
    conf = mol.GetConformer()
    pos = np.asarray(conf.GetPositions(), dtype=np.float32)
    return pos.mean(axis=0)


def get_dual_target_context(save_dir):
    return {
        'protein_1': os.path.join(save_dir, 'protein_1_transformed.pdb'),
        'protein_2': os.path.join(save_dir, 'protein_2.pdb'),
        'center_1': load_sdf_center(os.path.join(save_dir, 'anchor_mol_1_transformed.sdf')).tolist(),
        'center_2': load_sdf_center(os.path.join(save_dir, 'anchor_mol_2.sdf')).tolist(),
    }


def compute_atom_count_penalty(n_atoms, target_atom_count, oversize_margin_ratio=0.05):
    if target_atom_count is None or target_atom_count <= 0:
        return 0.0
    soft_cap = float(target_atom_count) * (1.0 + float(oversize_margin_ratio))
    if float(n_atoms) <= soft_cap:
        return 0.0
    return float((float(n_atoms) - soft_cap) / max(float(target_atom_count), 1.0))


def make_chem_balance_config(args, target_atom_count=None, reference_stats=None):
    mw_softcap = float(args.chem_mw_softcap)
    tpsa_softcap = float(args.chem_tpsa_softcap)
    logp_softcap = float(args.chem_logp_softcap)
    largest_ring_softcap = float(args.chem_largest_ring_softcap)
    if reference_stats is not None and bool(args.use_dualdiff_reference_softcaps):
        if reference_stats.get('mw_p75') is not None:
            mw_softcap = min(mw_softcap, float(reference_stats['mw_p75']) * float(args.dualdiff_ref_mw_softcap_scale))
        if reference_stats.get('tpsa_p75') is not None:
            tpsa_softcap = min(tpsa_softcap, float(reference_stats['tpsa_p75']) * float(args.dualdiff_ref_tpsa_softcap_scale) + float(args.dualdiff_ref_tpsa_softcap_bias))
        if reference_stats.get('logp_p75') is not None:
            logp_softcap = min(logp_softcap, float(reference_stats['logp_p75']) * float(args.dualdiff_ref_logp_softcap_scale) + float(args.dualdiff_ref_logp_softcap_bias))
        if reference_stats.get('largest_ring_p75') is not None:
            largest_ring_softcap = min(largest_ring_softcap, float(reference_stats['largest_ring_p75']) + float(args.dualdiff_ref_ring_softcap_bias))
    return {
        'target_atom_count': target_atom_count,
        'reference_stats': reference_stats,
        'oversize_atom_margin_ratio': float(args.chem_oversize_atom_margin),
        'qed_weight': float(args.chem_qed_weight),
        'sa_weight': float(args.chem_sa_weight),
        'lipinski_weight': float(args.chem_lipinski_weight),
        'qed_floor': float(args.chem_qed_floor),
        'sa_floor': float(args.chem_sa_floor),
        'mw_softcap': float(mw_softcap),
        'tpsa_softcap': float(tpsa_softcap),
        'logp_softcap': float(logp_softcap),
        'largest_ring_softcap': float(largest_ring_softcap),
        'mw_penalty_weight': float(args.chem_mw_penalty_weight),
        'tpsa_penalty_weight': float(args.chem_tpsa_penalty_weight),
        'logp_penalty_weight': float(args.chem_logp_penalty_weight),
        'largest_ring_penalty_weight': float(args.chem_largest_ring_penalty_weight),
        'macrocycle_penalty_weight': float(args.chem_macrocycle_penalty_weight),
        'bridgehead_penalty_weight': float(args.chem_bridgehead_penalty_weight),
        'spiro_penalty_weight': float(args.chem_spiro_penalty_weight),
        'atom_penalty_weight': float(args.chem_atom_penalty_weight),
        'qed_floor_penalty_weight': float(args.chem_qed_floor_penalty_weight),
        'sa_floor_penalty_weight': float(args.chem_sa_floor_penalty_weight),
        'ref_band_weight': float(args.chem_ref_band_weight),
        'ref_band_tolerance': float(args.chem_ref_band_tolerance),
        'rank_weight': float(args.rank_chem_balance_weight),
        'search_weight': float(args.search_chem_balance_weight),
        'rerank_weight': float(args.final_rerank_chem_weight),
    }


def compute_reference_band_penalty(value, low, high, tolerance=0.10, min_span=1.0):
    if low is None or high is None:
        return 0.0
    low = float(low)
    high = float(high)
    if high < low:
        low, high = high, low
    span = max(float(high - low), float(min_span))
    expand = float(tolerance) * span
    low -= expand
    high += expand
    if value < low:
        return float((low - value) / span)
    if value > high:
        return float((value - high) / span)
    return 0.0


def summarize_molecule_desirability(mol, chem_balance):
    chem = scoring_func.get_chem(mol)
    ring_sizes = [len(ring) for ring in mol.GetRingInfo().AtomRings()]
    largest_ring = max(ring_sizes) if ring_sizes else 0
    macrocycle_count = sum(1 for size in ring_sizes if size > 8)
    bridgehead_count = int(rdMolDescriptors.CalcNumBridgeheadAtoms(mol))
    spiro_count = int(rdMolDescriptors.CalcNumSpiroAtoms(mol))
    heavy_atoms = int(mol.GetNumHeavyAtoms())
    mw = float(Descriptors.ExactMolWt(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    lipinski_norm = float(chem['lipinski']) / 5.0
    atom_penalty = compute_atom_count_penalty(
        heavy_atoms,
        chem_balance.get('target_atom_count'),
        chem_balance.get('oversize_atom_margin_ratio', 0.05),
    )
    reference_stats = chem_balance.get('reference_stats') or {}
    atoms = list(mol.GetAtoms())
    hetero_ratio = float(sum(1 for atom in atoms if atom.GetAtomicNum() not in (1, 6)) / max(len(atoms), 1))
    ref_band_tolerance = float(chem_balance.get('ref_band_tolerance', 0.10))
    ref_band_penalty = 0.0
    ref_band_penalty += compute_reference_band_penalty(
        mw, reference_stats.get('mw_p25'), reference_stats.get('mw_p75'),
        tolerance=ref_band_tolerance, min_span=40.0,
    )
    ref_band_penalty += compute_reference_band_penalty(
        tpsa, reference_stats.get('tpsa_p25'), reference_stats.get('tpsa_p75'),
        tolerance=ref_band_tolerance, min_span=12.0,
    )
    ref_band_penalty += compute_reference_band_penalty(
        float(chem['logp']), reference_stats.get('logp_p25'), reference_stats.get('logp_p75'),
        tolerance=ref_band_tolerance, min_span=0.8,
    )
    ref_band_penalty += compute_reference_band_penalty(
        float(largest_ring), reference_stats.get('largest_ring_p25'), reference_stats.get('largest_ring_p75'),
        tolerance=ref_band_tolerance, min_span=1.0,
    )
    ref_band_penalty += compute_reference_band_penalty(
        hetero_ratio, reference_stats.get('hetero_ratio_p25'), reference_stats.get('hetero_ratio_p75'),
        tolerance=ref_band_tolerance, min_span=0.05,
    )

    mw_penalty = max(0.0, mw - float(chem_balance['mw_softcap'])) / 120.0
    tpsa_penalty = max(0.0, tpsa - float(chem_balance['tpsa_softcap'])) / 80.0
    logp_penalty = max(0.0, float(chem['logp']) - float(chem_balance['logp_softcap']))
    largest_ring_penalty = max(0.0, float(largest_ring) - float(chem_balance['largest_ring_softcap']))

    chem_balance_score = (
        float(chem_balance['qed_weight']) * float(chem['qed'])
        + float(chem_balance['sa_weight']) * float(chem['sa'])
        + float(chem_balance['lipinski_weight']) * lipinski_norm
        - float(chem_balance['mw_penalty_weight']) * mw_penalty
        - float(chem_balance['tpsa_penalty_weight']) * tpsa_penalty
        - float(chem_balance['logp_penalty_weight']) * logp_penalty
        - float(chem_balance['largest_ring_penalty_weight']) * largest_ring_penalty
        - float(chem_balance['macrocycle_penalty_weight']) * float(macrocycle_count)
        - float(chem_balance['bridgehead_penalty_weight']) * float(bridgehead_count)
        - float(chem_balance['spiro_penalty_weight']) * float(spiro_count)
        - float(chem_balance['atom_penalty_weight']) * atom_penalty
        - float(chem_balance.get('ref_band_weight', 0.0)) * ref_band_penalty
    )
    qed_floor_gap = max(0.0, float(chem_balance.get('qed_floor', 0.0)) - float(chem['qed']))
    sa_floor_gap = max(0.0, float(chem_balance.get('sa_floor', 0.0)) - float(chem['sa']))
    chem_balance_score -= float(chem_balance.get('qed_floor_penalty_weight', 0.0)) * qed_floor_gap
    chem_balance_score -= float(chem_balance.get('sa_floor_penalty_weight', 0.0)) * sa_floor_gap

    return {
        'qed': float(chem['qed']),
        'sa': float(chem['sa']),
        'logp': float(chem['logp']),
        'lipinski': int(chem['lipinski']),
        'lipinski_norm': lipinski_norm,
        'mw': mw,
        'tpsa': tpsa,
        'heavy_atoms': heavy_atoms,
        'largest_ring': int(largest_ring),
        'macrocycle_count': int(macrocycle_count),
        'bridgehead_count': int(bridgehead_count),
        'spiro_count': int(spiro_count),
        'atom_penalty': float(atom_penalty),
        'qed_floor_gap': float(qed_floor_gap),
        'sa_floor_gap': float(sa_floor_gap),
        'hetero_ratio': float(hetero_ratio),
        'ref_band_penalty': float(ref_band_penalty),
        'chem_balance_score': float(chem_balance_score),
    }


def allocate_program_counts(total, n_programs):
    if n_programs <= 0:
        return []
    base = total // n_programs
    remainder = total % n_programs
    return [base + (1 if idx < remainder else 0) for idx in range(n_programs)]


def allocate_program_counts_weighted(total, program_trials, mode='equal', temperature=0.75, min_each=1):
    n_programs = len(program_trials)
    if n_programs <= 0:
        return []
    if total <= 0:
        return [0 for _ in range(n_programs)]
    if mode == 'equal' or n_programs == 1:
        return allocate_program_counts(total, n_programs)

    min_each = max(0, int(min_each))
    if min_each * n_programs > total:
        min_each = total // n_programs
    counts = [min_each for _ in range(n_programs)]
    remaining = total - sum(counts)
    if remaining <= 0:
        return counts

    scores = np.asarray([
        float(trial.get('proxy_score', 0.0)) if np.isfinite(float(trial.get('proxy_score', 0.0))) else 0.0
        for trial in program_trials
    ], dtype=np.float64)
    temp = max(0.05, float(temperature))
    scores = scores - np.max(scores)
    weights = np.exp(scores / temp)
    if not np.all(np.isfinite(weights)) or float(weights.sum()) <= 0:
        return allocate_program_counts(total, n_programs)
    probs = weights / weights.sum()
    fractional = probs * float(remaining)
    extras = np.floor(fractional).astype(int)
    counts = [count + int(extra) for count, extra in zip(counts, extras.tolist())]
    leftover = remaining - int(extras.sum())
    if leftover > 0:
        order = np.argsort(-(fractional - extras))
        for idx in order[:leftover]:
            counts[int(idx)] += 1
    return counts


def blend_temporal_noise_programs(parents, name):
    if not parents:
        raise ValueError('parents must be non-empty')
    float_keys = [
        'prior_blend',
        'temporal_noise_scale',
        'temporal_noise_early',
        'temporal_noise_mid',
        'temporal_noise_late',
        'temporal_noise_anchor_weight',
        'temporal_noise_anchor_early',
        'temporal_noise_anchor_mid',
        'temporal_noise_anchor_late',
        'temporal_noise_conflict_early',
        'temporal_noise_conflict_mid',
        'temporal_noise_conflict_late',
        'temporal_noise_conflict_gain',
        'temporal_noise_conflict_floor',
        'temporal_noise_clip',
    ]
    blended = {
        'name': name,
        'stage': 'blend',
        'start_t': clip_int(int(round(np.mean([float(parent['start_t']) for parent in parents]))), 140, 240),
        'temporal_noise_enabled': True,
    }
    for key in float_keys:
        blended[key] = float(np.mean([float(parent.get(key, 0.0)) for parent in parents]))
    return blended


def compute_dual_affinity_proxy(score_1, score_2, balance_weight=0.25):
    # Rank by the weaker of the two target scores.
    return float((-max(score_1, score_2)) / 4.0)


def score_balance_gap(score_1, score_2):
    return float(abs(score_1 - score_2)) if score_1 is not None and score_2 is not None else 1e9


def summarize_dual_affinity_terms(score_1, score_2, balance_weight=0.25):
    if score_1 is None or score_2 is None:
        return {
            'proxy': 0.0,
            'combined': 0.0,
            'bottleneck': 0.0,
            'gap': 1e9,
        }
    score_1 = float(score_1)
    score_2 = float(score_2)
    return {
        'proxy': compute_dual_affinity_proxy(score_1, score_2, balance_weight=balance_weight),
        'combined': float((-score_1 - score_2) / 8.0),
        'bottleneck': float(-max(score_1, score_2) / 4.0),
        'gap': score_balance_gap(score_1, score_2),
    }


def score_noise_program_docking_proxy(dock_ctx, mol_list, ranked_items, topk=1, exhaustiveness=8,
                                      probe_modes=('score_only',), dock_balance_weight=0.15,
                                      vina_seed=0):
    def build_empty_result(default_proxy=0.0, invalid_reason='not_run'):
        return {
            'score_only_proxy': default_proxy,
            'score_only_1': None,
            'score_only_2': None,
            'minimize_proxy': default_proxy,
            'minimize_1': None,
            'minimize_2': None,
            'dock_proxy': default_proxy,
            'dock_1': None,
            'dock_2': None,
            'probe_idx': None,
            'score_only_valid': False,
            'minimize_valid': False,
            'dock_valid': False,
            'invalid_modes': list(probe_modes),
            'invalid_reasons': {str(mode): [invalid_reason] for mode in probe_modes},
            'score_only_time_target_a_seconds': 0.0,
            'score_only_time_target_b_seconds': 0.0,
            'score_only_time_total_seconds': 0.0,
            'minimize_time_target_a_seconds': 0.0,
            'minimize_time_target_b_seconds': 0.0,
            'minimize_time_total_seconds': 0.0,
            'dock_time_target_a_seconds': 0.0,
            'dock_time_target_b_seconds': 0.0,
            'dock_time_total_seconds': 0.0,
            'cheap_eval_time_total_seconds': 0.0,
            'full_eval_time_total_seconds': 0.0,
            'eval_time_total_seconds': 0.0,
            'probe_exhaustiveness': int(exhaustiveness),
            'probe_topk': int(max(0, topk)),
            'probe_modes_run': list(probe_modes),
        }

    def sanitize_affinity(mode, affinity):
        if affinity is None:
            return None, False, 'none'
        try:
            value = float(affinity)
        except Exception:
            return None, False, 'non_numeric'
        if not math.isfinite(value):
            return None, False, 'non_finite'
        if abs(value) > 1e3:
            return None, False, 'abs_gt_1e3'
        if mode in ('score_only', 'minimize') and abs(value) > 100.0:
            return None, False, 'abs_gt_100'
        return value, True, None

    if not ranked_items or topk <= 0:
        return build_empty_result(default_proxy=0.0, invalid_reason='not_run')

    shortlisted = ranked_items[:max(1, min(int(topk), len(ranked_items)))]
    best_entry = None
    probe_modes = tuple(probe_modes)
    for idx, _ in shortlisted:
        mol = mol_list[idx]
        if mol is None:
            continue
        try:
            task_1 = VinaDockingTask(
                protein_path=dock_ctx['protein_1'], ligand_rdmol=deepcopy(mol),
                size_factor=None, center=dock_ctx['center_1']
            )
            mode_scores = {}
            mode_timings = {}
            for mode in probe_modes:
                mode_start = time.perf_counter()
                result_1 = task_1.run(mode=mode, exhaustiveness=exhaustiveness, seed=vina_seed)[0]['affinity']
                elapsed_1 = time.perf_counter() - mode_start
                mode_scores[f'{mode}_1'] = float(result_1)
                mode_timings[f'{mode}_1_seconds'] = float(elapsed_1)
            task_2 = VinaDockingTask(
                protein_path=dock_ctx['protein_2'], ligand_rdmol=deepcopy(mol),
                size_factor=None, center=dock_ctx['center_2']
            )
            for mode in probe_modes:
                mode_start = time.perf_counter()
                result_2 = task_2.run(mode=mode, exhaustiveness=exhaustiveness, seed=vina_seed)[0]['affinity']
                elapsed_2 = time.perf_counter() - mode_start
                mode_scores[f'{mode}_2'] = float(result_2)
                mode_timings[f'{mode}_2_seconds'] = float(elapsed_2)
        except Exception:
            continue

        entry = build_empty_result(default_proxy=0.0, invalid_reason='missing')
        entry.update({
            'probe_idx': idx,
            'invalid_modes': [],
            'invalid_reasons': {},
        })
        if 'score_only' in probe_modes:
            score_1, valid_1, reason_1 = sanitize_affinity('score_only', mode_scores.get('score_only_1'))
            score_2, valid_2, reason_2 = sanitize_affinity('score_only', mode_scores.get('score_only_2'))
            entry['score_only_1'] = score_1
            entry['score_only_2'] = score_2
            entry['score_only_time_target_a_seconds'] = float(mode_timings.get('score_only_1_seconds', 0.0))
            entry['score_only_time_target_b_seconds'] = float(mode_timings.get('score_only_2_seconds', 0.0))
            entry['score_only_time_total_seconds'] = (
                float(entry['score_only_time_target_a_seconds']) + float(entry['score_only_time_target_b_seconds'])
            )
            entry['score_only_valid'] = bool(valid_1 and valid_2 and score_1 is not None and score_2 is not None)
            if entry['score_only_valid']:
                score_terms = summarize_dual_affinity_terms(score_1, score_2, balance_weight=0.25)
                entry['score_only_proxy'] = score_terms['proxy']
                entry['score_only_combined'] = score_terms['combined']
                entry['score_only_bottleneck'] = score_terms['bottleneck']
                entry['score_only_gap'] = score_terms['gap']
            else:
                entry['invalid_modes'].append('score_only')
                entry['invalid_reasons']['score_only'] = [reason_1 or 'missing', reason_2 or 'missing']
                entry['score_only_combined'] = None
                entry['score_only_bottleneck'] = None
                entry['score_only_gap'] = None
        if 'minimize' in probe_modes:
            min_1, valid_1, reason_1 = sanitize_affinity('minimize', mode_scores.get('minimize_1'))
            min_2, valid_2, reason_2 = sanitize_affinity('minimize', mode_scores.get('minimize_2'))
            entry['minimize_1'] = min_1
            entry['minimize_2'] = min_2
            entry['minimize_time_target_a_seconds'] = float(mode_timings.get('minimize_1_seconds', 0.0))
            entry['minimize_time_target_b_seconds'] = float(mode_timings.get('minimize_2_seconds', 0.0))
            entry['minimize_time_total_seconds'] = (
                float(entry['minimize_time_target_a_seconds']) + float(entry['minimize_time_target_b_seconds'])
            )
            entry['minimize_valid'] = bool(valid_1 and valid_2 and min_1 is not None and min_2 is not None)
            if entry['minimize_valid']:
                min_terms = summarize_dual_affinity_terms(min_1, min_2, balance_weight=0.20)
                entry['minimize_proxy'] = min_terms['proxy']
                entry['minimize_combined'] = min_terms['combined']
                entry['minimize_bottleneck'] = min_terms['bottleneck']
                entry['minimize_gap'] = min_terms['gap']
            else:
                entry['invalid_modes'].append('minimize')
                entry['invalid_reasons']['minimize'] = [reason_1 or 'missing', reason_2 or 'missing']
                entry['minimize_combined'] = None
                entry['minimize_bottleneck'] = None
                entry['minimize_gap'] = None
        if 'dock' in probe_modes:
            dock_1, valid_1, reason_1 = sanitize_affinity('dock', mode_scores.get('dock_1'))
            dock_2, valid_2, reason_2 = sanitize_affinity('dock', mode_scores.get('dock_2'))
            entry['dock_1'] = dock_1
            entry['dock_2'] = dock_2
            entry['dock_time_target_a_seconds'] = float(mode_timings.get('dock_1_seconds', 0.0))
            entry['dock_time_target_b_seconds'] = float(mode_timings.get('dock_2_seconds', 0.0))
            entry['dock_time_total_seconds'] = (
                float(entry['dock_time_target_a_seconds']) + float(entry['dock_time_target_b_seconds'])
            )
            entry['dock_valid'] = bool(valid_1 and valid_2 and dock_1 is not None and dock_2 is not None)
            if entry['dock_valid']:
                dock_terms = summarize_dual_affinity_terms(dock_1, dock_2, balance_weight=dock_balance_weight)
                entry['dock_proxy'] = dock_terms['proxy']
                entry['dock_combined'] = dock_terms['combined']
                entry['dock_bottleneck'] = dock_terms['bottleneck']
                entry['dock_gap'] = dock_terms['gap']
            else:
                entry['invalid_modes'].append('dock')
                entry['invalid_reasons']['dock'] = [reason_1 or 'missing', reason_2 or 'missing']
                entry['dock_combined'] = None
                entry['dock_bottleneck'] = None
                entry['dock_gap'] = None

        composite_proxy = (
            entry['score_only_proxy']
            + 0.6 * entry['minimize_proxy']
            + 1.2 * entry['dock_proxy']
        )
        entry['composite_proxy'] = composite_proxy
        entry['cheap_eval_time_total_seconds'] = (
            float(entry.get('score_only_time_total_seconds', 0.0))
            + float(entry.get('minimize_time_total_seconds', 0.0))
        )
        entry['full_eval_time_total_seconds'] = float(entry.get('dock_time_total_seconds', 0.0))
        entry['eval_time_total_seconds'] = (
            float(entry['cheap_eval_time_total_seconds']) + float(entry['full_eval_time_total_seconds'])
        )
        if best_entry is None or composite_proxy > best_entry['composite_proxy']:
            best_entry = entry

    if best_entry is None:
        failed = build_empty_result(default_proxy=-1.0, invalid_reason='run_failed')
        failed['composite_proxy'] = -1.0
        return failed
    return best_entry


def select_final_program_trials(search_trials, topk=1, selection_mode='composite'):
    if not search_trials:
        return []
    if selection_mode == 'pareto':
        return select_program_trials_pareto(search_trials, topk=max(1, topk))
    ranked_trials = sorted(search_trials, key=lambda item: item['proxy_score'], reverse=True)
    if selection_mode == 'composite' or topk <= 1:
        return ranked_trials[:max(1, topk)]

    selected = []
    seen = set()

    def add_trial(trial):
        key = program_signature(trial)
        if key not in seen:
            seen.add(key)
            selected.append(trial)

    add_trial(ranked_trials[0])
    for key in ('dock_proxy', 'minimize_proxy', 'score_only_proxy'):
        ranked_by_key = sorted(ranked_trials, key=lambda item: item.get(key, -1e9), reverse=True)
        if ranked_by_key:
            add_trial(ranked_by_key[0])
        if len(selected) >= topk:
            return selected[:topk]

    def balance_metric(item):
        candidates = [item.get('score_only_gap', 1e9), item.get('minimize_gap', 1e9), item.get('dock_gap', 1e9)]
        return min(candidates)

    ranked_by_balance = sorted(ranked_trials, key=balance_metric)
    if ranked_by_balance:
        add_trial(ranked_by_balance[0])

    for trial in ranked_trials:
        add_trial(trial)
        if len(selected) >= topk:
            break
    return selected[:topk]


def _program_objective_vector(trial):
    atom_penalty = float(trial.get('atom_penalty', 0.0))
    scale_penalty = float(trial.get('scale_penalty', 0.0))
    late_penalty = float(trial.get('late_penalty', 0.0))
    return (
        float(trial.get('model_proxy_score', trial.get('proxy_score', 0.0))),
        float(trial.get('mean_chem_balance', 0.0)),
        float(trial.get('mean_qed', 0.0)),
        float(trial.get('mean_sa', 0.0)),
        float(trial.get('valid_ratio', 0.0)),
        -atom_penalty,
        -scale_penalty,
        -late_penalty,
    )


def _dominates_dense(vec_a, vec_b, atol=1e-8):
    ge_all = True
    gt_any = False
    for a, b in zip(vec_a, vec_b):
        if a < b - atol:
            ge_all = False
            break
        if a > b + atol:
            gt_any = True
    return ge_all and gt_any


def _pareto_fronts_from_vectors(indices, vector_map):
    domination_count = {int(idx): 0 for idx in indices}
    dominated = {int(idx): set() for idx in indices}
    fronts = []
    current_front = []
    for idx_i in indices:
        idx_i = int(idx_i)
        vec_i = vector_map[idx_i]
        for idx_j in indices:
            idx_j = int(idx_j)
            if idx_i == idx_j:
                continue
            vec_j = vector_map[idx_j]
            if _dominates_dense(vec_i, vec_j):
                dominated[idx_i].add(idx_j)
            elif _dominates_dense(vec_j, vec_i):
                domination_count[idx_i] += 1
        if domination_count[idx_i] == 0:
            current_front.append(idx_i)
    while current_front:
        fronts.append(tuple(sorted(current_front)))
        next_front = []
        for idx_i in current_front:
            for idx_j in dominated[idx_i]:
                domination_count[idx_j] -= 1
                if domination_count[idx_j] == 0:
                    next_front.append(idx_j)
        current_front = next_front
    return fronts


def _crowding_from_vectors(front, vector_map):
    if not front:
        return {}
    crowding = {int(idx): 0.0 for idx in front}
    num_dims = len(next(iter(vector_map.values())))
    if len(front) <= 2:
        for idx in front:
            crowding[int(idx)] = float('inf')
        return crowding
    for dim_idx in range(num_dims):
        ranked = sorted(front, key=lambda idx: float(vector_map[int(idx)][dim_idx]))
        low_idx = int(ranked[0])
        high_idx = int(ranked[-1])
        crowding[low_idx] = float('inf')
        crowding[high_idx] = float('inf')
        low_value = float(vector_map[low_idx][dim_idx])
        high_value = float(vector_map[high_idx][dim_idx])
        span = high_value - low_value
        if span <= 1e-8:
            continue
        for pos in range(1, len(ranked) - 1):
            idx = int(ranked[pos])
            if math.isinf(crowding[idx]):
                continue
            prev_value = float(vector_map[int(ranked[pos - 1])][dim_idx])
            next_value = float(vector_map[int(ranked[pos + 1])][dim_idx])
            crowding[idx] += (next_value - prev_value) / span
    return crowding


def select_program_trials_pareto(search_trials, topk=1):
    if not search_trials or topk <= 0:
        return []
    indices = list(range(len(search_trials)))
    vector_map = {int(idx): _program_objective_vector(search_trials[int(idx)]) for idx in indices}
    fronts = _pareto_fronts_from_vectors(indices, vector_map)
    selected = []
    for front in fronts:
        remaining = int(topk) - len(selected)
        if remaining <= 0:
            break
        crowding = _crowding_from_vectors(front, vector_map)
        ranked_front = sorted(
            front,
            key=lambda idx: (
                float(crowding.get(int(idx), 0.0)),
                float(vector_map[int(idx)][0]),
                float(vector_map[int(idx)][1]),
                float(search_trials[int(idx)].get('proxy_score', 0.0)),
            ),
            reverse=True,
        )
        selected.extend(int(idx) for idx in ranked_front[:remaining])
    return [dict(search_trials[int(idx)]) for idx in selected[:topk]]


def rerank_generated_candidates_with_docking(dock_ctx, gen_mols, candidate_ranking, topk=8, exhaustiveness=4,
                                             probe_modes=('score_only', 'minimize'), score_weight=0.20,
                                             min_weight=0.35, dock_weight=0.55, vina_seed=0,
                                             combined_weight=0.0, bottleneck_weight=0.0,
                                             gap_penalty_weight=0.0,
                                             chem_balance=None):
    if not candidate_ranking or topk <= 0:
        return candidate_ranking, []

    shortlisted = candidate_ranking[:max(1, min(int(topk), len(candidate_ranking)))]
    rescored = []
    for idx, meta in shortlisted:
        mol = gen_mols[idx]
        if mol is None:
            continue
        dock_metrics = score_noise_program_docking_proxy(
            dock_ctx,
            gen_mols,
            ranked_items=[(idx, meta)],
            topk=1,
            exhaustiveness=exhaustiveness,
            probe_modes=probe_modes,
            vina_seed=vina_seed,
        )
        rerank_score = float(meta['selection_score'])
        rerank_score += float(score_weight) * float(dock_metrics.get('score_only_proxy', 0.0))
        rerank_score += float(min_weight) * float(dock_metrics.get('minimize_proxy', 0.0))
        rerank_score += float(dock_weight) * float(dock_metrics.get('dock_proxy', 0.0))
        rerank_score += float(combined_weight) * (
            float(score_weight) * float(dock_metrics.get('score_only_combined', 0.0))
            + float(min_weight) * float(dock_metrics.get('minimize_combined', 0.0))
            + float(dock_weight) * float(dock_metrics.get('dock_combined', 0.0))
        )
        rerank_score += float(bottleneck_weight) * (
            float(score_weight) * float(dock_metrics.get('score_only_bottleneck', 0.0))
            + float(min_weight) * float(dock_metrics.get('minimize_bottleneck', 0.0))
            + float(dock_weight) * float(dock_metrics.get('dock_bottleneck', 0.0))
        )
        rerank_score -= float(gap_penalty_weight) * (
            float(score_weight) * float(dock_metrics.get('score_only_gap', 0.0))
            + float(min_weight) * float(dock_metrics.get('minimize_gap', 0.0))
            + float(dock_weight) * float(dock_metrics.get('dock_gap', 0.0))
        )
        rerank_score += float((chem_balance or {}).get('rerank_weight', 0.0)) * float(meta.get('chem_balance_score', 0.0))
        rerank_score -= float((chem_balance or {}).get('qed_floor_penalty_weight', 0.0)) * float(meta.get('qed_floor_gap', 0.0))
        rerank_score -= float((chem_balance or {}).get('sa_floor_penalty_weight', 0.0)) * float(meta.get('sa_floor_gap', 0.0))
        enriched = dict(meta)
        enriched.update(dock_metrics)
        enriched['rerank_score'] = rerank_score
        rescored.append((idx, enriched))

    rescored.sort(key=lambda kv: kv[1]['rerank_score'], reverse=True)
    rescued_indices = {idx for idx, _ in rescored}
    merged = list(rescored)
    merged.extend((idx, meta) for idx, meta in candidate_ranking if idx not in rescued_indices)
    return merged, rescored


def load_pickle_file(path):
    with open(path, 'rb') as handle:
        return pickle.load(handle)


def safe_torch_load(path, map_location='cpu'):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def build_dual_dock_metrics(score_entry, target_entry, include_dock=True):
    score_entry = score_entry or {}
    target_entry = target_entry or {}
    self_vina = dict(score_entry.get('vina', {}))
    target_vina = dict(target_entry.get('vina', {}))

    def affinity(vina_dict, mode):
        values = vina_dict.get(mode, [])
        if not values:
            return None
        first = values[0] or {}
        affinity_value = first.get('affinity')
        return None if affinity_value is None else float(affinity_value)

    metrics = {
        'score_only_1': affinity(self_vina, 'score_only'),
        'score_only_2': affinity(target_vina, 'score_only'),
        'minimize_1': affinity(self_vina, 'minimize'),
        'minimize_2': affinity(target_vina, 'minimize'),
        'dock_1': affinity(self_vina, 'dock') if include_dock else None,
        'dock_2': affinity(target_vina, 'dock') if include_dock else None,
        'probe_idx': None,
        'source': 'control_pool_baseline',
    }
    for prefix, weight in (('score_only', 0.25), ('minimize', 0.20), ('dock', 0.15)):
        terms = summarize_dual_affinity_terms(
            metrics.get(f'{prefix}_1'),
            metrics.get(f'{prefix}_2'),
            balance_weight=0.25 if prefix == 'score_only' else 0.20,
        )
        metrics[f'{prefix}_proxy'] = terms['proxy']
        metrics[f'{prefix}_combined'] = terms['combined']
        metrics[f'{prefix}_bottleneck'] = terms['bottleneck']
        metrics[f'{prefix}_gap'] = terms['gap']
    metrics['composite_proxy'] = (
        float(metrics.get('score_only_proxy', 0.0))
        + 0.60 * float(metrics.get('minimize_proxy', 0.0))
        + 1.20 * float(metrics.get('dock_proxy', 0.0))
    )
    metrics['control_score_only_affinity_sum'] = sum(
        value for value in [metrics.get('score_only_1'), metrics.get('score_only_2')] if value is not None
    )
    metrics['control_minimize_affinity_sum'] = sum(
        value for value in [metrics.get('minimize_1'), metrics.get('minimize_2')] if value is not None
    )
    metrics['control_dock_affinity_sum'] = sum(
        value for value in [metrics.get('dock_1'), metrics.get('dock_2')] if value is not None
    )
    return metrics


def load_control_pool_baseline(args, logger=None):
    if not bool(getattr(args, 'enable_v4_control_pool', False)):
        return []
    sample_path = str(getattr(args, 'v4_control_sample_path', '') or '').strip()
    if not sample_path:
        return []
    baseline = safe_torch_load(sample_path, map_location='cpu')
    selected_indices = [int(idx) for idx in baseline.get('selected_indices', [])]
    baseline_mols = list(baseline.get('mols', []))
    candidate_ranking = list(baseline.get('candidate_ranking', []))
    ranking_meta = {int(idx): dict(meta) for idx, meta in candidate_ranking}

    score_self = load_pickle_file(str(getattr(args, 'v4_control_eval_score_self_path')))
    score_tgt = load_pickle_file(str(getattr(args, 'v4_control_eval_score_tgt_path')))
    full_self = load_pickle_file(str(getattr(args, 'v4_control_eval_full_self_path')))
    full_tgt = load_pickle_file(str(getattr(args, 'v4_control_eval_full_tgt_path')))
    available = min(
        len(baseline_mols),
        len(selected_indices),
        len(score_self),
        len(score_tgt),
        len(full_self),
        len(full_tgt),
        max(1, int(getattr(args, 'v4_control_pool_topk', 8))),
    )
    control_entries = []
    for local_idx in range(available):
        global_idx = int(selected_indices[local_idx])
        base_meta = ranking_meta.get(global_idx, {})
        combined_meta = dict(base_meta)
        combined_meta.setdefault('smiles', Chem.MolToSmiles(baseline_mols[local_idx]) if baseline_mols[local_idx] is not None else None)
        score_metrics = build_dual_dock_metrics(score_self[local_idx], score_tgt[local_idx], include_dock=False)
        full_metrics = build_dual_dock_metrics(full_self[local_idx], full_tgt[local_idx], include_dock=True)
        combined_meta.update(score_metrics)
        combined_meta.update(full_metrics)
        combined_meta['origin_label'] = 'control_pool_baseline'
        combined_meta['control_pool_local_index'] = int(local_idx)
        combined_meta['control_pool_global_index'] = int(global_idx)
        combined_meta['control_pool_requested_topk'] = int(getattr(args, 'v4_control_pool_topk', 8))
        combined_meta['control_pool_available_topk'] = int(available)
        control_entries.append({
            'mol': baseline_mols[local_idx],
            'meta': combined_meta,
            'record': {
                'proposal_index': int(local_idx),
                'num_atoms': int(baseline_mols[local_idx].GetNumAtoms()) if baseline_mols[local_idx] is not None else 0,
                'reconstruct_success': baseline_mols[local_idx] is not None,
                'complete': baseline_mols[local_idx] is not None,
                'smiles': combined_meta.get('smiles'),
                'error': None,
                'source': 'control_pool_baseline',
                'control_pool_global_index': int(global_idx),
            },
            'score_eval_self': score_self[local_idx],
            'score_eval_target': score_tgt[local_idx],
            'full_eval_self': full_self[local_idx],
            'full_eval_target': full_tgt[local_idx],
        })
    if logger is not None:
        logger.info(
            '[SMAN8 v4] loaded control pool baseline sample=%s requested_topk=%d available=%d',
            sample_path,
            int(getattr(args, 'v4_control_pool_topk', 8)),
            int(len(control_entries)),
        )
    return control_entries


def filter_final_local_edit_program(reference_program, child_program, limits=None):
    limits = V4_PROGRAM_DELTA_LIMITS if limits is None else limits
    reasons = []
    for field, limit in limits.items():
        if field not in reference_program or field not in child_program:
            continue
        delta = abs(float(child_program[field]) - float(reference_program[field]))
        if delta > float(limit):
            reasons.append(f'{field}>{limit}:{delta:.4f}')
    return len(reasons) == 0, reasons


def _safe_smiles(mol):
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(mol))
    except Exception:
        try:
            return Chem.MolToSmiles(mol)
        except Exception:
            return None


def _weak_target_from_meta(meta):
    meta = dict(meta or {})
    dock_1 = meta.get('dock_1')
    dock_2 = meta.get('dock_2')
    score_1 = meta.get('score_only_1')
    score_2 = meta.get('score_only_2')
    if dock_1 is not None and dock_2 is not None:
        return 'target_a' if float(dock_1) > float(dock_2) else 'target_b'
    if score_1 is not None and score_2 is not None:
        return 'target_a' if float(score_1) > float(score_2) else 'target_b'
    if float(meta.get('delta_a', 0.0)) > float(meta.get('delta_b', 0.0)):
        return 'target_a'
    return 'target_b'


def _failure_tags_from_meta(meta):
    meta = dict(meta or {})
    tags = []
    if float(meta.get('qed', 1.0)) < 0.47 or float(meta.get('sa', 1.0)) < 0.56:
        tags.append('chem_weak')
    score_proxy = float(meta.get('score_only_proxy', 0.0))
    dock_proxy = float(meta.get('dock_proxy', 0.0))
    if dock_proxy < score_proxy - 0.35:
        tags.append('dock_weak')
    return tags


def _molecule_summary_for_teacher(mol, chem_balance):
    mol = Chem.RemoveHs(mol) if mol is not None else None
    if mol is None:
        return {}
    chem = summarize_molecule_desirability(mol, chem_balance)
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
    return {
        'smiles': _safe_smiles(mol),
        'atom_count': int(mol.GetNumHeavyAtoms()),
        'mw': float(chem.get('mw', 0.0)),
        'tpsa': float(chem.get('tpsa', 0.0)),
        'largest_ring': int(chem.get('largest_ring', 0)),
        'hetero_ratio': float(chem.get('hetero_ratio', 0.0)),
        'qed': float(chem.get('qed', 0.0)),
        'sa': float(chem.get('sa', 0.0)),
        'lipinski': int(chem.get('lipinski', 0)),
        'chem_balance_score': float(chem.get('chem_balance_score', 0.0)),
        'fingerprint': fp,
    }


def _embed_smiles_to_mol(smiles):
    smiles = str(smiles or '').strip()
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    try:
        params = AllChem.ETKDGv3()
        params.randomSeed = 2021
        status = AllChem.EmbedMolecule(mol, params)
        if int(status) != 0:
            params.useRandomCoords = True
            status = AllChem.EmbedMolecule(mol, params)
        if int(status) != 0:
            return None
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol):
                AllChem.MMFFOptimizeMolecule(mol)
            else:
                AllChem.UFFOptimizeMolecule(mol)
        except Exception:
            pass
        return Chem.RemoveHs(mol)
    except Exception:
        return None


def _v8_chem_score(qed, sa, lipinski):
    lipinski_norm = float(lipinski) / 5.0 if float(lipinski) > 0.0 else 0.0
    return (
        0.45 * float(qed)
        + 0.45 * float(sa)
        + 0.10 * float(lipinski_norm)
    )


def _v8_parent_record_from_meta(name, source, mol, meta, chem_balance, logger=None):
    if mol is None:
        return None
    summary = _molecule_summary_for_teacher(mol, chem_balance)
    if not summary:
        return None
    merged_meta = dict(meta or {})
    merged_meta.setdefault('smiles', summary.get('smiles'))
    raw_score_a = merged_meta.get('score_only_1')
    raw_score_b = merged_meta.get('score_only_2')
    raw_min_a = merged_meta.get('minimize_1')
    raw_min_b = merged_meta.get('minimize_2')
    raw_dock_a = merged_meta.get('dock_1')
    raw_dock_b = merged_meta.get('dock_2')
    raw_full_combined = None if raw_dock_a is None or raw_dock_b is None else float(raw_dock_a) + float(raw_dock_b)
    raw_full_bottleneck = None if raw_dock_a is None or raw_dock_b is None else max(float(raw_dock_a), float(raw_dock_b))
    return {
        'name': str(name),
        'source': str(source),
        'mol': mol,
        'meta': merged_meta,
        'summary': summary,
        'weak_target': _weak_target_from_meta(merged_meta),
        'failure_tags': _failure_tags_from_meta(merged_meta),
        'parent_cheap_dock_pos': float(merged_meta.get('score_only_combined', 0.0)) + float(merged_meta.get('minimize_combined', 0.0)),
        'parent_full_dock_pos': float(merged_meta.get('dock_combined', 0.0)),
        'parent_full_dock_bottleneck': float(merged_meta.get('dock_bottleneck', 0.0)),
        'parent_selection_score': float(merged_meta.get('selection_score', 0.0)),
        'raw_score_target_a': None if raw_score_a is None else float(raw_score_a),
        'raw_score_target_b': None if raw_score_b is None else float(raw_score_b),
        'raw_min_target_a': None if raw_min_a is None else float(raw_min_a),
        'raw_min_target_b': None if raw_min_b is None else float(raw_min_b),
        'raw_full_target_a': None if raw_dock_a is None else float(raw_dock_a),
        'raw_full_target_b': None if raw_dock_b is None else float(raw_dock_b),
        'raw_full_combined': raw_full_combined,
        'raw_full_bottleneck': raw_full_bottleneck,
    }


def load_v8_history_parent(args, chem_balance, logger=None):
    sample_path = str(getattr(args, 'v8_history_sample_path', '') or '').strip()
    if not sample_path or not os.path.exists(sample_path):
        return None
    try:
        history = safe_torch_load(sample_path, map_location='cpu')
    except Exception as exc:
        if logger is not None:
            logger.warning('Failed to load v8 history sample %s: %s', sample_path, exc)
        return None
    history_mols = list(history.get('mols', []))
    if not history_mols:
        return None
    selected_indices = [int(idx) for idx in history.get('selected_indices', [])]
    if not selected_indices:
        return None
    chosen_global = int(selected_indices[0])
    stage2 = list(history.get('union_pool_stage2_dock_ranking', []))
    cand = list(history.get('candidate_ranking', []))
    meta_map = {int(idx): dict(meta) for idx, meta in (stage2 if stage2 else cand)}
    meta = meta_map.get(chosen_global, {})
    mol = history_mols[0] if history_mols else None
    record = _v8_parent_record_from_meta(
        name='history_v5_parent_0',
        source='history_v5',
        mol=mol,
        meta=meta,
        chem_balance=chem_balance,
        logger=logger,
    )
    if record is None:
        return None
    return record


def load_v9_archive_records(args, chem_balance, logger=None):
    sample_path = str(getattr(args, 'v9_archive_sample_path', '') or '').strip()
    if bool(getattr(args, 'enable_v10_hybrid_archive', False)):
        sample_path = str(getattr(args, 'v10_archive_sample_path', '') or sample_path).strip()
    if bool(getattr(args, 'enable_v10_1_hybrid_archive', False)):
        sample_path = str(getattr(args, 'v10_1_archive_sample_path', '') or sample_path).strip()
    if bool(getattr(args, 'enable_v10_1d_fix1_frontier', False)):
        sample_path = str(getattr(args, 'v10_1_archive_sample_path', '') or sample_path).strip()
    if bool(getattr(args, 'enable_v10_1d_fix4_dock', False)):
        sample_path = str(getattr(args, 'v10_1_archive_sample_path', '') or sample_path).strip()
    if bool(getattr(args, 'enable_v10_2_hybrid_archive', False)):
        sample_path = str(getattr(args, 'v10_2_archive_sample_path', '') or sample_path).strip()
    elif bool(getattr(args, 'enable_v11_factory', False)):
        sample_path = str(getattr(args, 'v11_archive_sample_path', '') or sample_path).strip()
    if bool(getattr(args, 'enable_v11_1_delta_factory', False)):
        sample_path = str(getattr(args, 'v11_1_archive_sample_path', '') or sample_path).strip()
    if not sample_path or not os.path.exists(sample_path):
        return []
    try:
        archive_data = safe_torch_load(sample_path, map_location='cpu')
    except Exception as exc:
        if logger is not None:
            logger.warning('Failed to load v9 archive sample %s: %s', sample_path, exc)
        return []
    archive_mols = list(archive_data.get('mols', []))
    selected_indices = [int(idx) for idx in archive_data.get('selected_indices', [])]
    stage2 = list(archive_data.get('union_pool_stage2_dock_ranking', []))
    ranking = list(archive_data.get('candidate_ranking', []))
    meta_map = {int(idx): dict(meta) for idx, meta in (stage2 if stage2 else ranking)}
    archive_records = []
    for local_idx, mol in enumerate(archive_mols[:max(1, int(getattr(args, 'v9_archive_topk', 3)))]):
        if mol is None:
            continue
        global_idx = selected_indices[local_idx] if local_idx < len(selected_indices) else local_idx
        meta = meta_map.get(int(global_idx), {})
        record = _v8_parent_record_from_meta(
            name=f'archive_{local_idx + 1}',
            source='archive',
            mol=mol,
            meta=meta,
            chem_balance=chem_balance,
            logger=logger,
        )
        if record is not None:
            record['archive_local_index'] = int(local_idx)
            record['archive_global_index'] = int(global_idx)
            archive_records.append(record)
    return archive_records


def build_v9_parent_pool(args, archive_records, candidate_ranking, gen_mols, dock_ctx, chem_balance, logger=None):
    if not bool(getattr(args, 'enable_v9_accept_only_archive', False)):
        return []
    parents = []
    seen_smiles = set()

    def add_record(record):
        if record is None:
            return
        smiles = str(record.get('summary', {}).get('smiles', '') or '')
        if not smiles or smiles in seen_smiles:
            return
        seen_smiles.add(smiles)
        parents.append(record)

    for record in list(archive_records or [])[:max(1, int(getattr(args, 'v9_archive_topk', 3)))]:
        add_record(record)

    main_needed = max(0, int(getattr(args, 'v9_parent_topk', 5)) - len(parents))
    if main_needed <= 0:
        return parents[:max(1, int(getattr(args, 'v9_parent_topk', 5)))]
    for idx, meta in list(candidate_ranking or [])[:max(2, main_needed)]:
        mol = gen_mols[int(idx)] if int(idx) < len(gen_mols) else None
        if mol is None:
            continue
        dock_metrics = score_noise_program_docking_proxy(
            dock_ctx,
            gen_mols,
            ranked_items=[(int(idx), dict(meta))],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize', 'dock'),
            vina_seed=int(args.vina_seed),
        )
        merged_meta = dict(meta)
        merged_meta.update(dock_metrics)
        record = _v8_parent_record_from_meta(
            name=f'main_{len(parents) + 1}',
            source='pool_a_main',
            mol=mol,
            meta=merged_meta,
            chem_balance=chem_balance,
            logger=logger,
        )
        add_record(record)
        if len(parents) >= int(getattr(args, 'v9_parent_topk', 5)):
            break
    return parents[:max(1, int(getattr(args, 'v9_parent_topk', 5)))]


def _v9_extract_parent_edits(parsed_payload):
    parent_map = {}
    for item in list((parsed_payload or {}).get('responses', [])):
        if not isinstance(item, dict):
            continue
        parent_name = str(item.get('reference_parent_name', '')).strip()
        if not parent_name:
            continue
        parent_map[parent_name] = list(item.get('edits', []))[:3]
    return parent_map


def build_v9_molecule_exploit_pool(args, pair_summary, parent_records, chem_balance, logger=None):
    if not bool(getattr(args, 'enable_v9_accept_only_archive', False)):
        return [], [], []
    memory_examples = list(getattr(args, '_v9_memory_examples', []) or [])[:4]
    payload = build_v9_molecule_mutation_payload(
        pair_summary,
        parent_records,
        memory_examples=memory_examples,
        max_edits_per_parent=int(getattr(args, 'v9_edits_per_parent', 3)),
        max_atom_delta=int(getattr(args, 'v9_max_atom_delta', 3)),
        qed_drop_tolerance=float(getattr(args, 'v9_qed_drop_tolerance', 0.05)),
        sa_drop_tolerance=float(getattr(args, 'v9_sa_drop_tolerance', 0.04)),
    )
    raw, parsed, error = call_v9_molecule_mutation(
        payload,
        logger=logger,
        timeout=int(getattr(args, 'llm_timeout', 180)),
        max_retries=int(getattr(args, 'llm_retries', 2)),
        retry_backoff=float(getattr(args, 'llm_retry_backoff', 2.0)),
    )
    parent_edits = _v9_extract_parent_edits(parsed)
    exploit_records = []
    gate_metrics = []
    for parent in list(parent_records or []):
        parent_name = str(parent.get('name', 'archive_parent'))
        parent_summary = dict(parent.get('summary', {}))
        parent_fp = parent_summary.get('fingerprint')
        parent_qed = float(parent_summary.get('qed', 0.0))
        parent_sa = float(parent_summary.get('sa', 0.0))
        parent_lipinski = int(parent_summary.get('lipinski', 0))
        qed_floor = float(parent_qed) - float(getattr(args, 'v9_qed_drop_tolerance', 0.05))
        sa_floor = float(parent_sa) - float(getattr(args, 'v9_sa_drop_tolerance', 0.04))
        for proposal_idx, proposal in enumerate(list(parent_edits.get(parent_name, []))[:max(1, int(getattr(args, 'v9_edits_per_parent', 3)))]):
            smiles = str(proposal.get('edited_smiles', '')).strip()
            mol = _embed_smiles_to_mol(smiles)
            summary = _molecule_summary_for_teacher(mol, chem_balance)
            tanimoto = 0.0
            if mol is not None and parent_fp is not None and summary.get('fingerprint') is not None:
                tanimoto = float(DataStructs.TanimotoSimilarity(parent_fp, summary['fingerprint']))
            atom_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
            chem_pass = False
            chem_reason = 'invalid_mol'
            if mol is not None:
                chem_reason = 'passed'
                if atom_delta > int(getattr(args, 'v9_max_atom_delta', 3)):
                    chem_reason = 'atom_delta_exceeded'
                elif tanimoto < float(getattr(args, 'v9_tanimoto_min', 0.40)):
                    chem_reason = 'tanimoto_too_low'
                elif tanimoto > float(getattr(args, 'v9_tanimoto_max', 0.92)):
                    chem_reason = 'tanimoto_too_high'
                elif float(summary.get('qed', 0.0)) < qed_floor:
                    chem_reason = 'qed_below_floor'
                elif float(summary.get('sa', 0.0)) < sa_floor:
                    chem_reason = 'sa_below_floor'
                elif int(summary.get('lipinski', 0)) < parent_lipinski:
                    chem_reason = 'lipinski_below_parent'
                else:
                    chem_pass = True
            record = {
                'name': f'exploit_{len(exploit_records):03d}',
                'reference_parent_name': parent_name,
                'source_lane': 'pool_b_molecule_exploit',
                'edited_smiles': smiles,
                'edit_intent': str(proposal.get('edit_intent', 'balanced')),
                'edit_rationale_tag': str(proposal.get('edit_rationale_tag', 'scaffold_local_substitution')),
                'expected_effects': list(proposal.get('expected_effects', [])),
                'rdkit_valid': bool(mol is not None),
                'atom_delta': int(atom_delta),
                'tanimoto_to_parent': float(tanimoto),
                'chem_gate_pass': bool(chem_pass),
                'chem_gate_reason': chem_reason,
                'parent_record': dict(parent),
                'mol': mol,
                'meta': dict(summary),
                'summary': dict(summary),
                'origin_label': 'pool_b_molecule_exploit',
                'raw_score_target_a': None,
                'raw_score_target_b': None,
                'raw_min_target_a': None,
                'raw_min_target_b': None,
                'raw_full_target_a': None,
                'raw_full_target_b': None,
                'raw_full_combined': None,
                'raw_full_bottleneck': None,
                'metrics': {
                    'qed': float(summary.get('qed', 0.0)),
                    'sa': float(summary.get('sa', 0.0)),
                    'lipinski': int(summary.get('lipinski', 0)),
                },
            }
            gate_metrics.append({
                'proposal_index': int(len(exploit_records)),
                'stage': 'chem_gate',
                'parent_name': parent_name,
                'origin_label': 'pool_b_molecule_exploit',
                'chem_gate_valid': bool(mol is not None),
                'chem_gate_pass': bool(chem_pass),
                'chem_gate_reason': chem_reason,
                'atom_delta': int(atom_delta),
                'tanimoto_to_parent': float(tanimoto),
            })
            if chem_pass:
                exploit_records.append(record)
    if logger is not None:
        logger.info('[SMAN8 v9] archive parents=%d exploit_after_chem=%d', len(parent_records or []), len(exploit_records))
    return exploit_records, gate_metrics, [{'payload': payload, 'raw': raw, 'parsed': parsed, 'error': error}]


def _v9_raw_combined(record):
    raw_a = record.get('raw_full_target_a')
    raw_b = record.get('raw_full_target_b')
    if raw_a is None or raw_b is None:
        return None
    return float(raw_a) + float(raw_b)


def _v9_raw_bottleneck(record):
    raw_a = record.get('raw_full_target_a')
    raw_b = record.get('raw_full_target_b')
    if raw_a is None or raw_b is None:
        return None
    return max(float(raw_a), float(raw_b))


def _v9_acceptance_for_pair(incumbent, challenger, args):
    inc_sum = dict(incumbent.get('summary', {}))
    ch_sum = dict(challenger.get('summary', {}))
    chemistry_checks = {
        'qed_ok': float(ch_sum.get('qed', 0.0)) >= float(inc_sum.get('qed', 0.0)) - float(getattr(args, 'v9_qed_accept_tolerance', 0.01)),
        'sa_ok': float(ch_sum.get('sa', 0.0)) >= float(inc_sum.get('sa', 0.0)) - float(getattr(args, 'v9_sa_accept_tolerance', 0.01)),
        'lipinski_ok': int(ch_sum.get('lipinski', 0)) >= int(inc_sum.get('lipinski', 0)),
    }
    inc_a = incumbent.get('raw_full_target_a')
    inc_b = incumbent.get('raw_full_target_b')
    ch_a = challenger.get('raw_full_target_a')
    ch_b = challenger.get('raw_full_target_b')
    target_a_better = False
    target_b_better = False
    if None not in (inc_a, ch_a):
        target_a_better = float(ch_a) < float(inc_a)
    if None not in (inc_b, ch_b):
        target_b_better = float(ch_b) < float(inc_b)
    inc_combined = _v9_raw_combined(incumbent)
    ch_combined = _v9_raw_combined(challenger)
    inc_bottleneck = _v9_raw_bottleneck(incumbent)
    ch_bottleneck = _v9_raw_bottleneck(challenger)
    dock_checks = {
        'target_a_better': bool(target_a_better),
        'target_b_better': bool(target_b_better),
        'combined_better': bool(ch_combined is not None and inc_combined is not None and float(ch_combined) < float(inc_combined)),
        'bottleneck_better': bool(ch_bottleneck is not None and inc_bottleneck is not None and float(ch_bottleneck) < float(inc_bottleneck)),
    }
    accepted = False
    rule = 'rejected_dock'
    reason = 'dock_not_improved'
    if not chemistry_checks['qed_ok']:
        rule = 'rejected_qed'
        reason = 'qed_regression'
    elif not chemistry_checks['sa_ok']:
        rule = 'rejected_sa'
        reason = 'sa_regression'
    elif not chemistry_checks['lipinski_ok']:
        rule = 'rejected_lipinski'
        reason = 'lipinski_regression'
    elif dock_checks['target_a_better'] and dock_checks['target_b_better']:
        accepted = True
        rule = 'dominates_both_targets'
        reason = 'full_dock_strict_improvement'
    elif dock_checks['combined_better'] and dock_checks['bottleneck_better']:
        accepted = True
        rule = 'combined_and_bottleneck_better'
        reason = 'combined_and_bottleneck_improvement'
    return chemistry_checks, dock_checks, accepted, rule, reason


def accept_into_v9_archive(args, archive_records, exploit_records, main_parent_records, logger=None):
    current_archive = [deepcopy(record) for record in list(archive_records or [])[:max(1, int(getattr(args, 'v9_archive_topk', 3)))]]
    archive_updates = []
    acceptance_log = []
    challengers = []
    for record in list(exploit_records or []):
        challengers.append(dict(record))
    for record in list(main_parent_records or []):
        challenger = {
            'reference_parent_name': str(record.get('name', 'main_parent')),
            'source_lane': 'pool_a_main',
            'edited_smiles': str(record.get('summary', {}).get('smiles', '')),
            'edit_intent': 'balanced',
            'edit_rationale_tag': 'main_pool_candidate',
            'expected_effects': [],
            'rdkit_valid': True,
            'atom_delta': 0,
            'tanimoto_to_parent': 1.0,
            'chem_gate_pass': True,
            'chem_gate_reason': 'main_pool_candidate',
            'parent_record': dict(record),
            'mol': record.get('mol'),
            'meta': dict(record.get('meta', {})),
            'origin_label': 'pool_a_main',
            'metrics': {
                'qed': float(record.get('summary', {}).get('qed', 0.0)),
                'sa': float(record.get('summary', {}).get('sa', 0.0)),
                'lipinski': int(record.get('summary', {}).get('lipinski', 0)),
            },
        }
        challenger.update({
            'name': str(record.get('name')),
            'summary': dict(record.get('summary', {})),
            'raw_full_target_a': record.get('raw_full_target_a'),
            'raw_full_target_b': record.get('raw_full_target_b'),
            'raw_full_combined': record.get('raw_full_combined'),
            'raw_full_bottleneck': record.get('raw_full_bottleneck'),
        })
        challengers.append(challenger)
    challengers.sort(
        key=lambda item: (
            1e9 if _v9_raw_combined(item) is None else float(_v9_raw_combined(item)),
            1e9 if _v9_raw_bottleneck(item) is None else float(_v9_raw_bottleneck(item)),
            -float(item.get('metrics', {}).get('qed', 0.0)),
            -float(item.get('metrics', {}).get('sa', 0.0)),
        )
    )
    for challenger in challengers:
        if len(current_archive) < max(1, int(getattr(args, 'v9_archive_topk', 3))):
            break
        ref_name = str(challenger.get('reference_parent_name', '') or '')
        incumbent = None
        incumbent_idx = None
        if ref_name:
            for idx, item in enumerate(current_archive):
                if str(item.get('name', '')) == ref_name:
                    incumbent = item
                    incumbent_idx = idx
                    break
        if incumbent is None:
            scored = sorted(
                enumerate(current_archive),
                key=lambda item: (
                    -1e9 if _v9_raw_combined(item[1]) is None else float(_v9_raw_combined(item[1])),
                    -1e9 if _v9_raw_bottleneck(item[1]) is None else float(_v9_raw_bottleneck(item[1])),
                ),
                reverse=True,
            )
            if not scored:
                continue
            incumbent_idx, incumbent = scored[0]
        chemistry_checks, dock_checks, accepted, rule, reason = _v9_acceptance_for_pair(incumbent, challenger, args)
        log_entry = {
            'schema_name': 'sman8_v9_acceptance_log_v1',
            'incumbent_name': str(incumbent.get('name', 'archive_incumbent')),
            'challenger_name': str(challenger.get('name', challenger.get('edited_smiles', 'challenger')) or challenger.get('edited_smiles', 'challenger')),
            'chemistry_checks': chemistry_checks,
            'dock_checks': dock_checks,
            'acceptance_rule': rule,
            'accepted': bool(accepted),
            'reason': reason,
        }
        acceptance_log.append(log_entry)
        if not accepted:
            continue
        replacement = deepcopy(challenger)
        replacement['name'] = str(challenger.get('name', challenger.get('edited_smiles', 'exploit_candidate')) or challenger.get('edited_smiles', 'exploit_candidate'))
        replacement['source'] = str(challenger.get('source_lane', challenger.get('origin_label', 'pool_b_molecule_exploit')))
        if 'summary' not in replacement:
            replacement['summary'] = _molecule_summary_for_teacher(replacement.get('mol'), {'enabled': True})
        current_archive[int(incumbent_idx)] = replacement
        archive_updates.append({
            'replaced': str(incumbent.get('name', 'archive_incumbent')),
            'replacement': str(replacement.get('name', 'challenger')),
            'source_lane': str(replacement.get('source', replacement.get('source_lane', 'pool_b_molecule_exploit'))),
            'acceptance_rule': rule,
            'reason': reason,
        })
    current_archive.sort(
        key=lambda item: (
            1e9 if _v9_raw_combined(item) is None else float(_v9_raw_combined(item)),
            1e9 if _v9_raw_bottleneck(item) is None else float(_v9_raw_bottleneck(item)),
            -float(item.get('summary', {}).get('qed', 0.0)),
            -float(item.get('summary', {}).get('sa', 0.0)),
        )
    )
    if logger is not None:
        logger.info('[SMAN8 v9] archive updates=%d final_archive=%s', len(archive_updates), [item.get('name') for item in current_archive])
    return current_archive, acceptance_log, archive_updates


def _v10_default_memory_path():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'repro', 'v10_exploit_memory.jsonl'))


def _v10_memory_path(args):
    return str(getattr(args, 'v10_memory_path', '') or _v10_default_memory_path())


def _v10_bucket_int(value, width):
    try:
        value = int(value)
    except Exception:
        value = 0
    width = max(1, int(width))
    return int(value // width)


def _v10_mol_descriptors(mol):
    mol = Chem.RemoveHs(mol) if mol is not None else None
    if mol is None:
        return {'hetero_count': 0, 'ring_count': 0}
    hetero_count = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() not in (1, 6))
    ring_count = int(rdMolDescriptors.CalcNumRings(mol))
    return {
        'hetero_count': int(hetero_count),
        'ring_count': int(ring_count),
    }


def _v10_build_memory_query(parent_record):
    parent_record = dict(parent_record or {})
    desc = _v10_mol_descriptors(parent_record.get('mol'))
    return {
        'weak_target': str(parent_record.get('weak_target', 'target_b')),
        'chem_fragile': bool(parent_record.get('chem_fragile', False)),
        'hetero_bucket': _v10_bucket_int(desc.get('hetero_count', 0), 2),
        'ring_bucket': _v10_bucket_int(desc.get('ring_count', 0), 1),
    }


def load_v10_memory_records(path_hint):
    path = str(path_hint or '').strip()
    if not path or not os.path.exists(path):
        return []
    records = []
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except Exception:
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except Exception:
        return []
    return records


def retrieve_v10_memory(parent_record, topk=3, path_hint=''):
    query = _v10_build_memory_query(parent_record)
    scored = []
    for record in load_v10_memory_records(path_hint):
        score = 0
        if str(record.get('weak_target', '')) == query['weak_target']:
            score += 3
        if bool(record.get('chem_fragile', False)) == query['chem_fragile']:
            score += 2
        if int(record.get('hetero_bucket', -1)) == query['hetero_bucket']:
            score += 1
        if int(record.get('ring_bucket', -1)) == query['ring_bucket']:
            score += 1
        if score <= 0:
            continue
        scored.append((score, record))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [dict(item[1]) for item in scored[:max(0, int(topk))]]


def append_v10_memory_records(records, path_hint=''):
    path = str(path_hint or _v10_default_memory_path())
    valid_records = [dict(record) for record in list(records or []) if isinstance(record, dict)]
    if not valid_records:
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as handle:
        for record in valid_records:
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + '\n')
    return len(valid_records)


def _v10_1_default_memory_path():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'repro', 'v10_1_action_memory.jsonl'))


def _v10_1_memory_path(args):
    return str(getattr(args, 'v10_1_memory_path', '') or _v10_1_default_memory_path())


def load_v10_1_memory_records(path_hint):
    path = str(path_hint or '').strip()
    if not path or not os.path.exists(path):
        return []
    records = []
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except Exception:
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except Exception:
        return []
    return records


def retrieve_v10_1_memory(parent_record, topk=3, path_hint=''):
    query = _v10_build_memory_query(parent_record)
    scored = []
    for record in load_v10_1_memory_records(path_hint):
        score = 0
        if str(record.get('weak_target', '')) == query['weak_target']:
            score += 3
        if bool(record.get('chem_fragile', False)) == query['chem_fragile']:
            score += 2
        if int(record.get('hetero_bucket', -1)) == query['hetero_bucket']:
            score += 1
        if int(record.get('ring_bucket', -1)) == query['ring_bucket']:
            score += 1
        if score <= 0:
            continue
        scored.append((score, record))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [dict(item[1]) for item in scored[:max(0, int(topk))]]


def append_v10_1_memory_records(records, path_hint=''):
    path = str(path_hint or _v10_1_default_memory_path())
    valid_records = [dict(record) for record in list(records or []) if isinstance(record, dict)]
    if not valid_records:
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as handle:
        for record in valid_records:
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + '\n')
    return len(valid_records)


def _v10_2_default_memory_path():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'repro', 'v10_2_action_memory.jsonl'))


def _v10_2_memory_path(args):
    return str(getattr(args, 'v10_2_memory_path', '') or _v10_2_default_memory_path())


def load_v10_2_memory_records(path_hint):
    path = str(path_hint or '').strip()
    if not path or not os.path.exists(path):
        return []
    records = []
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except Exception:
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except Exception:
        return []
    return records


def retrieve_v10_2_memory(parent_record, topk=3, path_hint=''):
    query = _v10_build_memory_query(parent_record)
    scored = []
    for record in load_v10_2_memory_records(path_hint):
        score = 0
        if str(record.get('weak_target', '')) == query['weak_target']:
            score += 3
        if bool(record.get('chem_fragile', False)) == query['chem_fragile']:
            score += 2
        if int(record.get('hetero_bucket', -1)) == query['hetero_bucket']:
            score += 1
        if int(record.get('ring_bucket', -1)) == query['ring_bucket']:
            score += 1
        if score <= 0:
            continue
        scored.append((score, record))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [dict(item[1]) for item in scored[:max(0, int(topk))]]


def append_v10_2_memory_records(records, path_hint=''):
    path = str(path_hint or _v10_2_default_memory_path())
    valid_records = [dict(record) for record in list(records or []) if isinstance(record, dict)]
    if not valid_records:
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as handle:
        for record in valid_records:
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + '\n')
    return len(valid_records)


def _v10_annotate_parent_record(record, is_archive_incumbent):
    annotated = dict(record)
    summary = dict(annotated.get('summary', {}))
    chem_fragile = bool(float(summary.get('qed', 1.0)) < 0.50 or float(summary.get('sa', 1.0)) < 0.56)
    failure_tags = list(annotated.get('failure_tags', []))
    annotated['chem_fragile'] = chem_fragile
    annotated['is_archive_incumbent'] = bool(is_archive_incumbent)
    annotated['last_dock_margin'] = float(annotated.get('raw_full_bottleneck') or 0.0)
    annotated['why_not_accepted_last_time'] = 'archive_incumbent' if is_archive_incumbent else 'best_main_challenger'
    annotated['failure_tags'] = failure_tags
    return annotated


def build_v10_parent_pool(args, archive_records, candidate_ranking, gen_mols, dock_ctx, chem_balance, logger=None):
    if not (
        bool(getattr(args, 'enable_v10_hybrid_archive', False))
        or bool(getattr(args, 'enable_v10_1_hybrid_archive', False))
        or bool(getattr(args, 'enable_v10_2_hybrid_archive', False))
    ):
        return []
    parents = []
    seen_smiles = set()

    def add_record(record, is_archive):
        if record is None:
            return
        summary = dict(record.get('summary', {}))
        smiles = str(summary.get('smiles', '') or '')
        if not smiles or smiles in seen_smiles:
            return
        seen_smiles.add(smiles)
        parents.append(_v10_annotate_parent_record(record, is_archive_incumbent=is_archive))

    for record in list(archive_records or [])[:3]:
        add_record(record, True)

    for idx, meta in list(candidate_ranking or []):
        mol = gen_mols[int(idx)] if int(idx) < len(gen_mols) else None
        if mol is None:
            continue
        dock_metrics = score_noise_program_docking_proxy(
            dock_ctx,
            gen_mols,
            ranked_items=[(int(idx), dict(meta))],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize', 'dock'),
            vina_seed=int(args.vina_seed),
        )
        merged_meta = dict(meta)
        merged_meta.update(dock_metrics)
        record = _v8_parent_record_from_meta(
            name='main_1',
            source='pool_a_main',
            mol=mol,
            meta=merged_meta,
            chem_balance=chem_balance,
            logger=logger,
        )
        add_record(record, False)
        if len(parents) >= max(1, int(getattr(args, 'v10_parent_topk', 4))):
            break
    return parents[:max(1, int(getattr(args, 'v10_parent_topk', 4)))]


def build_v10_1_parent_pool(args, archive_records, candidate_ranking, gen_mols, dock_ctx, chem_balance, logger=None):
    parents = build_v10_parent_pool(args, archive_records, candidate_ranking, gen_mols, dock_ctx, chem_balance, logger=logger)
    return parents[:max(1, int(getattr(args, 'v10_1_parent_topk', 4)))]


def _v10_1d_canonical_smiles(mol):
    if mol is None:
        return ''
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True)
    except Exception:
        return _safe_smiles(mol) or ''


def _v10_1d_combined(value_a, value_b):
    if value_a is None or value_b is None:
        return None
    if not isinstance(value_a, (int, float)) or not isinstance(value_b, (int, float)):
        return None
    if not math.isfinite(float(value_a)) or not math.isfinite(float(value_b)):
        return None
    return float(value_a) + float(value_b)


def _v10_1d_fingerprint(mol):
    mol = Chem.RemoveHs(mol) if mol is not None else None
    if mol is None:
        return None
    try:
        return rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
    except Exception:
        return None


def _v10_1d_novelty_to_refs(fp, ref_fps):
    ref_fps = [item for item in list(ref_fps or []) if item is not None]
    if fp is None or not ref_fps:
        return 0.0
    max_similarity = max(float(DataStructs.TanimotoSimilarity(fp, ref_fp)) for ref_fp in ref_fps)
    return float(max(0.0, 1.0 - max_similarity))


def _v10_1d_balanced_rank_key(record):
    summary = dict(record.get('summary', {}))
    return (
        1e9 if record.get('raw_min_combined') is None else float(record.get('raw_min_combined')),
        1e9 if record.get('raw_score_combined') is None else float(record.get('raw_score_combined')),
        -float(summary.get('sa', 0.0)),
        -float(summary.get('qed', 0.0)),
        -float(record.get('novelty_to_incumbents', 0.0)),
        str(record.get('name', '')),
    )


def _v10_1d_parent_selection_key(record):
    summary = dict(record.get('summary', {}))
    return (
        -float(record.get('novelty_to_incumbents', 0.0)),
        1e9 if record.get('raw_score_combined') is None else float(record.get('raw_score_combined')),
        -float(summary.get('qed', 0.0)),
        -float(summary.get('sa', 0.0)),
        str(summary.get('smiles', '')),
    )


def _v10_1d_max_heavy_degree(mol):
    mol = Chem.RemoveHs(mol) if mol is not None else None
    if mol is None:
        return 0
    try:
        return max(
            (sum(1 for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() > 1) for atom in mol.GetAtoms()),
            default=0,
        )
    except Exception:
        return 0


def build_v10_1d_parent_pool(args, archive_records, candidate_ranking, gen_mols, dock_ctx, chem_balance, logger=None):
    parents = []
    incumbent_records = []
    seen_smiles = set()

    for archive_idx, record in enumerate(list(archive_records or [])[:3]):
        annotated = _v10_annotate_parent_record(record, is_archive_incumbent=True)
        annotated['archive_local_index'] = int(archive_idx)
        summary = dict(annotated.get('summary', {}))
        smiles = str(summary.get('smiles', '') or '')
        if not smiles or smiles in seen_smiles:
            continue
        seen_smiles.add(smiles)
        parents.append(annotated)
        incumbent_records.append(annotated)

    if not incumbent_records:
        return []

    baseline_qed = float(sum(float(item.get('summary', {}).get('qed', 0.0)) for item in incumbent_records) / len(incumbent_records))
    baseline_sa = float(sum(float(item.get('summary', {}).get('sa', 0.0)) for item in incumbent_records) / len(incumbent_records))
    incumbent_fps = [_v10_1d_fingerprint(item.get('mol')) for item in incumbent_records]
    extra_candidates = []
    relaxed_extra_candidates = []
    scan_limit = max(6, int(getattr(args, 'v10_1d_parent_candidate_scan', 24)))
    parent_quota = max(0, int(getattr(args, 'v10_1d_parent_topk', 6)) - len(incumbent_records))
    fix3_relaxed_parent_fallback = bool(getattr(args, 'v10_1d_fix3_relaxed_parent_fallback', False))
    relaxed_parent_min_novelty = float(getattr(args, 'v10_1d_fix3_parent_min_novelty', 0.02))
    ranked_meta_by_idx = {int(idx): dict(meta) for idx, meta in list(candidate_ranking or [])}
    scanned_candidate_indices = set()

    def maybe_build_extra_record(mol, meta, strict_parent_ok, parent_selection_mode):
        if mol is None:
            return None
        smiles = _v10_1d_canonical_smiles(mol)
        if not smiles or smiles in seen_smiles:
            return None
        summary = _molecule_summary_for_teacher(mol, chem_balance)
        if not summary:
            return None
        fp = summary.get('fingerprint')
        novelty_to_incumbents = float(_v10_1d_novelty_to_refs(fp, incumbent_fps))
        if not strict_parent_ok and novelty_to_incumbents < relaxed_parent_min_novelty:
            return None
        cheap_metrics = score_noise_program_docking_proxy(
            dock_ctx,
            [mol],
            ranked_items=[(0, dict(meta))],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize'),
            vina_seed=int(args.vina_seed),
        )
        if not bool(cheap_metrics.get('score_only_valid', False)) or not bool(cheap_metrics.get('minimize_valid', False)):
            return None
        merged_meta = dict(meta)
        merged_meta.update(cheap_metrics)
        record = _v8_parent_record_from_meta(
            name=f'main_{len(extra_candidates) + len(relaxed_extra_candidates) + 1}',
            source='pool_a_main',
            mol=mol,
            meta=merged_meta,
            chem_balance=chem_balance,
            logger=logger,
        )
        if record is None:
            return None
        record = _v10_annotate_parent_record(record, is_archive_incumbent=False)
        record['novelty_to_incumbents'] = float(novelty_to_incumbents)
        record['raw_score_combined'] = _v10_1d_combined(record.get('raw_score_target_a'), record.get('raw_score_target_b'))
        record['raw_min_combined'] = _v10_1d_combined(record.get('raw_min_target_a'), record.get('raw_min_target_b'))
        record['parent_selection_mode'] = str(parent_selection_mode)
        return record

    for idx, meta in list(candidate_ranking or [])[:scan_limit]:
        scanned_candidate_indices.add(int(idx))
        mol = gen_mols[int(idx)] if int(idx) < len(gen_mols) else None
        if mol is None:
            continue
        smiles = _v10_1d_canonical_smiles(mol)
        if not smiles or smiles in seen_smiles:
            continue
        summary = _molecule_summary_for_teacher(mol, chem_balance)
        if not summary:
            continue
        strict_parent_ok = (
            float(summary.get('qed', 0.0)) >= baseline_qed - 0.03
            and float(summary.get('sa', 0.0)) >= baseline_sa - 0.03
        )
        if not strict_parent_ok and not fix3_relaxed_parent_fallback:
            continue
        record = maybe_build_extra_record(
            mol,
            meta,
            strict_parent_ok=strict_parent_ok,
            parent_selection_mode='strict' if strict_parent_ok else 'relaxed_fallback',
        )
        if record is None:
            continue
        if strict_parent_ok:
            extra_candidates.append(record)
        else:
            relaxed_extra_candidates.append(record)

    if fix3_relaxed_parent_fallback and (len(extra_candidates) + len(relaxed_extra_candidates)) < parent_quota:
        fallback_scan_limit = max(scan_limit, min(len(gen_mols), scan_limit * 4))
        for idx in range(fallback_scan_limit):
            if idx in scanned_candidate_indices:
                continue
            mol = gen_mols[int(idx)] if int(idx) < len(gen_mols) else None
            if mol is None:
                continue
            smiles = _v10_1d_canonical_smiles(mol)
            if not smiles or smiles in seen_smiles:
                continue
            summary = _molecule_summary_for_teacher(mol, chem_balance)
            if not summary:
                continue
            strict_parent_ok = (
                float(summary.get('qed', 0.0)) >= baseline_qed - 0.03
                and float(summary.get('sa', 0.0)) >= baseline_sa - 0.03
            )
            record = maybe_build_extra_record(
                mol,
                ranked_meta_by_idx.get(int(idx), {}),
                strict_parent_ok=False if not strict_parent_ok else True,
                parent_selection_mode='relaxed_generated' if not strict_parent_ok else 'strict_generated',
            )
            if record is None:
                continue
            if strict_parent_ok:
                extra_candidates.append(record)
            else:
                relaxed_extra_candidates.append(record)

    extra_candidates.sort(key=_v10_1d_parent_selection_key)
    relaxed_extra_candidates.sort(key=_v10_1d_parent_selection_key)
    selected_extra_count = 0
    for local_idx, record in enumerate(extra_candidates[:parent_quota], start=1):
        record = dict(record)
        record['name'] = f'main_{local_idx}'
        summary = dict(record.get('summary', {}))
        smiles = str(summary.get('smiles', '') or '')
        if not smiles or smiles in seen_smiles:
            continue
        seen_smiles.add(smiles)
        parents.append(record)
        selected_extra_count += 1
    if fix3_relaxed_parent_fallback and selected_extra_count < parent_quota:
        for record in relaxed_extra_candidates:
            if selected_extra_count >= parent_quota:
                break
            record = dict(record)
            summary = dict(record.get('summary', {}))
            smiles = str(summary.get('smiles', '') or '')
            if not smiles or smiles in seen_smiles:
                continue
            record['name'] = f'main_{selected_extra_count + 1}'
            seen_smiles.add(smiles)
            parents.append(record)
            selected_extra_count += 1
    if logger is not None:
        logger.info(
            '[SMAN8 v10.1d] parent pool incumbents=%d extras=%d total=%d strict_extras=%d relaxed_extras=%d',
            len(incumbent_records),
            len(parents) - len(incumbent_records),
            len(parents),
            len(extra_candidates),
            len(relaxed_extra_candidates),
        )
    return parents[:max(1, int(getattr(args, 'v10_1d_parent_topk', 6)))]


def build_v10_1d_fix4_parent_pool(args, archive_records, candidate_ranking, gen_mols, dock_ctx, chem_balance, logger=None):
    hard_qed_floor = 0.50
    hard_sa_floor = 0.50
    scan_limit = max(6, int(getattr(args, 'v10_1d_parent_candidate_scan', 32)))
    parent_topk = max(1, int(getattr(args, 'v10_1d_parent_topk', 6)))
    archive_free_mode = bool(getattr(args, 'v10_1d_fix4_archive_free_mode', False))
    incumbent_records = []
    seen_smiles = set()

    for archive_idx, record in enumerate(list(archive_records or [])[:3]):
        annotated = _v10_annotate_parent_record(record, is_archive_incumbent=True)
        annotated['archive_local_index'] = int(archive_idx)
        annotated['fix4_parent_role'] = 'anchor'
        annotated['fix4_parent_mode'] = 'archive_seeded'
        annotated['parent_selection_mode'] = 'archive_seeded'
        summary = dict(annotated.get('summary', {}))
        smiles = str(summary.get('smiles', '') or '')
        if not smiles or smiles in seen_smiles:
            continue
        seen_smiles.add(smiles)
        incumbent_records.append(annotated)

    parent_mode = 'archive_seeded' if incumbent_records and not archive_free_mode else 'archive_free'
    if parent_mode == 'archive_free':
        incumbent_records = []
        seen_smiles = set()

    ranked_meta_by_idx = {int(idx): dict(meta) for idx, meta in list(candidate_ranking or [])}
    scanned_candidate_indices = set()
    candidate_records = []

    def maybe_build_candidate(idx, mol, meta, selection_mode):
        if mol is None:
            return None
        smiles = _v10_1d_canonical_smiles(mol)
        if not smiles or smiles in seen_smiles:
            return None
        summary = _molecule_summary_for_teacher(mol, chem_balance)
        if not summary:
            return None
        if float(summary.get('qed', 0.0)) < hard_qed_floor or float(summary.get('sa', 0.0)) < hard_sa_floor:
            return None
        cheap_metrics = score_noise_program_docking_proxy(
            dock_ctx,
            [mol],
            ranked_items=[(0, dict(meta))],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize'),
            vina_seed=int(args.vina_seed),
        )
        if not bool(cheap_metrics.get('score_only_valid', False)) or not bool(cheap_metrics.get('minimize_valid', False)):
            return None
        merged_meta = dict(meta)
        merged_meta.update(cheap_metrics)
        record = _v8_parent_record_from_meta(
            name=f'fix4_pool_{len(candidate_records) + 1}',
            source='pool_a_main',
            mol=mol,
            meta=merged_meta,
            chem_balance=chem_balance,
            logger=logger,
        )
        if record is None:
            return None
        record = _v10_annotate_parent_record(record, is_archive_incumbent=False)
        record['raw_score_combined'] = _v10_1d_combined(record.get('raw_score_target_a'), record.get('raw_score_target_b'))
        record['raw_min_combined'] = _v10_1d_combined(record.get('raw_min_target_a'), record.get('raw_min_target_b'))
        record['parent_selection_mode'] = str(selection_mode)
        record['candidate_index'] = int(idx)
        return record

    for idx, meta in list(candidate_ranking or [])[:scan_limit]:
        idx = int(idx)
        scanned_candidate_indices.add(idx)
        mol = gen_mols[idx] if idx < len(gen_mols) else None
        record = maybe_build_candidate(idx, mol, meta, selection_mode='ranked_pool')
        if record is not None:
            candidate_records.append(record)

    if len(candidate_records) < scan_limit:
        fallback_scan_limit = min(len(gen_mols), max(scan_limit, int(getattr(args, 'v10_1d_restart_candidate_scan', 24))))
        for idx in range(fallback_scan_limit):
            if idx in scanned_candidate_indices:
                continue
            mol = gen_mols[idx] if idx < len(gen_mols) else None
            record = maybe_build_candidate(idx, mol, ranked_meta_by_idx.get(int(idx), {}), selection_mode='generated_pool')
            if record is not None:
                candidate_records.append(record)

    if parent_mode == 'archive_seeded':
        anchor_records = list(incumbent_records[:3])
    else:
        anchor_records = []
        archive_free_ranked = sorted(
            candidate_records,
            key=lambda record: (
                1e9 if record.get('raw_min_combined') is None else float(record.get('raw_min_combined')),
                1e9 if record.get('raw_score_combined') is None else float(record.get('raw_score_combined')),
                -float(record.get('summary', {}).get('qed', 0.0)),
                -float(record.get('summary', {}).get('sa', 0.0)),
                str(record.get('summary', {}).get('smiles', '') or ''),
            ),
        )
        for local_idx, record in enumerate(archive_free_ranked):
            if len(anchor_records) >= 3:
                break
            summary = dict(record.get('summary', {}))
            smiles = str(summary.get('smiles', '') or '')
            if not smiles or smiles in seen_smiles:
                continue
            selected = dict(record)
            selected['name'] = f'anchor_{len(anchor_records) + 1}'
            selected['is_archive_incumbent'] = True
            selected['archive_local_index'] = int(len(anchor_records))
            selected['fix4_parent_role'] = 'anchor'
            selected['fix4_parent_mode'] = 'archive_free'
            selected['parent_selection_mode'] = 'archive_free_anchor'
            seen_smiles.add(smiles)
            anchor_records.append(selected)

    anchor_fps = [_v10_1d_fingerprint(item.get('mol')) for item in anchor_records]
    extra_candidates = []
    for record in candidate_records:
        summary = dict(record.get('summary', {}))
        smiles = str(summary.get('smiles', '') or '')
        if not smiles or smiles in seen_smiles:
            continue
        selected = dict(record)
        fp = summary.get('fingerprint')
        selected['novelty_to_incumbents'] = float(_v10_1d_novelty_to_refs(fp, anchor_fps))
        selected['fix4_parent_role'] = 'extra'
        selected['fix4_parent_mode'] = parent_mode
        extra_candidates.append(selected)
    extra_candidates.sort(
        key=lambda record: (
            -float(record.get('novelty_to_incumbents', 0.0)),
            1e9 if record.get('raw_min_combined') is None else float(record.get('raw_min_combined')),
            1e9 if record.get('raw_score_combined') is None else float(record.get('raw_score_combined')),
            -float(record.get('summary', {}).get('qed', 0.0)),
            -float(record.get('summary', {}).get('sa', 0.0)),
            str(record.get('summary', {}).get('smiles', '') or ''),
        )
    )

    parents = list(anchor_records)
    for record in extra_candidates:
        if len(parents) >= parent_topk:
            break
        summary = dict(record.get('summary', {}))
        smiles = str(summary.get('smiles', '') or '')
        if not smiles or smiles in seen_smiles:
            continue
        selected = dict(record)
        selected['name'] = f'main_{len(parents) - len(anchor_records) + 1}'
        selected['is_archive_incumbent'] = False
        seen_smiles.add(smiles)
        parents.append(selected)

    selection_summary = []
    for record in parents:
        summary = dict(record.get('summary', {}))
        selection_summary.append({
            'name': str(record.get('name', 'parent')),
            'role': str(record.get('fix4_parent_role', 'extra')),
            'mode': str(record.get('fix4_parent_mode', parent_mode)),
            'selection_mode': str(record.get('parent_selection_mode', '')),
            'smiles': str(summary.get('smiles', '') or ''),
            'qed': float(summary.get('qed', 0.0)),
            'sa': float(summary.get('sa', 0.0)),
            'combined_min': (
                float(record.get('raw_min_combined'))
                if isinstance(record.get('raw_min_combined'), (int, float)) and math.isfinite(float(record.get('raw_min_combined')))
                else None
            ),
            'combined_score': (
                float(record.get('raw_score_combined'))
                if isinstance(record.get('raw_score_combined'), (int, float)) and math.isfinite(float(record.get('raw_score_combined')))
                else None
            ),
            'novelty_to_anchors': float(record.get('novelty_to_incumbents', 0.0)),
        })
    if logger is not None:
        logger.info(
            '[SMAN8 fix4-dock] parent mode=%s anchors=%d extras=%d total=%d',
            parent_mode,
            len(anchor_records),
            max(0, len(parents) - len(anchor_records)),
            len(parents),
        )
    return parents[:parent_topk], {
        'parent_mode': parent_mode,
        'anchor_count': int(len(anchor_records)),
        'extra_count': int(max(0, len(parents[:parent_topk]) - len(anchor_records))),
        'selection_summary': selection_summary,
    }


def _v10_1d_lane_action_proposals(parent_mol, source_lane, max_actions, weak_target='target_b'):
    if parent_mol is None:
        return []
    if source_lane == 'balanced_edit_lane':
        proposals = []
        for item in build_rule_action_proposals(parent_mol, max_actions=max_actions):
            proposal = dict(item)
            proposal['source_lane'] = source_lane
            proposals.append(proposal)
        return proposals[:max(0, int(max_actions))]
    dock_ops = {'methyl_to_f', 'methyl_to_cl', 'add_f', 'add_cl', 'small_alkyl_trim', 'hydroxyl_to_f', 'terminal_oh_to_f'}
    chem_ops = {'add_oh', 'add_nh2', 'o_to_nh', 'oh_to_nh2', 'amide_like_polarize', 'demethylate', 'nh_to_o'}
    desired_ops = dock_ops if source_lane == 'dock_edit_lane' else chem_ops
    default_intent = 'rescue_b' if source_lane == 'dock_edit_lane' else 'chem_repair'
    if weak_target == 'target_a' and source_lane == 'dock_edit_lane':
        default_intent = 'rescue_a'
    catalog = build_action_catalog(parent_mol, intent=default_intent)
    proposals = []
    seen = set()
    for item in catalog:
        operation = str(item.get('operation', ''))
        site_hint = str(item.get('site_hint', ''))
        if operation not in desired_ops:
            continue
        key = (site_hint, operation)
        if key in seen:
            continue
        seen.add(key)
        proposals.append({
            'edit_site_hint': site_hint,
            'edit_operation': operation,
            'edit_intent': default_intent,
            'confidence': 'medium',
            'edit_rationale_tag': f'v10_1d_{source_lane}',
            'source_lane': source_lane,
        })
        if len(proposals) >= max(0, int(max_actions)):
            break
    return proposals


def _v10_1d_fallback_lane_action_proposals(parent_mol, source_lane, max_actions):
    proposals = []
    desired_ops = None
    if source_lane == 'dock_edit_lane':
        desired_ops = {'methyl_to_f', 'methyl_to_cl', 'add_f', 'add_cl', 'small_alkyl_trim', 'hydroxyl_to_f', 'terminal_oh_to_f'}
    elif source_lane == 'chem_rescue_lane':
        desired_ops = {'add_oh', 'add_nh2', 'o_to_nh', 'oh_to_nh2', 'amide_like_polarize', 'demethylate', 'nh_to_o'}
    seen = set()
    for item in build_rule_action_proposals(parent_mol, max_actions=max(1, int(max_actions) * 3)):
        operation = str(item.get('edit_operation', ''))
        site_hint = str(item.get('edit_site_hint', ''))
        if desired_ops is not None and operation not in desired_ops:
            continue
        key = (site_hint, operation)
        if key in seen:
            continue
        seen.add(key)
        proposal = dict(item)
        proposal['source_lane'] = source_lane
        proposal['edit_intent'] = (
            'rescue_b' if source_lane == 'dock_edit_lane'
            else 'chem_repair' if source_lane == 'chem_rescue_lane'
            else str(proposal.get('edit_intent', 'balanced'))
        )
        proposal['edit_rationale_tag'] = f'v10_1d_fix1_{source_lane}_fallback'
        proposals.append(proposal)
        if len(proposals) >= max(0, int(max_actions)):
            break
    return proposals


def _load_sman9_run_plan(args):
    plan_path = str(getattr(args, 'sman9_run_plan_json', '') or '').strip()
    if not plan_path or not os.path.exists(plan_path):
        return None
    try:
        with open(plan_path, 'r', encoding='utf-8') as handle:
            payload = json.load(handle)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def build_v10_1d_frontier_pool(args, parent_records, candidate_ranking, gen_mols, dock_ctx, chem_balance, logger=None):
    incumbent_records = [dict(item) for item in list(parent_records or []) if bool(item.get('is_archive_incumbent', False))][:3]
    incumbent_smiles = {str(item.get('summary', {}).get('smiles', '') or '') for item in incumbent_records}
    incumbent_fps = [_v10_1d_fingerprint(item.get('mol')) for item in incumbent_records]
    baseline_qed = float(sum(float(item.get('summary', {}).get('qed', 0.0)) for item in incumbent_records) / max(1, len(incumbent_records)))
    baseline_sa = float(sum(float(item.get('summary', {}).get('sa', 0.0)) for item in incumbent_records) / max(1, len(incumbent_records)))
    fix1_mode = bool(getattr(args, 'enable_v10_1d_fix1_frontier', False))
    lane_counts = {
        'dock_edit_lane': 0,
        'chem_rescue_lane': 0,
        'balanced_edit_lane': 0,
        'restart_resample_lane': 0,
    }
    lane_raw_counts = {key: 0 for key in lane_counts}
    lane_valid_counts = {key: 0 for key in lane_counts}
    lane_cheap_valid_counts = {key: 0 for key in lane_counts}
    challenger_records = []
    dock_lane_bias_summary = []
    balanced_lane_bias_summary = []

    def register_candidate(record):
        mol = record.get('mol')
        if mol is None:
            return
        meta = dict(record.get('meta', {}))
        cheap_metrics = score_noise_program_docking_proxy(
            dock_ctx,
            [mol],
            ranked_items=[(0, meta)],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize'),
            vina_seed=int(args.vina_seed),
        )
        if not bool(cheap_metrics.get('score_only_valid', False)) or not bool(cheap_metrics.get('minimize_valid', False)):
            return
        meta.update(cheap_metrics)
        summary = dict(record.get('summary', {}))
        fp = summary.get('fingerprint')
        record['meta'] = meta
        record['raw_score_target_a'] = cheap_metrics.get('score_only_1')
        record['raw_score_target_b'] = cheap_metrics.get('score_only_2')
        record['raw_min_target_a'] = cheap_metrics.get('minimize_1')
        record['raw_min_target_b'] = cheap_metrics.get('minimize_2')
        record['raw_full_target_a'] = None
        record['raw_full_target_b'] = None
        record['raw_full_combined'] = None
        record['raw_full_bottleneck'] = None
        record['raw_score_combined'] = _v10_1d_combined(record.get('raw_score_target_a'), record.get('raw_score_target_b'))
        record['raw_min_combined'] = _v10_1d_combined(record.get('raw_min_target_a'), record.get('raw_min_target_b'))
        record['novelty_to_incumbents'] = float(_v10_1d_novelty_to_refs(fp, incumbent_fps))
        record['canonical_smiles'] = _v10_1d_canonical_smiles(mol)
        if not record['canonical_smiles']:
            return
        challenger_records.append(record)
        lane_name = str(record.get('source_lane', 'unknown'))
        lane_counts[lane_name] = lane_counts.get(lane_name, 0) + 1
        lane_cheap_valid_counts[lane_name] = lane_cheap_valid_counts.get(lane_name, 0) + 1

    proposal_counter = 0

    def build_product_record(parent, product, source_lane, intent, rationale_tag):
        nonlocal proposal_counter
        parent_summary = dict(parent.get('summary', {}))
        parent_mol = parent.get('mol')
        mol = product.get('mol')
        summary = _molecule_summary_for_teacher(mol, chem_balance)
        if mol is None or not summary:
            return None
        tanimoto = 0.0
        if parent_summary.get('fingerprint') is not None and summary.get('fingerprint') is not None:
            tanimoto = float(DataStructs.TanimotoSimilarity(parent_summary['fingerprint'], summary['fingerprint']))
        atom_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
        ring_delta = abs(_v10_mol_descriptors(mol).get('ring_count', 0) - _v10_mol_descriptors(parent_mol).get('ring_count', 0)) if mol is not None and parent_mol is not None else 999
        heavy_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
        if atom_delta > 2 or tanimoto < float(getattr(args, 'v10_tanimoto_min', 0.45)) or tanimoto > float(getattr(args, 'v10_tanimoto_max', 0.92)) or ring_delta > 1 or heavy_delta > 2:
            return None
        if source_lane == 'chem_rescue_lane':
            parent_desc = _v10_mol_descriptors(parent_mol)
            child_desc = _v10_mol_descriptors(mol)
            if int(child_desc.get('ring_count', 0)) > int(parent_desc.get('ring_count', 0)):
                return None
            if int(_v10_1d_max_heavy_degree(mol)) > int(_v10_1d_max_heavy_degree(parent_mol)) + 1:
                return None
        lane_valid_counts[source_lane] = lane_valid_counts.get(source_lane, 0) + 1
        record = {
            'name': f'v10_1d_{proposal_counter:03d}',
            'reference_parent_name': str(parent.get('name', 'archive_parent')),
            'source_lane': source_lane,
            'edited_smiles': str(product.get('smiles', '')),
            'edit_intent': str(intent),
            'edit_rationale_tag': str(rationale_tag),
            'edit_site_hint': str(product.get('site_hint', '')),
            'edit_operation': str(product.get('operation', '')),
            'rdkit_valid': True,
            'atom_delta': int(atom_delta),
            'tanimoto_to_parent': float(tanimoto),
            'chem_gate_pass': True,
            'chem_gate_reason': 'passed',
            'chem_risk': [],
            'parent_record': dict(parent),
            'mol': mol,
            'meta': dict(summary),
            'summary': dict(summary),
            'origin_label': source_lane,
            'metrics': {
                'qed': float(summary.get('qed', 0.0)),
                'sa': float(summary.get('sa', 0.0)),
                'lipinski': int(summary.get('lipinski', 0)),
            },
        }
        proposal_counter += 1
        return record

    def materialize_lane(parent, source_lane, max_actions, weak_target, fallback_intent):
        proposals = _v10_1d_lane_action_proposals(parent.get('mol'), source_lane, max_actions=max_actions, weak_target=weak_target)
        if fix1_mode and not proposals:
            proposals = _v10_1d_fallback_lane_action_proposals(parent.get('mol'), source_lane, max_actions=max_actions)
        if bool(getattr(args, '_lane_memory_bias_enabled', False)) and source_lane in {'dock_edit_lane', 'balanced_edit_lane'}:
            proposals, bias_summary = rank_lane_proposals(
                parent_record=parent,
                source_lane=source_lane,
                proposals=proposals,
                pair_memory_hits=list(getattr(args, '_pair_memory_hits', []) or []),
                action_memory_path=_v10_1_memory_path(args),
                topk_matches=5,
            )
            if source_lane == 'dock_edit_lane':
                dock_lane_bias_summary.append(dict(bias_summary))
            elif source_lane == 'balanced_edit_lane':
                balanced_lane_bias_summary.append(dict(bias_summary))
        for proposal in proposals:
            lane_raw_counts[source_lane] = lane_raw_counts.get(source_lane, 0) + 1
            for product in generate_products_from_action(
                parent.get('mol'),
                str(proposal.get('edit_site_hint', '')),
                str(proposal.get('edit_operation', '')),
                intent=str(proposal.get('edit_intent', fallback_intent)),
                max_products=1,
            ):
                record = build_product_record(
                    parent,
                    product,
                    source_lane,
                    proposal.get('edit_intent', fallback_intent),
                    proposal.get('edit_rationale_tag', f'v10_1d_{source_lane}'),
                )
                if record is not None:
                    register_candidate(record)

    for parent in list(parent_records or []):
        weak_target = str(parent.get('weak_target', 'target_b'))
        materialize_lane(parent, 'dock_edit_lane', max(0, int(getattr(args, 'v10_1d_dock_rule_edits_per_parent', 4))), weak_target, 'rescue_b')
        materialize_lane(parent, 'chem_rescue_lane', max(0, int(getattr(args, 'v10_1d_chem_rule_edits_per_parent', 3))), weak_target, 'chem_repair')
        materialize_lane(parent, 'balanced_edit_lane', max(0, int(getattr(args, 'v10_1d_balanced_rule_edits_per_parent', 2))), weak_target, 'balanced')

    restart_scan = max(int(getattr(args, 'v10_1d_restart_resamples', 8)), int(getattr(args, 'v10_1d_restart_candidate_scan', 48)))
    restart_seen = set(incumbent_smiles)
    restart_count = 0
    for idx, meta in list(candidate_ranking or [])[:restart_scan]:
        if restart_count >= max(0, int(getattr(args, 'v10_1d_restart_resamples', 8))):
            break
        mol = gen_mols[int(idx)] if int(idx) < len(gen_mols) else None
        if mol is None:
            continue
        summary = _molecule_summary_for_teacher(mol, chem_balance)
        if not summary:
            continue
        smiles = str(summary.get('smiles', '') or '')
        if not smiles or smiles in restart_seen:
            continue
        if float(summary.get('qed', 0.0)) < baseline_qed - 0.03:
            continue
        if float(summary.get('sa', 0.0)) < baseline_sa - 0.03:
            continue
        lane_raw_counts['restart_resample_lane'] = lane_raw_counts.get('restart_resample_lane', 0) + 1
        restart_seen.add(smiles)
        record = {
            'name': f'restart_{restart_count:03d}',
            'reference_parent_name': '',
            'source_lane': 'restart_resample_lane',
            'edited_smiles': smiles,
            'edit_intent': 'restart_resample',
            'edit_rationale_tag': 'fresh_diffusion_restart',
            'edit_site_hint': '',
            'edit_operation': '',
            'rdkit_valid': True,
            'atom_delta': 0,
            'tanimoto_to_parent': 0.0,
            'chem_gate_pass': True,
            'chem_gate_reason': 'restart_resample',
            'chem_risk': [],
            'parent_record': {},
            'mol': mol,
            'meta': dict(summary),
            'summary': dict(summary),
            'origin_label': 'restart_resample_lane',
            'metrics': {
                'qed': float(summary.get('qed', 0.0)),
                'sa': float(summary.get('sa', 0.0)),
                'lipinski': int(summary.get('lipinski', 0)),
            },
        }
        lane_valid_counts['restart_resample_lane'] = lane_valid_counts.get('restart_resample_lane', 0) + 1
        register_candidate(record)
        restart_count += 1

    deduped = {}
    for record in challenger_records:
        canonical = str(record.get('canonical_smiles', '') or '')
        if not canonical or canonical in incumbent_smiles:
            continue
        current = deduped.get(canonical)
        if current is None or _v10_1d_balanced_rank_key(record) < _v10_1d_balanced_rank_key(current):
            deduped[canonical] = dict(record)
    deduped_records = sorted(deduped.values(), key=_v10_1d_balanced_rank_key)
    lane_records = {
        'dock_edit_lane': [item for item in deduped_records if str(item.get('source_lane')) == 'dock_edit_lane'],
        'chem_rescue_lane': [item for item in deduped_records if str(item.get('source_lane')) == 'chem_rescue_lane'],
        'balanced_edit_lane': [item for item in deduped_records if str(item.get('source_lane')) == 'balanced_edit_lane'],
        'restart_resample_lane': [item for item in deduped_records if str(item.get('source_lane')) == 'restart_resample_lane'],
    }
    quotas = {
        'dock_edit_lane': max(0, int(getattr(args, 'v10_1d_frontier_dock_quota', 5))),
        'chem_rescue_lane': max(0, int(getattr(args, 'v10_1d_frontier_chem_quota', 5))),
        'balanced_edit_lane': max(0, int(getattr(args, 'v10_1d_frontier_balanced_quota', 3))),
        'restart_resample_lane': max(0, int(getattr(args, 'v10_1d_frontier_restart_quota', 3))),
    }
    frontier_records = []
    selected_smiles = set()
    for lane_name in ('dock_edit_lane', 'chem_rescue_lane', 'balanced_edit_lane', 'restart_resample_lane'):
        for record in list(lane_records.get(lane_name, []))[:max(0, quotas.get(lane_name, 0))]:
            canonical = str(record.get('canonical_smiles', ''))
            if not canonical or canonical in selected_smiles:
                continue
            selected_smiles.add(canonical)
            frontier_records.append(dict(record))
    frontier_size = max(1, int(getattr(args, 'v10_1d_frontier_size', 16)))
    for record in deduped_records:
        if len(frontier_records) >= frontier_size:
            break
        canonical = str(record.get('canonical_smiles', ''))
        if not canonical or canonical in selected_smiles:
            continue
        selected_smiles.add(canonical)
        frontier_records.append(dict(record))
    lane_summary = {
        lane_name: {
            'count': int(len(lane_records.get(lane_name, []))),
            'candidate_names': [str(item.get('name')) for item in lane_records.get(lane_name, [])],
        }
        for lane_name in ('dock_edit_lane', 'chem_rescue_lane', 'balanced_edit_lane', 'restart_resample_lane')
    }
    lane_summary['selected_frontier'] = {
        'count': int(len(frontier_records)),
        'candidate_names': [str(item.get('name')) for item in frontier_records],
        'candidate_lanes': [str(item.get('source_lane')) for item in frontier_records],
    }
    lane_frontier_counts = {
        lane_name: int(sum(1 for item in frontier_records if str(item.get('source_lane')) == lane_name))
        for lane_name in ('dock_edit_lane', 'chem_rescue_lane', 'balanced_edit_lane', 'restart_resample_lane')
    }
    meta = {
        'raw_challengers': int(len(challenger_records)),
        'deduped_challengers': int(len(deduped_records)),
        'frontier_size': int(len(frontier_records)),
        'lane_counts': dict(lane_counts),
        'lane_raw_counts': dict(lane_raw_counts),
        'lane_valid_counts': dict(lane_valid_counts),
        'lane_cheap_valid_counts': dict(lane_cheap_valid_counts),
        'lane_frontier_counts': dict(lane_frontier_counts),
        'dock_lane_bias_summary': list(dock_lane_bias_summary),
        'balanced_lane_bias_summary': list(balanced_lane_bias_summary),
        'pair_memory_hit_count': int(len(list(getattr(args, '_pair_memory_hits', []) or []))),
        'lane_memory_bias_enabled': bool(getattr(args, '_lane_memory_bias_enabled', False)),
    }
    if logger is not None:
        logger.info('[SMAN8 v10.1d] challengers raw=%d deduped=%d frontier=%d', len(challenger_records), len(deduped_records), len(frontier_records))
    return challenger_records, frontier_records, lane_summary, meta


def _v10_mol_from_rw(rw_mol):
    try:
        mol = rw_mol.GetMol()
        Chem.SanitizeMol(mol)
        return Chem.RemoveHs(mol)
    except Exception:
        return None


def _v10_replace_atomic_num(mol, atom_idx, atomic_num):
    rw = Chem.RWMol(Chem.Mol(mol))
    atom = rw.GetAtomWithIdx(int(atom_idx))
    atom.SetAtomicNum(int(atomic_num))
    atom.SetFormalCharge(0)
    atom.SetNumExplicitHs(0)
    atom.SetNoImplicit(False)
    return _v10_mol_from_rw(rw)


def _v10_add_terminal_atom(mol, parent_idx, atomic_num):
    rw = Chem.RWMol(Chem.Mol(mol))
    new_idx = rw.AddAtom(Chem.Atom(int(atomic_num)))
    rw.AddBond(int(parent_idx), int(new_idx), Chem.BondType.SINGLE)
    return _v10_mol_from_rw(rw)


def _v10_remove_atom(mol, atom_idx):
    rw = Chem.RWMol(Chem.Mol(mol))
    rw.RemoveAtom(int(atom_idx))
    return _v10_mol_from_rw(rw)


def _v10_terminal_atom_indices(mol, atomic_nums=None):
    atomic_nums = set(int(num) for num in (atomic_nums or []))
    result = []
    for atom in mol.GetAtoms():
        if atomic_nums and atom.GetAtomicNum() not in atomic_nums:
            continue
        if atom.IsInRing():
            continue
        heavy_degree = sum(1 for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() > 1)
        if heavy_degree == 1:
            result.append(atom.GetIdx())
    return result


def build_v10_rule_exploit_variants(parent_record, max_variants=4):
    parent_mol = parent_record.get('mol')
    if parent_mol is None:
        return []
    generated = []
    seen = {str(parent_record.get('summary', {}).get('smiles', '') or '')}

    def push(mol, tag, intent='chem_repair'):
        if mol is None:
            return
        smiles = _safe_smiles(mol)
        if not smiles or smiles in seen:
            return
        seen.add(smiles)
        generated.append({
            'edited_smiles': smiles,
            'edit_intent': intent,
            'edit_rationale_tag': tag,
            'expected_effects': ['preserve_chemistry'],
            'source_lane': 'pool_b_rule_exploit',
        })

    for idx in _v10_terminal_atom_indices(parent_mol, [8]):
        push(_v10_replace_atomic_num(parent_mol, idx, 7), 'hetero_rebalance', 'chem_repair')
    for idx in _v10_terminal_atom_indices(parent_mol, [7]):
        push(_v10_replace_atomic_num(parent_mol, idx, 8), 'hetero_rebalance', 'chem_repair')
    for idx in _v10_terminal_atom_indices(parent_mol, [6]):
        push(_v10_replace_atomic_num(parent_mol, idx, 9), 'hydrophobe_repair', 'balanced')
        push(_v10_replace_atomic_num(parent_mol, idx, 17), 'hydrophobe_repair', 'balanced')
    for atom in parent_mol.GetAtoms():
        if atom.GetAtomicNum() in (7, 8) and not atom.IsInRing():
            push(_v10_add_terminal_atom(parent_mol, atom.GetIdx(), 6), 'scaffold_local_substitution', 'balanced')
            break
    for atom in parent_mol.GetAtoms():
        if atom.GetAtomicNum() == 6 and not atom.IsInRing():
            nbrs = [nbr for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() in (7, 8) and not nbr.IsInRing()]
            if nbrs:
                push(_v10_add_terminal_atom(parent_mol, atom.GetIdx(), 8), 'polarity_repair', 'chem_repair')
                break
    for idx in _v10_terminal_atom_indices(parent_mol, [8]):
        atom = parent_mol.GetAtomWithIdx(int(idx))
        nbrs = [nbr for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() == 6]
        if nbrs:
            push(_v10_remove_atom(parent_mol, idx), 'ring_softening', 'balanced')
            break
    return generated[:max(0, int(max_variants))]


def build_v10_molecule_exploit_pool(args, pair_summary, parent_records, chem_balance, logger=None):
    if not bool(getattr(args, 'enable_v10_hybrid_archive', False)):
        return [], [], {'calls': [], 'memory_hits': [], 'gate_summary': {}}
    memory_hits = []
    parent_memory_map = {}
    memory_path = _v10_memory_path(args)
    for parent in list(parent_records or []):
        hits = retrieve_v10_memory(
            parent,
            topk=max(0, int(getattr(args, 'v10_memory_topk', 3))),
            path_hint=memory_path,
        )
        if hits:
            parent_memory_map[str(parent.get('name', ''))] = hits
            memory_hits.extend(hits)
    payload = build_v10_molecule_mutation_payload(
        pair_summary,
        parent_records,
        memory_examples=memory_hits[:max(0, int(getattr(args, 'v10_memory_topk', 3)))],
        max_edits_per_parent=int(getattr(args, 'v10_llm_edits_per_parent', 2)),
        max_atom_delta=2,
    )
    raw, parsed, error = call_v10_molecule_mutation(
        payload,
        logger=logger,
        timeout=int(getattr(args, 'llm_timeout', 180)),
        max_retries=int(getattr(args, 'llm_retries', 2)),
        retry_backoff=float(getattr(args, 'llm_retry_backoff', 2.0)),
    )
    parsed_map = _v9_extract_parent_edits(parsed)
    llm_records = []
    rule_records = []
    gate_metrics = []
    proposal_counter = {'value': 0}

    def chem_gate(parent, proposal, source_lane):
        parent_summary = dict(parent.get('summary', {}))
        parent_mol = parent.get('mol')
        smiles = str(proposal.get('edited_smiles', '')).strip()
        mol = _embed_smiles_to_mol(smiles)
        summary = _molecule_summary_for_teacher(mol, chem_balance)
        tanimoto = 0.0
        if mol is not None and parent_summary.get('fingerprint') is not None and summary.get('fingerprint') is not None:
            tanimoto = float(DataStructs.TanimotoSimilarity(parent_summary['fingerprint'], summary['fingerprint']))
        atom_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
        ring_delta = abs(_v10_mol_descriptors(mol).get('ring_count', 0) - _v10_mol_descriptors(parent_mol).get('ring_count', 0)) if mol is not None and parent_mol is not None else 999
        heavy_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
        chem_pass = False
        chem_reason = 'invalid_mol'
        chem_risk = []
        if mol is not None:
            chem_reason = 'passed'
            if atom_delta > 2:
                chem_reason = 'atom_delta_exceeded'
            elif tanimoto < float(getattr(args, 'v10_tanimoto_min', 0.45)):
                chem_reason = 'tanimoto_too_low'
            elif tanimoto > float(getattr(args, 'v10_tanimoto_max', 0.92)):
                chem_reason = 'tanimoto_too_high'
            elif ring_delta > 1:
                chem_reason = 'ring_delta_exceeded'
            elif heavy_delta > 2:
                chem_reason = 'heavy_atom_delta_exceeded'
            else:
                chem_pass = True
                if float(summary.get('qed', 0.0)) < float(parent_summary.get('qed', 0.0)):
                    chem_risk.append('qed_down')
                if float(summary.get('sa', 0.0)) < float(parent_summary.get('sa', 0.0)):
                    chem_risk.append('sa_down')
        record = {
            'name': f'{"llm" if source_lane == "pool_b_llm_exploit" else "rule"}_{proposal_counter["value"]:03d}',
            'reference_parent_name': str(parent.get('name', 'archive_parent')),
            'source_lane': source_lane,
            'edited_smiles': smiles,
            'edit_intent': str(proposal.get('edit_intent', 'balanced')),
            'edit_rationale_tag': str(proposal.get('edit_rationale_tag', 'scaffold_local_substitution')),
            'expected_effects': list(proposal.get('expected_effects', [])),
            'rdkit_valid': bool(mol is not None),
            'atom_delta': int(atom_delta),
            'tanimoto_to_parent': float(tanimoto),
            'chem_gate_pass': bool(chem_pass),
            'chem_gate_reason': chem_reason,
            'chem_risk': list(chem_risk),
            'parent_record': dict(parent),
            'mol': mol,
            'meta': dict(summary),
            'summary': dict(summary),
            'origin_label': source_lane,
            'raw_score_target_a': None,
            'raw_score_target_b': None,
            'raw_min_target_a': None,
            'raw_min_target_b': None,
            'raw_full_target_a': None,
            'raw_full_target_b': None,
            'raw_full_combined': None,
            'raw_full_bottleneck': None,
            'metrics': {
                'qed': float(summary.get('qed', 0.0)),
                'sa': float(summary.get('sa', 0.0)),
                'lipinski': int(summary.get('lipinski', 0)),
            },
        }
        gate_metrics.append({
            'proposal_name': str(record.get('name')),
            'proposal_index': int(proposal_counter['value']),
            'stage': 'chem_gate',
            'parent_name': str(parent.get('name', 'archive_parent')),
            'origin_label': source_lane,
            'chem_gate_valid': bool(mol is not None),
            'chem_gate_pass': bool(chem_pass),
            'chem_gate_reason': chem_reason,
            'chem_risk': list(chem_risk),
        })
        proposal_counter['value'] += 1
        return record

    for parent in list(parent_records or []):
        parent_name = str(parent.get('name', 'archive_parent'))
        for proposal in list(parsed_map.get(parent_name, []))[:max(0, int(getattr(args, 'v10_llm_edits_per_parent', 2)))]:
            record = chem_gate(parent, proposal, 'pool_b_llm_exploit')
            if record.get('chem_gate_pass'):
                llm_records.append(record)
        for proposal in build_v10_rule_exploit_variants(parent, max_variants=max(0, int(getattr(args, 'v10_rule_edits_per_parent', 4)))):
            record = chem_gate(parent, proposal, 'pool_b_rule_exploit')
            if record.get('chem_gate_pass'):
                rule_records.append(record)

    gate_summary = {
        'parents': int(len(parent_records or [])),
        'llm_after_chem': int(len(llm_records)),
        'rule_after_chem': int(len(rule_records)),
    }
    if logger is not None:
        logger.info('[SMAN8 v10] hybrid exploit parents=%d llm_after_chem=%d rule_after_chem=%d',
                    len(parent_records or []), len(llm_records), len(rule_records))
    return llm_records, rule_records, {
        'calls': [{'payload': payload, 'raw': raw, 'parsed': parsed, 'error': error, 'memory_by_parent': parent_memory_map}],
        'memory_hits': memory_hits[:],
        'gate_metrics': gate_metrics,
        'gate_summary': gate_summary,
    }


def build_v10_1_molecule_exploit_pool(args, pair_summary, parent_records, chem_balance, logger=None):
    if not bool(getattr(args, 'enable_v10_1_hybrid_archive', False)):
        return [], [], [], {'calls': [], 'memory_hits': [], 'gate_summary': {}}
    memory_hits = []
    parent_memory_map = {}
    memory_path = _v10_1_memory_path(args)
    for parent in list(parent_records or []):
        hits = retrieve_v10_1_memory(
            parent,
            topk=max(0, int(getattr(args, 'v10_1_memory_topk', 3))),
            path_hint=memory_path,
        )
        if hits:
            parent_memory_map[str(parent.get('name', ''))] = hits
            memory_hits.extend(hits)
    payload = build_v10_1_molecule_action_payload(
        pair_summary,
        parent_records,
        memory_examples=memory_hits[:max(0, int(getattr(args, 'v10_1_memory_topk', 3)))],
        max_actions_per_parent=int(getattr(args, 'v10_1_llm_actions_per_parent', 2)),
        max_atom_delta=2,
    )
    raw, parsed, error = call_v10_1_molecule_action(
        payload,
        logger=logger,
        timeout=int(getattr(args, 'llm_timeout', 180)),
        max_retries=int(getattr(args, 'llm_retries', 2)),
        retry_backoff=float(getattr(args, 'llm_retry_backoff', 2.0)),
    )
    parsed_map = _v9_extract_parent_edits(parsed)
    llm_action_records = []
    llm_product_records = []
    rule_product_records = []
    gate_metrics = []
    proposal_counter = {'value': 0}

    def chem_gate_from_product(parent, product, source_lane, intent, rationale_tag, action_record=None):
        parent_summary = dict(parent.get('summary', {}))
        parent_mol = parent.get('mol')
        mol = product.get('mol')
        smiles = str(product.get('smiles', '')).strip()
        summary = _molecule_summary_for_teacher(mol, chem_balance)
        tanimoto = 0.0
        if mol is not None and parent_summary.get('fingerprint') is not None and summary.get('fingerprint') is not None:
            tanimoto = float(DataStructs.TanimotoSimilarity(parent_summary['fingerprint'], summary['fingerprint']))
        atom_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
        ring_delta = abs(_v10_mol_descriptors(mol).get('ring_count', 0) - _v10_mol_descriptors(parent_mol).get('ring_count', 0)) if mol is not None and parent_mol is not None else 999
        heavy_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
        chem_pass = False
        chem_reason = 'invalid_mol'
        chem_risk = []
        if mol is not None:
            chem_reason = 'passed'
            if atom_delta > 2:
                chem_reason = 'atom_delta_exceeded'
            elif tanimoto < float(getattr(args, 'v10_tanimoto_min', 0.45)):
                chem_reason = 'tanimoto_too_low'
            elif tanimoto > float(getattr(args, 'v10_tanimoto_max', 0.92)):
                chem_reason = 'tanimoto_too_high'
            elif ring_delta > 1:
                chem_reason = 'ring_delta_exceeded'
            elif heavy_delta > 2:
                chem_reason = 'heavy_atom_delta_exceeded'
            else:
                chem_pass = True
                if float(summary.get('qed', 0.0)) < float(parent_summary.get('qed', 0.0)):
                    chem_risk.append('qed_down')
                if float(summary.get('sa', 0.0)) < float(parent_summary.get('sa', 0.0)):
                    chem_risk.append('sa_down')
        record = {
            'name': f'{"llm" if source_lane == "pool_b_llm_exploit" else "rule"}_{proposal_counter["value"]:03d}',
            'reference_parent_name': str(parent.get('name', 'archive_parent')),
            'source_lane': source_lane,
            'edited_smiles': smiles,
            'edit_intent': str(intent),
            'edit_rationale_tag': str(rationale_tag),
            'edit_site_hint': str(product.get('site_hint', '')),
            'edit_operation': str(product.get('operation', '')),
            'action_descriptor': str(product.get('descriptor', '')),
            'action_record': dict(action_record or {}),
            'rdkit_valid': bool(mol is not None),
            'atom_delta': int(atom_delta),
            'tanimoto_to_parent': float(tanimoto),
            'chem_gate_pass': bool(chem_pass),
            'chem_gate_reason': chem_reason,
            'chem_risk': list(chem_risk),
            'parent_record': dict(parent),
            'mol': mol,
            'meta': dict(summary),
            'summary': dict(summary),
            'origin_label': source_lane,
            'raw_score_target_a': None,
            'raw_score_target_b': None,
            'raw_min_target_a': None,
            'raw_min_target_b': None,
            'raw_full_target_a': None,
            'raw_full_target_b': None,
            'raw_full_combined': None,
            'raw_full_bottleneck': None,
            'metrics': {
                'qed': float(summary.get('qed', 0.0)),
                'sa': float(summary.get('sa', 0.0)),
                'lipinski': int(summary.get('lipinski', 0)),
            },
        }
        gate_metrics.append({
            'proposal_name': str(record.get('name')),
            'proposal_index': int(proposal_counter['value']),
            'stage': 'chem_gate',
            'parent_name': str(parent.get('name', 'archive_parent')),
            'origin_label': source_lane,
            'chem_gate_valid': bool(mol is not None),
            'chem_gate_pass': bool(chem_pass),
            'chem_gate_reason': chem_reason,
            'chem_risk': list(chem_risk),
            'edit_site_hint': str(product.get('site_hint', '')),
            'edit_operation': str(product.get('operation', '')),
        })
        proposal_counter['value'] += 1
        return record

    for parent in list(parent_records or []):
        parent_name = str(parent.get('name', 'archive_parent'))
        for action_idx, proposal in enumerate(list(parsed_map.get(parent_name, []))[:max(0, int(getattr(args, 'v10_1_llm_actions_per_parent', 2)))]):
            action_record = {
                'reference_parent_name': parent_name,
                'edit_site_hint': str(proposal.get('edit_site_hint', '')),
                'edit_operation': str(proposal.get('edit_operation', '')),
                'edit_intent': str(proposal.get('edit_intent', 'balanced')),
                'confidence': str(proposal.get('confidence', 'medium')),
                'source_lane': 'pool_b_llm_exploit',
                'action_index': int(action_idx),
            }
            llm_action_records.append(action_record)
            products = generate_products_from_action(
                parent.get('mol'),
                action_record['edit_site_hint'],
                action_record['edit_operation'],
                intent=action_record['edit_intent'],
                max_products=max(1, int(getattr(args, 'v10_1_products_per_action', 2))),
            )
            for product in products:
                record = chem_gate_from_product(
                    parent,
                    product,
                    'pool_b_llm_exploit',
                    action_record['edit_intent'],
                    'llm_action',
                    action_record=action_record,
                )
                if record.get('chem_gate_pass'):
                    llm_product_records.append(record)
        for proposal in build_rule_action_proposals(parent.get('mol'), max_actions=max(0, int(getattr(args, 'v10_1_rule_edits_per_parent', 4)))):
            products = generate_products_from_action(
                parent.get('mol'),
                str(proposal.get('edit_site_hint', '')),
                str(proposal.get('edit_operation', '')),
                intent=str(proposal.get('edit_intent', 'balanced')),
                max_products=1,
            )
            for product in products:
                record = chem_gate_from_product(
                    parent,
                    product,
                    'pool_b_rule_exploit',
                    proposal.get('edit_intent', 'balanced'),
                    proposal.get('edit_rationale_tag', 'rule_action'),
                    action_record=proposal,
                )
                if record.get('chem_gate_pass'):
                    rule_product_records.append(record)

    gate_summary = {
        'parents': int(len(parent_records or [])),
        'llm_actions_selected': int(len(llm_action_records)),
        'llm_valid_products_after_chem': int(len(llm_product_records)),
        'rule_valid_products_after_chem': int(len(rule_product_records)),
    }
    if logger is not None:
        logger.info('[SMAN8 v10.1] hybrid exploit parents=%d llm_actions=%d llm_after_chem=%d rule_after_chem=%d',
                    len(parent_records or []), len(llm_action_records), len(llm_product_records), len(rule_product_records))
    return llm_action_records, llm_product_records, rule_product_records, {
        'calls': [{'payload': payload, 'raw': raw, 'parsed': parsed, 'error': error, 'memory_by_parent': parent_memory_map}],
        'memory_hits': memory_hits[:],
        'gate_metrics': gate_metrics,
        'gate_summary': gate_summary,
    }


def build_v10_2_parent_pool(args, archive_records, candidate_ranking, gen_mols, dock_ctx, chem_balance, logger=None):
    return build_v10_parent_pool(args, archive_records, candidate_ranking, gen_mols, dock_ctx, chem_balance, logger=logger)


def build_v10_2_molecule_exploit_pool(args, pair_summary, parent_records, chem_balance, logger=None):
    if not bool(getattr(args, 'enable_v10_2_hybrid_archive', False)):
        return [], [], [], [], {'calls': [], 'memory_hits': [], 'gate_summary': {}}
    memory_hits = []
    parent_memory_map = {}
    memory_path = _v10_2_memory_path(args)
    catalog_by_parent = {}
    action_catalog_records = []
    for parent in list(parent_records or []):
        hits = retrieve_v10_2_memory(
            parent,
            topk=max(0, int(getattr(args, 'v10_2_memory_topk', 3))),
            path_hint=memory_path,
        )
        if hits:
            parent_memory_map[str(parent.get('name', ''))] = hits
            memory_hits.extend(hits)
        weak_target = str(parent.get('weak_target', 'target_b'))
        intent = 'rescue_a' if weak_target == 'target_a' else 'rescue_b'
        if bool(parent.get('chem_fragile', False)):
            intent = 'chem_repair'
        catalog = build_rankable_action_catalog(
            parent.get('mol'),
            intent=intent,
            max_candidates=max(1, int(getattr(args, 'v10_2_catalog_topk', 8))),
            max_products_per_action=1,
        )
        for item in catalog:
            record = dict(item)
            record['reference_parent_name'] = str(parent.get('name', 'archive_parent'))
            record['weak_target'] = weak_target
            action_catalog_records.append(record)
        catalog_by_parent[str(parent.get('name', 'archive_parent'))] = list(catalog)
    payload = build_v10_2_action_rank_payload(
        pair_summary,
        parent_records,
        catalog_by_parent,
        memory_examples=memory_hits[:max(0, int(getattr(args, 'v10_2_memory_topk', 3)))],
        max_selected_per_parent=int(getattr(args, 'v10_2_llm_rank_topk', 2)),
    )
    raw, parsed, error = call_v10_2_action_rank(
        payload,
        logger=logger,
        timeout=int(getattr(args, 'llm_timeout', 180)),
        max_retries=int(getattr(args, 'llm_retries', 2)),
        retry_backoff=float(getattr(args, 'llm_retry_backoff', 2.0)),
    )
    parsed_map = {}
    for item in list(parsed.get('responses', [])):
        parent_name = str(item.get('reference_parent_name', ''))
        parsed_map[parent_name] = {
            'selected_candidate_ids': [str(x) for x in list(item.get('selected_candidate_ids', []))],
            'edit_intent': str(item.get('edit_intent', 'balanced')),
            'confidence': str(item.get('confidence', 'medium')),
        }

    llm_rank_records = []
    llm_product_records = []
    rule_product_records = []
    gate_metrics = []
    proposal_counter = {'value': 0}

    def chem_gate_from_candidate(parent, candidate, source_lane, intent, rationale_tag, action_record=None):
        parent_summary = dict(parent.get('summary', {}))
        parent_mol = parent.get('mol')
        mol = candidate.get('mol')
        smiles = str(candidate.get('edited_smiles', candidate.get('smiles', ''))).strip()
        summary = _molecule_summary_for_teacher(mol, chem_balance)
        tanimoto = float(candidate.get('tanimoto', 0.0) or 0.0)
        if mol is not None and parent_summary.get('fingerprint') is not None and summary.get('fingerprint') is not None:
            tanimoto = float(DataStructs.TanimotoSimilarity(parent_summary['fingerprint'], summary['fingerprint']))
        atom_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
        ring_delta = abs(_v10_mol_descriptors(mol).get('ring_count', 0) - _v10_mol_descriptors(parent_mol).get('ring_count', 0)) if mol is not None and parent_mol is not None else 999
        heavy_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
        chem_pass = False
        chem_reason = 'invalid_mol'
        chem_risk = []
        if mol is not None:
            chem_reason = 'passed'
            if atom_delta > 2:
                chem_reason = 'atom_delta_exceeded'
            elif tanimoto < float(getattr(args, 'v10_tanimoto_min', 0.45)):
                chem_reason = 'tanimoto_too_low'
            elif tanimoto > float(getattr(args, 'v10_tanimoto_max', 0.92)):
                chem_reason = 'tanimoto_too_high'
            elif ring_delta > 1:
                chem_reason = 'ring_delta_exceeded'
            elif heavy_delta > 2:
                chem_reason = 'heavy_atom_delta_exceeded'
            else:
                chem_pass = True
                if float(summary.get('qed', 0.0)) < float(parent_summary.get('qed', 0.0)):
                    chem_risk.append('qed_down')
                if float(summary.get('sa', 0.0)) < float(parent_summary.get('sa', 0.0)):
                    chem_risk.append('sa_down')
        record = {
            'name': f'{"llmrank" if source_lane.startswith("pool_b_llm_ranked") else "rule"}_{proposal_counter["value"]:03d}',
            'reference_parent_name': str(parent.get('name', 'archive_parent')),
            'source_lane': source_lane,
            'edited_smiles': smiles,
            'edit_intent': str(intent),
            'edit_rationale_tag': str(rationale_tag),
            'edit_site_hint': str(candidate.get('site_hint', '')),
            'edit_operation': str(candidate.get('operation', '')),
            'candidate_id': str(candidate.get('candidate_id', '')),
            'candidate_signature': str(candidate.get('candidate_signature', '')),
            'action_descriptor': str(candidate.get('descriptor', '')),
            'action_record': dict(action_record or {}),
            'rdkit_valid': bool(mol is not None),
            'atom_delta': int(atom_delta),
            'tanimoto_to_parent': float(tanimoto),
            'chem_gate_pass': bool(chem_pass),
            'chem_gate_reason': chem_reason,
            'chem_risk': list(chem_risk),
            'parent_record': dict(parent),
            'mol': mol,
            'meta': dict(summary),
            'summary': dict(summary),
            'origin_label': source_lane,
            'raw_score_target_a': None,
            'raw_score_target_b': None,
            'raw_min_target_a': None,
            'raw_min_target_b': None,
            'raw_full_target_a': None,
            'raw_full_target_b': None,
            'raw_full_combined': None,
            'raw_full_bottleneck': None,
            'metrics': {
                'qed': float(summary.get('qed', 0.0)),
                'sa': float(summary.get('sa', 0.0)),
                'lipinski': int(summary.get('lipinski', 0)),
            },
        }
        gate_metrics.append({
            'proposal_name': str(record.get('name')),
            'proposal_index': int(proposal_counter['value']),
            'stage': 'chem_gate',
            'parent_name': str(parent.get('name', 'archive_parent')),
            'origin_label': source_lane,
            'chem_gate_valid': bool(mol is not None),
            'chem_gate_pass': bool(chem_pass),
            'chem_gate_reason': chem_reason,
            'chem_risk': list(chem_risk),
            'candidate_id': str(candidate.get('candidate_id', '')),
            'source_lane': source_lane,
        })
        proposal_counter['value'] += 1
        return record

    for parent in list(parent_records or []):
        parent_name = str(parent.get('name', 'archive_parent'))
        catalog = list(catalog_by_parent.get(parent_name, []))
        catalog_map = {str(item.get('candidate_id', '')): dict(item) for item in catalog}
        parsed_item = dict(parsed_map.get(parent_name, {}))
        selected_ids = [str(x) for x in list(parsed_item.get('selected_candidate_ids', []))]
        fallback_used = False
        if not selected_ids:
            selected_ids = [str(item.get('candidate_id', '')) for item in catalog[:max(1, int(getattr(args, 'v10_2_llm_rank_topk', 2)))]]
            fallback_used = True
        llm_rank_records.append({
            'reference_parent_name': parent_name,
            'selected_candidate_ids': list(selected_ids),
            'edit_intent': str(parsed_item.get('edit_intent', 'balanced') or 'balanced'),
            'confidence': str(parsed_item.get('confidence', 'medium') or 'medium'),
            'used_fallback': bool(fallback_used),
            'source_lane': 'pool_b_llm_ranked_fallback' if fallback_used else 'pool_b_llm_ranked_exploit',
        })
        for candidate_id in selected_ids[:max(1, int(getattr(args, 'v10_2_llm_rank_topk', 2)))]:
            candidate = dict(catalog_map.get(candidate_id, {}))
            if not candidate:
                continue
            record = chem_gate_from_candidate(
                parent,
                candidate,
                'pool_b_llm_ranked_fallback' if fallback_used else 'pool_b_llm_ranked_exploit',
                parsed_item.get('edit_intent', 'balanced') or 'balanced',
                'llm_ranked_catalog',
                action_record={
                    'candidate_id': candidate_id,
                    'used_fallback': bool(fallback_used),
                },
            )
            if record.get('chem_gate_pass'):
                llm_product_records.append(record)
        for proposal in build_rule_action_proposals(parent.get('mol'), max_actions=max(0, int(getattr(args, 'v10_2_rule_edits_per_parent', 4)))):
            products = generate_products_from_action(
                parent.get('mol'),
                str(proposal.get('edit_site_hint', '')),
                str(proposal.get('edit_operation', '')),
                intent=str(proposal.get('edit_intent', 'balanced')),
                max_products=1,
            )
            for product in products:
                candidate = {
                    'candidate_id': '',
                    'candidate_signature': '',
                    'site_hint': str(product.get('site_hint', '')),
                    'operation': str(product.get('operation', '')),
                    'edited_smiles': str(product.get('smiles', '')),
                    'descriptor': str(product.get('descriptor', '')),
                    'mol': product.get('mol'),
                }
                record = chem_gate_from_candidate(
                    parent,
                    candidate,
                    'pool_b_rule_exploit',
                    proposal.get('edit_intent', 'balanced'),
                    proposal.get('edit_rationale_tag', 'rule_action'),
                    action_record=proposal,
                )
                if record.get('chem_gate_pass'):
                    rule_product_records.append(record)
    gate_summary = {
        'parents': int(len(parent_records or [])),
        'llm_rank_selected': int(sum(len(item.get('selected_candidate_ids', [])) for item in llm_rank_records)),
        'llm_valid_products_after_chem': int(len(llm_product_records)),
        'rule_valid_products_after_chem': int(len(rule_product_records)),
        'llm_fallback_count': int(sum(1 for item in llm_rank_records if item.get('used_fallback'))),
    }
    if logger is not None:
        logger.info('[SMAN8 v10.2] hybrid exploit parents=%d llm_rank_selected=%d llm_after_chem=%d rule_after_chem=%d',
                    len(parent_records or []),
                    gate_summary['llm_rank_selected'],
                    len(llm_product_records),
                    len(rule_product_records))
    return action_catalog_records, llm_rank_records, llm_product_records, rule_product_records, {
        'calls': [{'payload': payload, 'raw': raw, 'parsed': parsed, 'error': error, 'memory_by_parent': parent_memory_map}],
        'memory_hits': memory_hits[:],
        'gate_metrics': gate_metrics,
        'gate_summary': gate_summary,
    }


def accept_into_v10_archive(args, archive_records, exploit_records, main_parent_records, logger=None):
    current_archive = [deepcopy(record) for record in list(archive_records or [])[:max(1, int(getattr(args, 'v9_archive_topk', 3)))]]
    archive_updates = []
    acceptance_log = []
    challengers = [dict(record) for record in list(exploit_records or [])]
    for record in list(main_parent_records or []):
        challenger = {
            'reference_parent_name': str(record.get('name', 'main_parent')),
            'source_lane': 'pool_a_main',
            'edited_smiles': str(record.get('summary', {}).get('smiles', '')),
            'edit_intent': 'balanced',
            'edit_rationale_tag': 'main_pool_candidate',
            'expected_effects': [],
            'rdkit_valid': True,
            'atom_delta': 0,
            'tanimoto_to_parent': 1.0,
            'chem_gate_pass': True,
            'chem_gate_reason': 'main_pool_candidate',
            'chem_risk': [],
            'parent_record': dict(record),
            'mol': record.get('mol'),
            'meta': dict(record.get('meta', {})),
            'origin_label': 'pool_a_main',
            'source': 'pool_a_main',
            'metrics': {
                'qed': float(record.get('summary', {}).get('qed', 0.0)),
                'sa': float(record.get('summary', {}).get('sa', 0.0)),
                'lipinski': int(record.get('summary', {}).get('lipinski', 0)),
            },
            'name': str(record.get('name')),
            'summary': dict(record.get('summary', {})),
            'raw_full_target_a': record.get('raw_full_target_a'),
            'raw_full_target_b': record.get('raw_full_target_b'),
            'raw_full_combined': record.get('raw_full_combined'),
            'raw_full_bottleneck': record.get('raw_full_bottleneck'),
        }
        challengers.append(challenger)
    challengers.sort(
        key=lambda item: (
            1e9 if _v9_raw_combined(item) is None else float(_v9_raw_combined(item)),
            1e9 if _v9_raw_bottleneck(item) is None else float(_v9_raw_bottleneck(item)),
            -float(item.get('metrics', {}).get('qed', 0.0)),
            -float(item.get('metrics', {}).get('sa', 0.0)),
        )
    )
    for challenger in challengers:
        if len(current_archive) < max(1, int(getattr(args, 'v9_archive_topk', 3))):
            break
        ref_name = str(challenger.get('reference_parent_name', '') or '')
        incumbent = None
        incumbent_idx = None
        if ref_name:
            for idx, item in enumerate(current_archive):
                if str(item.get('name', '')) == ref_name:
                    incumbent = item
                    incumbent_idx = idx
                    break
        if incumbent is None:
            scored = sorted(
                enumerate(current_archive),
                key=lambda item: (
                    -1e9 if _v9_raw_combined(item[1]) is None else float(_v9_raw_combined(item[1])),
                    -1e9 if _v9_raw_bottleneck(item[1]) is None else float(_v9_raw_bottleneck(item[1])),
                ),
                reverse=True,
            )
            if not scored:
                continue
            incumbent_idx, incumbent = scored[0]
        chemistry_checks, dock_checks, accepted, rule, reason = _v9_acceptance_for_pair(incumbent, challenger, args)
        log_entry = {
            'schema_name': 'sman8_v9_acceptance_log_v1',
            'incumbent_name': str(incumbent.get('name', 'archive_incumbent')),
            'challenger_name': str(challenger.get('name', challenger.get('edited_smiles', 'challenger'))),
            'challenger_source_lane': str(challenger.get('source_lane', challenger.get('origin_label', 'pool_b_llm_exploit'))),
            'chemistry_checks': chemistry_checks,
            'dock_checks': dock_checks,
            'acceptance_rule': rule,
            'accepted': bool(accepted),
            'reason': reason,
        }
        acceptance_log.append(log_entry)
        if not accepted:
            continue
        replacement = deepcopy(challenger)
        replacement['name'] = str(challenger.get('name', challenger.get('edited_smiles', 'challenger')))
        replacement['source'] = str(challenger.get('source_lane', challenger.get('origin_label', 'pool_b_llm_exploit')))
        if 'summary' not in replacement:
            replacement['summary'] = _molecule_summary_for_teacher(replacement.get('mol'), {'enabled': True})
        current_archive[int(incumbent_idx)] = replacement
        archive_updates.append({
            'replaced': str(incumbent.get('name', 'archive_incumbent')),
            'replacement': str(replacement.get('name', 'challenger')),
            'source_lane': str(replacement.get('source', replacement.get('source_lane', 'pool_b_llm_exploit'))),
            'acceptance_rule': rule,
            'reason': reason,
        })
    current_archive.sort(
        key=lambda item: (
            1e9 if _v9_raw_combined(item) is None else float(_v9_raw_combined(item)),
            1e9 if _v9_raw_bottleneck(item) is None else float(_v9_raw_bottleneck(item)),
            -float(item.get('summary', {}).get('qed', 0.0)),
            -float(item.get('summary', {}).get('sa', 0.0)),
        )
    )
    memory_records = []
    accepted_lookup = {str(item.get('replacement', '')): dict(item) for item in archive_updates}
    for challenger in challengers:
        name = str(challenger.get('name', challenger.get('edited_smiles', '')))
        update = accepted_lookup.get(name)
        if update is None:
            continue
        source_lane = str(challenger.get('source_lane', challenger.get('origin_label', '')))
        if source_lane not in ('pool_b_llm_exploit', 'pool_b_rule_exploit'):
            continue
        parent = dict(challenger.get('parent_record', {}))
        parent_summary = dict(parent.get('summary', {}))
        challenge_summary = dict(challenger.get('summary', {}))
        parent_desc = _v10_mol_descriptors(parent.get('mol'))
        memory_records.append({
            'parent_smiles': str(parent_summary.get('smiles', '')),
            'edited_smiles': str(challenge_summary.get('smiles', challenger.get('edited_smiles', ''))),
            'weak_target': str(parent.get('weak_target', 'target_b')),
            'chem_fragile': bool(parent.get('chem_fragile', False)),
            'hetero_bucket': _v10_bucket_int(parent_desc.get('hetero_count', 0), 2),
            'ring_bucket': _v10_bucket_int(parent_desc.get('ring_count', 0), 1),
            'dock_margin': None if challenger.get('raw_full_combined') is None or parent.get('raw_full_combined') is None else float(parent.get('raw_full_combined')) - float(challenger.get('raw_full_combined')),
            'chem_margin': float(challenge_summary.get('qed', 0.0)) - float(parent_summary.get('qed', 0.0)),
            'edit_tag': str(challenger.get('edit_rationale_tag', '')),
            'source_lane': 'llm' if source_lane == 'pool_b_llm_exploit' else 'deterministic',
            'observed_outcome': 'accepted',
        })
    if logger is not None:
        logger.info('[SMAN8 v10] archive updates=%d final_archive=%s', len(archive_updates), [item.get('name') for item in current_archive])
    return current_archive, acceptance_log, archive_updates, memory_records


def build_v10_1_memory_records(accepted_records):
    memory_records = []
    for challenger in list(accepted_records or []):
        source_lane = str(challenger.get('source_lane', challenger.get('origin_label', '')))
        if source_lane not in ('pool_b_llm_exploit', 'pool_b_rule_exploit'):
            continue
        parent = dict(challenger.get('parent_record', {}))
        parent_summary = dict(parent.get('summary', {}))
        challenge_summary = dict(challenger.get('summary', {}))
        parent_desc = _v10_mol_descriptors(parent.get('mol'))
        memory_records.append({
            'parent_signature': str(parent_summary.get('smiles', '')),
            'weak_target': str(parent.get('weak_target', 'target_b')),
            'chem_fragile': bool(parent.get('chem_fragile', False)),
            'hetero_bucket': _v10_bucket_int(parent_desc.get('hetero_count', 0), 2),
            'ring_bucket': _v10_bucket_int(parent_desc.get('ring_count', 0), 1),
            'site_hint': str(challenger.get('edit_site_hint', '')),
            'operation': str(challenger.get('edit_operation', '')),
            'intent': str(challenger.get('edit_intent', 'balanced')),
            'source_lane': 'llm' if source_lane == 'pool_b_llm_exploit' else 'deterministic',
            'full_dock_margin': None if challenger.get('raw_full_combined') is None or parent.get('raw_full_combined') is None else float(parent.get('raw_full_combined')) - float(challenger.get('raw_full_combined')),
            'chem_margin': float(challenge_summary.get('qed', 0.0)) - float(parent_summary.get('qed', 0.0)),
            'accepted': True,
            'observed_outcome': 'accepted',
        })
    return memory_records


def build_v10_2_memory_records(accepted_records):
    memory_records = []
    for challenger in list(accepted_records or []):
        source_lane = str(challenger.get('source_lane', challenger.get('origin_label', '')))
        if source_lane not in ('pool_b_llm_ranked_exploit', 'pool_b_llm_ranked_fallback', 'pool_b_rule_exploit'):
            continue
        parent = dict(challenger.get('parent_record', {}))
        challenge_summary = dict(challenger.get('summary', {}))
        parent_summary = dict(parent.get('summary', {}))
        parent_desc = _v10_mol_descriptors(parent.get('mol'))
        memory_records.append({
            'parent_signature': str(parent_summary.get('smiles', '')),
            'candidate_signature': str(challenger.get('candidate_signature', '')),
            'weak_target': str(parent.get('weak_target', 'target_b')),
            'chem_fragile': bool(parent.get('chem_fragile', False)),
            'hetero_bucket': _v10_bucket_int(parent_desc.get('hetero_count', 0), 2),
            'ring_bucket': _v10_bucket_int(parent_desc.get('ring_count', 0), 1),
            'site_hint': str(challenger.get('edit_site_hint', '')),
            'operation': str(challenger.get('edit_operation', '')),
            'intent': str(challenger.get('edit_intent', 'balanced')),
            'source_lane': 'llm' if source_lane.startswith('pool_b_llm_ranked') else 'deterministic',
            'full_dock_margin': None if challenger.get('raw_full_combined') is None or parent.get('raw_full_combined') is None else float(parent.get('raw_full_combined')) - float(challenger.get('raw_full_combined')),
            'chem_margin': float(challenge_summary.get('qed', 0.0)) - float(parent_summary.get('qed', 0.0)),
            'accepted': True,
            'observed_outcome': 'accepted',
        })
    return memory_records


def _v11_default_memory_path():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'repro', 'v11_action_memory.jsonl'))


def _v11_memory_path(args):
    return str(getattr(args, 'v11_memory_path', '') or _v11_default_memory_path())


def retrieve_v11_memory(parent_record, topk=3, path_hint=''):
    return retrieve_v10_2_memory(parent_record, topk=topk, path_hint=str(path_hint or _v11_memory_path(argparse.Namespace(v11_memory_path=''))))


def append_v11_memory_records(records, path_hint=''):
    path = str(path_hint or _v11_default_memory_path())
    valid_records = [dict(record) for record in list(records or []) if isinstance(record, dict)]
    if not valid_records:
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as handle:
        for record in valid_records:
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + '\n')
    return len(valid_records)


def build_v11_memory_records(accepted_records):
    memory_records = []
    for challenger in list(accepted_records or []):
        source_lane = str(challenger.get('source_lane', challenger.get('origin_label', '')))
        if source_lane not in ('pool_b_llm_ranked_exploit', 'pool_b_llm_ranked_fallback', 'pool_b_rule_exploit', 'pool_b_rule_beam_exploit'):
            continue
        parent = dict(challenger.get('parent_record', {}))
        challenge_summary = dict(challenger.get('summary', {}))
        parent_summary = dict(parent.get('summary', {}))
        parent_desc = _v10_mol_descriptors(parent.get('mol'))
        memory_records.append({
            'parent_signature': str(parent_summary.get('smiles', '')),
            'candidate_signature': str(challenger.get('candidate_signature', '')),
            'weak_target': str(parent.get('weak_target', 'target_b')),
            'chem_fragile': bool(parent.get('chem_fragile', False)),
            'hetero_bucket': _v10_bucket_int(parent_desc.get('hetero_count', 0), 2),
            'ring_bucket': _v10_bucket_int(parent_desc.get('ring_count', 0), 1),
            'site_hint': str(challenger.get('edit_site_hint', '')),
            'operation': str(challenger.get('edit_operation', '')),
            'intent': str(challenger.get('edit_intent', 'balanced')),
            'source_lane': 'llm' if source_lane.startswith('pool_b_llm_ranked') else 'deterministic',
            'full_dock_margin': None if challenger.get('raw_full_combined') is None or parent.get('raw_full_combined') is None else float(parent.get('raw_full_combined')) - float(challenger.get('raw_full_combined')),
            'chem_margin': float(challenge_summary.get('qed', 0.0)) - float(parent_summary.get('qed', 0.0)),
            'accepted': True,
            'observed_outcome': 'accepted',
        })
    return memory_records


def _v11_weak_target(record):
    a = record.get('raw_full_target_a')
    b = record.get('raw_full_target_b')
    if a is None or b is None:
        return str(record.get('weak_target', 'target_b'))
    return 'target_a' if float(a) > float(b) else 'target_b'


def _v11_parent_record(record, is_archive_incumbent):
    annotated = _v10_annotate_parent_record(record, is_archive_incumbent=is_archive_incumbent)
    summary = dict(annotated.get('summary', {}))
    weak_target = _v11_weak_target(annotated)
    annotated['weak_target'] = weak_target
    if weak_target == 'target_a':
        annotated['why_not_beaten_yet'] = 'dock_weak_target_a'
    elif weak_target == 'target_b':
        annotated['why_not_beaten_yet'] = 'dock_weak_target_b'
    elif bool(annotated.get('chem_fragile', False)):
        annotated['why_not_beaten_yet'] = 'chem_fragile'
    else:
        annotated['why_not_beaten_yet'] = 'balanced_needed'
    if float(summary.get('qed', 1.0)) < 0.50 or float(summary.get('sa', 1.0)) < 0.56:
        annotated['chem_fragile'] = True
    return annotated


def build_v11_parent_pool(args, archive_records, candidate_ranking, gen_mols, dock_ctx, chem_balance, logger=None):
    if not bool(getattr(args, 'enable_v11_factory', False)):
        return []
    parents = []
    seen_smiles = set()
    topk = max(1, int(getattr(args, 'v11_parent_topk', 5)))

    def add_record(record, is_archive):
        if record is None:
            return
        summary = dict(record.get('summary', {}))
        smiles = str(summary.get('smiles', '') or '')
        if not smiles or smiles in seen_smiles:
            return
        seen_smiles.add(smiles)
        parents.append(_v11_parent_record(record, is_archive_incumbent=is_archive))

    for record in list(archive_records or [])[:3]:
        add_record(record, True)

    main_count = 0
    for idx, meta in list(candidate_ranking or []):
        mol = gen_mols[int(idx)] if int(idx) < len(gen_mols) else None
        if mol is None:
            continue
        dock_metrics = score_noise_program_docking_proxy(
            dock_ctx,
            gen_mols,
            ranked_items=[(int(idx), dict(meta))],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize', 'dock'),
            vina_seed=int(args.vina_seed),
        )
        merged_meta = dict(meta)
        merged_meta.update(dock_metrics)
        main_count += 1
        record = _v8_parent_record_from_meta(
            name=f'main_{main_count}',
            source='pool_a_main',
            mol=mol,
            meta=merged_meta,
            chem_balance=chem_balance,
            logger=logger,
        )
        add_record(record, False)
        if len(parents) >= topk:
            break
    return parents[:topk]


def _v11_1_pick_unique_record(records, key_fn, used_names):
    ranked = sorted(
        [dict(item) for item in list(records or [])],
        key=key_fn,
    )
    for item in ranked:
        name = str(item.get('name', ''))
        if not name or name in used_names:
            continue
        used_names.add(name)
        return item
    return None


def build_v11_1_slot_records(archive_records):
    archive_records = [dict(item) for item in list(archive_records or [])]
    used = set()
    balanced = _v11_1_pick_unique_record(
        archive_records,
        lambda item: (
            1e9 if _v9_raw_combined(item) is None else float(_v9_raw_combined(item)),
            1e9 if _v9_raw_bottleneck(item) is None else float(_v9_raw_bottleneck(item)),
        ),
        used,
    )
    self_specialist = _v11_1_pick_unique_record(
        archive_records,
        lambda item: (
            1e9 if item.get('raw_full_target_a') is None else float(item.get('raw_full_target_a')),
            1e9 if _v9_raw_combined(item) is None else float(_v9_raw_combined(item)),
        ),
        used,
    )
    cross_specialist = _v11_1_pick_unique_record(
        archive_records,
        lambda item: (
            1e9 if item.get('raw_full_target_b') is None else float(item.get('raw_full_target_b')),
            1e9 if _v9_raw_combined(item) is None else float(_v9_raw_combined(item)),
        ),
        used,
    )
    ordered = [
        ('slot_balanced', balanced),
        ('slot_self_specialist', self_specialist),
        ('slot_cross_specialist', cross_specialist),
    ]
    slots = []
    for slot_name, record in ordered:
        if record is None:
            continue
        slot_record = _v11_parent_record(record, is_archive_incumbent=True)
        slot_record['slot_type'] = str(slot_name)
        slot_record['slot_name'] = str(slot_name)
        slot_record['is_slot_incumbent'] = True
        slots.append(slot_record)
    return slots


def build_v11_1_parent_pool(args, archive_records, candidate_ranking, gen_mols, dock_ctx, chem_balance, logger=None):
    if not bool(getattr(args, 'enable_v11_1_delta_factory', False)):
        return [], []
    parent_topk = max(1, int(getattr(args, 'v11_1_parent_topk', 5)))
    slot_records = build_v11_1_slot_records(archive_records)
    parents = list(slot_records)
    seen_smiles = {str(item.get('summary', {}).get('smiles', '') or '') for item in slot_records}
    main_count = 0
    for idx, meta in list(candidate_ranking or []):
        mol = gen_mols[int(idx)] if int(idx) < len(gen_mols) else None
        if mol is None:
            continue
        dock_metrics = score_noise_program_docking_proxy(
            dock_ctx,
            gen_mols,
            ranked_items=[(int(idx), dict(meta))],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize', 'dock'),
            vina_seed=int(args.vina_seed),
        )
        merged_meta = dict(meta)
        merged_meta.update(dock_metrics)
        main_count += 1
        record = _v8_parent_record_from_meta(
            name=f'main_{main_count}',
            source='pool_a_main',
            mol=mol,
            meta=merged_meta,
            chem_balance=chem_balance,
            logger=logger,
        )
        record = _v11_parent_record(record, is_archive_incumbent=False)
        record['slot_type'] = 'main_challenger'
        smiles = str(record.get('summary', {}).get('smiles', '') or '')
        if not smiles or smiles in seen_smiles:
            continue
        seen_smiles.add(smiles)
        parents.append(record)
        if len(parents) >= parent_topk:
            break
    return slot_records, parents[:parent_topk]


def build_v11_1_factory_round(args, parent_records, chem_balance, surrogate_model, logger=None,
                              round_name='round1', rule_topk=None, second_hop_topk=None, second_hop_budget=None):
    selected_parents = list(parent_records or [])[:max(1, int(getattr(args, 'v11_1_parent_topk', 5)))]
    rule_topk = max(1, int(rule_topk or getattr(args, 'v11_1_rule_topk', 12)))
    second_hop_topk = max(0, int(second_hop_topk or getattr(args, 'v11_1_second_hop_topk', 4)))
    second_hop_budget = max(0, int(second_hop_budget or getattr(args, 'v11_1_second_hop_budget', 8)))
    action_catalog_records = []
    gate_metrics = []
    delta_surrogate_scores = []
    proposal_counter = {'value': 0}
    first_hop_records = []
    second_hop_records = []

    def chem_gate_from_candidate(parent, candidate, source_lane, rationale_tag, parent_record_override=None):
        effective_parent = dict(parent_record_override or parent)
        parent_summary = dict(effective_parent.get('summary', {}))
        parent_mol = effective_parent.get('mol')
        mol = candidate.get('mol')
        summary = _molecule_summary_for_teacher(mol, chem_balance)
        tanimoto = float(candidate.get('tanimoto', 0.0) or 0.0)
        if mol is not None and parent_summary.get('fingerprint') is not None and summary.get('fingerprint') is not None:
            tanimoto = float(DataStructs.TanimotoSimilarity(parent_summary['fingerprint'], summary['fingerprint']))
        atom_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
        ring_delta = abs(_v10_mol_descriptors(mol).get('ring_count', 0) - _v10_mol_descriptors(parent_mol).get('ring_count', 0)) if mol is not None and parent_mol is not None else 999
        heavy_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
        chem_pass = False
        chem_reason = 'invalid_mol'
        chem_risk = []
        if mol is not None:
            chem_reason = 'passed'
            if atom_delta > 2:
                chem_reason = 'atom_delta_exceeded'
            elif tanimoto < float(getattr(args, 'v10_tanimoto_min', 0.45)):
                chem_reason = 'tanimoto_too_low'
            elif tanimoto > float(getattr(args, 'v10_tanimoto_max', 0.92)):
                chem_reason = 'tanimoto_too_high'
            elif ring_delta > 1:
                chem_reason = 'ring_delta_exceeded'
            elif heavy_delta > 2:
                chem_reason = 'heavy_atom_delta_exceeded'
            else:
                chem_pass = True
                if float(summary.get('qed', 0.0)) < float(parent_summary.get('qed', 0.0)):
                    chem_risk.append('qed_down')
                if float(summary.get('sa', 0.0)) < float(parent_summary.get('sa', 0.0)):
                    chem_risk.append('sa_down')
        record = {
            'name': f'v11_1_{round_name}_{proposal_counter["value"]:03d}',
            'reference_parent_name': str(effective_parent.get('name', 'archive_parent')),
            'source_lane': source_lane,
            'edited_smiles': str(candidate.get('edited_smiles', candidate.get('smiles', ''))),
            'edit_intent': str(candidate.get('intent_default', effective_parent.get('weak_target', 'balanced'))),
            'edit_rationale_tag': str(rationale_tag),
            'edit_site_hint': str(candidate.get('site_hint', '')),
            'edit_operation': str(candidate.get('operation', '')),
            'candidate_id': str(candidate.get('candidate_id', '')),
            'candidate_signature': str(candidate.get('candidate_signature', '')),
            'action_descriptor': str(candidate.get('descriptor', '')),
            'rdkit_valid': bool(mol is not None),
            'atom_delta': int(atom_delta),
            'ring_delta': int(ring_delta),
            'tanimoto_to_parent': float(tanimoto),
            'chem_gate_pass': bool(chem_pass),
            'chem_gate_reason': chem_reason,
            'chem_risk': list(chem_risk),
            'parent_record': dict(effective_parent),
            'slot_type': str(effective_parent.get('slot_type', 'slot_balanced')),
            'mol': mol,
            'meta': dict(summary),
            'summary': dict(summary),
            'origin_label': source_lane,
            'raw_score_target_a': None,
            'raw_score_target_b': None,
            'raw_min_target_a': None,
            'raw_min_target_b': None,
            'raw_full_target_a': None,
            'raw_full_target_b': None,
            'raw_full_combined': None,
            'raw_full_bottleneck': None,
            'metrics': {
                'qed': float(summary.get('qed', 0.0)),
                'sa': float(summary.get('sa', 0.0)),
                'lipinski': int(summary.get('lipinski', 0)),
            },
        }
        score_meta = score_delta_candidate_record(surrogate_model, record)
        record.update(score_meta)
        gate_metrics.append({
            'proposal_name': str(record.get('name')),
            'proposal_index': int(proposal_counter['value']),
            'stage': 'chem_gate',
            'parent_name': str(effective_parent.get('name', 'archive_parent')),
            'slot_type': str(effective_parent.get('slot_type', 'slot_balanced')),
            'origin_label': source_lane,
            'chem_gate_valid': bool(mol is not None),
            'chem_gate_pass': bool(chem_pass),
            'chem_gate_reason': chem_reason,
            'chem_risk': list(chem_risk),
            'surrogate_rank_score': float(record.get('surrogate_rank_score', 0.0)),
            'round_name': round_name,
        })
        proposal_counter['value'] += 1
        return record

    for parent in selected_parents:
        weak_target = str(parent.get('weak_target', 'target_b'))
        intent = 'rescue_a' if weak_target == 'target_a' else 'rescue_b'
        if bool(parent.get('chem_fragile', False)):
            intent = 'chem_repair'
        catalog = build_rankable_action_catalog(
            parent.get('mol'),
            intent=intent,
            max_candidates=rule_topk,
            max_products_per_action=1,
        )
        for item in catalog:
            action_catalog_records.append({
                **dict(item),
                'reference_parent_name': str(parent.get('name', 'archive_parent')),
                'slot_type': str(parent.get('slot_type', 'slot_balanced')),
                'round_name': round_name,
            })
            record = chem_gate_from_candidate(parent, item, 'pool_b_rule_exploit', 'rule_first_hop')
            if record.get('chem_gate_pass'):
                first_hop_records.append(record)

    first_hop_records.sort(key=lambda item: float(item.get('surrogate_rank_score', 0.0)), reverse=True)
    for rank_idx, item in enumerate(first_hop_records):
        delta_surrogate_scores.append({
            'name': str(item.get('name')),
            'reference_parent_name': str(item.get('reference_parent_name')),
            'source_lane': str(item.get('source_lane')),
            'slot_type': str(item.get('slot_type', 'slot_balanced')),
            'pred_delta_self': float(item.get('pred_delta_self', 0.0)),
            'pred_delta_cross': float(item.get('pred_delta_cross', 0.0)),
            'pred_delta_combined': float(item.get('pred_delta_combined', 0.0)),
            'pred_delta_bottleneck': float(item.get('pred_delta_bottleneck', 0.0)),
            'pred_chem_risk': float(item.get('pred_chem_risk', 0.0)),
            'surrogate_rank_score': float(item.get('surrogate_rank_score', 0.0)),
            'rank': int(rank_idx),
            'round_name': round_name,
        })
    for seed in first_hop_records[:second_hop_topk]:
        parent = dict(seed.get('parent_record', {}))
        hop_catalog = build_rankable_action_catalog(
            seed.get('mol'),
            intent=str(seed.get('edit_intent', 'balanced') or 'balanced'),
            max_candidates=4,
            max_products_per_action=1,
        )
        built = 0
        for candidate in hop_catalog:
            if not _v11_second_hop_safe(str(seed.get('edit_operation', '')), str(candidate.get('operation', ''))):
                continue
            record = chem_gate_from_candidate(
                parent,
                candidate,
                'pool_b_rule_beam_exploit',
                'rule_second_hop',
                parent_record_override=parent,
            )
            if record.get('chem_gate_pass'):
                second_hop_records.append(record)
                built += 1
            if len(second_hop_records) >= second_hop_budget or built >= 2:
                break
        if len(second_hop_records) >= second_hop_budget:
            break

    combined_rule_records = list(first_hop_records) + list(second_hop_records)
    combined_rule_records.sort(key=lambda item: float(item.get('surrogate_rank_score', 0.0)), reverse=True)
    gate_summary = {
        'round_name': round_name,
        'parents': int(len(selected_parents)),
        'rule_valid_products_after_chem': int(len(first_hop_records)),
        'beam_valid_products_after_chem': int(len(second_hop_records)),
        'delta_surrogate_training_count': int(surrogate_model.get('training_count', 0) if isinstance(surrogate_model, dict) else 0),
    }
    if logger is not None:
        logger.info('[SMAN8 v11.1] %s parents=%d rule_after_chem=%d beam_after_chem=%d',
                    round_name, len(selected_parents), len(first_hop_records), len(second_hop_records))
    return {
        'action_catalog_records': action_catalog_records,
        'rule_candidate_records': combined_rule_records,
        'delta_surrogate_scores': delta_surrogate_scores,
        'gate_metrics': gate_metrics,
        'gate_summary': gate_summary,
    }


def _v11_second_hop_safe(first_op, second_op):
    polar_ops = {'add_oh', 'add_nh2', 'amide_like_polarize', 'oh_to_nh2', 'o_to_nh', 'nh_to_o'}
    hydrophobe_ops = {'methyl_to_f', 'methyl_to_cl', 'add_f', 'add_cl', 'hydroxyl_to_f', 'terminal_oh_to_f'}
    trim_ops = {'demethylate', 'small_alkyl_trim'}
    if first_op == second_op:
        return False
    if first_op in polar_ops and second_op in hydrophobe_ops:
        return True
    if first_op in hydrophobe_ops and second_op in polar_ops:
        return True
    if first_op in hydrophobe_ops and second_op in trim_ops:
        return True
    if first_op in trim_ops and second_op in hydrophobe_ops:
        return True
    return False


def build_v11_factory_round(args, pair_summary, parent_records, chem_balance, surrogate_model, logger=None,
                            round_name='round1', parent_topk=None, rule_topk=None, second_hop_topk=None,
                            second_hop_budget=None):
    memory_hits = []
    parent_memory_map = {}
    memory_path = _v11_memory_path(args)
    selected_parents = list(parent_records or [])[:max(1, int(parent_topk or getattr(args, 'v11_parent_topk', 5)))]
    catalog_by_parent = {}
    action_catalog_records = []
    for parent in selected_parents:
        hits = retrieve_v10_2_memory(
            parent,
            topk=max(0, int(getattr(args, 'v11_memory_topk', 3))),
            path_hint=memory_path,
        )
        if hits:
            parent_memory_map[str(parent.get('name', ''))] = hits
            memory_hits.extend(hits)
        weak_target = str(parent.get('weak_target', 'target_b'))
        intent = 'rescue_a' if weak_target == 'target_a' else 'rescue_b'
        if bool(parent.get('chem_fragile', False)):
            intent = 'chem_repair'
        catalog = build_rankable_action_catalog(
            parent.get('mol'),
            intent=intent,
            max_candidates=max(1, int(rule_topk or getattr(args, 'v11_rule_topk', 12))),
            max_products_per_action=1,
        )
        catalog_by_parent[str(parent.get('name', 'archive_parent'))] = list(catalog)
        for item in catalog:
            record = dict(item)
            record['reference_parent_name'] = str(parent.get('name', 'archive_parent'))
            record['weak_target'] = weak_target
            record['round_name'] = round_name
            action_catalog_records.append(record)

    payload = build_v10_2_action_rank_payload(
        pair_summary,
        selected_parents,
        catalog_by_parent,
        memory_examples=memory_hits[:max(0, int(getattr(args, 'v11_memory_topk', 3)))],
        max_selected_per_parent=2,
    )
    raw, parsed, error = call_v10_2_action_rank(
        payload,
        logger=logger,
        timeout=int(getattr(args, 'llm_timeout', 180)),
        max_retries=int(getattr(args, 'llm_retries', 2)),
        retry_backoff=float(getattr(args, 'llm_retry_backoff', 2.0)),
    )
    parsed_map = {}
    for item in list(parsed.get('responses', [])):
        parent_name = str(item.get('reference_parent_name', ''))
        parsed_map[parent_name] = {
            'selected_candidate_ids': [str(x) for x in list(item.get('selected_candidate_ids', []))],
            'edit_intent': str(item.get('edit_intent', 'balanced')),
            'confidence': str(item.get('confidence', 'medium')),
        }

    llm_rank_records = []
    llm_product_records = []
    rule_records = []
    surrogate_scores = []
    gate_metrics = []
    proposal_counter = {'value': 0}

    def chem_gate_from_candidate(parent, candidate, source_lane, intent, rationale_tag, action_record=None, parent_record_override=None):
        effective_parent = dict(parent_record_override or parent)
        parent_summary = dict(effective_parent.get('summary', {}))
        parent_mol = effective_parent.get('mol')
        mol = candidate.get('mol')
        smiles = str(candidate.get('edited_smiles', candidate.get('smiles', ''))).strip()
        summary = _molecule_summary_for_teacher(mol, chem_balance)
        tanimoto = float(candidate.get('tanimoto', 0.0) or 0.0)
        if mol is not None and parent_summary.get('fingerprint') is not None and summary.get('fingerprint') is not None:
            tanimoto = float(DataStructs.TanimotoSimilarity(parent_summary['fingerprint'], summary['fingerprint']))
        atom_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
        ring_delta = abs(_v10_mol_descriptors(mol).get('ring_count', 0) - _v10_mol_descriptors(parent_mol).get('ring_count', 0)) if mol is not None and parent_mol is not None else 999
        heavy_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
        chem_pass = False
        chem_reason = 'invalid_mol'
        chem_risk = []
        if mol is not None:
            chem_reason = 'passed'
            if atom_delta > 2:
                chem_reason = 'atom_delta_exceeded'
            elif tanimoto < float(getattr(args, 'v10_tanimoto_min', 0.45)):
                chem_reason = 'tanimoto_too_low'
            elif tanimoto > float(getattr(args, 'v10_tanimoto_max', 0.92)):
                chem_reason = 'tanimoto_too_high'
            elif ring_delta > 1:
                chem_reason = 'ring_delta_exceeded'
            elif heavy_delta > 2:
                chem_reason = 'heavy_atom_delta_exceeded'
            else:
                chem_pass = True
                if float(summary.get('qed', 0.0)) < float(parent_summary.get('qed', 0.0)):
                    chem_risk.append('qed_down')
                if float(summary.get('sa', 0.0)) < float(parent_summary.get('sa', 0.0)):
                    chem_risk.append('sa_down')
        record = {
            'name': f'{"llmrank" if source_lane.startswith("pool_b_llm_ranked") else "rule"}_{round_name}_{proposal_counter["value"]:03d}',
            'reference_parent_name': str(effective_parent.get('name', 'archive_parent')),
            'source_lane': source_lane,
            'edited_smiles': smiles,
            'edit_intent': str(intent),
            'edit_rationale_tag': str(rationale_tag),
            'edit_site_hint': str(candidate.get('site_hint', '')),
            'edit_operation': str(candidate.get('operation', '')),
            'candidate_id': str(candidate.get('candidate_id', '')),
            'candidate_signature': str(candidate.get('candidate_signature', '')),
            'action_descriptor': str(candidate.get('descriptor', '')),
            'action_record': dict(action_record or {}),
            'rdkit_valid': bool(mol is not None),
            'atom_delta': int(atom_delta),
            'ring_delta': int(ring_delta),
            'tanimoto_to_parent': float(tanimoto),
            'chem_gate_pass': bool(chem_pass),
            'chem_gate_reason': chem_reason,
            'chem_risk': list(chem_risk),
            'parent_record': dict(effective_parent),
            'mol': mol,
            'meta': dict(summary),
            'summary': dict(summary),
            'origin_label': source_lane,
            'raw_score_target_a': None,
            'raw_score_target_b': None,
            'raw_min_target_a': None,
            'raw_min_target_b': None,
            'raw_full_target_a': None,
            'raw_full_target_b': None,
            'raw_full_combined': None,
            'raw_full_bottleneck': None,
            'metrics': {
                'qed': float(summary.get('qed', 0.0)),
                'sa': float(summary.get('sa', 0.0)),
                'lipinski': int(summary.get('lipinski', 0)),
            },
        }
        score_meta = score_candidate_record(surrogate_model, record)
        record.update(score_meta)
        gate_metrics.append({
            'proposal_name': str(record.get('name')),
            'proposal_index': int(proposal_counter['value']),
            'stage': 'chem_gate',
            'parent_name': str(effective_parent.get('name', 'archive_parent')),
            'origin_label': source_lane,
            'chem_gate_valid': bool(mol is not None),
            'chem_gate_pass': bool(chem_pass),
            'chem_gate_reason': chem_reason,
            'chem_risk': list(chem_risk),
            'candidate_id': str(candidate.get('candidate_id', '')),
            'source_lane': source_lane,
            'surrogate_score': float(record.get('surrogate_score', 0.0)),
            'round_name': round_name,
        })
        proposal_counter['value'] += 1
        return record

    for parent in selected_parents:
        parent_name = str(parent.get('name', 'archive_parent'))
        catalog = list(catalog_by_parent.get(parent_name, []))
        catalog_map = {str(item.get('candidate_id', '')): dict(item) for item in catalog}
        parsed_item = dict(parsed_map.get(parent_name, {}))
        selected_ids = [str(x) for x in list(parsed_item.get('selected_candidate_ids', []))]
        fallback_used = False
        if not selected_ids:
            selected_ids = [str(item.get('candidate_id', '')) for item in catalog[:2]]
            fallback_used = True
        llm_rank_records.append({
            'reference_parent_name': parent_name,
            'selected_candidate_ids': list(selected_ids),
            'edit_intent': str(parsed_item.get('edit_intent', 'balanced') or 'balanced'),
            'confidence': str(parsed_item.get('confidence', 'medium') or 'medium'),
            'used_fallback': bool(fallback_used),
            'round_name': round_name,
            'source_lane': 'pool_b_llm_ranked_fallback' if fallback_used else 'pool_b_llm_ranked_exploit',
        })
        for candidate_id in selected_ids[:2]:
            candidate = dict(catalog_map.get(candidate_id, {}))
            if not candidate:
                continue
            record = chem_gate_from_candidate(
                parent,
                candidate,
                'pool_b_llm_ranked_fallback' if fallback_used else 'pool_b_llm_ranked_exploit',
                parsed_item.get('edit_intent', 'balanced') or 'balanced',
                'llm_ranked_catalog',
                action_record={'candidate_id': candidate_id, 'used_fallback': bool(fallback_used)},
            )
            if record.get('chem_gate_pass'):
                llm_product_records.append(record)
        used_ids = set(selected_ids)
        rule_added = 0
        for candidate in catalog:
            candidate_id = str(candidate.get('candidate_id', ''))
            if candidate_id in used_ids:
                continue
            record = chem_gate_from_candidate(
                parent,
                candidate,
                'pool_b_rule_exploit',
                str(candidate.get('intent_default', 'balanced') or 'balanced'),
                'rule_action_catalog',
                action_record={'candidate_id': candidate_id},
            )
            if record.get('chem_gate_pass'):
                rule_records.append(record)
                rule_added += 1
            if rule_added >= max(1, int(rule_topk or getattr(args, 'v11_rule_topk', 12))):
                break

    first_hop_for_beam = sorted(
        [dict(item) for item in rule_records],
        key=lambda item: float(item.get('surrogate_score', 0.0)),
        reverse=True,
    )[:max(0, int(second_hop_topk or getattr(args, 'v11_second_hop_topk', 4)))]
    second_hop_records = []
    for seed in first_hop_for_beam:
        parent = dict(seed.get('parent_record', {}))
        hop_catalog = build_rankable_action_catalog(
            seed.get('mol'),
            intent=str(seed.get('edit_intent', 'balanced') or 'balanced'),
            max_candidates=4,
            max_products_per_action=1,
        )
        built = 0
        for candidate in hop_catalog:
            if not _v11_second_hop_safe(str(seed.get('edit_operation', '')), str(candidate.get('operation', ''))):
                continue
            record = chem_gate_from_candidate(
                parent,
                candidate,
                'pool_b_rule_beam_exploit',
                str(seed.get('edit_intent', 'balanced') or 'balanced'),
                'rule_second_hop',
                action_record={'seed_name': str(seed.get('name', '')), 'candidate_id': str(candidate.get('candidate_id', ''))},
                parent_record_override=parent,
            )
            if record.get('chem_gate_pass'):
                second_hop_records.append(record)
                built += 1
            if len(second_hop_records) >= max(0, int(second_hop_budget or getattr(args, 'v11_second_hop_budget', 8))):
                break
            if built >= 2:
                break
        if len(second_hop_records) >= max(0, int(second_hop_budget or getattr(args, 'v11_second_hop_budget', 8))):
            break

    combined_rule_records = list(rule_records) + list(second_hop_records)
    scored_records = list(llm_product_records) + list(combined_rule_records)
    scored_records.sort(key=lambda item: float(item.get('surrogate_score', 0.0)), reverse=True)
    for rank_idx, item in enumerate(scored_records):
        surrogate_scores.append({
            'name': str(item.get('name')),
            'reference_parent_name': str(item.get('reference_parent_name')),
            'source_lane': str(item.get('source_lane')),
            'surrogate_score': float(item.get('surrogate_score', 0.0)),
            'surrogate_linear': float(item.get('surrogate_linear', 0.0)),
            'surrogate_neighbor': float(item.get('surrogate_neighbor', 0.0)),
            'surrogate_training_count': int(item.get('surrogate_training_count', 0)),
            'rank': int(rank_idx),
            'round_name': round_name,
        })

    gate_summary = {
        'round_name': round_name,
        'parents': int(len(selected_parents)),
        'llm_rank_selected': int(sum(len(item.get('selected_candidate_ids', [])) for item in llm_rank_records)),
        'llm_valid_products_after_chem': int(len(llm_product_records)),
        'rule_valid_products_after_chem': int(len(rule_records)),
        'beam_valid_products_after_chem': int(len(second_hop_records)),
        'llm_fallback_count': int(sum(1 for item in llm_rank_records if item.get('used_fallback'))),
        'surrogate_training_count': int(surrogate_model.get('training_count', 0) if isinstance(surrogate_model, dict) else 0),
    }
    if logger is not None:
        logger.info('[SMAN8 v11] %s parents=%d llm_rank_selected=%d llm_after_chem=%d rule_after_chem=%d beam_after_chem=%d',
                    round_name,
                    len(selected_parents),
                    gate_summary['llm_rank_selected'],
                    len(llm_product_records),
                    len(rule_records),
                    len(second_hop_records))
    return {
        'action_catalog_records': action_catalog_records,
        'llm_rank_records': llm_rank_records,
        'llm_product_records': llm_product_records,
        'rule_candidate_records': combined_rule_records,
        'surrogate_scores': surrogate_scores,
        'gate_metrics': gate_metrics,
        'gate_summary': gate_summary,
        'memory_hits': memory_hits[:],
        'calls': [{'payload': payload, 'raw': raw, 'parsed': parsed, 'error': error, 'memory_by_parent': parent_memory_map}],
    }


def build_v8_molecule_parent_pool(args, chem_balance, control_entries, candidate_ranking, gen_mols, dock_ctx, logger=None):
    if not bool(getattr(args, 'enable_v8_molecule_exploit', False)):
        return []
    parents = []
    seen_smiles = set()
    topk = max(1, int(getattr(args, 'v8_parent_topk', 4)))

    def add_parent(record):
        if record is None:
            return
        smiles = str(record.get('summary', {}).get('smiles', '') or '')
        if not smiles or smiles in seen_smiles:
            return
        seen_smiles.add(smiles)
        parents.append(record)

    for idx, meta in list(candidate_ranking or [])[:2]:
        mol = gen_mols[int(idx)] if int(idx) < len(gen_mols) else None
        if mol is None:
            continue
        dock_metrics = score_noise_program_docking_proxy(
            dock_ctx,
            gen_mols,
            ranked_items=[(int(idx), dict(meta))],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize', 'dock'),
            vina_seed=int(args.vina_seed),
        )
        merged_meta = dict(meta)
        merged_meta.update(dock_metrics)
        record = _v8_parent_record_from_meta(
            name=f'main_v8_parent_{idx}',
            source='pool_a_main',
            mol=mol,
            meta=merged_meta,
            chem_balance=chem_balance,
            logger=logger,
        )
        add_parent(record)
        if len(parents) >= topk:
            return parents[:topk]

    for entry_idx, entry in enumerate(list(control_entries or [])[:1]):
        record = _v8_parent_record_from_meta(
            name=f'control_v8_parent_{entry_idx}',
            source='control_pool_baseline',
            mol=entry.get('mol'),
            meta=entry.get('meta', {}),
            chem_balance=chem_balance,
            logger=logger,
        )
        add_parent(record)
        if len(parents) >= topk:
            return parents[:topk]

    history_parent = load_v8_history_parent(args, chem_balance, logger=logger)
    add_parent(history_parent)
    return parents[:topk]


def build_v8_molecule_exploit_pool(args, pair_summary, parent_records, chem_balance, logger=None):
    if not bool(getattr(args, 'enable_v8_molecule_exploit', False)):
        return [], [], []
    accepted = []
    gate_metrics = []
    call_records = []
    for parent_idx, parent in enumerate(list(parent_records or [])[:max(1, int(getattr(args, 'v8_parent_topk', 4)))]):
        payload = build_molecule_exploit_payload(pair_summary, {
            'name': parent['name'],
            'source': parent['source'],
            'smiles': parent['summary'].get('smiles'),
            'full_dock_combined': parent.get('parent_full_dock_pos', 0.0),
            'full_dock_bottleneck': parent.get('parent_full_dock_bottleneck', 0.0),
            'cheap_dock_combined': parent.get('parent_cheap_dock_pos', 0.0),
            'qed': parent['summary'].get('qed', 0.0),
            'sa': parent['summary'].get('sa', 0.0),
            'lipinski': parent['summary'].get('lipinski', 0.0),
            'atom_count': parent['summary'].get('atom_count', 0),
            'mw': parent['summary'].get('mw', 0.0),
            'tpsa': parent['summary'].get('tpsa', 0.0),
            'largest_ring': parent['summary'].get('largest_ring', 0.0),
            'hetero_ratio': parent['summary'].get('hetero_ratio', 0.0),
            'weak_target': parent['weak_target'],
            'failure_tags': parent['failure_tags'],
        })
        raw, parsed, error = call_molecule_exploit(
            payload,
            logger=logger,
            timeout=int(getattr(args, 'llm_timeout', 180)),
            max_retries=int(getattr(args, 'llm_retries', 2)),
            retry_backoff=float(getattr(args, 'llm_retry_backoff', 2.0)),
        )
        call_records.append({'payload': payload, 'raw': raw, 'parsed': parsed, 'error': error, 'parent_name': parent['name']})
        for proposal_idx, proposal in enumerate(list(parsed.get('proposals', []))[:max(1, int(getattr(args, 'v8_llm_edits_per_parent', 2)))]):
            mol = _embed_smiles_to_mol(proposal.get('edited_smiles'))
            summary = _molecule_summary_for_teacher(mol, chem_balance)
            parent_summary = dict(parent.get('summary', {}))
            tanimoto = 0.0
            if mol is not None and parent_summary.get('fingerprint') is not None and summary.get('fingerprint') is not None:
                tanimoto = float(DataStructs.TanimotoSimilarity(parent_summary['fingerprint'], summary['fingerprint']))
            atom_delta = abs(int(summary.get('atom_count', 0)) - int(parent_summary.get('atom_count', 0))) if summary else 999
            qed_floor = max(float(getattr(args, 'v8_qed_floor', 0.47)) - 0.02, float(parent_summary.get('qed', 0.0)) - 0.06)
            sa_floor = max(float(getattr(args, 'v8_sa_floor', 0.56)) - 0.02, float(parent_summary.get('sa', 0.0)) - 0.05)
            chem_reason = 'passed'
            if mol is None:
                chem_reason = 'invalid_mol'
            elif atom_delta > 3:
                chem_reason = 'atom_delta_exceeded'
            elif tanimoto < float(getattr(args, 'v8_tanimoto_min', 0.40)):
                chem_reason = 'tanimoto_too_low'
            elif tanimoto > float(getattr(args, 'v8_tanimoto_max', 0.92)):
                chem_reason = 'tanimoto_too_high'
            elif float(summary.get('qed', 0.0)) < qed_floor:
                chem_reason = 'qed_below_floor'
            elif float(summary.get('sa', 0.0)) < sa_floor:
                chem_reason = 'sa_below_floor'
            chem_pass = (
                mol is not None
                and atom_delta <= 3
                and tanimoto >= float(getattr(args, 'v8_tanimoto_min', 0.40))
                and tanimoto <= float(getattr(args, 'v8_tanimoto_max', 0.92))
                and float(summary.get('qed', 0.0)) >= qed_floor
                and float(summary.get('sa', 0.0)) >= sa_floor
            )
            base_meta = dict(summary)
            base_meta['selection_score'] = 0.60 * float(parent.get('parent_selection_score', 0.0)) + 0.40 * float(summary.get('chem_balance_score', 0.0))
            base_meta['origin_label'] = 'pool_b_molecule_exploit'
            base_meta['edit_intent'] = proposal.get('edit_intent', 'balanced')
            base_meta['edit_rationale_tag'] = proposal.get('edit_rationale_tag', 'local_scaffold_edit')
            base_meta['parent_name'] = parent['name']
            base_meta['parent_source'] = parent['source']
            base_meta['exploit_margin_bonus'] = 0.0
            record = {
                'proposal_index': len(accepted),
                'parent_name': parent['name'],
                'parent_source': parent['source'],
                'parent_record': dict(parent),
                'edited_smiles': proposal.get('edited_smiles'),
                'edit_intent': proposal.get('edit_intent', 'balanced'),
                'edit_rationale_tag': proposal.get('edit_rationale_tag', 'local_scaffold_edit'),
                'mol': mol,
                'meta': base_meta,
                'tanimoto_to_parent': float(tanimoto),
                'atom_delta': int(atom_delta),
                'chem_gate_pass': bool(chem_pass),
                'chem_gate_reason': chem_reason,
                'qed_floor': float(qed_floor),
                'sa_floor': float(sa_floor),
                'origin_label': 'pool_b_molecule_exploit',
            }
            gate_metrics.append({
                'proposal_index': int(record['proposal_index']),
                'stage': 'chem_gate',
                'parent_name': parent['name'],
                'tanimoto_to_parent': float(tanimoto),
                'atom_delta': int(atom_delta),
                'qed': float(summary.get('qed', 0.0)),
                'sa': float(summary.get('sa', 0.0)),
                'qed_floor': float(qed_floor),
                'sa_floor': float(sa_floor),
                'chem_gate_valid': bool(mol is not None),
                'chem_gate_pass': bool(chem_pass),
                'chem_gate_reason': chem_reason,
                'origin_label': 'pool_b_molecule_exploit',
            })
            if chem_pass:
                accepted.append(record)
    if logger is not None:
        logger.info('[SMAN8 v8] molecule exploit parents=%d accepted_after_chem=%d', len(parent_records or []), len(accepted))
    return accepted, gate_metrics, call_records


def gate_v8_molecule_candidates(args, dock_ctx, exploit_records, logger=None):
    if not bool(getattr(args, 'enable_v8_molecule_exploit', False)):
        return [], [], []
    exploit_mols = [record['mol'] for record in exploit_records]
    candidate_ranking = []
    gate_metrics = []
    margin_metrics = []
    cheap_scored = []
    cheap_valid_count = 0
    cheap_pass_count = 0
    full_valid_count = 0
    full_pass_count = 0
    for idx, record in enumerate(exploit_records):
        mol = exploit_mols[idx]
        if mol is None:
            continue
        meta = dict(record.get('meta', {}))
        cheap = score_noise_program_docking_proxy(
            dock_ctx,
            exploit_mols,
            ranked_items=[(idx, meta)],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize'),
            vina_seed=int(args.vina_seed),
        )
        meta.update(cheap)
        chem_score = _v8_chem_score(meta.get('qed', 0.0), meta.get('sa', 0.0), meta.get('lipinski', 0.0))
        minimize_valid = bool(meta.get('minimize_valid', False))
        score_only_valid = bool(meta.get('score_only_valid', False))
        cheap_valid = False
        cheap_reason = 'minimize_invalid'
        cheap_rank = None
        if minimize_valid and not score_only_valid:
            cheap_valid = True
            cheap_reason = 'score_only_invalid_fallback'
            cheap_rank = (
                0.75 * float(meta.get('minimize_combined', 0.0) or 0.0)
                + 0.25 * float(chem_score)
            )
        elif minimize_valid and score_only_valid:
            cheap_valid = True
            cheap_reason = 'full_cheap_signal'
            cheap_rank = (
                0.50 * float(meta.get('minimize_combined', 0.0) or 0.0)
                + 0.25 * float(meta.get('score_only_combined', 0.0) or 0.0)
                + 0.25 * float(chem_score)
            )
        meta['cheap_gate_valid'] = bool(cheap_valid)
        meta['cheap_gate_pass'] = False
        meta['cheap_gate_reason'] = cheap_reason
        meta['cheap_gate_score'] = None if cheap_rank is None else float(cheap_rank)
        gate_metrics.append({
            'proposal_index': int(idx),
            'stage': 'cheap_gate',
            'parent_name': record.get('parent_name'),
            'cheap_gate_valid': bool(cheap_valid),
            'cheap_gate_pass': False,
            'cheap_gate_reason': cheap_reason,
            'cheap_gate_score': None if cheap_rank is None else float(cheap_rank),
            'score_only_valid': bool(score_only_valid),
            'score_only_combined': None if meta.get('score_only_combined') is None else float(meta.get('score_only_combined')),
            'minimize_valid': bool(minimize_valid),
            'minimize_combined': None if meta.get('minimize_combined') is None else float(meta.get('minimize_combined')),
            'chem_score': float(chem_score),
            'origin_label': 'pool_b_molecule_exploit',
        })
        if cheap_valid:
            cheap_valid_count += 1
            cheap_scored.append((idx, meta, record))
    cheap_scored.sort(key=lambda item: float(item[1].get('cheap_gate_score', 0.0)), reverse=True)
    full_topk = max(0, int(getattr(args, 'v8_full_dock_topk', 6)))
    selected_for_full = cheap_scored[:full_topk]
    cheap_pass_count = len(selected_for_full)
    selected_indices = {int(item[0]) for item in selected_for_full}
    for _, meta, _ in selected_for_full:
        meta['cheap_gate_pass'] = True
    for metric in gate_metrics:
        if metric.get('stage') == 'cheap_gate' and int(metric.get('proposal_index', -1)) in selected_indices:
            metric['cheap_gate_pass'] = True
    for idx, meta, record in selected_for_full:
        full_metrics = score_noise_program_docking_proxy(
            dock_ctx,
            exploit_mols,
            ranked_items=[(idx, meta)],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize', 'dock'),
            vina_seed=int(args.vina_seed),
        )
        meta.update(full_metrics)
        dock_valid = bool(meta.get('dock_valid', False))
        full_valid = bool(dock_valid)
        if full_valid:
            full_valid_count += 1
        parent_record = dict(record.get('parent_record', {}))
        parent_full = float(parent_record.get('parent_full_dock_pos', 0.0))
        parent_bottleneck = float(parent_record.get('parent_full_dock_bottleneck', 0.0))
        full_margin = float(meta.get('dock_combined', 0.0) or 0.0) - parent_full
        bottleneck_margin = float(meta.get('dock_bottleneck', 0.0) or 0.0) - parent_bottleneck
        full_pass = False
        full_reason = 'dock_invalid'
        if dock_valid:
            full_pass = (
                full_margin > 0.0
                or (
                    bottleneck_margin > 0.0
                    and float(meta.get('qed', 0.0)) >= float(record.get('qed_floor', getattr(args, 'v8_qed_floor', 0.47)))
                    and float(meta.get('sa', 0.0)) >= float(record.get('sa_floor', getattr(args, 'v8_sa_floor', 0.56)))
                )
            )
            if full_margin > 0.0:
                full_reason = 'beat_parent'
            elif full_pass:
                full_reason = 'beat_bottleneck_with_chem'
            else:
                full_reason = 'dock_not_better_than_parent'
        meta['full_gate_valid'] = bool(full_valid)
        meta['full_gate_pass'] = bool(full_pass)
        meta['full_gate_reason'] = full_reason
        gate_metrics.append({
            'proposal_index': int(idx),
            'stage': 'full_gate',
            'parent_name': record.get('parent_name'),
            'full_gate_valid': bool(full_valid),
            'full_dock_margin': float(full_margin),
            'full_dock_bottleneck_margin': float(bottleneck_margin),
            'full_gate_pass': bool(full_pass),
            'full_gate_reason': full_reason,
            'dock_valid': bool(dock_valid),
            'origin_label': 'pool_b_molecule_exploit',
        })
        if not full_pass:
            continue
        full_pass_count += 1
        meta['exploit_margin_bonus'] = float(max(full_margin, 0.80 * bottleneck_margin, 0.0))
        meta['full_dock_margin'] = float(full_margin)
        meta['full_dock_bottleneck_margin'] = float(bottleneck_margin)
        candidate_ranking.append((int(idx), meta))
        margin_metrics.append({
            'proposal_index': int(idx),
            'parent_name': record.get('parent_name'),
            'full_dock_margin': float(full_margin),
            'full_dock_bottleneck_margin': float(bottleneck_margin),
            'origin_label': 'pool_b_molecule_exploit',
        })
    candidate_ranking.sort(key=lambda item: float(item[1].get('exploit_margin_bonus', 0.0)) + float(item[1].get('dock_combined', 0.0)), reverse=True)
    if logger is not None:
        logger.info(
            '[SMAN8 v8] molecule exploit cheap_valid=%d cheap_pass=%d full_valid=%d full_pass=%d',
            cheap_valid_count, cheap_pass_count, full_valid_count, full_pass_count,
        )
    return candidate_ranking, gate_metrics, margin_metrics


def _teacher_match_score(parent_summary, teacher_summary, candidate_meta, candidate_mol, chem_balance):
    if candidate_mol is None:
        return 0.0, {}
    cand_summary = _molecule_summary_for_teacher(candidate_mol, chem_balance)
    parent_fp = parent_summary.get('fingerprint')
    teacher_fp = teacher_summary.get('fingerprint')
    cand_fp = cand_summary.get('fingerprint')
    teacher_sim = 0.0
    parent_sim = 0.0
    if teacher_fp is not None and cand_fp is not None:
        teacher_sim = float(DataStructs.TanimotoSimilarity(teacher_fp, cand_fp))
    if parent_fp is not None and cand_fp is not None:
        parent_sim = float(DataStructs.TanimotoSimilarity(parent_fp, cand_fp))

    def closeness(value, target, scale):
        return max(0.0, 1.0 - abs(float(value) - float(target)) / max(float(scale), 1e-6))

    mw_close = closeness(cand_summary.get('mw', 0.0), teacher_summary.get('mw', 0.0), 80.0)
    tpsa_close = closeness(cand_summary.get('tpsa', 0.0), teacher_summary.get('tpsa', 0.0), 30.0)
    ring_close = closeness(cand_summary.get('largest_ring', 0.0), teacher_summary.get('largest_ring', 0.0), 2.0)
    hetero_close = closeness(cand_summary.get('hetero_ratio', 0.0), teacher_summary.get('hetero_ratio', 0.0), 0.15)
    chem_bonus = 0.5 * float(candidate_meta.get('qed', 0.0)) + 0.5 * float(candidate_meta.get('sa', 0.0))
    score = (
        0.45 * teacher_sim
        + 0.20 * parent_sim
        + 0.10 * mw_close
        + 0.10 * tpsa_close
        + 0.05 * ring_close
        + 0.05 * hetero_close
        + 0.05 * chem_bonus
    )
    metrics = {
        'teacher_tanimoto': float(teacher_sim),
        'parent_tanimoto': float(parent_sim),
        'mw_closeness': float(mw_close),
        'tpsa_closeness': float(tpsa_close),
        'ring_closeness': float(ring_close),
        'hetero_closeness': float(hetero_close),
        'teacher_match_score': float(score),
    }
    return float(score), metrics


def _v7_reference_programs(ranked_trials, guided_seed_program, topk):
    refs = []
    seen = set()
    for trial in ranked_trials or []:
        name = str(trial.get('name', ''))
        if not name or name in seen:
            continue
        refs.append(dict(trial))
        seen.add(name)
        if len(refs) >= int(topk):
            break
    if not refs:
        refs.append(dict(guided_seed_program))
    return refs


def build_v7_teacher_pool(args, pair_summary, chem_balance, control_entries, candidate_ranking, gen_mols,
                          ranked_trials, guided_seed_program, dock_ctx, logger=None):
    if not bool(getattr(args, 'enable_v7_teacher_pool', False)):
        return [], {'calls': [], 'parents': [], 'teacher_records': [], 'memory_hits': []}
    topk = max(1, int(getattr(args, 'v7_teacher_parent_topk', 4)))
    refs = _v7_reference_programs(ranked_trials, guided_seed_program, topk=max(1, topk))
    teacher_parents = []
    for idx, entry in enumerate(list(control_entries or [])[:max(0, min(3, topk - 1))]):
        mol = entry.get('mol')
        if mol is None:
            continue
        meta = dict(entry.get('meta', {}))
        summary = _molecule_summary_for_teacher(mol, chem_balance)
        teacher_parents.append({
            'name': f'control_teacher_parent_{idx}',
            'source': 'control_pool_baseline',
            'mol': mol,
            'meta': meta,
            'summary': summary,
            'reference_program': dict(refs[min(idx, len(refs) - 1)]),
            'weak_target': _weak_target_from_meta(meta),
            'failure_tags': _failure_tags_from_meta(meta),
            'parent_cheap_dock_pos': float(meta.get('score_only_combined', 0.0)) + float(meta.get('minimize_combined', 0.0)),
            'parent_full_dock_pos': float(meta.get('dock_combined', 0.0)),
        })
    main_parent = None
    for idx, meta in list(candidate_ranking or []):
        mol = gen_mols[int(idx)] if int(idx) < len(gen_mols) else None
        if mol is None:
            continue
        main_parent = (int(idx), dict(meta), mol)
        break
    if main_parent is not None and len(teacher_parents) < topk:
        idx, meta, mol = main_parent
        dock_metrics = score_noise_program_docking_proxy(
            dock_ctx,
            gen_mols,
            ranked_items=[(int(idx), meta)],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize', 'dock'),
            vina_seed=int(args.vina_seed),
        )
        merged_meta = dict(meta)
        merged_meta.update(dock_metrics)
        summary = _molecule_summary_for_teacher(mol, chem_balance)
        teacher_parents.append({
            'name': f'main_teacher_parent_{idx}',
            'source': 'pool_a_main',
            'mol': mol,
            'meta': merged_meta,
            'summary': summary,
            'reference_program': dict(refs[0]),
            'weak_target': _weak_target_from_meta(merged_meta),
            'failure_tags': _failure_tags_from_meta(merged_meta),
            'parent_cheap_dock_pos': float(merged_meta.get('score_only_combined', 0.0)) + float(merged_meta.get('minimize_combined', 0.0)),
            'parent_full_dock_pos': float(merged_meta.get('dock_combined', 0.0)),
        })

    calls = []
    memory_hits_all = []
    teacher_records = []
    parent_records = []
    memory_path = str(getattr(args, 'v6_edit_memory_path', '') or '')
    for parent_idx, parent in enumerate(teacher_parents[:topk]):
        chem_fragile = (
            float(parent['summary'].get('qed', 1.0)) < float(getattr(args, 'v7_qed_floor', 0.47))
            or float(parent['summary'].get('sa', 1.0)) < float(getattr(args, 'v7_sa_floor', 0.56))
        )
        memory_hits = retrieve_edit_memory(
            pair_summary,
            weak_target=parent['weak_target'],
            chem_fragile=chem_fragile,
            topk=max(0, int(getattr(args, 'v6_edit_memory_topk', 4))),
            path_hint=memory_path,
        )
        memory_hits_all.extend(memory_hits)
        payload = build_teacher_edit_payload(
            pair_summary,
            {
                'name': parent['name'],
                'source': parent['source'],
                'smiles': parent['summary'].get('smiles'),
                'full_dock_combined': parent['parent_full_dock_pos'],
                'cheap_dock_combined': parent['parent_cheap_dock_pos'],
                'qed': parent['summary'].get('qed', 0.0),
                'sa': parent['summary'].get('sa', 0.0),
                'lipinski': parent['summary'].get('lipinski', 0),
                'atom_count': parent['summary'].get('atom_count', 0),
                'mw': parent['summary'].get('mw', 0.0),
                'tpsa': parent['summary'].get('tpsa', 0.0),
                'largest_ring': parent['summary'].get('largest_ring', 0),
                'hetero_ratio': parent['summary'].get('hetero_ratio', 0.0),
                'weak_target': parent['weak_target'],
                'failure_tags': parent['failure_tags'],
            },
            memory_hits=memory_hits,
        )
        raw, parsed, error = call_teacher_edit(
            payload,
            logger=logger,
            model=getattr(args, 'llm_model', None),
            timeout=int(getattr(args, 'llm_timeout', 180)),
            max_retries=int(getattr(args, 'llm_retries', 2)),
            retry_backoff=float(getattr(args, 'llm_retry_backoff', 2.0)),
        )
        calls.append({'parent_name': parent['name'], 'payload': payload, 'raw': raw, 'parsed': parsed, 'error': error})
        parent_records.append({
            'teacher_parent_name': parent['name'],
            'source': parent['source'],
            'reference_program_name': str(parent['reference_program'].get('name', '')),
            'weak_target': parent['weak_target'],
            'failure_tags': list(parent['failure_tags']),
            'memory_hits': memory_hits,
        })
        parent_fp = parent['summary'].get('fingerprint')
        parent_mol = parent['mol']
        for proposal_idx, proposal in enumerate(list(parsed.get('proposals', []))[:2]):
            smiles = str(proposal.get('teacher_smiles', '')).strip()
            teacher_mol = Chem.MolFromSmiles(smiles) if smiles else None
            if teacher_mol is None:
                continue
            teacher_summary = _molecule_summary_for_teacher(teacher_mol, chem_balance)
            teacher_fp = teacher_summary.get('fingerprint')
            tanimoto = float(DataStructs.TanimotoSimilarity(parent_fp, teacher_fp)) if parent_fp is not None and teacher_fp is not None else 0.0
            atom_delta = abs(int(teacher_summary.get('atom_count', 0)) - int(parent['summary'].get('atom_count', 0)))
            if tanimoto < 0.35 or atom_delta > 6:
                continue
            if float(teacher_summary.get('qed', 0.0)) < float(parent['summary'].get('qed', 0.0)) - 0.06:
                continue
            if float(teacher_summary.get('sa', 0.0)) < float(parent['summary'].get('sa', 0.0)) - 0.06:
                continue
            teacher_records.append({
                'teacher_id': f"teacher_{parent_idx}_{proposal_idx}",
                'teacher_parent_name': parent['name'],
                'teacher_parent_source': parent['source'],
                'reference_program_name': str(parent['reference_program'].get('name', '')),
                'reference_program': dict(parent['reference_program']),
                'teacher_smiles': smiles,
                'teacher_mol': teacher_mol,
                'teacher_summary': teacher_summary,
                'parent_summary': parent['summary'],
                'parent_meta': dict(parent['meta']),
                'weak_target': parent['weak_target'],
                'target_intent': str(proposal.get('target_intent', 'balanced')),
                'scaffold_guard': str(proposal.get('scaffold_guard', 'preserve_scaffold')),
                'chem_guard': str(proposal.get('chem_guard', 'preserve_chem_safe')),
                'notes': str(proposal.get('notes', '')),
                'teacher_parent_full_dock_pos': float(parent['parent_full_dock_pos']),
                'teacher_parent_cheap_dock_pos': float(parent['parent_cheap_dock_pos']),
                'teacher_parent_qed': float(parent['summary'].get('qed', 0.0)),
                'teacher_parent_sa': float(parent['summary'].get('sa', 0.0)),
                'teacher_parent_lipinski': int(parent['summary'].get('lipinski', 0)),
                'teacher_parent_tanimoto': float(tanimoto),
            })
    if logger is not None:
        logger.info('[SMAN8 v7] teacher parents=%d teachers=%d memory_hits=%d', len(teacher_parents), len(teacher_records), len(memory_hits_all))
    return teacher_records, {'calls': calls, 'parents': parent_records, 'teacher_records': teacher_records, 'memory_hits': memory_hits_all}


def _v7_operator_library_for_teacher(teacher_record):
    parent_summary = dict(teacher_record.get('parent_summary', {}))
    teacher_summary = dict(teacher_record.get('teacher_summary', {}))
    weak_target = str(teacher_record.get('weak_target', 'target_b'))
    target_intent = str(teacher_record.get('target_intent', 'balanced'))
    directives = []
    if weak_target == 'target_b':
        directives.extend(['increase_conflict_mid', 'increase_conflict_late', 'increase_start_t'])
    else:
        directives.extend(['increase_anchor_early', 'increase_prior_blend', 'increase_conflict_mid'])
    if float(teacher_summary.get('mw', 0.0)) > float(parent_summary.get('mw', 0.0)) + 10.0:
        directives.append('increase_prior_blend')
    elif float(teacher_summary.get('mw', 0.0)) < float(parent_summary.get('mw', 0.0)) - 10.0:
        directives.extend(['decrease_prior_blend', 'decrease_global_scale'])
    if float(teacher_summary.get('tpsa', 0.0)) > float(parent_summary.get('tpsa', 0.0)) + 4.0:
        directives.append('increase_anchor_early')
    if target_intent == 'chem_repair':
        directives.insert(0, 'preserve_chem_safe')
    elif target_intent == 'balanced':
        directives.append('rebalance_after_dock')
    unique = []
    for item in directives + ['preserve_chem_safe', 'decrease_late_noise', 'rebalance_after_dock']:
        if item not in unique:
            unique.append(item)
    return unique


def build_v7_teacher_exploit_programs(args, teacher_records, global_bounds, logger=None):
    if not bool(getattr(args, 'enable_v7_teacher_pool', False)):
        return [], []
    per_parent = max(1, int(getattr(args, 'v7_teacher_children_per_parent', 6)))
    accepted = []
    all_records = []
    seen = set()
    for teacher_idx, teacher_record in enumerate(list(teacher_records or [])):
        reference_program = dict(teacher_record.get('reference_program', {}))
        directives = _v7_operator_library_for_teacher(teacher_record)
        repair_default = 'preserve_chem_safe' if str(teacher_record.get('chem_guard', '')) == 'preserve_chem_safe' else 'rebalance_after_dock'
        for child_idx, directive in enumerate(directives[:per_parent]):
            magnitude = 'small' if child_idx % 2 == 0 else 'medium'
            child_program = apply_edit_directive(reference_program, directive, magnitude, global_bounds, weak_target=str(teacher_record.get('weak_target', 'target_b')))
            if child_idx >= max(1, per_parent // 2):
                child_program = apply_edit_directive(child_program, repair_default, 'small', global_bounds, weak_target=str(teacher_record.get('weak_target', 'target_b')))
            child_program['name'] = f"v7_teacher_{teacher_idx}_{child_idx}_{magnitude}"
            child_program['stage'] = 'v7_teacher_exploit'
            accepted_flag, reasons = filter_final_local_edit_program(reference_program, child_program)
            record = {
                'teacher_id': teacher_record.get('teacher_id'),
                'teacher_parent_name': teacher_record.get('teacher_parent_name'),
                'reference_program_name': teacher_record.get('reference_program_name'),
                'directive': directive,
                'repair_directive': repair_default if child_idx >= max(1, per_parent // 2) else '',
                'magnitude': magnitude,
                'accepted': bool(accepted_flag),
                'reasons': list(reasons),
                'origin_label': 'pool_b_teacher_exploit',
                'target_intent': teacher_record.get('target_intent'),
            }
            if not accepted_flag:
                all_records.append(record)
                continue
            signature = json.dumps({key: child_program.get(key) for key in sorted(child_program.keys()) if key in PROGRAM_FIELD_NAMES}, sort_keys=True)
            if signature in seen:
                record['accepted'] = False
                record['reasons'] = ['duplicate_program']
                all_records.append(record)
                continue
            seen.add(signature)
            record['program_name'] = child_program['name']
            all_records.append(record)
            accepted.append({
                'program': child_program,
                'teacher_id': teacher_record.get('teacher_id'),
                'teacher_parent_name': teacher_record.get('teacher_parent_name'),
                'reference_program_name': teacher_record.get('reference_program_name'),
                'directive': directive,
                'repair_directive': record['repair_directive'],
                'magnitude': magnitude,
                'teacher_record': teacher_record,
            })
    if logger is not None:
        logger.info('[SMAN8 v7] teacher exploit accepted=%d total_records=%d', len(accepted), len(all_records))
    return accepted, all_records


def gate_v7_teacher_candidates(args, dock_ctx, chem_balance, exploit_mols, exploit_candidate_ranking, exploit_records, logger=None):
    if not bool(getattr(args, 'enable_v7_teacher_pool', False)):
        return list(exploit_candidate_ranking), [], [], []
    record_by_idx = {int(record['proposal_index']): record for record in exploit_records if 'proposal_index' in record}
    updated = []
    teacher_match_metrics = []
    teacher_margin_metrics = []
    gate_metrics = []
    cheap_survivors = []
    for idx, meta in list(exploit_candidate_ranking or []):
        idx = int(idx)
        mol = exploit_mols[idx] if idx < len(exploit_mols) else None
        record = record_by_idx.get(idx)
        enriched = dict(meta)
        if record is None or mol is None:
            updated.append((idx, enriched))
            continue
        teacher_record = dict(record.get('teacher_record', {}))
        match_score, match_meta = _teacher_match_score(
            dict(teacher_record.get('parent_summary', {})),
            dict(teacher_record.get('teacher_summary', {})),
            enriched,
            mol,
            chem_balance,
        )
        enriched.update(match_meta)
        cheap = score_noise_program_docking_proxy(
            dock_ctx,
            exploit_mols,
            ranked_items=[(idx, enriched)],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize'),
            vina_seed=int(args.vina_seed),
        )
        enriched.update(cheap)
        cheap_pos = float(cheap.get('score_only_combined', 0.0)) + float(cheap.get('minimize_combined', 0.0))
        parent_cheap = float(teacher_record.get('teacher_parent_cheap_dock_pos', 0.0))
        qed_floor = max(float(getattr(args, 'v7_qed_floor', 0.47)), float(teacher_record.get('teacher_parent_qed', 0.0)) - 0.01)
        sa_floor = max(float(getattr(args, 'v7_sa_floor', 0.56)), float(teacher_record.get('teacher_parent_sa', 0.0)))
        cheap_pass = (
            cheap_pos >= parent_cheap
            and float(enriched.get('qed', 0.0)) >= qed_floor
            and float(enriched.get('sa', 0.0)) >= sa_floor
        )
        record['teacher_match_score'] = float(match_score)
        record['cheap_gate_pass'] = bool(cheap_pass)
        teacher_match_metrics.append({
            'proposal_index': idx,
            'teacher_id': teacher_record.get('teacher_id'),
            **match_meta,
        })
        gate_metrics.append({
            'proposal_index': idx,
            'teacher_id': teacher_record.get('teacher_id'),
            'cheap_gate_pass': bool(cheap_pass),
            'cheap_pos': float(cheap_pos),
            'parent_cheap_pos': float(parent_cheap),
            'qed': float(enriched.get('qed', 0.0)),
            'sa': float(enriched.get('sa', 0.0)),
            'qed_floor': float(qed_floor),
            'sa_floor': float(sa_floor),
            'origin_label': 'pool_b_teacher_exploit',
        })
        if cheap_pass:
            cheap_survivors.append((idx, enriched, record))
        else:
            enriched['teacher_full_dock_margin'] = float('-inf')
            updated.append((idx, enriched))
    cheap_survivors.sort(key=lambda item: float(item[1].get('teacher_match_score', 0.0)) + float(item[1].get('score_only_combined', 0.0)) + float(item[1].get('minimize_combined', 0.0)), reverse=True)
    full_topk = max(0, int(getattr(args, 'v7_teacher_full_dock_topk', 8)))
    full_set = {int(item[0]) for item in cheap_survivors[:full_topk]}
    accepted_indices = set()
    for idx, enriched, record in cheap_survivors:
        teacher_record = dict(record.get('teacher_record', {}))
        if int(idx) in full_set:
            full_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                exploit_mols,
                ranked_items=[(idx, enriched)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize', 'dock'),
                vina_seed=int(args.vina_seed),
            )
            enriched.update(full_metrics)
            full_margin = float(enriched.get('dock_combined', 0.0)) - float(teacher_record.get('teacher_parent_full_dock_pos', 0.0))
            qed_margin = float(enriched.get('qed', 0.0)) - float(teacher_record.get('teacher_parent_qed', 0.0))
            sa_margin = float(enriched.get('sa', 0.0)) - float(teacher_record.get('teacher_parent_sa', 0.0))
            full_pass = full_margin > 0.0
            enriched['teacher_full_dock_margin'] = float(full_margin)
            enriched['teacher_beat_margin'] = float(full_margin + 0.25 * qed_margin + 0.25 * sa_margin)
            teacher_margin_metrics.append({
                'proposal_index': idx,
                'teacher_id': teacher_record.get('teacher_id'),
                'cheap_dock_margin': float((float(enriched.get('score_only_combined', 0.0)) + float(enriched.get('minimize_combined', 0.0))) - float(teacher_record.get('teacher_parent_cheap_dock_pos', 0.0))),
                'full_dock_margin': float(full_margin),
                'qed_margin': float(qed_margin),
                'sa_margin': float(sa_margin),
                'accepted': bool(full_pass),
            })
            gate_metrics.append({
                'proposal_index': idx,
                'teacher_id': teacher_record.get('teacher_id'),
                'full_gate_pass': bool(full_pass),
                'full_dock_margin': float(full_margin),
                'origin_label': 'pool_b_teacher_exploit',
            })
            if full_pass:
                accepted_indices.add(int(idx))
        updated.append((idx, enriched))
    filtered = []
    for idx, meta in updated:
        record = record_by_idx.get(int(idx))
        if record is None:
            filtered.append((int(idx), dict(meta)))
            continue
        if int(idx) in accepted_indices:
            filtered.append((int(idx), dict(meta)))
    filtered.sort(key=lambda kv: float(kv[1].get('teacher_beat_margin', kv[1].get('teacher_match_score', kv[1].get('selection_score', 0.0)))), reverse=True)
    if logger is not None:
        logger.info('[SMAN8 v7] teacher gate exploit=%d cheap_pass=%d full_pass=%d', len(record_by_idx), len(cheap_survivors), len(accepted_indices))
    return filtered, teacher_match_metrics, teacher_margin_metrics, gate_metrics


def build_final_local_edit_programs(args, pair_summary, ranked_trials, guided_seed_program, global_bounds, logger):
    if not bool(getattr(args, 'enable_v4_final_local_edit', False)):
        return [], []
    ranked_trials = list(ranked_trials or [])
    if not ranked_trials:
        return [], []
    references = []
    references.append(dict(ranked_trials[0]))
    guided_ref = next((dict(item) for item in ranked_trials if 'guided_seed' in str(item.get('name', ''))), None)
    if guided_ref is None and guided_seed_program is not None:
        guided_ref = dict(guided_seed_program)
        guided_ref.setdefault('name', str(guided_seed_program.get('name', 'guided_seed')))
        guided_ref.setdefault('proxy_score', float(ranked_trials[0].get('proxy_score', 0.0)))
        guided_ref.setdefault('best_score', float(ranked_trials[0].get('best_score', 0.0)))
        guided_ref.setdefault('top_mean_score', float(ranked_trials[0].get('top_mean_score', 0.0)))
        guided_ref.setdefault('valid_ratio', 1.0)
        guided_ref.setdefault('mean_qed', float(ranked_trials[0].get('mean_qed', 0.0)))
        guided_ref.setdefault('mean_sa', float(ranked_trials[0].get('mean_sa', 0.0)))
        guided_ref.setdefault('mean_chem_balance', float(ranked_trials[0].get('mean_chem_balance', 0.0)))
        guided_ref.setdefault('mean_balance_gap', float(ranked_trials[0].get('mean_balance_gap', 0.0)))
        guided_ref.setdefault('mean_disagreement', float(ranked_trials[0].get('mean_disagreement', 0.0)))
    if guided_ref is not None and str(guided_ref.get('name')) != str(references[0].get('name')):
        references.append(guided_ref)
    references = references[:max(1, int(getattr(args, 'v4_final_local_edit_refs', 2)))]

    accepted = []
    local_records = []
    max_templates = max(1, int(getattr(args, 'v4_final_local_edit_templates', 2)))
    max_programs = max(1, int(getattr(args, 'v4_final_local_edit_pool_size', 8)))
    weak_target = 'target_b'
    if ranked_trials:
        top_trial = ranked_trials[0]
        weak_target = 'target_a' if float(top_trial.get('score_1', 0.0)) < float(top_trial.get('score_2', 0.0)) else 'target_b'
    seen_signatures = set()
    llm_calls = []

    for ref_idx, reference in enumerate(references):
        pseudo_ranked = [dict(reference)]
        for item in ranked_trials:
            if str(item.get('name', '')) != str(reference.get('name', '')):
                pseudo_ranked.append(dict(item))
        edit_payload = build_local_edit_payload(pair_summary, pseudo_ranked, guided_seed_program, topk=max(1, int(getattr(args, 'llm_local_edit_topk', 2))))
        raw, parsed, error = call_local_edit(
            edit_payload,
            logger=logger,
            model=getattr(args, 'llm_model', None),
            timeout=int(getattr(args, 'llm_timeout', 180)),
            max_retries=int(getattr(args, 'llm_retries', 2)),
            retry_backoff=float(getattr(args, 'llm_retry_backoff', 2.0)),
        )
        llm_calls.append({'reference_name': reference.get('name'), 'payload': edit_payload, 'raw': raw, 'parsed': parsed, 'error': error})
        directives = [item for item in parsed.get('directives', []) if isinstance(item, str)][:max_templates]
        for directive in directives:
            for magnitude in ('small', 'medium'):
                child_program = apply_edit_directive(
                    reference,
                    directive,
                    magnitude,
                    global_bounds,
                    weak_target=str(parsed.get('weak_target', weak_target)),
                )
                child_program['name'] = f"v4_localedit_{directive}_{magnitude}_{ref_idx}"
                child_program['stage'] = 'v4_final_local_edit'
                accepted_flag, reasons = filter_final_local_edit_program(reference, child_program)
                if not accepted_flag:
                    local_records.append({
                        'reference_program_name': reference.get('name'),
                        'directive': directive,
                        'magnitude': magnitude,
                        'accepted': False,
                        'reasons': list(reasons),
                    })
                    continue
                signature = tuple(
                    round(float(child_program.get(field, 0.0)), 5)
                    for field in [
                        'start_t', 'prior_blend', 'temporal_noise_scale', 'temporal_noise_mid',
                        'temporal_noise_late', 'temporal_noise_anchor_early',
                        'temporal_noise_conflict_mid', 'temporal_noise_conflict_late',
                    ]
                )
                if signature in seen_signatures:
                    local_records.append({
                        'reference_program_name': reference.get('name'),
                        'directive': directive,
                        'magnitude': magnitude,
                        'accepted': False,
                        'reasons': ['duplicate_program'],
                    })
                    continue
                seen_signatures.add(signature)
                accepted.append({
                    'program': child_program,
                    'reference_program_name': reference.get('name'),
                    'directive': directive,
                    'magnitude': magnitude,
                    'weak_target': str(parsed.get('weak_target', weak_target)),
                })
                local_records.append({
                    'reference_program_name': reference.get('name'),
                    'directive': directive,
                    'magnitude': magnitude,
                    'accepted': True,
                    'program_name': child_program.get('name'),
                })
                if len(accepted) >= max_programs:
                    break
            if len(accepted) >= max_programs:
                break
        if len(accepted) >= max_programs:
            break
    if logger is not None:
        logger.info(
            '[SMAN8 v4] final local edit refs=%d accepted=%d total_records=%d',
            len(references),
            len(accepted),
            len(local_records),
        )

    return accepted, {'calls': llm_calls, 'records': local_records}


def build_main_pool_elite_programs(ranked_trials, topk=3):
    ranked_trials = list(ranked_trials or [])
    selected = []
    records = []
    seen = set()
    for trial in ranked_trials:
        signature = str(trial.get('signature', trial.get('name', '')))
        if signature in seen:
            continue
        seen.add(signature)
        selected.append(dict(trial))
        records.append({
            'reference_program_name': str(trial.get('name', '')),
            'proxy_score': float(trial.get('proxy_score', 0.0)),
            'mean_qed': float(trial.get('mean_qed', 0.0)),
            'mean_sa': float(trial.get('mean_sa', 0.0)),
            'mean_balance_gap': float(trial.get('mean_balance_gap', 0.0)),
            'origin_label': 'pool_a_main_elite',
        })
        if len(selected) >= max(1, int(topk)):
            break
    return selected, records


def _v6_program_signature(program):
    return tuple(
        round(float(program.get(field, 0.0)), 5)
        for field in [
            'start_t', 'prior_blend', 'temporal_noise_scale', 'temporal_noise_mid',
            'temporal_noise_late', 'temporal_noise_anchor_early',
            'temporal_noise_conflict_mid', 'temporal_noise_conflict_late',
        ]
    )


def _apply_v6_directive_chain(reference_program, directives, magnitude, repair_directive, bounds, weak_target):
    child = dict(reference_program)
    for directive in directives:
        if directive:
            child = apply_edit_directive(child, directive, magnitude, bounds, weak_target=weak_target)
    if repair_directive:
        child = apply_edit_directive(child, repair_directive, 'small', bounds, weak_target=weak_target)
    return child


def build_v6_exploit_programs(args, pair_summary, ranked_trials, guided_seed_program, global_bounds, logger):
    if not bool(getattr(args, 'enable_v6_exploit_pool', False)):
        return [], {'calls': [], 'records': [], 'memory_hits': [], 'parents': []}
    ranked_trials = list(ranked_trials or [])
    if not ranked_trials:
        return [], {'calls': [], 'records': [], 'memory_hits': [], 'parents': []}
    parent_topk = max(1, int(getattr(args, 'v6_exploit_parent_topk', 3)))
    per_parent = max(1, int(getattr(args, 'v6_exploit_children_per_parent', 4)))
    references = []
    seen = set()
    for trial in ranked_trials:
        sig = str(trial.get('signature', trial.get('name', '')))
        if sig in seen:
            continue
        seen.add(sig)
        references.append(dict(trial))
        if len(references) >= parent_topk:
            break
    accepted = []
    calls = []
    records = []
    memory_hits_all = []
    parent_records = []
    seen_programs = set()
    memory_path = str(getattr(args, 'v6_edit_memory_path', '') or '')
    for ref_idx, reference in enumerate(references):
        weak_target = 'target_a' if float(reference.get('score_1', 0.0)) < float(reference.get('score_2', 0.0)) else 'target_b'
        chem_fragile = (
            float(reference.get('mean_qed', 1.0)) < float(getattr(args, 'v6_qed_floor', 0.44))
            or float(reference.get('mean_sa', 1.0)) < float(getattr(args, 'v6_sa_floor', 0.54))
            or float(reference.get('valid_ratio', 1.0)) < 0.55
        )
        memory_hits = retrieve_edit_memory(
            pair_summary,
            weak_target=weak_target,
            chem_fragile=chem_fragile,
            topk=max(0, int(getattr(args, 'v6_edit_memory_topk', 4))),
            path_hint=memory_path,
        )
        if memory_hits:
            memory_hits_all.extend(memory_hits)
        payload = build_exploit_edit_payload(
            pair_summary,
            ranked_trials,
            guided_seed_program,
            reference,
            memory_hits=memory_hits,
            topk=max(1, int(getattr(args, 'llm_local_edit_topk', 3))),
        )
        raw, parsed, error = call_exploit_edit(
            payload,
            logger=logger,
            model=getattr(args, 'llm_model', None),
            timeout=int(getattr(args, 'llm_timeout', 180)),
            max_retries=int(getattr(args, 'llm_retries', 2)),
            retry_backoff=float(getattr(args, 'llm_retry_backoff', 2.0)),
        )
        calls.append({'reference_name': reference.get('name'), 'payload': payload, 'raw': raw, 'parsed': parsed, 'error': error})
        parent_records.append({
            'reference_program_name': str(reference.get('name', '')),
            'weak_target': weak_target,
            'chem_fragile': bool(chem_fragile),
            'memory_hits': memory_hits,
            'parsed': dict(parsed),
        })
        base_directives = [str(parsed.get('primary_directive', '')), str(parsed.get('secondary_directive', ''))]
        base_directives = [item for item in base_directives if item]
        repair_directive = str(parsed.get('repair_directive', '') or '')
        templates = []
        primary = base_directives[0] if base_directives else 'rescue_weaker_target'
        secondary = base_directives[1] if len(base_directives) > 1 else primary
        templates.append(([primary], 'small', ''))
        templates.append(([primary], 'medium', ''))
        templates.append(([secondary], 'small', repair_directive))
        templates.append(([secondary], 'medium', repair_directive))
        for template_idx, (directives, magnitude, repair) in enumerate(templates[:per_parent]):
            child_program = _apply_v6_directive_chain(reference, directives, magnitude, repair, global_bounds, weak_target)
            child_program['name'] = f"v6_exploit_{ref_idx}_{template_idx}_{magnitude}"
            child_program['stage'] = 'v6_exploit'
            accepted_flag, reasons = filter_final_local_edit_program(reference, child_program)
            reference_code = encode_program_to_latent(reference, args, dim=max(10, int(args.latent_search_dim)))
            child_code = encode_program_to_latent(child_program, args, dim=max(10, int(args.latent_search_dim)))
            latent_l2 = float(np.linalg.norm(np.asarray(child_code, dtype=np.float64) - np.asarray(reference_code, dtype=np.float64)))
            record = {
                'reference_program_name': reference.get('name'),
                'directives': list(directives),
                'repair_directive': repair,
                'magnitude': magnitude,
                'target_intent': str(parsed.get('target_intent', 'balanced')),
                'risk_level': str(parsed.get('risk_level', 'low')),
                'weak_target': weak_target,
                'accepted': bool(accepted_flag),
                'reasons': list(reasons),
                'latent_l2': latent_l2,
                'origin_label': 'pool_b_exploit',
                'memory_hits': memory_hits,
                'reference_trial': {
                    'proxy_score': float(reference.get('proxy_score', 0.0)),
                    'score_only_proxy': float(reference.get('score_only_proxy', 0.0)),
                    'minimize_proxy': float(reference.get('minimize_proxy', 0.0)),
                    'dock_proxy': float(reference.get('dock_proxy', 0.0)),
                    'mean_qed': float(reference.get('mean_qed', 0.0)),
                    'mean_sa': float(reference.get('mean_sa', 0.0)),
                },
            }
            if not accepted_flag:
                records.append(record)
                continue
            signature = _v6_program_signature(child_program)
            if signature in seen_programs:
                record['accepted'] = False
                record['reasons'] = ['duplicate_program']
                records.append(record)
                continue
            seen_programs.add(signature)
            record['program_name'] = child_program.get('name')
            records.append(record)
            accepted.append({
                'program': child_program,
                'reference_program_name': reference.get('name'),
                'directives': list(directives),
                'repair_directive': repair,
                'target_intent': str(parsed.get('target_intent', 'balanced')),
                'risk_level': str(parsed.get('risk_level', 'low')),
                'weak_target': weak_target,
                'latent_l2': latent_l2,
                'memory_hits': memory_hits,
                'reference_trial': record['reference_trial'],
            })
    if logger is not None:
        logger.info('[SMAN8 v6] exploit refs=%d accepted=%d total_records=%d memory_hits=%d', len(references), len(accepted), len(records), len(memory_hits_all))
    return accepted, {'calls': calls, 'records': records, 'memory_hits': memory_hits_all, 'parents': parent_records}


def gate_v6_exploit_candidates(args, dock_ctx, gen_mols, candidate_ranking, exploit_records, logger=None):
    if not bool(getattr(args, 'enable_v6_exploit_pool', False)):
        return list(candidate_ranking), []
    exploit_records = list(exploit_records or [])
    if not exploit_records or not candidate_ranking:
        return list(candidate_ranking), []
    record_by_idx = {}
    for record in exploit_records:
        if 'proposal_index' in record:
            record_by_idx[int(record['proposal_index'])] = record
    rescored = []
    gate_records = []
    cheap_scored = []
    for idx, meta in candidate_ranking:
        idx = int(idx)
        enriched = dict(meta)
        record = record_by_idx.get(idx)
        if record is None:
            rescored.append((idx, enriched))
            continue
        mol = gen_mols[idx] if idx < len(gen_mols) else None
        if mol is None:
            record['gate_status'] = 'reconstruct_failed'
            rescored.append((idx, enriched))
            gate_records.append({'idx': idx, 'gate_status': 'reconstruct_failed'})
            continue
        cheap = score_noise_program_docking_proxy(
            dock_ctx,
            gen_mols,
            ranked_items=[(idx, enriched)],
            topk=1,
            exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
            probe_modes=('score_only', 'minimize'),
            vina_seed=int(args.vina_seed),
        )
        ref_trial = dict(record.get('reference_trial', {}))
        cheap_gate_score = (
            float(getattr(args, 'v6_stage1_score_weight', 0.30)) * float(cheap.get('score_only_proxy', 0.0))
            + float(getattr(args, 'v6_stage1_min_weight', 0.30)) * float(cheap.get('minimize_proxy', 0.0))
            + float(getattr(args, 'v6_stage1_chem_weight', 0.20)) * float(enriched.get('chem_balance_score', 0.0))
        )
        ref_cheap = 0.5 * float(ref_trial.get('score_only_proxy', 0.0)) + 0.5 * float(ref_trial.get('minimize_proxy', 0.0))
        bonus = float(getattr(args, 'v6_edit_success_bonus', 0.18)) if cheap_gate_score > ref_cheap + float(getattr(args, 'v6_edit_success_margin', 0.08)) else 0.0
        enriched.update(cheap)
        enriched['cheap_gate_score'] = float(cheap_gate_score)
        enriched['edit_success_bonus'] = float(bonus)
        record['cheap_gate_score'] = float(cheap_gate_score)
        record['edit_success_bonus'] = float(bonus)
        cheap_scored.append((idx, enriched, record))
    cheap_scored.sort(key=lambda item: float(item[1].get('cheap_gate_score', -1e9)), reverse=True)
    full_topk = max(0, int(getattr(args, 'v6_exploit_full_dock_topk', 6)))
    full_idxs = {int(item[0]) for item in cheap_scored[:full_topk]}
    enriched_map = {int(idx): dict(meta) for idx, meta in rescored}
    for idx, enriched, record in cheap_scored:
        if int(idx) in full_idxs:
            full_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                gen_mols,
                ranked_items=[(int(idx), enriched)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize', 'dock'),
                vina_seed=int(args.vina_seed),
            )
            enriched.update(full_metrics)
            record['gate_status'] = 'full_dock'
        else:
            record['gate_status'] = 'cheap_only'
        gate_records.append({
            'idx': int(idx),
            'origin': 'pool_b_exploit',
            'gate_status': record['gate_status'],
            'cheap_gate_score': float(record.get('cheap_gate_score', 0.0)),
            'edit_success_bonus': float(record.get('edit_success_bonus', 0.0)),
            'reference_program_name': record.get('reference_program_name'),
        })
        enriched_map[int(idx)] = dict(enriched)
    updated = []
    for idx, meta in candidate_ranking:
        updated.append((int(idx), dict(enriched_map.get(int(idx), meta))))
    if logger is not None:
        full_count = sum(1 for item in gate_records if item.get('gate_status') == 'full_dock')
        logger.info('[SMAN8 v6] exploit gate candidates=%d full_dock=%d', len(gate_records), full_count)
    return updated, gate_records


def build_v6_edit_memory_records(args, pair_summary, exploit_records, candidate_ranking, selected_indices):
    if not bool(getattr(args, 'enable_v6_exploit_pool', False)):
        return []
    meta_map = {int(idx): dict(meta) for idx, meta in candidate_ranking}
    selected = {int(idx) for idx in selected_indices}
    reference_profile = dict(pair_summary.get('reference_profile', {}))
    query_profile = str(reference_profile.get('profile', 'balanced'))
    atom_bin = int(max(0, int(pair_summary.get('target_atom_count', 0)) // 4))
    records = []
    for record in exploit_records:
        proposal_index = record.get('proposal_index')
        if proposal_index is None:
            continue
        meta = meta_map.get(int(proposal_index))
        if meta is None:
            continue
        ref_trial = dict(record.get('reference_trial', {}))
        full_dock_delta = float(meta.get('dock_proxy', 0.0)) - float(ref_trial.get('dock_proxy', 0.0))
        score_only_delta = float(meta.get('score_only_proxy', 0.0)) - float(ref_trial.get('score_only_proxy', 0.0))
        records.append({
            'schema_name': 'sman8_edit_memory_v1',
            'profile': query_profile,
            'weak_target': str(record.get('weak_target', 'target_b')),
            'atom_bin': atom_bin,
            'chem_fragile': bool(float(ref_trial.get('mean_qed', 1.0)) < float(getattr(args, 'v6_qed_floor', 0.44)) or float(ref_trial.get('mean_sa', 1.0)) < float(getattr(args, 'v6_sa_floor', 0.54))),
            'reference_program_name': str(record.get('reference_program_name', '')),
            'directives': list(record.get('directives', [])),
            'repair_directive': str(record.get('repair_directive', '')),
            'target_intent': str(record.get('target_intent', 'balanced')),
            'risk_level': str(record.get('risk_level', 'low')),
            'chem_delta': float(0.5 * (float(meta.get('qed', 0.0)) - float(ref_trial.get('mean_qed', 0.0))) + 0.5 * (float(meta.get('sa', 0.0)) - float(ref_trial.get('mean_sa', 0.0)))),
            'score_only_delta': float(score_only_delta),
            'full_dock_delta': float(full_dock_delta),
            'final_top3': bool(int(proposal_index) in selected),
        })
    return records


def evaluate_subset_for_globals(candidate_ranking, gen_mols, subset_globals, args):
    if not candidate_ranking:
        return None
    pool_size = max(int(args.final_subset_pool_size), len(candidate_ranking))
    pool_entries = list(candidate_ranking[:max(1, min(pool_size, len(candidate_ranking)))])
    global_to_local = {int(global_idx): local_idx for local_idx, (global_idx, _) in enumerate(pool_entries)}
    locals_subset = [global_to_local[int(idx)] for idx in subset_globals if int(idx) in global_to_local]
    if not locals_subset:
        return None
    fp_cache = {
        local_idx: _subset_fingerprint(gen_mols[global_idx])
        for local_idx, (global_idx, _) in enumerate(pool_entries)
    }
    metrics = evaluate_budgeted_subset(pool_entries, tuple(sorted(locals_subset)), fp_cache, args)
    metrics = dict(metrics)
    metrics['subset_globals'] = [int(idx) for idx in subset_globals]
    metrics['subset_locals'] = [int(idx) for idx in locals_subset]
    return metrics


def build_union_pool(current_candidate_ranking, current_mols, current_reconstruction_records, control_entries, proposal_origin_labels):
    union_mols = list(current_mols)
    union_origin_labels = list(proposal_origin_labels or [])
    while len(union_origin_labels) < len(union_mols):
        union_origin_labels.append('pool_a_main')
    union_reconstruction_records = list(current_reconstruction_records or [])
    current_ranking = []
    for idx, meta in current_candidate_ranking:
        enriched = dict(meta)
        origin = union_origin_labels[int(idx)] if int(idx) < len(union_origin_labels) else 'pool_a_main'
        enriched.setdefault('origin_label', origin)
        current_ranking.append((int(idx), enriched))
    next_index = len(union_mols)
    control_subset_globals = []
    control_items = []
    for entry in control_entries:
        union_idx = int(next_index)
        next_index += 1
        union_mols.append(entry['mol'])
        union_origin_labels.append('control_pool_baseline')
        union_reconstruction_records.append(dict(entry.get('record', {}), proposal_index=union_idx))
        enriched_meta = dict(entry['meta'])
        enriched_meta['origin_label'] = 'control_pool_baseline'
        control_items.append((union_idx, enriched_meta))
        control_subset_globals.append(union_idx)
    union_candidate_ranking = list(current_ranking) + list(control_items)
    union_candidate_ranking.sort(key=lambda kv: float(kv[1].get('selection_score', 0.0)), reverse=True)
    return union_mols, union_candidate_ranking, union_origin_labels, union_reconstruction_records, control_subset_globals


def build_stage1_union_ranking(union_candidate_ranking, args, chem_balance=None):
    stage1 = []
    chem_weight = float((chem_balance or {}).get('rerank_weight', 0.15))
    use_v8 = bool(getattr(args, 'enable_v8_molecule_exploit', False))
    use_v7 = bool(getattr(args, 'enable_v7_teacher_pool', False)) and not use_v8
    use_v6 = bool(getattr(args, 'enable_v6_exploit_pool', False)) and not use_v7
    if use_v8 or use_v7:
        sel_weight = 0.20
        score_weight = 0.30
        min_weight = 0.30
        chem_stage_weight = 0.20
    else:
        sel_weight = float(getattr(args, 'v6_stage1_selection_weight', 0.20)) if use_v6 else 0.45
        score_weight = float(getattr(args, 'v6_stage1_score_weight', 0.30)) if use_v6 else 0.20
        min_weight = float(getattr(args, 'v6_stage1_min_weight', 0.30)) if use_v6 else 0.20
        chem_stage_weight = float(getattr(args, 'v6_stage1_chem_weight', 0.20)) if use_v6 else 0.15
    for idx, meta in union_candidate_ranking:
        enriched = dict(meta)
        stage1_score = (
            sel_weight * float(meta.get('selection_score', 0.0))
            + score_weight * float(meta.get('score_only_proxy', 0.0))
            + min_weight * float(meta.get('minimize_proxy', 0.0))
            + chem_stage_weight * chem_weight * float(meta.get('chem_balance_score', 0.0))
            + float(meta.get('edit_success_bonus', 0.0))
            + (0.15 * float(meta.get('exploit_margin_bonus', 0.0)) if use_v8 else 0.0)
            + (0.12 * float(meta.get('teacher_beat_margin', 0.0)) if use_v7 else 0.0)
        )
        enriched['stage1_score'] = float(stage1_score)
        stage1.append((int(idx), enriched))
    stage1.sort(key=lambda kv: float(kv[1].get('stage1_score', kv[1].get('selection_score', 0.0))), reverse=True)
    return stage1


def rerank_union_candidates_with_control(args, dock_ctx, union_mols, union_candidate_ranking, union_origin_labels,
                                         chem_balance=None):
    if not union_candidate_ranking:
        return union_candidate_ranking, []
    use_v8 = bool(getattr(args, 'enable_v8_molecule_exploit', False))
    use_v7 = bool(getattr(args, 'enable_v7_teacher_pool', False)) and not use_v8
    use_v6 = bool(getattr(args, 'enable_v6_exploit_pool', False)) and not use_v7
    topk_score = (
        max(0, int(getattr(args, 'v8_cheap_gate_topk', 6))) if use_v8 else
        (max(0, int(getattr(args, 'v7_teacher_full_dock_topk', 8))) if use_v7 else
         (max(0, int(getattr(args, 'v6_union_stage1_topk', 10))) if use_v6 else max(0, int(getattr(args, 'v4_union_dock_score_topk', 8)))))
    )
    topk_full = (
        max(0, int(getattr(args, 'v8_full_dock_topk', 6))) if use_v8 else
        (max(0, int(getattr(args, 'v6_union_stage2_topk', 10))) if use_v7 or use_v6 else max(0, int(getattr(args, 'v4_union_dock_full_topk', 4))))
    )
    probe_score = tuple(mode.strip() for mode in str(getattr(args, 'v4_union_score_probe_modes', 'score_only,minimize')).split(',') if mode.strip())
    probe_full = tuple(mode.strip() for mode in str(getattr(args, 'v4_union_full_probe_modes', 'score_only,minimize,dock')).split(',') if mode.strip())

    selected_for_score = {int(idx) for idx, _ in union_candidate_ranking[:max(1, min(topk_score, len(union_candidate_ranking)))]}
    selected_for_full = {int(idx) for idx, _ in union_candidate_ranking[:max(1, min(topk_full, len(union_candidate_ranking)))]}
    rescored = []
    dock_records = []
    for idx, meta in union_candidate_ranking:
        enriched = dict(meta)
        origin = union_origin_labels[int(idx)] if int(idx) < len(union_origin_labels) else 'pool_a_main'
        dock_metrics = {
            'score_only_proxy': float(meta.get('score_only_proxy', 0.0)),
            'score_only_1': meta.get('score_only_1'),
            'score_only_2': meta.get('score_only_2'),
            'score_only_combined': float(meta.get('score_only_combined', 0.0)),
            'score_only_bottleneck': float(meta.get('score_only_bottleneck', 0.0)),
            'score_only_gap': float(meta.get('score_only_gap', 0.0)),
            'minimize_proxy': float(meta.get('minimize_proxy', 0.0)),
            'minimize_1': meta.get('minimize_1'),
            'minimize_2': meta.get('minimize_2'),
            'minimize_combined': float(meta.get('minimize_combined', 0.0)),
            'minimize_bottleneck': float(meta.get('minimize_bottleneck', 0.0)),
            'minimize_gap': float(meta.get('minimize_gap', 0.0)),
            'dock_proxy': float(meta.get('dock_proxy', 0.0)),
            'dock_1': meta.get('dock_1'),
            'dock_2': meta.get('dock_2'),
            'dock_combined': float(meta.get('dock_combined', 0.0)),
            'dock_bottleneck': float(meta.get('dock_bottleneck', 0.0)),
            'dock_gap': float(meta.get('dock_gap', 0.0)),
            'probe_idx': None,
            'source': origin,
        }
        if origin != 'control_pool_baseline' and union_mols[int(idx)] is not None:
            modes = []
            if int(idx) in selected_for_score:
                modes.extend([mode for mode in probe_score if mode not in modes])
            if int(idx) in selected_for_full:
                modes.extend([mode for mode in probe_full if mode not in modes])
            if modes:
                dock_metrics = score_noise_program_docking_proxy(
                    dock_ctx,
                    union_mols,
                    ranked_items=[(int(idx), meta)],
                    topk=1,
                    exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                    probe_modes=tuple(modes),
                    vina_seed=int(args.vina_seed),
                )
                dock_metrics['source'] = 'redocked_union_candidate'
        selection_base = 0.20 if use_v8 or use_v7 else (float(getattr(args, 'v6_union_selection_base_weight', 0.20)) if use_v6 else 1.0)
        rerank_score = selection_base * float(meta.get('selection_score', 0.0))
        rerank_score += float(getattr(args, 'v4_union_score_weight', 0.20)) * float(dock_metrics.get('score_only_proxy', 0.0))
        rerank_score += float(getattr(args, 'v4_union_min_weight', 0.35)) * float(dock_metrics.get('minimize_proxy', 0.0))
        rerank_score += float(getattr(args, 'v4_union_dock_weight', 0.55)) * float(dock_metrics.get('dock_proxy', 0.0))
        rerank_score -= float(getattr(args, 'v4_union_gap_penalty_weight', 0.0)) * (
            float(dock_metrics.get('score_only_gap', 0.0))
            + 0.5 * float(dock_metrics.get('minimize_gap', 0.0))
            + 0.5 * float(dock_metrics.get('dock_gap', 0.0))
        )
        rerank_score += float((chem_balance or {}).get('rerank_weight', 0.0)) * float(meta.get('chem_balance_score', 0.0))
        if use_v8:
            rerank_score += 0.20 * float(meta.get('exploit_margin_bonus', 0.0))
        if use_v7:
            rerank_score += 0.20 * float(meta.get('teacher_beat_margin', 0.0))
        enriched.update(dock_metrics)
        enriched['rerank_score'] = float(rerank_score)
        rescored.append((int(idx), enriched))
        dock_records.append({'idx': int(idx), 'origin': origin, 'dock_metrics': dict(dock_metrics), 'rerank_score': float(rerank_score)})
    rescored.sort(key=lambda kv: float(kv[1].get('rerank_score', kv[1].get('selection_score', 0.0))), reverse=True)
    return rescored, dock_records


def _dock_first_member_components(meta):
    dock_1 = meta.get('dock_1')
    dock_2 = meta.get('dock_2')
    min_1 = meta.get('minimize_1')
    min_2 = meta.get('minimize_2')
    score_1 = meta.get('score_only_1')
    score_2 = meta.get('score_only_2')

    dock_combined = None if dock_1 is None or dock_2 is None else -(float(dock_1) + float(dock_2))
    dock_bottleneck = None if dock_1 is None or dock_2 is None else -max(float(dock_1), float(dock_2))
    minimize_combined = None if min_1 is None or min_2 is None else -(float(min_1) + float(min_2))
    score_only_combined = None if score_1 is None or score_2 is None else -(float(score_1) + float(score_2))
    dock_gap = None if dock_1 is None or dock_2 is None else abs(float(dock_1) - float(dock_2))
    chem = (
        0.72 * float(meta.get('qed', 0.0))
        + 0.68 * float(meta.get('sa', 0.0))
    )
    return {
        'dock_combined_pos': dock_combined,
        'dock_bottleneck_pos': dock_bottleneck,
        'minimize_combined_pos': minimize_combined,
        'score_only_combined_pos': score_only_combined,
        'dock_gap': dock_gap,
        'chem': chem,
    }


def _dock_first_member_score(meta, args):
    comps = _dock_first_member_components(meta)
    if comps['dock_combined_pos'] is None or comps['dock_bottleneck_pos'] is None:
        return float('-inf'), comps
    use_v8 = bool(getattr(args, 'enable_v8_molecule_exploit', False))
    use_v7 = bool(getattr(args, 'enable_v7_teacher_pool', False)) and not use_v8
    use_v6 = bool(getattr(args, 'enable_v6_exploit_pool', False)) and not use_v7
    if use_v8:
        qed = float(meta.get('qed', 0.0))
        sa = float(meta.get('sa', 0.0))
        qed_floor = float(getattr(args, 'v8_qed_floor', 0.47))
        sa_floor = float(getattr(args, 'v8_sa_floor', 0.56))
        if qed < qed_floor or sa < sa_floor:
            comps['exploit_margin_bonus'] = float(meta.get('exploit_margin_bonus', 0.0))
            return float('-inf'), comps
        score = (
            1.00 * float(comps['dock_combined_pos'])
            + 0.60 * float(comps['dock_bottleneck_pos'])
            + 0.20 * float(comps['minimize_combined_pos'] or 0.0)
            + 0.10 * float(comps['chem'])
            + 0.15 * float(meta.get('exploit_margin_bonus', 0.0))
            - 0.08 * float(comps['dock_gap'] or 0.0)
        )
        comps['exploit_margin_bonus'] = float(meta.get('exploit_margin_bonus', 0.0))
        return float(score), comps
    if use_v7:
        qed = float(meta.get('qed', 0.0))
        sa = float(meta.get('sa', 0.0))
        qed_floor = float(getattr(args, 'v7_qed_floor', 0.47))
        sa_floor = float(getattr(args, 'v7_sa_floor', 0.56))
        if qed < qed_floor or sa < sa_floor:
            comps['teacher_margin'] = float(meta.get('teacher_beat_margin', 0.0))
            return float('-inf'), comps
        score = (
            1.00 * float(comps['dock_combined_pos'])
            + 0.60 * float(comps['dock_bottleneck_pos'])
            + 0.35 * float(meta.get('teacher_beat_margin', 0.0))
            + 0.20 * float(comps['minimize_combined_pos'] or 0.0)
            + 0.10 * float(comps['chem'])
            - 0.08 * float(comps['dock_gap'] or 0.0)
        )
        comps['teacher_margin'] = float(meta.get('teacher_beat_margin', 0.0))
        return float(score), comps
    score = (
        float(getattr(args, 'v5_full_dock_mean_weight', 1.00)) * float(comps['dock_combined_pos'])
        + float(getattr(args, 'v5_full_dock_bottleneck_weight', 0.60)) * float(comps['dock_bottleneck_pos'])
        + float(getattr(args, 'v5_minimize_mean_weight', 0.20)) * float(comps['minimize_combined_pos'] or 0.0)
        + float(getattr(args, 'v5_score_only_mean_weight', 0.05)) * float(comps['score_only_combined_pos'] or 0.0)
        + float(getattr(args, 'v5_chem_weight', 0.08)) * float(comps['chem'])
        - float(getattr(args, 'v5_balance_gap_penalty', 0.06)) * float(comps['dock_gap'] or 0.0)
    )
    if use_v6:
        qed = float(meta.get('qed', 0.0))
        sa = float(meta.get('sa', 0.0))
        qed_floor = float(getattr(args, 'v6_qed_floor', 0.44))
        sa_floor = float(getattr(args, 'v6_sa_floor', 0.54))
        floor_gap = max(0.0, qed_floor - qed) + max(0.0, sa_floor - sa)
        score -= float(getattr(args, 'v6_floor_penalty_weight', 2.5)) * float(floor_gap)
        score += float(meta.get('edit_success_bonus', 0.0))
    return float(score), comps


def evaluate_dock_first_subset_for_globals(candidate_ranking, gen_mols, subset_globals, args):
    if not candidate_ranking or not subset_globals:
        return None
    meta_map = {int(idx): dict(meta) for idx, meta in candidate_ranking}
    selected = []
    member_breakdown = []
    for idx in subset_globals:
        meta = meta_map.get(int(idx))
        if meta is None:
            continue
        member_score, comps = _dock_first_member_score(meta, args)
        if not math.isfinite(member_score):
            continue
        selected.append((int(idx), meta, member_score, comps))
        member_breakdown.append({
            'idx': int(idx),
            'dock_first_member_score': float(member_score),
            **{key: (None if value is None else float(value)) for key, value in comps.items()},
        })
    if not selected:
        return None
    fp_items = [_subset_fingerprint(gen_mols[int(idx)]) for idx, _, _, _ in selected]
    metrics = {
        'objective': float(sum(item[2] for item in selected) / len(selected)),
        'mean_primary': float(sum(item[3]['dock_combined_pos'] for item in selected) / len(selected)),
        'mean_bottleneck': float(sum(item[3]['dock_bottleneck_pos'] for item in selected) / len(selected)),
        'mean_minimize': float(sum(float(item[3]['minimize_combined_pos'] or 0.0) for item in selected) / len(selected)),
        'mean_score_only': float(sum(float(item[3]['score_only_combined_pos'] or 0.0) for item in selected) / len(selected)),
        'mean_chem': float(sum(item[3]['chem'] for item in selected) / len(selected)),
        'mean_balance_gap': float(sum(float(item[3]['dock_gap'] or 0.0) for item in selected) / len(selected)),
        'mean_exploit_margin': float(sum(float(item[1].get('exploit_margin_bonus', 0.0)) for item in selected) / len(selected)),
        'mean_teacher_margin': float(sum(float(item[1].get('teacher_beat_margin', 0.0)) for item in selected) / len(selected)),
        'diversity': float(_mean_pairwise_diversity(fp_items)),
        'subset_globals': [int(idx) for idx, _, _, _ in selected],
        'member_breakdown': member_breakdown,
    }
    return metrics


def select_candidate_subset_dock_first(candidate_ranking, gen_mols, final_output_count, args, logger=None):
    objective_name = (
        'dock_first_v4' if bool(getattr(args, 'enable_v8_molecule_exploit', False)) else
        ('dock_first_v3' if bool(getattr(args, 'enable_v7_teacher_pool', False)) else ('dock_first_v2' if bool(getattr(args, 'enable_v6_exploit_pool', False)) else 'dock_first_v1'))
    )
    if not candidate_ranking:
        return [], {'objective_name': objective_name, 'candidates_considered': 0}
    topk = max(
        int(final_output_count),
        int(getattr(args, 'v8_full_dock_topk', getattr(args, 'v6_union_stage2_topk', getattr(args, 'v5_union_stage2_topk', 8)))) if (bool(getattr(args, 'enable_v8_molecule_exploit', False)) or bool(getattr(args, 'enable_v6_exploit_pool', False)) or bool(getattr(args, 'enable_v7_teacher_pool', False))) else int(getattr(args, 'v5_union_stage2_topk', 8))
    )
    pool_entries = []
    for idx, meta in candidate_ranking:
        idx = int(idx)
        if idx >= len(gen_mols) or gen_mols[idx] is None:
            continue
        member_score, _ = _dock_first_member_score(meta, args)
        if math.isfinite(member_score):
            pool_entries.append((idx, dict(meta), member_score))
        if len(pool_entries) >= topk:
            break
    best_subset = []
    best_metrics = None
    for combo in itertools.combinations([idx for idx, _, _ in pool_entries], final_output_count):
        metrics = evaluate_dock_first_subset_for_globals(candidate_ranking, gen_mols, combo, args)
        if metrics is None:
            continue
        if best_metrics is None or float(metrics['objective']) > float(best_metrics['objective']):
            best_metrics = metrics
            best_subset = list(combo)
    if not best_subset:
        best_subset = [idx for idx, _, _ in pool_entries[:final_output_count]]
        best_metrics = evaluate_dock_first_subset_for_globals(candidate_ranking, gen_mols, best_subset, args)
    meta_map = {int(idx): dict(meta) for idx, meta in candidate_ranking}
    ordered = sorted(
        list(best_subset),
        key=lambda idx: _dock_first_member_score(meta_map[int(idx)], args)[0],
        reverse=True,
    )
    breakdown = {
        'objective_name': objective_name,
        'candidates_considered': int(len(pool_entries)),
        'selected_subset': [int(idx) for idx in ordered],
        'topk_limit': int(topk),
        'metrics': best_metrics,
    }
    if logger is not None and best_metrics is not None:
        logger.info(
            ('[SMAN8 %s] dock-first subset selected globals=%%s objective=%%.4f mean_full_dock=%%.4f mean_bottleneck=%%.4f' % ('v8' if objective_name == 'dock_first_v4' else ('v7' if objective_name == 'dock_first_v3' else ('v6' if objective_name == 'dock_first_v2' else 'v5')))),
            ordered,
            float(best_metrics.get('objective', 0.0)),
            float(best_metrics.get('mean_primary', 0.0)),
            float(best_metrics.get('mean_bottleneck', 0.0)),
        )
    return ordered, breakdown


def _subset_score_key(meta):
    if 'rerank_score' in meta:
        return float(meta['rerank_score'])
    return float(meta.get('selection_score', 0.0))


def _cheap_candidate_proxy(meta):
    return (
        float(meta.get('score_only_proxy', 0.0))
        + 0.60 * float(meta.get('minimize_proxy', 0.0))
        + 1.20 * float(meta.get('dock_proxy', 0.0))
    )


def _subset_fingerprint(mol):
    if mol is None:
        return None
    try:
        mol_no_h = Chem.RemoveHs(mol)
        return rdMolDescriptors.GetMorganFingerprintAsBitVect(mol_no_h, radius=2, nBits=1024)
    except Exception:
        return None


def _mean_pairwise_diversity(fp_items):
    if len(fp_items) < 2:
        return 0.0
    distances = []
    for fp_a, fp_b in itertools.combinations(fp_items, 2):
        if fp_a is None or fp_b is None:
            continue
        distances.append(1.0 - float(DataStructs.TanimotoSimilarity(fp_a, fp_b)))
    if not distances:
        return 0.0
    return float(np.mean(distances))


def _member_elite_score(meta, args):
    chem_term = float(args.final_member_chem_weight) * (
        float(args.final_member_qed_weight) * float(meta.get('qed', 0.0))
        + float(args.final_member_sa_weight) * float(meta.get('sa', 0.0))
    )

    def mode_term(prefix, weight):
        weight = float(weight)
        if weight == 0.0:
            return 0.0, 0.0
        component = weight * (
            float(meta.get(f'{prefix}_proxy', 0.0))
            + float(args.final_member_combined_weight) * float(meta.get(f'{prefix}_combined', 0.0))
            + float(args.final_member_bottleneck_weight) * float(meta.get(f'{prefix}_bottleneck', 0.0))
        )
        gap = weight * float(meta.get(f'{prefix}_gap', 0.0))
        return component, gap

    score_term, score_gap = mode_term('score_only', args.final_member_score_weight)
    min_term, min_gap = mode_term('minimize', args.final_member_min_weight)
    dock_term, dock_gap = mode_term('dock', args.final_member_dock_weight)
    proxy_term = score_term + min_term + dock_term
    mode_gap = score_gap + min_gap + dock_gap
    floor_gap = float(meta.get('qed_floor_gap', 0.0)) + float(meta.get('sa_floor_gap', 0.0))
    balance_gap = (
        float(meta.get('score_only_gap', 0.0))
        + 0.5 * float(meta.get('minimize_gap', 0.0))
        + 0.5 * float(meta.get('dock_gap', 0.0))
    )
    return (
        float(args.final_member_rerank_weight) * float(_subset_score_key(meta))
        + chem_term
        + proxy_term
        - float(args.final_member_gap_penalty_weight) * mode_gap
        - float(args.final_member_floor_penalty_weight) * floor_gap
        - float(args.final_member_balance_penalty_weight) * balance_gap
    )


def _archive_objective_vector(meta):
    floor_gap = float(meta.get('qed_floor_gap', 0.0)) + float(meta.get('sa_floor_gap', 0.0))
    return (
        float(_subset_score_key(meta)),
        float(_cheap_candidate_proxy(meta)),
        float(meta.get('chem_balance_score', 0.0)),
        0.0,
        -floor_gap,
    )


def _dominates_objective_vector(vec_a, vec_b, atol=1e-8):
    not_worse = all(float(a) >= float(b) - atol for a, b in zip(vec_a, vec_b))
    strictly_better = any(float(a) > float(b) + atol for a, b in zip(vec_a, vec_b))
    return not_worse and strictly_better


def _candidate_nondominated_fronts(local_indices, pool_entries):
    objective_map = {
        int(local_idx): _archive_objective_vector(pool_entries[int(local_idx)][1])
        for local_idx in local_indices
    }
    domination_count = {int(local_idx): 0 for local_idx in local_indices}
    dominated = {int(local_idx): set() for local_idx in local_indices}
    first_front = []
    locals_list = [int(local_idx) for local_idx in local_indices]
    for local_i in locals_list:
        for local_j in locals_list:
            if local_i == local_j:
                continue
            if _dominates_objective_vector(objective_map[local_i], objective_map[local_j]):
                dominated[local_i].add(local_j)
            elif _dominates_objective_vector(objective_map[local_j], objective_map[local_i]):
                domination_count[local_i] += 1
        if domination_count[local_i] == 0:
            first_front.append(local_i)
    fronts = []
    current_front = sorted(first_front)
    while current_front:
        fronts.append(current_front)
        next_front = []
        for local_i in current_front:
            for local_j in dominated[local_i]:
                domination_count[local_j] -= 1
                if domination_count[local_j] == 0:
                    next_front.append(local_j)
        current_front = sorted(set(next_front))
    return fronts, objective_map


def _objective_crowding(front, objective_map, fp_cache):
    if not front:
        return {}
    if len(front) <= 2:
        return {int(local_idx): float('inf') for local_idx in front}
    crowding = {int(local_idx): 0.0 for local_idx in front}
    num_dims = len(next(iter(objective_map.values())))
    for dim_idx in range(num_dims):
        ranked = sorted(front, key=lambda local_idx: objective_map[int(local_idx)][dim_idx])
        low_idx = int(ranked[0])
        high_idx = int(ranked[-1])
        crowding[low_idx] = float('inf')
        crowding[high_idx] = float('inf')
        low_value = float(objective_map[low_idx][dim_idx])
        high_value = float(objective_map[high_idx][dim_idx])
        if abs(high_value - low_value) < 1e-8:
            continue
        for pos in range(1, len(ranked) - 1):
            current_idx = int(ranked[pos])
            if not math.isfinite(crowding[current_idx]):
                continue
            prev_value = float(objective_map[int(ranked[pos - 1])][dim_idx])
            next_value = float(objective_map[int(ranked[pos + 1])][dim_idx])
            crowding[current_idx] += (next_value - prev_value) / (high_value - low_value)
    valid_fps = [fp_cache.get(int(local_idx)) for local_idx in front]
    if sum(fp is not None for fp in valid_fps) >= 2:
        for local_idx in front:
            fp_a = fp_cache.get(int(local_idx))
            if fp_a is None or not math.isfinite(crowding[int(local_idx)]):
                continue
            diversities = []
            for other_idx in front:
                if int(other_idx) == int(local_idx):
                    continue
                fp_b = fp_cache.get(int(other_idx))
                if fp_b is None:
                    continue
                diversities.append(1.0 - float(DataStructs.TanimotoSimilarity(fp_a, fp_b)))
            if diversities:
                crowding[int(local_idx)] += float(np.mean(diversities))
    return crowding


def _environmental_archive_seed(pool_entries, archive_size, fp_cache):
    ranked_locals = list(range(len(pool_entries)))
    fronts, objective_map = _candidate_nondominated_fronts(ranked_locals, pool_entries)
    selected = []
    for front in fronts:
        remaining = int(archive_size) - len(selected)
        if remaining <= 0:
            break
        if len(front) <= remaining:
            selected.extend(int(local_idx) for local_idx in front)
            continue
        crowding = _objective_crowding(front, objective_map, fp_cache)
        front_sorted = sorted(
            front,
            key=lambda local_idx: (
                float(crowding.get(int(local_idx), 0.0)),
                float(objective_map[int(local_idx)][0]),
                float(objective_map[int(local_idx)][1]),
            ),
            reverse=True,
        )
        selected.extend(int(local_idx) for local_idx in front_sorted[:remaining])
        break
    return tuple(sorted(selected[:archive_size]))


def _pareto_rank_candidate_locals(pool_entries, fp_cache):
    ranked_locals = list(range(len(pool_entries)))
    fronts, objective_map = _candidate_nondominated_fronts(ranked_locals, pool_entries)
    ordered = []
    for front in fronts:
        crowding = _objective_crowding(front, objective_map, fp_cache)
        front_sorted = sorted(
            front,
            key=lambda local_idx: (
                float(crowding.get(int(local_idx), 0.0)),
                float(objective_map[int(local_idx)][0]),
                float(objective_map[int(local_idx)][1]),
            ),
            reverse=True,
        )
        ordered.extend(int(local_idx) for local_idx in front_sorted)
    return ordered


def _build_pareto_subset_seeds(pool_entries, subset_size, fp_cache, max_seeds=3):
    ordered = _pareto_rank_candidate_locals(pool_entries, fp_cache)
    if not ordered:
        return []
    seeds = [tuple(sorted(ordered[:subset_size]))]
    if len(ordered) > subset_size and max_seeds > 1:
        rotated = ordered[1:] + ordered[:1]
        seeds.append(tuple(sorted(rotated[:subset_size])))
    if len(ordered) > subset_size + 1 and max_seeds > 2:
        staggered = ordered[::2] + ordered[1::2]
        seeds.append(tuple(sorted(staggered[:subset_size])))
    unique = []
    seen = set()
    for seed in seeds:
        if seed not in seen:
            seen.add(seed)
            unique.append(seed)
    return unique[:max(1, int(max_seeds))]


def _uses_member_elite_subset(args):
    return str(args.final_subset_strategy) in ('elite_tournament', 'micro_evo')


def evaluate_budgeted_subset(pool_entries, subset_locals, fp_cache, args):
    metas = [pool_entries[local_idx][1] for local_idx in subset_locals]
    if _uses_member_elite_subset(args):
        member_scores = [float(_member_elite_score(meta, args)) for meta in metas]
        diversity = _mean_pairwise_diversity([fp_cache.get(local_idx) for local_idx in subset_locals])
        mean_member = float(np.mean(member_scores))
        best_member = float(np.max(member_scores))
        elite_focus_width = max(1, min(len(member_scores), int(getattr(args, 'final_subset_elite_focus_width', 2))))
        elite_focus = float(np.mean(sorted(member_scores, reverse=True)[:elite_focus_width]))
        if str(args.final_subset_strategy) == 'micro_evo':
            objective = (
                float(getattr(args, 'final_subset_micro_mean_weight', 0.0)) * mean_member
                + float(getattr(args, 'final_subset_elite_focus_weight', 0.0)) * elite_focus
                + float(args.final_subset_best_weight) * best_member
                + float(args.final_subset_diversity_weight) * diversity
            )
        else:
            objective = (
                mean_member
                + float(getattr(args, 'final_subset_elite_focus_weight', 0.0)) * elite_focus
                + float(args.final_subset_best_weight) * best_member
                + float(args.final_subset_diversity_weight) * diversity
            )
        return {
            'objective': float(objective),
            'mean_primary': mean_member,
            'best_primary': best_member,
            'elite_focus': elite_focus,
            'mean_proxy': float(np.mean([float(meta.get('score_only_proxy', 0.0)) for meta in metas])),
            'mean_chem': float(np.mean([float(meta.get('chem_balance_score', 0.0)) for meta in metas])),
            'mean_balance_gap': float(np.mean([
                float(meta.get('score_only_gap', 0.0))
                + 0.5 * float(meta.get('minimize_gap', 0.0))
                + 0.5 * float(meta.get('dock_gap', 0.0))
                for meta in metas
            ])),
            'mean_floor_gap': float(np.mean([
                float(meta.get('qed_floor_gap', 0.0)) + float(meta.get('sa_floor_gap', 0.0))
                for meta in metas
            ])),
            'diversity': diversity,
        }
    primary_scores = [float(_subset_score_key(meta)) for meta in metas]
    proxy_scores = [float(_cheap_candidate_proxy(meta)) for meta in metas]
    chem_scores = [float(meta.get('chem_balance_score', 0.0)) for meta in metas]
    balance_gaps = [
        float(meta.get('score_only_gap', 0.0))
        + 0.5 * float(meta.get('minimize_gap', 0.0))
        + 0.5 * float(meta.get('dock_gap', 0.0))
        for meta in metas
    ]
    floor_gaps = [
        float(meta.get('qed_floor_gap', 0.0)) + float(meta.get('sa_floor_gap', 0.0))
        for meta in metas
    ]
    fps = [fp_cache.get(local_idx) for local_idx in subset_locals]
    mean_primary = float(np.mean(primary_scores))
    best_primary = float(np.max(primary_scores))
    mean_proxy = float(np.mean(proxy_scores))
    mean_chem = float(np.mean(chem_scores))
    mean_balance_gap = float(np.mean(balance_gaps))
    mean_floor_gap = float(np.mean(floor_gaps))
    diversity = _mean_pairwise_diversity(fps)
    elite_focus_width = max(1, min(len(primary_scores), int(getattr(args, 'final_subset_elite_focus_width', 2))))
    elite_focus = float(np.mean(sorted(primary_scores, reverse=True)[:elite_focus_width]))
    objective = (
        mean_primary
        + float(getattr(args, 'final_subset_elite_focus_weight', 0.0)) * elite_focus
        + float(args.final_subset_best_weight) * best_primary
        + float(args.final_subset_proxy_weight) * mean_proxy
        + float(args.final_subset_chem_weight) * mean_chem
        + float(args.final_subset_diversity_weight) * diversity
        - float(args.final_subset_balance_weight) * mean_balance_gap
        - float(args.final_subset_floor_penalty_weight) * mean_floor_gap
    )
    return {
        'objective': float(objective),
        'mean_primary': mean_primary,
        'best_primary': best_primary,
        'elite_focus': elite_focus,
        'mean_proxy': mean_proxy,
        'mean_chem': mean_chem,
        'mean_balance_gap': mean_balance_gap,
        'mean_floor_gap': mean_floor_gap,
        'diversity': diversity,
    }


def _repair_subset(local_subset, subset_size, pool_size, rng):
    cleaned = []
    seen = set()
    for idx in local_subset:
        idx = int(idx)
        if 0 <= idx < pool_size and idx not in seen:
            cleaned.append(idx)
            seen.add(idx)
    if len(cleaned) < subset_size:
        remaining = [idx for idx in range(pool_size) if idx not in seen]
        rng.shuffle(remaining)
        cleaned.extend(remaining[:max(0, subset_size - len(cleaned))])
    return tuple(sorted(cleaned[:subset_size]))


def mutate_subset(local_subset, subset_size, pool_size, rng, max_swaps=2):
    if pool_size <= subset_size:
        return tuple(local_subset)
    subset = list(local_subset)
    available = [idx for idx in range(pool_size) if idx not in subset]
    if not available:
        return tuple(subset)
    swaps = min(len(available), len(subset), max(1, int(max_swaps)))
    swap_count = rng_randint(rng, 1, swaps + 1)
    replace_positions = rng.choice(len(subset), size=swap_count, replace=False)
    new_values = rng.choice(available, size=swap_count, replace=False)
    for pos, new_idx in zip(replace_positions, new_values):
        subset[int(pos)] = int(new_idx)
    return tuple(sorted(subset))


def crossover_subsets(parent_a, parent_b, subset_size, pool_entries):
    union = sorted(set(parent_a) | set(parent_b))
    scored = sorted(
        union,
        key=lambda local_idx: _subset_score_key(pool_entries[local_idx][1]),
        reverse=True,
    )
    return tuple(sorted(scored[:subset_size]))


def _tournament_select_subsets(scored_population, num_winners, rng, tournament_size=2):
    if not scored_population:
        return []
    pool = list(scored_population)
    winners = []
    used = set()
    draw_size = max(2, min(int(tournament_size), len(pool)))
    while len(winners) < min(int(num_winners), len(pool)):
        contestant_indices = rng.choice(len(pool), size=draw_size, replace=False)
        contestants = [pool[int(idx)] for idx in contestant_indices]
        contestants.sort(key=lambda item: item[1]['objective'], reverse=True)
        candidate = contestants[0][0]
        if candidate in used:
            fallback = next((subset for subset, _ in pool if subset not in used), None)
            if fallback is None:
                break
            candidate = fallback
        used.add(candidate)
        winners.append(candidate)
    return winners


def select_candidate_subset_budgeted(candidate_ranking, gen_mols, requested_num_samples, args, logger=None):
    if not candidate_ranking or requested_num_samples <= 0:
        return [], []
    if str(args.final_subset_strategy) == 'direct':
        return [idx for idx, _ in candidate_ranking[:requested_num_samples]], []

    pool_size = max(int(args.final_subset_pool_size), int(requested_num_samples))
    pool_entries = list(candidate_ranking[:max(1, min(pool_size, len(candidate_ranking)))])
    if len(pool_entries) <= requested_num_samples:
        return [idx for idx, _ in pool_entries[:requested_num_samples]], []

    subset_size = int(requested_num_samples)
    rng = np.random.default_rng(int(args.vina_seed) + int(args.final_seed_override or 0) + 7919)
    fp_cache = {
        local_idx: _subset_fingerprint(gen_mols[global_idx])
        for local_idx, (global_idx, _) in enumerate(pool_entries)
    }

    ranked_locals = list(range(len(pool_entries)))
    chem_sorted = sorted(ranked_locals, key=lambda idx: float(pool_entries[idx][1].get('chem_balance_score', 0.0)), reverse=True)
    proxy_sorted = sorted(ranked_locals, key=lambda idx: float(_cheap_candidate_proxy(pool_entries[idx][1])), reverse=True)
    balanced_sorted = sorted(
        ranked_locals,
        key=lambda idx: (
            float(pool_entries[idx][1].get('score_only_gap', 0.0))
            + 0.5 * float(pool_entries[idx][1].get('minimize_gap', 0.0))
            + 0.5 * float(pool_entries[idx][1].get('dock_gap', 0.0))
        ),
    )
    archive_seed = _environmental_archive_seed(pool_entries, subset_size, fp_cache)
    pareto_seeds = _build_pareto_subset_seeds(
        pool_entries,
        subset_size,
        fp_cache,
        max_seeds=max(1, int(getattr(args, 'final_subset_pareto_seed_count', 3))),
    )

    seeds = [
        tuple(ranked_locals[:subset_size]),
        tuple(sorted(chem_sorted[:subset_size])),
        tuple(sorted(proxy_sorted[:subset_size])),
        tuple(sorted(balanced_sorted[:subset_size])),
        archive_seed,
    ]
    seeds.extend(pareto_seeds)
    population = []
    seen = set()
    for seed in seeds:
        repaired = _repair_subset(seed, subset_size, len(pool_entries), rng)
        if repaired not in seen:
            seen.add(repaired)
            population.append(repaired)
    while len(population) < max(2, int(args.final_subset_population)):
        mutated = mutate_subset(population[0], subset_size, len(pool_entries), rng, max_swaps=max(1, int(args.final_subset_mutations)))
        mutated = _repair_subset(mutated, subset_size, len(pool_entries), rng)
        if mutated not in seen:
            seen.add(mutated)
            population.append(mutated)

    trace = []
    generations = max(1, int(args.final_subset_generations))
    elites = max(1, min(int(args.final_subset_elites), len(population)))
    while True:
        scored_population = []
        for subset in population:
            metrics = evaluate_budgeted_subset(pool_entries, subset, fp_cache, args)
            scored_population.append((subset, metrics))
        scored_population.sort(key=lambda item: item[1]['objective'], reverse=True)
        best_subset, best_metrics = scored_population[0]
        trace.append({
            'generation': len(trace),
            'best_objective': float(best_metrics['objective']),
            'best_mean_primary': float(best_metrics['mean_primary']),
            'best_best_primary': float(best_metrics['best_primary']),
            'best_elite_focus': float(best_metrics['elite_focus']),
            'best_diversity': float(best_metrics['diversity']),
            'best_subset_locals': [int(idx) for idx in best_subset],
            'best_subset_globals': [int(pool_entries[idx][0]) for idx in best_subset],
        })
        if len(trace) >= generations:
            selected = [int(pool_entries[idx][0]) for idx in best_subset]
            if logger is not None:
                logger.info(
                    'Budgeted subset evolution selected globals=%s objective=%.4f mean_primary=%.4f elite_focus=%.4f best_primary=%.4f diversity=%.4f',
                    selected,
                    float(best_metrics['objective']),
                    float(best_metrics['mean_primary']),
                    float(best_metrics['elite_focus']),
                    float(best_metrics['best_primary']),
                    float(best_metrics['diversity']),
                )
            return selected, trace

        if _uses_member_elite_subset(args):
            parent_pool = _tournament_select_subsets(
                scored_population,
                elites,
                rng,
                tournament_size=max(2, int(args.final_subset_tournament_size)),
            )
        else:
            parent_pool = [subset for subset, _ in scored_population[:elites]]
        if not parent_pool:
            parent_pool = [subset for subset, _ in scored_population[:elites]]
        next_population = list(parent_pool)
        seen = set(parent_pool)
        while len(next_population) < max(2, int(args.final_subset_population)):
            if len(parent_pool) >= 2 and rng.random() < float(args.final_subset_crossover_rate):
                pa_idx, pb_idx = rng.choice(len(parent_pool), size=2, replace=False)
                child = crossover_subsets(parent_pool[int(pa_idx)], parent_pool[int(pb_idx)], subset_size, pool_entries)
            else:
                parent_idx = rng_randint(rng, 0, len(parent_pool))
                child = tuple(parent_pool[parent_idx])
            child = mutate_subset(child, subset_size, len(pool_entries), rng, max_swaps=max(1, int(args.final_subset_mutations)))
            child = _repair_subset(child, subset_size, len(pool_entries), rng)
            if child not in seen:
                seen.add(child)
                next_population.append(child)
        population = next_population


def summarize_candidate_feedback(candidate_ranking, topk=3, score_key='rerank_score'):
    if not candidate_ranking or topk <= 0:
        return {
            'candidate_feedback': 0.0,
            'candidate_feedback_mean_score': 0.0,
            'candidate_feedback_best_score': 0.0,
            'candidate_feedback_mean_qed': 0.0,
            'candidate_feedback_mean_sa': 0.0,
            'candidate_feedback_mean_chem': 0.0,
            'candidate_feedback_mean_score_proxy': 0.0,
            'candidate_feedback_mean_min_proxy': 0.0,
            'candidate_feedback_mean_dock_proxy': 0.0,
            'candidate_feedback_count': 0,
        }

    shortlisted = candidate_ranking[:max(1, min(int(topk), len(candidate_ranking)))]
    metas = [meta for _, meta in shortlisted]
    resolved_score_key = score_key
    if resolved_score_key != 'selection_score' and all(resolved_score_key not in meta for meta in metas):
        resolved_score_key = 'selection_score'

    score_values = [float(meta.get(resolved_score_key, meta.get('selection_score', 0.0))) for meta in metas]
    mean_score = float(np.mean(score_values))
    best_score = float(score_values[0])
    mean_qed = float(np.mean([float(meta.get('qed', 0.0)) for meta in metas]))
    mean_sa = float(np.mean([float(meta.get('sa', 0.0)) for meta in metas]))
    mean_chem = float(np.mean([float(meta.get('chem_balance_score', 0.0)) for meta in metas]))
    mean_score_proxy = float(np.mean([float(meta.get('score_only_proxy', 0.0)) for meta in metas]))
    mean_min_proxy = float(np.mean([float(meta.get('minimize_proxy', 0.0)) for meta in metas]))
    mean_dock_proxy = float(np.mean([float(meta.get('dock_proxy', 0.0)) for meta in metas]))

    candidate_feedback = (
        0.68 * mean_score
        + 0.32 * best_score
        + 0.14 * mean_qed
        + 0.12 * mean_sa
        + 0.22 * mean_chem
        + 0.10 * mean_score_proxy
        + 0.08 * mean_min_proxy
        + 0.04 * mean_dock_proxy
    )
    return {
        'candidate_feedback': float(candidate_feedback),
        'candidate_feedback_mean_score': mean_score,
        'candidate_feedback_best_score': best_score,
        'candidate_feedback_mean_qed': mean_qed,
        'candidate_feedback_mean_sa': mean_sa,
        'candidate_feedback_mean_chem': mean_chem,
        'candidate_feedback_mean_score_proxy': mean_score_proxy,
        'candidate_feedback_mean_min_proxy': mean_min_proxy,
        'candidate_feedback_mean_dock_proxy': mean_dock_proxy,
        'candidate_feedback_count': len(shortlisted),
        'candidate_feedback_score_key': resolved_score_key,
    }


def combine_search_objective(program, proxy_metrics, dock_metrics, args):
    scale_penalty = max(0.0, float(program.get('temporal_noise_scale', 0.0)) - float(args.noise_search_scale_softcap))
    late_penalty = max(0.0, float(program.get('temporal_noise_late', 0.0)) - float(args.noise_search_late_softcap))
    objective = float(proxy_metrics['proxy_score'])
    score_term = float(args.noise_search_score_weight) * float(dock_metrics.get('score_only_proxy', 0.0))
    min_term = float(args.noise_search_min_weight) * float(dock_metrics.get('minimize_proxy', 0.0))
    dock_term = float(args.noise_search_dock_weight) * float(dock_metrics.get('dock_proxy', 0.0))
    objective_mode = str(getattr(args, 'noise_search_objective_mode', 'composite'))
    if objective_mode == 'worst_case':
        active_terms = [term for term, weight in [
            (score_term, float(args.noise_search_score_weight)),
            (min_term, float(args.noise_search_min_weight)),
            (dock_term, float(args.noise_search_dock_weight)),
        ] if weight > 0]
        if active_terms:
            objective += 0.55 * min(active_terms) + 0.45 * float(np.mean(active_terms))
    else:
        objective += score_term + min_term + dock_term
    objective += float(args.search_chem_balance_weight) * float(proxy_metrics.get('mean_chem_balance', 0.0))
    objective -= float(args.noise_search_scale_penalty) * scale_penalty
    objective -= float(args.noise_search_late_penalty) * late_penalty
    return float(objective), float(scale_penalty), float(late_penalty)


def reconstruct_generated_mols(pred_pos_list, pred_v_list):
    gen_mols = []
    reconstruction_records = []
    n_recon_success, n_complete = 0, 0
    for idx, (pred_pos, pred_v) in enumerate(zip(pred_pos_list, pred_v_list)):
        pred_atom_type = trans.get_atomic_number_from_index(pred_v, mode='add_aromatic')
        record = {
            'proposal_index': int(idx),
            'num_atoms': int(len(pred_v)),
            'reconstruct_success': False,
            'complete': False,
            'smiles': None,
            'error': None,
        }
        try:
            pred_aromatic = trans.is_aromatic_from_index(pred_v, mode='add_aromatic')
            mol = reconstruct.reconstruct_from_generated(pred_pos, pred_atom_type, pred_aromatic)
            Chem.SanitizeMol(mol)
            smiles = Chem.MolToSmiles(mol)
        except (reconstruct.MolReconsError, Chem.AtomValenceException, Chem.KekulizeException, ValueError) as exc:
            record['error'] = type(exc).__name__
            reconstruction_records.append(record)
            gen_mols.append(None)
            continue
        except Exception as exc:
            record['error'] = type(exc).__name__
            reconstruction_records.append(record)
            gen_mols.append(None)
            continue
        record['reconstruct_success'] = True
        record['smiles'] = smiles
        n_recon_success += 1
        if '.' in smiles:
            record['error'] = 'fragmented_smiles'
            reconstruction_records.append(record)
            gen_mols.append(None)
            continue
        record['complete'] = True
        reconstruction_records.append(record)
        n_complete += 1
        gen_mols.append(mol)
    return gen_mols, n_recon_success, n_complete, reconstruction_records


def clip_float(value, low, high):
    return float(max(low, min(high, value)))


def clip_int(value, low, high):
    return int(max(low, min(high, int(round(value)))))


def rng_randint(rng, low, high=None):
    if hasattr(rng, 'integers'):
        return int(rng.integers(low, high))
    if high is None:
        return int(rng.randint(low))
    return int(rng.randint(low, high))


def latent_to_unit(latent):
    latent = np.asarray(latent, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(latent, -8.0, 8.0)))


def unit_to_latent(unit):
    unit = np.asarray(unit, dtype=np.float64)
    unit = np.clip(unit, 1e-4, 1.0 - 1e-4)
    return np.log(unit / (1.0 - unit))


def unit_to_range(unit, low, high):
    return float(low + (high - low) * float(unit))


def range_to_unit(value, low, high):
    if high <= low:
        return 0.5
    return float(np.clip((float(value) - float(low)) / float(high - low), 0.0, 1.0))


def latent_program_bounds(args):
    start_low = max(150, int(args.anchor_start_t) - 55)
    start_high = max(start_low + 1, int(args.anchor_start_t) - 15)
    return {
        'start_low': start_low,
        'start_high': start_high,
        'prior_low': 0.06,
        'prior_high': 0.16,
        'scale_low': 0.018,
        'scale_high': min(0.050, max(0.026, float(args.temporal_noise_scale) * 0.90)),
        'early_low': 1.00,
        'early_high': 1.80,
        'mid_low': float(args.temporal_noise_mid_low),
        'mid_high': 0.75,
        'late_low': float(args.temporal_noise_late_low),
        'late_high': 0.25,
        'anchor_low': 0.35,
        'anchor_high': 0.80,
    }


def decode_latent_program(latent_code, args, name, stage='latent'):
    bounds = latent_program_bounds(args)
    latent = np.asarray(latent_code, dtype=np.float64)
    if latent.size < 10:
        latent = np.pad(latent, (0, 10 - latent.size), mode='constant')
    unit = latent_to_unit(latent[:10])

    start_t = clip_int(
        unit_to_range(unit[0], bounds['start_low'], bounds['start_high']),
        bounds['start_low'], bounds['start_high'],
    )
    prior_blend = clip_float(unit_to_range(unit[1], bounds['prior_low'], bounds['prior_high']), bounds['prior_low'], bounds['prior_high'])
    noise_scale = clip_float(unit_to_range(unit[2], bounds['scale_low'], bounds['scale_high']), bounds['scale_low'], bounds['scale_high'])
    early = clip_float(unit_to_range(unit[3], bounds['early_low'], bounds['early_high']), bounds['early_low'], bounds['early_high'])
    mid = clip_float(unit_to_range(unit[4], bounds['mid_low'], bounds['mid_high']), bounds['mid_low'], bounds['mid_high'])
    late = clip_float(unit_to_range(unit[5], bounds['late_low'], bounds['late_high']), bounds['late_low'], bounds['late_high'])

    anchor_weight = clip_float(
        unit_to_range(unit[6], bounds['anchor_low'], bounds['anchor_high']),
        bounds['anchor_low'], bounds['anchor_high'],
    )
    anchor_bias = 2.0 * float(unit[7]) - 1.0
    anchor_early = clip_float(anchor_weight + 0.12 + 0.18 * anchor_bias, 0.35, 0.90)
    anchor_mid = clip_float(anchor_weight * 0.72 - 0.05 * anchor_bias, 0.10, 0.75)
    anchor_late = clip_float(anchor_weight * 0.26 - 0.10 * anchor_bias, 0.00, 0.45)

    conflict_strength = float(unit[8])
    conflict_focus = 2.0 * float(unit[9]) - 1.0
    focus_pos = max(conflict_focus, 0.0)
    focus_neg = max(-conflict_focus, 0.0)
    conflict_early = clip_float(
        float(args.temporal_noise_conflict_early_high) * conflict_strength * (0.60 + 0.30 * focus_pos),
        0.0, float(args.temporal_noise_conflict_early_high),
    )
    conflict_mid = clip_float(
        float(args.temporal_noise_conflict_mid_high) * conflict_strength * (0.90 - 0.15 * abs(conflict_focus)),
        0.0, float(args.temporal_noise_conflict_mid_high),
    )
    conflict_late = clip_float(
        float(args.temporal_noise_conflict_late_high) * conflict_strength * (0.60 + 0.30 * focus_neg),
        0.0, float(args.temporal_noise_conflict_late_high),
    )
    conflict_gain = clip_float(
        float(args.temporal_noise_conflict_gain_high) * conflict_strength * 0.88,
        0.0, float(args.temporal_noise_conflict_gain_high),
    )
    conflict_floor = clip_float(
        1.0 + 0.015 * conflict_strength * conflict_focus,
        float(args.temporal_noise_conflict_floor_low),
        float(args.temporal_noise_conflict_floor_high),
    )

    program = {
        'name': name,
        'stage': stage,
        'latent_code': [float(x) for x in latent[:10]],
        'latent_dim': 10,
        'start_t': start_t,
        'prior_blend': prior_blend,
        'temporal_noise_enabled': True,
        'temporal_noise_scale': noise_scale,
        'temporal_noise_early': early,
        'temporal_noise_mid': mid,
        'temporal_noise_late': late,
        'temporal_noise_anchor_weight': anchor_weight,
        'temporal_noise_anchor_early': anchor_early,
        'temporal_noise_anchor_mid': anchor_mid,
        'temporal_noise_anchor_late': anchor_late,
        'temporal_noise_conflict_early': conflict_early,
        'temporal_noise_conflict_mid': conflict_mid,
        'temporal_noise_conflict_late': conflict_late,
        'temporal_noise_conflict_gain': conflict_gain,
        'temporal_noise_conflict_floor': conflict_floor,
        'temporal_noise_clip': clip_float(
            0.22 + 0.05 * (1.0 - float(unit[2])),
            0.18, min(0.30, float(args.temporal_noise_clip)),
        ),
    }
    return program


def encode_program_to_latent(program, args, dim=10):
    bounds = latent_program_bounds(args)
    unit = np.full(max(10, int(dim)), 0.5, dtype=np.float64)
    unit[0] = range_to_unit(program.get('start_t', int(args.anchor_start_t) - 35), bounds['start_low'], bounds['start_high'])
    unit[1] = range_to_unit(program.get('prior_blend', 0.10), bounds['prior_low'], bounds['prior_high'])
    unit[2] = range_to_unit(program.get('temporal_noise_scale', 0.036), bounds['scale_low'], bounds['scale_high'])
    unit[3] = range_to_unit(program.get('temporal_noise_early', 1.20), bounds['early_low'], bounds['early_high'])
    unit[4] = range_to_unit(program.get('temporal_noise_mid', 0.28), bounds['mid_low'], bounds['mid_high'])
    unit[5] = range_to_unit(program.get('temporal_noise_late', 0.04), bounds['late_low'], bounds['late_high'])
    anchor_weight = float(program.get('temporal_noise_anchor_weight', 0.48))
    unit[6] = range_to_unit(anchor_weight, bounds['anchor_low'], bounds['anchor_high'])
    anchor_early = float(program.get('temporal_noise_anchor_early', anchor_weight))
    anchor_late = float(program.get('temporal_noise_anchor_late', anchor_weight * 0.25))
    raw_bias = np.clip((anchor_early - (anchor_late + 0.12)) / 0.28, -1.0, 1.0)
    unit[7] = 0.5 * (raw_bias + 1.0)
    caps = [
        float(args.temporal_noise_conflict_early_high),
        float(args.temporal_noise_conflict_mid_high),
        float(args.temporal_noise_conflict_late_high),
        float(args.temporal_noise_conflict_gain_high),
    ]
    ratios = []
    if caps[0] > 0:
        ratios.append(float(program.get('temporal_noise_conflict_early', 0.0)) / caps[0])
    if caps[1] > 0:
        ratios.append(float(program.get('temporal_noise_conflict_mid', 0.0)) / caps[1])
    if caps[2] > 0:
        ratios.append(float(program.get('temporal_noise_conflict_late', 0.0)) / caps[2])
    if caps[3] > 0:
        ratios.append(float(program.get('temporal_noise_conflict_gain', 0.0)) / caps[3])
    unit[8] = float(np.clip(np.mean(ratios), 0.0, 1.0)) if ratios else 0.5
    early_ratio = ratios[0] if len(ratios) > 0 else 0.0
    late_ratio = ratios[2] if len(ratios) > 2 else 0.0
    focus = np.clip(early_ratio - late_ratio, -1.0, 1.0)
    unit[9] = 0.5 * (focus + 1.0)
    return unit_to_latent(unit[:max(10, int(dim))])


def mutate_latent_code(code, rng, mutation_scale=0.45, allowed_dims=None, dim_scale_overrides=None):
    code = np.asarray(code, dtype=np.float64).copy()
    dims = code.shape[0]
    candidate_dims = list(range(dims))
    if allowed_dims:
        candidate_dims = [int(dim) for dim in allowed_dims if 0 <= int(dim) < dims]
    if not candidate_dims:
        candidate_dims = list(range(dims))
    edit_count = rng_randint(rng, 1, min(4, len(candidate_dims)) + 1)
    edit_idx = rng.choice(candidate_dims, size=edit_count, replace=False)
    for dim in np.asarray(edit_idx, dtype=np.int64).tolist():
        local_scale = float(mutation_scale)
        if dim_scale_overrides and dim in dim_scale_overrides:
            local_scale = max(local_scale * 0.35, float(dim_scale_overrides[dim]))
        code[dim] += float(rng.normal(0.0, local_scale))
    return np.clip(code, -4.5, 4.5)


def crossover_latent_codes(code_a, code_b, rng):
    code_a = np.asarray(code_a, dtype=np.float64)
    code_b = np.asarray(code_b, dtype=np.float64)
    if code_a.shape != code_b.shape:
        raise ValueError('latent crossover requires equal dimensions')
    mask = rng.random(size=code_a.shape[0]) < 0.5
    blended = np.where(mask, code_a, code_b)
    if code_a.shape[0] > 0:
        mix = rng.uniform(0.35, 0.65)
        pivot = rng_randint(rng, 0, code_a.shape[0])
        blended[pivot] = mix * code_a[pivot] + (1.0 - mix) * code_b[pivot]
    return np.clip(blended, -4.5, 4.5)


def latent_program_global_bounds(args):
    start_low = max(150, int(args.anchor_start_t) - 55)
    start_high = max(start_low + 1, int(args.anchor_start_t) - 15)
    scale_high = min(0.050, float(args.temporal_noise_scale) * 0.90)
    clip_high = min(0.30, float(args.temporal_noise_clip) * 1.05)
    return {
        'start_t': {'min': start_low, 'max': start_high},
        'prior_blend': {'min': 0.06, 'max': 0.16},
        'temporal_noise_scale': {'min': 0.018, 'max': scale_high},
        'temporal_noise_early': {'min': 1.00, 'max': 1.80},
        'temporal_noise_mid': {'min': float(args.temporal_noise_mid_low), 'max': 0.75},
        'temporal_noise_late': {'min': float(args.temporal_noise_late_low), 'max': 0.25},
        'temporal_noise_anchor_weight': {'min': 0.35, 'max': 0.80},
        'temporal_noise_anchor_early': {'min': 0.35, 'max': 0.90},
        'temporal_noise_anchor_mid': {'min': 0.10, 'max': 0.75},
        'temporal_noise_anchor_late': {'min': 0.00, 'max': 0.45},
        'temporal_noise_conflict_early': {'min': 0.0, 'max': float(args.temporal_noise_conflict_early_high)},
        'temporal_noise_conflict_mid': {'min': 0.0, 'max': float(args.temporal_noise_conflict_mid_high)},
        'temporal_noise_conflict_late': {'min': 0.0, 'max': float(args.temporal_noise_conflict_late_high)},
        'temporal_noise_conflict_gain': {'min': 0.0, 'max': float(args.temporal_noise_conflict_gain_high)},
        'temporal_noise_conflict_floor': {
            'min': float(args.temporal_noise_conflict_floor_low),
            'max': float(args.temporal_noise_conflict_floor_high),
        },
        'temporal_noise_clip': {'min': 0.16, 'max': clip_high},
    }


def family_dim_scale_overrides(family):
    dim_scales = {}
    if family is None:
        return dim_scales
    for field, scale in (family.get('mutation_scale_overrides') or {}).items():
        for dim in family_fields_to_latent_dims([field]):
            dim_scales[dim] = max(float(scale), float(dim_scales.get(dim, 0.0)))
    return dim_scales


def family_active_latent_dims(family):
    if family is None:
        return None
    fields = list(family.get('active_dims') or [])
    fields.extend(field for field in family.get('increase_fields', []) if field not in fields)
    fields.extend(field for field in family.get('decrease_fields', []) if field not in fields)
    frozen = set(family.get('freeze_fields', []))
    if frozen:
        fields = [field for field in fields if field not in frozen]
    dims = family_fields_to_latent_dims(fields)
    return dims or None


def apply_family_mutation_directives(program, family, global_bounds, strength=0.08):
    if family is None:
        return program
    adjusted = dict(program)
    for field in family.get('increase_fields', []):
        if field not in global_bounds or adjusted.get(field) is None:
            continue
        span = float(global_bounds[field]['max']) - float(global_bounds[field]['min'])
        adjusted[field] = float(adjusted[field]) + strength * span
    for field in family.get('decrease_fields', []):
        if field not in global_bounds or adjusted.get(field) is None:
            continue
        span = float(global_bounds[field]['max']) - float(global_bounds[field]['min'])
        adjusted[field] = float(adjusted[field]) - strength * span
    seed_program = family.get('seed_program', {})
    for field in family.get('freeze_fields', []):
        if field in seed_program:
            adjusted[field] = seed_program[field]
    return apply_family_constraints_to_program(adjusted, family, global_bounds)


def make_inverse_focus_seed(code, rng):
    code = np.asarray(code, dtype=np.float64).copy()
    if code.shape[0] >= 10:
        code[8] = np.clip(-code[8], -4.5, 4.5)
        code[9] = np.clip(-code[9], -4.5, 4.5)
    code += rng.normal(0.0, 0.08, size=code.shape[0])
    return np.clip(code, -4.5, 4.5)


def make_guided_seed_program(args):
    start_low = max(150, int(args.anchor_start_t) - 55)
    start_high = max(start_low + 1, int(args.anchor_start_t) - 20)
    return {
        'name': 'guided_seed',
        'stage': 'explore',
        'start_t': clip_int(int(args.anchor_start_t) - 35, start_low, start_high),
        'prior_blend': 0.12,
        'temporal_noise_enabled': True,
        'temporal_noise_scale': min(0.045, max(0.028, args.temporal_noise_scale * 0.70)),
        'temporal_noise_early': 1.45,
        'temporal_noise_mid': max(float(args.temporal_noise_mid_low), 0.35),
        'temporal_noise_late': max(float(args.temporal_noise_late_low), 0.05),
        'temporal_noise_anchor_weight': 0.62,
        'temporal_noise_anchor_early': 0.72,
        'temporal_noise_anchor_mid': 0.46,
        'temporal_noise_anchor_late': 0.18,
        'temporal_noise_conflict_early': min(0.18, float(args.temporal_noise_conflict_early_high)),
        'temporal_noise_conflict_mid': min(0.42, float(args.temporal_noise_conflict_mid_high)),
        'temporal_noise_conflict_late': min(0.10, float(args.temporal_noise_conflict_late_high)),
        'temporal_noise_conflict_gain': min(0.18, float(args.temporal_noise_conflict_gain_high)),
        'temporal_noise_conflict_floor': clip_float(1.02, float(args.temporal_noise_conflict_floor_low), float(args.temporal_noise_conflict_floor_high)),
        'temporal_noise_clip': min(0.28, max(0.18, args.temporal_noise_clip * 0.90)),
    }


def sample_temporal_noise_program(rng, args, name, parent=None, temperature=1.0):
    start_low = max(150, int(args.anchor_start_t) - 55)
    start_high = max(start_low + 1, int(args.anchor_start_t) - 15)
    if parent is None:
        early = float(rng.uniform(1.15, 1.65))
        mid = float(rng.uniform(float(args.temporal_noise_mid_low), 0.65))
        late = float(rng.uniform(float(args.temporal_noise_late_low), 0.20))
        return {
            'name': name,
            'stage': 'explore',
            'start_t': rng_randint(rng, start_low, start_high + 1),
            'prior_blend': float(rng.uniform(0.07, 0.15)),
            'temporal_noise_enabled': True,
            'temporal_noise_scale': float(rng.uniform(max(0.018, args.temporal_noise_scale * 0.40), min(0.050, args.temporal_noise_scale * 0.85))),
            'temporal_noise_early': early,
            'temporal_noise_mid': mid,
            'temporal_noise_late': late,
            'temporal_noise_anchor_weight': float(rng.uniform(0.40, 0.75)),
            'temporal_noise_anchor_early': float(rng.uniform(0.50, 0.85)),
            'temporal_noise_anchor_mid': float(rng.uniform(0.20, 0.65)),
            'temporal_noise_anchor_late': float(rng.uniform(0.05, 0.35)),
            'temporal_noise_conflict_early': float(rng.uniform(0.0, float(args.temporal_noise_conflict_early_high))) if float(args.temporal_noise_conflict_early_high) > 0 else 0.0,
            'temporal_noise_conflict_mid': float(rng.uniform(0.0, float(args.temporal_noise_conflict_mid_high))) if float(args.temporal_noise_conflict_mid_high) > 0 else 0.0,
            'temporal_noise_conflict_late': float(rng.uniform(0.0, float(args.temporal_noise_conflict_late_high))) if float(args.temporal_noise_conflict_late_high) > 0 else 0.0,
            'temporal_noise_conflict_gain': float(rng.uniform(0.0, float(args.temporal_noise_conflict_gain_high))) if float(args.temporal_noise_conflict_gain_high) > 0 else 0.0,
            'temporal_noise_conflict_floor': float(rng.uniform(float(args.temporal_noise_conflict_floor_low), float(args.temporal_noise_conflict_floor_high))),
            'temporal_noise_clip': float(rng.uniform(max(0.16, args.temporal_noise_clip * 0.70), min(0.30, args.temporal_noise_clip))),
        }

    temp = max(0.15, float(temperature))
    weights = np.array([
        float(parent['temporal_noise_early']) + rng.normal(0.0, 0.12 * temp),
        float(parent['temporal_noise_mid']) + rng.normal(0.0, 0.08 * temp),
        float(parent['temporal_noise_late']) + rng.normal(0.0, 0.04 * temp),
    ], dtype=np.float64)
    weights[0] = np.clip(weights[0], 1.00, 1.80)
    weights[1] = np.clip(weights[1], float(args.temporal_noise_mid_low), 0.75)
    weights[2] = np.clip(weights[2], float(args.temporal_noise_late_low), 0.25)
    return {
        'name': name,
        'stage': 'refine',
        'start_t': clip_int(parent['start_t'] + rng_randint(rng, -max(1, int(round(10 * temp))), max(2, int(round(10 * temp))) + 1), start_low, start_high),
        'prior_blend': clip_float(parent['prior_blend'] + rng.normal(0.0, 0.018 * temp), 0.06, 0.16),
        'temporal_noise_enabled': True,
        'temporal_noise_scale': clip_float(parent['temporal_noise_scale'] + rng.normal(0.0, 0.006 * temp), 0.018, min(0.050, args.temporal_noise_scale * 0.90)),
        'temporal_noise_early': float(weights[0]),
        'temporal_noise_mid': float(weights[1]),
        'temporal_noise_late': float(weights[2]),
        'temporal_noise_anchor_weight': clip_float(parent.get('temporal_noise_anchor_weight', 0.55) + rng.normal(0.0, 0.07 * temp), 0.35, 0.80),
        'temporal_noise_anchor_early': clip_float(parent.get('temporal_noise_anchor_early', parent.get('temporal_noise_anchor_weight', 0.55)) + rng.normal(0.0, 0.08 * temp), 0.35, 0.90),
        'temporal_noise_anchor_mid': clip_float(parent.get('temporal_noise_anchor_mid', parent.get('temporal_noise_anchor_weight', 0.55)) + rng.normal(0.0, 0.08 * temp), 0.10, 0.75),
        'temporal_noise_anchor_late': clip_float(parent.get('temporal_noise_anchor_late', parent.get('temporal_noise_anchor_weight', 0.55)) + rng.normal(0.0, 0.06 * temp), 0.00, 0.45),
        'temporal_noise_conflict_early': clip_float(parent.get('temporal_noise_conflict_early', 0.0) + rng.normal(0.0, 0.05 * temp), 0.0, float(args.temporal_noise_conflict_early_high)),
        'temporal_noise_conflict_mid': clip_float(parent.get('temporal_noise_conflict_mid', 0.0) + rng.normal(0.0, 0.07 * temp), 0.0, float(args.temporal_noise_conflict_mid_high)),
        'temporal_noise_conflict_late': clip_float(parent.get('temporal_noise_conflict_late', 0.0) + rng.normal(0.0, 0.04 * temp), 0.0, float(args.temporal_noise_conflict_late_high)),
        'temporal_noise_conflict_gain': clip_float(parent.get('temporal_noise_conflict_gain', 0.0) + rng.normal(0.0, 0.05 * temp), 0.0, float(args.temporal_noise_conflict_gain_high)),
        'temporal_noise_conflict_floor': clip_float(parent.get('temporal_noise_conflict_floor', 1.02) + rng.normal(0.0, 0.05 * temp), float(args.temporal_noise_conflict_floor_low), float(args.temporal_noise_conflict_floor_high)),
        'temporal_noise_clip': clip_float(parent.get('temporal_noise_clip', args.temporal_noise_clip) + rng.normal(0.0, 0.02 * temp), 0.16, min(0.30, args.temporal_noise_clip * 1.05)),
    }


def build_temporal_noise_candidates(args, rng, parents=None, stage='explore'):
    candidates = []
    if parents is None:
        candidates.append({
            'name': 'baseline',
            'stage': 'baseline',
            'start_t': None,
            'prior_blend': 0.0,
        'temporal_noise_enabled': False,
        'temporal_noise_scale': 0.0,
        'temporal_noise_early': 0.0,
        'temporal_noise_mid': 0.0,
        'temporal_noise_late': 0.0,
        'temporal_noise_anchor_weight': 0.0,
            'temporal_noise_anchor_early': 0.0,
            'temporal_noise_anchor_mid': 0.0,
            'temporal_noise_anchor_late': 0.0,
            'temporal_noise_conflict_early': 0.0,
            'temporal_noise_conflict_mid': 0.0,
            'temporal_noise_conflict_late': 0.0,
            'temporal_noise_conflict_gain': 0.0,
            'temporal_noise_conflict_floor': 1.0,
            'temporal_noise_clip': args.temporal_noise_clip,
    })
        candidates.append(make_guided_seed_program(args))
        num_random = max(0, int(args.noise_search_candidates) - 2)
        for idx in range(num_random):
            candidates.append(sample_temporal_noise_program(rng, args, f'{stage}_{idx}'))
        return candidates

    elite_parents = [dict(parent) for parent in parents[:max(1, int(args.noise_search_elites))]]
    if len(elite_parents) > 1 and int(args.noise_search_blend_children) > 0:
        for blend_idx in range(int(args.noise_search_blend_children)):
            candidates.append(blend_temporal_noise_programs(elite_parents, f'{stage}_blend_{blend_idx}'))
    for parent_idx, parent in enumerate(parents):
        for mutation_idx in range(max(1, int(args.noise_search_mutations))):
            candidates.append(sample_temporal_noise_program(rng, args, f'{stage}_{parent_idx}_{mutation_idx}', parent=parent))
    return candidates


def build_latent_search_initial_population(args, rng, direct_programs=None, replay_search_programs=None,
                                           family_prior=None, base_seed_program=None):
    population = []
    dim = max(10, int(getattr(args, 'latent_search_dim', 10)))
    if family_prior is not None:
        population = build_initial_family_population(
            args,
            rng,
            encode_program_to_latent,
            family_prior,
            base_seed_program=base_seed_program,
        )
        if population:
            inverse_seed = make_inverse_focus_seed(population[0]['code'], rng)
            population.append({
                'code': inverse_seed,
                'name': 'latent_inverse_focus_seed',
                'origin': 'inverse_focus',
                'family_id': 'inverse_focus',
                'intent': 'diversity',
                'budget_share': 0.0,
                'active_dims': [],
                'mutation_scale_overrides': {},
                'bounds_overrides': {},
                'failure_rules': [],
            })
        while len(population) < max(2, int(args.latent_search_population)):
            code = np.clip(rng.normal(0.0, 0.95, size=dim), -4.5, 4.5)
            population.append({
                'code': code,
                'name': f'latent_init_{len(population)}',
                'origin': 'random',
                'family_id': 'random',
                'intent': 'diversity',
                'budget_share': 0.0,
                'active_dims': [],
                'mutation_scale_overrides': {},
                'bounds_overrides': {},
                'failure_rules': [],
            })
        return population[:max(2, int(args.latent_search_population))]

    seed_programs = []
    if direct_programs:
        seed_programs.extend([dict(item) for item in direct_programs])
    if replay_search_programs:
        seed_programs.extend([dict(item) for item in replay_search_programs])
    seed_programs.append(make_guided_seed_program(args))
    if not seed_programs:
        seed_programs.append(sample_temporal_noise_program(rng, args, 'latent_seed'))

    for idx, program in enumerate(seed_programs):
        population.append({
            'code': encode_program_to_latent(program, args, dim=dim),
            'name': f"latent_seed_{program.get('name', idx)}",
            'origin': program.get('name', 'seed'),
        })

    while len(population) < max(2, int(args.latent_search_population)):
        if population and rng.random() < 0.60:
            parent = population[rng_randint(rng, 0, len(population))]
            code = mutate_latent_code(parent['code'], rng, mutation_scale=max(0.20, float(args.latent_search_mutation_scale)))
            origin = f"mut_{parent['origin']}"
        else:
            code = np.clip(rng.normal(0.0, 0.95, size=dim), -4.5, 4.5)
            origin = 'random'
        population.append({
            'code': code,
            'name': f'latent_init_{len(population)}',
            'origin': origin,
        })
    return population[:max(2, int(args.latent_search_population))]


def program_signature(program):
    return (
        program.get('start_t'),
        round(float(program.get('prior_blend', 0.0)), 4),
        bool(program.get('temporal_noise_enabled', False)),
        round(float(program.get('temporal_noise_scale', 0.0)), 4),
        round(float(program.get('temporal_noise_early', 0.0)), 4),
        round(float(program.get('temporal_noise_mid', 0.0)), 4),
        round(float(program.get('temporal_noise_late', 0.0)), 4),
        round(float(program.get('temporal_noise_anchor_weight', 0.0)), 4),
        round(float(program.get('temporal_noise_anchor_early', 0.0)), 4),
        round(float(program.get('temporal_noise_anchor_mid', 0.0)), 4),
        round(float(program.get('temporal_noise_anchor_late', 0.0)), 4),
        round(float(program.get('temporal_noise_conflict_early', 0.0)), 4),
        round(float(program.get('temporal_noise_conflict_mid', 0.0)), 4),
        round(float(program.get('temporal_noise_conflict_late', 0.0)), 4),
        round(float(program.get('temporal_noise_conflict_gain', 0.0)), 4),
        round(float(program.get('temporal_noise_conflict_floor', 1.0)), 4),
        round(float(program.get('temporal_noise_clip', 0.0)), 4),
    )


def choose_parent_trial(rng, parent_trials, family_prior):
    if not parent_trials:
        return None
    if family_prior is None:
        return parent_trials[rng_randint(rng, 0, len(parent_trials))]
    budget_lookup = {
        family.get('family_id'): max(1e-6, float(family.get('budget_share', 0.0)))
        for family in family_prior.get('families', [])
    }
    weights = np.asarray(
        [budget_lookup.get(trial.get('family_id'), 1.0 / max(len(parent_trials), 1)) for trial in parent_trials],
        dtype=np.float64,
    )
    if not np.isfinite(weights).all() or float(weights.sum()) <= 0.0:
        return parent_trials[rng_randint(rng, 0, len(parent_trials))]
    weights /= float(weights.sum())
    return parent_trials[int(rng.choice(len(parent_trials), p=weights))]


def maybe_pick_same_family_parent(rng, parent_trials, family_id):
    same_family = [trial for trial in parent_trials if trial.get('family_id') == family_id]
    if not same_family:
        return None
    return same_family[rng_randint(rng, 0, len(same_family))]


def latent_distance(code_a, code_b):
    if code_a is None or code_b is None:
        return float('inf')
    vec_a = np.asarray(code_a, dtype=np.float64)
    vec_b = np.asarray(code_b, dtype=np.float64)
    if vec_a.shape != vec_b.shape:
        return float('inf')
    return float(np.linalg.norm(vec_a - vec_b))


def should_inject_diversity_slot(parent_trials, threshold=0.35):
    if len(parent_trials) < 3:
        return False
    top_trials = parent_trials[:3]
    distances = []
    for idx in range(len(top_trials)):
        for jdx in range(idx + 1, len(top_trials)):
            distances.append(
                latent_distance(
                    top_trials[idx].get('latent_code'),
                    top_trials[jdx].get('latent_code'),
                )
            )
    return bool(distances) and all(dist < float(threshold) for dist in distances)


def should_request_second_local_edit(ranked_generation, args):
    if len(ranked_generation) < 2:
        return False
    top1 = ranked_generation[0]
    top2 = ranked_generation[1]
    proxy_gap = float(top1.get('proxy_score', 0.0)) - float(top2.get('proxy_score', 0.0))
    if proxy_gap < float(getattr(args, 'llm_local_edit_close_proxy_threshold', 0.05)):
        return True
    if float(top1.get('mean_balance_gap', 0.0)) > float(getattr(args, 'llm_local_edit_balance_gap_threshold', 0.18)):
        return True
    if float(top1.get('valid_ratio', 1.0)) < float(getattr(args, 'llm_local_edit_valid_ratio_threshold', 0.50)):
        return True
    return False


def build_local_edit_children(args, ranked_generation, guided_seed_program, edit_payload, edit_response,
                              encode_program_to_latent_fn, global_bounds, logger):
    if not ranked_generation:
        return [], []
    top_lookup = {str(item.get('name', '')): item for item in ranked_generation}
    reference_trial = top_lookup.get(
        str(edit_response.get('reference_program_name', ranked_generation[0].get('name', ''))),
        ranked_generation[0],
    )
    reference_program = dict(reference_trial)
    reference_code = np.asarray(reference_trial.get('latent_code', []), dtype=np.float64)
    weak_target = str(edit_response.get('weak_target', edit_payload.get('weak_target_guess', 'target_b')))
    directives = [item for item in edit_response.get('directives', []) if isinstance(item, str)]
    freeze_fields = directive_freeze_fields(directives, edit_response.get('freeze_dims', []))
    allowed_fields = []
    for directive in directives:
        for field in directive_fields(directive):
            if field not in freeze_fields and field not in allowed_fields:
                allowed_fields.append(field)
    scale_overrides = default_mutation_scale_for_fields(allowed_fields)

    children = []
    rejections = []
    seen_keys = set()
    max_children = max(1, int(getattr(args, 'llm_local_edit_max_children', 4)))
    for directive in directives[:max(1, int(getattr(args, 'llm_local_edit_max_templates', 2)))]:
        for magnitude in ('small', 'medium'):
            child_program = apply_edit_directive(
                reference_program,
                directive,
                magnitude,
                global_bounds,
                weak_target=weak_target,
            )
            child_program['name'] = f"llm_{directive}_{magnitude}_{reference_trial.get('name', 'ref')}"
            child_program['stage'] = 'latent_local_edit'
            child_code = encode_program_to_latent_fn(
                child_program,
                args,
                dim=max(10, int(args.latent_search_dim)),
            )
            accepted, reasons = filter_local_edit_candidate(
                reference_program,
                child_program,
                reference_code,
                child_code,
                l2_threshold=float(getattr(args, 'llm_local_edit_l2_threshold', 1.25)),
            )
            child_key = tuple(round(float(x), 5) for x in child_code.tolist())
            if not accepted or child_key in seen_keys:
                rejections.append({
                    'reference_program_name': reference_trial.get('name'),
                    'directive': directive,
                    'magnitude': magnitude,
                    'reasons': list(reasons) if accepted is False else ['duplicate_child'],
                })
                continue
            seen_keys.add(child_key)
            children.append({
                'code': child_code,
                'name': child_program['name'],
                'origin': f"llm_local_edit:{reference_trial.get('name', 'ref')}",
                'family_id': 'llm_local_edit',
                'intent': directive,
                'budget_share': 0.0,
                'active_dims': list(allowed_fields),
                'mutation_scale_overrides': deepcopy(scale_overrides),
                'bounds_overrides': {},
                'freeze_dims': list(freeze_fields),
                'llm_reference_program_name': reference_trial.get('name'),
                'llm_directive': directive,
                'llm_magnitude': magnitude,
                'llm_weak_target': weak_target,
            })
            if len(children) >= max_children:
                break
        if len(children) >= max_children:
            break
    if logger is not None and children:
        logger.info(
            "[SMAN8 LocalEdit] reference=%s directives=%s accepted=%d rejected=%d",
            reference_trial.get('name'),
            directives,
            len(children),
            len(rejections),
        )
    return children, rejections


def run_local_edit_call(args, pair_summary, ranked_generation, guided_seed_program, encode_program_to_latent_fn,
                        global_bounds, logger, llm_meta, call_stage):
    if not ranked_generation:
        return [], None
    edit_payload = build_local_edit_payload(
        pair_summary,
        ranked_generation,
        guided_seed_program,
        topk=max(1, int(getattr(args, 'llm_local_edit_topk', 2))),
    )
    raw, parsed, error = call_local_edit(
        edit_payload,
        logger=logger,
        model=getattr(args, 'llm_model', None),
        timeout=int(getattr(args, 'llm_timeout', 180)),
        max_retries=int(getattr(args, 'llm_retries', 2)),
        retry_backoff=float(getattr(args, 'llm_retry_backoff', 2.0)),
    )
    children, rejections = build_local_edit_children(
        args,
        ranked_generation,
        guided_seed_program,
        edit_payload,
        parsed,
        encode_program_to_latent_fn,
        global_bounds,
        logger,
    )
    llm_meta['llm_local_edit_payloads'].append({'stage': call_stage, 'payload': edit_payload})
    llm_meta['llm_local_edit_raw'].append({'stage': call_stage, 'raw': raw})
    llm_meta['llm_local_edit_calls'].append({'stage': call_stage, 'response': parsed})
    llm_meta['llm_local_edit_errors'].append({'stage': call_stage, 'error': error})
    llm_meta['llm_local_edit_rejections'].extend([
        dict(item, stage=call_stage) for item in rejections
    ])
    return children, parsed


def run_late_sparse_docking_probe(model, data_1, data_2, args, config, base_rotation_1, base_translation_1,
                                  sman_config, prior_pos, reference_atom_prior, target_atom_count,
                                  dock_ctx, chem_balance, logger, ranked_generation):
    if not ranked_generation or int(getattr(args, 'llm_sparse_docking_probe', 0)) <= 0:
        return ranked_generation, []
    topk = min(int(getattr(args, 'llm_sparse_docking_probe', 0)), len(ranked_generation))
    if topk <= 0:
        return ranked_generation, []
    probe_records = []
    refreshed = []
    original = {
        'evo_feedback_samples': int(getattr(args, 'evo_feedback_samples', 1)),
        'evo_feedback_topk': int(getattr(args, 'evo_feedback_topk', 1)),
        'evo_feedback_rerank_topk': int(getattr(args, 'evo_feedback_rerank_topk', 0)),
        'evo_feedback_probe_modes': str(getattr(args, 'evo_feedback_probe_modes', 'score_only')),
        'evo_feedback_score_weight': float(getattr(args, 'evo_feedback_score_weight', 0.0)),
        'evo_feedback_min_weight': float(getattr(args, 'evo_feedback_min_weight', 0.0)),
        'evo_feedback_dock_weight': float(getattr(args, 'evo_feedback_dock_weight', 0.0)),
        'evo_feedback_exhaustiveness': int(getattr(args, 'evo_feedback_exhaustiveness', 1)),
    }
    args.evo_feedback_samples = 1
    args.evo_feedback_topk = 1
    args.evo_feedback_rerank_topk = 1
    args.evo_feedback_probe_modes = 'score_only'
    args.evo_feedback_score_weight = float(getattr(args, 'llm_sparse_docking_score_weight', 0.10))
    args.evo_feedback_min_weight = 0.0
    args.evo_feedback_dock_weight = 0.0
    args.evo_feedback_exhaustiveness = int(getattr(args, 'llm_sparse_docking_exhaustiveness', 4))
    try:
        for idx, trial in enumerate(ranked_generation):
            enriched = dict(trial)
            if idx < topk:
                feedback = evaluate_program_with_candidate_feedback(
                    model, data_1, data_2, 1, args, config, base_rotation_1,
                    base_translation_1, sman_config, prior_pos, reference_atom_prior,
                    target_atom_count, dict(trial), dock_ctx, chem_balance, logger,
                    round_name=f"sparse_probe_{idx}",
                    cache={},
                )
                sparse_bonus = float(getattr(args, 'llm_sparse_docking_bonus_weight', 0.10)) * float(
                    feedback.get('candidate_feedback_mean_score_proxy', 0.0)
                )
                enriched['proxy_score'] = float(enriched.get('proxy_score', 0.0)) + sparse_bonus
                enriched['sparse_probe_score_proxy'] = float(feedback.get('candidate_feedback_mean_score_proxy', 0.0))
                probe_records.append({
                    'program_name': trial.get('name'),
                    'score_proxy': float(feedback.get('candidate_feedback_mean_score_proxy', 0.0)),
                    'bonus': sparse_bonus,
                })
            refreshed.append(enriched)
    finally:
        for key, value in original.items():
            setattr(args, key, value)
    refreshed = sorted(refreshed, key=lambda item: float(item.get('proxy_score', -1e9)), reverse=True)
    return refreshed, probe_records


def build_gen0_family_review_payload(args, ranked_generation, family_prior):
    review_families = []
    family_ids = [family.get('family_id') for family in family_prior.get('families', [])]
    for family_id in family_ids:
        family_trials = [trial for trial in ranked_generation if trial.get('family_id') == family_id]
        if not family_trials:
            continue
        best_trial = family_trials[0]
        review_families.append({
            'family_id': family_id,
            'gen0_budget_used': len(family_trials),
            'best_program': {
                'program_name': best_trial.get('name'),
                'proxy_score': float(best_trial.get('proxy_score', 0.0)),
                'best_score': float(best_trial.get('best_score', 0.0)),
                'top_mean_score': float(best_trial.get('top_mean_score', 0.0)),
                'valid_ratio': float(best_trial.get('valid_ratio', 0.0)),
                'mean_qed': float(best_trial.get('mean_qed', 0.0)),
                'mean_sa': float(best_trial.get('mean_sa', 0.0)),
                'mean_chem_balance': float(best_trial.get('mean_chem_balance', 0.0)),
                'mean_balance_gap': float(best_trial.get('mean_balance_gap', 0.0)),
                'mean_disagreement': float(best_trial.get('mean_disagreement', 0.0)),
                'estimated_worst_delta': -float(best_trial.get('best_score', 0.0)),
                'seed_program': {
                    key: best_trial.get(key)
                    for key in (
                        'start_t',
                        'prior_blend',
                        'temporal_noise_scale',
                        'temporal_noise_early',
                        'temporal_noise_mid',
                        'temporal_noise_late',
                        'temporal_noise_anchor_weight',
                        'temporal_noise_anchor_early',
                        'temporal_noise_anchor_mid',
                        'temporal_noise_anchor_late',
                        'temporal_noise_conflict_early',
                        'temporal_noise_conflict_mid',
                        'temporal_noise_conflict_late',
                        'temporal_noise_conflict_gain',
                        'temporal_noise_conflict_floor',
                        'temporal_noise_clip',
                    )
                },
            },
        })
    weak_target = 'target_b'
    if review_families:
        rescue_a = max((item['best_program']['proxy_score'] for item in review_families if 'rescue_a' in item['family_id']), default=-1e9)
        rescue_b = max((item['best_program']['proxy_score'] for item in review_families if 'rescue_b' in item['family_id']), default=-1e9)
        weak_target = 'target_a' if rescue_b > rescue_a else 'target_b'
    return {
        'schema_name': 'sman7_gen0_review_v1',
        'pair_id': f'{getattr(args, "_idx1", "x")}_{getattr(args, "_idx2", "y")}',
        'target_status': {
            'weak_target_guess': weak_target,
            'overall_mode': str(family_prior.get('global_policy', {}).get('recommended_search_emphasis', 'balanced_bottleneck')),
        },
        'families': review_families,
    }


def load_replay_search_programs(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError('replay search programs must be a non-empty list')
    programs = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f'replay search program #{idx} must be a dict')
        program = dict(item)
        program.setdefault('name', f'replay_{idx}')
        program.setdefault('stage', 'explore')
        programs.append(program)
    return programs


def load_direct_programs(json_path):
    return [dict(program) for program in load_replay_search_programs(json_path)]


def empty_docking_metrics():
    return {
        'score_only_proxy': 0.0,
        'score_only_1': None,
        'score_only_2': None,
        'minimize_proxy': 0.0,
        'minimize_1': None,
        'minimize_2': None,
        'dock_proxy': 0.0,
        'dock_1': None,
        'dock_2': None,
        'probe_idx': None,
        'composite_proxy': 0.0,
    }


def dedupe_programs(programs, limit=None):
    unique = []
    seen = set()
    for program in programs:
        signature = program_signature(program)
        if signature in seen:
            continue
        seen.add(signature)
        unique.append(program)
        if limit is not None and len(unique) >= int(limit):
            break
    return unique


def compute_topk_molecule_feedback(dock_ctx, gen_mols, ranked_items, topk=3, probe_topk=1,
                                   exhaustiveness=1, probe_modes=('score_only',),
                                   score_weight=0.20, min_weight=0.30, dock_weight=0.20,
                                   vina_seed=0):
    if not ranked_items or topk <= 0:
        return {
            'molecule_feedback': 0.0,
            'molecule_feedback_mean_selection': 0.0,
            'molecule_feedback_best_selection': 0.0,
            'molecule_feedback_mean_chem': 0.0,
            'molecule_feedback_mean_qed': 0.0,
            'molecule_feedback_mean_sa': 0.0,
            'molecule_feedback_score_proxy': 0.0,
            'molecule_feedback_min_proxy': 0.0,
            'molecule_feedback_dock_proxy': 0.0,
        }

    shortlisted = ranked_items[:max(1, min(int(topk), len(ranked_items)))]
    metas = [meta for _, meta in shortlisted]
    mean_selection = float(np.mean([float(meta.get('selection_score', 0.0)) for meta in metas]))
    best_selection = float(metas[0].get('selection_score', 0.0))
    mean_chem = float(np.mean([float(meta.get('chem_balance_score', 0.0)) for meta in metas]))
    mean_qed = float(np.mean([float(meta.get('qed', 0.0)) for meta in metas]))
    mean_sa = float(np.mean([float(meta.get('sa', 0.0)) for meta in metas]))

    dock_metrics = empty_docking_metrics()
    probe_modes = tuple(mode for mode in probe_modes if mode)
    if probe_modes and int(probe_topk) > 0:
        dock_metrics = score_noise_program_docking_proxy(
            dock_ctx,
            gen_mols,
            ranked_items=shortlisted,
            topk=min(int(probe_topk), len(shortlisted)),
            exhaustiveness=exhaustiveness,
            probe_modes=probe_modes,
            vina_seed=vina_seed,
        )

    molecule_feedback = (
        0.60 * mean_selection
        + 0.40 * best_selection
        + 0.35 * mean_chem
        + 0.12 * mean_qed
        + 0.10 * mean_sa
        + float(score_weight) * float(dock_metrics.get('score_only_proxy', 0.0))
        + float(min_weight) * float(dock_metrics.get('minimize_proxy', 0.0))
        + float(dock_weight) * float(dock_metrics.get('dock_proxy', 0.0))
    )

    return {
        'molecule_feedback': float(molecule_feedback),
        'molecule_feedback_mean_selection': mean_selection,
        'molecule_feedback_best_selection': best_selection,
        'molecule_feedback_mean_chem': mean_chem,
        'molecule_feedback_mean_qed': mean_qed,
        'molecule_feedback_mean_sa': mean_sa,
        'molecule_feedback_score_proxy': float(dock_metrics.get('score_only_proxy', 0.0)),
        'molecule_feedback_min_proxy': float(dock_metrics.get('minimize_proxy', 0.0)),
        'molecule_feedback_dock_proxy': float(dock_metrics.get('dock_proxy', 0.0)),
    }


def build_evolution_initial_population(args, rng, direct_programs=None, replay_search_programs=None):
    population = []
    if direct_programs is not None:
        population.extend(dict(program) for program in direct_programs)
    if replay_search_programs is not None:
        population.extend(dict(program) for program in replay_search_programs)
    if not population:
        if args.skip_noise_search:
            population.extend(build_temporal_noise_candidates(args, rng, parents=None, stage='baseline')[:1])
        else:
            population.extend(build_temporal_noise_candidates(args, rng, parents=None, stage='evo0'))
    else:
        population.append(make_guided_seed_program(args))
    population = dedupe_programs(population)
    target_size = max(1, int(args.evo_population))
    filler_idx = 0
    while len(population) < target_size:
        population.append(sample_temporal_noise_program(rng, args, f'evo_seed_{filler_idx}'))
        population = dedupe_programs(population)
        filler_idx += 1
    return population[:target_size]


def build_evolution_next_population(args, rng, generation_idx, parent_trials):
    population_size = max(1, int(args.evo_population))
    elite_keep = max(1, int(args.evo_elites))
    random_inject = max(0, int(args.evo_random_inject))
    blend_children = max(0, int(args.noise_search_blend_children))
    parents = [dict(parent) for parent in parent_trials[:max(1, int(args.evo_parent_pool))]]
    if not parents:
        return build_evolution_initial_population(args, rng)

    next_population = []
    for elite_idx, parent in enumerate(parents[:elite_keep]):
        kept = dict(parent)
        kept['name'] = f'evo{generation_idx}_elite_{elite_idx}'
        kept['stage'] = 'evolve_keep'
        next_population.append(kept)

    if len(parents) > 1 and blend_children > 0:
        for blend_idx in range(blend_children):
            next_population.append(
                blend_temporal_noise_programs(parents[:elite_keep], f'evo{generation_idx}_blend_{blend_idx}')
            )

    mutation_temperature = max(
        0.25,
        float(args.evo_mutation_temperature) * (float(args.evo_mutation_decay) ** max(0, generation_idx - 1)),
    )
    mutation_budget = max(0, population_size - len(next_population) - random_inject)
    mutation_target_size = len(next_population) + mutation_budget
    mut_idx = 0
    while len(next_population) < mutation_target_size and mut_idx < mutation_budget:
        parent = parents[mut_idx % len(parents)]
        next_population.append(
            sample_temporal_noise_program(
                rng, args, f'evo{generation_idx}_mut_{mut_idx}', parent=parent, temperature=mutation_temperature
            )
        )
        mut_idx += 1

    for rand_idx in range(random_inject):
        next_population.append(sample_temporal_noise_program(rng, args, f'evo{generation_idx}_rand_{rand_idx}'))

    next_population = dedupe_programs(next_population)
    filler_idx = 0
    while len(next_population) < population_size:
        next_population.append(sample_temporal_noise_program(rng, args, f'evo{generation_idx}_fill_{filler_idx}'))
        next_population = dedupe_programs(next_population)
        filler_idx += 1
    return next_population[:population_size]


def evaluate_noise_program_trial(model, data_1, data_2, requested_num_samples, args, config, base_rotation_1,
                                 base_translation_1, sman_config, prior_pos, reference_atom_prior,
                                 target_atom_count, program, dock_ctx, chem_balance, probe_modes,
                                 logger, cache, round_name):
    signature = program_signature(program)
    use_docking = True
    if cache is not None and signature in cache:
        cached = dict(cache[signature])
        cached['round_name'] = round_name
        logger.info(
            f"[SMAN3 Search] stage={round_name} cached program={program['name']} proxy={cached['proxy_score']:.4f} "
            f"best={cached['best_score']:.4f} valid={cached['valid_ratio']:.3f}"
        )
        return cached

    proxy_samples = min(int(args.noise_search_samples), requested_num_samples)
    logger.info(
        f"[SMAN3 Search] stage={round_name} evaluating program={program['name']} "
        f"samples={proxy_samples} start_t={program['start_t']} prior_blend={program['prior_blend']:.3f} "
        f"scale={program.get('temporal_noise_scale', 0.0):.4f} anchor_w={program.get('temporal_noise_anchor_weight', 0.0):.3f}"
    )
    pred_pos_s, pred_v_s, _, _, _, _, _, _ = run_sman3_program(
        model, data_1, data_2, proxy_samples,
        batch_size=min(args.batch_size, max(1, proxy_samples)),
        device=args.device,
        config=config,
        base_rotation_1=base_rotation_1,
        base_translation_1=base_translation_1,
        base_sman_config=sman_config,
        prior_pos=prior_pos,
        prior_v=None if reference_atom_prior is None else reference_atom_prior['prior_v'].to(args.device),
        prior_num_atoms=target_atom_count,
        program=program,
    )
    gen_mols_s, n_recon_s, n_complete_s, _ = reconstruct_generated_mols(pred_pos_s, pred_v_s)
    proxy_metrics, ranked_s = score_noise_program_proxy(
        model, data_1, data_2, pred_pos_s, pred_v_s, gen_mols_s, args.device,
        topk=args.noise_search_topk,
        target_atom_count=target_atom_count,
        chem_balance=chem_balance,
    )
    docking_metrics = empty_docking_metrics()
    if use_docking:
        docking_metrics = score_noise_program_docking_proxy(
            dock_ctx, gen_mols_s, ranked_s,
            topk=args.noise_search_vina_topk,
            exhaustiveness=args.noise_search_vina_exhaustiveness,
            probe_modes=probe_modes,
            vina_seed=args.vina_seed,
        )
    molecule_feedback = compute_topk_molecule_feedback(
        dock_ctx,
        gen_mols_s,
        ranked_s,
        topk=args.molecule_feedback_topk,
        probe_topk=args.molecule_feedback_vina_topk,
        exhaustiveness=args.molecule_feedback_exhaustiveness,
        probe_modes=tuple(mode.strip() for mode in args.molecule_feedback_probe_modes.split(',') if mode.strip()),
        score_weight=args.molecule_feedback_score_weight,
        min_weight=args.molecule_feedback_min_weight,
        dock_weight=args.molecule_feedback_dock_weight,
        vina_seed=args.vina_seed,
    ) if bool(args.use_molecule_feedback) else {
        'molecule_feedback': 0.0,
        'molecule_feedback_mean_selection': 0.0,
        'molecule_feedback_best_selection': 0.0,
        'molecule_feedback_mean_chem': 0.0,
        'molecule_feedback_mean_qed': 0.0,
        'molecule_feedback_mean_sa': 0.0,
        'molecule_feedback_score_proxy': 0.0,
        'molecule_feedback_min_proxy': 0.0,
        'molecule_feedback_dock_proxy': 0.0,
    }
    trial = dict(program)
    trial.update(proxy_metrics)
    trial.update(docking_metrics)
    trial.update(molecule_feedback)
    trial['signature'] = signature
    trial['model_proxy_score'] = float(proxy_metrics['proxy_score'])
    composite_proxy, scale_penalty, late_penalty = combine_search_objective(program, proxy_metrics, docking_metrics, args)
    composite_proxy += float(args.molecule_feedback_weight) * float(molecule_feedback.get('molecule_feedback', 0.0))
    trial['scale_penalty'] = scale_penalty
    trial['late_penalty'] = late_penalty
    trial['proxy_score'] = composite_proxy
    trial['round_name'] = round_name
    trial['n_recon'] = int(n_recon_s)
    trial['n_complete'] = int(n_complete_s)
    trial['top_indices'] = [idx for idx, _ in ranked_s[:max(1, min(args.noise_search_topk, len(ranked_s)))]]
    logger.info(
        f"[SMAN3 Search] stage={round_name} program={program['name']} proxy={trial['proxy_score']:.4f} "
        f"best={trial['best_score']:.4f} valid={trial['valid_ratio']:.3f} top_mean={trial['top_mean_score']:.4f} "
        f"score_proxy={trial['score_only_proxy']:.4f} min_proxy={trial['minimize_proxy']:.4f} "
        f"dock_proxy={trial['dock_proxy']:.4f} mol_fb={trial.get('molecule_feedback', 0.0):.4f} "
        f"scale_pen={trial['scale_penalty']:.4f}"
    )
    if cache is not None:
        cache[signature] = dict(trial)
    return trial


def evaluate_program_with_candidate_feedback(model, data_1, data_2, requested_num_samples, args, config, base_rotation_1,
                                             base_translation_1, sman_config, prior_pos, reference_atom_prior,
                                             target_atom_count, program, dock_ctx, chem_balance, logger,
                                             round_name, cache=None):
    signature = program_signature(program)
    if cache is not None and signature in cache:
        cached = dict(cache[signature])
        cached['round_name'] = round_name
        logger.info(
            f"[SMAN3 EvoFeedback] stage={round_name} cached program={program['name']} "
            f"feedback={cached['candidate_feedback']:.4f}"
        )
        return cached

    feedback_samples = max(1, int(args.evo_feedback_samples))
    logger.info(
        f"[SMAN3 EvoFeedback] stage={round_name} probing program={program['name']} "
        f"samples={feedback_samples} topk={int(args.evo_feedback_topk)}"
    )
    pred_pos_s, pred_v_s, _, _, _, _, _, _ = run_sman3_program(
        model, data_1, data_2, feedback_samples,
        batch_size=min(args.batch_size, max(1, feedback_samples)),
        device=args.device,
        config=config,
        base_rotation_1=base_rotation_1,
        base_translation_1=base_translation_1,
        base_sman_config=sman_config,
        prior_pos=prior_pos,
        prior_v=None if reference_atom_prior is None else reference_atom_prior['prior_v'].to(args.device),
        prior_num_atoms=target_atom_count,
        program=program,
    )
    gen_mols_s, _, _, _ = reconstruct_generated_mols(pred_pos_s, pred_v_s)
    candidate_ranking = rank_sman_candidates(
        model, data_1, data_2, pred_pos_s, pred_v_s, gen_mols_s, args.device,
        batch_size=max(1, min(8, feedback_samples)),
        target_atom_count=target_atom_count,
        chem_balance=chem_balance,
    )
    reranked_candidates = []
    final_candidates = candidate_ranking
    feedback_probe_modes = tuple(
        mode.strip() for mode in str(args.evo_feedback_probe_modes).split(',') if mode.strip()
    )
    if int(args.evo_feedback_rerank_topk) > 0 and candidate_ranking:
        final_candidates, reranked_candidates = rerank_generated_candidates_with_docking(
            dock_ctx,
            gen_mols_s,
            candidate_ranking,
            topk=args.evo_feedback_rerank_topk,
            exhaustiveness=args.evo_feedback_exhaustiveness,
            probe_modes=feedback_probe_modes,
            score_weight=args.evo_feedback_score_weight,
            min_weight=args.evo_feedback_min_weight,
            dock_weight=args.evo_feedback_dock_weight,
            vina_seed=args.vina_seed,
            chem_balance=chem_balance,
        )

    feedback = summarize_candidate_feedback(
        final_candidates,
        topk=args.evo_feedback_topk,
        score_key='rerank_score',
    )
    feedback['round_name'] = round_name
    feedback['candidate_feedback_reranked_count'] = len(reranked_candidates)
    feedback['candidate_feedback_total_candidates'] = len(candidate_ranking)
    logger.info(
        f"[SMAN3 EvoFeedback] stage={round_name} program={program['name']} "
        f"feedback={feedback['candidate_feedback']:.4f} "
        f"best={feedback['candidate_feedback_best_score']:.4f} "
        f"qed={feedback['candidate_feedback_mean_qed']:.3f} "
        f"sa={feedback['candidate_feedback_mean_sa']:.3f}"
    )
    if cache is not None:
        cache[signature] = dict(feedback)
    return feedback


def run_evolution_program_search(model, data_1, data_2, requested_num_samples, args, config, base_rotation_1,
                                 base_translation_1, sman_config, prior_pos, reference_atom_prior,
                                 target_atom_count, dock_ctx, chem_balance, probe_modes, logger,
                                 direct_programs=None, replay_search_programs=None, rng=None):
    rng = np.random.RandomState(0) if rng is None else rng
    population = build_evolution_initial_population(
        args, rng, direct_programs=direct_programs, replay_search_programs=replay_search_programs
    )
    generations = max(1, int(args.evo_generations))
    search_trials = []
    search_signatures = set()
    unique_trials = {}
    feedback_cache = {}
    best_program = None
    best_proxy = -1e9

    for generation_idx in range(generations):
        round_name = f'evo_gen{generation_idx}'
        generation_trials = []
        for program in population[:max(1, int(args.evo_population))]:
            trial = evaluate_noise_program_trial(
                model, data_1, data_2, requested_num_samples, args, config, base_rotation_1,
                base_translation_1, sman_config, prior_pos, reference_atom_prior,
                target_atom_count, program, dock_ctx, chem_balance, probe_modes, logger,
                cache=unique_trials, round_name=round_name,
            )
            signature = trial['signature']
            if signature not in search_signatures:
                search_trials.append(dict(trial))
                search_signatures.add(signature)
            generation_trials.append(dict(trial))
            if float(trial['proxy_score']) > float(best_proxy):
                best_proxy = float(trial['proxy_score'])
                best_program = dict(program)

        ranked_generation = sorted(generation_trials, key=lambda item: item['proxy_score'], reverse=True)
        feedback_topm = max(0, int(args.evo_feedback_topm))
        if feedback_topm > 0 and ranked_generation:
            feedback_candidates = select_final_program_trials(
                ranked_generation,
                topk=min(feedback_topm, len(ranked_generation)),
                selection_mode=args.evo_feedback_selection_mode,
            )
            feedback_by_signature = {}
            for candidate in feedback_candidates:
                feedback = evaluate_program_with_candidate_feedback(
                    model, data_1, data_2, requested_num_samples, args, config, base_rotation_1,
                    base_translation_1, sman_config, prior_pos, reference_atom_prior,
                    target_atom_count, dict(candidate), dock_ctx, chem_balance, logger,
                    round_name=f'{round_name}_topk', cache=feedback_cache,
                )
                feedback_by_signature[program_signature(candidate)] = feedback

            refreshed_generation = []
            for trial in generation_trials:
                signature = trial['signature']
                enriched = dict(trial)
                if signature in feedback_by_signature:
                    feedback = feedback_by_signature[signature]
                    enriched.update(feedback)
                    enriched['proxy_score'] = float(enriched['proxy_score']) + (
                        float(args.evo_feedback_weight) * float(feedback.get('candidate_feedback', 0.0))
                    )
                refreshed_generation.append(enriched)
                if signature in unique_trials:
                    unique_trials[signature] = dict(enriched)
                if float(enriched['proxy_score']) > float(best_proxy):
                    best_proxy = float(enriched['proxy_score'])
                    best_program = dict(enriched)
            generation_trials = refreshed_generation
            ranked_generation = sorted(generation_trials, key=lambda item: item['proxy_score'], reverse=True)

        if ranked_generation:
            logger.info(
                f"[SMAN3 Evolution] generation={generation_idx} leader="
                f"{[(item['name'], round(float(item['proxy_score']), 4)) for item in ranked_generation[:min(3, len(ranked_generation))]]}"
            )
        if generation_idx + 1 >= generations:
            continue

        parent_trials = select_final_program_trials(
            ranked_generation,
            topk=max(int(args.evo_parent_pool), int(args.evo_elites)),
            selection_mode=args.noise_search_program_selection,
        )
        parent_trials = [trial for trial in parent_trials if trial.get('temporal_noise_enabled', False)]
        if not parent_trials:
            parent_trials = [trial for trial in ranked_generation if trial.get('temporal_noise_enabled', False)][
                :max(1, int(args.evo_parent_pool))
            ]
        population = build_evolution_next_population(args, rng, generation_idx + 1, parent_trials)

    search_trials = list(unique_trials.values())
    ranked_trials = sorted(search_trials, key=lambda item: item['proxy_score'], reverse=True)
    return search_trials, ranked_trials, best_program, best_proxy


def run_latent_program_search(model, data_1, data_2, requested_num_samples, args, config, base_rotation_1,
                              base_translation_1, sman_config, prior_pos, reference_atom_prior,
                              target_atom_count, dock_ctx, chem_balance, probe_modes, logger,
                              direct_programs=None, replay_search_programs=None, rng=None):
    rng = np.random.RandomState(0) if rng is None else rng
    generations = max(1, int(args.latent_search_generations))
    population_size = max(2, int(args.latent_search_population))
    elites = max(1, min(int(args.latent_search_elites), population_size))
    parent_pool_size = max(elites, int(args.latent_search_parent_pool))
    proxy_requested_num_samples = max(1, min(int(args.latent_search_eval_samples), requested_num_samples))
    mutation_scale = max(0.05, float(args.latent_search_mutation_scale))
    mutation_decay = float(args.latent_search_mutation_decay)
    global_bounds = latent_program_global_bounds(args)
    guided_seed_program = make_guided_seed_program(args)
    secondary_reference_program = dict(direct_programs[0]) if direct_programs else None
    llm_meta = {
        'llm_pair_summary': None,
        'llm_family_prior_raw': None,
        'llm_family_prior': None,
        'llm_family_prior_error': None,
        'llm_gen0_review': None,
        'llm_gen0_critic_raw': None,
        'llm_gen0_critic': None,
        'llm_gen0_critic_error': None,
        'llm_local_edit_payloads': [],
        'llm_local_edit_raw': [],
        'llm_local_edit_calls': [],
        'llm_local_edit_errors': [],
        'llm_local_edit_rejections': [],
        'llm_sparse_probe': [],
        'guided_seed_program': deepcopy(guided_seed_program),
        'secondary_reference_program': deepcopy(secondary_reference_program),
    }
    llm_enabled = bool(getattr(args, 'enable_llm_local_edit_prior', False) or getattr(args, 'llm_prior_enabled', False))
    pair_summary = None
    if llm_enabled:
        pair_summary = build_pair_summary(
            args,
            pair_id=f'{getattr(args, "_idx1", "x")}_{getattr(args, "_idx2", "y")}',
            synergy_idx=int(args.synergy_idx),
            reference_stats=getattr(args, '_reference_stats', None),
            target_atom_count=target_atom_count,
            base_seed_program=guided_seed_program,
            bounds=global_bounds,
        )
        llm_meta['llm_pair_summary'] = pair_summary
    population = build_latent_search_initial_population(
        args,
        rng,
        direct_programs=direct_programs,
        replay_search_programs=replay_search_programs,
    )
    unique_trials = {}
    search_trials = []
    search_signatures = set()
    best_program = None
    best_proxy = -1e9
    llm_call_count = 0
    max_llm_calls = 2 if bool(getattr(args, 'llm_local_edit_allow_second_call', False)) else 1

    for generation_idx in range(generations):
        round_name = f'latent_gen{generation_idx}'
        generation_trials = []
        for member_idx, member in enumerate(population[:population_size]):
            latent_code = np.asarray(member['code'], dtype=np.float64)
            program = decode_latent_program(
                latent_code, args,
                name=f"{member.get('name', 'latent')}_g{generation_idx}_{member_idx}",
                stage=round_name,
            )
            trial = evaluate_noise_program_trial(
                model, data_1, data_2, proxy_requested_num_samples, args, config, base_rotation_1,
                base_translation_1, sman_config, prior_pos, reference_atom_prior,
                target_atom_count, program, dock_ctx, chem_balance, probe_modes, logger,
                cache=unique_trials, round_name=round_name,
            )
            trial = dict(trial)
            trial['latent_code'] = [float(x) for x in latent_code.tolist()]
            trial['latent_origin'] = member.get('origin', 'latent')
            trial['latent_generation'] = generation_idx
            trial['latent_member_index'] = member_idx
            trial['family_id'] = member.get('family_id', member.get('origin', 'latent'))
            trial['intent'] = member.get('intent', 'balanced')
            trial['budget_share'] = float(member.get('budget_share', 0.0))
            trial['active_dims'] = list(member.get('active_dims', []))
            trial['mutation_scale_overrides'] = deepcopy(member.get('mutation_scale_overrides', {}))
            trial['bounds_overrides'] = deepcopy(member.get('bounds_overrides', {}))
            trial['freeze_dims'] = list(member.get('freeze_dims', []))
            signature = trial['signature']
            unique_trials[signature] = dict(trial)
            if signature not in search_signatures:
                search_trials.append(dict(trial))
                search_signatures.add(signature)
            generation_trials.append(trial)
            if float(trial['proxy_score']) > float(best_proxy):
                best_proxy = float(trial['proxy_score'])
                best_program = dict(program)

        ranked_generation = sorted(generation_trials, key=lambda item: item['proxy_score'], reverse=True)
        if ranked_generation:
            logger.info(
                f"[SMAN8 LocalEdit] generation={generation_idx} leader="
                f"{[(item['name'], round(float(item['proxy_score']), 4)) for item in ranked_generation[:min(3, len(ranked_generation))]]}"
            )
        if generation_idx + 1 >= generations:
            if int(getattr(args, 'llm_sparse_docking_probe', 0)) > 0 and ranked_generation:
                ranked_generation, probe_records = run_late_sparse_docking_probe(
                    model, data_1, data_2, args, config, base_rotation_1, base_translation_1,
                    sman_config, prior_pos, reference_atom_prior, target_atom_count,
                    dock_ctx, chem_balance, logger, ranked_generation,
                )
                llm_meta['llm_sparse_probe'] = list(probe_records)
                for trial in ranked_generation[:min(len(ranked_generation), int(getattr(args, 'llm_sparse_docking_probe', 0)))]:
                    signature = trial.get('signature')
                    if signature in unique_trials:
                        unique_trials[signature] = dict(trial)
            continue

        parent_trials = select_final_program_trials(
            ranked_generation,
            topk=min(parent_pool_size, len(ranked_generation)),
            selection_mode=getattr(args, 'latent_search_selection_mode', args.noise_search_program_selection),
        )
        if not parent_trials:
            parent_trials = ranked_generation[:parent_pool_size]
        llm_children = []
        if llm_enabled and pair_summary is not None and llm_call_count < max_llm_calls:
            should_call = generation_idx == 0 or should_request_second_local_edit(ranked_generation, args)
            if should_call:
                call_stage = 'gen0' if generation_idx == 0 else f'gen{generation_idx}'
                llm_children, llm_response = run_local_edit_call(
                    args,
                    pair_summary,
                    ranked_generation,
                    guided_seed_program,
                    encode_program_to_latent,
                    global_bounds,
                    logger,
                    llm_meta,
                    call_stage,
                )
                llm_call_count += 1
                if generation_idx == 0:
                    llm_meta['llm_gen0_review'] = llm_meta['llm_local_edit_payloads'][-1]['payload']
                    llm_meta['llm_gen0_critic_raw'] = llm_meta['llm_local_edit_raw'][-1]['raw']
                    llm_meta['llm_gen0_critic'] = llm_response
                    llm_meta['llm_gen0_critic_error'] = llm_meta['llm_local_edit_errors'][-1]['error']
        diversity_quota = 1 if should_inject_diversity_slot(parent_trials, threshold=float(getattr(args, 'llm_local_edit_diversity_threshold', 0.35))) else 0
        llm_quota = min(
            len(llm_children),
            max(0, int(getattr(args, 'llm_local_edit_generation_quota', max(1, population_size // 4)))),
        )
        elite_quota = min(elites, max(1, population_size - llm_quota - diversity_quota))
        next_population = []
        seen_codes = set()
        for elite_trial in parent_trials[:elite_quota]:
            elite_code = tuple(round(float(x), 5) for x in elite_trial.get('latent_code', []))
            if elite_code and elite_code not in seen_codes:
                seen_codes.add(elite_code)
                next_population.append({
                    'code': np.asarray(elite_trial['latent_code'], dtype=np.float64),
                    'name': elite_trial['name'],
                    'origin': elite_trial.get('latent_origin', 'elite'),
                    'family_id': elite_trial.get('family_id', elite_trial.get('latent_origin', 'elite')),
                    'intent': elite_trial.get('intent', 'balanced'),
                    'budget_share': float(elite_trial.get('budget_share', 0.0)),
                    'active_dims': list(elite_trial.get('active_dims', [])),
                    'mutation_scale_overrides': deepcopy(elite_trial.get('mutation_scale_overrides', {})),
                    'bounds_overrides': deepcopy(elite_trial.get('bounds_overrides', {})),
                    'freeze_dims': list(elite_trial.get('freeze_dims', [])),
                })
        for child in llm_children[:llm_quota]:
            child_key = tuple(round(float(x), 5) for x in np.asarray(child['code'], dtype=np.float64).tolist())
            if child_key in seen_codes:
                continue
            seen_codes.add(child_key)
            next_population.append(deepcopy(child))

        numeric_target = max(len(next_population), population_size - diversity_quota)
        while len(next_population) < numeric_target:
            parent_a = choose_parent_trial(rng, parent_trials, None)
            if parent_a is None:
                break
            child_code = np.asarray(parent_a.get('latent_code', []), dtype=np.float64)
            origin = parent_a.get('name', 'mut')
            child_family_id = parent_a.get('family_id', 'latent')
            child_intent = parent_a.get('intent', 'balanced')
            active_dims = list(parent_a.get('active_dims', []))
            mutation_scale_overrides = deepcopy(parent_a.get('mutation_scale_overrides', {}))
            bounds_overrides = deepcopy(parent_a.get('bounds_overrides', {}))
            freeze_dims = list(parent_a.get('freeze_dims', []))
            if len(parent_trials) >= 2 and rng.random() < float(args.latent_search_crossover_rate):
                parent_b = choose_parent_trial(rng, parent_trials, None)
                if parent_b is not None:
                    child_code = crossover_latent_codes(child_code, parent_b.get('latent_code', child_code), rng)
                    origin = f"{origin}+{parent_b.get('name', 'cross')}"
            local_scale = mutation_scale * (mutation_decay ** generation_idx)
            allowed_dims = None
            if active_dims:
                active_fields = [field for field in active_dims if field not in freeze_dims]
                allowed_dims = family_fields_to_latent_dims(active_fields) or None
            child_code = mutate_latent_code(
                child_code,
                rng,
                mutation_scale=local_scale,
                allowed_dims=allowed_dims,
                dim_scale_overrides=None,
            )
            child_key = tuple(round(float(x), 5) for x in child_code.tolist())
            if child_key in seen_codes:
                continue
            seen_codes.add(child_key)
            next_population.append({
                'code': child_code,
                'name': f'latent_gen{generation_idx + 1}_{len(next_population)}',
                'origin': origin,
                'family_id': child_family_id,
                'intent': child_intent,
                'budget_share': 0.0,
                'active_dims': active_dims,
                'mutation_scale_overrides': mutation_scale_overrides,
                'bounds_overrides': bounds_overrides,
                'freeze_dims': freeze_dims,
            })

        while len(next_population) < population_size:
            child_code = np.clip(rng.normal(0.0, 0.95, size=max(10, int(args.latent_search_dim))), -4.5, 4.5)
            child_key = tuple(round(float(x), 5) for x in child_code.tolist())
            if child_key in seen_codes:
                continue
            seen_codes.add(child_key)
            next_population.append({
                'code': child_code,
                'name': f'latent_gen{generation_idx + 1}_{len(next_population)}',
                'origin': 'random',
                'family_id': 'random',
                'intent': 'diversity',
                'budget_share': 0.0,
                'active_dims': [],
                'mutation_scale_overrides': {},
                'bounds_overrides': {},
                'freeze_dims': [],
            })
        population = next_population

    search_trials = list(unique_trials.values())
    selection_mode = getattr(args, 'latent_search_selection_mode', args.noise_search_program_selection)
    if selection_mode == 'pareto':
        ranked_trials = select_program_trials_pareto(search_trials, topk=len(search_trials))
    else:
        ranked_trials = sorted(search_trials, key=lambda item: item['proxy_score'], reverse=True)
    return search_trials, ranked_trials, best_program, best_proxy, llm_meta


def run_sman3_program(model, data_1, data_2, sample_count, batch_size, device, config, base_rotation_1,
                      base_translation_1, base_sman_config, prior_pos, prior_v, prior_num_atoms, program):
    run_config = dict(base_sman_config)
    run_config.update({
        'temporal_noise_enabled': bool(program.get('temporal_noise_enabled', False)),
        'temporal_noise_scale': float(program.get('temporal_noise_scale', 0.0)),
        'temporal_noise_early': float(program.get('temporal_noise_early', 0.0)),
        'temporal_noise_mid': float(program.get('temporal_noise_mid', 0.0)),
        'temporal_noise_late': float(program.get('temporal_noise_late', 0.0)),
        'temporal_noise_clip': float(program.get('temporal_noise_clip', 0.35)),
        'temporal_noise_anchor_weight': float(program.get('temporal_noise_anchor_weight', 0.0)),
        'temporal_noise_anchor_early': float(program.get('temporal_noise_anchor_early', program.get('temporal_noise_anchor_weight', 0.0))),
        'temporal_noise_anchor_mid': float(program.get('temporal_noise_anchor_mid', program.get('temporal_noise_anchor_weight', 0.0))),
        'temporal_noise_anchor_late': float(program.get('temporal_noise_anchor_late', program.get('temporal_noise_anchor_weight', 0.0))),
        'temporal_noise_conflict_early': float(program.get('temporal_noise_conflict_early', 0.0)),
        'temporal_noise_conflict_mid': float(program.get('temporal_noise_conflict_mid', 0.0)),
        'temporal_noise_conflict_late': float(program.get('temporal_noise_conflict_late', 0.0)),
        'temporal_noise_conflict_gain': float(program.get('temporal_noise_conflict_gain', 0.0)),
        'temporal_noise_conflict_floor': float(program.get('temporal_noise_conflict_floor', 1.0)),
        'temporal_noise_use_xt': True,
    })
    local_prior = prior_pos if program.get('start_t') is not None and program.get('prior_blend', 0.0) > 0 else None
    return sman_compose_sample_diffusion_ligand(
        model, data_1, data_2, sample_count,
        batch_size=batch_size, device=device,
        num_steps=config.sample.num_steps,
        pos_only=config.sample.pos_only,
        center_pos_mode=config.sample.center_pos_mode,
        sample_num_atoms=config.sample.sample_num_atoms,
        prior_pos=local_prior,
        prior_v=prior_v if local_prior is not None else None,
        prior_num_atoms=None if local_prior is None else prior_num_atoms,
        start_t=program.get('start_t'),
        prior_blend=float(program.get('prior_blend', 0.0)),
        base_rotation_1=base_rotation_1,
        base_translation_1=base_translation_1,
        sman_config=run_config,
    )


def score_noise_program_proxy(model, data_1, data_2, pred_pos_list, pred_v_list, mol_list, device, topk=3,
                              target_atom_count=None, chem_balance=None):
    valid_indices = [idx for idx, mol in enumerate(mol_list) if mol is not None]
    valid_ratio = len(valid_indices) / float(max(len(mol_list), 1))
    if not valid_indices:
        return {
            'proxy_score': -1e9,
            'best_score': -1e9,
            'valid_ratio': 0.0,
            'top_mean_score': -1e9,
            'mean_qed': 0.0,
            'mean_sa': 0.0,
            'mean_chem_balance': -1e9,
            'mean_balance_gap': 0.0,
            'mean_disagreement': 0.0,
            'atom_penalty': 1.0,
        }, []

    ranked = rank_sman_candidates(
        model, data_1, data_2, pred_pos_list, pred_v_list, mol_list, device,
        batch_size=max(1, min(8, topk)),
        target_atom_count=target_atom_count,
        chem_balance=chem_balance,
    )
    if not ranked:
        return {
            'proxy_score': -1e9,
            'best_score': -1e9,
            'valid_ratio': valid_ratio,
            'top_mean_score': -1e9,
            'mean_qed': 0.0,
            'mean_sa': 0.0,
            'mean_chem_balance': -1e9,
            'mean_balance_gap': 0.0,
            'mean_disagreement': 0.0,
            'atom_penalty': 1.0,
        }, ranked

    top_items = [meta for _, meta in ranked[:max(1, min(topk, len(ranked)))]]
    best_score = float(top_items[0]['selection_score'])
    top_mean_score = float(np.mean([item['selection_score'] for item in top_items]))
    mean_qed = float(np.mean([item['qed'] for item in top_items]))
    mean_sa = float(np.mean([item['sa'] for item in top_items]))
    mean_chem_balance = float(np.mean([item.get('chem_balance_score', 0.0) for item in top_items]))
    mean_balance_gap = float(np.mean([item.get('balance_gap', 0.0) for item in top_items]))
    mean_disagreement = float(np.mean([item.get('disagreement', 0.0) for item in top_items]))
    atom_penalty = 0.0
    if target_atom_count is not None and ranked:
        top_atoms = [pred_pos_list[idx].shape[0] for idx, _ in ranked[:max(1, min(topk, len(ranked)))]]
        atom_penalty = compute_atom_count_penalty(
            float(np.mean(top_atoms)),
            target_atom_count,
            oversize_margin_ratio=(chem_balance or {}).get('oversize_atom_margin_ratio', 0.05),
        )

    proxy_score = (
        0.68 * top_mean_score
        + 0.32 * best_score
        + 0.15 * valid_ratio
        + 0.10 * mean_qed
        + 0.06 * mean_sa
        + float((chem_balance or {}).get('search_weight', 0.0)) * mean_chem_balance
        - 0.12 * atom_penalty
    )
    return {
        'proxy_score': proxy_score,
        'best_score': best_score,
        'valid_ratio': valid_ratio,
        'top_mean_score': top_mean_score,
        'mean_qed': mean_qed,
        'mean_sa': mean_sa,
        'mean_chem_balance': mean_chem_balance,
        'mean_balance_gap': mean_balance_gap,
        'mean_disagreement': mean_disagreement,
        'atom_penalty': atom_penalty,
    }, ranked


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str)
    parser.add_argument('--synergy_idx', type=int, default=10347)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--result_path', type=str, default='outputs/sman_composition_sample')
    parser.add_argument('--num_samples', type=int, default=2)
    parser.add_argument('--num_steps', type=int, default=None)
    parser.add_argument('--consensus_steps', type=int, default=3)
    parser.add_argument('--consensus_lr', type=float, default=5e-3)
    parser.add_argument('--tau0', type=float, default=0.7)
    parser.add_argument('--min_tau', type=float, default=0.15)
    parser.add_argument('--pose_interval', type=int, default=25)
    parser.add_argument('--pose_steps', type=int, default=1)
    parser.add_argument('--pose_lr', type=float, default=3e-4)
    parser.add_argument('--routing_log_interval', type=int, default=10)
    parser.add_argument('--candidate_multiplier', type=int, default=2)
    parser.add_argument('--anchor_start_t', type=int, default=220)
    parser.add_argument('--temporal_noise_scale', type=float, default=0.06)
    parser.add_argument('--temporal_noise_clip', type=float, default=0.30)
    parser.add_argument('--temporal_noise_mid_low', type=float, default=0.10)
    parser.add_argument('--temporal_noise_late_low', type=float, default=0.02)
    parser.add_argument('--temporal_noise_conflict_early_high', type=float, default=0.0)
    parser.add_argument('--temporal_noise_conflict_mid_high', type=float, default=0.0)
    parser.add_argument('--temporal_noise_conflict_late_high', type=float, default=0.0)
    parser.add_argument('--temporal_noise_conflict_gain_high', type=float, default=0.0)
    parser.add_argument('--temporal_noise_conflict_floor_low', type=float, default=1.0)
    parser.add_argument('--temporal_noise_conflict_floor_high', type=float, default=1.0)
    parser.add_argument('--noise_search_samples', type=int, default=6)
    parser.add_argument('--noise_search_candidates', type=int, default=5)
    parser.add_argument('--noise_search_topk', type=int, default=3)
    parser.add_argument('--noise_search_rounds', type=int, default=2)
    parser.add_argument('--noise_search_refine_topk', type=int, default=2)
    parser.add_argument('--noise_search_mutations', type=int, default=2)
    parser.add_argument('--noise_search_elites', type=int, default=2)
    parser.add_argument('--noise_search_blend_children', type=int, default=1)
    parser.add_argument('--noise_search_vina_topk', type=int, default=1)
    parser.add_argument('--noise_search_vina_exhaustiveness', type=int, default=8)
    parser.add_argument('--noise_search_probe_modes', type=str, default='score_only,minimize')
    parser.add_argument('--noise_search_score_weight', type=float, default=0.20)
    parser.add_argument('--noise_search_min_weight', type=float, default=0.35)
    parser.add_argument('--noise_search_dock_weight', type=float, default=0.55)
    parser.add_argument('--noise_search_objective_mode', type=str, default='composite')
    parser.add_argument('--noise_search_scale_softcap', type=float, default=0.045)
    parser.add_argument('--noise_search_late_softcap', type=float, default=0.20)
    parser.add_argument('--noise_search_scale_penalty', type=float, default=0.80)
    parser.add_argument('--noise_search_late_penalty', type=float, default=0.25)
    parser.add_argument('--noise_search_final_topk', type=int, default=1)
    parser.add_argument('--noise_search_program_selection', type=str, default='composite')
    parser.add_argument('--use_molecule_feedback', action='store_true')
    parser.add_argument('--molecule_feedback_weight', type=float, default=0.45)
    parser.add_argument('--molecule_feedback_topk', type=int, default=3)
    parser.add_argument('--molecule_feedback_vina_topk', type=int, default=1)
    parser.add_argument('--molecule_feedback_exhaustiveness', type=int, default=1)
    parser.add_argument('--molecule_feedback_probe_modes', type=str, default='score_only')
    parser.add_argument('--molecule_feedback_score_weight', type=float, default=0.18)
    parser.add_argument('--molecule_feedback_min_weight', type=float, default=0.22)
    parser.add_argument('--molecule_feedback_dock_weight', type=float, default=0.12)
    parser.add_argument('--final_program_allocation_mode', type=str, default='equal')
    parser.add_argument('--final_program_allocation_temperature', type=float, default=0.75)
    parser.add_argument('--final_program_min_samples', type=int, default=1)
    parser.add_argument('--program_search_mode', type=str, default='legacy')
    parser.add_argument('--latent_search_dim', type=int, default=10)
    parser.add_argument('--latent_search_population', type=int, default=6)
    parser.add_argument('--latent_search_generations', type=int, default=2)
    parser.add_argument('--latent_search_elites', type=int, default=2)
    parser.add_argument('--latent_search_parent_pool', type=int, default=3)
    parser.add_argument('--latent_search_selection_mode', type=str, default='composite')
    parser.add_argument('--latent_search_random_inject', type=int, default=1)
    parser.add_argument('--latent_search_mutation_scale', type=float, default=0.45)
    parser.add_argument('--latent_search_mutation_decay', type=float, default=0.82)
    parser.add_argument('--latent_search_crossover_rate', type=float, default=0.35)
    parser.add_argument('--latent_search_eval_samples', type=int, default=2)
    parser.add_argument('--evo_generations', type=int, default=3)
    parser.add_argument('--evo_population', type=int, default=6)
    parser.add_argument('--evo_elites', type=int, default=2)
    parser.add_argument('--evo_parent_pool', type=int, default=3)
    parser.add_argument('--evo_random_inject', type=int, default=1)
    parser.add_argument('--evo_mutation_temperature', type=float, default=0.90)
    parser.add_argument('--evo_mutation_decay', type=float, default=0.82)
    parser.add_argument('--evo_feedback_topm', type=int, default=0)
    parser.add_argument('--evo_feedback_selection_mode', type=str, default='diverse')
    parser.add_argument('--evo_feedback_weight', type=float, default=0.55)
    parser.add_argument('--evo_feedback_samples', type=int, default=4)
    parser.add_argument('--evo_feedback_topk', type=int, default=3)
    parser.add_argument('--evo_feedback_rerank_topk', type=int, default=2)
    parser.add_argument('--evo_feedback_exhaustiveness', type=int, default=1)
    parser.add_argument('--evo_feedback_probe_modes', type=str, default='score_only,minimize')
    parser.add_argument('--evo_feedback_score_weight', type=float, default=0.22)
    parser.add_argument('--evo_feedback_min_weight', type=float, default=0.28)
    parser.add_argument('--evo_feedback_dock_weight', type=float, default=0.0)
    parser.add_argument('--final_rerank_topk', type=int, default=0)
    parser.add_argument('--final_rerank_exhaustiveness', type=int, default=4)
    parser.add_argument('--final_rerank_probe_modes', type=str, default='score_only,minimize')
    parser.add_argument('--final_rerank_score_weight', type=float, default=0.20)
    parser.add_argument('--final_rerank_min_weight', type=float, default=0.35)
    parser.add_argument('--final_rerank_dock_weight', type=float, default=0.55)
    parser.add_argument('--final_rerank_combined_weight', type=float, default=0.0)
    parser.add_argument('--final_rerank_bottleneck_weight', type=float, default=0.0)
    parser.add_argument('--final_rerank_gap_penalty_weight', type=float, default=0.0)
    parser.add_argument('--final_rerank_chem_weight', type=float, default=0.60)
    parser.add_argument('--final_delayed_topk', type=int, default=0)
    parser.add_argument('--final_delayed_exhaustiveness', type=int, default=8)
    parser.add_argument('--final_delayed_probe_modes', type=str, default='score_only,minimize,dock')
    parser.add_argument('--final_delayed_score_weight', type=float, default=0.20)
    parser.add_argument('--final_delayed_min_weight', type=float, default=0.35)
    parser.add_argument('--final_delayed_dock_weight', type=float, default=0.55)
    parser.add_argument('--final_delayed_combined_weight', type=float, default=0.0)
    parser.add_argument('--final_delayed_bottleneck_weight', type=float, default=0.0)
    parser.add_argument('--final_delayed_gap_penalty_weight', type=float, default=0.0)
    parser.add_argument('--final_subset_strategy', type=str, default='direct', choices=['direct', 'evolite', 'elite_archive', 'elite_tournament', 'micro_evo'])
    parser.add_argument('--final_archive_size', type=int, default=0)
    parser.add_argument('--final_subset_pool_size', type=int, default=0)
    parser.add_argument('--final_subset_population', type=int, default=8)
    parser.add_argument('--final_subset_generations', type=int, default=3)
    parser.add_argument('--final_subset_elites', type=int, default=3)
    parser.add_argument('--final_subset_mutations', type=int, default=2)
    parser.add_argument('--final_subset_crossover_rate', type=float, default=0.35)
    parser.add_argument('--final_subset_tournament_size', type=int, default=2)
    parser.add_argument('--final_subset_pareto_seed_count', type=int, default=1)
    parser.add_argument('--final_subset_elite_focus_weight', type=float, default=0.0)
    parser.add_argument('--final_subset_elite_focus_width', type=int, default=2)
    parser.add_argument('--final_subset_best_weight', type=float, default=0.10)
    parser.add_argument('--final_subset_micro_mean_weight', type=float, default=0.20)
    parser.add_argument('--final_subset_proxy_weight', type=float, default=0.08)
    parser.add_argument('--final_subset_chem_weight', type=float, default=0.04)
    parser.add_argument('--final_subset_diversity_weight', type=float, default=0.05)
    parser.add_argument('--final_subset_balance_weight', type=float, default=0.02)
    parser.add_argument('--final_subset_floor_penalty_weight', type=float, default=0.08)
    parser.add_argument('--final_member_rerank_weight', type=float, default=1.0)
    parser.add_argument('--final_member_score_weight', type=float, default=0.0)
    parser.add_argument('--final_member_min_weight', type=float, default=0.0)
    parser.add_argument('--final_member_dock_weight', type=float, default=0.0)
    parser.add_argument('--final_member_chem_weight', type=float, default=0.0)
    parser.add_argument('--final_member_qed_weight', type=float, default=0.72)
    parser.add_argument('--final_member_sa_weight', type=float, default=0.68)
    parser.add_argument('--final_member_combined_weight', type=float, default=0.0)
    parser.add_argument('--final_member_bottleneck_weight', type=float, default=0.0)
    parser.add_argument('--final_member_gap_penalty_weight', type=float, default=0.0)
    parser.add_argument('--final_member_floor_penalty_weight', type=float, default=0.0)
    parser.add_argument('--final_member_balance_penalty_weight', type=float, default=0.0)
    parser.add_argument('--rank_chem_balance_weight', type=float, default=0.60)
    parser.add_argument('--search_chem_balance_weight', type=float, default=0.40)
    parser.add_argument('--chem_qed_weight', type=float, default=0.55)
    parser.add_argument('--chem_sa_weight', type=float, default=0.45)
    parser.add_argument('--chem_lipinski_weight', type=float, default=0.10)
    parser.add_argument('--chem_qed_floor', type=float, default=0.0)
    parser.add_argument('--chem_sa_floor', type=float, default=0.0)
    parser.add_argument('--chem_mw_softcap', type=float, default=480.0)
    parser.add_argument('--chem_tpsa_softcap', type=float, default=130.0)
    parser.add_argument('--chem_logp_softcap', type=float, default=5.5)
    parser.add_argument('--chem_largest_ring_softcap', type=float, default=8.0)
    parser.add_argument('--chem_mw_penalty_weight', type=float, default=0.20)
    parser.add_argument('--chem_tpsa_penalty_weight', type=float, default=0.16)
    parser.add_argument('--chem_logp_penalty_weight', type=float, default=0.08)
    parser.add_argument('--chem_largest_ring_penalty_weight', type=float, default=0.06)
    parser.add_argument('--chem_macrocycle_penalty_weight', type=float, default=0.16)
    parser.add_argument('--chem_bridgehead_penalty_weight', type=float, default=0.04)
    parser.add_argument('--chem_spiro_penalty_weight', type=float, default=0.03)
    parser.add_argument('--chem_atom_penalty_weight', type=float, default=0.10)
    parser.add_argument('--chem_qed_floor_penalty_weight', type=float, default=0.90)
    parser.add_argument('--chem_sa_floor_penalty_weight', type=float, default=0.90)
    parser.add_argument('--chem_ref_band_weight', type=float, default=0.0)
    parser.add_argument('--chem_ref_band_tolerance', type=float, default=0.10)
    parser.add_argument('--chem_oversize_atom_margin', type=float, default=0.05)
    parser.add_argument('--use_dualdiff_reference_size_prior', action='store_true')
    parser.add_argument('--use_dualdiff_reference_softcaps', action='store_true')
    parser.add_argument('--use_dualdiff_reference_atom_prior', action='store_true')
    parser.add_argument('--use_dualdiff_adaptive_guidance', action='store_true')
    parser.add_argument('--dualdiff_ref_atom_prior_mode', type=str, default='closest_mol')
    parser.add_argument('--dualdiff_ref_atom_prior_fraction', type=float, default=0.35)
    parser.add_argument('--dualdiff_ref_size_mode', type=str, default='median')
    parser.add_argument('--dualdiff_ref_atom_count_scale', type=float, default=1.0)
    parser.add_argument('--dualdiff_ref_atom_count_offset', type=float, default=0.0)
    parser.add_argument('--dualdiff_ref_atom_count_min', type=int, default=12)
    parser.add_argument('--dualdiff_ref_mw_softcap_scale', type=float, default=1.18)
    parser.add_argument('--dualdiff_ref_tpsa_softcap_scale', type=float, default=1.20)
    parser.add_argument('--dualdiff_ref_tpsa_softcap_bias', type=float, default=8.0)
    parser.add_argument('--dualdiff_ref_logp_softcap_scale', type=float, default=1.10)
    parser.add_argument('--dualdiff_ref_logp_softcap_bias', type=float, default=0.35)
    parser.add_argument('--dualdiff_ref_ring_softcap_bias', type=float, default=1.0)
    parser.add_argument('--vina_seed', type=int, default=0)
    parser.add_argument('--deterministic_torch', action='store_true')
    parser.add_argument('--replay_search_programs_json', type=str, default=None)
    parser.add_argument('--direct_programs_json', type=str, default=None)
    parser.add_argument('--force_selected_program_name', type=str, default=None)
    parser.add_argument('--final_seed_override', type=int, default=None)
    parser.add_argument('--save_full_proposals', action='store_true')
    parser.add_argument('--skip_noise_search', action='store_true')
    parser.add_argument('--llm_prior_enabled', action='store_true')
    parser.add_argument('--enable_llm_local_edit_prior', action='store_true')
    parser.add_argument('--llm_model', type=str, default='deepseek-ai/DeepSeek-V3')
    parser.add_argument('--llm_timeout', type=int, default=180)
    parser.add_argument('--llm_retries', type=int, default=2)
    parser.add_argument('--llm_retry_backoff', type=float, default=2.0)
    parser.add_argument('--llm_sparse_docking_probe', type=int, default=0)
    parser.add_argument('--llm_final_light_rerank', type=int, default=0)
    parser.add_argument('--llm_local_edit_topk', type=int, default=2)
    parser.add_argument('--llm_local_edit_max_templates', type=int, default=2)
    parser.add_argument('--llm_local_edit_max_children', type=int, default=4)
    parser.add_argument('--llm_local_edit_generation_quota', type=int, default=1)
    parser.add_argument('--llm_local_edit_allow_second_call', action='store_true')
    parser.add_argument('--llm_local_edit_close_proxy_threshold', type=float, default=0.05)
    parser.add_argument('--llm_local_edit_balance_gap_threshold', type=float, default=0.18)
    parser.add_argument('--llm_local_edit_valid_ratio_threshold', type=float, default=0.50)
    parser.add_argument('--llm_local_edit_diversity_threshold', type=float, default=0.35)
    parser.add_argument('--llm_local_edit_l2_threshold', type=float, default=1.25)
    parser.add_argument('--llm_sparse_docking_bonus_weight', type=float, default=0.10)
    parser.add_argument('--llm_sparse_docking_score_weight', type=float, default=0.10)
    parser.add_argument('--llm_sparse_docking_exhaustiveness', type=int, default=4)
    parser.add_argument('--enable_v4_control_pool', action='store_true')
    parser.add_argument('--v4_control_pool_topk', type=int, default=8)
    parser.add_argument('--v4_control_sample_path', type=str, default='')
    parser.add_argument('--v4_control_eval_score_self_path', type=str, default='')
    parser.add_argument('--v4_control_eval_score_tgt_path', type=str, default='')
    parser.add_argument('--v4_control_eval_full_self_path', type=str, default='')
    parser.add_argument('--v4_control_eval_full_tgt_path', type=str, default='')
    parser.add_argument('--enable_v4_final_local_edit', action='store_true')
    parser.add_argument('--v4_final_local_edit_refs', type=int, default=2)
    parser.add_argument('--v4_final_local_edit_templates', type=int, default=2)
    parser.add_argument('--v4_final_local_edit_pool_size', type=int, default=8)
    parser.add_argument('--v4_union_dock_score_topk', type=int, default=8)
    parser.add_argument('--v4_union_dock_full_topk', type=int, default=4)
    parser.add_argument('--v4_union_score_weight', type=float, default=0.20)
    parser.add_argument('--v4_union_min_weight', type=float, default=0.35)
    parser.add_argument('--v4_union_dock_weight', type=float, default=0.55)
    parser.add_argument('--v4_union_gap_penalty_weight', type=float, default=0.0)
    parser.add_argument('--v4_union_score_probe_modes', type=str, default='score_only,minimize')
    parser.add_argument('--v4_union_full_probe_modes', type=str, default='score_only,minimize,dock')
    parser.add_argument('--v5_union_stage1_topk', type=int, default=8)
    parser.add_argument('--v5_union_stage2_topk', type=int, default=8)
    parser.add_argument('--v5_full_dock_mean_weight', type=float, default=1.00)
    parser.add_argument('--v5_full_dock_bottleneck_weight', type=float, default=0.60)
    parser.add_argument('--v5_minimize_mean_weight', type=float, default=0.20)
    parser.add_argument('--v5_score_only_mean_weight', type=float, default=0.05)
    parser.add_argument('--v5_chem_weight', type=float, default=0.08)
    parser.add_argument('--v5_balance_gap_penalty', type=float, default=0.06)
    parser.add_argument('--enable_v6_exploit_pool', action='store_true')
    parser.add_argument('--v6_exploit_parent_topk', type=int, default=3)
    parser.add_argument('--v6_exploit_children_per_parent', type=int, default=4)
    parser.add_argument('--v6_exploit_full_dock_topk', type=int, default=6)
    parser.add_argument('--v6_main_pool_elite_topk', type=int, default=3)
    parser.add_argument('--v6_union_stage1_topk', type=int, default=10)
    parser.add_argument('--v6_union_stage2_topk', type=int, default=10)
    parser.add_argument('--v6_edit_memory_topk', type=int, default=4)
    parser.add_argument('--v6_edit_memory_path', type=str, default='')
    parser.add_argument('--v6_stage1_selection_weight', type=float, default=0.20)
    parser.add_argument('--v6_stage1_score_weight', type=float, default=0.30)
    parser.add_argument('--v6_stage1_min_weight', type=float, default=0.30)
    parser.add_argument('--v6_stage1_chem_weight', type=float, default=0.20)
    parser.add_argument('--v6_union_selection_base_weight', type=float, default=0.20)
    parser.add_argument('--v6_edit_success_bonus', type=float, default=0.18)
    parser.add_argument('--v6_edit_success_margin', type=float, default=0.08)
    parser.add_argument('--v6_qed_floor', type=float, default=0.44)
    parser.add_argument('--v6_sa_floor', type=float, default=0.54)
    parser.add_argument('--v6_floor_penalty_weight', type=float, default=2.50)
    parser.add_argument('--enable_v7_teacher_pool', action='store_true')
    parser.add_argument('--v7_teacher_parent_topk', type=int, default=4)
    parser.add_argument('--v7_teacher_children_per_parent', type=int, default=6)
    parser.add_argument('--v7_teacher_full_dock_topk', type=int, default=8)
    parser.add_argument('--v7_qed_floor', type=float, default=0.47)
    parser.add_argument('--v7_sa_floor', type=float, default=0.56)
    parser.add_argument('--enable_v8_molecule_exploit', action='store_true')
    parser.add_argument('--v8_parent_topk', type=int, default=4)
    parser.add_argument('--v8_llm_edits_per_parent', type=int, default=2)
    parser.add_argument('--v8_cheap_gate_topk', type=int, default=6)
    parser.add_argument('--v8_full_dock_topk', type=int, default=6)
    parser.add_argument('--v8_qed_floor', type=float, default=0.47)
    parser.add_argument('--v8_sa_floor', type=float, default=0.56)
    parser.add_argument('--v8_tanimoto_min', type=float, default=0.45)
    parser.add_argument('--v8_tanimoto_max', type=float, default=0.90)
    parser.add_argument('--v8_history_sample_path', type=str, default='')
    parser.add_argument('--enable_v9_accept_only_archive', action='store_true')
    parser.add_argument('--v9_archive_topk', type=int, default=3)
    parser.add_argument('--v9_parent_topk', type=int, default=5)
    parser.add_argument('--v9_edits_per_parent', type=int, default=3)
    parser.add_argument('--v9_max_atom_delta', type=int, default=3)
    parser.add_argument('--v9_qed_drop_tolerance', type=float, default=0.05)
    parser.add_argument('--v9_sa_drop_tolerance', type=float, default=0.04)
    parser.add_argument('--v9_qed_accept_tolerance', type=float, default=0.01)
    parser.add_argument('--v9_sa_accept_tolerance', type=float, default=0.01)
    parser.add_argument('--v9_tanimoto_min', type=float, default=0.40)
    parser.add_argument('--v9_tanimoto_max', type=float, default=0.92)
    parser.add_argument('--v9_archive_sample_path', type=str, default='')
    parser.add_argument('--enable_v10_hybrid_archive', action='store_true')
    parser.add_argument('--v10_parent_topk', type=int, default=4)
    parser.add_argument('--v10_llm_edits_per_parent', type=int, default=2)
    parser.add_argument('--v10_rule_edits_per_parent', type=int, default=4)
    parser.add_argument('--v10_full_dock_topk', type=int, default=8)
    parser.add_argument('--v10_memory_topk', type=int, default=3)
    parser.add_argument('--v10_tanimoto_min', type=float, default=0.45)
    parser.add_argument('--v10_tanimoto_max', type=float, default=0.92)
    parser.add_argument('--v10_archive_sample_path', type=str, default='')
    parser.add_argument('--v10_memory_path', type=str, default='')
    parser.add_argument('--enable_v10_1_hybrid_archive', action='store_true')
    parser.add_argument('--v10_1_parent_topk', type=int, default=4)
    parser.add_argument('--v10_1_llm_actions_per_parent', type=int, default=2)
    parser.add_argument('--v10_1_products_per_action', type=int, default=2)
    parser.add_argument('--v10_1_rule_edits_per_parent', type=int, default=4)
    parser.add_argument('--v10_1_full_dock_topk', type=int, default=8)
    parser.add_argument('--v10_1_memory_topk', type=int, default=3)
    parser.add_argument('--v10_1_archive_sample_path', type=str, default='')
    parser.add_argument('--v10_1_memory_path', type=str, default='')
    parser.add_argument('--sman9_run_plan_json', type=str, default='')
    parser.add_argument('--enable_lane_memory_bias', action='store_true')
    parser.add_argument('--pair_memory_topk', type=int, default=5)
    parser.add_argument('--pair_memory_min_score', type=float, default=4.0)
    parser.add_argument('--enable_v10_1d_frontier', action='store_true')
    parser.add_argument('--enable_v10_1d_fix1_frontier', action='store_true')
    parser.add_argument('--enable_v10_1d_fix4_dock', action='store_true')
    parser.add_argument('--v10_1d_fix4_archive_free_mode', action='store_true')
    parser.add_argument('--v10_1d_parent_topk', type=int, default=6)
    parser.add_argument('--v10_1d_parent_candidate_scan', type=int, default=24)
    parser.add_argument('--v10_1d_dock_rule_edits_per_parent', type=int, default=4)
    parser.add_argument('--v10_1d_chem_rule_edits_per_parent', type=int, default=3)
    parser.add_argument('--v10_1d_balanced_rule_edits_per_parent', type=int, default=2)
    parser.add_argument('--v10_1d_restart_resamples', type=int, default=8)
    parser.add_argument('--v10_1d_restart_candidate_scan', type=int, default=48)
    parser.add_argument('--v10_1d_frontier_size', type=int, default=16)
    parser.add_argument('--v10_1d_frontier_dock_quota', type=int, default=5)
    parser.add_argument('--v10_1d_frontier_chem_quota', type=int, default=5)
    parser.add_argument('--v10_1d_frontier_balanced_quota', type=int, default=3)
    parser.add_argument('--v10_1d_frontier_restart_quota', type=int, default=3)
    parser.add_argument('--v10_1d_fix3_relaxed_parent_fallback', action='store_true')
    parser.add_argument('--v10_1d_fix3_parent_min_novelty', type=float, default=0.02)
    parser.add_argument('--enable_v10_2_hybrid_archive', action='store_true')
    parser.add_argument('--v10_2_parent_topk', type=int, default=4)
    parser.add_argument('--v10_2_catalog_topk', type=int, default=8)
    parser.add_argument('--v10_2_llm_rank_topk', type=int, default=2)
    parser.add_argument('--v10_2_rule_edits_per_parent', type=int, default=4)
    parser.add_argument('--v10_2_full_dock_topk', type=int, default=8)
    parser.add_argument('--v10_2_llm_reserved_topk', type=int, default=4)
    parser.add_argument('--v10_2_memory_topk', type=int, default=3)
    parser.add_argument('--v10_2_archive_sample_path', type=str, default='')
    parser.add_argument('--v10_2_memory_path', type=str, default='')
    parser.add_argument('--enable_v11_factory', action='store_true')
    parser.add_argument('--v11_parent_topk', type=int, default=5)
    parser.add_argument('--v11_rule_topk', type=int, default=12)
    parser.add_argument('--v11_second_hop_topk', type=int, default=4)
    parser.add_argument('--v11_second_hop_budget', type=int, default=8)
    parser.add_argument('--v11_full_dock_topk', type=int, default=12)
    parser.add_argument('--v11_llm_reserved_topk', type=int, default=2)
    parser.add_argument('--v11_round2_full_dock_topk', type=int, default=6)
    parser.add_argument('--v11_memory_topk', type=int, default=3)
    parser.add_argument('--v11_archive_sample_path', type=str, default='')
    parser.add_argument('--v11_memory_path', type=str, default='')
    parser.add_argument('--enable_v11_1_delta_factory', action='store_true')
    parser.add_argument('--v11_1_parent_topk', type=int, default=5)
    parser.add_argument('--v11_1_rule_topk', type=int, default=12)
    parser.add_argument('--v11_1_second_hop_topk', type=int, default=4)
    parser.add_argument('--v11_1_second_hop_budget', type=int, default=8)
    parser.add_argument('--v11_1_full_dock_topk', type=int, default=12)
    parser.add_argument('--v11_1_round2_full_dock_topk', type=int, default=4)
    parser.add_argument('--v11_1_memory_topk', type=int, default=3)
    parser.add_argument('--disable_llm_rerank', action='store_true')
    parser.add_argument('--v11_1_archive_sample_path', type=str, default='')
    args = parser.parse_args()
    sman9_run_plan = _load_sman9_run_plan(args)
    args._sman9_run_plan = sman9_run_plan
    args._pair_memory_hits = list((sman9_run_plan or {}).get('pair_memory_hits', []))
    args._preset_decision_trace = dict((sman9_run_plan or {}).get('preset_decision_trace', {}))
    args._lane_memory_bias_enabled = bool(getattr(args, 'enable_lane_memory_bias', False))
    if sman9_run_plan is not None and 'enable_lane_memory_bias' in sman9_run_plan:
        args._lane_memory_bias_enabled = bool(sman9_run_plan.get('enable_lane_memory_bias'))

    requested_num_samples = int(args.num_samples)
    final_output_count = int(args.final_archive_size) if int(args.final_archive_size) > 0 else requested_num_samples
    internal_num_samples = max(requested_num_samples, requested_num_samples * max(int(args.candidate_multiplier), 1))
    if args.batch_size <= 0:
        args.batch_size = requested_num_samples
    args.batch_size = min(args.batch_size, internal_num_samples)

    logger = misc.get_logger('sman_sample')
    config = misc.load_config(args.config)
    misc.seed_all(config.sample.seed)
    if args.deterministic_torch:
        misc.enable_determinism()

    ckpt = torch.load(config.model.checkpoint, map_location=args.device)
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_atom_mode = ckpt['config'].data.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    transform = Compose([protein_featurizer])

    model = ScorePosNet3D(
        ckpt['config'].model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
    ).to(args.device)
    model.load_state_dict(ckpt['model'], strict=False if 'train_config' in config.model else True)
    model.eval()
    logger.info(f'Successfully loaded checkpoint: {config.model.checkpoint}')

    case = case_for_idx(args.synergy_idx)
    idx1, idx2 = case["pair"]
    idx_to_smiles = dict(zip(case["pair"], case["reference_smiles"]))
    save_dir = shared_path('outputs', 'composition_score', f'{idx1}', f'{idx2}')
    raw_pocket_1 = os.path.join(save_dir, 'pocket_10A_1.pdb')
    fallback_pocket_1 = os.path.join(save_dir, 'pocket_10A_1_transformed.pdb')
    pocket_2 = os.path.join(save_dir, 'pocket_10A_2.pdb')

    pocket_1_path = fallback_pocket_1 if os.path.exists(fallback_pocket_1) else raw_pocket_1
    if not os.path.exists(pocket_1_path):
        raise FileNotFoundError(pocket_1_path)
    if not os.path.exists(pocket_2):
        raise FileNotFoundError(pocket_2)

    logger.info(f'synergy pair: {idx1}/{idx2} | smiles: {idx_to_smiles[idx1]} || {idx_to_smiles[idx2]}')
    logger.info(f'pocket_1: {pocket_1_path}')
    logger.info(f'pocket_2: {pocket_2}')

    logger.info('Loading pocket data ...')
    data_1 = transform(pdb_to_pocket_data(pocket_1_path))
    data_2 = transform(pdb_to_pocket_data(pocket_2))
    logger.info('Pocket tensors prepared.')
    logger.info('Loading residual alignment transform ...')
    base_rotation_1, base_translation_1 = load_alignment_transform(save_dir, args.device)
    logger.info('Residual alignment transform ready (identity over pre-aligned pocket).')
    prior_pos = load_anchor_prior(save_dir, args.device)

    if internal_num_samples:
        config.sample.num_samples = internal_num_samples
    if args.num_steps is not None:
        config.sample.num_steps = int(args.num_steps)

    sman_config = {
        'consensus_steps': args.consensus_steps,
        'consensus_lr': args.consensus_lr,
        'consensus_noise_scale': 0.0,
        'consensus_reg_weight': 0.15,
        'consensus_max_rel_drift': 0.05,
        'consensus_accept_only_if_improved': True,
        'tau0': args.tau0,
        'min_tau': args.min_tau,
        'min_share': 0.25,
        'authority_max_delta': 0.12,
        'authority_power': 1.0,
        'authority_smooth': 0.85,
        'authority_blend_peak': 0.45,
        'authority_blend_final': 0.20,
        'pose_interval': args.pose_interval,
        'pose_steps': args.pose_steps,
        'pose_lr': args.pose_lr,
        'pose_max_rot': 0.03,
        'pose_max_trans': 0.08,
        'pose_reg_weight': 0.30,
        'pose_stop_frac': 0.40,
        'pose_accept_only_if_improved': True,
        'pose_rotation_enabled': False,
        'routing_log_interval': args.routing_log_interval,
    }
    logger.info(f'SMAN3 base config: {sman_config}')

    anchor_atom_count = int(prior_pos.shape[0]) if prior_pos is not None else None
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    reference_stats = dict((getattr(args, '_sman9_run_plan', {}) or {}).get('intrinsic_features', {}) or {})
    if not reference_stats:
        reference_stats = infer_pair_intrinsic_features_from_save_dir(save_dir)
    if not reference_stats:
        reference_stats = None
    guidance_args = deepcopy(args)
    adaptive_guidance = apply_intrinsic_guidance(guidance_args, reference_stats)
    target_atom_count = int(reference_stats.get('anchor_atom_count', anchor_atom_count)) if reference_stats is not None else int(anchor_atom_count)
    chem_balance = make_chem_balance_config(guidance_args, target_atom_count=target_atom_count, reference_stats=reference_stats)
    reference_atom_prior = None
    if guidance_args.use_dualdiff_reference_atom_prior:
        reference_atom_prior = build_dualdiff_reference_atom_prior(
            project_root, idx1, idx2, ligand_atom_mode, target_atom_count, guidance_args, reference_stats=reference_stats
        )
    logger.info(
        f'Atom prior plan | anchor_atoms={anchor_atom_count} sampled_prior_atoms={target_atom_count} '
        f'use_ref_size={bool(guidance_args.use_dualdiff_reference_size_prior)}'
    )
    if reference_stats is not None:
        logger.info(
            f'Intrinsic pair features | source={reference_stats.get("source_dir")} '
            f'anchor_atom_count={reference_stats.get("anchor_atom_count")} mw_max={reference_stats.get("mw_max"):.2f} '
            f'tpsa_max={reference_stats.get("tpsa_max"):.2f} logp_max={reference_stats.get("logp_max"):.2f} '
            f'ring_max={reference_stats.get("ring_max"):.2f} pocket_atom_max={reference_stats.get("pocket_atom_max")}'
        )
    if adaptive_guidance is not None:
        logger.info(
            f'Intrinsic guidance | profile={adaptive_guidance["profile"]} '
            f'mw_softcap={adaptive_guidance["mw_softcap"]:.2f} '
            f'tpsa_softcap={adaptive_guidance["tpsa_softcap"]:.2f} '
            f'logp_softcap={adaptive_guidance["logp_softcap"]:.2f} '
            f'ring_softcap={adaptive_guidance["largest_ring_softcap"]:.2f}'
        )
        args._reference_profile = adaptive_guidance['profile']
    else:
        args._reference_profile = 'mix'
    args._anchor_atom_count = anchor_atom_count
    args._reference_stats = reference_stats
    args._feature_source = 'pair_intrinsic_assets'
    args._intrinsic_features = dict(reference_stats or {})
    args._intrinsic_profile = str(args._reference_profile)
    args._idx1 = idx1
    args._idx2 = idx2
    logger.info(
        f'Chem balance softcaps | mw={chem_balance["mw_softcap"]:.2f} '
        f'tpsa={chem_balance["tpsa_softcap"]:.2f} logp={chem_balance["logp_softcap"]:.2f} '
        f'largest_ring={chem_balance["largest_ring_softcap"]:.2f}'
    )
    if reference_atom_prior is not None:
        logger.info(
            f'DualDiff atom prior | mode={reference_atom_prior.get("mode")} '
            f'source={reference_atom_prior["source_path"]} '
            f'num_atoms={reference_atom_prior["num_atoms"]} score={reference_atom_prior["score"]:.3f}'
        )
    dock_ctx = get_dual_target_context(save_dir)
    probe_modes = tuple(mode.strip() for mode in args.noise_search_probe_modes.split(',') if mode.strip())
    rng = np.random.RandomState(int(config.sample.seed) + int(args.synergy_idx) * 17 + 13)
    replay_search_programs = None
    if args.replay_search_programs_json:
        replay_search_programs = load_replay_search_programs(args.replay_search_programs_json)
    direct_programs = None
    if args.direct_programs_json:
        direct_programs = load_direct_programs(args.direct_programs_json)
    search_trials = []
    ranked_trials = []
    best_program = None
    best_proxy = -1e9
    llm_meta = {
        'llm_pair_summary': None,
        'llm_family_prior_raw': None,
        'llm_family_prior': None,
        'llm_family_prior_error': None,
        'llm_gen0_review': None,
        'llm_gen0_critic_raw': None,
        'llm_gen0_critic': None,
        'llm_gen0_critic_error': None,
    }

    search_mode = str(args.program_search_mode).lower()
    if search_mode == 'evolution':
        search_trials, ranked_trials, best_program, best_proxy = run_evolution_program_search(
            model, data_1, data_2, requested_num_samples, args, config, base_rotation_1,
            base_translation_1, sman_config, prior_pos, reference_atom_prior,
            target_atom_count, dock_ctx, chem_balance, probe_modes, logger,
            direct_programs=direct_programs, replay_search_programs=replay_search_programs, rng=rng,
        )
    elif search_mode == 'latent_evo':
        search_trials, ranked_trials, best_program, best_proxy, llm_meta = run_latent_program_search(
            model, data_1, data_2, requested_num_samples, args, config, base_rotation_1,
            base_translation_1, sman_config, prior_pos, reference_atom_prior,
            target_atom_count, dock_ctx, chem_balance, probe_modes, logger,
            direct_programs=direct_programs, replay_search_programs=replay_search_programs, rng=rng,
        )
    else:
        evaluated_signatures = set()
        program_rounds = []
        if direct_programs is not None:
            pass
        elif args.skip_noise_search:
            program_rounds.append(('baseline', build_temporal_noise_candidates(args, rng, parents=None, stage='baseline')[:1]))
        elif replay_search_programs is not None:
            program_rounds.append(('explore', [dict(program) for program in replay_search_programs]))
        else:
            program_rounds.append(('explore', build_temporal_noise_candidates(args, rng, parents=None, stage='explore')))

        for round_idx in range(max(1, int(args.noise_search_rounds))):
            if round_idx >= len(program_rounds):
                break
            round_name, programs = program_rounds[round_idx]
            for program in programs:
                signature = program_signature(program)
                if signature in evaluated_signatures:
                    continue
                evaluated_signatures.add(signature)
                trial = evaluate_noise_program_trial(
                    model, data_1, data_2, requested_num_samples, args, config, base_rotation_1,
                    base_translation_1, sman_config, prior_pos, reference_atom_prior,
                    target_atom_count, program, dock_ctx, chem_balance, probe_modes, logger,
                    cache=None, round_name=round_name,
                )
                search_trials.append(trial)
                if trial['proxy_score'] > best_proxy:
                    best_proxy = float(trial['proxy_score'])
                    best_program = dict(program)

            if args.skip_noise_search or replay_search_programs is not None:
                continue
            if round_idx + 1 >= int(args.noise_search_rounds):
                continue
            ranked_trials = sorted(search_trials, key=lambda item: item['proxy_score'], reverse=True)
            parent_trials = [trial for trial in ranked_trials if trial.get('temporal_noise_enabled', False)][:max(1, int(args.noise_search_refine_topk))]
            if not parent_trials:
                continue
            refine_programs = build_temporal_noise_candidates(
                args, rng,
                parents=[dict(parent) for parent in parent_trials],
                stage=f'refine{round_idx + 1}',
            )
            program_rounds.append((f'refine{round_idx + 1}', refine_programs))
        ranked_trials = sorted(search_trials, key=lambda item: item['proxy_score'], reverse=True)

    if direct_programs is not None and search_mode not in ('evolution', 'latent_evo'):
        best_program = dict(direct_programs[0])
        final_programs = [dict(item) for item in direct_programs]
        final_program_trials = [dict(item, proxy_score=float('nan')) for item in final_programs]
        logger.info(f"[SMAN3 Search] using direct programs: {[item['name'] for item in final_programs]}")
    else:
        if best_program is None:
            if ranked_trials:
                best_program = dict(ranked_trials[0])
            elif direct_programs is not None:
                best_program = dict(direct_programs[0])
            else:
                best_program = build_temporal_noise_candidates(args, rng, parents=None, stage='fallback')[0]
        final_program_trials = select_final_program_trials(
            ranked_trials,
            topk=max(1, int(args.noise_search_final_topk)),
            selection_mode=args.noise_search_program_selection,
        ) if ranked_trials else [dict(best_program, proxy_score=best_proxy)]
        if args.force_selected_program_name:
            forced_trials = [dict(item) for item in ranked_trials if item.get('name') == args.force_selected_program_name]
            if not forced_trials:
                raise ValueError(f'Unknown force_selected_program_name: {args.force_selected_program_name}')
            final_program_trials = forced_trials[:1]
        final_programs = []
        for item in final_program_trials:
            final_programs.append(dict(item))
        if not final_programs:
            final_programs = [dict(best_program)]
        logger.info(
            f"[SMAN3 Search] selected final programs: "
            f"{[(item['name'], round(float(item['proxy_score']), 4)) for item in final_program_trials]}"
        )

    counts = allocate_program_counts_weighted(
        internal_num_samples,
        final_program_trials,
        mode=str(args.final_program_allocation_mode).lower(),
        temperature=float(args.final_program_allocation_temperature),
        min_each=int(args.final_program_min_samples),
    )
    logger.info(
        f"[SMAN3 Search] final program allocation: "
        f"{[(program.get('name'), int(count)) for program, count in zip(final_programs, counts)]}"
    )
    if args.final_seed_override is not None:
        misc.seed_all(int(args.final_seed_override))
        logger.info(f'Reset RNG before final generation: final_seed_override={int(args.final_seed_override)}')
    all_pred_pos, all_pred_v = [], []
    pred_pos_traj, pred_v_traj, pred_v0_traj, pred_vt_traj = [], [], [], []
    time_list = []
    sman_logs = []
    proposal_origin_labels = []
    local_edit_pool_records = []
    exploit_parent_records = []
    exploit_child_records = []
    exploit_gate_metrics = []
    edit_memory_hits = []
    main_pool_elite_records = []
    for program, program_count in zip(final_programs, counts):
        if program_count <= 0:
            continue
        run_pred_pos, run_pred_v, run_pos_traj, run_v_traj, run_v0_traj, run_vt_traj, run_time_list, run_logs = run_sman3_program(
            model, data_1, data_2, program_count,
            batch_size=min(args.batch_size, max(1, program_count)), device=args.device,
            config=config,
            base_rotation_1=base_rotation_1,
            base_translation_1=base_translation_1,
            base_sman_config=sman_config,
            prior_pos=prior_pos,
            prior_v=None if reference_atom_prior is None else reference_atom_prior['prior_v'].to(args.device),
            prior_num_atoms=target_atom_count,
            program=program,
        )
        all_pred_pos.extend(run_pred_pos)
        all_pred_v.extend(run_pred_v)
        pred_pos_traj.extend(run_pos_traj)
        pred_v_traj.extend(run_v_traj)
        pred_v0_traj.extend(run_v0_traj)
        pred_vt_traj.extend(run_vt_traj)
        time_list.extend(run_time_list)
        sman_logs.extend(run_logs if isinstance(run_logs, list) else [run_logs])
        proposal_origin_labels.extend(['pool_a_main'] * len(run_pred_pos))

    v4_global_bounds = latent_program_global_bounds(args)
    if bool(getattr(args, 'enable_v4_final_local_edit', False)):
        v4_pair_summary = llm_meta.get('llm_pair_summary')
        if v4_pair_summary is None:
            v4_pair_summary = build_pair_summary(
                args,
                pair_id=f'{idx1}_{idx2}',
                synergy_idx=int(args.synergy_idx),
                reference_stats=getattr(args, '_reference_stats', None),
                target_atom_count=target_atom_count,
                base_seed_program=llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
                bounds=v4_global_bounds,
            )
        sidecar_programs, sidecar_meta = build_final_local_edit_programs(
            args,
            v4_pair_summary,
            ranked_trials,
            llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
            v4_global_bounds,
            logger,
        )
        local_edit_pool_records.extend(list(sidecar_meta.get('records', [])))
        llm_meta['llm_local_edit_payloads'].extend([
            {'stage': 'v4_final_sidecar', 'payload': item['payload']} for item in sidecar_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_raw'].extend([
            {'stage': 'v4_final_sidecar', 'raw': item['raw']} for item in sidecar_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_calls'].extend([
            {'stage': 'v4_final_sidecar', 'response': item['parsed']} for item in sidecar_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_errors'].extend([
            {'stage': 'v4_final_sidecar', 'error': item['error']} for item in sidecar_meta.get('calls', [])
        ])
        for sidecar in sidecar_programs:
            program = dict(sidecar['program'])
            run_pred_pos, run_pred_v, run_pos_traj, run_v_traj, run_v0_traj, run_vt_traj, run_time_list, run_logs = run_sman3_program(
                model, data_1, data_2, 1,
                batch_size=1, device=args.device,
                config=config,
                base_rotation_1=base_rotation_1,
                base_translation_1=base_translation_1,
                base_sman_config=sman_config,
                prior_pos=prior_pos,
                prior_v=None if reference_atom_prior is None else reference_atom_prior['prior_v'].to(args.device),
                prior_num_atoms=target_atom_count,
                program=program,
            )
            all_pred_pos.extend(run_pred_pos)
            all_pred_v.extend(run_pred_v)
            pred_pos_traj.extend(run_pos_traj)
            pred_v_traj.extend(run_v_traj)
            pred_v0_traj.extend(run_v0_traj)
            pred_vt_traj.extend(run_vt_traj)
            time_list.extend(run_time_list)
            sman_logs.extend(run_logs if isinstance(run_logs, list) else [run_logs])
            proposal_origin_labels.extend(['pool_b_local_edit'] * len(run_pred_pos))
            local_edit_pool_records.append({
                'program': dict(program),
                'reference_program_name': sidecar.get('reference_program_name'),
                'directive': sidecar.get('directive'),
                'magnitude': sidecar.get('magnitude'),
                'weak_target': sidecar.get('weak_target'),
                'proposal_count': len(run_pred_pos),
                'origin_label': 'pool_b_local_edit',
            })

    if bool(getattr(args, 'enable_v6_exploit_pool', False)):
        v6_pair_summary = llm_meta.get('llm_pair_summary')
        if v6_pair_summary is None:
            v6_pair_summary = build_pair_summary(
                args,
                pair_id=f'{idx1}_{idx2}',
                synergy_idx=int(args.synergy_idx),
                reference_stats=getattr(args, '_reference_stats', None),
                target_atom_count=target_atom_count,
                base_seed_program=llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
                bounds=v4_global_bounds,
            )
        v6_pair_summary = dict(v6_pair_summary)
        v6_pair_summary['target_atom_count'] = int(target_atom_count)
        elite_programs, elite_records = build_main_pool_elite_programs(
            ranked_trials,
            topk=max(1, int(getattr(args, 'v6_main_pool_elite_topk', V6_MAIN_ELITE_DEFAULT_TOPK))),
        )
        for elite_idx, elite_program in enumerate(elite_programs):
            proposal_index = len(all_pred_pos)
            run_pred_pos, run_pred_v, run_pos_traj, run_v_traj, run_v0_traj, run_vt_traj, run_time_list, run_logs = run_sman3_program(
                model, data_1, data_2, 1,
                batch_size=1, device=args.device,
                config=config,
                base_rotation_1=base_rotation_1,
                base_translation_1=base_translation_1,
                base_sman_config=sman_config,
                prior_pos=prior_pos,
                prior_v=None if reference_atom_prior is None else reference_atom_prior['prior_v'].to(args.device),
                prior_num_atoms=target_atom_count,
                program=dict(elite_program),
            )
            all_pred_pos.extend(run_pred_pos)
            all_pred_v.extend(run_pred_v)
            pred_pos_traj.extend(run_pos_traj)
            pred_v_traj.extend(run_v_traj)
            pred_v0_traj.extend(run_v0_traj)
            pred_vt_traj.extend(run_vt_traj)
            time_list.extend(run_time_list)
            sman_logs.extend(run_logs if isinstance(run_logs, list) else [run_logs])
            proposal_origin_labels.extend(['pool_a_main_elite'] * len(run_pred_pos))
            main_pool_elite_records.append(dict(elite_records[elite_idx], proposal_index=proposal_index, proposal_count=len(run_pred_pos)))
        exploit_programs, exploit_meta = build_v6_exploit_programs(
            args,
            v6_pair_summary,
            ranked_trials,
            llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
            v4_global_bounds,
            logger,
        )
        exploit_parent_records.extend(list(exploit_meta.get('parents', [])))
        edit_memory_hits.extend(list(exploit_meta.get('memory_hits', [])))
        llm_meta['llm_local_edit_payloads'].extend([
            {'stage': 'v6_exploit', 'payload': item['payload']} for item in exploit_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_raw'].extend([
            {'stage': 'v6_exploit', 'raw': item['raw']} for item in exploit_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_calls'].extend([
            {'stage': 'v6_exploit', 'response': item['parsed']} for item in exploit_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_errors'].extend([
            {'stage': 'v6_exploit', 'error': item['error']} for item in exploit_meta.get('calls', [])
        ])
        local_edit_pool_records.extend(list(exploit_meta.get('records', [])))
        for exploit in exploit_programs:
            proposal_index = len(all_pred_pos)
            run_pred_pos, run_pred_v, run_pos_traj, run_v_traj, run_v0_traj, run_vt_traj, run_time_list, run_logs = run_sman3_program(
                model, data_1, data_2, 1,
                batch_size=1, device=args.device,
                config=config,
                base_rotation_1=base_rotation_1,
                base_translation_1=base_translation_1,
                base_sman_config=sman_config,
                prior_pos=prior_pos,
                prior_v=None if reference_atom_prior is None else reference_atom_prior['prior_v'].to(args.device),
                prior_num_atoms=target_atom_count,
                program=dict(exploit['program']),
            )
            all_pred_pos.extend(run_pred_pos)
            all_pred_v.extend(run_pred_v)
            pred_pos_traj.extend(run_pos_traj)
            pred_v_traj.extend(run_v_traj)
            pred_v0_traj.extend(run_v0_traj)
            pred_vt_traj.extend(run_vt_traj)
            time_list.extend(run_time_list)
            sman_logs.extend(run_logs if isinstance(run_logs, list) else [run_logs])
            proposal_origin_labels.extend(['pool_b_exploit'] * len(run_pred_pos))
            child_record = {
                'program': dict(exploit['program']),
                'reference_program_name': exploit.get('reference_program_name'),
                'directives': list(exploit.get('directives', [])),
                'repair_directive': exploit.get('repair_directive'),
                'target_intent': exploit.get('target_intent'),
                'risk_level': exploit.get('risk_level'),
                'weak_target': exploit.get('weak_target'),
                'proposal_index': proposal_index,
                'proposal_count': len(run_pred_pos),
                'origin_label': 'pool_b_exploit',
                'latent_l2': exploit.get('latent_l2'),
                'memory_hits': exploit.get('memory_hits', []),
                'reference_trial': dict(exploit.get('reference_trial', {})),
            }
            exploit_child_records.append(child_record)
            local_edit_pool_records.append(dict(child_record))

    summarize_sman_logs(sman_logs)

    result = {
        'data_1': data_1,
        'data_2': data_2,
        'pred_ligand_pos': all_pred_pos,
        'pred_ligand_v': all_pred_v,
        'pred_ligand_pos_traj': pred_pos_traj,
        'pred_ligand_v_traj': pred_v_traj,
        'pred_ligand_v0_traj': pred_v0_traj,
        'pred_ligand_vt_traj': pred_vt_traj,
        'time_list': time_list,
        'sman_logs': sman_logs,
        'base_rotation_1': base_rotation_1.detach().cpu(),
        'base_translation_1': base_translation_1.detach().cpu(),
        'sman_config': sman_config,
        'noise_search_trials': search_trials,
        'best_noise_program': best_program,
        'selected_noise_programs': final_programs,
        'final_subset_strategy': str(args.final_subset_strategy),
        'final_archive_size': int(final_output_count),
        'llm_pair_summary': llm_meta.get('llm_pair_summary'),
        'llm_family_prior_raw': llm_meta.get('llm_family_prior_raw'),
        'llm_family_prior': llm_meta.get('llm_family_prior'),
        'llm_family_prior_error': llm_meta.get('llm_family_prior_error'),
        'llm_gen0_review': llm_meta.get('llm_gen0_review'),
        'llm_gen0_critic_raw': llm_meta.get('llm_gen0_critic_raw'),
        'llm_gen0_critic': llm_meta.get('llm_gen0_critic'),
        'llm_gen0_critic_error': llm_meta.get('llm_gen0_critic_error'),
        'llm_local_edit_payloads': llm_meta.get('llm_local_edit_payloads'),
        'llm_local_edit_raw': llm_meta.get('llm_local_edit_raw'),
        'llm_local_edit_calls': llm_meta.get('llm_local_edit_calls'),
        'llm_local_edit_errors': llm_meta.get('llm_local_edit_errors'),
        'llm_local_edit_rejections': llm_meta.get('llm_local_edit_rejections'),
        'llm_sparse_probe': llm_meta.get('llm_sparse_probe'),
        'guided_seed_program': llm_meta.get('guided_seed_program'),
        'secondary_reference_program': llm_meta.get('secondary_reference_program'),
        'control_pool_baseline_topk': [],
        'local_edit_pool_records': list(local_edit_pool_records),
        'exploit_parent_records': list(exploit_parent_records),
        'exploit_child_records': list(exploit_child_records),
        'exploit_gate_metrics': list(exploit_gate_metrics),
        'edit_memory_hits': list(edit_memory_hits),
        'main_pool_elite_records': list(main_pool_elite_records),
        'teacher_records': [],
        'teacher_match_metrics': [],
        'teacher_margin_metrics': [],
        'teacher_beat_gate_metrics': [],
        'union_pool_origin_labels': [],
        'union_pool_no_dock_ranking': [],
        'union_pool_dock_metrics': [],
        'baseline_soft_floor_comparison': {},
        'union_pool_stage1_ranking': [],
        'union_pool_stage2_dock_ranking': [],
        'union_pool_stage2_full_dock_coverage': {},
        'final_subset_objective_name': (
            'archive_accept_only_v1' if bool(getattr(args, 'enable_v11_1_delta_factory', False)) or bool(getattr(args, 'enable_v11_factory', False)) or bool(getattr(args, 'enable_v10_2_hybrid_archive', False)) or bool(getattr(args, 'enable_v10_1_hybrid_archive', False)) or bool(getattr(args, 'enable_v10_hybrid_archive', False)) or bool(getattr(args, 'enable_v9_accept_only_archive', False)) else (
                'dock_first_v4' if bool(getattr(args, 'enable_v8_molecule_exploit', False)) else (
                    'dock_first_v3' if bool(getattr(args, 'enable_v7_teacher_pool', False)) else (
                        'dock_first_v2' if bool(getattr(args, 'enable_v6_exploit_pool', False)) else 'dock_first_v1'
                    )
                )
            )
        ),
        'final_subset_objective_breakdown': {},
        'final_subset_objective_breakdown_v2': {},
        'effective_control_pool_size': 0,
        'effective_local_edit_pool_size': 0,
    }
    logger.info('Sample done!')

    gen_mols, n_recon_success, n_complete, reconstruction_records = reconstruct_generated_mols(all_pred_pos, all_pred_v)

    if args.save_full_proposals:
        full_result = dict(result)
        full_result['pred_ligand_pos'] = list(all_pred_pos)
        full_result['pred_ligand_v'] = list(all_pred_v)
        full_result['pred_ligand_pos_traj'] = list(pred_pos_traj)
        full_result['pred_ligand_v_traj'] = list(pred_v_traj)
        full_result['pred_ligand_v0_traj'] = list(pred_v0_traj)
        full_result['pred_ligand_vt_traj'] = list(pred_vt_traj)
        full_result['mols'] = list(gen_mols)
        full_result['reconstruction_records'] = list(reconstruction_records)
        full_result['selected_indices'] = list(range(len(gen_mols)))
        full_result['candidate_ranking'] = []
        full_result['reranked_candidates'] = []
        full_result['delayed_reranked_candidates'] = []
        full_result_path = os.path.join(args.result_path, f'{idx1}', f'{idx2}')
        os.makedirs(full_result_path, exist_ok=True)
        full_pt_path = os.path.join(full_result_path, 'sample_full.pt')
        torch.save(full_result, full_pt_path)
        logger.info(f'Saved full proposals before truncation: {full_pt_path}')

    selected_indices = list(range(len(gen_mols)))
    candidate_ranking = []
    reranked_candidates = []
    delayed_reranked_candidates = []
    final_subset_trace = []
    control_pool_baseline_topk = []
    union_pool_origin_labels = []
    union_pool_no_dock_ranking = []
    union_pool_dock_metrics = []
    baseline_soft_floor_comparison = {}
    union_pool_stage1_ranking = []
    union_pool_stage2_dock_ranking = []
    union_pool_stage2_full_dock_coverage = {}
    final_subset_objective_breakdown = {}
    v8_parent_records = []
    v8_molecule_exploit_records = []
    v8_exploit_gate_metrics = []
    v8_parent_margin_metrics = []
    v8_gate_summary = {}
    v9_parent_records = []
    v9_molecule_exploit_records = []
    v9_exploit_gate_metrics = []
    v9_acceptance_log = []
    v9_archive_init = []
    v9_archive_updates = []
    v9_final_archive = []
    v10_parent_records = []
    v10_llm_exploit_records = []
    v10_rule_exploit_records = []
    v10_exploit_gate_summary = {}
    v10_memory_hits = []
    v10_acceptance_log = []
    v10_archive_updates = []
    v10_final_archive = []
    v10_1_parent_records = []
    v10_1_llm_action_records = []
    v10_1_llm_product_records = []
    v10_1_rule_product_records = []
    v10_1_exploit_gate_summary = {}
    v10_1_memory_hits = []
    v10_1_acceptance_log = []
    v10_1_archive_updates = []
    v10_1_final_archive = []
    v10_1d_parent_records = []
    v10_1d_challenger_records = []
    v10_1d_frontier_records = []
    v10_1d_lane_summary = {}
    v10_1d_frontier_summary = {}
    v10_1d_fix1_parent_wiring_ok = True
    v10_1d_fix1_parent_wiring_reason = ''
    v10_1d_fix1_parent_count = 0
    v10_1d_fix1_incumbent_count = 0
    v10_1d_fix1_lane_raw_counts = {}
    v10_1d_fix1_lane_valid_counts = {}
    v10_1d_fix1_lane_cheap_valid_counts = {}
    v10_1d_fix1_lane_frontier_counts = {}
    v10_1d_fix1_generation_ok = True
    v10_1d_fix1_generation_reason = ''
    fix4_parent_mode = ''
    fix4_anchor_parent_count = 0
    fix4_extra_parent_count = 0
    fix4_parent_selection_summary = []
    v10_2_parent_records = []
    v10_2_action_catalog_records = []
    v10_2_llm_rank_records = []
    v10_2_llm_product_records = []
    v10_2_rule_product_records = []
    v10_2_exploit_gate_summary = {}
    v10_2_memory_hits = []
    v10_2_acceptance_log = []
    v10_2_archive_updates = []
    v10_2_final_archive = []
    v11_parent_records = []
    v11_action_catalog_records = []
    v11_rule_candidates = []
    v11_surrogate_scores = []
    v11_llm_rank_records = []
    v11_memory_hits = []
    v11_round1_acceptance_log = []
    v11_round2_acceptance_log = []
    v11_final_archive = []
    v11_challenger_summary = {}
    v11_1_slot_records = []
    v11_1_rule_candidates = []
    v11_1_delta_surrogate_scores = []
    v11_1_round1_acceptance_log = []
    v11_1_round2_acceptance_log = []
    v11_1_final_archive = []
    v11_1_challenger_summary = {}
    teacher_records = []
    teacher_match_metrics = []
    teacher_margin_metrics = []
    teacher_beat_gate_metrics = []
    should_rank_current = bool(gen_mols) and (
        internal_num_samples > final_output_count
        or bool(getattr(args, 'enable_v4_control_pool', False))
        or bool(getattr(args, 'enable_v4_final_local_edit', False))
        or bool(getattr(args, 'enable_v6_exploit_pool', False))
        or bool(getattr(args, 'enable_v8_molecule_exploit', False))
        or bool(getattr(args, 'enable_v9_accept_only_archive', False))
        or bool(getattr(args, 'enable_v10_hybrid_archive', False))
        or bool(getattr(args, 'enable_v10_1_hybrid_archive', False))
        or bool(getattr(args, 'enable_v10_2_hybrid_archive', False))
        or bool(getattr(args, 'enable_v11_factory', False))
        or bool(getattr(args, 'enable_v11_1_delta_factory', False))
    )
    if should_rank_current:
        candidate_ranking = rank_sman_candidates(
            model, data_1, data_2, all_pred_pos, all_pred_v, gen_mols, args.device,
            batch_size=max(1, min(8, requested_num_samples)),
            target_atom_count=target_atom_count,
            chem_balance=chem_balance,
        )
        if bool(getattr(args, 'enable_v6_exploit_pool', False)):
            candidate_ranking, exploit_gate_metrics = gate_v6_exploit_candidates(
                args, dock_ctx, gen_mols, candidate_ranking, exploit_child_records, logger=logger
            )
    if bool(getattr(args, 'enable_v11_1_delta_factory', False)):
        archive_seed_records = load_v9_archive_records(args, chem_balance, logger=logger)
        v11_1_slot_records, v11_parent_records = build_v11_1_parent_pool(
            args,
            archive_seed_records,
            candidate_ranking,
            gen_mols,
            dock_ctx,
            chem_balance,
            logger=logger,
        )
        delta_surrogate_model = fit_delta_surrogate_from_history(
            project_root,
            extra_paths=[str(getattr(args, 'v11_1_archive_sample_path', '') or '')],
        )
        round1 = build_v11_1_factory_round(
            args,
            v11_parent_records,
            chem_balance,
            delta_surrogate_model,
            logger=logger,
            round_name='round1',
        )
        v11_1_rule_candidates = list(round1.get('rule_candidate_records', []))
        v11_1_delta_surrogate_scores = list(round1.get('delta_surrogate_scores', []))
        v11_1_round1_gate_metrics = list(round1.get('gate_metrics', []))
        round1_cheap = []
        for local_idx, record in enumerate(v11_1_rule_candidates):
            mol = record.get('mol')
            if mol is None:
                continue
            meta = dict(record.get('meta', {}))
            cheap_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                [mol],
                ranked_items=[(0, meta)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize'),
                vina_seed=int(args.vina_seed),
            )
            meta.update(cheap_metrics)
            record['meta'] = dict(meta)
            record['raw_score_target_a'] = cheap_metrics.get('score_only_1')
            record['raw_score_target_b'] = cheap_metrics.get('score_only_2')
            record['raw_min_target_a'] = cheap_metrics.get('minimize_1')
            record['raw_min_target_b'] = cheap_metrics.get('minimize_2')
            chem_score = _v8_chem_score(
                float(record.get('summary', {}).get('qed', 0.0)),
                float(record.get('summary', {}).get('sa', 0.0)),
                int(record.get('summary', {}).get('lipinski', 0)),
            )
            similarity_bonus = max(0.0, 1.0 - abs(float(record.get('tanimoto_to_parent', 0.0)) - 0.70))
            cheap_score = (
                0.55 * float(cheap_metrics.get('minimize_proxy', 0.0))
                + 0.15 * float(cheap_metrics.get('score_only_proxy', 0.0))
                + 0.15 * float(chem_score)
                + 0.15 * float(similarity_bonus)
            )
            round1_cheap.append((int(local_idx), float(cheap_score), float(record.get('surrogate_rank_score', 0.0)), str(record.get('source_lane', ''))))
            v11_1_round1_gate_metrics.append({
                'proposal_name': str(record.get('name')),
                'proposal_index': int(local_idx),
                'stage': 'cheap_gate',
                'parent_name': str(record.get('reference_parent_name')),
                'origin_label': str(record.get('origin_label')),
                'cheap_gate_valid': True,
                'cheap_gate_pass': False,
                'cheap_gate_reason': 'rank_for_budget',
                'cheap_gate_score': float(cheap_score),
                'source_lane': str(record.get('source_lane', 'pool_b_rule_exploit')),
                'slot_type': str(record.get('slot_type', 'slot_balanced')),
                'round_name': 'round1',
            })
        total_full_topk = max(1, int(getattr(args, 'v11_1_full_dock_topk', 12)))
        main_parent_records = [dict(item) for item in v11_parent_records if str(item.get('source', '')) == 'pool_a_main'][:2]
        exploit_budget = max(0, total_full_topk - len(main_parent_records))
        top_surrogate = sorted(round1_cheap, key=lambda item: float(item[2]), reverse=True)[:4]
        top_rule = sorted(round1_cheap, key=lambda item: float(item[1]), reverse=True)[:4]
        selected_round1 = set(int(idx) for idx, _, _, _ in top_surrogate + top_rule)
        remaining_round1 = [item for item in sorted(round1_cheap, key=lambda item: float(item[2]), reverse=True) if int(item[0]) not in selected_round1]
        for idx, _, _, _ in remaining_round1:
            if len(selected_round1) >= exploit_budget:
                break
            selected_round1.add(int(idx))
        for metric in v11_1_round1_gate_metrics:
            if metric.get('stage') == 'cheap_gate' and int(metric.get('proposal_index', -1)) in selected_round1:
                metric['cheap_gate_pass'] = True
        full_valid_round1 = []
        for local_idx, record in enumerate(v11_1_rule_candidates):
            if int(local_idx) not in selected_round1:
                continue
            mol = record.get('mol')
            if mol is None:
                continue
            meta = dict(record.get('meta', {}))
            full_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                [mol],
                ranked_items=[(0, meta)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize', 'dock'),
                vina_seed=int(args.vina_seed),
            )
            meta.update(full_metrics)
            record['meta'] = dict(meta)
            record['raw_full_target_a'] = full_metrics.get('dock_1')
            record['raw_full_target_b'] = full_metrics.get('dock_2')
            record['raw_full_combined'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else float(full_metrics.get('dock_1')) + float(full_metrics.get('dock_2'))
            record['raw_full_bottleneck'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else max(float(full_metrics.get('dock_1')), float(full_metrics.get('dock_2')))
            record['metrics'].update({
                'vina_full_target_a': None if full_metrics.get('dock_1') is None else float(full_metrics.get('dock_1')),
                'vina_full_target_b': None if full_metrics.get('dock_2') is None else float(full_metrics.get('dock_2')),
                'vina_full_combined': None if record.get('raw_full_combined') is None else float(record.get('raw_full_combined')),
                'vina_full_bottleneck': None if record.get('raw_full_bottleneck') is None else float(record.get('raw_full_bottleneck')),
            })
            full_valid = bool(full_metrics.get('dock_valid', False))
            v11_1_round1_gate_metrics.append({
                'proposal_name': str(record.get('name')),
                'proposal_index': int(local_idx),
                'stage': 'full_gate',
                'parent_name': str(record.get('reference_parent_name')),
                'origin_label': str(record.get('origin_label')),
                'full_gate_valid': bool(full_valid),
                'full_gate_pass': bool(full_valid),
                'full_gate_reason': 'dock_valid' if full_valid else 'dock_invalid',
                'source_lane': str(record.get('source_lane', 'pool_b_rule_exploit')),
                'slot_type': str(record.get('slot_type', 'slot_balanced')),
                'round_name': 'round1',
            })
            if full_valid:
                full_valid_round1.append(record)
        round1_archive, v11_1_round1_acceptance_log, round1_updates, _unused_round1_memory = accept_into_v10_archive(
            args,
            archive_seed_records,
            full_valid_round1,
            main_parent_records,
            logger=logger,
        )
        for item in v11_1_round1_acceptance_log:
            item['round_name'] = 'round1'
        round2_archive = list(round1_archive)
        round2_updates = []
        v11_1_round2_gate_metrics = []
        if round1_updates:
            round2_slot_records = build_v11_1_slot_records(round1_archive)
            updated_names = {str(item.get('replacement', '')) for item in round1_updates}
            favored = [dict(item) for item in round2_slot_records if str(item.get('name', '')) in updated_names]
            fallback = [dict(item) for item in round2_slot_records if str(item.get('name', '')) not in updated_names]
            round2_parent_records = (favored + fallback)[:2]
            round2 = build_v11_1_factory_round(
                args,
                round2_parent_records,
                chem_balance,
                delta_surrogate_model,
                logger=logger,
                round_name='round2',
                second_hop_topk=0,
                second_hop_budget=0,
            )
            v11_1_rule_candidates.extend(list(round2.get('rule_candidate_records', [])))
            v11_1_delta_surrogate_scores.extend(list(round2.get('delta_surrogate_scores', [])))
            v11_1_round2_gate_metrics = list(round2.get('gate_metrics', []))
            round2_candidates = list(round2.get('rule_candidate_records', []))
            round2_cheap = []
            for local_idx, record in enumerate(round2_candidates):
                mol = record.get('mol')
                if mol is None:
                    continue
                meta = dict(record.get('meta', {}))
                cheap_metrics = score_noise_program_docking_proxy(
                    dock_ctx,
                    [mol],
                    ranked_items=[(0, meta)],
                    topk=1,
                    exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                    probe_modes=('score_only', 'minimize'),
                    vina_seed=int(args.vina_seed),
                )
                meta.update(cheap_metrics)
                record['meta'] = dict(meta)
                chem_score = _v8_chem_score(
                    float(record.get('summary', {}).get('qed', 0.0)),
                    float(record.get('summary', {}).get('sa', 0.0)),
                    int(record.get('summary', {}).get('lipinski', 0)),
                )
                similarity_bonus = max(0.0, 1.0 - abs(float(record.get('tanimoto_to_parent', 0.0)) - 0.70))
                cheap_score = (
                    0.55 * float(cheap_metrics.get('minimize_proxy', 0.0))
                    + 0.15 * float(cheap_metrics.get('score_only_proxy', 0.0))
                    + 0.15 * float(chem_score)
                    + 0.15 * float(similarity_bonus)
                )
                round2_cheap.append((int(local_idx), float(cheap_score), float(record.get('surrogate_rank_score', 0.0))))
                v11_1_round2_gate_metrics.append({
                    'proposal_name': str(record.get('name')),
                    'proposal_index': int(local_idx),
                    'stage': 'cheap_gate',
                    'parent_name': str(record.get('reference_parent_name')),
                    'origin_label': str(record.get('origin_label')),
                    'cheap_gate_valid': True,
                    'cheap_gate_pass': False,
                    'cheap_gate_reason': 'rank_for_budget',
                    'cheap_gate_score': float(cheap_score),
                    'source_lane': str(record.get('source_lane', 'pool_b_rule_exploit')),
                    'slot_type': str(record.get('slot_type', 'slot_balanced')),
                    'round_name': 'round2',
                })
            selected_round2 = set(int(idx) for idx, _, _ in sorted(round2_cheap, key=lambda item: float(item[1]), reverse=True)[:max(1, int(getattr(args, 'v11_1_round2_full_dock_topk', 4)))])
            for metric in v11_1_round2_gate_metrics:
                if metric.get('stage') == 'cheap_gate' and int(metric.get('proposal_index', -1)) in selected_round2:
                    metric['cheap_gate_pass'] = True
            full_valid_round2 = []
            for local_idx, record in enumerate(round2_candidates):
                if int(local_idx) not in selected_round2:
                    continue
                mol = record.get('mol')
                if mol is None:
                    continue
                meta = dict(record.get('meta', {}))
                full_metrics = score_noise_program_docking_proxy(
                    dock_ctx,
                    [mol],
                    ranked_items=[(0, meta)],
                    topk=1,
                    exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                    probe_modes=('score_only', 'minimize', 'dock'),
                    vina_seed=int(args.vina_seed),
                )
                meta.update(full_metrics)
                record['meta'] = dict(meta)
                record['raw_full_target_a'] = full_metrics.get('dock_1')
                record['raw_full_target_b'] = full_metrics.get('dock_2')
                record['raw_full_combined'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else float(full_metrics.get('dock_1')) + float(full_metrics.get('dock_2'))
                record['raw_full_bottleneck'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else max(float(full_metrics.get('dock_1')), float(full_metrics.get('dock_2')))
                record['metrics'].update({
                    'vina_full_target_a': None if full_metrics.get('dock_1') is None else float(full_metrics.get('dock_1')),
                    'vina_full_target_b': None if full_metrics.get('dock_2') is None else float(full_metrics.get('dock_2')),
                    'vina_full_combined': None if record.get('raw_full_combined') is None else float(record.get('raw_full_combined')),
                    'vina_full_bottleneck': None if record.get('raw_full_bottleneck') is None else float(record.get('raw_full_bottleneck')),
                })
                full_valid = bool(full_metrics.get('dock_valid', False))
                v11_1_round2_gate_metrics.append({
                    'proposal_name': str(record.get('name')),
                    'proposal_index': int(local_idx),
                    'stage': 'full_gate',
                    'parent_name': str(record.get('reference_parent_name')),
                    'origin_label': str(record.get('origin_label')),
                    'full_gate_valid': bool(full_valid),
                    'full_gate_pass': bool(full_valid),
                    'full_gate_reason': 'dock_valid' if full_valid else 'dock_invalid',
                    'source_lane': str(record.get('source_lane', 'pool_b_rule_exploit')),
                    'slot_type': str(record.get('slot_type', 'slot_balanced')),
                    'round_name': 'round2',
                })
                if full_valid:
                    full_valid_round2.append(record)
            round2_archive, v11_1_round2_acceptance_log, round2_updates, _unused_round2_memory = accept_into_v10_archive(
                args,
                round1_archive,
                full_valid_round2,
                [],
                logger=logger,
            )
            for item in v11_1_round2_acceptance_log:
                item['round_name'] = 'round2'
        v11_1_final_archive = list(round2_archive if round1_updates else round1_archive)
        v11_1_challenger_summary = {
            'slot_count': int(len(v11_1_slot_records)),
            'main_pool_challengers': int(sum(1 for item in v11_parent_records if str(item.get('source', '')) == 'pool_a_main')),
            'main_pool_accepted': int(sum(1 for item in list(round1_updates) + list(round2_updates) if str(item.get('source_lane')) == 'pool_a_main')),
            'rule_beam_candidates': int(len(v11_1_rule_candidates)),
            'rule_beam_accepted': int(sum(1 for item in list(round1_updates) + list(round2_updates) if str(item.get('source_lane')) in ('pool_b_rule_exploit', 'pool_b_rule_beam_exploit'))),
            'delta_surrogate_top_candidates': int(sum(1 for item in list(v11_1_delta_surrogate_scores) if int(item.get('rank', 999)) < max(1, int(getattr(args, 'v11_1_full_dock_topk', 12))))),
            'delta_surrogate_accepted': int(sum(1 for item in list(round1_updates) + list(round2_updates) if str(item.get('source_lane')) in ('pool_b_rule_exploit', 'pool_b_rule_beam_exploit'))),
            'round2_local_rollout_accepted': int(sum(1 for item in list(round2_updates) if str(item.get('source_lane')) in ('pool_b_rule_exploit', 'pool_b_rule_beam_exploit'))),
            'round1_updates': int(len(round1_updates)),
            'round2_updates': int(len(round2_updates)),
            'rule_valid_products_after_chem': int(round1.get('gate_summary', {}).get('rule_valid_products_after_chem', 0)),
            'beam_valid_products_after_chem': int(round1.get('gate_summary', {}).get('beam_valid_products_after_chem', 0)),
        }
        final_archive_records = list(v11_1_final_archive[:max(1, int(final_output_count))])
        if final_archive_records:
            gen_mols = [item.get('mol') for item in final_archive_records]
            if gen_mols and len(gen_mols) < len(final_archive_records):
                gen_mols = [mol for mol in gen_mols if mol is not None]
            selected_indices = list(range(len(gen_mols)))
            candidate_ranking = []
            for rank_idx, item in enumerate(final_archive_records):
                candidate_ranking.append((int(rank_idx), {
                    'selection_score': float(item.get('summary', {}).get('selection_score', 0.0)),
                    'qed': float(item.get('summary', {}).get('qed', 0.0)),
                    'sa': float(item.get('summary', {}).get('sa', 0.0)),
                    'lipinski': int(item.get('summary', {}).get('lipinski', 0)),
                    'dock_1': item.get('raw_full_target_a'),
                    'dock_2': item.get('raw_full_target_b'),
                    'origin_label': str(item.get('source', item.get('source_lane', 'archive'))),
                    'objective_name': 'archive_accept_only_v1',
                }))
            final_subset_objective_breakdown = {
                'objective_name': 'archive_accept_only_v1',
                'round1_updates': int(len(round1_updates)),
                'round2_updates': int(len(round2_updates)),
                'final_archive_names': [str(item.get('name', 'archive')) for item in v11_1_final_archive],
            }
            if logger is not None:
                logger.info('[SMAN8 v11.1] round1_updates=%d round2_updates=%d final_archive=%s',
                            len(round1_updates), len(round2_updates), [item.get('name') for item in v11_1_final_archive])
    elif bool(getattr(args, 'enable_v11_factory', False)):
        v11_pair_summary = llm_meta.get('llm_pair_summary')
        if v11_pair_summary is None:
            v11_pair_summary = build_pair_summary(
                args,
                pair_id=f'{idx1}_{idx2}',
                synergy_idx=int(args.synergy_idx),
                reference_stats=getattr(args, '_reference_stats', None),
                target_atom_count=target_atom_count,
                base_seed_program=llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
                bounds=v4_global_bounds,
            )
        archive_seed_records = load_v9_archive_records(args, chem_balance, logger=logger)
        v11_parent_records = build_v11_parent_pool(
            args,
            archive_seed_records,
            candidate_ranking,
            gen_mols,
            dock_ctx,
            chem_balance,
            logger=logger,
        )
        surrogate_model = fit_surrogate_from_history(
            project_root,
            extra_paths=[str(getattr(args, 'v11_archive_sample_path', '') or '')],
        )
        round1 = build_v11_factory_round(
            args,
            dict(v11_pair_summary),
            v11_parent_records,
            chem_balance,
            surrogate_model,
            logger=logger,
            round_name='round1',
        )
        v11_action_catalog_records = list(round1.get('action_catalog_records', []))
        v11_llm_rank_records = list(round1.get('llm_rank_records', []))
        v11_rule_candidates = list(round1.get('rule_candidate_records', []))
        v11_surrogate_scores = list(round1.get('surrogate_scores', []))
        v11_memory_hits = list(round1.get('memory_hits', []))
        v11_round1_gate_metrics = list(round1.get('gate_metrics', []))
        llm_meta['llm_local_edit_payloads'].extend([
            {'stage': 'v11_action_rank', 'payload': item['payload']} for item in round1.get('calls', [])
        ])
        llm_meta['llm_local_edit_raw'].extend([
            {'stage': 'v11_action_rank', 'raw': item['raw']} for item in round1.get('calls', [])
        ])
        llm_meta['llm_local_edit_calls'].extend([
            {'stage': 'v11_action_rank', 'response': item['parsed']} for item in round1.get('calls', [])
        ])
        llm_meta['llm_local_edit_errors'].extend([
            {'stage': 'v11_action_rank', 'error': item['error']} for item in round1.get('calls', [])
        ])
        round1_candidates = list(round1.get('llm_product_records', [])) + list(round1.get('rule_candidate_records', []))
        round1_cheap = []
        llm_candidate_names = set()
        for local_idx, record in enumerate(round1_candidates):
            mol = record.get('mol')
            if mol is None:
                continue
            meta = dict(record.get('meta', {}))
            cheap_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                [mol],
                ranked_items=[(0, meta)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize'),
                vina_seed=int(args.vina_seed),
            )
            meta.update(cheap_metrics)
            record['meta'] = dict(meta)
            record['raw_score_target_a'] = cheap_metrics.get('score_only_1')
            record['raw_score_target_b'] = cheap_metrics.get('score_only_2')
            record['raw_min_target_a'] = cheap_metrics.get('minimize_1')
            record['raw_min_target_b'] = cheap_metrics.get('minimize_2')
            chem_score = _v8_chem_score(
                float(record.get('summary', {}).get('qed', 0.0)),
                float(record.get('summary', {}).get('sa', 0.0)),
                int(record.get('summary', {}).get('lipinski', 0)),
            )
            similarity_bonus = max(0.0, 1.0 - abs(float(record.get('tanimoto_to_parent', 0.0)) - 0.70))
            cheap_score = (
                0.55 * float(cheap_metrics.get('minimize_proxy', 0.0))
                + 0.15 * float(cheap_metrics.get('score_only_proxy', 0.0))
                + 0.15 * float(chem_score)
                + 0.15 * float(similarity_bonus)
            )
            if str(record.get('source_lane', '')).startswith('pool_b_llm_ranked'):
                llm_candidate_names.add(str(record.get('name', '')))
            v11_round1_gate_metrics.append({
                'proposal_name': str(record.get('name')),
                'proposal_index': int(local_idx),
                'stage': 'cheap_gate',
                'parent_name': str(record.get('reference_parent_name')),
                'origin_label': str(record.get('origin_label')),
                'cheap_gate_valid': True,
                'cheap_gate_pass': False,
                'cheap_gate_reason': 'rank_for_budget',
                'cheap_gate_score': float(cheap_score),
                'source_lane': str(record.get('source_lane', 'pool_b_rule_exploit')),
                'round_name': 'round1',
            })
            round1_cheap.append((int(local_idx), float(cheap_score), float(record.get('surrogate_score', 0.0)), str(record.get('source_lane', ''))))
        total_full_topk = max(1, int(getattr(args, 'v11_full_dock_topk', 12)))
        llm_reserved_topk = max(0, int(getattr(args, 'v11_llm_reserved_topk', 2)))
        llm_reserved = [(idx, cheap, sur, lane) for idx, cheap, sur, lane in round1_cheap if lane.startswith('pool_b_llm_ranked')]
        llm_reserved.sort(key=lambda item: (float(item[1]), float(item[2])), reverse=True)
        reserved_selected = [int(idx) for idx, _, _, _ in llm_reserved[:min(llm_reserved_topk, total_full_topk)]]
        open_slots = max(0, total_full_topk - len(reserved_selected))
        open_pool = [(idx, cheap, sur, lane) for idx, cheap, sur, lane in round1_cheap if int(idx) not in reserved_selected]
        open_pool.sort(key=lambda item: (float(item[2]), float(item[1])), reverse=True)
        selected_round1 = set(reserved_selected + [int(idx) for idx, _, _, _ in open_pool[:open_slots]])
        full_valid_round1 = []
        for metric in v11_round1_gate_metrics:
            if metric.get('stage') == 'cheap_gate' and int(metric.get('proposal_index', -1)) in selected_round1:
                metric['cheap_gate_pass'] = True
        for local_idx, record in enumerate(round1_candidates):
            if int(local_idx) not in selected_round1:
                continue
            mol = record.get('mol')
            if mol is None:
                continue
            meta = dict(record.get('meta', {}))
            full_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                [mol],
                ranked_items=[(0, meta)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize', 'dock'),
                vina_seed=int(args.vina_seed),
            )
            meta.update(full_metrics)
            record['meta'] = dict(meta)
            record['raw_full_target_a'] = full_metrics.get('dock_1')
            record['raw_full_target_b'] = full_metrics.get('dock_2')
            record['raw_full_combined'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else float(full_metrics.get('dock_1')) + float(full_metrics.get('dock_2'))
            record['raw_full_bottleneck'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else max(float(full_metrics.get('dock_1')), float(full_metrics.get('dock_2')))
            record['metrics'].update({
                'vina_full_target_a': None if full_metrics.get('dock_1') is None else float(full_metrics.get('dock_1')),
                'vina_full_target_b': None if full_metrics.get('dock_2') is None else float(full_metrics.get('dock_2')),
                'vina_full_combined': None if record.get('raw_full_combined') is None else float(record.get('raw_full_combined')),
                'vina_full_bottleneck': None if record.get('raw_full_bottleneck') is None else float(record.get('raw_full_bottleneck')),
            })
            full_valid = bool(full_metrics.get('dock_valid', False))
            v11_round1_gate_metrics.append({
                'proposal_name': str(record.get('name')),
                'proposal_index': int(local_idx),
                'stage': 'full_gate',
                'parent_name': str(record.get('reference_parent_name')),
                'origin_label': str(record.get('origin_label')),
                'full_gate_valid': bool(full_valid),
                'full_gate_pass': bool(full_valid),
                'full_gate_reason': 'dock_valid' if full_valid else 'dock_invalid',
                'source_lane': str(record.get('source_lane', 'pool_b_rule_exploit')),
                'round_name': 'round1',
            })
            if full_valid:
                full_valid_round1.append(record)
        main_parent_records = [dict(record) for record in v11_parent_records if str(record.get('source')) == 'pool_a_main'][:2]
        round1_archive, v11_round1_acceptance_log, round1_updates, _unused_round1_memory = accept_into_v10_archive(
            args,
            archive_seed_records,
            full_valid_round1,
            main_parent_records,
            logger=logger,
        )
        for item in v11_round1_acceptance_log:
            item['round_name'] = 'round1'
        round2_archive = list(round1_archive)
        round2_updates = []
        round2_candidates = []
        v11_round2_gate_metrics = []
        if round1_updates:
            round2_parent_records = [_v11_parent_record(item, True) for item in round1_archive[:3]]
            round2 = build_v11_factory_round(
                args,
                dict(v11_pair_summary),
                round2_parent_records,
                chem_balance,
                surrogate_model,
                logger=logger,
                round_name='round2',
                parent_topk=3,
                rule_topk=max(4, int(getattr(args, 'v11_rule_topk', 12)) // 2),
                second_hop_topk=max(2, int(getattr(args, 'v11_second_hop_topk', 4)) // 2),
                second_hop_budget=max(2, int(getattr(args, 'v11_second_hop_budget', 8)) // 2),
            )
            v11_action_catalog_records.extend(list(round2.get('action_catalog_records', [])))
            v11_rule_candidates.extend(list(round2.get('rule_candidate_records', [])))
            v11_surrogate_scores.extend(list(round2.get('surrogate_scores', [])))
            v11_llm_rank_records.extend(list(round2.get('llm_rank_records', [])))
            v11_memory_hits.extend(list(round2.get('memory_hits', [])))
            v11_round2_gate_metrics = list(round2.get('gate_metrics', []))
            llm_meta['llm_local_edit_payloads'].extend([
                {'stage': 'v11_action_rank_round2', 'payload': item['payload']} for item in round2.get('calls', [])
            ])
            llm_meta['llm_local_edit_raw'].extend([
                {'stage': 'v11_action_rank_round2', 'raw': item['raw']} for item in round2.get('calls', [])
            ])
            llm_meta['llm_local_edit_calls'].extend([
                {'stage': 'v11_action_rank_round2', 'response': item['parsed']} for item in round2.get('calls', [])
            ])
            llm_meta['llm_local_edit_errors'].extend([
                {'stage': 'v11_action_rank_round2', 'error': item['error']} for item in round2.get('calls', [])
            ])
            round2_candidates = list(round2.get('llm_product_records', [])) + list(round2.get('rule_candidate_records', []))
            round2_cheap = []
            llm_reserved_round2 = set()
            for local_idx, record in enumerate(round2_candidates):
                mol = record.get('mol')
                if mol is None:
                    continue
                meta = dict(record.get('meta', {}))
                cheap_metrics = score_noise_program_docking_proxy(
                    dock_ctx,
                    [mol],
                    ranked_items=[(0, meta)],
                    topk=1,
                    exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                    probe_modes=('score_only', 'minimize'),
                    vina_seed=int(args.vina_seed),
                )
                meta.update(cheap_metrics)
                record['meta'] = dict(meta)
                chem_score = _v8_chem_score(
                    float(record.get('summary', {}).get('qed', 0.0)),
                    float(record.get('summary', {}).get('sa', 0.0)),
                    int(record.get('summary', {}).get('lipinski', 0)),
                )
                similarity_bonus = max(0.0, 1.0 - abs(float(record.get('tanimoto_to_parent', 0.0)) - 0.70))
                cheap_score = (
                    0.55 * float(cheap_metrics.get('minimize_proxy', 0.0))
                    + 0.15 * float(cheap_metrics.get('score_only_proxy', 0.0))
                    + 0.15 * float(chem_score)
                    + 0.15 * float(similarity_bonus)
                )
                v11_round2_gate_metrics.append({
                    'proposal_name': str(record.get('name')),
                    'proposal_index': int(local_idx),
                    'stage': 'cheap_gate',
                    'parent_name': str(record.get('reference_parent_name')),
                    'origin_label': str(record.get('origin_label')),
                    'cheap_gate_valid': True,
                    'cheap_gate_pass': False,
                    'cheap_gate_reason': 'rank_for_budget',
                    'cheap_gate_score': float(cheap_score),
                    'source_lane': str(record.get('source_lane', 'pool_b_rule_exploit')),
                    'round_name': 'round2',
                })
                round2_cheap.append((int(local_idx), float(cheap_score), float(record.get('surrogate_score', 0.0)), str(record.get('source_lane', ''))))
            round2_total_topk = max(1, int(getattr(args, 'v11_round2_full_dock_topk', 6)))
            round2_llm = [(idx, cheap, sur, lane) for idx, cheap, sur, lane in round2_cheap if lane.startswith('pool_b_llm_ranked')]
            round2_llm.sort(key=lambda item: (float(item[1]), float(item[2])), reverse=True)
            for idx, _, _, _ in round2_llm[:min(llm_reserved_topk, round2_total_topk)]:
                llm_reserved_round2.add(int(idx))
            open_pool_round2 = [(idx, cheap, sur, lane) for idx, cheap, sur, lane in round2_cheap if int(idx) not in llm_reserved_round2]
            open_pool_round2.sort(key=lambda item: (float(item[2]), float(item[1])), reverse=True)
            selected_round2 = set(llm_reserved_round2)
            for idx, _, _, _ in open_pool_round2[:max(0, round2_total_topk - len(selected_round2))]:
                selected_round2.add(int(idx))
            for metric in v11_round2_gate_metrics:
                if metric.get('stage') == 'cheap_gate' and int(metric.get('proposal_index', -1)) in selected_round2:
                    metric['cheap_gate_pass'] = True
            full_valid_round2 = []
            for local_idx, record in enumerate(round2_candidates):
                if int(local_idx) not in selected_round2:
                    continue
                mol = record.get('mol')
                if mol is None:
                    continue
                meta = dict(record.get('meta', {}))
                full_metrics = score_noise_program_docking_proxy(
                    dock_ctx,
                    [mol],
                    ranked_items=[(0, meta)],
                    topk=1,
                    exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                    probe_modes=('score_only', 'minimize', 'dock'),
                    vina_seed=int(args.vina_seed),
                )
                meta.update(full_metrics)
                record['meta'] = dict(meta)
                record['raw_full_target_a'] = full_metrics.get('dock_1')
                record['raw_full_target_b'] = full_metrics.get('dock_2')
                record['raw_full_combined'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else float(full_metrics.get('dock_1')) + float(full_metrics.get('dock_2'))
                record['raw_full_bottleneck'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else max(float(full_metrics.get('dock_1')), float(full_metrics.get('dock_2')))
                record['metrics'].update({
                    'vina_full_target_a': None if full_metrics.get('dock_1') is None else float(full_metrics.get('dock_1')),
                    'vina_full_target_b': None if full_metrics.get('dock_2') is None else float(full_metrics.get('dock_2')),
                    'vina_full_combined': None if record.get('raw_full_combined') is None else float(record.get('raw_full_combined')),
                    'vina_full_bottleneck': None if record.get('raw_full_bottleneck') is None else float(record.get('raw_full_bottleneck')),
                })
                full_valid = bool(full_metrics.get('dock_valid', False))
                v11_round2_gate_metrics.append({
                    'proposal_name': str(record.get('name')),
                    'proposal_index': int(local_idx),
                    'stage': 'full_gate',
                    'parent_name': str(record.get('reference_parent_name')),
                    'origin_label': str(record.get('origin_label')),
                    'full_gate_valid': bool(full_valid),
                    'full_gate_pass': bool(full_valid),
                    'full_gate_reason': 'dock_valid' if full_valid else 'dock_invalid',
                    'source_lane': str(record.get('source_lane', 'pool_b_rule_exploit')),
                    'round_name': 'round2',
                })
                if full_valid:
                    full_valid_round2.append(record)
            round2_archive, v11_round2_acceptance_log, round2_updates, _unused_round2_memory = accept_into_v10_archive(
                args,
                round1_archive,
                full_valid_round2,
                [],
                logger=logger,
            )
            for item in v11_round2_acceptance_log:
                item['round_name'] = 'round2'
        accepted_product_records = []
        accepted_lookup = {str(item.get('replacement', '')): dict(item) for item in list(round1_updates) + list(round2_updates)}
        for record in list(round1_candidates) + list(round2_candidates):
            record['accepted_into_archive'] = str(record.get('name', '')) in accepted_lookup
            if record.get('accepted_into_archive'):
                accepted_product_records.append(dict(record))
        append_v11_memory_records(
            build_v11_memory_records(accepted_product_records),
            path_hint=_v11_memory_path(args),
        )
        v11_final_archive = list(round2_archive if round1_updates else round1_archive)
        v11_round1_acceptance_log = list(v11_round1_acceptance_log)
        v11_round2_acceptance_log = list(v11_round2_acceptance_log)
        v11_challenger_summary = {
            'main_pool_challengers': int(sum(1 for item in v11_parent_records if str(item.get('source')) == 'pool_a_main')),
            'main_pool_accepted': int(sum(1 for item in list(round1_updates) + list(round2_updates) if str(item.get('source_lane')) == 'pool_a_main')),
            'rule_candidates': int(sum(1 for item in list(round1_candidates) + list(round2_candidates) if str(item.get('source_lane')) in ('pool_b_rule_exploit', 'pool_b_rule_beam_exploit'))),
            'rule_full_dock': int(sum(1 for item in list(v11_round1_gate_metrics) + list(v11_round2_gate_metrics) if item.get('stage') == 'full_gate' and str(item.get('source_lane')) in ('pool_b_rule_exploit', 'pool_b_rule_beam_exploit') and item.get('full_gate_pass'))),
            'rule_accepted': int(sum(1 for item in list(round1_updates) + list(round2_updates) if str(item.get('source_lane')) in ('pool_b_rule_exploit', 'pool_b_rule_beam_exploit'))),
            'surrogate_top_candidates': int(sum(1 for item in list(v11_surrogate_scores) if int(item.get('rank', 999)) < max(1, int(getattr(args, 'v11_full_dock_topk', 12))))),
            'surrogate_accepted': int(sum(1 for item in accepted_product_records if float(item.get('surrogate_score', 0.0)) > 0.0)),
            'llm_ranked_full_dock': int(sum(1 for item in list(v11_round1_gate_metrics) + list(v11_round2_gate_metrics) if item.get('stage') == 'full_gate' and str(item.get('source_lane')).startswith('pool_b_llm_ranked') and item.get('full_gate_pass'))),
            'llm_ranked_accepted': int(sum(1 for item in list(round1_updates) + list(round2_updates) if str(item.get('source_lane', '')).startswith('pool_b_llm_ranked'))),
            'round1_updates': int(len(round1_updates)),
            'round2_updates': int(len(round2_updates)),
            'memory_hits': int(len(round1.get('memory_hits', []))),
        }
        v11_challenger_summary.update({
            'llm_rank_selected': int(round1.get('gate_summary', {}).get('llm_rank_selected', 0)),
            'llm_valid_products_after_chem': int(round1.get('gate_summary', {}).get('llm_valid_products_after_chem', 0)),
            'rule_valid_products_after_chem': int(round1.get('gate_summary', {}).get('rule_valid_products_after_chem', 0)),
            'beam_valid_products_after_chem': int(round1.get('gate_summary', {}).get('beam_valid_products_after_chem', 0)),
        })
        candidate_ranking = []
        gen_mols = []
        all_pred_pos = []
        all_pred_v = []
        pred_pos_traj = []
        pred_v_traj = []
        pred_v0_traj = []
        pred_vt_traj = []
        reconstruction_records = []
        union_pool_origin_labels = []
        final_archive_records = list(v11_final_archive[:max(1, int(final_output_count))])
        for rank_idx, record in enumerate(final_archive_records):
            meta = dict(record.get('meta', {}))
            meta['origin_label'] = str(record.get('source', record.get('source_lane', 'archive')))
            meta['smiles'] = record.get('summary', {}).get('smiles')
            meta['selection_score'] = float(meta.get('selection_score', 0.0))
            candidate_ranking.append((int(rank_idx), meta))
            gen_mols.append(record.get('mol'))
            all_pred_pos.append(None)
            all_pred_v.append(None)
            pred_pos_traj.append(None)
            pred_v_traj.append(None)
            pred_v0_traj.append(None)
            pred_vt_traj.append(None)
            union_pool_origin_labels.append(meta['origin_label'])
            reconstruction_records.append({
                'proposal_index': int(rank_idx),
                'num_atoms': int(record.get('mol').GetNumAtoms()) if record.get('mol') is not None else 0,
                'reconstruct_success': record.get('mol') is not None,
                'complete': record.get('mol') is not None,
                'smiles': meta.get('smiles'),
                'error': None,
                'source': meta['origin_label'],
            })
        selected_indices = list(range(len(final_archive_records)))
        final_subset_objective_breakdown = {
            'objective_name': 'archive_accept_only_v1',
            'archive_names': [str(record.get('name')) for record in final_archive_records],
            'archive_sources': [str(record.get('source', record.get('source_lane', 'archive'))) for record in final_archive_records],
            'round1_updates': int(len(round1_updates)),
            'round2_updates': int(len(round2_updates)),
        }
        final_subset_trace.append({
            'stage': 'v11_archive_factory',
            'selected_indices': list(selected_indices),
            'objective_breakdown': final_subset_objective_breakdown,
        })
        logger.info('[SMAN8 v11] round1_updates=%d round2_updates=%d final_archive=%s',
                    len(round1_updates), len(round2_updates), [item.get('name') for item in v11_final_archive])
    elif bool(getattr(args, 'enable_v10_2_hybrid_archive', False)):
        v10_pair_summary = llm_meta.get('llm_pair_summary')
        if v10_pair_summary is None:
            v10_pair_summary = build_pair_summary(
                args,
                pair_id=f'{idx1}_{idx2}',
                synergy_idx=int(args.synergy_idx),
                reference_stats=getattr(args, '_reference_stats', None),
                target_atom_count=target_atom_count,
                base_seed_program=llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
                bounds=v4_global_bounds,
            )
        archive_seed_records = load_v9_archive_records(args, chem_balance, logger=logger)
        v10_2_parent_records = build_v10_2_parent_pool(
            args,
            archive_seed_records,
            candidate_ranking,
            gen_mols,
            dock_ctx,
            chem_balance,
            logger=logger,
        )
        v10_2_action_catalog_records, v10_2_llm_rank_records, v10_2_llm_product_records, v10_2_rule_product_records, v10_2_meta = build_v10_2_molecule_exploit_pool(
            args,
            dict(v10_pair_summary),
            v10_2_parent_records,
            chem_balance,
            logger=logger,
        )
        v10_2_memory_hits = list(v10_2_meta.get('memory_hits', []))
        v10_2_exploit_gate_summary = dict(v10_2_meta.get('gate_summary', {}))
        llm_meta['llm_local_edit_payloads'].extend([
            {'stage': 'v10_2_action_rank', 'payload': item['payload']} for item in v10_2_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_raw'].extend([
            {'stage': 'v10_2_action_rank', 'raw': item['raw']} for item in v10_2_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_calls'].extend([
            {'stage': 'v10_2_action_rank', 'response': item['parsed']} for item in v10_2_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_errors'].extend([
            {'stage': 'v10_2_action_rank', 'error': item['error']} for item in v10_2_meta.get('calls', [])
        ])
        combined_v10_2_records = list(v10_2_llm_product_records) + list(v10_2_rule_product_records)
        gate_metrics = list(v10_2_meta.get('gate_metrics', []))
        cheap_candidates = []
        for local_idx, record in enumerate(combined_v10_2_records):
            mol = record.get('mol')
            if mol is None:
                continue
            meta = dict(record.get('meta', {}))
            cheap_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                [mol],
                ranked_items=[(0, meta)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize'),
                vina_seed=int(args.vina_seed),
            )
            meta.update(cheap_metrics)
            record['meta'] = dict(meta)
            record['raw_score_target_a'] = cheap_metrics.get('score_only_1')
            record['raw_score_target_b'] = cheap_metrics.get('score_only_2')
            record['raw_min_target_a'] = cheap_metrics.get('minimize_1')
            record['raw_min_target_b'] = cheap_metrics.get('minimize_2')
            parent_tanimoto = float(record.get('tanimoto_to_parent', 0.0))
            chem_score = _v8_chem_score(
                float(record.get('summary', {}).get('qed', 0.0)),
                float(record.get('summary', {}).get('sa', 0.0)),
                int(record.get('summary', {}).get('lipinski', 0)),
            )
            similarity_bonus = max(0.0, 1.0 - abs(parent_tanimoto - 0.70))
            cheap_score = (
                0.55 * float(cheap_metrics.get('minimize_proxy', 0.0))
                + 0.15 * float(cheap_metrics.get('score_only_proxy', 0.0))
                + 0.15 * float(chem_score)
                + 0.15 * float(similarity_bonus)
            )
            lane = str(record.get('source_lane', 'pool_b_rule_exploit'))
            gate_metrics.append({
                'proposal_name': str(record.get('name')),
                'proposal_index': int(local_idx),
                'stage': 'cheap_gate',
                'parent_name': str(record.get('reference_parent_name')),
                'origin_label': str(record.get('origin_label')),
                'cheap_gate_valid': True,
                'cheap_gate_pass': False,
                'cheap_gate_reason': 'rank_for_budget',
                'cheap_gate_score': float(cheap_score),
                'score_only_valid': bool(cheap_metrics.get('score_only_valid', False)),
                'minimize_valid': bool(cheap_metrics.get('minimize_valid', False)),
                'source_lane': lane,
            })
            cheap_candidates.append((int(local_idx), float(cheap_score), lane))
        llm_reserved_topk = max(0, int(getattr(args, 'v10_2_llm_reserved_topk', 4)))
        total_full_topk = max(1, int(getattr(args, 'v10_2_full_dock_topk', 8)))
        llm_reserved_candidates = [
            (idx, score, lane) for idx, score, lane in cheap_candidates
            if lane == 'pool_b_llm_ranked_exploit'
        ]
        llm_reserved_candidates.sort(key=lambda item: float(item[1]), reverse=True)
        reserved_selected = [int(idx) for idx, _, _ in llm_reserved_candidates[:min(llm_reserved_topk, total_full_topk)]]
        open_slots = max(0, total_full_topk - len(reserved_selected))
        open_candidates = [
            (idx, score, lane) for idx, score, lane in cheap_candidates
            if int(idx) not in reserved_selected
        ]
        open_candidates.sort(key=lambda item: float(item[1]), reverse=True)
        cheap_selected = set(reserved_selected + [int(idx) for idx, _, _ in open_candidates[:open_slots]])
        for metric in gate_metrics:
            if metric.get('stage') == 'cheap_gate' and int(metric.get('proposal_index', -1)) in cheap_selected:
                metric['cheap_gate_pass'] = True
        full_valid_records = []
        for local_idx, record in enumerate(combined_v10_2_records):
            if int(local_idx) not in cheap_selected:
                continue
            mol = record.get('mol')
            if mol is None:
                continue
            meta = dict(record.get('meta', {}))
            full_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                [mol],
                ranked_items=[(0, meta)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize', 'dock'),
                vina_seed=int(args.vina_seed),
            )
            meta.update(full_metrics)
            record['meta'] = dict(meta)
            record['raw_full_target_a'] = full_metrics.get('dock_1')
            record['raw_full_target_b'] = full_metrics.get('dock_2')
            record['raw_full_combined'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else float(full_metrics.get('dock_1')) + float(full_metrics.get('dock_2'))
            record['raw_full_bottleneck'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else max(float(full_metrics.get('dock_1')), float(full_metrics.get('dock_2')))
            record['metrics'].update({
                'vina_full_target_a': None if full_metrics.get('dock_1') is None else float(full_metrics.get('dock_1')),
                'vina_full_target_b': None if full_metrics.get('dock_2') is None else float(full_metrics.get('dock_2')),
                'vina_full_combined': None if record.get('raw_full_combined') is None else float(record.get('raw_full_combined')),
                'vina_full_bottleneck': None if record.get('raw_full_bottleneck') is None else float(record.get('raw_full_bottleneck')),
            })
            full_valid = bool(full_metrics.get('dock_valid', False))
            gate_metrics.append({
                'proposal_name': str(record.get('name')),
                'proposal_index': int(local_idx),
                'stage': 'full_gate',
                'parent_name': str(record.get('reference_parent_name')),
                'origin_label': str(record.get('origin_label')),
                'full_gate_valid': bool(full_valid),
                'full_gate_pass': bool(full_valid),
                'full_gate_reason': 'dock_valid' if full_valid else 'dock_invalid',
                'source_lane': str(record.get('source_lane', 'pool_b_rule_exploit')),
            })
            if full_valid:
                full_valid_records.append(record)
        main_parent_records = [dict(record) for record in v10_2_parent_records if str(record.get('source')) == 'pool_a_main'][:1]
        v10_2_final_archive, v10_2_acceptance_log, v10_2_archive_updates, _unused_v10_2_memory_records = accept_into_v10_archive(
            args,
            archive_seed_records,
            full_valid_records,
            main_parent_records,
            logger=logger,
        )
        accepted_lookup = {str(item.get('replacement', '')): dict(item) for item in v10_2_archive_updates}
        for record in v10_2_llm_product_records:
            record['accepted_into_archive'] = str(record.get('name', '')) in accepted_lookup
        for record in v10_2_rule_product_records:
            record['accepted_into_archive'] = str(record.get('name', '')) in accepted_lookup
        accepted_product_records = [
            dict(item) for item in (list(v10_2_llm_product_records) + list(v10_2_rule_product_records))
            if item.get('accepted_into_archive')
        ]
        append_v10_2_memory_records(
            build_v10_2_memory_records(accepted_product_records),
            path_hint=_v10_2_memory_path(args),
        )
        v10_2_exploit_gate_summary.update({
            'cheap_selected': int(len(cheap_selected)),
            'full_valid': int(len(full_valid_records)),
            'llm_full_valid': int(sum(1 for item in full_valid_records if str(item.get('source_lane')) == 'pool_b_llm_ranked_exploit')),
            'llm_fallback_full_valid': int(sum(1 for item in full_valid_records if str(item.get('source_lane')) == 'pool_b_llm_ranked_fallback')),
            'rule_full_valid': int(sum(1 for item in full_valid_records if str(item.get('source_lane')) == 'pool_b_rule_exploit')),
            'llm_accepted': int(sum(1 for item in v10_2_llm_product_records if str(item.get('source_lane')) == 'pool_b_llm_ranked_exploit' and item.get('accepted_into_archive'))),
            'llm_fallback_accepted': int(sum(1 for item in v10_2_llm_product_records if str(item.get('source_lane')) == 'pool_b_llm_ranked_fallback' and item.get('accepted_into_archive'))),
            'rule_accepted': int(sum(1 for item in v10_2_rule_product_records if item.get('accepted_into_archive'))),
            'main_accepted': int(sum(1 for item in v10_2_archive_updates if str(item.get('source_lane')) == 'pool_a_main')),
        })
        v9_exploit_gate_metrics = list(gate_metrics)
        final_archive_records = list(v10_2_final_archive[:max(1, int(final_output_count))])
        candidate_ranking = []
        gen_mols = []
        all_pred_pos = []
        all_pred_v = []
        pred_pos_traj = []
        pred_v_traj = []
        pred_v0_traj = []
        pred_vt_traj = []
        reconstruction_records = []
        union_pool_origin_labels = []
        for rank_idx, record in enumerate(final_archive_records):
            meta = dict(record.get('meta', {}))
            meta['origin_label'] = str(record.get('source', record.get('source_lane', 'archive')))
            meta['smiles'] = record.get('summary', {}).get('smiles')
            meta['selection_score'] = float(meta.get('selection_score', 0.0))
            candidate_ranking.append((int(rank_idx), meta))
            gen_mols.append(record.get('mol'))
            all_pred_pos.append(None)
            all_pred_v.append(None)
            pred_pos_traj.append(None)
            pred_v_traj.append(None)
            pred_v0_traj.append(None)
            pred_vt_traj.append(None)
            union_pool_origin_labels.append(meta['origin_label'])
            reconstruction_records.append({
                'proposal_index': int(rank_idx),
                'num_atoms': int(record.get('mol').GetNumAtoms()) if record.get('mol') is not None else 0,
                'reconstruct_success': record.get('mol') is not None,
                'complete': record.get('mol') is not None,
                'smiles': meta.get('smiles'),
                'error': None,
                'source': meta['origin_label'],
            })
        selected_indices = list(range(len(final_archive_records)))
        final_subset_objective_breakdown = {
            'objective_name': 'archive_accept_only_v1',
            'archive_names': [str(record.get('name')) for record in final_archive_records],
            'archive_sources': [str(record.get('source', record.get('source_lane', 'archive'))) for record in final_archive_records],
        }
        final_subset_trace.append({
            'stage': 'v10_2_accept_only_archive',
            'selected_indices': list(selected_indices),
            'objective_breakdown': final_subset_objective_breakdown,
        })
        logger.info('[SMAN8 v10.2] archive updates=%d final_archive=%s',
                    len(v10_2_archive_updates), [item.get('name') for item in v10_2_final_archive])
    elif bool(getattr(args, 'enable_v10_1d_fix1_frontier', False)):
        v10_pair_summary = llm_meta.get('llm_pair_summary')
        if v10_pair_summary is None:
            v10_pair_summary = build_pair_summary(
                args,
                pair_id=f'{idx1}_{idx2}',
                synergy_idx=int(args.synergy_idx),
                reference_stats=getattr(args, '_reference_stats', None),
                target_atom_count=target_atom_count,
                base_seed_program=llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
                bounds=v4_global_bounds,
            )
        archive_seed_records = load_v9_archive_records(args, chem_balance, logger=logger)
        v10_1d_parent_records = build_v10_1d_parent_pool(
            args,
            archive_seed_records,
            candidate_ranking,
            gen_mols,
            dock_ctx,
            chem_balance,
            logger=logger,
        )
        v10_1d_fix1_parent_count = int(len(v10_1d_parent_records))
        v10_1d_fix1_incumbent_count = int(sum(1 for item in v10_1d_parent_records if bool(item.get('is_archive_incumbent', False))))
        if v10_1d_fix1_incumbent_count < 3:
            v10_1d_fix1_parent_wiring_ok = False
            v10_1d_fix1_parent_wiring_reason = f'parent_wiring_failed: expected >=3 incumbents, found {v10_1d_fix1_incumbent_count}'
            v10_1d_fix1_generation_ok = False
            v10_1d_fix1_generation_reason = v10_1d_fix1_parent_wiring_reason
            v10_1d_lane_summary = {
                'dock_edit_lane': {'count': 0, 'candidate_names': []},
                'chem_rescue_lane': {'count': 0, 'candidate_names': []},
                'balanced_edit_lane': {'count': 0, 'candidate_names': []},
                'restart_resample_lane': {'count': 0, 'candidate_names': []},
                'selected_frontier': {'count': 0, 'candidate_names': [], 'candidate_lanes': []},
            }
            v10_1d_frontier_summary = {
                'raw_challengers': 0,
                'deduped_challengers': 0,
                'frontier_size': 0,
                'lane_counts': {
                    'dock_edit_lane': 0,
                    'chem_rescue_lane': 0,
                    'balanced_edit_lane': 0,
                    'restart_resample_lane': 0,
                },
                'lane_raw_counts': {
                    'dock_edit_lane': 0,
                    'chem_rescue_lane': 0,
                    'balanced_edit_lane': 0,
                    'restart_resample_lane': 0,
                },
                'lane_valid_counts': {
                    'dock_edit_lane': 0,
                    'chem_rescue_lane': 0,
                    'balanced_edit_lane': 0,
                    'restart_resample_lane': 0,
                },
                'lane_cheap_valid_counts': {
                    'dock_edit_lane': 0,
                    'chem_rescue_lane': 0,
                    'balanced_edit_lane': 0,
                    'restart_resample_lane': 0,
                },
                'lane_frontier_counts': {
                    'dock_edit_lane': 0,
                    'chem_rescue_lane': 0,
                    'balanced_edit_lane': 0,
                    'restart_resample_lane': 0,
                },
                'dock_lane_bias_summary': [],
                'balanced_lane_bias_summary': [],
                'pair_memory_hit_count': int(len(list(getattr(args, '_pair_memory_hits', []) or []))),
                'lane_memory_bias_enabled': bool(getattr(args, '_lane_memory_bias_enabled', False)),
            }
            final_archive_records = []
            candidate_ranking = []
            gen_mols = []
            all_pred_pos = []
            all_pred_v = []
            pred_pos_traj = []
            pred_v_traj = []
            pred_v0_traj = []
            pred_vt_traj = []
            reconstruction_records = []
            union_pool_origin_labels = []
            selected_indices = []
            final_subset_objective_breakdown = {
                'objective_name': 'frontier_union_v10_1d_fix1_invalid',
                'reason': v10_1d_fix1_parent_wiring_reason,
            }
            final_subset_trace.append({
                'stage': 'v10_1d_fix1_parent_wiring_failed',
                'selected_indices': [],
                'objective_breakdown': final_subset_objective_breakdown,
            })
            logger.warning('[SMAN8 v10.1d-fix1] %s', v10_1d_fix1_parent_wiring_reason)
        else:
            v10_1d_challenger_records, v10_1d_frontier_records, v10_1d_lane_summary, v10_1d_frontier_summary = build_v10_1d_frontier_pool(
                args,
                v10_1d_parent_records,
                candidate_ranking,
                gen_mols,
                dock_ctx,
                chem_balance,
                logger=logger,
            )
            v10_1d_fix1_lane_raw_counts = dict(v10_1d_frontier_summary.get('lane_raw_counts', {}))
            v10_1d_fix1_lane_valid_counts = dict(v10_1d_frontier_summary.get('lane_valid_counts', {}))
            v10_1d_fix1_lane_cheap_valid_counts = dict(v10_1d_frontier_summary.get('lane_cheap_valid_counts', {}))
            v10_1d_fix1_lane_frontier_counts = dict(v10_1d_frontier_summary.get('lane_frontier_counts', {}))
            non_restart_deduped = sum(
                int(v10_1d_lane_summary.get(lane_name, {}).get('count', 0))
                for lane_name in ('dock_edit_lane', 'chem_rescue_lane', 'balanced_edit_lane')
            )
            if non_restart_deduped < 3:
                v10_1d_fix1_generation_ok = False
                v10_1d_fix1_generation_reason = (
                    f'edit_lane_generation_failed: need >=3 deduped edit-lane challengers, found {non_restart_deduped}'
                )
                logger.warning('[SMAN8 v10.1d-fix1] %s', v10_1d_fix1_generation_reason)
            final_archive_records = list(v10_1d_frontier_records[:max(1, int(getattr(args, 'v10_1d_frontier_size', 16)))])
            candidate_ranking = []
            gen_mols = []
            all_pred_pos = []
            all_pred_v = []
            pred_pos_traj = []
            pred_v_traj = []
            pred_v0_traj = []
            pred_vt_traj = []
            reconstruction_records = []
            union_pool_origin_labels = []
            for rank_idx, record in enumerate(final_archive_records):
                meta = dict(record.get('meta', {}))
                meta['origin_label'] = str(record.get('source_lane', 'v10_1d_fix1_frontier'))
                meta['smiles'] = record.get('summary', {}).get('smiles')
                meta['selection_score'] = -float(rank_idx)
                meta['novelty_to_incumbents'] = float(record.get('novelty_to_incumbents', 0.0))
                meta['source_lane'] = str(record.get('source_lane', 'v10_1d_fix1_frontier'))
                candidate_ranking.append((int(rank_idx), meta))
                gen_mols.append(record.get('mol'))
                all_pred_pos.append(None)
                all_pred_v.append(None)
                pred_pos_traj.append(None)
                pred_v_traj.append(None)
                pred_v0_traj.append(None)
                pred_vt_traj.append(None)
                union_pool_origin_labels.append(meta['origin_label'])
                reconstruction_records.append({
                    'proposal_index': int(rank_idx),
                    'num_atoms': int(record.get('mol').GetNumAtoms()) if record.get('mol') is not None else 0,
                    'reconstruct_success': record.get('mol') is not None,
                    'complete': record.get('mol') is not None,
                    'smiles': meta.get('smiles'),
                    'error': None,
                    'source': meta['origin_label'],
                })
            selected_indices = list(range(len(final_archive_records)))
            final_subset_objective_breakdown = {
                'objective_name': 'frontier_union_v10_1d_fix1',
                'frontier_names': [str(record.get('name')) for record in final_archive_records],
                'frontier_sources': [str(record.get('source_lane', 'frontier')) for record in final_archive_records],
                'diagnostic_parent_wiring_ok': bool(v10_1d_fix1_parent_wiring_ok),
                'diagnostic_generation_ok': bool(v10_1d_fix1_generation_ok),
            }
            final_subset_trace.append({
                'stage': 'v10_1d_fix1_frontier_union',
                'selected_indices': list(selected_indices),
                'objective_breakdown': final_subset_objective_breakdown,
            })
            logger.info('[SMAN8 v10.1d-fix1] parents=%d incumbents=%d challengers=%d frontier=%s',
                        len(v10_1d_parent_records), v10_1d_fix1_incumbent_count, len(v10_1d_challenger_records), [item.get('name') for item in final_archive_records])
    elif bool(getattr(args, 'enable_v10_1d_fix4_dock', False)):
        archive_seed_records = load_v9_archive_records(args, chem_balance, logger=logger)
        v10_1d_parent_records, fix4_parent_diag = build_v10_1d_fix4_parent_pool(
            args,
            archive_seed_records,
            candidate_ranking,
            gen_mols,
            dock_ctx,
            chem_balance,
            logger=logger,
        )
        fix4_parent_mode = str(fix4_parent_diag.get('parent_mode', 'archive_free'))
        fix4_anchor_parent_count = int(fix4_parent_diag.get('anchor_count', 0))
        fix4_extra_parent_count = int(fix4_parent_diag.get('extra_count', 0))
        fix4_parent_selection_summary = list(fix4_parent_diag.get('selection_summary', []))
        v10_1d_challenger_records, v10_1d_frontier_records, v10_1d_lane_summary, v10_1d_frontier_summary = build_v10_1d_frontier_pool(
            args,
            v10_1d_parent_records,
            candidate_ranking,
            gen_mols,
            dock_ctx,
            chem_balance,
            logger=logger,
        )
        final_archive_records = list(v10_1d_frontier_records[:max(1, int(getattr(args, 'v10_1d_frontier_size', 16)))])
        candidate_ranking = []
        gen_mols = []
        all_pred_pos = []
        all_pred_v = []
        pred_pos_traj = []
        pred_v_traj = []
        pred_v0_traj = []
        pred_vt_traj = []
        reconstruction_records = []
        union_pool_origin_labels = []
        for rank_idx, record in enumerate(final_archive_records):
            meta = dict(record.get('meta', {}))
            meta['origin_label'] = str(record.get('source_lane', 'v10_1d_fix4_dock_frontier'))
            meta['smiles'] = record.get('summary', {}).get('smiles')
            meta['selection_score'] = -float(rank_idx)
            meta['novelty_to_incumbents'] = float(record.get('novelty_to_incumbents', 0.0))
            meta['source_lane'] = str(record.get('source_lane', 'v10_1d_fix4_dock_frontier'))
            candidate_ranking.append((int(rank_idx), meta))
            gen_mols.append(record.get('mol'))
            all_pred_pos.append(None)
            all_pred_v.append(None)
            pred_pos_traj.append(None)
            pred_v_traj.append(None)
            pred_v0_traj.append(None)
            pred_vt_traj.append(None)
            union_pool_origin_labels.append(meta['origin_label'])
            reconstruction_records.append({
                'proposal_index': int(rank_idx),
                'num_atoms': int(record.get('mol').GetNumAtoms()) if record.get('mol') is not None else 0,
                'reconstruct_success': record.get('mol') is not None,
                'complete': record.get('mol') is not None,
                'smiles': meta.get('smiles'),
                'error': None,
                'source': meta['origin_label'],
            })
        selected_indices = list(range(len(final_archive_records)))
        final_subset_objective_breakdown = {
            'objective_name': 'frontier_union_v10_1d_fix4_dock',
            'frontier_names': [str(record.get('name')) for record in final_archive_records],
            'frontier_sources': [str(record.get('source_lane', 'v10_1d_fix4_dock_frontier')) for record in final_archive_records],
            'fix4_parent_mode': fix4_parent_mode,
            'fix4_anchor_parent_count': int(fix4_anchor_parent_count),
            'fix4_extra_parent_count': int(fix4_extra_parent_count),
        }
        final_subset_trace.append({
            'stage': 'v10_1d_fix4_dock_frontier_union',
            'selected_indices': list(selected_indices),
            'objective_breakdown': final_subset_objective_breakdown,
        })
        logger.info('[SMAN8 fix4-dock] mode=%s parents=%d anchors=%d extras=%d challengers=%d frontier=%s',
                    fix4_parent_mode, len(v10_1d_parent_records), fix4_anchor_parent_count, fix4_extra_parent_count,
                    len(v10_1d_challenger_records), [item.get('name') for item in final_archive_records])
    elif bool(getattr(args, 'enable_v10_1d_frontier', False)):
        v10_pair_summary = llm_meta.get('llm_pair_summary')
        if v10_pair_summary is None:
            v10_pair_summary = build_pair_summary(
                args,
                pair_id=f'{idx1}_{idx2}',
                synergy_idx=int(args.synergy_idx),
                reference_stats=getattr(args, '_reference_stats', None),
                target_atom_count=target_atom_count,
                base_seed_program=llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
                bounds=v4_global_bounds,
            )
        archive_seed_records = load_v9_archive_records(args, chem_balance, logger=logger)
        v10_1d_parent_records = build_v10_1d_parent_pool(
            args,
            archive_seed_records,
            candidate_ranking,
            gen_mols,
            dock_ctx,
            chem_balance,
            logger=logger,
        )
        v10_1d_challenger_records, v10_1d_frontier_records, v10_1d_lane_summary, v10_1d_frontier_summary = build_v10_1d_frontier_pool(
            args,
            v10_1d_parent_records,
            candidate_ranking,
            gen_mols,
            dock_ctx,
            chem_balance,
            logger=logger,
        )
        final_archive_records = list(v10_1d_frontier_records[:max(1, int(getattr(args, 'v10_1d_frontier_size', 16)))])
        candidate_ranking = []
        gen_mols = []
        all_pred_pos = []
        all_pred_v = []
        pred_pos_traj = []
        pred_v_traj = []
        pred_v0_traj = []
        pred_vt_traj = []
        reconstruction_records = []
        union_pool_origin_labels = []
        for rank_idx, record in enumerate(final_archive_records):
            meta = dict(record.get('meta', {}))
            meta['origin_label'] = str(record.get('source_lane', 'v10_1d_frontier'))
            meta['smiles'] = record.get('summary', {}).get('smiles')
            meta['selection_score'] = -float(rank_idx)
            meta['novelty_to_incumbents'] = float(record.get('novelty_to_incumbents', 0.0))
            meta['source_lane'] = str(record.get('source_lane', 'v10_1d_frontier'))
            candidate_ranking.append((int(rank_idx), meta))
            gen_mols.append(record.get('mol'))
            all_pred_pos.append(None)
            all_pred_v.append(None)
            pred_pos_traj.append(None)
            pred_v_traj.append(None)
            pred_v0_traj.append(None)
            pred_vt_traj.append(None)
            union_pool_origin_labels.append(meta['origin_label'])
            reconstruction_records.append({
                'proposal_index': int(rank_idx),
                'num_atoms': int(record.get('mol').GetNumAtoms()) if record.get('mol') is not None else 0,
                'reconstruct_success': record.get('mol') is not None,
                'complete': record.get('mol') is not None,
                'smiles': meta.get('smiles'),
                'error': None,
                'source': meta['origin_label'],
            })
        selected_indices = list(range(len(final_archive_records)))
        final_subset_objective_breakdown = {
            'objective_name': 'frontier_union_v10_1d',
            'frontier_names': [str(record.get('name')) for record in final_archive_records],
            'frontier_sources': [str(record.get('source_lane', 'v10_1d_frontier')) for record in final_archive_records],
        }
        final_subset_trace.append({
            'stage': 'v10_1d_frontier_union',
            'selected_indices': list(selected_indices),
            'objective_breakdown': final_subset_objective_breakdown,
        })
        logger.info('[SMAN8 v10.1d] parents=%d challengers=%d frontier=%s',
                    len(v10_1d_parent_records), len(v10_1d_challenger_records), [item.get('name') for item in final_archive_records])
    elif bool(getattr(args, 'enable_v10_1_hybrid_archive', False)):
        v10_pair_summary = llm_meta.get('llm_pair_summary')
        if v10_pair_summary is None:
            v10_pair_summary = build_pair_summary(
                args,
                pair_id=f'{idx1}_{idx2}',
                synergy_idx=int(args.synergy_idx),
                reference_stats=getattr(args, '_reference_stats', None),
                target_atom_count=target_atom_count,
                base_seed_program=llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
                bounds=v4_global_bounds,
            )
        archive_seed_records = load_v9_archive_records(args, chem_balance, logger=logger)
        v10_1_parent_records = build_v10_1_parent_pool(
            args,
            archive_seed_records,
            candidate_ranking,
            gen_mols,
            dock_ctx,
            chem_balance,
            logger=logger,
        )
        v10_1_llm_action_records, v10_1_llm_product_records, v10_1_rule_product_records, v10_1_meta = build_v10_1_molecule_exploit_pool(
            args,
            dict(v10_pair_summary),
            v10_1_parent_records,
            chem_balance,
            logger=logger,
        )
        v10_1_memory_hits = list(v10_1_meta.get('memory_hits', []))
        v10_1_exploit_gate_summary = dict(v10_1_meta.get('gate_summary', {}))
        llm_meta['llm_local_edit_payloads'].extend([
            {'stage': 'v10_1_hybrid_action', 'payload': item['payload']} for item in v10_1_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_raw'].extend([
            {'stage': 'v10_1_hybrid_action', 'raw': item['raw']} for item in v10_1_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_calls'].extend([
            {'stage': 'v10_1_hybrid_action', 'response': item['parsed']} for item in v10_1_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_errors'].extend([
            {'stage': 'v10_1_hybrid_action', 'error': item['error']} for item in v10_1_meta.get('calls', [])
        ])
        combined_v10_1_records = list(v10_1_llm_product_records) + list(v10_1_rule_product_records)
        gate_metrics = list(v10_1_meta.get('gate_metrics', []))
        cheap_candidates = []
        for local_idx, record in enumerate(combined_v10_1_records):
            mol = record.get('mol')
            if mol is None:
                continue
            meta = dict(record.get('meta', {}))
            cheap_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                [mol],
                ranked_items=[(0, meta)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize'),
                vina_seed=int(args.vina_seed),
            )
            meta.update(cheap_metrics)
            record['meta'] = dict(meta)
            record['raw_score_target_a'] = cheap_metrics.get('score_only_1')
            record['raw_score_target_b'] = cheap_metrics.get('score_only_2')
            record['raw_min_target_a'] = cheap_metrics.get('minimize_1')
            record['raw_min_target_b'] = cheap_metrics.get('minimize_2')
            parent_tanimoto = float(record.get('tanimoto_to_parent', 0.0))
            chem_score = _v8_chem_score(
                float(record.get('summary', {}).get('qed', 0.0)),
                float(record.get('summary', {}).get('sa', 0.0)),
                int(record.get('summary', {}).get('lipinski', 0)),
            )
            similarity_bonus = max(0.0, 1.0 - abs(parent_tanimoto - 0.70))
            cheap_score = (
                0.55 * float(cheap_metrics.get('minimize_proxy', 0.0))
                + 0.15 * float(cheap_metrics.get('score_only_proxy', 0.0))
                + 0.15 * float(chem_score)
                + 0.15 * float(similarity_bonus)
            )
            gate_metrics.append({
                'proposal_name': str(record.get('name')),
                'proposal_index': int(local_idx),
                'stage': 'cheap_gate',
                'parent_name': str(record.get('reference_parent_name')),
                'origin_label': str(record.get('origin_label')),
                'cheap_gate_valid': True,
                'cheap_gate_pass': False,
                'cheap_gate_reason': 'rank_for_budget',
                'cheap_gate_score': float(cheap_score),
                'score_only_valid': bool(cheap_metrics.get('score_only_valid', False)),
                'minimize_valid': bool(cheap_metrics.get('minimize_valid', False)),
                'source_lane': str(record.get('source_lane', 'pool_b_llm_exploit')),
            })
            cheap_candidates.append((int(local_idx), float(cheap_score)))
        cheap_candidates.sort(key=lambda item: float(item[1]), reverse=True)
        cheap_selected = {int(idx) for idx, _ in cheap_candidates[:max(1, int(getattr(args, 'v10_1_full_dock_topk', 8)))]}
        for metric in gate_metrics:
            if metric.get('stage') == 'cheap_gate' and int(metric.get('proposal_index', -1)) in cheap_selected:
                metric['cheap_gate_pass'] = True
        full_valid_records = []
        for local_idx, record in enumerate(combined_v10_1_records):
            if int(local_idx) not in cheap_selected:
                continue
            mol = record.get('mol')
            if mol is None:
                continue
            meta = dict(record.get('meta', {}))
            full_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                [mol],
                ranked_items=[(0, meta)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize', 'dock'),
                vina_seed=int(args.vina_seed),
            )
            meta.update(full_metrics)
            record['meta'] = dict(meta)
            record['raw_full_target_a'] = full_metrics.get('dock_1')
            record['raw_full_target_b'] = full_metrics.get('dock_2')
            record['raw_full_combined'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else float(full_metrics.get('dock_1')) + float(full_metrics.get('dock_2'))
            record['raw_full_bottleneck'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else max(float(full_metrics.get('dock_1')), float(full_metrics.get('dock_2')))
            record['metrics'].update({
                'vina_full_target_a': None if full_metrics.get('dock_1') is None else float(full_metrics.get('dock_1')),
                'vina_full_target_b': None if full_metrics.get('dock_2') is None else float(full_metrics.get('dock_2')),
                'vina_full_combined': None if record.get('raw_full_combined') is None else float(record.get('raw_full_combined')),
                'vina_full_bottleneck': None if record.get('raw_full_bottleneck') is None else float(record.get('raw_full_bottleneck')),
            })
            full_valid = bool(full_metrics.get('dock_valid', False))
            gate_metrics.append({
                'proposal_name': str(record.get('name')),
                'proposal_index': int(local_idx),
                'stage': 'full_gate',
                'parent_name': str(record.get('reference_parent_name')),
                'origin_label': str(record.get('origin_label')),
                'full_gate_valid': bool(full_valid),
                'full_gate_pass': bool(full_valid),
                'full_gate_reason': 'dock_valid' if full_valid else 'dock_invalid',
                'source_lane': str(record.get('source_lane', 'pool_b_llm_exploit')),
            })
            if full_valid:
                full_valid_records.append(record)
        main_parent_records = [dict(record) for record in v10_1_parent_records if str(record.get('source')) == 'pool_a_main'][:1]
        v10_1_final_archive, v10_1_acceptance_log, v10_1_archive_updates, _unused_v10_1_memory_records = accept_into_v10_archive(
            args,
            archive_seed_records,
            full_valid_records,
            main_parent_records,
            logger=logger,
        )
        accepted_lookup = {str(item.get('replacement', '')): dict(item) for item in v10_1_archive_updates}
        for record in v10_1_llm_product_records:
            record['accepted_into_archive'] = str(record.get('name', '')) in accepted_lookup
        for record in v10_1_rule_product_records:
            record['accepted_into_archive'] = str(record.get('name', '')) in accepted_lookup
        accepted_product_records = [
            dict(item) for item in (list(v10_1_llm_product_records) + list(v10_1_rule_product_records))
            if item.get('accepted_into_archive')
        ]
        append_v10_1_memory_records(
            build_v10_1_memory_records(accepted_product_records),
            path_hint=_v10_1_memory_path(args),
        )
        v10_1_exploit_gate_summary.update({
            'cheap_selected': int(len(cheap_selected)),
            'full_valid': int(len(full_valid_records)),
            'llm_full_valid': int(sum(1 for item in full_valid_records if str(item.get('source_lane')) == 'pool_b_llm_exploit')),
            'rule_full_valid': int(sum(1 for item in full_valid_records if str(item.get('source_lane')) == 'pool_b_rule_exploit')),
            'llm_accepted': int(sum(1 for item in v10_1_llm_product_records if item.get('accepted_into_archive'))),
            'rule_accepted': int(sum(1 for item in v10_1_rule_product_records if item.get('accepted_into_archive'))),
            'main_accepted': int(sum(1 for item in v10_1_archive_updates if str(item.get('source_lane')) == 'pool_a_main')),
        })
        final_archive_records = list(v10_1_final_archive[:max(1, int(final_output_count))])
        candidate_ranking = []
        gen_mols = []
        all_pred_pos = []
        all_pred_v = []
        pred_pos_traj = []
        pred_v_traj = []
        pred_v0_traj = []
        pred_vt_traj = []
        reconstruction_records = []
        union_pool_origin_labels = []
        for rank_idx, record in enumerate(final_archive_records):
            meta = dict(record.get('meta', {}))
            meta['origin_label'] = str(record.get('source', record.get('source_lane', 'archive')))
            meta['smiles'] = record.get('summary', {}).get('smiles')
            meta['selection_score'] = float(meta.get('selection_score', 0.0))
            candidate_ranking.append((int(rank_idx), meta))
            gen_mols.append(record.get('mol'))
            all_pred_pos.append(None)
            all_pred_v.append(None)
            pred_pos_traj.append(None)
            pred_v_traj.append(None)
            pred_v0_traj.append(None)
            pred_vt_traj.append(None)
            union_pool_origin_labels.append(meta['origin_label'])
            reconstruction_records.append({
                'proposal_index': int(rank_idx),
                'num_atoms': int(record.get('mol').GetNumAtoms()) if record.get('mol') is not None else 0,
                'reconstruct_success': record.get('mol') is not None,
                'complete': record.get('mol') is not None,
                'smiles': meta.get('smiles'),
                'error': None,
                'source': meta['origin_label'],
            })
        selected_indices = list(range(len(final_archive_records)))
        final_subset_objective_breakdown = {
            'objective_name': 'archive_accept_only_v1',
            'archive_names': [str(record.get('name')) for record in final_archive_records],
            'archive_sources': [str(record.get('source', record.get('source_lane', 'archive'))) for record in final_archive_records],
        }
        final_subset_trace.append({
            'stage': 'v10_1_accept_only_archive',
            'selected_indices': list(selected_indices),
            'objective_breakdown': final_subset_objective_breakdown,
        })
        logger.info('[SMAN8 v10.1] archive updates=%d final_archive=%s',
                    len(v10_1_archive_updates), [item.get('name') for item in v10_1_final_archive])
    elif bool(getattr(args, 'enable_v10_hybrid_archive', False)):
        v10_pair_summary = llm_meta.get('llm_pair_summary')
        if v10_pair_summary is None:
            v10_pair_summary = build_pair_summary(
                args,
                pair_id=f'{idx1}_{idx2}',
                synergy_idx=int(args.synergy_idx),
                reference_stats=getattr(args, '_reference_stats', None),
                target_atom_count=target_atom_count,
                base_seed_program=llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
                bounds=v4_global_bounds,
            )
        archive_seed_records = load_v9_archive_records(args, chem_balance, logger=logger)
        v10_parent_records = build_v10_parent_pool(
            args,
            archive_seed_records,
            candidate_ranking,
            gen_mols,
            dock_ctx,
            chem_balance,
            logger=logger,
        )
        v10_llm_exploit_records, v10_rule_exploit_records, v10_meta = build_v10_molecule_exploit_pool(
            args,
            dict(v10_pair_summary),
            v10_parent_records,
            chem_balance,
            logger=logger,
        )
        v10_memory_hits = list(v10_meta.get('memory_hits', []))
        v10_exploit_gate_summary = dict(v10_meta.get('gate_summary', {}))
        llm_meta['llm_local_edit_payloads'].extend([
            {'stage': 'v10_hybrid_mutation', 'payload': item['payload']} for item in v10_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_raw'].extend([
            {'stage': 'v10_hybrid_mutation', 'raw': item['raw']} for item in v10_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_calls'].extend([
            {'stage': 'v10_hybrid_mutation', 'response': item['parsed']} for item in v10_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_errors'].extend([
            {'stage': 'v10_hybrid_mutation', 'error': item['error']} for item in v10_meta.get('calls', [])
        ])
        combined_v10_records = list(v10_llm_exploit_records) + list(v10_rule_exploit_records)
        cheap_candidates = []
        gate_metrics = list(v10_meta.get('gate_metrics', []))
        for local_idx, record in enumerate(combined_v10_records):
            mol = record.get('mol')
            if mol is None:
                continue
            meta = dict(record.get('meta', {}))
            cheap_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                [mol],
                ranked_items=[(0, meta)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize'),
                vina_seed=int(args.vina_seed),
            )
            meta.update(cheap_metrics)
            record['meta'] = dict(meta)
            record['raw_score_target_a'] = cheap_metrics.get('score_only_1')
            record['raw_score_target_b'] = cheap_metrics.get('score_only_2')
            record['raw_min_target_a'] = cheap_metrics.get('minimize_1')
            record['raw_min_target_b'] = cheap_metrics.get('minimize_2')
            parent_tanimoto = float(record.get('tanimoto_to_parent', 0.0))
            chem_score = _v8_chem_score(
                float(record.get('summary', {}).get('qed', 0.0)),
                float(record.get('summary', {}).get('sa', 0.0)),
                int(record.get('summary', {}).get('lipinski', 0)),
            )
            similarity_bonus = max(0.0, 1.0 - abs(parent_tanimoto - 0.70))
            cheap_score = (
                0.55 * float(cheap_metrics.get('minimize_proxy', 0.0))
                + 0.15 * float(cheap_metrics.get('score_only_proxy', 0.0))
                + 0.15 * float(chem_score)
                + 0.15 * float(similarity_bonus)
            )
            gate_metrics.append({
                'proposal_name': str(record.get('name')),
                'proposal_index': int(local_idx),
                'stage': 'cheap_gate',
                'parent_name': str(record.get('reference_parent_name')),
                'origin_label': str(record.get('origin_label')),
                'cheap_gate_valid': True,
                'cheap_gate_pass': False,
                'cheap_gate_reason': 'rank_for_budget',
                'cheap_gate_score': float(cheap_score),
                'score_only_valid': bool(cheap_metrics.get('score_only_valid', False)),
                'minimize_valid': bool(cheap_metrics.get('minimize_valid', False)),
            })
            cheap_candidates.append((int(local_idx), float(cheap_score)))
        cheap_candidates.sort(key=lambda item: float(item[1]), reverse=True)
        cheap_selected = {int(idx) for idx, _ in cheap_candidates[:max(1, int(getattr(args, 'v10_full_dock_topk', 8)))]}
        for metric in gate_metrics:
            if metric.get('stage') == 'cheap_gate' and int(metric.get('proposal_index', -1)) in cheap_selected:
                metric['cheap_gate_pass'] = True
        full_valid_records = []
        for local_idx, record in enumerate(combined_v10_records):
            if int(local_idx) not in cheap_selected:
                continue
            mol = record.get('mol')
            if mol is None:
                continue
            meta = dict(record.get('meta', {}))
            full_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                [mol],
                ranked_items=[(0, meta)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize', 'dock'),
                vina_seed=int(args.vina_seed),
            )
            meta.update(full_metrics)
            record['meta'] = dict(meta)
            record['raw_full_target_a'] = full_metrics.get('dock_1')
            record['raw_full_target_b'] = full_metrics.get('dock_2')
            record['raw_full_combined'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else float(full_metrics.get('dock_1')) + float(full_metrics.get('dock_2'))
            record['raw_full_bottleneck'] = None if None in (full_metrics.get('dock_1'), full_metrics.get('dock_2')) else max(float(full_metrics.get('dock_1')), float(full_metrics.get('dock_2')))
            record['metrics'].update({
                'vina_full_target_a': None if full_metrics.get('dock_1') is None else float(full_metrics.get('dock_1')),
                'vina_full_target_b': None if full_metrics.get('dock_2') is None else float(full_metrics.get('dock_2')),
                'vina_full_combined': None if record.get('raw_full_combined') is None else float(record.get('raw_full_combined')),
                'vina_full_bottleneck': None if record.get('raw_full_bottleneck') is None else float(record.get('raw_full_bottleneck')),
            })
            full_valid = bool(full_metrics.get('dock_valid', False))
            gate_metrics.append({
                'proposal_name': str(record.get('name')),
                'proposal_index': int(local_idx),
                'stage': 'full_gate',
                'parent_name': str(record.get('reference_parent_name')),
                'origin_label': str(record.get('origin_label')),
                'full_gate_valid': bool(full_valid),
                'full_gate_pass': bool(full_valid),
                'full_gate_reason': 'dock_valid' if full_valid else 'dock_invalid',
            })
            if full_valid:
                full_valid_records.append(record)
        main_parent_records = [dict(record) for record in v10_parent_records if str(record.get('source')) == 'pool_a_main'][:1]
        v10_final_archive, v10_acceptance_log, v10_archive_updates, v10_memory_records = accept_into_v10_archive(
            args,
            archive_seed_records,
            full_valid_records,
            main_parent_records,
            logger=logger,
        )
        append_v10_memory_records(v10_memory_records, path_hint=_v10_memory_path(args))
        accepted_lookup = {str(item.get('replacement', '')): dict(item) for item in v10_archive_updates}
        for record in v10_llm_exploit_records:
            record['accepted_into_archive'] = str(record.get('name', '')) in accepted_lookup
        for record in v10_rule_exploit_records:
            record['accepted_into_archive'] = str(record.get('name', '')) in accepted_lookup
        v10_exploit_gate_summary.update({
            'cheap_selected': int(len(cheap_selected)),
            'full_valid': int(len(full_valid_records)),
            'llm_legal': int(len(v10_llm_exploit_records)),
            'rule_legal': int(len(v10_rule_exploit_records)),
            'llm_full_valid': int(sum(1 for item in full_valid_records if str(item.get('source_lane')) == 'pool_b_llm_exploit')),
            'rule_full_valid': int(sum(1 for item in full_valid_records if str(item.get('source_lane')) == 'pool_b_rule_exploit')),
            'llm_accepted': int(sum(1 for item in v10_llm_exploit_records if item.get('accepted_into_archive'))),
            'rule_accepted': int(sum(1 for item in v10_rule_exploit_records if item.get('accepted_into_archive'))),
            'main_accepted': int(sum(1 for item in v10_archive_updates if str(item.get('source_lane')) == 'pool_a_main')),
        })
        v9_exploit_gate_metrics = list(gate_metrics)
        final_archive_records = list(v10_final_archive[:max(1, int(final_output_count))])
        candidate_ranking = []
        gen_mols = []
        all_pred_pos = []
        all_pred_v = []
        pred_pos_traj = []
        pred_v_traj = []
        pred_v0_traj = []
        pred_vt_traj = []
        reconstruction_records = []
        union_pool_origin_labels = []
        for rank_idx, record in enumerate(final_archive_records):
            meta = dict(record.get('meta', {}))
            meta['origin_label'] = str(record.get('source', record.get('source_lane', 'archive')))
            meta['smiles'] = record.get('summary', {}).get('smiles')
            meta['selection_score'] = float(meta.get('selection_score', 0.0))
            candidate_ranking.append((int(rank_idx), meta))
            gen_mols.append(record.get('mol'))
            all_pred_pos.append(None)
            all_pred_v.append(None)
            pred_pos_traj.append(None)
            pred_v_traj.append(None)
            pred_v0_traj.append(None)
            pred_vt_traj.append(None)
            union_pool_origin_labels.append(meta['origin_label'])
            reconstruction_records.append({
                'proposal_index': int(rank_idx),
                'num_atoms': int(record.get('mol').GetNumAtoms()) if record.get('mol') is not None else 0,
                'reconstruct_success': record.get('mol') is not None,
                'complete': record.get('mol') is not None,
                'smiles': meta.get('smiles'),
                'error': None,
                'source': meta['origin_label'],
            })
        selected_indices = list(range(len(final_archive_records)))
        final_subset_objective_breakdown = {
            'objective_name': 'archive_accept_only_v1',
            'archive_names': [str(record.get('name')) for record in final_archive_records],
            'archive_sources': [str(record.get('source', record.get('source_lane', 'archive'))) for record in final_archive_records],
        }
        final_subset_trace.append({
            'stage': 'v10_archive_accept_only',
            'selected_indices': list(selected_indices),
        })
        v9_archive_init = list(archive_seed_records)
    elif bool(getattr(args, 'enable_v9_accept_only_archive', False)):
        v9_pair_summary = llm_meta.get('llm_pair_summary')
        if v9_pair_summary is None:
            v9_pair_summary = build_pair_summary(
                args,
                pair_id=f'{idx1}_{idx2}',
                synergy_idx=int(args.synergy_idx),
                reference_stats=getattr(args, '_reference_stats', None),
                target_atom_count=target_atom_count,
                base_seed_program=llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
                bounds=v4_global_bounds,
            )
        v9_archive_init = load_v9_archive_records(args, chem_balance, logger=logger)
        v9_parent_records = build_v9_parent_pool(
            args,
            v9_archive_init,
            candidate_ranking,
            gen_mols,
            dock_ctx,
            chem_balance,
            logger=logger,
        )
        v9_molecule_exploit_records, v9_exploit_gate_metrics, v9_calls = build_v9_molecule_exploit_pool(
            args,
            dict(v9_pair_summary),
            v9_parent_records,
            chem_balance,
            logger=logger,
        )
        llm_meta['llm_local_edit_payloads'].extend([
            {'stage': 'v9_molecule_mutation', 'payload': item['payload']} for item in v9_calls
        ])
        llm_meta['llm_local_edit_raw'].extend([
            {'stage': 'v9_molecule_mutation', 'raw': item['raw']} for item in v9_calls
        ])
        llm_meta['llm_local_edit_calls'].extend([
            {'stage': 'v9_molecule_mutation', 'response': item['parsed']} for item in v9_calls
        ])
        llm_meta['llm_local_edit_errors'].extend([
            {'stage': 'v9_molecule_mutation', 'error': item['error']} for item in v9_calls
        ])
        cheap_candidates = []
        cheap_gate_metrics = []
        full_gate_metrics = []
        for local_idx, record in enumerate(v9_molecule_exploit_records):
            mol = record.get('mol')
            if mol is None:
                continue
            meta = dict(record.get('meta', {}))
            cheap_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                [mol],
                ranked_items=[(0, meta)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize'),
                vina_seed=int(args.vina_seed),
            )
            meta.update(cheap_metrics)
            record['raw_score_target_a'] = cheap_metrics.get('score_only_1')
            record['raw_score_target_b'] = cheap_metrics.get('score_only_2')
            record['raw_min_target_a'] = cheap_metrics.get('minimize_1')
            record['raw_min_target_b'] = cheap_metrics.get('minimize_2')
            record['metrics'].update({
                'vina_score_target_a': None if cheap_metrics.get('score_only_1') is None else float(cheap_metrics.get('score_only_1')),
                'vina_score_target_b': None if cheap_metrics.get('score_only_2') is None else float(cheap_metrics.get('score_only_2')),
                'vina_score_combined': None if cheap_metrics.get('score_only_combined') is None else float(cheap_metrics.get('score_only_combined')),
                'vina_min_target_a': None if cheap_metrics.get('minimize_1') is None else float(cheap_metrics.get('minimize_1')),
                'vina_min_target_b': None if cheap_metrics.get('minimize_2') is None else float(cheap_metrics.get('minimize_2')),
                'vina_min_combined': None if cheap_metrics.get('minimize_combined') is None else float(cheap_metrics.get('minimize_combined')),
            })
            cheap_valid = bool(cheap_metrics.get('minimize_valid', False) or cheap_metrics.get('score_only_valid', False))
            cheap_reason = 'cheap_invalid'
            cheap_score = None
            if bool(cheap_metrics.get('minimize_valid', False)) and bool(cheap_metrics.get('score_only_valid', False)):
                cheap_reason = 'score_and_minimize'
                cheap_score = (
                    0.65 * float(cheap_metrics.get('minimize_proxy', 0.0))
                    + 0.35 * float(cheap_metrics.get('score_only_proxy', 0.0))
                )
            elif bool(cheap_metrics.get('minimize_valid', False)):
                cheap_reason = 'minimize_only'
                cheap_score = float(cheap_metrics.get('minimize_proxy', 0.0))
            elif bool(cheap_metrics.get('score_only_valid', False)):
                cheap_reason = 'score_only_only'
                cheap_score = float(cheap_metrics.get('score_only_proxy', 0.0))
            cheap_gate_metrics.append({
                'proposal_index': int(local_idx),
                'stage': 'cheap_gate',
                'parent_name': record.get('reference_parent_name'),
                'origin_label': 'pool_b_molecule_exploit',
                'cheap_gate_valid': bool(cheap_valid),
                'cheap_gate_pass': False,
                'cheap_gate_reason': cheap_reason,
                'cheap_gate_score': None if cheap_score is None else float(cheap_score),
            })
            if cheap_valid and cheap_score is not None:
                cheap_candidates.append((int(local_idx), float(cheap_score)))
        cheap_candidates.sort(key=lambda item: float(item[1]), reverse=True)
        cheap_selected = {int(idx) for idx, _ in cheap_candidates[:max(1, int(getattr(args, 'v9_full_dock_topk', 8)))]}
        for metric in cheap_gate_metrics:
            if int(metric.get('proposal_index', -1)) in cheap_selected:
                metric['cheap_gate_pass'] = True
        accepted_exploit_records = []
        for local_idx, record in enumerate(v9_molecule_exploit_records):
            if local_idx not in cheap_selected:
                continue
            mol = record.get('mol')
            if mol is None:
                continue
            meta = dict(record.get('meta', {}))
            full_metrics = score_noise_program_docking_proxy(
                dock_ctx,
                [mol],
                ranked_items=[(0, meta)],
                topk=1,
                exhaustiveness=int(getattr(args, 'final_delayed_exhaustiveness', 8)),
                probe_modes=('score_only', 'minimize', 'dock'),
                vina_seed=int(args.vina_seed),
            )
            meta.update(full_metrics)
            record['meta'] = dict(meta)
            record['raw_full_target_a'] = full_metrics.get('dock_1')
            record['raw_full_target_b'] = full_metrics.get('dock_2')
            if full_metrics.get('dock_1') is not None and full_metrics.get('dock_2') is not None:
                record['raw_full_combined'] = float(full_metrics.get('dock_1')) + float(full_metrics.get('dock_2'))
                record['raw_full_bottleneck'] = max(float(full_metrics.get('dock_1')), float(full_metrics.get('dock_2')))
            record['metrics'].update({
                'vina_full_target_a': None if full_metrics.get('dock_1') is None else float(full_metrics.get('dock_1')),
                'vina_full_target_b': None if full_metrics.get('dock_2') is None else float(full_metrics.get('dock_2')),
                'vina_full_combined': None if record.get('raw_full_combined') is None else float(record.get('raw_full_combined')),
                'vina_full_bottleneck': None if record.get('raw_full_bottleneck') is None else float(record.get('raw_full_bottleneck')),
            })
            full_valid = bool(full_metrics.get('dock_valid', False))
            full_gate_metrics.append({
                'proposal_index': int(local_idx),
                'stage': 'full_gate',
                'parent_name': record.get('reference_parent_name'),
                'origin_label': 'pool_b_molecule_exploit',
                'full_gate_valid': bool(full_valid),
                'full_gate_pass': bool(full_valid),
                'full_gate_reason': 'dock_valid' if full_valid else 'dock_invalid',
            })
            if full_valid:
                accepted_exploit_records.append(record)
        v9_exploit_gate_metrics.extend(cheap_gate_metrics)
        v9_exploit_gate_metrics.extend(full_gate_metrics)
        main_parent_records = [dict(record) for record in v9_parent_records if str(record.get('source')) == 'pool_a_main'][:2]
        v9_final_archive, v9_acceptance_log, v9_archive_updates = accept_into_v9_archive(
            args,
            v9_archive_init,
            accepted_exploit_records,
            main_parent_records,
            logger=logger,
        )
        final_archive_records = list(v9_final_archive[:max(1, int(final_output_count))])
        candidate_ranking = []
        gen_mols = []
        all_pred_pos = []
        all_pred_v = []
        pred_pos_traj = []
        pred_v_traj = []
        pred_v0_traj = []
        pred_vt_traj = []
        reconstruction_records = []
        union_pool_origin_labels = []
        for rank_idx, record in enumerate(final_archive_records):
            meta = dict(record.get('meta', {}))
            meta['origin_label'] = str(record.get('source', record.get('source_lane', 'archive')))
            meta['smiles'] = record.get('summary', {}).get('smiles')
            meta['selection_score'] = float(meta.get('selection_score', 0.0))
            candidate_ranking.append((int(rank_idx), meta))
            gen_mols.append(record.get('mol'))
            all_pred_pos.append(None)
            all_pred_v.append(None)
            pred_pos_traj.append(None)
            pred_v_traj.append(None)
            pred_v0_traj.append(None)
            pred_vt_traj.append(None)
            union_pool_origin_labels.append(meta['origin_label'])
            reconstruction_records.append({
                'proposal_index': int(rank_idx),
                'num_atoms': int(record.get('mol').GetNumAtoms()) if record.get('mol') is not None else 0,
                'reconstruct_success': record.get('mol') is not None,
                'complete': record.get('mol') is not None,
                'smiles': meta.get('smiles'),
                'error': None,
                'source': meta['origin_label'],
            })
        selected_indices = list(range(len(final_archive_records)))
        final_subset_objective_breakdown = {
            'objective_name': 'archive_accept_only_v1',
            'archive_names': [str(record.get('name')) for record in final_archive_records],
            'archive_sources': [str(record.get('source', record.get('source_lane', 'archive'))) for record in final_archive_records],
        }
        final_subset_trace.append({
            'stage': 'v9_archive_accept_only',
            'selected_indices': list(selected_indices),
            'objective_breakdown': dict(final_subset_objective_breakdown),
        })
        logger.info('Selected top-%d SMAN8 v9 archive candidates: %s', final_output_count, selected_indices)
    elif bool(getattr(args, 'enable_v8_molecule_exploit', False)):
        control_entries = load_control_pool_baseline(args, logger=logger) if bool(getattr(args, 'enable_v4_control_pool', False)) else []
        control_pool_baseline_topk = [dict(entry['meta']) for entry in control_entries]
        v8_pair_summary = llm_meta.get('llm_pair_summary')
        if v8_pair_summary is None:
            v8_pair_summary = build_pair_summary(
                args,
                pair_id=f'{idx1}_{idx2}',
                synergy_idx=int(args.synergy_idx),
                reference_stats=getattr(args, '_reference_stats', None),
                target_atom_count=target_atom_count,
                base_seed_program=llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
                bounds=v4_global_bounds,
            )
        v8_parent_records = build_v8_molecule_parent_pool(
            args,
            chem_balance,
            control_entries,
            candidate_ranking,
            gen_mols,
            dock_ctx,
            logger=logger,
        )
        v8_molecule_exploit_records, v8_exploit_gate_metrics, v8_calls = build_v8_molecule_exploit_pool(
            args,
            dict(v8_pair_summary),
            v8_parent_records,
            chem_balance,
            logger=logger,
        )
        llm_meta['llm_local_edit_payloads'].extend([
            {'stage': 'v8_molecule_exploit', 'payload': item['payload']} for item in v8_calls
        ])
        llm_meta['llm_local_edit_raw'].extend([
            {'stage': 'v8_molecule_exploit', 'raw': item['raw']} for item in v8_calls
        ])
        llm_meta['llm_local_edit_calls'].extend([
            {'stage': 'v8_molecule_exploit', 'response': item['parsed']} for item in v8_calls
        ])
        llm_meta['llm_local_edit_errors'].extend([
            {'stage': 'v8_molecule_exploit', 'error': item['error']} for item in v8_calls
        ])
        exploit_candidate_ranking, full_gate_metrics, v8_parent_margin_metrics = gate_v8_molecule_candidates(
            args,
            dock_ctx,
            v8_molecule_exploit_records,
            logger=logger,
        )
        v8_exploit_gate_metrics.extend(full_gate_metrics)
        v8_gate_summary = {
            'parents': int(len(v8_parent_records)),
            'accepted_after_chem': int(len(v8_molecule_exploit_records)),
            'cheap_valid': int(sum(1 for item in v8_exploit_gate_metrics if item.get('stage') == 'cheap_gate' and item.get('cheap_gate_valid'))),
            'cheap_pass': int(sum(1 for item in v8_exploit_gate_metrics if item.get('stage') == 'cheap_gate' and item.get('cheap_gate_pass'))),
            'full_valid': int(sum(1 for item in v8_exploit_gate_metrics if item.get('stage') == 'full_gate' and item.get('full_gate_valid'))),
            'full_pass': int(sum(1 for item in v8_exploit_gate_metrics if item.get('stage') == 'full_gate' and item.get('full_gate_pass'))),
        }
        exploit_mols = [record['mol'] for record in v8_molecule_exploit_records]
        main_count = len(gen_mols)
        union_mols = list(gen_mols)
        union_pred_pos = list(all_pred_pos)
        union_pred_v = list(all_pred_v)
        union_pos_traj = list(pred_pos_traj)
        union_v_traj = list(pred_v_traj)
        union_v0_traj = list(pred_v0_traj)
        union_vt_traj = list(pred_vt_traj)
        union_candidate_ranking = [(int(idx), dict(meta)) for idx, meta in candidate_ranking]
        union_pool_origin_labels = list(proposal_origin_labels[:main_count])
        union_reconstruction_records = list(reconstruction_records)
        for local_idx, meta in exploit_candidate_ranking:
            local_idx = int(local_idx)
            global_idx = main_count + (len(union_mols) - main_count)
            union_mols.append(exploit_mols[local_idx])
            union_pred_pos.append(None)
            union_pred_v.append(None)
            union_pos_traj.append(None)
            union_v_traj.append(None)
            union_v0_traj.append(None)
            union_vt_traj.append(None)
            merged_meta = dict(meta)
            merged_meta['origin_label'] = 'pool_b_molecule_exploit'
            union_candidate_ranking.append((int(global_idx), merged_meta))
            union_pool_origin_labels.append('pool_b_molecule_exploit')
            union_reconstruction_records.append({
                'proposal_index': int(local_idx),
                'num_atoms': int(exploit_mols[local_idx].GetNumAtoms()) if exploit_mols[local_idx] is not None else 0,
                'reconstruct_success': exploit_mols[local_idx] is not None,
                'complete': exploit_mols[local_idx] is not None,
                'smiles': merged_meta.get('smiles'),
                'error': None,
                'source': 'pool_b_molecule_exploit',
                'union_global_index': int(global_idx),
            })
        union_pool_no_dock_ranking = list(union_candidate_ranking)
        union_stage1_ranking = build_stage1_union_ranking(union_candidate_ranking, args, chem_balance=chem_balance)
        union_dock_ranking, union_pool_dock_metrics = rerank_union_candidates_with_control(
            args,
            dock_ctx,
            union_mols,
            union_stage1_ranking,
            union_pool_origin_labels,
            chem_balance=chem_balance,
        )
        union_pool_stage1_ranking = list(union_stage1_ranking)
        union_pool_stage2_dock_ranking = list(union_dock_ranking)
        covered = [
            int(idx) for idx, meta in union_dock_ranking[:max(int(final_output_count), int(getattr(args, 'v8_full_dock_topk', 6)))]
            if meta.get('dock_1') is not None and meta.get('dock_2') is not None
        ]
        union_pool_stage2_full_dock_coverage = {
            'requested_stage2_topk': int(getattr(args, 'v8_full_dock_topk', 6)),
            'covered_indices': covered,
            'covered_count': int(len(covered)),
        }
        chosen_indices, final_subset_objective_breakdown = select_candidate_subset_dock_first(
            union_dock_ranking,
            union_mols,
            final_output_count,
            args,
            logger=logger,
        )
        final_subset_trace.append({
            'stage': 'union_stage2_dock_first_v8',
            'selected_indices': list(chosen_indices),
            'objective_breakdown': final_subset_objective_breakdown,
        })
        if len(chosen_indices) < final_output_count:
            selected_set = set(chosen_indices)
            for idx, mol in enumerate(union_mols):
                if mol is not None and idx not in selected_set:
                    chosen_indices.append(idx)
                    selected_set.add(idx)
                if len(chosen_indices) >= final_output_count:
                    break
        selected_indices = list(chosen_indices[:final_output_count])
        candidate_ranking = list(union_dock_ranking)
        reranked_candidates = list(union_dock_ranking)
        delayed_reranked_candidates = []
        all_pred_pos = [union_pred_pos[idx] for idx in selected_indices]
        all_pred_v = [union_pred_v[idx] for idx in selected_indices]
        pred_pos_traj = [union_pos_traj[idx] for idx in selected_indices]
        pred_v_traj = [union_v_traj[idx] for idx in selected_indices]
        pred_v0_traj = [union_v0_traj[idx] for idx in selected_indices]
        pred_vt_traj = [union_vt_traj[idx] for idx in selected_indices]
        gen_mols = [union_mols[idx] for idx in selected_indices]
        reconstruction_records = union_reconstruction_records
        logger.info(f'Selected top-{final_output_count} SMAN8 v8 dock-first candidates: {selected_indices}')
    elif bool(getattr(args, 'enable_v7_teacher_pool', False)):
        control_entries = load_control_pool_baseline(args, logger=logger) if bool(getattr(args, 'enable_v4_control_pool', False)) else []
        control_pool_baseline_topk = [dict(entry['meta']) for entry in control_entries]
        v7_pair_summary = llm_meta.get('llm_pair_summary')
        if v7_pair_summary is None:
            v7_pair_summary = build_pair_summary(
                args,
                pair_id=f'{idx1}_{idx2}',
                synergy_idx=int(args.synergy_idx),
                reference_stats=getattr(args, '_reference_stats', None),
                target_atom_count=target_atom_count,
                base_seed_program=llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
                bounds=v4_global_bounds,
            )
        teacher_records, teacher_meta = build_v7_teacher_pool(
            args,
            dict(v7_pair_summary),
            chem_balance,
            control_entries,
            candidate_ranking,
            gen_mols,
            ranked_trials,
            llm_meta.get('guided_seed_program') or make_guided_seed_program(args),
            dock_ctx,
            logger=logger,
        )
        llm_meta['llm_local_edit_payloads'].extend([
            {'stage': 'v7_teacher', 'payload': item['payload']} for item in teacher_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_raw'].extend([
            {'stage': 'v7_teacher', 'raw': item['raw']} for item in teacher_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_calls'].extend([
            {'stage': 'v7_teacher', 'response': item['parsed']} for item in teacher_meta.get('calls', [])
        ])
        llm_meta['llm_local_edit_errors'].extend([
            {'stage': 'v7_teacher', 'error': item['error']} for item in teacher_meta.get('calls', [])
        ])
        teacher_records = list(teacher_meta.get('teacher_records', []))
        edit_memory_hits.extend(list(teacher_meta.get('memory_hits', [])))
        exploit_programs_v7, teacher_program_records = build_v7_teacher_exploit_programs(
            args,
            teacher_records,
            v4_global_bounds,
            logger=logger,
        )
        exploit_pred_pos = []
        exploit_pred_v = []
        exploit_pos_traj = []
        exploit_v_traj = []
        exploit_v0_traj = []
        exploit_vt_traj = []
        exploit_time_list = []
        exploit_logs = []
        exploit_reconstruction_records = []
        exploit_child_records = []
        for exploit in exploit_programs_v7:
            local_proposal_index = len(exploit_pred_pos)
            run_pred_pos, run_pred_v, run_pos_traj, run_v_traj, run_v0_traj, run_vt_traj, run_time_list, run_logs = run_sman3_program(
                model, data_1, data_2, 1,
                batch_size=1, device=args.device,
                config=config,
                base_rotation_1=base_rotation_1,
                base_translation_1=base_translation_1,
                base_sman_config=sman_config,
                prior_pos=prior_pos,
                prior_v=None if reference_atom_prior is None else reference_atom_prior['prior_v'].to(args.device),
                prior_num_atoms=target_atom_count,
                program=dict(exploit['program']),
            )
            exploit_pred_pos.extend(run_pred_pos)
            exploit_pred_v.extend(run_pred_v)
            exploit_pos_traj.extend(run_pos_traj)
            exploit_v_traj.extend(run_v_traj)
            exploit_v0_traj.extend(run_v0_traj)
            exploit_vt_traj.extend(run_vt_traj)
            exploit_time_list.extend(run_time_list)
            exploit_logs.extend(run_logs if isinstance(run_logs, list) else [run_logs])
            record = {
                'program': dict(exploit['program']),
                'teacher_id': exploit.get('teacher_id'),
                'teacher_parent_name': exploit.get('teacher_parent_name'),
                'reference_program_name': exploit.get('reference_program_name'),
                'directive': exploit.get('directive'),
                'repair_directive': exploit.get('repair_directive'),
                'magnitude': exploit.get('magnitude'),
                'proposal_index': local_proposal_index,
                'proposal_count': len(run_pred_pos),
                'origin_label': 'pool_b_teacher_exploit',
                'teacher_record': dict(exploit.get('teacher_record', {})),
            }
            exploit_child_records.append(record)
            local_edit_pool_records.append(dict(record))
        if exploit_pred_pos:
            exploit_mols, _, _, exploit_reconstruction_records = reconstruct_generated_mols(exploit_pred_pos, exploit_pred_v)
            exploit_candidate_ranking = rank_sman_candidates(
                model, data_1, data_2, exploit_pred_pos, exploit_pred_v, exploit_mols, args.device,
                batch_size=1,
                target_atom_count=target_atom_count,
                chem_balance=chem_balance,
            )
            exploit_candidate_ranking, teacher_match_metrics, teacher_margin_metrics, teacher_beat_gate_metrics = gate_v7_teacher_candidates(
                args,
                dock_ctx,
                chem_balance,
                exploit_mols,
                exploit_candidate_ranking,
                exploit_child_records,
                logger=logger,
            )
        else:
            exploit_mols = []
            exploit_candidate_ranking = []
        main_count = len(gen_mols)
        union_mols = list(gen_mols)
        union_pred_pos = list(all_pred_pos)
        union_pred_v = list(all_pred_v)
        union_pos_traj = list(pred_pos_traj)
        union_v_traj = list(pred_v_traj)
        union_v0_traj = list(pred_v0_traj)
        union_vt_traj = list(pred_vt_traj)
        union_candidate_ranking = [(int(idx), dict(meta)) for idx, meta in candidate_ranking]
        union_pool_origin_labels = list(proposal_origin_labels[:main_count])
        union_reconstruction_records = list(reconstruction_records)
        selected_exploit_globals = []
        exploit_meta_map = {int(idx): dict(meta) for idx, meta in exploit_candidate_ranking}
        for local_idx, meta in exploit_candidate_ranking:
            global_idx = main_count + len(selected_exploit_globals)
            local_idx = int(local_idx)
            union_mols.append(exploit_mols[local_idx])
            union_pred_pos.append(exploit_pred_pos[local_idx])
            union_pred_v.append(exploit_pred_v[local_idx])
            union_pos_traj.append(exploit_pos_traj[local_idx] if local_idx < len(exploit_pos_traj) else None)
            union_v_traj.append(exploit_v_traj[local_idx] if local_idx < len(exploit_v_traj) else None)
            union_v0_traj.append(exploit_v0_traj[local_idx] if local_idx < len(exploit_v0_traj) else None)
            union_vt_traj.append(exploit_vt_traj[local_idx] if local_idx < len(exploit_vt_traj) else None)
            merged_meta = dict(meta)
            merged_meta['origin_label'] = 'pool_b_teacher_exploit'
            union_candidate_ranking.append((int(global_idx), merged_meta))
            union_pool_origin_labels.append('pool_b_teacher_exploit')
            rec = dict(exploit_reconstruction_records[local_idx]) if local_idx < len(exploit_reconstruction_records) else {'proposal_index': local_idx}
            rec['source'] = 'pool_b_teacher_exploit'
            rec['union_global_index'] = int(global_idx)
            union_reconstruction_records.append(rec)
            selected_exploit_globals.append(int(global_idx))
        union_pool_no_dock_ranking = list(union_candidate_ranking)
        union_stage1_ranking = build_stage1_union_ranking(union_candidate_ranking, args, chem_balance=chem_balance)
        union_dock_ranking, union_pool_dock_metrics = rerank_union_candidates_with_control(
            args,
            dock_ctx,
            union_mols,
            union_stage1_ranking,
            union_pool_origin_labels,
            chem_balance=chem_balance,
        )
        union_pool_stage1_ranking = list(union_stage1_ranking)
        union_pool_stage2_dock_ranking = list(union_dock_ranking)
        covered = [
            int(idx) for idx, meta in union_dock_ranking[:max(int(final_output_count), int(getattr(args, 'v6_union_stage2_topk', 10)))]
            if meta.get('dock_1') is not None and meta.get('dock_2') is not None
        ]
        union_pool_stage2_full_dock_coverage = {
            'requested_stage2_topk': int(getattr(args, 'v6_union_stage2_topk', 10)),
            'covered_indices': covered,
            'covered_count': int(len(covered)),
        }
        chosen_indices, final_subset_objective_breakdown = select_candidate_subset_dock_first(
            union_dock_ranking,
            union_mols,
            final_output_count,
            args,
            logger=logger,
        )
        final_subset_trace.append({
            'stage': 'union_stage2_dock_first_v7',
            'selected_indices': list(chosen_indices),
            'objective_breakdown': final_subset_objective_breakdown,
        })
        if len(chosen_indices) < final_output_count:
            selected_set = set(chosen_indices)
            for idx, mol in enumerate(union_mols):
                if mol is not None and idx not in selected_set:
                    chosen_indices.append(idx)
                    selected_set.add(idx)
                if len(chosen_indices) >= final_output_count:
                    break
        selected_indices = list(chosen_indices[:final_output_count])
        candidate_ranking = list(union_dock_ranking)
        reranked_candidates = list(union_dock_ranking)
        delayed_reranked_candidates = []
        all_pred_pos = [union_pred_pos[idx] for idx in selected_indices]
        all_pred_v = [union_pred_v[idx] for idx in selected_indices]
        pred_pos_traj = [union_pos_traj[idx] for idx in selected_indices]
        pred_v_traj = [union_v_traj[idx] for idx in selected_indices]
        pred_v0_traj = [union_v0_traj[idx] for idx in selected_indices]
        pred_vt_traj = [union_vt_traj[idx] for idx in selected_indices]
        gen_mols = [union_mols[idx] for idx in selected_indices]
        reconstruction_records = union_reconstruction_records
        logger.info(f'Selected top-{final_output_count} SMAN8 v7 dock-first candidates: {selected_indices}')
    elif bool(getattr(args, 'enable_v4_control_pool', False)) or bool(getattr(args, 'enable_v4_final_local_edit', False)):
        control_entries = load_control_pool_baseline(args, logger=logger)
        control_pool_baseline_topk = [dict(entry['meta']) for entry in control_entries]
        union_mols, union_candidate_ranking, union_pool_origin_labels, union_reconstruction_records, control_subset_globals = build_union_pool(
            candidate_ranking,
            gen_mols,
            reconstruction_records,
            control_entries,
            proposal_origin_labels,
        )
        union_pred_pos = list(all_pred_pos) + [None] * len(control_entries)
        union_pred_v = list(all_pred_v) + [None] * len(control_entries)
        union_pos_traj = list(pred_pos_traj) + [None] * len(control_entries)
        union_v_traj = list(pred_v_traj) + [None] * len(control_entries)
        union_v0_traj = list(pred_v0_traj) + [None] * len(control_entries)
        union_vt_traj = list(pred_vt_traj) + [None] * len(control_entries)
        union_stage1_ranking = build_stage1_union_ranking(union_candidate_ranking, args, chem_balance=chem_balance)
        union_dock_ranking, union_pool_dock_metrics = rerank_union_candidates_with_control(
            args,
            dock_ctx,
            union_mols,
            union_stage1_ranking,
            union_pool_origin_labels,
            chem_balance=chem_balance,
        )
        union_pool_no_dock_ranking = list(union_candidate_ranking)
        union_pool_stage1_ranking = list(union_stage1_ranking)
        union_pool_stage2_dock_ranking = list(union_dock_ranking)
        covered = [
            int(idx) for idx, meta in union_dock_ranking[:max(int(final_output_count), int(getattr(args, 'v5_union_stage2_topk', 8)))]
            if meta.get('dock_1') is not None and meta.get('dock_2') is not None
        ]
        union_pool_stage2_full_dock_coverage = {
            'requested_stage1_topk': int(getattr(args, 'v5_union_stage1_topk', 8)),
            'requested_stage2_topk': int(getattr(args, 'v5_union_stage2_topk', 8)),
            'covered_indices': covered,
            'covered_count': int(len(covered)),
        }
        chosen_indices, final_subset_objective_breakdown = select_candidate_subset_dock_first(
            union_dock_ranking,
            union_mols,
            final_output_count,
            args,
            logger=logger,
        )
        final_subset_trace.append({
            'stage': 'union_stage2_dock_first',
            'selected_indices': list(chosen_indices),
            'objective_breakdown': final_subset_objective_breakdown,
        })
        baseline_candidate_subset = list(control_subset_globals[:final_output_count])
        baseline_soft_floor_comparison = {
            'mode': 'diagnostic_only',
            'requested_control_topk': int(getattr(args, 'v4_control_pool_topk', 8)),
            'effective_control_pool_size': int(len(control_entries)),
            'baseline_candidate_subset': baseline_candidate_subset,
            'dock_first_union_metrics': evaluate_dock_first_subset_for_globals(union_dock_ranking, union_mols, chosen_indices, args),
            'dock_first_control_metrics': evaluate_dock_first_subset_for_globals(union_dock_ranking, union_mols, baseline_candidate_subset, args),
        }
        if len(chosen_indices) < final_output_count:
            selected_set = set(chosen_indices)
            for idx, mol in enumerate(union_mols):
                if mol is not None and idx not in selected_set:
                    chosen_indices.append(idx)
                    selected_set.add(idx)
                if len(chosen_indices) >= final_output_count:
                    break
        selected_indices = list(chosen_indices[:final_output_count])
        candidate_ranking = list(union_dock_ranking)
        reranked_candidates = list(union_dock_ranking)
        delayed_reranked_candidates = []
        all_pred_pos = [union_pred_pos[idx] for idx in selected_indices]
        all_pred_v = [union_pred_v[idx] for idx in selected_indices]
        pred_pos_traj = [union_pos_traj[idx] for idx in selected_indices]
        pred_v_traj = [union_v_traj[idx] for idx in selected_indices]
        pred_v0_traj = [union_v0_traj[idx] for idx in selected_indices]
        pred_vt_traj = [union_vt_traj[idx] for idx in selected_indices]
        gen_mols = [union_mols[idx] for idx in selected_indices]
        reconstruction_records = union_reconstruction_records
        logger.info(f'Selected top-{final_output_count} SMAN8 v5 dock-first union candidates: {selected_indices}')
    elif internal_num_samples > final_output_count:
        final_probe_modes = tuple(mode.strip() for mode in args.final_rerank_probe_modes.split(',') if mode.strip())
        if int(args.final_rerank_topk) > 0:
            candidate_ranking, reranked_candidates = rerank_generated_candidates_with_docking(
                dock_ctx,
                gen_mols,
                candidate_ranking,
                topk=args.final_rerank_topk,
                exhaustiveness=args.final_rerank_exhaustiveness,
                probe_modes=final_probe_modes,
                score_weight=args.final_rerank_score_weight,
                min_weight=args.final_rerank_min_weight,
                dock_weight=args.final_rerank_dock_weight,
                vina_seed=args.vina_seed,
                combined_weight=args.final_rerank_combined_weight,
                bottleneck_weight=args.final_rerank_bottleneck_weight,
                gap_penalty_weight=args.final_rerank_gap_penalty_weight,
                chem_balance=chem_balance,
            )
        delayed_probe_modes = tuple(mode.strip() for mode in args.final_delayed_probe_modes.split(',') if mode.strip())
        if int(args.final_delayed_topk) > 0:
            candidate_ranking, delayed_reranked_candidates = rerank_generated_candidates_with_docking(
                dock_ctx,
                gen_mols,
                candidate_ranking,
                topk=args.final_delayed_topk,
                exhaustiveness=args.final_delayed_exhaustiveness,
                probe_modes=delayed_probe_modes,
                score_weight=args.final_delayed_score_weight,
                min_weight=args.final_delayed_min_weight,
                dock_weight=args.final_delayed_dock_weight,
                vina_seed=args.vina_seed,
                combined_weight=args.final_delayed_combined_weight,
                bottleneck_weight=args.final_delayed_bottleneck_weight,
                gap_penalty_weight=args.final_delayed_gap_penalty_weight,
                chem_balance=chem_balance,
            )
        if int(args.final_subset_pool_size) <= 0:
            args.final_subset_pool_size = max(
                int(final_output_count),
                int(args.final_rerank_topk),
                int(args.final_delayed_topk),
            )
        selected_indices, final_subset_trace = select_candidate_subset_budgeted(
            candidate_ranking,
            gen_mols,
            final_output_count,
            args,
            logger=logger,
        )
        if len(selected_indices) < final_output_count:
            selected_set = set(selected_indices)
            for idx, mol in enumerate(gen_mols):
                if mol is not None and idx not in selected_set:
                    selected_indices.append(idx)
                    selected_set.add(idx)
                if len(selected_indices) >= final_output_count:
                    break
        selected_indices = list(selected_indices)
        all_pred_pos = [all_pred_pos[idx] for idx in selected_indices]
        all_pred_v = [all_pred_v[idx] for idx in selected_indices]
        pred_pos_traj = [pred_pos_traj[idx] for idx in selected_indices]
        pred_v_traj = [pred_v_traj[idx] for idx in selected_indices]
        pred_v0_traj = [pred_v0_traj[idx] for idx in selected_indices]
        pred_vt_traj = [pred_vt_traj[idx] for idx in selected_indices]
        gen_mols = [gen_mols[idx] for idx in selected_indices]
        logger.info(f'Selected top-{final_output_count} SMAN3 candidates from {internal_num_samples} proposals: {selected_indices}')

    result['pred_ligand_pos'] = all_pred_pos
    result['pred_ligand_v'] = all_pred_v
    result['pred_ligand_pos_traj'] = pred_pos_traj
    result['pred_ligand_v_traj'] = pred_v_traj
    result['pred_ligand_v0_traj'] = pred_v0_traj
    result['pred_ligand_vt_traj'] = pred_vt_traj
    result['mols'] = gen_mols
    result['reconstruction_records'] = reconstruction_records
    result['selected_indices'] = selected_indices
    result['candidate_ranking'] = candidate_ranking
    result['reranked_candidates'] = reranked_candidates
    result['delayed_reranked_candidates'] = delayed_reranked_candidates
    result['final_subset_trace'] = final_subset_trace
    result['control_pool_baseline_topk'] = control_pool_baseline_topk
    result['local_edit_pool_records'] = list(local_edit_pool_records)
    result['exploit_parent_records'] = list(exploit_parent_records)
    result['exploit_child_records'] = list(exploit_child_records)
    result['exploit_gate_metrics'] = list(exploit_gate_metrics)
    result['edit_memory_hits'] = list(edit_memory_hits)
    result['main_pool_elite_records'] = list(main_pool_elite_records)
    result['v8_parent_records'] = list(v8_parent_records)
    result['v8_molecule_exploit_records'] = list(v8_molecule_exploit_records)
    result['v8_exploit_gate_metrics'] = list(v8_exploit_gate_metrics)
    result['v8_parent_margin_metrics'] = list(v8_parent_margin_metrics)
    result['v8_gate_summary'] = dict(v8_gate_summary)
    result['v9_parent_records'] = list(v9_parent_records)
    result['v9_molecule_exploit_records'] = list(v9_molecule_exploit_records)
    result['v9_exploit_gate_metrics'] = list(v9_exploit_gate_metrics)
    result['v9_archive_init'] = list(v9_archive_init)
    result['v9_archive_updates'] = list(v9_archive_updates)
    result['v9_acceptance_log'] = list(v9_acceptance_log)
    result['v9_final_archive'] = [
        {
            'rank': int(rank_idx + 1),
            'name': str(item.get('name', f'archive_{rank_idx + 1}')),
            'source_lane': str(item.get('source', item.get('source_lane', 'archive'))),
        }
        for rank_idx, item in enumerate(v9_final_archive)
    ]
    result['v10_parent_records'] = list(v10_parent_records)
    result['v10_llm_exploit_records'] = list(v10_llm_exploit_records)
    result['v10_rule_exploit_records'] = list(v10_rule_exploit_records)
    result['v10_exploit_gate_summary'] = dict(v10_exploit_gate_summary)
    result['v10_memory_hits'] = list(v10_memory_hits)
    result['v10_acceptance_log'] = list(v10_acceptance_log)
    result['v10_archive_updates'] = list(v10_archive_updates)
    result['v10_final_archive'] = [
        {
            'rank': int(rank_idx + 1),
            'name': str(item.get('name', f'archive_{rank_idx + 1}')),
            'source_lane': str(item.get('source', item.get('source_lane', 'archive'))),
        }
        for rank_idx, item in enumerate(v10_final_archive)
    ]
    result['v10_1_parent_records'] = list(v10_1_parent_records)
    result['v10_1_llm_action_records'] = list(v10_1_llm_action_records)
    result['v10_1_llm_product_records'] = list(v10_1_llm_product_records)
    result['v10_1_rule_product_records'] = list(v10_1_rule_product_records)
    result['v10_1_exploit_gate_summary'] = dict(v10_1_exploit_gate_summary)
    result['v10_1_memory_hits'] = list(v10_1_memory_hits)
    result['v10_1_acceptance_log'] = list(v10_1_acceptance_log)
    result['v10_1_archive_updates'] = list(v10_1_archive_updates)
    result['v10_1_final_archive'] = [
        {
            'rank': int(rank_idx + 1),
            'name': str(item.get('name', f'archive_{rank_idx + 1}')),
            'source_lane': str(item.get('source', item.get('source_lane', 'archive'))),
        }
        for rank_idx, item in enumerate(v10_1_final_archive)
    ]
    result['v10_1d_parent_records'] = list(v10_1d_parent_records)
    result['v10_1d_challenger_records'] = list(v10_1d_challenger_records)
    result['v10_1d_frontier_records'] = list(v10_1d_frontier_records)
    result['v10_1d_lane_summary'] = dict(v10_1d_lane_summary)
    result['v10_1d_frontier_summary'] = dict(v10_1d_frontier_summary)
    result['pair_memory_hits'] = list(getattr(args, '_pair_memory_hits', []) or [])
    result['pair_memory_hit_count'] = int(len(list(getattr(args, '_pair_memory_hits', []) or [])))
    result['preset_decision_trace'] = dict(getattr(args, '_preset_decision_trace', {}) or {})
    result['enable_lane_memory_bias'] = bool(getattr(args, '_lane_memory_bias_enabled', False))
    result['feature_source'] = str(getattr(args, '_feature_source', '') or '')
    result['intrinsic_features'] = dict(getattr(args, '_intrinsic_features', {}) or {})
    result['intrinsic_profile'] = str(getattr(args, '_intrinsic_profile', '') or '')
    result['dock_lane_bias_summary'] = list(v10_1d_frontier_summary.get('dock_lane_bias_summary', []))
    result['balanced_lane_bias_summary'] = list(v10_1d_frontier_summary.get('balanced_lane_bias_summary', []))
    result['v10_1d_selection_stage'] = 'frontier_union' if bool(getattr(args, 'enable_v10_1d_frontier', False)) or bool(getattr(args, 'enable_v10_1d_fix1_frontier', False)) or bool(getattr(args, 'enable_v10_1d_fix4_dock', False)) else ''
    result['v10_1d_fix1_parent_wiring_ok'] = bool(v10_1d_fix1_parent_wiring_ok)
    result['v10_1d_fix1_parent_wiring_reason'] = str(v10_1d_fix1_parent_wiring_reason)
    result['v10_1d_fix1_parent_count'] = int(v10_1d_fix1_parent_count)
    result['v10_1d_fix1_incumbent_count'] = int(v10_1d_fix1_incumbent_count)
    result['v10_1d_fix1_lane_raw_counts'] = dict(v10_1d_fix1_lane_raw_counts or v10_1d_frontier_summary.get('lane_raw_counts', {}))
    result['v10_1d_fix1_lane_valid_counts'] = dict(v10_1d_fix1_lane_valid_counts or v10_1d_frontier_summary.get('lane_valid_counts', {}))
    result['v10_1d_fix1_lane_cheap_valid_counts'] = dict(v10_1d_fix1_lane_cheap_valid_counts or v10_1d_frontier_summary.get('lane_cheap_valid_counts', {}))
    result['v10_1d_fix1_lane_frontier_counts'] = dict(v10_1d_fix1_lane_frontier_counts or v10_1d_frontier_summary.get('lane_frontier_counts', {}))
    result['v10_1d_fix1_generation_ok'] = bool(v10_1d_fix1_generation_ok)
    result['v10_1d_fix1_generation_reason'] = str(v10_1d_fix1_generation_reason)
    result['fix4_parent_mode'] = str(fix4_parent_mode)
    result['fix4_anchor_parent_count'] = int(fix4_anchor_parent_count)
    result['fix4_extra_parent_count'] = int(fix4_extra_parent_count)
    result['fix4_parent_selection_summary'] = list(fix4_parent_selection_summary)
    result['v10_2_parent_records'] = list(v10_2_parent_records)
    result['v10_2_action_catalog_records'] = list(v10_2_action_catalog_records)
    result['v10_2_llm_rank_records'] = list(v10_2_llm_rank_records)
    result['v10_2_llm_product_records'] = list(v10_2_llm_product_records)
    result['v10_2_rule_product_records'] = list(v10_2_rule_product_records)
    result['v10_2_exploit_gate_summary'] = dict(v10_2_exploit_gate_summary)
    result['v10_2_memory_hits'] = list(v10_2_memory_hits)
    result['v10_2_acceptance_log'] = list(v10_2_acceptance_log)
    result['v10_2_archive_updates'] = list(v10_2_archive_updates)
    result['v10_2_final_archive'] = [
        {
            'rank': int(rank_idx + 1),
            'name': str(item.get('name', f'archive_{rank_idx + 1}')),
            'source_lane': str(item.get('source', item.get('source_lane', 'archive'))),
        }
        for rank_idx, item in enumerate(v10_2_final_archive)
    ]
    result['v11_parent_records'] = list(v11_parent_records)
    result['v11_action_catalog_records'] = list(v11_action_catalog_records)
    result['v11_rule_candidates'] = list(v11_rule_candidates)
    result['v11_surrogate_scores'] = list(v11_surrogate_scores)
    result['v11_llm_rank_records'] = list(v11_llm_rank_records)
    result['v11_memory_hits'] = list(v11_memory_hits)
    result['v11_round1_acceptance_log'] = list(v11_round1_acceptance_log)
    result['v11_round2_acceptance_log'] = list(v11_round2_acceptance_log)
    result['v11_final_archive'] = [
        {
            'rank': int(rank_idx + 1),
            'name': str(item.get('name', f'archive_{rank_idx + 1}')),
            'source_lane': str(item.get('source', item.get('source_lane', 'archive'))),
        }
        for rank_idx, item in enumerate(v11_final_archive)
    ]
    result['v11_challenger_summary'] = dict(v11_challenger_summary)
    result['v11_1_slot_records'] = [
        {
            'slot_name': str(item.get('slot_name', item.get('slot_type', 'slot_balanced'))),
            'incumbent_name': str(item.get('name', 'archive')),
            'source_lane': str(item.get('source', item.get('source_lane', 'archive'))),
        }
        for item in v11_1_slot_records
    ]
    result['v11_1_rule_candidates'] = list(v11_1_rule_candidates)
    result['v11_1_delta_surrogate_scores'] = list(v11_1_delta_surrogate_scores)
    result['v11_1_round1_acceptance_log'] = list(v11_1_round1_acceptance_log)
    result['v11_1_round2_acceptance_log'] = list(v11_1_round2_acceptance_log)
    result['v11_1_final_archive'] = [
        {
            'rank': int(rank_idx + 1),
            'name': str(item.get('name', f'archive_{rank_idx + 1}')),
            'source_lane': str(item.get('source', item.get('source_lane', 'archive'))),
            'slot_type': str(item.get('slot_type', item.get('slot_name', 'slot_balanced'))),
        }
        for rank_idx, item in enumerate(v11_1_final_archive)
    ]
    result['v11_1_challenger_summary'] = dict(v11_1_challenger_summary)
    result['teacher_records'] = list(teacher_records)
    result['teacher_match_metrics'] = list(teacher_match_metrics)
    result['teacher_margin_metrics'] = list(teacher_margin_metrics)
    result['teacher_beat_gate_metrics'] = list(teacher_beat_gate_metrics)
    result['union_pool_origin_labels'] = union_pool_origin_labels
    result['union_pool_no_dock_ranking'] = union_pool_no_dock_ranking
    result['union_pool_dock_metrics'] = union_pool_dock_metrics
    result['baseline_soft_floor_comparison'] = baseline_soft_floor_comparison
    result['union_pool_stage1_ranking'] = union_pool_stage1_ranking
    result['union_pool_stage2_dock_ranking'] = union_pool_stage2_dock_ranking
    result['union_pool_stage2_full_dock_coverage'] = union_pool_stage2_full_dock_coverage
    result['final_subset_objective_name'] = (
        'frontier_union_v10_1d_fix1' if bool(getattr(args, 'enable_v10_1d_fix1_frontier', False)) else (
            'frontier_union_v10_1d' if bool(getattr(args, 'enable_v10_1d_frontier', False)) else (
            'archive_accept_only_v1' if bool(getattr(args, 'enable_v11_1_delta_factory', False)) or bool(getattr(args, 'enable_v11_factory', False)) or bool(getattr(args, 'enable_v10_2_hybrid_archive', False)) or bool(getattr(args, 'enable_v10_1_hybrid_archive', False)) or bool(getattr(args, 'enable_v10_hybrid_archive', False)) or bool(getattr(args, 'enable_v9_accept_only_archive', False)) else (
            'dock_first_v4' if bool(getattr(args, 'enable_v8_molecule_exploit', False)) else (
                'dock_first_v3' if bool(getattr(args, 'enable_v7_teacher_pool', False)) else (
                    'dock_first_v2' if bool(getattr(args, 'enable_v6_exploit_pool', False)) else 'dock_first_v1'
                )
            )
            )
        ))
    )
    result['final_subset_objective_breakdown'] = final_subset_objective_breakdown
    result['final_subset_objective_breakdown_v10_1d'] = final_subset_objective_breakdown if bool(getattr(args, 'enable_v10_1d_frontier', False)) or bool(getattr(args, 'enable_v10_1d_fix1_frontier', False)) else {}
    result['final_subset_objective_breakdown_v11_1'] = final_subset_objective_breakdown if bool(getattr(args, 'enable_v11_1_delta_factory', False)) else {}
    result['final_subset_objective_breakdown_v11'] = final_subset_objective_breakdown if bool(getattr(args, 'enable_v11_factory', False)) else {}
    result['final_subset_objective_breakdown_v10_2'] = final_subset_objective_breakdown if bool(getattr(args, 'enable_v10_2_hybrid_archive', False)) else {}
    result['final_subset_objective_breakdown_v10_1'] = final_subset_objective_breakdown if bool(getattr(args, 'enable_v10_1_hybrid_archive', False)) else {}
    result['final_subset_objective_breakdown_v10'] = final_subset_objective_breakdown if bool(getattr(args, 'enable_v10_hybrid_archive', False)) else {}
    result['final_subset_objective_breakdown_v9'] = final_subset_objective_breakdown if bool(getattr(args, 'enable_v9_accept_only_archive', False)) else {}
    result['final_subset_objective_breakdown_v2'] = final_subset_objective_breakdown if bool(getattr(args, 'enable_v6_exploit_pool', False)) else {}
    result['final_subset_objective_breakdown_v3'] = final_subset_objective_breakdown if bool(getattr(args, 'enable_v7_teacher_pool', False)) else {}
    result['final_subset_objective_breakdown_v4'] = final_subset_objective_breakdown if bool(getattr(args, 'enable_v8_molecule_exploit', False)) else {}
    result['effective_control_pool_size'] = int(len(control_pool_baseline_topk))
    result['effective_local_edit_pool_size'] = int(
        sum(1 for item in local_edit_pool_records if item.get('origin_label') in ('pool_b_local_edit', 'pool_b_exploit', 'pool_b_teacher_exploit'))
        + len(v8_molecule_exploit_records)
        + len(v9_molecule_exploit_records)
        + len(v10_llm_exploit_records)
        + len(v10_rule_exploit_records)
        + len(v10_1_llm_product_records)
        + len(v10_1_rule_product_records)
        + len(v10_1d_challenger_records)
        + len(v10_2_llm_product_records)
        + len(v10_2_rule_product_records)
    )
    if bool(getattr(args, 'enable_v6_exploit_pool', False)) and not bool(getattr(args, 'enable_v7_teacher_pool', False)) and llm_meta.get('llm_pair_summary') is not None:
        memory_records = build_v6_edit_memory_records(args, llm_meta['llm_pair_summary'], exploit_child_records, candidate_ranking, selected_indices)
        append_count = append_edit_memory_records(memory_records, path_hint=str(getattr(args, 'v6_edit_memory_path', '') or ''))
        result['edit_memory_appended_count'] = int(append_count)
    else:
        result['edit_memory_appended_count'] = 0
    logger.info(f'Reconstruction done! n recon: {n_recon_success} n complete: {n_complete} | kept: {len(gen_mols)}')

    result_path = os.path.join(args.result_path, f'{idx1}', f'{idx2}')
    os.makedirs(result_path, exist_ok=True)
    shutil.copyfile(args.config, os.path.join(result_path, 'sample.yml'))
    torch.save(result, os.path.join(result_path, 'sample.pt'))
    mols_save_path = os.path.join(result_path, 'sdf')
    os.makedirs(mols_save_path, exist_ok=True)
    for idx, mol in enumerate(gen_mols):
        if mol is not None:
            sdf_writer = Chem.SDWriter(os.path.join(mols_save_path, f'{idx:03d}.sdf'))
            sdf_writer.write(mol)
            sdf_writer.close()
    logger.info(f'Results are saved in {result_path}')
