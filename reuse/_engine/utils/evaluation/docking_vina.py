import contextlib
import os
import subprocess
import tempfile
import time

import rdkit.Chem as Chem
from meeko import MoleculePreparation
from meeko import obutils
from openbabel import pybel
from rdkit.Chem import AllChem
from vina import Vina

from utils.evaluation.docking import get_random_id, BaseDockingTask


def supress_stdout(func):
    def wrapper(*a, **ka):
        with open(os.devnull, 'w') as devnull:
            with contextlib.redirect_stdout(devnull):
                return func(*a, **ka)
    return wrapper


class PrepLig(object):
    def __init__(self, input_mol, mol_format):
        if mol_format == 'smi':
            self.ob_mol = pybel.readstring('smi', input_mol)
            self.rd_mol = Chem.MolFromSmiles(input_mol)
        elif mol_format == 'sdf': 
            self.ob_mol = next(pybel.readfile(mol_format, input_mol))
            print('debug3 --', input_mol)
            self.rd_mol = Chem.SDMolSupplier(input_mol)[0]
        elif mol_format == 'rdmol':
            self.rd_mol = input_mol
        else:
            raise ValueError(f'mol_format {mol_format} not supported')
        
    def addH(self, polaronly=False, correctforph=True, PH=7): 
        self.ob_mol.OBMol.AddHydrogens(polaronly, correctforph, PH)
        obutils.writeMolecule(self.ob_mol.OBMol, 'tmp_h.sdf')

    def gen_conf(self):
        sdf_block = self.ob_mol.write('sdf')
        rdkit_mol = Chem.MolFromMolBlock(sdf_block, removeHs=False)
        AllChem.EmbedMolecule(rdkit_mol, Chem.rdDistGeom.ETKDGv3())
        self.ob_mol = pybel.readstring('sdf', Chem.MolToMolBlock(rdkit_mol))
        obutils.writeMolecule(self.ob_mol.OBMol, 'conf_h.sdf')

    # @supress_stdout
    def get_pdbqt(self, lig_pdbqt=None):
        preparator = MoleculePreparation(add_index_map=True, rigid_macrocycles=True)
        # preparator.prepare(self.ob_mol.OBMol)
        # print("debug4 --", self.rd_mol)
        preparator.prepare(self.rd_mol)
        if lig_pdbqt is not None: 
            preparator.write_pdbqt_file(lig_pdbqt)
            return 
        else: 
            return preparator.write_pdbqt_string()
        

class VinaDock(object): 
    def __init__(self, lig_pdbqt, prot_pdbqt): 
        self.lig_pdbqt = lig_pdbqt
        self.prot_pdbqt = prot_pdbqt
    
    def _max_min_pdb(self, pdb, buffer):
        with open(pdb, 'r') as f: 
            lines = [l for l in f.readlines() if l.startswith('ATOM') or l.startswith('HEATATM')]
            xs = [float(l[31:39]) for l in lines]
            ys = [float(l[39:47]) for l in lines]
            zs = [float(l[47:55]) for l in lines]
            print(max(xs), min(xs))
            print(max(ys), min(ys))
            print(max(zs), min(zs))
            pocket_center = [(max(xs) + min(xs))/2, (max(ys) + min(ys))/2, (max(zs) + min(zs))/2]
            box_size = [(max(xs) - min(xs)) + buffer, (max(ys) - min(ys)) + buffer, (max(zs) - min(zs)) + buffer]
            return pocket_center, box_size
    
    def get_box(self, ref=None, buffer=0):
        '''
        ref: reference pdb to define pocket. 
        buffer: buffer size to add 

        if ref is not None: 
            get the max and min on x, y, z axis in ref pdb and add buffer to each dimension 
        else: 
            use the entire protein to define pocket 
        '''
        if ref is None: 
            ref = self.prot_pdbqt
        self.pocket_center, self.box_size = self._max_min_pdb(ref, buffer)
        print(self.pocket_center, self.box_size)

    def centered_ligand(self):
        with open(self.lig_pdbqt) as stream:
            lines = stream.readlines()
        atom_rows = [i for i, line in enumerate(lines) if line.startswith(('ATOM  ', 'HETATM'))]
        positions = [[float(lines[i][j:j + 8]) for j in (30, 38, 46)] for i in atom_rows]
        axes = list(zip(*positions))
        offset = [center - (min(values) + max(values)) / 2 for center, values in zip(self.pocket_center, axes)]
        span = [max(values) - min(values) for values in axes]
        for i, coords in zip(atom_rows, positions):
            line = lines[i]
            fields = ''.join(f'{coord + delta:8.3f}' for coord, delta in zip(coords, offset))
            lines[i] = line[:30] + fields + line[54:]
        return ''.join(lines), span

    def dock(self, score_func='vina', seed=0, mode='dock', exhaustiveness=8, save_pose=False):  # seed=0 mean random seed
        evaluation = os.getenv("REUSE_EVALUATION") == "1"
        cpu = int(os.getenv("OMP_NUM_THREADS", "8")) if evaluation else 0
        v = Vina(sf_name=score_func, seed=seed, cpu=cpu, verbosity=0)
        v.set_receptor(self.prot_pdbqt)
        v.set_ligand_from_file(self.lig_pdbqt)
        v.compute_vina_maps(center=self.pocket_center, box_size=self.box_size)
        if mode in ('score_only', 'minimize'):
            evaluate = v.score if mode == 'score_only' else v.optimize
            try:
                score = evaluate()[0]
            except RuntimeError as exc:
                if not evaluation or 'outside the grid box' not in str(exc).lower():
                    raise
                print(f'Centered an out-of-grid starting pose for {mode}.', flush=True)
                ligand, span = self.centered_ligand()
                v.set_ligand_from_string(ligand)
                required_size = [max(width, length + 2.0) for width, length in zip(self.box_size, span)]
                if required_size != list(self.box_size):
                    v.compute_vina_maps(center=self.pocket_center, box_size=required_size)
                score = evaluate()[0]
        elif mode == 'dock':
            v.dock(exhaustiveness=exhaustiveness, n_poses=1)
            score = v.energies(n_poses=1)[0][0]
        else:
            raise ValueError
        
        if not save_pose: 
            return score
        else: 
            if mode == 'score_only': 
                pose = None 
            elif mode == 'minimize': 
                tmp = tempfile.NamedTemporaryFile()
                with open(tmp.name, 'w') as f: 
                    v.write_pose(tmp.name, overwrite=True)             
                with open(tmp.name, 'r') as f: 
                    pose = f.read()
   
            elif mode == 'dock': 
                pose = v.poses(n_poses=1)
            else:
                raise ValueError
            return score, pose


class VinaDockingTask(BaseDockingTask):

    @classmethod
    def from_generated_mol(cls, ligand_rdmol, ligand_filename, protein_root='./data/crossdocked', **kwargs):
        # load original pdb
        protein_fn = os.path.join(
            os.path.dirname(ligand_filename),
            os.path.basename(ligand_filename)[:10] + '.pdb'  # PDBId_Chain_rec.pdb
        )
        protein_path = os.path.join(protein_root, protein_fn)
        return cls(protein_path, ligand_rdmol, **kwargs)

    def __init__(self, protein_path, ligand_rdmol, tmp_dir=None, use_uff=True, center=None,
                 size_factor=1., buffer=5.0, custom_size=None):
        super().__init__(protein_path, ligand_rdmol)
        # self.conda_env = conda_env
        self.tmp_dir = os.path.realpath(tmp_dir or os.getenv("REUSE_TMP", "./tmp"))
        os.makedirs(self.tmp_dir, exist_ok=True)

        self.task_id = get_random_id()
        self.receptor_id = self.task_id + '_receptor'
        self.ligand_id = self.task_id + '_ligand'

        # self.receptor_path = os.path.join(self.tmp_dir, self.receptor_id + '.pdb')
        self.receptor_path = protein_path
        self.ligand_path = os.path.join(self.tmp_dir, self.ligand_id + '.sdf')

        # with open(self.receptor_path, 'w') as f:
        #     f.write(pdb_block)

        self.recon_ligand_mol = ligand_rdmol
        # print("debug1 ---", ligand_rdmol)
        ligand_rdmol = Chem.AddHs(ligand_rdmol, addCoords=True)
        # print("debug2 ---", ligand_rdmol)
        # if use_uff:
        #     UFFOptimizeMolecule(ligand_rdmol)
        # print('after uff smiles: ', Chem.MolToSmiles(ligand_rdmol))

        sdf_writer = Chem.SDWriter(self.ligand_path)
        sdf_writer.write(ligand_rdmol)
        sdf_writer.close()
        self.ligand_rdmol = ligand_rdmol

        pos = ligand_rdmol.GetConformer(0).GetPositions()
        
        if center is None:
            self.center = (pos.max(0) + pos.min(0)) / 2
        else:
            self.center = center

        if size_factor is None:
            if custom_size is None:
                self.size_x, self.size_y, self.size_z = 20, 20, 20
            else:
                self.size_x = custom_size
                self.size_y = custom_size
                self.size_z = custom_size
        else:
            self.size_x, self.size_y, self.size_z = (pos.max(0) - pos.min(0)) * size_factor + buffer

        self.proc = None
        self.results = None
        self.output = None
        self.error_output = None
        self.docked_sdf_path = None

    def run(self, mode='dock', exhaustiveness=8, seed=0):
        ligand_pdbqt = self.ligand_path[:-4] + '.pdbqt'
        protein_pqr = self.receptor_path[:-4] + '.pqr'
        protein_pdbqt = self.receptor_path[:-4] + '.pdbqt'

        # lig = PrepLig(self.ligand_path, 'sdf')
        lig = PrepLig(self.ligand_rdmol, 'rdmol')
        lig.get_pdbqt(ligand_pdbqt)

        if not os.path.isfile(protein_pdbqt):
            raise FileNotFoundError(protein_pdbqt)

        dock = VinaDock(ligand_pdbqt, protein_pdbqt)
        dock.pocket_center, dock.box_size = self.center, [self.size_x, self.size_y, self.size_z]
        score, pose = dock.dock(
            score_func='vina',
            seed=seed,
            mode=mode,
            exhaustiveness=exhaustiveness,
            save_pose=True,
        )
        return [{'affinity': score, 'pose': pose}]
