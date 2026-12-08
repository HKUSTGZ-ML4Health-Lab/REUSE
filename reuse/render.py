"""Draw selected ligand structures from a finished run."""

import argparse
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Draw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    molecules = [mol for mol in Chem.SDMolSupplier(str(args.input)) if mol is not None]
    for mol in molecules:
        mol.RemoveAllConformers()
    labels = [f"Candidate {mol.GetProp('rank')}" for mol in molecules]
    image = Draw.MolsToGridImage(molecules, molsPerRow=3, subImgSize=(205, 160), legends=labels)
    image.save(args.output)


if __name__ == '__main__':
    main()
