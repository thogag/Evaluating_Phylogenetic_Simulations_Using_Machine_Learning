"""
phylo_metrics.py
=================
Calculates phylogenetic metrics from trees in Newick format.
Implements notably the MPD (Mean Pairwise Distance) and other tree structure statistics.
Used by report.py to enrich PDF reports.
"""

import os
import subprocess
from Bio import SeqIO, Phylo
from Bio.Phylo import read
import logging
import numpy as np
from pathlib import Path

logging.basicConfig(level=logging.INFO)


def mean_pairwise_distance(tree_file):
    """
    Calculate the MPD (Mean Pairwise Distance) for a Newick tree.
    Args:
        tree_file (str): Path to the Newick tree file.
    Returns:
        float: The MPD value.
    """
    tree_file = Path(tree_file)
    tree = Phylo.read(tree_file, "newick")

    terminals = tree.get_terminals()
    n = len(terminals)
    if n < 2:
        return 0.0

    dists = []
    for i in range(n):
        for j in range(i+1, n):
            dist = tree.distance(terminals[i], terminals[j])
            dists.append(dist)
    
    return np.mean(dists)


##### MPD with M. Gueguen's code
# ALIGNMENT + TREE FUNCTIONS 
def combine_alignments(empirical_file, simulation_file, output_file):
    records = []
    for record in SeqIO.parse(empirical_file, "fasta"):
        record.id = f"empirical_{record.id}"
        records.append(record)
    for record in SeqIO.parse(simulation_file, "fasta"):
        record.id = f"simulation_{record.id}"
        records.append(record)
    SeqIO.write(records, output_file, "fasta")


def generate_tree(alignment_file, tree_file):
    try:
        cmd = ["fasttree", "-lg", "-gamma", alignment_file]
        with open(tree_file, 'w') as f:
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True)
            if result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, cmd, stderr=result.stderr)
    except Exception as e:
        logging.error(f"Tree generation failed: {e}")
        raise


def calculate_closest_distances(tree_file):
    try:
        tree = read(tree_file, "newick")
        leaves = tree.get_terminals()

        empirical = [l for l in leaves if l.name.startswith("empirical_")]
        simulation = [l for l in leaves if l.name.startswith("simulation_")]

        distances = []
        for sim in simulation:
            mind = float('inf')
            for emp in empirical:
                d = tree.distance(sim, emp)
                if d > 0:
                    mind = min(mind, d)
            if mind != float('inf'):
                distances.append(mind)
        return distances if distances else None

    except Exception as e:
        logging.error(f"Error computing distances: {e}")
        return None


# METRIC: MPD FUNCTION  #
def compute_mpd(distances):
    if not distances:
        return None
    return sum(distances) / len(distances)

def compute_metrics_for_pair(emp_file, sim_file, outdir):
    basename = os.path.basename(emp_file)

    res_dir = os.path.join(outdir, "metrics_results")
    os.makedirs(res_dir, exist_ok=True)

    aln_dir = os.path.join(res_dir, 'combine_aln')
    tree_dir = os.path.join(res_dir, 'combine_tree')
    os.makedirs(aln_dir, exist_ok=True)
    os.makedirs(tree_dir, exist_ok=True)

    combined = os.path.join(aln_dir, basename)
    tree_file = os.path.join(tree_dir, basename.replace(".fasta", ".tree"))

    # Combination and generation of the tree
    combine_alignments(emp_file, sim_file, combined)
    generate_tree(combined, tree_file)

    # Calculation of distances and MPD
    distances = calculate_closest_distances(tree_file)
    mpd = compute_mpd(distances)

    # ADDITION: calculation of the number of sheets
    tree = Phylo.read(tree_file, "newick")
    n_leaves = len(tree.get_terminals())

    # Return also n_leaves
    return basename, mpd, n_leaves
