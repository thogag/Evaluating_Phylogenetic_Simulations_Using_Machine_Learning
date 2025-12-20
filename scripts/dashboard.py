# scripts/dashboard.py
# Dash dashboard complet with callbacks and auto-refresh.
import io
import base64
import hashlib
from pathlib import Path
from urllib.parse import parse_qs, urlencode
import pandas as pd
import numpy as np
import dash
from dash import Dash, dcc, html, Output, Input, State, callback_context, ALL
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import flask
import traceback
import re
import json
import ast
from markupsafe import escape
import subprocess
from sklearn.metrics import roc_curve, auc



# Import polars only if available
try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

# Optional tree rendering (if available)
try:
    from Bio import Phylo
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PHYLO = True
except Exception:
    HAS_PHYLO = False

# Using only matplotlib with Bio.Phylo for tree visualization
REFRESH_INTERVAL_MS = 600000  # auto-refresh every 10 minutes


COLOR_REAL = "#2E86AB"      # blue
COLOR_SIM = "#A23B72"       # red


def md5sum_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate the MD5 of a file (streaming, without loading everything in RAM)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_md5_map(directory: Path) -> dict[str, str]:
    """
    Builds a mapping {filename -> md5} for all the . files of a folder.
    Returns {} if the folder does not exist.
    """
    if not directory.exists():
        return {}
    md5_map: dict[str, str] = {}
    for f in directory.glob("*.fasta"):
        try:
            md5_map[f.name] = md5sum_file(f)
        except Exception:
            # Do not break the dashboard if a file is unreadable
            md5_map[f.name] = "ERROR"
    return md5_map


def get_project_root():
    """Return project root directory (parent of scripts/)."""
    return Path(__file__).resolve().parent.parent


def results_path():
    return get_project_root() / "results"


def safe_read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def load_roc_data(classifier, run_number):
    """Load ROC data from CSV files or calculate from best_preds.parquet"""
    base_dir = results_path() / "classification"
    roc_file = base_dir / f"run_{run_number}" / "roc_data" / f"{classifier}_roc.csv"
    
    # First try to load from the CSV
    if roc_file.exists():
        return pd.read_csv(roc_file)
    
    # Otherwise, try to calculate from best_preds.parquet
    preds_file = base_dir / f"run_{run_number}" / classifier / "best_preds.parquet"
    if not preds_file.exists():
        return None
    
    try:
        preds_df = pd.read_parquet(preds_file)
        
        # Identify the necessary columns
        prob_col = None
        label_col = None
        
        if "prob_real" in preds_df.columns:
            prob_col = "prob_real"
        elif "prob" in preds_df.columns:
            prob_col = "prob"
        
        if "target" in preds_df.columns:
            label_col = "target"
        elif "true_label" in preds_df.columns:
            label_col = "true_label"
        
        if not prob_col or not label_col:
            return None
        
        # Calculate the ROC curve
        y_true = preds_df[label_col].values
        y_score = preds_df[prob_col].values
        
        # Check that we have both classes
        unique_labels = np.unique(y_true)
        if len(unique_labels) < 2:
            return None
        
        fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
        
        # Create the DataFrame
        roc_df = pd.DataFrame({
            "fpr": fpr,
            "tpr": tpr,
            "threshold": thresholds
        })
        
        return roc_df
    except Exception as e:
        print(f"Error while calculating ROC for {classifier} run_{run_number}: {e}")
        return None


def load_train_history(classifier, run_number):
    """Load the training history parquet file for a given classifier and run number"""
    base_dir = results_path() / "classification"
    history_file = base_dir / f"run_{run_number}" / classifier / "train_history.parquet"
    
    if history_file.exists():
        return pd.read_parquet(history_file)
    return None


def get_best_classifier():
    """Determines the best classifier based on the F1 score of run_1"""
    base_dir = results_path() / "classification"
    classifiers = ["AACnnClassifier", "DenseMsaClassifier", "DenseSiteClassifier", "LogisticRegressionClassifier"]
    
    best_clf = None
    best_f1 = -1
    
    for clf in classifiers:
        history = load_train_history(clf, 1)
        if history is not None:
            # Chercher f1 ou f1_score
            f1_col = "f1" if "f1" in history.columns else ("f1_score" if "f1_score" in history.columns else None)
            if f1_col:
                max_f1 = history[f1_col].max()
                if max_f1 > best_f1:
                    best_f1 = max_f1
                    best_clf = clf
    
    return best_clf if best_clf else "AACnnClassifier"


def get_alignment_length(fasta_path):
    """Reads a FASTA file and returns the length of the alignment and number of sequences"""
    try:
        with open(fasta_path, 'r') as f:
            lines = f.readlines()
            sequences = []
            current_seq = ""
            for line in lines:
                line = line.strip()
                if line.startswith(">"):
                    if current_seq:
                        sequences.append(current_seq)
                        current_seq = ""
                else:
                    current_seq += line
            if current_seq:
                sequences.append(current_seq)
            
            if sequences:
                return len(sequences[0]), len(sequences)  # length alignment, number of sequences
    except:
        pass
    return None, None


def get_best_predictions_run2():
    """Loads and enriches the best predictions of RUN 2 with RUN 1 information and lengths"""
    base_dir = results_path() / "classification"
    dashboard_ds = base_dir / "run_2" / "dashboard_dataset.parquet"
    preds_run2_file = base_dir / "run_2" / "preds_run2.parquet"
    preds_run1_file = base_dir / "run_1" / "preds_run1.parquet"
    run2_sim_dir = base_dir / "run_2_sim"
    run2_real_dir = base_dir / "run_2_real"
    
    # Prefer the dedicated dashboard dataset if available
    if dashboard_ds.exists():
        try:
            if HAS_POLARS:
                df = pl.read_parquet(dashboard_ds).to_pandas()
            else:
                df = pd.read_parquet(dashboard_ds)
            # Keep only simulations that passed BOTH run1 and run2 thresholds
            if {"true_label", "passed_run1", "passed_run2"}.issubset(set(df.columns)):
                df = df[(df["true_label"] == 0) & (df["passed_run1"] == True) & (df["passed_run2"] == True)]  # noqa: E712
            # Sort by run2 score if available
            if "prob_real_run2" in df.columns:
                df = df.sort_values("prob_real_run2", ascending=False)
            return df
        except Exception as e:
            print(f"Error while loading dashboard_dataset.parquet: {e}")

    if not preds_run2_file.exists():
        return None
    
    try:
        # Load the RUN 2 predictions
        if HAS_POLARS:
            df_run2 = pl.read_parquet(preds_run2_file)
            
            if "prob_real" not in df_run2.columns:
                return None
            
            # If filename does not exist or contains incorrect values, try to rebuild it
            need_rebuild = False
            if "filename" not in df_run2.columns:
                need_rebuild = True
            else:
                # Check if the file names are all identical or invalid (ex: all "0")
                unique_filenames = df_run2["filename"].unique().to_list()
                if len(unique_filenames) == 1 and (unique_filenames[0] in ["0", "1", ""] or not str(unique_filenames[0]).endswith(".fasta")):
                    need_rebuild = True
            
            if need_rebuild:
                # Try to find the simulation files to reconstruct the names
                run2_sim_dir = base_dir / "run_2_sim"
                if run2_sim_dir.exists():
                    sim_files = sorted([f.name for f in run2_sim_dir.glob("*.fasta")])
                    if len(sim_files) == len(df_run2):
                        # If the number matches, use the file names
                        df_run2 = df_run2.with_columns([
                            pl.Series("filename", sim_files)
                        ])
                    else:
                        # Otherwise, create generic names
                        df_run2 = df_run2.with_columns([
                            pl.Series("filename", [f"sim_{i}.fasta" for i in range(len(df_run2))])
                        ])
                else:
                    # Create generic names if the folder does not exist
                    df_run2 = df_run2.with_columns([
                        pl.Series("filename", [f"sim_{i}.fasta" for i in range(len(df_run2))])
                    ])
            
            # Load the RUN 1 predictions if they exist
            df_run1 = None
            if preds_run1_file.exists():
                df_run1 = pl.read_parquet(preds_run1_file)
                # Rename columns to avoid conflicts
                if "prob_real" in df_run1.columns:
                    df_run1 = df_run1.rename({"prob_real": "prob_real_run1"})
                if "pred_class" in df_run1.columns:
                    df_run1 = df_run1.rename({"pred_class": "pred_class_run1"})
            
            # Filter only the simulations of RUN 2
            if not run2_sim_dir.exists():
                return None
            
            sim_files = {f.name for f in run2_sim_dir.glob("*.fasta")}
            df_filtered = df_run2.filter(pl.col("filename").is_in(list(sim_files)))
            
            # Merge with RUN 1 if available
            if df_run1 is not None:
                df_filtered = df_filtered.join(
                    df_run1.select(["filename", "prob_real_run1", "pred_class_run1"]),
                    on="filename",
                    how="left"
                )
            
            # Convert to pandas to add lengths
            df_pandas = df_filtered.to_pandas()
        else:
            # Fallback pandas
            df_run2 = pd.read_parquet(preds_run2_file)
            
            if "prob_real" not in df_run2.columns:
                return None
            
            # If filename does not exist or contains incorrect values, try to rebuild it
            need_rebuild = False
            if "filename" not in df_run2.columns:
                need_rebuild = True
            else:
                # Check if the file names are all identical or invalid (ex: all "0")
                unique_filenames = df_run2["filename"].unique()
                if len(unique_filenames) == 1 and (unique_filenames[0] in ["0", "1", ""] or not str(unique_filenames[0]).endswith(".fasta")):
                    need_rebuild = True
            
            if need_rebuild:
                # Try to find the simulation files to reconstruct the names
                run2_sim_dir = base_dir / "run_2_sim"
                if run2_sim_dir.exists():
                    sim_files = sorted([f.name for f in run2_sim_dir.glob("*.fasta")])
                    if len(sim_files) == len(df_run2):
                        # If the number matches, use the file names
                        df_run2["filename"] = sim_files
                    else:
                        # Otherwise, create generic names
                        df_run2["filename"] = [f"sim_{i}.fasta" for i in range(len(df_run2))]
                else:
                    # Create generic names if the folder does not exist
                    df_run2["filename"] = [f"sim_{i}.fasta" for i in range(len(df_run2))]
            
            # Load RUN 1
            df_run1 = None
            if preds_run1_file.exists():
                df_run1 = pd.read_parquet(preds_run1_file)
                df_run1 = df_run1.rename(columns={"prob_real": "prob_real_run1", "pred_class": "pred_class_run1"})
            
            # Filter simulations of RUN 2
            if not run2_sim_dir.exists():
                return None
            
            sim_files = {f.name for f in run2_sim_dir.glob("*.fasta")}
            df_pandas = df_run2[df_run2["filename"].isin(sim_files)]
            
            # Merge with RUN 1 if available
            if df_run1 is not None:
                df_pandas = df_pandas.merge(
                    df_run1[["filename", "prob_real_run1", "pred_class_run1"]],
                    on="filename",
                    how="left"
                )
        
        # Add the alignment lengths
        alignment_lengths = []
        num_sequences = []
        md5s = []
        paths = []
        md5_map_sim = build_md5_map(run2_sim_dir)
        md5_map_real = build_md5_map(run2_real_dir)
        
        for filename in df_pandas["filename"]:
            file_path = run2_sim_dir / filename
            length, n_seqs = get_alignment_length(file_path)
            alignment_lengths.append(length if length is not None else "N/A")
            num_sequences.append(n_seqs if n_seqs is not None else "N/A")

            # MD5: first try in run_2_sim, otherwise run_2_real
            md5s.append(md5_map_sim.get(filename) or md5_map_real.get(filename) or "N/A")

            # Path: first try run_2_sim, otherwise run_2_real
            if (run2_sim_dir / filename).exists():
                paths.append(str((run2_sim_dir / filename).resolve()))
            elif (run2_real_dir / filename).exists():
                paths.append(str((run2_real_dir / filename).resolve()))
            else:
                paths.append("N/A")
        
        df_pandas["alignment_length"] = alignment_lengths
        df_pandas["num_sequences"] = num_sequences
        df_pandas["md5"] = md5s
        df_pandas["path"] = paths
        
        # Rename the columns for clarity
        rename_dict = {
            "prob_real": "prob_real_run2",
            "pred_class": "pred_class_run2"
        }
        df_pandas = df_pandas.rename(columns=rename_dict)
        
        # Rearrange the columns in a logical order
        cols_order = ["filename"]
        
        # Add the columns of RUN 1 if they exist
        if "prob_real_run1" in df_pandas.columns:
            cols_order.append("prob_real_run1")
        if "pred_class_run1" in df_pandas.columns:
            cols_order.append("pred_class_run1")
        
        # Add the columns of RUN 2
        if "prob_real_run2" in df_pandas.columns:
            cols_order.append("prob_real_run2")
        if "pred_class_run2" in df_pandas.columns:
            cols_order.append("pred_class_run2")
        
        # Add alignment info
        cols_order.extend(["alignment_length", "num_sequences", "md5", "path"])
        
        # Add the other remaining columns
        for col in df_pandas.columns:
            if col not in cols_order:
                cols_order.append(col)
        
        df_pandas = df_pandas[cols_order]
        
        # Sort by prob_real_run2 descending
        df_sorted = df_pandas.sort_values("prob_real_run2", ascending=False)
        
        return df_sorted
        
    except Exception as e:
        print(f"Error while loading enriched predictions: {e}")
        import traceback
        traceback.print_exc()
        return None


def create_run1_run2_scatter_plot(base_dir):
    """Create a scatter plot comparing the Run1 vs Run2 scores with colors for real/simulated
    and indicates which sequences were kept vs filtered according to the Youden thresholds"""
    try:
        # If a 'clean' dataset dashboard exists, it should be used directly
        dashboard_ds = base_dir / "run_2" / "dashboard_dataset.parquet"
        if dashboard_ds.exists():
            try:
                if HAS_POLARS:
                    df = pl.read_parquet(dashboard_ds).to_pandas()
                else:
                    df = pd.read_parquet(dashboard_ds)

                # Scatter: compare run1 vs run2 scores, color by real label (real/simulated),
                # display Youden thresholds and pass the scale in % (0-100).
                required = {"prob_real_run1", "prob_real_run2"}
                if required.issubset(set(df.columns)):
                    # Scatter: show where the REAL and SIMULATED are located.
                    # The passage of thresholds is encoded by symbols (status) for simulated ones.

                    df["label_text"] = df.get("label_text", "Inconnu")
                    valid = {"Réel", "Simulé", "Inconnu"}
                    df["label_text"] = df["label_text"].apply(lambda x: x if x in valid else "Inconnu")

                    # Readable "past" display: use status if present
                    if "status" in df.columns:
                        color_col = "label_text"  # simple Real vs Simulated color
                        symbol_col = "status"     # past encoded symbol R1/R2
                    else:
                        color_col = "label_text"
                        symbol_col = None

                    # Convert to percentage for display
                    df["x_pct"] = df["prob_real_run1"] * 100.0
                    df["y_pct"] = df["prob_real_run2"] * 100.0

                    # Symbol map (if status exists)
                    symbol_map = None
                    if symbol_col == "status":
                        symbol_map = {
                            "Réel": "circle",
                            "Simulé (passé R1+R2)": "diamond",
                            "Simulé (passé R1)": "triangle-up",
                            "Simulé (passé R2)": "triangle-down",
                            "Simulé (filtré)": "x",
                        }

                    fig = px.scatter(
                        df,
                        x="x_pct",
                        y="y_pct",
                        color=color_col,
                        symbol=symbol_col,
                        symbol_map=symbol_map,
                        color_discrete_map={"Réel": COLOR_REAL, "Simulé": COLOR_SIM, "Inconnu": "gray"},
                        hover_data=[c for c in ["filename", "md5", "path", "passed_run1", "passed_run2", "youden_run1", "youden_run2"] if c in df.columns],
                        labels={
                            "x_pct": "Score Run1 (%)",
                            "y_pct": "Score Run2 (%)",
                            "label_text": "Type",
                            "status": "crossing thresholds",
                        },
                        title="Comparison of scores Run1 vs Run2 (Best classifier) - Real vs Simulated | lines: Youden thresholds",
                    )

                    # Axes 0-100%
                    fig.update_xaxes(range=[0, 100], ticksuffix="%", title="Score Run1 (%)")
                    fig.update_yaxes(range=[0, 100], ticksuffix="%", title="Score Run2 (%)")

                    # Youden threshold lines (if available)
                    if "youden_run1" in df.columns and df["youden_run1"].notna().any():
                        y1 = float(df["youden_run1"].dropna().iloc[0]) * 100.0
                        fig.add_vline(x=y1, line_dash="dot", line_color="orange", annotation_text=f"Youden R1: {y1:.1f}%", annotation_position="top")
                    if "youden_run2" in df.columns and df["youden_run2"].notna().any():
                        y2 = float(df["youden_run2"].dropna().iloc[0]) * 100.0
                        fig.add_hline(y=y2, line_dash="dot", line_color="purple", annotation_text=f"Youden R2: {y2:.1f}%", annotation_position="right")

                    fig.update_layout(template="plotly_white", height=650, hovermode="closest")
                    return fig
            except Exception as e:
                print(f"Error loading dashboard_dataset.parquet for scatter: {e}")

        # Load the predictions Run1 and Run2
        preds_run1_file = base_dir / "run_1" / "preds_run1.parquet"
        preds_run2_file = base_dir / "run_2" / "preds_run2.parquet"
        
        if not preds_run1_file.exists() or not preds_run2_file.exists():
            return None
        
        # Retrieve the Youden thresholds from the logs
        run_stats = get_run_statistics()
        threshold_run1 = None
        threshold_run2 = None
        
        try:
            if run_stats.get('run1_threshold') != "N/A":
                threshold_run1 = float(run_stats['run1_threshold'])
            if run_stats.get('run2_threshold') != "N/A":
                threshold_run2 = float(run_stats['run2_threshold'])
        except (ValueError, TypeError):
            pass
        
        # load dataframes
        if HAS_POLARS:
            df_run1 = pl.read_parquet(preds_run1_file)
            df_run2 = pl.read_parquet(preds_run2_file)
            
            # Convert to pandas for Plotly
            df_run1_pd = df_run1.to_pandas()
            df_run2_pd = df_run2.to_pandas()
        else:
            df_run1_pd = pd.read_parquet(preds_run1_file)
            df_run2_pd = pd.read_parquet(preds_run2_file)
        
        # Identify the probability columns
        prob_col_run1 = "prob_real" if "prob_real" in df_run1_pd.columns else None
        prob_col_run2 = "prob_real" if "prob_real" in df_run2_pd.columns else None
        
        if not prob_col_run1 or not prob_col_run2:
            return None
        
        # Identify the label columns (real/simulated)
        label_col = None
        for col in ["target", "true_label", "label"]:
            if col in df_run1_pd.columns:
                label_col = col
                break
        
        # Filter to only keep the alignments that were preserved after run1
        # (i.e. those that are present in run2)
        run2_real_dir = base_dir / "run_2_real"
        run2_sim_dir = base_dir / "run_2_sim"
        
        # Retrieve the list of files that were kept after run1
        kept_after_run1 = set()
        
        if run2_real_dir.exists():
            kept_after_run1.update(f.name for f in run2_real_dir.glob("*.fasta"))
        if run2_sim_dir.exists():
            kept_after_run1.update(f.name for f in run2_sim_dir.glob("*.fasta"))
        
        # Prepare MD5 (to check that we are comparing the same files)
        md5_map_sim = build_md5_map(run2_sim_dir)
        md5_map_real = build_md5_map(run2_real_dir)

        # Filter the DataFrames to only keep the alignments preserved after run1
        if kept_after_run1:
            df_run1_pd_filtered = df_run1_pd[df_run1_pd["filename"].isin(kept_after_run1)].copy()
            df_run2_pd_filtered = df_run2_pd[df_run2_pd["filename"].isin(kept_after_run1)].copy()
        else:
            # If the directories don't exist, use all alignments (fallback)
            df_run1_pd_filtered = df_run1_pd.copy()
            df_run2_pd_filtered = df_run2_pd.copy()
        
        # Merge the data on filename (only for the alignments preserved)
        df_merged = df_run1_pd_filtered[["filename", prob_col_run1]].merge(
            df_run2_pd_filtered[["filename", prob_col_run2]],
            on="filename",
            how="inner",
            suffixes=("_run1", "_run2")
        )

        # Add the MD5 to the merged (useful for debugging "same" files)
        df_merged["md5"] = df_merged["filename"].map(
            lambda fn: md5_map_sim.get(fn) or md5_map_real.get(fn) or "N/A"
        )
        # Add the path to the merged (run_2_sim prioritized, otherwise run_2_real)
        def _resolve_path(fn: str) -> str:
            p_sim = run2_sim_dir / fn
            if p_sim.exists():
                return str(p_sim.resolve())
            p_real = run2_real_dir / fn
            if p_real.exists():
                return str(p_real.resolve())
            return "N/A"

        df_merged["path"] = df_merged["filename"].map(_resolve_path)
        
        # Add the labels if available
        if label_col and label_col in df_run1_pd.columns:
            labels = df_run1_pd[["filename", label_col]].set_index("filename")[label_col].to_dict()
            df_merged["label"] = df_merged["filename"].map(labels)
            # Map the labels to text, handling NaN/None values
            df_merged["label_text"] = df_merged["label"].map({0: "Simulé", 1: "Real"}).fillna("Inconnu")
        else:
            df_merged["label_text"] = "Inconnu"
        
        # Ensure that all the values are indeed in the color_discrete_map
        # Replace any unrecognized value with "Unknown
        valid_labels = {"Real", "Simulé", "Inconnu"}
        df_merged["label_text"] = df_merged["label_text"].apply(
            lambda x: x if x in valid_labels else "Inconnu"
        )
        
        # Add a column to indicate if the simulated sequence has been kept or filtered
        # A simulated sequence is kept if prob_real >= Youden threshold
        df_merged["kept_run1"] = False
        df_merged["kept_run2"] = False
        
        if threshold_run1 is not None:
            # For RUN1: simulated sequences with prob_real >= threshold
            mask_sim_run1 = df_merged["label_text"] == "Simulé"
            df_merged.loc[mask_sim_run1, "kept_run1"] = (
                df_merged.loc[mask_sim_run1, f"{prob_col_run1}_run1"] >= threshold_run1
            )
        
        if threshold_run2 is not None:
            # For RUN2: simulated sequences with prob_real >= threshold
            mask_sim_run2 = df_merged["label_text"] == "Simulé"
            df_merged.loc[mask_sim_run2, "kept_run2"] = (
                df_merged.loc[mask_sim_run2, f"{prob_col_run2}_run2"] >= threshold_run2
            )
        
        #   Create a status column for better legend display
        def get_status(row):
            if row["label_text"] == "Réel":
                return "Réel"
            elif row["label_text"] == "Simulé":
                kept1 = row.get("kept_run1", False)
                kept2 = row.get("kept_run2", False)
                if kept1 and kept2:
                    return "Simulé (gardée R1+R2)"
                elif kept1:
                    return "Simulé (gardée R1)"
                elif kept2:
                    return "Simulé (gardée R2)"
                else:
                    return "Simulé (filtrée)"
            else:
                return "Inconnu"
        
        df_merged["status"] = df_merged.apply(get_status, axis=1)
        
        # Verify that we have valid data
        if df_merged.empty:
            return None
        
        # Create the plot scatter with detailed statuses
        use_go_scatter = False
        try:
            # Use the status column for a better display
            color_map = {
                "RReal": "blue",
                "Simulated (kept R1+R2)": "green",
                "Simulated (kept R1)": "orange",
                "Simulated (kept R2)": "yellow",
                "Simulated (filtered)": "red",
                "Unknown": "gray"
            }
            
            fig = px.scatter(
                df_merged,
                x=f"{prob_col_run1}_run1",
                y=f"{prob_col_run2}_run2",
                color="status",
                color_discrete_map=color_map,
                hover_data=["filename", "md5", "path"],
                labels={
                    f"{prob_col_run1}_run1": "Score Run1 (prob_real)",
                    f"{prob_col_run2}_run2": "Score Run2 (prob_real)",
                    "status": "Statut"
                },
                title="Comparison of Run1 vs Run2 scores (alignments retained after Run1)<br><sub>Lines: Youden thresholds | Colors: Run2 filtering status</sub>"
            )
        except Exception as e:
            # If px.scatter fails, try with go. Scatter directly
            print(f"Error with px.scatter, using go. Scatter: {e}")
            use_go_scatter = True
            fig = go.Figure()
            
            # Add the traces for each status
            color_map = {
                "Real": "blue",
                "Simulated (kept R1+R2)": "green",
                "Simulated (kept R1)": "orange",
                "Simulated (kept R2)": "yellow",
                "Simulated (filtered)": "red",
                "Unknown": "gray"
            }
            
            for status_type, color in color_map.items():
                mask = df_merged["status"] == status_type
                if mask.any():
                    fig.add_trace(go.Scatter(
                        x=df_merged.loc[mask, f"{prob_col_run1}_run1"],
                        y=df_merged.loc[mask, f"{prob_col_run2}_run2"],
                        mode='markers',
                        name=status_type,
                        marker=dict(color=color, size=8),
                        text=df_merged.loc[mask, "filename"],
                        customdata=df_merged.loc[mask, ["md5", "path"]].values,
                        hovertemplate='%{text}<br>MD5: %{customdata[0]}<br>Path: %{customdata[1]}<br>Run1: %{x:.3f}<br>Run2: %{y:.3f}<br>Statut: '
                        + status_type + '<extra></extra>'
                    ))
        
        # Add the Youden threshold lines
        max_val = max(df_merged[f"{prob_col_run1}_run1"].max(), df_merged[f"{prob_col_run2}_run2"].max())
        min_val = min(df_merged[f"{prob_col_run1}_run1"].min(), df_merged[f"{prob_col_run2}_run2"].min())
        
        # Diagonal line (y=x)
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='y=x',
            line=dict(color='gray', width=1, dash='dash'),
            showlegend=False
        ))
        
        # Vertical line for the Run1 threshold
        if threshold_run1 is not None:
            fig.add_vline(
                x=threshold_run1,
                line_dash="dot",
                line_color="orange",
                annotation_text=f"Youden R1: {threshold_run1:.3f}",
                annotation_position="top",
                opacity=0.7
            )
        
        # Horizontal line for the Run2 threshold
        if threshold_run2 is not None:
            fig.add_hline(
                y=threshold_run2,
                line_dash="dot",
                line_color="purple",
                annotation_text=f"Youden R2: {threshold_run2:.3f}",
                annotation_position="right",
                opacity=0.7
            )
        
        # Update the layout only once at the end
        layout_updates = {
            "template": "plotly_white",
            "height": 600,
            "hovermode": 'closest'
        }
        
        # If we used go.Scatter (fallback), add the axis titles
        if use_go_scatter:
            layout_updates.update({
                "xaxis_title": f"Run1 Score ({prob_col_run1})",
                "yaxis_title": f"Run2 Score ({prob_col_run2})",
                "title": "Comparison of Run1 vs Run2 scores (alignments retained after Run1)<br><sub>Lines: Youden thresholds | Colors: Run2 filtering status</sub>"
            })
        
        fig.update_layout(**layout_updates)
        
        return fig
    
    except Exception as e:
        print(f"Error while creating the scatter plot: {e}")
        import traceback
        traceback.print_exc()
        return None


def get_new_simulation_stats(base_dir):
    """Retrieve detailed statistics on new simulations generated in Run2"""
    try:
        # Load the predictions of the new simulations
        new_sim_preds_file = base_dir / "run_2" / "new_sim_predictions.parquet"
        
        if not new_sim_preds_file.exists():
            return None
        
        # Load the data
        if HAS_POLARS:
            df = pl.read_parquet(new_sim_preds_file)
            df_pd = df.to_pandas()
        else:
            df_pd = pd.read_parquet(new_sim_preds_file)
        
        # Count the total number of new simulations generated
        new_sim_dir = base_dir / "run_2" / "new_sim"
        num_generated = len(list(new_sim_dir.glob("*.fasta"))) if new_sim_dir.exists() else 0
        
        # Identify the probability column
        prob_col = "prob_real" if "prob_real" in df_pd.columns else None
        if not prob_col or df_pd.empty:
            return None
        
        scores = df_pd[prob_col].values
        
        # Calculate the basic statistics
        num_selected = len(df_pd[df_pd[prob_col] >= 0.5])  # Above the threshold
        selection_rate = (num_selected / num_generated * 100) if num_generated > 0 else 0.0
        
        # Descriptive statistics
        median_score = np.median(scores)
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        min_score = np.min(scores)
        max_score = np.max(scores)
        
        # Quartiles
        q25 = np.percentile(scores, 25)
        q75 = np.percentile(scores, 75)
        
        # Percentages of selection at different thresholds
        threshold_05 = len(df_pd[df_pd[prob_col] >= 0.5])
        threshold_07 = len(df_pd[df_pd[prob_col] >= 0.7])
        threshold_09 = len(df_pd[df_pd[prob_col] >= 0.9])
        
        return {
            "num_new_sims": num_generated,
            "num_selected": num_selected,
            "selection_rate": selection_rate,
            "median_score": median_score,
            "mean_score": mean_score,
            "std_score": std_score,
            "min_score": min_score,
            "max_score": max_score,
            "q25": q25,
            "q75": q75,
            "threshold_05": threshold_05,
            "threshold_07": threshold_07,
            "threshold_09": threshold_09,
            "scores": scores  # For visualizations
        }
    
    except Exception as e:
        print(f"Error while calculating statistics for new simulations: {e}")
        import traceback
        traceback.print_exc()
        return None


def get_run_statistics():
    """Retrieve statistics on the runs (initial data, kept after run 1 and run 2)"""
    base_dir = results_path() / "classification"
    
    stats = {
        "initial_real": 0,
        "initial_sim": 0,
        "run1_kept_sim": 0,
        "run1_threshold": "N/A",
        "run1_kept_percentage": 0.0,
        "run2_kept_sim": 0,
        "run2_threshold": "N/A",
        "run2_kept_percentage_from_run1": 0.0,
        "run2_kept_percentage_from_initial": 0.0,
        "run2_real_path": "N/A",
        "run2_sim_path": "N/A"
    }
    
    # Count the initial data
    initial_real_dir = Path("results/preprocessed/clean_data")
    initial_sim_dir = Path("results/simulations")
    
    if initial_real_dir.exists():
        stats["initial_real"] = len(list(initial_real_dir.glob("*.fasta")))
    if initial_sim_dir.exists():
        stats["initial_sim"] = len(list(initial_sim_dir.glob("*.fasta")))
    
    # Data kept after run 1 (= data in run_2)
    run2_real_dir = base_dir / "run_2_real"
    run2_sim_dir = base_dir / "run_2_sim"
    
    if run2_real_dir.exists():
        stats["run2_real_path"] = str(run2_real_dir)
    if run2_sim_dir.exists():
        stats["run2_sim_path"] = str(run2_sim_dir)
        stats["run1_kept_sim"] = len(list(run2_sim_dir.glob("*.fasta")))
    
    # Calculate the percentages for run 1
    if stats["initial_sim"] > 0:
        stats["run1_kept_percentage"] = (stats["run1_kept_sim"] / stats["initial_sim"]) * 100
    
    # Search for the threshold used in the logs (take the most recent log file)
    log_files = list(base_dir.glob("pipeline_*.log"))
    log_path = None
    if log_files:
        log_path = max(log_files, key=lambda p: p.stat().st_mtime)

    if log_path:
        try:
            with open(log_path, 'r') as f:
                content = f.read()
                # Chercher le pattern pour le threshold
                match = re.search(r"\[RUN 1\].*?optimal threshold = ([\d.]+)", content)
                if not match:
                    match = re.search(r"optimal threshold = ([\d.]+)", content)
                if match:
                    stats["run1_threshold"] = match.group(1)
        except:
            pass
    
    # Data after run 2 : extract from logs (multiple formats possible)
    if log_path:
        try:
            with open(log_path, 'r') as f:
                content = f.read()
                # Search model for RUN 2
                # Ex: "[RUN 2] Selected 68 sims marked REAL"
                # or  "[RUN 2] Selected 68 sims marked REAL (7.90% of the 861 initial simulated alignments)
                match = re.search(r"\[RUN 2\]\s+Selected\s+(\d+)\s+sims\s+flagged\s+REAL", content)
                if match:
                    stats["run2_kept_sim"] = int(match.group(1))
                    
                    # Calculate the percentages for RUN2
                    if stats["run1_kept_sim"] > 0:
                        stats["run2_kept_percentage_from_run1"] = (stats["run2_kept_sim"] / stats["run1_kept_sim"]) * 100
                    if stats["initial_sim"] > 0:
                        stats["run2_kept_percentage_from_initial"] = (stats["run2_kept_sim"] / stats["initial_sim"]) * 100
                
                # Also search for the threshold of RUN2
                match2 = re.search(r"\[RUN 2\].*?optimal threshold = ([\d.]+)", content)
                if match2:
                    stats["run2_threshold"] = match2.group(1)
        except Exception as e:
            print(f"Erreur lors de la lecture du log pour RUN 2: {e}")
    
    # Backup solution: if the log does not have the RUN2 info, use the dashboard of the dataset (more reliable source)
    try:
        ds = load_dashboard_dataset_df(base_dir)
        if ds is not None and not ds.empty:
            ds_stats = compute_dashboard_stats(ds)
            if stats["run2_threshold"] == "N/A" and ds_stats.get("youden_run2") is not None:
                stats["run2_threshold"] = f"{ds_stats['youden_run2']:.4f}"
            if stats["run2_kept_sim"] == 0 and ds_stats.get("n_sim_passed_both") is not None:

                # Attention: ds_stats['n_sim_passed_both'] = passed simulated R1&R2 (more strict),
                # but it’s at least a non-zero value if RUN2 exists.
                stats["run2_kept_sim"] = int(ds_stats["n_sim_passed_both"])
                if stats["run1_kept_sim"] > 0:
                    stats["run2_kept_percentage_from_run1"] = (stats["run2_kept_sim"] / stats["run1_kept_sim"]) * 100
                if stats["initial_sim"] > 0:
                    stats["run2_kept_percentage_from_initial"] = (stats["run2_kept_sim"] / stats["initial_sim"]) * 100
    except Exception:
        pass

    return stats


def load_dashboard_dataset_df(classif_dir: Path) -> pd.DataFrame | None:
    """Load the dashboard dataset (Run2) if present"""
    p = classif_dir / "run_2" / "dashboard_dataset.parquet"
    if not p.exists():
        return None
    try:
        if HAS_POLARS:
            return pl.read_parquet(p).to_pandas()
        return pd.read_parquet(p)
    except Exception as e:
        print(f"error loading {p}: {e}")
        return None



def load_or_build_dashboard_dataset_df(classif_dir: Path) -> pd.DataFrame | None:
    """
    Load the dashboard dataset.
    If it does not exist, it is automatically constructed and then reloaded.
    """
    ds = load_dashboard_dataset_df(classif_dir)
    if ds is not None and not ds.empty:
        return ds

    # Missing dataset attempt to build
    try:
        print("[Dashboard] dashboard_dataset.parquet not found, building it...")
        subprocess.run(
            ["uv", "run", "python", "scripts/build_dashboard_dataset.py"],
            check=True
        )
    except Exception as e:
        print(f"[Dashboard] Failed to build dashboard dataset: {e}")
        return None

    # Recharge after construction
    return load_dashboard_dataset_df(classif_dir)


def compute_dashboard_stats(df: pd.DataFrame) -> dict:
    """Reliable stats based on dashboard_dataset.parquet"""
    stats: dict = {}
    stats["n_total"] = len(df)
    if "true_label" in df.columns:
        stats["n_real"] = int((df["true_label"] == 1).sum())
        stats["n_sim"] = int((df["true_label"] == 0).sum())
    else:
        stats["n_real"] = None
        stats["n_sim"] = None

    # Youden thresholds (run1/run2)
    stats["youden_run1"] = float(df["youden_run1"].dropna().iloc[0]) if "youden_run1" in df.columns and df["youden_run1"].notna().any() else None
    stats["youden_run2"] = float(df["youden_run2"].dropna().iloc[0]) if "youden_run2" in df.columns and df["youden_run2"].notna().any() else None

    # Passed counts on sims
    if {"true_label", "passed_run1", "passed_run2"}.issubset(set(df.columns)):
        sims = df[df["true_label"] == 0]
        stats["n_sim_passed_both"] = int(((sims["passed_run1"] == True) & (sims["passed_run2"] == True)).sum())  # noqa: E712
    else:
        stats["n_sim_passed_both"] = None

    return stats


def make_violin_plot(df: pd.DataFrame) -> go.Figure:
    """
    Violin plots Real vs Simulated for RUN1 and RUN2 (best classifier), with consistent colors.
    """
    fig = make_subplots(rows=1, cols=2, subplot_titles=("RUN 1", "RUN 2"), horizontal_spacing=0.12)

    if df.empty or "true_label" not in df.columns:
        fig.add_annotation(text="Aucune donnée", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
        fig.update_layout(template="plotly_white", height=450)
        return fig

    violin_opacity = 0.6
    points_opacity = 0.35

    for col, run_name, col_idx, youden_col in [
        ("prob_real_run1", "RUN 1", 1, "youden_run1"),
        ("prob_real_run2", "RUN 2", 2, "youden_run2"),
    ]:
        if col not in df.columns:
            continue
        # Downsample simulated data to match the number of real data (fair comparison)
        real_vals_full = df.loc[df["true_label"] == 1, col].dropna().to_numpy()
        sim_vals_full = df.loc[df["true_label"] == 0, col].dropna().to_numpy()
        n = min(len(real_vals_full), len(sim_vals_full))
        if n == 0:
            continue
        rng = np.random.default_rng(42)
        real_vals = real_vals_full if len(real_vals_full) == n else rng.choice(real_vals_full, size=n, replace=False)
        sim_vals = sim_vals_full if len(sim_vals_full) == n else rng.choice(sim_vals_full, size=n, replace=False)

        for label_val, name, color in [(0, "Simulé", COLOR_SIM), (1, "Réel", COLOR_REAL)]:
            vals = sim_vals if label_val == 0 else real_vals
            fig.add_trace(
                go.Violin(
                    y=vals * 100.0,
                    name=f"{name} (n={len(vals)})",
                    legendgroup=name,
                    showlegend=(col_idx == 1),
                    line_color=color,
                    fillcolor=color,
                    opacity=violin_opacity,
                    box_visible=True,
                    meanline_visible=False,
                    points="outliers",
                    marker=dict(color=color, opacity=points_opacity, size=4),
                ),
                row=1,
                col=col_idx,
            )

        # Youden threshold of the run
        if youden_col in df.columns and df[youden_col].notna().any():
            thr = float(df[youden_col].dropna().iloc[0]) * 100.0
            fig.add_hline(
                y=thr,
                line_dash="dash",
                line_color="red",
                line_width=2,

                # Avoid infringing on the title of the subplot
                annotation_text=f"Youden: {thr:.1f}%",
                annotation_position="bottom right",
                annotation_font=dict(size=10),
                annotation_yshift=-20,
                row=1,
                col=col_idx,
            )

    fig.update_yaxes(range=[0, 100], ticksuffix="%", title_text="Predicted probability (%)", row=1, col=1)
    fig.update_yaxes(range=[0, 100], ticksuffix="%", title_text="Predicted probability (%)", row=1, col=2)
    fig.update_layout(template="plotly_white", height=520, title="Probability distribution (Best classifier) - RUN 1 vs RUN 2")
    return fig


def make_histograms(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("RUN 1", "RUN 2"), horizontal_spacing=0.12)
    if df.empty or "true_label" not in df.columns:
        fig.add_annotation(text="Données insuffisantes pour histogrammes", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
        fig.update_layout(template="plotly_white", height=450)
        return fig

    for col, col_idx, youden_col in [
        ("prob_real_run1", 1, "youden_run1"),
        ("prob_real_run2", 2, "youden_run2"),
    ]:
        if col not in df.columns:
            continue
        sim_full = df.loc[df["true_label"] == 0, col].dropna().to_numpy()
        real_full = df.loc[df["true_label"] == 1, col].dropna().to_numpy()
        n = min(len(real_full), len(sim_full))
        if n == 0:
            continue
        rng = np.random.default_rng(42)
        sim = (sim_full if len(sim_full) == n else rng.choice(sim_full, size=n, replace=False)) * 100.0
        real = (real_full if len(real_full) == n else rng.choice(real_full, size=n, replace=False)) * 100.0

        fig.add_trace(go.Histogram(x=real, nbinsx=40, name=f"Réel (n={len(real)})", marker_color=COLOR_REAL, opacity=0.6, showlegend=(col_idx == 1)), row=1, col=col_idx)
        fig.add_trace(go.Histogram(x=sim, nbinsx=40, name=f"Simulé (n={len(sim)})", marker_color=COLOR_SIM, opacity=0.6, showlegend=(col_idx == 1)), row=1, col=col_idx)

        if youden_col in df.columns and df[youden_col].notna().any():
            thr = float(df[youden_col].dropna().iloc[0]) * 100.0

            # Put the annotation at the bottom to avoid titles
            fig.add_vline(
                x=thr,
                line_dash="dash",
                line_color="red",
                annotation_text=f"Youden: {thr:.1f}%",
                annotation_position="bottom",
                annotation_font=dict(size=10),
                annotation_yshift=-20,
                row=1,
                col=col_idx,
            )

    fig.update_layout(template="plotly_white", height=520, barmode="overlay", title="Histograms of probabilities — RUN 1 vs RUN 2")
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    fig.update_yaxes(title_text="Fréquence")
    return fig


def make_boxplot_comparison(df: pd.DataFrame) -> go.Figure:
    # 4 boxplots lisibles : (RUN1, RUN2) x (Réel, Simulé) sans chevauchement
    fig = make_subplots(rows=1, cols=2, subplot_titles=("RUN 1", "RUN 2"), horizontal_spacing=0.12)
    if df.empty or "true_label" not in df.columns:
        fig.add_annotation(text="Insufficient data for boxplot", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
        fig.update_layout(template="plotly_white", height=450)
        return fig

    for col_idx, (run_col, youden_col) in enumerate(
        [("prob_real_run1", "youden_run1"), ("prob_real_run2", "youden_run2")],
        start=1,
    ):
        if run_col not in df.columns:
            continue

        # Same strategy: sample to compare to equal numbers
        real_full = df.loc[df["true_label"] == 1, run_col].dropna().to_numpy()
        sim_full = df.loc[df["true_label"] == 0, run_col].dropna().to_numpy()
        n = min(len(real_full), len(sim_full))
        if n == 0:
            continue
        rng = np.random.default_rng(42)
        real_sample = real_full if len(real_full) == n else rng.choice(real_full, size=n, replace=False)
        sim_sample = sim_full if len(sim_full) == n else rng.choice(sim_full, size=n, replace=False)

        fig.add_trace(
            go.Box(
                y=sim_sample * 100.0,
                name=f"Simulé (n={n})",
                marker_color=COLOR_SIM,
                boxmean=False,
                showlegend=(col_idx == 1),
                legendgroup="Simulé",
            ),
            row=1,
            col=col_idx,
        )
        fig.add_trace(
            go.Box(
                y=real_sample * 100.0,
                name=f"Réel (n={n})",
                marker_color=COLOR_REAL,
                boxmean=False,
                showlegend=(col_idx == 1),
                legendgroup="Réel",
            ),
            row=1,
            col=col_idx,
        )

        # Youden at the bottom (avoid headlines)
        if youden_col in df.columns and df[youden_col].notna().any():
            thr = float(df[youden_col].dropna().iloc[0]) * 100.0
            fig.add_hline(
                y=thr,
                line_dash="dot",
                line_color="red",
                line_width=2,
                annotation_text=f"Youden: {thr:.1f}%",
                annotation_position="bottom right",
                annotation_font=dict(size=10),
                annotation_yshift=-20,
                row=1,
                col=col_idx,
            )

    fig.update_layout(
        template="plotly_white",
        height=550,
        title="Boxplots (RReal vs Simulated) — RUN 1 vs RUN 2",
        yaxis_title="Predicted probability (%)",
    )
    fig.update_yaxes(range=[0, 100], ticksuffix="%")
    return fig


def create_roc_curves_plotly(classifier):
    """Create the interactive ROC curves with Plotly for a classifier"""
    fig = go.Figure()
    
    colors = {"run_1": "blue", "run_2": "green"}
    found_data = False
    
    try:
        for run_num in [1, 2]:
            roc_data = load_roc_data(classifier, run_num)
            if roc_data is not None and not roc_data.empty:
                found_data = True

                # Calculate AUC
                auc_score = auc(roc_data["fpr"], roc_data["tpr"])
                
                fig.add_trace(go.Scatter(
                    x=roc_data["fpr"],
                    y=roc_data["tpr"],
                    mode='lines',
                    name=f'RUN {run_num} (AUC = {auc_score:.3f})',
                    line=dict(color=colors[f"run_{run_num}"], width=2),
                ))

                # Youden’s optimal threshold (max TPR - FPR) + point on the curve
                if "threshold" in roc_data.columns:
                    try:
                        j = (roc_data["tpr"] - roc_data["fpr"]).to_numpy()
                        idx = int(np.nanargmax(j))
                        youden_thr = float(roc_data["threshold"].iloc[idx])
                        youden_fpr = float(roc_data["fpr"].iloc[idx])
                        youden_tpr = float(roc_data["tpr"].iloc[idx])

                        fig.add_trace(go.Scatter(
                            x=[youden_fpr],
                            y=[youden_tpr],
                            mode="markers",
                            name=f"RUN {run_num} Youden: {youden_thr:.3f}",
                            marker=dict(size=10, color=colors[f"run_{run_num}"], symbol="x"),
                            showlegend=True,
                            hovertemplate="Youden threshold: %{customdata:.3f}<br>FPR=%{x:.3f}<br>TPR=%{y:.3f}<extra></extra>",
                            customdata=[youden_thr],
                        ))
                    except Exception:
                        pass
        
        if found_data:
            # Reference line (random classifier)
            fig.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode='lines',
                name='Random',
                line=dict(color='gray', width=1, dash='dash')
            ))
        
        fig.update_layout(
            title=f"Courbes ROC - {classifier}",
            xaxis_title="False Positive Rate (FPR)",
            yaxis_title="True Positive Rate (TPR)",
            template="plotly_white",
            hovermode='closest',
            legend=dict(x=0.6, y=0.1),
            height=500,
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1])
        )
        
        if not found_data:
            # Define axis boundaries even without data
            fig.update_xaxes(range=[0, 1])
            fig.update_yaxes(range=[0, 1])
            fig.add_annotation(
                text=f"No ROC data available for {classifier}<br><br>ROC curves are computed from best_preds.parquet<br>which must contain 'prob_real' and 'target'",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=12, color="orange"),
                align="center"
            )
    except Exception as e:
        fig.add_annotation(
            text=f"Erreur: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=12, color="red")
        )
    
    return fig


def create_learning_curves_plotly(classifier):
    """Create the interactive learning curves with Plotly for a classifier"""
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('RUN 1', 'RUN 2'),
        vertical_spacing=0.15
    )
    
    colors_train = {"run_1": "blue", "run_2": "darkblue"}
    colors_val = {"run_1": "red", "run_2": "darkred"}
    found_data = False
    
    try:
        for idx, run_num in enumerate([1, 2], start=1):
            history = load_train_history(classifier, run_num)
            if history is not None and not history.empty and "epoch" in history.columns:
                found_data = True
                
                # Identify the loss columns
                train_loss_col = None
                val_loss_col = None
                
                for col in history.columns:
                    if "loss" in col.lower() and "val" not in col.lower():
                        train_loss_col = col
                    if "val" in col.lower() and "loss" in col.lower():
                        val_loss_col = col
                
                # Group by epoch (average if several runs)
                grouped = history.groupby("epoch").mean(numeric_only=True).reset_index()
                
                # Train loss
                if train_loss_col and train_loss_col in grouped.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=grouped["epoch"],
                            y=grouped[train_loss_col],
                            mode='lines+markers',
                            name=f'Train Loss',
                            line=dict(color=colors_train[f"run_{run_num}"], width=2),
                            legendgroup=f'run{run_num}',
                            showlegend=(idx == 1)
                        ),
                        row=idx, col=1
                    )
                
                # Validation loss
                if val_loss_col and val_loss_col in grouped.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=grouped["epoch"],
                            y=grouped[val_loss_col],
                            mode='lines+markers',
                            name=f'Val Loss',
                            line=dict(color=colors_val[f"run_{run_num}"], width=2),
                            legendgroup=f'run{run_num}',
                            showlegend=(idx == 1)
                        ),
                        row=idx, col=1
                    )
        
        fig.update_xaxes(title_text="Epoch", row=1, col=1)
        fig.update_xaxes(title_text="Epoch", row=2, col=1)
        fig.update_yaxes(title_text="Loss", row=1, col=1)
        fig.update_yaxes(title_text="Loss", row=2, col=1)
        
        fig.update_layout(
            title=f"Learning curves - {classifier}",
            template="plotly_white",
            hovermode='x unified',
            height=600
        )
        
        if not found_data:
            fig.add_annotation(
                text=f"No training data available to {classifier}<br>Check that the classifier has been trained and that history files are present.",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=14, color="orange"),
                align="center"
            )
    except Exception as e:
        fig.add_annotation(
            text=f"Erreur: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=12, color="red")
        )
    
    return fig


def list_tree_files():
    td = results_path() / "trees"
    if not td.exists():
        return []
    return sorted([p for p in td.glob("*") if p.is_file()])


def make_app():
    external_stylesheets = [dbc.themes.BOOTSTRAP]
    app = Dash(__name__, external_stylesheets=external_stylesheets, suppress_callback_exceptions=True)
    server = app.server

    app.layout = dbc.Container(
        [
            html.H2("ApprentiPhylo - Pipeline Dashboard", className="my-3 text-center"),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader("Source / Controls"),
                                    dbc.CardBody(
                                        [
                                            html.Div("Base results dir:"),
                                            html.Pre(str(results_path())),
                                            dbc.Button("Refresh now", id="btn-refresh", color="primary", className="mb-2"),
                                            html.Div(id="last-action", style={"fontSize": "12px", "color": "gray"}),
                                            html.Hr(),
                                            html.Div("Auto-refresh interval (minutes):"),
                                            dcc.Input(id="input-interval", type="number", value=REFRESH_INTERVAL_MS//60000, step=1, min=1),
                                        ]
                                    ),
                                ],
                                className="mb-3",
                            ),
                            dbc.Card(
                                [
                                    dbc.CardHeader("Files"),
                                    dbc.CardBody(
                                        [
                                            html.Div([
                                                html.Strong("Metric file:"),
                                                html.Div(id="metrics-file", className="mt-2 small")
                                            ], className="mb-3"),
                                            html.Hr(),
                                            html.Div([
                                                html.Strong("Classification files:"),
                                                html.Div(id="classif-file", className="mt-2 small")
                                            ], className="mb-3"),
                                            html.Hr(),
                                            html.Div([
                                html.Strong("Tree files:"),
                                html.P("Click on a tree to view itr", className="text-muted small mb-2"),
                                                html.Div(id="tree-list")
                                            ]),
                                        ]
                                    ),
                                ]
                            ),
                        ],
                        width=3,
                    ),
                    dbc.Col(
                        [
                            dcc.Tabs(
                                id="tabs-main",
                                value="tab-sim",
                                children=[
                                    dcc.Tab(label="Simulation (MPD)", value="tab-sim"),
                                    dcc.Tab(label="Classification", value="tab-classif"),
                                    dcc.Tab(label="Selected Tree", value="tab-tree"),
                                    dcc.Tab(label="Logs", value="tab-logs"),
                                ],
                            ),
                            html.Div(id="tab-content", className="mt-3"),
                        ],
                        width=9,
                    ),
                ]
            ),
            # Interval for auto-refresh
            dcc.Interval(id="interval-refresh", interval=REFRESH_INTERVAL_MS, n_intervals=0),
            # Location component to manage URL
            dcc.Location(id="url", refresh=False),
        ],
        fluid=True,
    )

    # -------------------------
    # Callbacks
    # -------------------------

    @app.callback(
        Output("interval-refresh", "interval"),
        Input("input-interval", "value"),
    )
    def update_interval(minutes):
        """Converts minutes to milliseconds for auto-refresh interval."""
        try:
            minutes = int(minutes)
            # Minimum 1 minute (60000 ms)
            return max(60000, minutes * 60000)
        except Exception:
            return REFRESH_INTERVAL_MS

    @app.callback(
        Output("metrics-file", "children"),
        Output("classif-file", "children"),
        Output("tree-list", "children"),
        Input("interval-refresh", "n_intervals"),
        Input("btn-refresh", "n_clicks"),
    )
    def refresh_file_lists(n_intervals, n_clicks):
        """List available files in the left column; updates periodically or on click."""
        try:
            # Metrics
            metrics_file = results_path() / "metrics_results" / "mpd_results.csv"
            if metrics_file.exists():
                mf_node = dbc.Badge(
                    [html.I(className="bi bi-check-circle me-1"), "mpd_results.csv"],
                    color="success",
                    className="me-1"
                )
            else:
                mf_node = dbc.Badge(
                    [html.I(className="bi bi-x-circle me-1"), "Non trouvé"],
                    color="secondary"
                )

            # Classification (adapt to current outputs: parquet/logs/exports)
            cd = results_path() / "classification"
            classif_candidates = []
            if cd.exists():
                def file_row(p: Path, label: str | None = None):
                    ok = p.exists()
                    icon = "bi-check-circle" if ok else "bi-x-circle"
                    color = "#198754" if ok else "#6c757d"
                    rel = None
                    try:
                        rel = str(p.resolve().relative_to(results_path().resolve()))
                    except Exception:
                        rel = None
                    return html.Div(
                        [
                            html.I(className=f"bi {icon} me-1", style={"color": color}),
                            (html.A(
                                label or str(p.relative_to(cd)),
                                href=f"/view-results/{rel}" if (ok and rel and p.is_file()) else None,
                                target="_blank",
                                style={"textDecoration": "none"} if (ok and rel and p.is_file()) else {},
                            ) if (label or True) else html.Span("")),
                            (html.Span(" ", className="me-1") if (ok and rel and p.is_file()) else html.Span()),
                            (html.A(
                                "[download]",
                                href=f"/download-results/{rel}",
                                target="_blank",
                                className="small text-muted",
                                style={"marginLeft": "6px"},
                            ) if (ok and rel and p.is_file()) else html.Span()),
                        ],
                        className="mb-1",
                    )

                # key files
                classif_candidates.extend(
                    [
                        file_row(cd / "pipeline_20251217-120751.log", "pipeline log (dernier)"),
                        file_row(cd / "run_1" / "preds_run1.parquet"),
                        file_row(cd / "run_2" / "preds_run2.parquet"),
                        file_row(cd / "run_2" / "dashboard_dataset.parquet"),
                        file_row(cd / "run_2" / "new_sim_predictions.parquet"),
                    ]
                )

                # display the real 'last pipeline log' if present
                pipeline_logs = sorted(cd.glob("pipeline_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
                if pipeline_logs:
                    classif_candidates[0] = file_row(pipeline_logs[0], f"pipeline log (dernier): {pipeline_logs[0].name}")

                # exports (files)
                exports_dir = cd / "exports"
                if exports_dir.exists():
                    classif_candidates.append(
                        html.Div(
                            [
                                html.I(className="bi bi-folder2-open me-1"),
                                html.A("exports/", href="/browse-results/classification/exports", target="_blank", className="small", style={"textDecoration": "none"}),
                            ],
                            className="mt-2 mb-1",
                        )
                    )
            if not classif_candidates:
                classif_candidates = [html.Div(
                    [html.I(className="bi bi-info-circle me-1"), "No classification file found"],
                    className="text-muted small"
                )]

            # Trees - Improved display with clickable links
            trees = list_tree_files()
            if trees:
                tree_nodes = []
                for p in trees:
                    tree_nodes.append(
                        dcc.Link(
                            href=f"?tab=tab-tree&tree={p.name}",
                            children=dbc.ListGroupItem([
                                html.Div([
                                    html.I(className="bi bi-file-earmark-text me-2", style={"color": "#6c757d"}),
                                    html.Span(p.name, style={"fontSize": "13px"}),
                                    html.I(className="bi bi-arrow-right-circle ms-auto", style={"color": "#0dcaf0", "fontSize": "16px"}),
                                ], className="d-flex align-items-center")
                            ], className="py-2 px-3 list-group-item-action", style={
                                "border": "none", 
                                "borderBottom": "1px solid #f0f0f0"
                            }),
                            style={"textDecoration": "none", "color": "inherit"}
                        )
                    )
                
                # Create the list with overflow
                tree_display = html.Div(tree_nodes, style={"maxHeight": "400px", "overflowY": "auto"})
            else:
                tree_display = html.Div("No tree files found in results/trees", className="text-muted text-center py-3")

            return mf_node, classif_candidates, tree_display

        except Exception as e:
            tb = traceback.format_exc()
            error_msg = html.Div(f"Error: {str(e)}", className="text-danger small")
            return error_msg, error_msg, error_msg

    # Callbacks to synchronize the URL with the state of the app
    @app.callback(
        Output("tabs-main", "value"),
        Output("last-action", "children"),
        Input("url", "search"),
        prevent_initial_call=False,
    )
    def sync_tab_from_url(search):
        """Synchronize the active tab and display the selected tree from the URL"""
        if search:
            params = parse_qs(search.lstrip('?'))
            tab = params.get('tab', ['tab-sim'])[0]
            
            # If a tree is selected in the URL, display the message
            if 'tree' in params:
                tree_name = params['tree'][0]
                return tab, f"Arbre sélectionné: {tree_name}"
            
            return tab, ""
        return "tab-sim", ""  # Default tab
    
    @app.callback(
        Output("url", "search", allow_duplicate=True),
        Input("tabs-main", "value"),
        State("url", "search"),
        prevent_initial_call=True,
    )
    def sync_url_from_tab(tab, current_search):
        """Update the URL when the user changes tabs manually"""
        # Parser the current settings
        params = {}
        if current_search:
            params = parse_qs(current_search.lstrip('?'))
            # Convert lists to simple values
            params = {k: v[0] if isinstance(v, list) else v for k, v in params.items()}
        
        # Update the tab parameter
        params['tab'] = tab
        
        # Reconstruct the URL
        return '?' + urlencode(params)
    
    @app.callback(
        Output("tab-content", "children"),
        Input("tabs-main", "value"),
        Input("url", "search"),
        Input("interval-refresh", "n_intervals"),
    )
    def render_tab(tab, url_search, _):
        """Render the main tab content depending on which tab is active"""
        try:
            if tab == "tab-sim":
                metrics_file = results_path() / "metrics_results" / "mpd_results.csv"
                if metrics_file.exists():
                    df = safe_read_csv(metrics_file)
                    if df.empty:
                        return html.Div("Metrics file exists but could not be read or is empty.")

                    return html.Div([
                        dbc.Row([
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardBody([
                                        html.H5("Display options", className="mb-3"),
                                        dbc.Switch(
                                            id="outlier-toggle",
                                            label="Hide the outliers (IQR method)",
                                            value=False,
                                            className="mb-2"
                                        ),
                                        html.Small(
                                            "Outliers are detected with the IQR (Interquartile Range) method. "
                                            "Values outside of Q1-1.5*IQR and Q3+1.5*IQR are considered outliers.",
                                            className="text-muted"
                                        )
                                    ])
                                ], className="mb-3")
                            ], width=12)
                        ]),
                        html.Div(id="sim-plots-container")
                    ])
                else:
                    return html.Div("No metrics file found at results/metrics_results/mpd_results.csv")


            elif tab == "tab-classif":
                classif_dir = results_path() / "classification"
                if not classif_dir.exists():
                    return html.Div("No classification directory found (results/classification).")

                predictions_dir = classif_dir / "predictions_analysis"
                
                # Determine the best classifier
                best_clf = get_best_classifier()
                
                # Retrieve the run statistics
                run_stats = get_run_statistics()
                ds_df = load_or_build_dashboard_dataset_df(classif_dir)
                ds_stats = compute_dashboard_stats(ds_df) if ds_df is not None else None
                
                children = [
                    html.H3("Classification Results", className="mb-4 text-center"),
                    html.Hr(),
                    
                    # Section Statistiques
                    html.H4("Run Statistics", className="mb-3"),
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader("Initial Data"),
                                dbc.CardBody([
                                    html.P([html.Strong("Real: "), f"{run_stats['initial_real']}"]),
                                    html.P([html.Strong("Simulated: "), f"{run_stats['initial_sim']}"]),
                                ])
                            ])
                        ], width=3),
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader("After RUN1"),
                                dbc.CardBody([
                                    html.P([html.Strong("Simulated kept: "), f"{run_stats['run1_kept_sim']}"]),
                                    html.P([html.Strong("Percentage: "), f"{run_stats['run1_kept_percentage']:.2f}%"]),
                                    html.P([html.Strong("Threshold: "), f"{run_stats['run1_threshold']}"]),
                                ])
                            ])
                        ], width=3),
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader("Après RUN 2"),
                                dbc.CardBody([
                                    html.P([html.Strong("Simulated kept (log): "), f"{run_stats['run2_kept_sim']}"]),
                                    html.P([html.Strong("% from RUN1 (log): "), f"{run_stats['run2_kept_percentage_from_run1']:.2f}%"]),
                                    html.P([html.Strong("% from initial (log): "), f"{run_stats['run2_kept_percentage_from_initial']:.2f}%"]),
                                    html.P([html.Strong("Threshold RUN2 (log): "), f"{run_stats.get('run2_threshold', 'N/A')}"]),
                                    html.Hr(),
                                    html.P([html.Strong("Dataset dashboard: "), "OK" if ds_stats else "N/A"]),
                                    html.P([html.Strong("Youden RUN1 (dataset): "), f"{ds_stats['youden_run1']:.4f}" if ds_stats and ds_stats.get("youden_run1") is not None else "N/A"]),
                                    html.P([html.Strong("Youden RUN2 (dataset): "), f"{ds_stats['youden_run2']:.4f}" if ds_stats and ds_stats.get("youden_run2") is not None else "N/A"]),
                                    html.P([html.Strong("Simulated passed R1&R2 (dataset): "), f"{ds_stats['n_sim_passed_both']}" if ds_stats and ds_stats.get("n_sim_passed_both") is not None else "N/A"]),
                                ])
                            ])
                        ], width=3),
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader("Results directories (RUN2 / exports)"),
                                dbc.CardBody([
                                    html.P([html.Strong("RUN2 real (input): ")], style={"fontSize": "10px"}),
                                    html.P(
                                        html.A(
                                            str((classif_dir / "run_2_real").resolve()),
                                            href="/browse-results/classification/run_2_real",
                                            target="_blank",
                                            style={"textDecoration": "none", "fontSize": "9px", "wordBreak": "break-all"},
                                        )
                                    ),
                                    html.P([html.Strong("RUN2 simulated (input): ")], style={"fontSize": "10px"}),
                                    html.P(
                                        html.A(
                                            str((classif_dir / "run_2_sim").resolve()),
                                            href="/browse-results/classification/run_2_sim",
                                            target="_blank",
                                            style={"textDecoration": "none", "fontSize": "9px", "wordBreak": "break-all"},
                                        )
                                    ),
                                    html.Hr(),
                                    html.P([html.Strong("RUN2 new_sim/: ")], style={"fontSize": "10px"}),
                                    html.P(
                                        html.A(
                                            str((classif_dir / "run_2" / "new_sim").resolve()),
                                            href="/browse-results/classification/run_2/new_sim",
                                            target="_blank",
                                            style={"textDecoration": "none", "fontSize": "9px", "wordBreak": "break-all"},
                                        )
                                    ),
                                    html.Hr(),
                                    html.P([html.Strong("Exports (canonique): ")], style={"fontSize": "10px"}),
                                    html.P(
                                        html.A(
                                            str((classif_dir / "exports").resolve()),
                                            href="/browse-results/classification/exports",
                                            target="_blank",
                                            style={"textDecoration": "none", "fontSize": "9px", "wordBreak": "break-all"},
                                        )
                                    ),
                                    html.P("Note: `exports/run2_dataset/` contient les FASTA utilisés pour RUN2 (real/sim).", style={"fontSize": "8px", "color": "gray", "marginTop": "5px"}),
                                ])
                            ])
                        ], width=3),
                    ], className="mb-4"),
                    html.Hr(),
                ]
                
                # ==========================================
                # SECTION 1-2: DIRECT PLOTS (without iframe) from dashboard_dataset.parquet
                # ==========================================
                if ds_df is not None and not ds_df.empty:
                    # For distributions (violin/hist/box): display the complete dataset RUN2 (Real + Simulated)
                    # in order to have correct histograms (not biased by the "passed" filter).
                    ds_view = ds_df

                    children.extend([
                        html.H4(f"Probability distribution (Best: {best_clf})", className="mb-3"),
                        html.P(
                            "Real (blue) vs Simulated (purple). Youden thresholds are indicated on each run.",
                            className="text-muted",
                        ),
                        dbc.Row([
                            dbc.Col([dcc.Graph(figure=make_violin_plot(ds_view), id="violin-direct")], width=12),
                        ], className="mb-3"),
                        dbc.Row([
                            dbc.Col([dcc.Graph(figure=make_histograms(ds_view), id="hist-direct")], width=6),
                            dbc.Col([dcc.Graph(figure=make_boxplot_comparison(ds_view), id="box-direct")], width=6),
                        ], className="mb-4"),
                        html.Hr(className="my-4"),
                    ])
                else:
                    children.append(html.Div("Dataset dashboard not found. Lunch: uv run python scripts/build_dashboard_dataset.py", className="alert alert-warning"))
                
                # ==========================================
                # SECTION 3: SELECTION OF THE CLASSIFIER
                # ==========================================
                children.extend([
                    html.H4("Detailed analysis by classifier", className="mb-3"),
                    dbc.Row([
                        dbc.Col([
                            html.Label("Select a classifier:", className="fw-bold"),
                            dcc.Dropdown(
                                id="classifier-dropdown-tab",
                                options=[
                                    {"label": "AACnnClassifier", "value": "AACnnClassifier"},
                                    {"label": "DenseMsaClassifier", "value": "DenseMsaClassifier"},
                                    {"label": "DenseSiteClassifier", "value": "DenseSiteClassifier"},
                                    {"label": "LogisticRegressionClassifier", "value": "LogisticRegressionClassifier"},
                                ],
                                value=best_clf,
                                clearable=False,
                            ),
                        ], width=6)
                    ], className="mb-3"),
                    html.Div(id="classifier-details"),
                ])
                
                # ==========================================
                # SECTION 4: SCATTER PLOT RUN1 vs RUN2
                # ==========================================
                scatter_fig = create_run1_run2_scatter_plot(classif_dir)
                if scatter_fig:
                    children.extend([
                        html.Hr(className="my-4"),
                        html.H4("Comparison of Run1 vs Run2 scores", className="mb-3"),
                        html.P(
                            """
                            Scatter plot showing the prediction scores of races 1 and 2.
                            Only the alignments retained after Run 1 are displayed (present in run_2_real/ and run_2_sim/).
                            The dashed lines indicate the Youden thresholds.
                            Colors represent the filtering state in Run 2: Real (blue), Simulated retained in Run 1 and Run 2 (green), Simulated retained only in Run 1 (orange), Simulated retained only in Run 2 (yellow) and Filtered Simulated Alignments (red).
                            """, className="text-muted"
                        ),
                        html.P(
                            "The legend is interactive: clicking on a category hides or shows the corresponding points, allowing for targeted exploration of specific subsets of alignments within the scatter plot." ,  className="alert alert-warning"
                        ),
                        dcc.Graph(figure=scatter_fig, id="scatter-run1-run2"),
                        html.Hr(className="my-4"),
                    ])
                
                # ==========================================
                # SECTION 5: NEW SIMULATION STATISTICS
                # ==========================================
                new_sim_stats = get_new_simulation_stats(classif_dir)
                if new_sim_stats:
                    # Create a histogram of the scores of the new simulations
                    hist_fig = None
                    if "scores" in new_sim_stats and len(new_sim_stats["scores"]) > 0:
                        hist_fig = px.histogram(
                            x=new_sim_stats["scores"],
                            nbins=50,
                            title="Distribution of the scores of the new simulations",
                            labels={"x": "Probability of being real", "y": "Number of simulations"},
                            marginal="box"
                        )
                        hist_fig.update_layout(
                            template="plotly_white",
                            height=400,
                            showlegend=False
                        )
                        # Add vertical lines for the thresholds
                        hist_fig.add_vline(x=0.5, line_dash="dash", line_color="orange", 
                                          annotation_text="Threshold 0.5", annotation_position="top")
                        hist_fig.add_vline(x=0.7, line_dash="dash", line_color="red",
                                          annotation_text="Threshold 0.7", annotation_position="top")
                        hist_fig.add_vline(x=new_sim_stats["median_score"], line_dash="dot", 
                                          line_color="blue", annotation_text="MMedian", annotation_position="top")
                    
                    children.extend([
                        html.H4("Detailed statistics on the new simulations (Run2)", className="mb-3"),
                        html.P(
                            "These statistics concern the new simulations generated between Run1 and Run2 "
                            "to balance the number of simulated data in the training dataset of Run2.",
                            className="text-muted mb-3"
                        ),
                        # First line: Main metrics
                        dbc.Row([
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardHeader("Generated number"),
                                    dbc.CardBody([
                                        html.H3(f"{new_sim_stats['num_new_sims']}", className="text-center"),
                                        html.P("New simulations", className="text-muted text-center mb-0")
                                    ])
                                ])
                            ], width=2),
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardHeader("Selected (≥0.5)"),
                                    dbc.CardBody([
                                        html.H3(f"{new_sim_stats['num_selected']}", className="text-center"),
                                        html.P(f"({new_sim_stats['selection_rate']:.1f}%)", className="text-muted text-center mb-0")
                                    ])
                                ])
                            ], width=2),
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardHeader("Score médian"),
                                    dbc.CardBody([
                                        html.H3(f"{new_sim_stats['median_score']:.3f}", className="text-center"),
                                        html.P("Median probability", className="text-muted text-center mb-0")
                                    ])
                                ])
                            ], width=2),
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardHeader("Mean score"),
                                    dbc.CardBody([
                                        html.H3(f"{new_sim_stats['mean_score']:.3f}", className="text-center"),
                                        html.P("Mean probability", className="text-muted text-center mb-0")
                                    ])
                                ])
                            ], width=2),
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardHeader("Standard deviation"),
                                    dbc.CardBody([
                                        html.H3(f"{new_sim_stats['std_score']:.3f}", className="text-center"),
                                        html.P("Dispersion", className="text-muted text-center mb-0")
                                    ])
                                ])
                            ], width=2),
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardHeader("Plage"),
                                    dbc.CardBody([
                                        html.H5(f"{new_sim_stats['min_score']:.3f} - {new_sim_stats['max_score']:.3f}", 
                                               className="text-center mb-0"),
                                        html.P("Min - Max", className="text-muted text-center mb-0")
                                    ])
                                ])
                            ], width=2),
                        ], className="mb-3"),
                        # Second line: Quartiles and thresholds
                        dbc.Row([
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardHeader("Quartiles"),
                                    dbc.CardBody([
                                        html.P([html.Strong("Q25: "), f"{new_sim_stats['q25']:.3f}"], className="mb-1"),
                                        html.P([html.Strong("Q75: "), f"{new_sim_stats['q75']:.3f}"], className="mb-0"),
                                    ])
                                ])
                            ], width=3),
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardHeader("Selection by threshold"),
                                    dbc.CardBody([
                                        html.P([html.Strong("≥ 0.5: "), f"{new_sim_stats['threshold_05']} simulations"], className="mb-1"),
                                        html.P([html.Strong("≥ 0.7: "), f"{new_sim_stats['threshold_07']} simulations"], className="mb-1"),
                                        html.P([html.Strong("≥ 0.9: "), f"{new_sim_stats['threshold_09']} simulations"], className="mb-0"),
                                    ])
                                ])
                            ], width=3),
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardHeader("Selection rate (%)"),
                                    dbc.CardBody([
                                        html.P([html.Strong("Threshold 0.5: "), 
                                               f"{(new_sim_stats['threshold_05']/new_sim_stats['num_new_sims']*100):.1f}%"], 
                                              className="mb-1"),
                                        html.P([html.Strong("Threshold 0.7: "), 
                                               f"{(new_sim_stats['threshold_07']/new_sim_stats['num_new_sims']*100):.1f}%"], 
                                              className="mb-1"),
                                        html.P([html.Strong("Threshold 0.9: "), 
                                               f"{(new_sim_stats['threshold_09']/new_sim_stats['num_new_sims']*100):.1f}%"], 
                                              className="mb-0"),
                                    ])
                                ])
                            ], width=3),
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardHeader("IQR"),
                                    dbc.CardBody([
                                        html.H5(f"{new_sim_stats['q75'] - new_sim_stats['q25']:.3f}", 
                                               className="text-center mb-0"),
                                        html.P("Interquartile Range", className="text-muted text-center mb-0")
                                    ])
                                ])
                            ], width=3),
                        ], className="mb-4"),
                        # Distribution histogram
                        html.Div([
                            dcc.Graph(figure=hist_fig, id="new-sim-histogram") if hist_fig else 
                            html.Div("Insufficient data to generate the histogram", className="alert alert-info")
                        ], className="mb-4"),
                        html.Hr(className="my-4"),
                    ])
                
                # ==========================================
                # SECTION 6: BEST PREDICTIONS RUN 2
                # ==========================================
                best_preds_df = get_best_predictions_run2()
                if best_preds_df is not None and not best_preds_df.empty:
                    children.extend([
                        html.Hr(className="my-4"),
                        html.H4("Best predictions RUN 2 (Complete analysis)", className="mb-3"),
                        html.P([
                            f"Top {min(50, len(best_preds_df))} simulations ranked by probability RUN 2. ",
                            html.Strong("Columns : "),
                            "filename, prob_real_run1 (RUN 1), pred_class_run1, prob_real_run2 (RUN 2), pred_class_run2, alignment length, number of sequences"
                        ], className="text-muted"),
                        dbc.Card([
                            dbc.CardBody([
                                html.Div([
                                    dbc.Table.from_dataframe(
                                        best_preds_df.head(50).round(4),  # Round to 4 decimal places (like R)
                                        striped=True,
                                        bordered=True,
                                        hover=True,
                                        responsive=True,
                                        size="sm"
                                    )
                                ], style={"maxHeight": "500px", "overflowY": "scroll"})
                            ])
                        ], className="mb-4"),
                        html.P([
                            html.Strong(f"Total: "),
                            f"{len(best_preds_df)} simulations in RUN 2 | ",
                            html.Strong("Légende: "),
                            "pred_class: 0=Simulé, 1=Réel"
                        ], className="text-muted")
                    ])
                else:
                    children.extend([
                        html.Hr(className="my-4"),
                        html.Div("No RUN 2 prediction available. Check that the RUN 2 has been executed.", className="alert alert-warning")
                    ])
                
                return html.Div(children)


            elif tab == "tab-tree":
                # Extract the tree name from the URL
                tree_name = None
                if url_search:
                    params = parse_qs(url_search.lstrip('?'))
                    if 'tree' in params:
                        tree_name = params['tree'][0]

                if not tree_name:
                    return html.Div([
                        dbc.Card([
                            dbc.CardBody([
                                html.Div([
                                    html.I(className="bi bi-info-circle", style={"fontSize": "48px", "color": "#6c757d"}),
                                    html.H4("No tree selected", className="mt-3"),
                                    html.P("Click on a tree in the list on the left to visualize it.", 
                                           className="text-muted")
                                ], className="text-center py-5")
                            ])
                        ])
                    ])
                
                # Build the complete path to the tree file
                p = results_path() / "trees" / tree_name
                if not p.exists():
                    return html.Div([
                        dbc.Alert(f"The tree file '{tree_name}' no longer exists. Path: {p}", color="danger")
                    ])
                
                # Read the file Newick
                raw = p.read_text()
                
                content = [
                    dbc.Card([
                        dbc.CardHeader([
                            html.H4([
                                html.I(className="bi bi-file-earmark-text me-2"),
                                f"Tree: {p.name}"
                            ], className="mb-0")
                        ]),
                        dbc.CardBody([
                            # Tree information
                            dbc.Row([
                                dbc.Col([
                                    html.Strong("File name: "),
                                    html.Span(p.name)
                                ], width=6),
                                dbc.Col([
                                    html.Strong("Size: "),
                                    html.Span(f"{len(raw)} characters")
                                ], width=6),
                            ], className="mb-3"),

                            # Download button
                            dbc.Button(
                                [html.I(className="bi bi-download me-2"), "Download tree file"],
                                href=f"/download-tree/{p.name}",
                                color="primary",
                                size="sm",
                                external_link=True,
                                className="mb-3"
                            ),
                            
                            # Newick Format display
                            html.H5("Newick Format:", className="mt-3"),
                            dbc.Card([
                                dbc.CardBody([
                                    html.Pre(
                                        raw[:2000] + ("..." if len(raw) > 2000 else ""),
                                        style={
                                            "backgroundColor": "#f8f9fa",
                                            "padding": "15px",
                                            "borderRadius": "5px",
                                            "fontSize": "12px",
                                            "overflowX": "auto",
                                            "maxHeight": "200px",
                                            "overflowY": "auto"
                                        }
                                    )
                                ])
                            ], className="mb-3"),
                        ])
                    ], className="mb-3")
                ]
                
                # Visualization of the tree with Bio.Phylo and matplotlib
                if HAS_PHYLO:
                    try:
                        tree = Phylo.read(str(p), "newick")
                        n_leaves = len(tree.get_terminals())
                        
                        # Improved style with matplotlib
                        try:
                            plt.style.use('seaborn-v0_8-whitegrid')
                        except:
                            try:
                                plt.style.use('seaborn-whitegrid')
                            except:
                                plt.style.use('default')
                        base_height = 10
                        height_per_leaf = 0.4
                        fig_height = max(base_height, n_leaves * height_per_leaf)
                        fig_width = min(16, 12 + (n_leaves / 15))
                        
                        figfile = io.BytesIO()
                        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
                        fig.patch.set_facecolor('white')
                        ax.set_facecolor('white')
                        
                        Phylo.draw(tree, axes=ax, do_show=False)
                        ax.spines['top'].set_visible(False)
                        ax.spines['right'].set_visible(False)
                        ax.spines['bottom'].set_color('#2d3436')
                        ax.spines['left'].set_color('#2d3436')
                        ax.tick_params(colors='#2d3436')
                        ax.grid(True, alpha=0.3, linestyle='--')
                        
                        plt.tight_layout()
                        plt.savefig(figfile, format="png", bbox_inches="tight", dpi=200, facecolor='white', edgecolor='none')
                        plt.close()
                        figfile.seek(0)
                        encoded = base64.b64encode(figfile.read()).decode("ascii")
                        
                        content.append(
                            dbc.Card([
                                dbc.CardHeader([
                                    html.H5([
                                        html.I(className="bi bi-diagram-3 me-2"),
                                        "Visualization of the phylogenetic tree"
                                    ], className="mb-0")
                                ]),
                                dbc.CardBody([
                                    dbc.Alert([
                                        html.Strong(f"Number of leaves: {n_leaves}"),
                                        html.Br(),
                                        html.Small("Visualization with Bio.Phylo and matplotlib", className="text-muted")
                                    ], color="info", className="mb-3"),
                                    html.Img(
                                        src="data:image/png;base64," + encoded,
                                        style={
                                            "maxWidth": "100%", 
                                            "border": "2px solid #dee2e6", 
                                            "borderRadius": "8px",
                                            "boxShadow": "0 2px 4px rgba(0,0,0,0.1)"
                                        }
                                    )
                                ])
                            ])
                        )
                    except Exception as e:
                        content.append(
                            dbc.Alert([
                                html.Strong("Visualization error: "),
                                str(e)
                            ], color="warning")
                        )
                else:
                    content.append(
                        dbc.Alert([
                            html.Strong("Visualization not available"),
                            html.Br(),
                            "Install biopython and matplotlib to enable tree visualization. "
                        ], color="info")
                    )
                
                return html.Div(content)

            elif tab == "tab-logs":
                lf = get_project_root() / "logs" / "pipeline_log.csv"
                if not lf.exists():
                    return dbc.Alert([
                        html.I(className="bi bi-exclamation-triangle me-2"),
                        "No log file found (logs/pipeline_log.csv)"
                    ], color="warning")
                
                try:
                    # Read and parse the CSV
                    df_logs = pd.read_csv(lf)
                    
                    if df_logs.empty:
                        return dbc.Alert("The log file is empty.", color="info")
                    
                    # Reverse the order to see the most recent logs first
                    df_logs = df_logs.iloc[::-1]
                    
                    # Format the duration in minutes and seconds if it’s in seconds
                    if "duration" in df_logs.columns:
                        def format_duration(seconds):
                            try:
                                s = float(seconds)
                                if s < 60:
                                    return f"{s:.1f}s"
                                else:
                                    minutes = int(s // 60)
                                    secs = int(s % 60)
                                    return f"{minutes}m {secs}s"
                            except:
                                return str(seconds)
                        
                        df_logs["duration"] = df_logs["duration"].apply(format_duration)
                    
                    # Limit to 100 last entries
                    display_df = df_logs.head(100)

                    def parse_args(val):
                        if pd.isna(val):
                            return None
                        s = str(val)
                        # The args column is often a repr() of dict python
                        try:
                            return ast.literal_eval(s)
                        except Exception:
                            # Some logs contain non-literal objects (ex: <function ...>)
                            try:
                                s2 = re.sub(r"<function[^>]*>", "'<function>'", s)
                                return ast.literal_eval(s2)
                            except Exception:
                                pass
                            # fallback: try direct json parsing
                            try:
                                return json.loads(s)
                            except Exception:
                                return s

                    def pretty_json(obj) -> str:
                        if obj is None:
                            return ""
                        if isinstance(obj, str):
                            return obj
                        return json.dumps(obj, indent=2, ensure_ascii=False, default=str)

                    def status_badge(status_raw: str):
                        s = (status_raw or "").lower()
                        if "success" in s or s.strip() == "ok":
                            return dbc.Badge("[OK]", color="success", pill=True, className="me-2")
                        if "error" in s or "failed" in s or "exception" in s:
                            return dbc.Badge("[ERROR]", color="danger", pill=True, className="me-2")
                        return dbc.Badge("[INFO]", color="secondary", pill=True, className="me-2")

                    accordion_items = []
                    for _, row in display_df.iterrows():
                        step = str(row.get("step", "N/A"))
                        status = str(row.get("status", "N/A"))
                        duration = str(row.get("duration", ""))
                        raw_args = row.get("args", "")
                        args_obj = parse_args(raw_args)
                        args_pretty = pretty_json(args_obj)

                        # Extract a "command" if possible
                        cmd = None
                        if isinstance(args_obj, dict):
                            cmd = args_obj.get("command") or args_obj.get("cmd")
                        if not cmd:
                            # fallback if args not parseable: extract from the string
                            try:
                                m = re.search(r"['\"]command['\"]\s*:\s*['\"]([^'\"]+)['\"]", str(raw_args))
                                if m:
                                    cmd = m.group(1)
                            except Exception:
                                pass

                        def build_cmdline(obj, raw) -> str:
                            """Build a pseudo readable command line."""
                            if isinstance(obj, dict):
                                parts = [str(obj.get("command") or obj.get("cmd") or "")]

                                # preferred order of keys
                                preferred = ["yaml", "config", "real_align", "sim_align", "align", "tree", "output", "threshold", "tools", "two_iterations", "no_progress"]
                                keys = [k for k in preferred if k in obj] + [k for k in obj.keys() if k not in preferred and k not in ("command", "cmd", "func")]
                                for k in keys:
                                    v = obj.get(k)
                                    if v is None:
                                        continue
                                    flag = f"--{k.replace('_','-')}"
                                    if isinstance(v, bool):
                                        if v:
                                            parts.append(flag)
                                    else:
                                        parts.append(flag)
                                        parts.append(str(v))
                                line = " ".join([p for p in parts if p])
                                return line.strip() or "(not available)"
                            
                            # if it's a string, return the raw version (abbreviated)
                            s = str(raw)
                            return (s[:400] + (" ..." if len(s) > 400 else "")) if s else "(not available)"

                        cmdline = build_cmdline(args_obj, raw_args)

                        title = html.Div(
                            [
                                status_badge(status),
                                html.Span(step, style={"fontWeight": 700}),
                                html.Span(f"  {duration}" if duration else "", className="text-muted small ms-2"),
                                html.Div(
                                    status,
                                    className="text-muted",
                                    style={"fontSize": "12px", "marginTop": "2px"},
                                ),
                            ],
                            style={"lineHeight": "1.15"},
                        )

                        accordion_items.append(
                            dbc.AccordionItem(
                                [
                                    html.Div(
                                        [
                                            html.Div(
                                                [
                                                    html.Div(
                                                        [
                                                            html.Small("commande:", className="text-muted"),
                                                            html.Div(
                                                                [
                                                                    html.Span(
                                                                        (cmd or "commande"),
                                                                        style={"color": "#7ee787", "fontWeight": 800},
                                                                    ),
                                                                    html.Span("  ", style={"whiteSpace": "pre"}),
                                                                    html.Span(
                                                                        cmdline.replace(str(cmd or ""), "", 1).strip() if cmd else cmdline,
                                                                        style={"color": "#c9d1d9"},
                                                                    ),
                                                                ],
                                                                style={
                                                                    "backgroundColor": "#0b1220",
                                                                    "color": "#e6edf3",
                                                                    "padding": "10px 12px",
                                                                    "borderRadius": "8px",
                                                                    "fontFamily": "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', 'Courier New', monospace",
                                                                    "fontSize": "13px",
                                                                    "border": "1px solid rgba(255,255,255,0.08)",
                                                                    "overflowX": "auto",
                                                                    "whiteSpace": "pre",
                                                                },
                                                            )
                                                        ],
                                                        className="mb-2",
                                                    ),
                                                    html.Div(
                                                        [
                                                            html.Small("args:", className="text-muted"),
                                                            html.Pre(
                                                                args_pretty,
                                                                style={
                                                                    "backgroundColor": "#0b1220",
                                                                    "color": "#c9d1d9",
                                                                    "padding": "10px 12px",
                                                                    "borderRadius": "8px",
                                                                    "fontFamily": "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', 'Courier New', monospace",
                                                                    "fontSize": "12px",
                                                                    "maxHeight": "260px",
                                                                    "overflowY": "auto",
                                                                    "overflowX": "auto",
                                                                    "border": "1px solid rgba(255,255,255,0.08)",
                                                                },
                                                            ),
                                                        ]
                                                    ),
                                                ]
                                            )
                                        ]
                                    )
                                ],
                                title=title,
                            )
                        )
                    
                    return html.Div([
                        dbc.Card([
                            dbc.CardHeader([
                                html.H4([
                                    html.I(className="bi bi-clock-history me-2"),
                                    "Pipeline history logs"
                                ], className="mb-0")
                            ]),
                            dbc.CardBody([
                                dbc.Alert([
                                    html.Strong(f"Total admissions: {len(df_logs)} | "),
                                    f"Display of the most recent {min(100, len(df_logs))} entries."
                                ], color="info", className="mb-3"),

                                dbc.Accordion(
                                    accordion_items,
                                    start_collapsed=True,
                                    flush=True,
                                    always_open=False,
                                ),
                                
                                html.Hr(),
                                dbc.Button(
                                    [html.I(className="bi bi-download me-2"), "Download the complete logs (CSV)"],
                                    color="secondary",
                                    size="sm",
                                    href="/download-results/logs/pipeline_log.csv",
                                    external_link=True
                                )
                            ])
                        ])
                    ])
                    
                except Exception as e:
                    return dbc.Alert([
                        html.Strong("Error loading logs: "),
                        str(e)
                    ], color="danger")

            else:
                return html.Div("Tab not implemented.")
        except Exception as e:
            return html.Div("Error rendering tab: " + str(e) + "\n" + traceback.format_exc())

    # Callback to manage the display of plots with/without outliers
    @app.callback(
        Output("sim-plots-container", "children"),
        Input("outlier-toggle", "value"),
        Input("interval-refresh", "n_intervals"),
    )
    def update_sim_plots(remove_outliers, _):
        """Updates the simulation plots with or without outliers"""
        metrics_file = results_path() / "metrics_results" / "mpd_results.csv"
        if not metrics_file.exists():
            return html.Div("No metrics file found at results/metrics_results/mpd_results.csv")
        
        df = safe_read_csv(metrics_file)
        if df.empty:
            return html.Div("Metrics file exists but could not be read or is empty.")
        
        # Filter the outliers if requested (IQR method)
        if remove_outliers and "MPD" in df.columns:
            total_count = len(df)
            Q1 = df["MPD"].quantile(0.25)
            Q3 = df["MPD"].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            df_filtered = df[(df["MPD"] >= lower_bound) & (df["MPD"] <= upper_bound)]
            num_outliers = total_count - len(df_filtered)
            df = df_filtered
            
            outlier_info = dbc.Alert([
                html.I(className="bi bi-info-circle me-2"),
                f"Masked outliers: {num_outliers} points ({num_outliers/total_count*100:.1f}%) "
                f"outside [{lower_bound:.3f}, {upper_bound:.3f}]"
            ], color="info", className="mb-3")
        else:
            outlier_info = html.Div()
        
        # Histogramme MPD
        fig_hist = px.histogram(
            df, x="MPD", nbins=40, title="MPD – Histogram",
            marginal="box",
            template="plotly_white"
        )
        fig_hist.update_layout(height=500)

        # Distribution curve (KDE)
        fig_kde = px.density_contour(
            df, x="MPD", marginal_y="violin", title="MPD – KDE Distribution Curve",
            template="plotly_white"
        )
        fig_kde.update_layout(height=500)

        # Scatter MPD vs n_leaves
        fig_scatter = px.scatter(
            df, x="n_leaves", y="MPD", title="MPD vs n_leaves",
            template="plotly_white",
            hover_data=["MPD", "n_leaves"]
        )
        fig_scatter.update_layout(height=500)

        return html.Div([
            outlier_info,
            dcc.Graph(figure=fig_hist, id="mpd-histogram"),
            dcc.Graph(figure=fig_kde, id="mpd-kde"),
            dcc.Graph(figure=fig_scatter, id="mpd-scatter")
        ])

    # Callback to display the details of the selected classifier
    @app.callback(
        Output("classifier-details", "children"),
        Input("classifier-dropdown-tab", "value"),
        prevent_initial_call=False
    )
    def display_classifier_details(selected_classifier):
        """Displays ROC curves and learning curves for the selected classifier"""
        if not selected_classifier:
            return html.Div("Select a classifier to see details.")
        
        try:
            # Create the ROC curves
            fig_roc = create_roc_curves_plotly(selected_classifier)
            
            # Create the learning curves
            fig_learning = create_learning_curves_plotly(selected_classifier)
            
            # Return a single div with a unique ID and fixed height
            return html.Div([
                dbc.Row([
                    dbc.Col([
                        html.H5(f"ROC curves - {selected_classifier}", className="text-center mb-3"),
                        html.Div([
                            dcc.Graph(
                                id=f"roc-graph-{selected_classifier}",
                                figure=fig_roc,
                                config={'displayModeBar': True, 'displaylogo': False},
                                style={'height': '500px'}
                            ),
                        ], style={'height': '500px'}),
                    ], width=6),
                    dbc.Col([
                        html.H5(f"Learning curves - {selected_classifier}", className="text-center mb-3"),
                        html.Div([
                            dcc.Graph(
                                id=f"learning-graph-{selected_classifier}",
                                figure=fig_learning,
                                config={'displayModeBar': True, 'displaylogo': False},
                                style={'height': '600px'}
                            ),
                        ], style={'height': '600px'}),
                    ], width=6),
                ], className="mt-3"),
            ], id=f"classif-details-container-{selected_classifier}", style={'minHeight': '650px', 'maxHeight': '650px'})
        except Exception as e:
            return html.Div([
                html.Div(f"Error loading details for {selected_classifier}: {str(e)}", className="alert alert-danger"),
                html.Pre(traceback.format_exc(), style={"fontSize": "10px"})
            ], id=f"error-container-{selected_classifier}")

    # Flask route to serve tree files for download
    @server.route("/download-tree/<path:filename>")
    def download_tree(filename):
        p = results_path() / "trees" / filename
        if not p.exists():
            return flask.abort(404)
        return flask.send_file(str(p), as_attachment=True, download_name=filename)

    def _safe_results_path(rel_path: str) -> Path | None:
        """
        Builds a safe path under results/ (protects against ..).
        Returns None if the path exits from results/.
        """
        base = results_path().resolve()
        p = (base / rel_path).resolve()
        try:
            p.relative_to(base)
        except Exception:
            return None
        return p

    @server.route("/download-results/<path:relpath>")
    def download_results(relpath):
        p = _safe_results_path(relpath)
        if p is None or (not p.exists()) or p.is_dir():
            return flask.abort(404)
        return flask.send_file(str(p), as_attachment=True, download_name=p.name)

    @server.route("/view-results/<path:relpath>")
    def view_results(relpath):
        p = _safe_results_path(relpath)
        if p is None or (not p.exists()) or p.is_dir():
            return flask.abort(404)
        
        # Simple text display (size limit)
        try:
            size = p.stat().st_size
            max_bytes = 200_000
            with open(p, "rb") as f:
                raw = f.read(max_bytes)
            text = raw.decode("utf-8", errors="replace")
            if size > max_bytes:
                text += "\n\n... (tronqué) ..."
        except Exception as e:
            text = f"Erreur de lecture: {e}"
        return flask.Response(
            f"<pre style='white-space:pre-wrap;font-family:monospace'>{escape(text)}</pre>",
            mimetype="text/html",
        )

    @server.route("/browse-results/<path:relpath>")
    def browse_results(relpath):
        p = _safe_results_path(relpath)
        if p is None or (not p.exists()) or (not p.is_dir()):
            return flask.abort(404)
        items = []
        for child in sorted(p.iterdir()):
            rel = str(child.resolve().relative_to(results_path().resolve()))
            if child.is_dir():
                items.append(f"<li>📁 <a href='/browse-results/{rel}'>{child.name}/</a></li>")
            else:
                items.append(
                    f"<li>📄 {child.name} "
                    f"[<a href='/view-results/{rel}'>view</a>] "
                    f"[<a href='/download-results/{rel}'>download</a>]</li>"
                )
        html_body = (
            f"<h3>Browsing: results/{escape(relpath)}</h3>"
            "<ul>" + "\n".join(items) + "</ul>"
        )
        return flask.Response(html_body, mimetype="text/html")

    return app, server


def run_dashboard():
    """Launch the Dash dashboard with robust error management"""
    try:
        app, server = make_app()
        print(f"\nDashboard lunched on http://127.0.0.1:8050")
        print("Press Ctrl+C to stop the server\n")
        
        # Launch the server with error handling
        app.run(debug=True, use_reloader=False)
    except KeyboardInterrupt:
        print("\nDashboard shutdown requested by the user (Ctrl+C)")
        print("Dashboard closed properly.")
    except Exception as e:
        print(f"\nFatal error in the dashboard: {e}")
        import traceback
        traceback.print_exc()
        print("\nThe dashboard will now close.")
        raise


if __name__ == "__main__":
    run_dashboard()