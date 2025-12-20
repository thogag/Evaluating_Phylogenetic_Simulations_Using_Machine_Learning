import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from fpdf import FPDF
import shutil
import numpy as np
from sklearn.metrics import roc_curve, auc


def load_and_concat_parquets(base_dir, classifiers, filename):
    """
    Load and concatenate the files . parquet of a given type for all classifiers.
    Cherche dans run_1/ et run_2/ et aussi directement dans les dossiers des classifieurs.
    Charge les fichiers des deux runs s'ils existent.
    """

    dfs = []
    for clf in classifiers:
        found_in_runs = False
        # Search in run_1 and run_2 - load both if they exist

        for run_dir in ["run_1", "run_2"]:
            path = base_dir / run_dir / clf / filename
            if path.exists():
                df = pd.read_parquet(path)
                df["classifier"] = clf
                if "run" not in df.columns:
                    df["run"] = run_dir
                elif "run" in df.columns and df["run"].isna().all():
                    df["run"] = run_dir
                dfs.append(df)
                found_in_runs = True

                # Copy also to the folder of the classifier for compatibility (only from run_1 to avoid overwriting)
                if run_dir == "run_1":
                    clf_dir = base_dir / clf
                    clf_dir.mkdir(exist_ok=True)
                    shutil.copy(path, clf_dir / filename)
        
        # If not found in RUN1/RUN2, search directly in the classifier folder
        if not found_in_runs:
            path = base_dir / clf / filename
            if path.exists():
                df = pd.read_parquet(path)
                df["classifier"] = clf
                if "run" not in df.columns:
                    df["run"] = "unknown"
                dfs.append(df)
            else:
                print(f"Missing file : {base_dir}/(run_1|run_2)/{clf}/{filename}")
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    else:
        return pd.DataFrame()  # Empty dataframe 


def plot_learning_curves(df, output_dir):
    """
    Generates the learning curves for each classifier.
    Tries to guess the correct name of the loss columns.
    Uses the same scale (0 to max) for all loss curves.
    Includes run_1 and run_2 curves separately.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    plots = []

    # Check if the DataFrame is empty or does not have the "classifier" column
    if df.empty or "classifier" not in df.columns:
        print("No training data available to generate the learning curves.")
        return plots

    # Detect loss columns
    possible_train_loss = [c for c in df.columns if "loss" in c.lower() and "val" not in c.lower()]
    possible_val_loss = [c for c in df.columns if "val" in c.lower() and "loss" in c.lower()]
    
    if not possible_train_loss:
        print("No loss column found in the data. Learning curves cannot be generated.")
        return plots
    
    # Calculate the max of all losses to have the same scale
    max_loss = 0
    loss_cols = possible_train_loss + possible_val_loss
    for col in loss_cols:
        if col in df.columns:
            col_max = df[col].max()
            if pd.notna(col_max) and col_max > 0:
                max_loss = max(max_loss, col_max)
    
    # If max_loss is always 0, use 1.0 as default
    if max_loss == 0:
        max_loss = 1.0

    train_loss_col = possible_train_loss[0]
    val_loss_col = possible_val_loss[0] if possible_val_loss else None

    # Group by classify and run to create separate curves
    has_run_column = "run" in df.columns
    
    for clf, subdf in df.groupby("classifier"):
        if has_run_column:
            # Create a curve per run

            for run_name, run_subdf in subdf.groupby("run"):
                if "epoch" not in run_subdf.columns:
                    continue
                
                plt.figure()
                grouped = run_subdf.groupby("epoch").mean(numeric_only=True)
                
                if train_loss_col in grouped.columns:
                    plt.plot(grouped.index, grouped[train_loss_col], label=f"{train_loss_col}", linewidth=2)
                
                if val_loss_col and val_loss_col in grouped.columns:
                    plt.plot(grouped.index, grouped[val_loss_col], label=f"{val_loss_col}", linewidth=2)
                
                # Use the same scale for all curves
                plt.ylim(0, max_loss * 1.05)  # 5% margin at the top
                
                # Format the run label
                if run_name == "run_1":
                    run_label = "Run 1"
                elif run_name == "run_2":
                    run_label = "Run 2"
                elif run_name != "unknown":
                    run_label = run_name.replace("_", " ").title()
                else:
                    run_label = ""
                
                plt.title(f"Learning curve - {clf} ({run_label})")
                plt.xlabel("Epoch")
                plt.ylabel("Loss")
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                run_suffix = f"_{run_name}" if run_name != "unknown" else ""
                plot_path = output_dir / f"{clf}{run_suffix}_learning_curve.png"
                plt.savefig(plot_path, bbox_inches="tight", dpi=150)
                plt.close()
                plots.append(plot_path)
        else:
            # No run column, create a single curve per classifier
            
            if "epoch" not in subdf.columns:
                print(f"No 'epoch' column in {clf}, curve ignored.")
                continue
            
            plt.figure()
            grouped = subdf.groupby("epoch").mean(numeric_only=True)
            
            if train_loss_col in grouped.columns:
                plt.plot(grouped.index, grouped[train_loss_col], label=f"{train_loss_col}", linewidth=2)
            
            if val_loss_col and val_loss_col in grouped.columns:
                plt.plot(grouped.index, grouped[val_loss_col], label=f"{val_loss_col}", linewidth=2)
            
            # Use the same scale for all curves
            plt.ylim(0, max_loss * 1.05)  # 5% margin at the top
            
            plt.title(f"Learning curve - {clf}")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plot_path = output_dir / f"{clf}_learning_curve.png"
            plt.savefig(plot_path, bbox_inches="tight", dpi=150)
            plt.close()
            plots.append(plot_path)

    return plots


def plot_roc_curves(base_dir, output_dir):
    """
    Generate the ROC curves from the CSV files exported by the pipeline,
    or calculates the ROC curves from the best_preds.parquet files if the CSV does not exist.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    plots = []
    
    base_dir = Path(base_dir)
    classifiers = [
        "AACnnClassifier",
        "DenseMsaClassifier",
        "DenseSiteClassifier",
        "LogisticRegressionClassifier"
    ]
    
    # First, search for the existing ROC CSV files
    roc_csv_found = set()
    for run_dir in ["run_1", "run_2"]:
        roc_dir = base_dir / run_dir / "roc_data"
        if not roc_dir.exists():
            continue
            
        for roc_file in roc_dir.glob("*_roc.csv"):
            try:
                df = pd.read_csv(roc_file)
                
                if df.empty or "fpr" not in df.columns or "tpr" not in df.columns:
                    continue
                
                classifier = roc_file.stem.replace("_roc", "")
                roc_csv_found.add((classifier, run_dir))
                
                plt.figure(figsize=(8, 6))
                plt.plot(df["fpr"], df["tpr"], linewidth=2, label=f"{classifier} ({run_dir})")
                plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label="Random")
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title(f"Courbe ROC - {classifier} ({run_dir})")
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                # Calculate the AUC if possible
                if "tpr" in df.columns and "fpr" in df.columns:
                    try:
                        from sklearn.metrics import auc
                        auc_score = auc(df["fpr"], df["tpr"])
                        plt.text(0.6, 0.2, f"AUC = {auc_score:.3f}", 
                                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
                    except:
                        pass
                
                plot_path = output_dir / f"{classifier}_{run_dir}_roc.png"
                plt.savefig(plot_path, bbox_inches="tight", dpi=150)
                plt.close()
                plots.append(plot_path)
            except Exception as e:
                print(f"Error during the generation of the ROC curve for {roc_file}: {e}")
                continue
    
    # Next, calculate the ROC curves from best_preds.parquet for the missing classifiers
    for classifier in classifiers:
        for run_dir in ["run_1", "run_2"]:

            # Skip if we already have a CSV ROC for this classifier
            if (classifier, run_dir) in roc_csv_found:
                continue
            
            preds_path = base_dir / run_dir / classifier / "best_preds.parquet"
            if not preds_path.exists():
                continue
            
            try:
                preds_df = pd.read_parquet(preds_path)
                
                if preds_df.empty:
                    continue
                
                # Identify the probability and label columns
                prob_col = None
                if "prob_real" in preds_df.columns:
                    prob_col = "prob_real"
                elif "prob" in preds_df.columns:
                    prob_col = "prob"
                else:
                    print(f"No probability column found for {classifier} ({run_dir})")
                    continue
                
                label_col = None
                if "target" in preds_df.columns:
                    label_col = "target"
                elif "true_label" in preds_df.columns:
                    label_col = "true_label"
                else:
                    print(f"No label column found for {classifier} ({run_dir})")
                    continue
                
                # Extract data
                y_score = preds_df[prob_col].values
                y_true = preds_df[label_col].values
                
                # Check that we have both classes
                unique_labels = np.unique(y_true)
                if len(unique_labels) < 2:
                    print(f"Only {len(unique_labels)} class(s) found to {classifier} ({run_dir}), unable to compute ROC")
                    continue
                
                # Calculate the ROC curve, pos_label=1 for LABEL_SIMULATED (according to the pipeline code)
                fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
                
                # Add the point (0,0) for completeness
                fpr = np.concatenate([[0.0], fpr])
                tpr = np.concatenate([[0.0], tpr ])
                
                # Calculate the AUC
                auc_score = auc(fpr, tpr)
                
                # Generate the plot
                plt.figure(figsize=(8, 6))
                plt.plot(fpr, tpr, linewidth=2, label=f"{classifier} ({run_dir})")
                plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label="Random")
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title(f"Courbe ROC - {classifier} ({run_dir})")
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.text(0.6, 0.2, f"AUC = {auc_score:.3f}", 
                        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
                
                plot_path = output_dir / f"{classifier}_{run_dir}_roc.png"
                plt.savefig(plot_path, bbox_inches="tight", dpi=150)
                plt.close()
                plots.append(plot_path)
                
                print(f"ROC curve generated to {classifier} ({run_dir}) from best_preds.parquet")
                
            except Exception as e:
                print(f"Error during the generation of the ROC curve for {classifier} ({run_dir}): {e}")
                continue
    
    if not plots:
        print("No ROC curve available.")
    else:
        print(f"{len(plots)} ROC curve(s) generated.")

    return plots


def generate_pdf_report(train_df, pred_df, plots, output_pdf):
    """
    Generate a PDF report combining:
      - the first lines of the concatenated tables
      - the learning curves
    """

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def safe_text(text: str) -> str:
        """Converts the text to Latin-1 compatible."""
        return text.encode("latin-1", "replace").decode("latin-1")

    # Title
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, safe_text("Classification report"), ln=True, align="C")
    pdf.ln(10)

    # Section : Train history
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, safe_text("Overview of training data :"), ln=True)
    pdf.set_font("Helvetica", size=10)
    if train_df.empty:
        pdf.multi_cell(0, 5, safe_text("No training data available."))
    else:
        pdf.multi_cell(0, 5, safe_text(train_df.head().to_string(index=False)))
    pdf.ln(8)

    # Section : Best predictions
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, safe_text("Overview of best predictions :"), ln=True)
    pdf.set_font("Helvetica", size=10)
    if pred_df.empty:
        pdf.multi_cell(0, 5, safe_text("No prediction available."))
    else:
        pdf.multi_cell(0, 5, safe_text(pred_df.head().to_string(index=False)))
    pdf.ln(8)

    # Section : Learning curves
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, safe_text("Learning curves :"), ln=True)

    for plot in plots:
        pdf.add_page()
        pdf.image(str(plot), x=15, y=25, w=180)
        pdf.set_y(270)
        pdf.set_font("Helvetica", "I", 10)
        pdf.cell(0, 5, safe_text(f"{plot.name}"), align="C")

    pdf.output(str(output_pdf))
    print(f"\nPDF report generated : {output_pdf}")



def process_classification_results(base_dir="results/classification", output_pdf="results/classification/report.pdf", iteration=1):
    """
    Main function: load, concatenate, trace and export everything in a PDF.
    Easily callable from main.py.
    Args:
        base_dir (str): Base directory where classification results are stored.
        output_pdf (str): Path to the output PDF report.
        iteration (int): Iteration number (for future extensions).
    Returns:
        None
    """

    base_dir = Path(base_dir)
    output_dir = base_dir / "plots"
    output_pdf = Path(output_pdf)

    classifiers = [
        "AACnnClassifier",
        "DenseMsaClassifier",
        "DenseSiteClassifier",
        "LogisticRegressionClassifier"
    ]

    print("Reading the parquet files...")
    train_df = load_and_concat_parquets(base_dir, classifiers, "train_history.parquet")
    pred_df = load_and_concat_parquets(base_dir, classifiers, "best_preds.parquet")

    # Saving of concatenated tables
    train_concat_path = base_dir / "all_train_history.parquet"
    pred_concat_path = base_dir / "all_best_preds.parquet"

    # Save only if the DataFrames are not empty
    if not train_df.empty:
        #  Force a homogeneous typing before writing Parquet

        if "best" in train_df.columns:
        # Convert everything to text, then map to boolean

            train_df["best"] = (
                train_df["best"]
                .astype(str)  # all in text to avoid errors
                .str.strip()
                .str.lower()
                .map({"true": True, "false": False, "1": True, "0": False, "nan": pd.NA})
                .astype("boolean")
            )
        train_df.to_parquet(train_concat_path)
        print(f"Saved table : {train_concat_path}")
    else:
        print("No training data to save.")

    if not pred_df.empty:
        pred_df.to_parquet(pred_concat_path)
        print(f"Saved table : {pred_concat_path}")
    else:
        print("No prediction to save.")

    # Generation of plots
    print("\nGeneration of learning curves...")
    plots = plot_learning_curves(train_df, output_dir)

    print("\nGeneration of ROC curves...")
    roc_plots = plot_roc_curves(base_dir, output_dir)
    plots.extend(roc_plots)
    print(f"[{3*iteration}/6] PDF rendering...")
    
    # Generation of the PDF
    generate_pdf_report(train_df, pred_df, plots, output_pdf)



# INTERPRETATION
"""
#### Table 1: all_train_history.parquet
Comes from the concatenation of the train_history.parquet files of each classifier.
Each line corresponds to an epoch for a given model.
columns:
epoch = training iteration number
train_loss = loss (error) on training data
val_loss = loss on validation data (more reliable to compare)
val_acc = precision on validation
f1 = F1 score (harmonic mean between precision and recall)
lr = learning rate
best = boolean indicating if it is the best registered model

train_loss and val_loss decrease when it stabilizes -> model learns.
val_loss increases while train_loss decreases -> overfitting.
val_acc or f1 -> final performance indicators.
The higher val_acc and f1 are, the more generalized the model.


##### Table 2: all_best_preds.parquet:
Contains the best predictions made by each classifier on the test data.
Each line corresponds to an alignment on which the model makes a prediction (simulation vs real, or internal classes according to your setup).
columns:
file or id = identifier of the sample
true_label = real class
pred_label = predicted class (model prediction)
prob = probability of prediction (model confidence)
correct = boolean (1 if well ranked)
classifier = model name

The proportion of correct = 1 rate of good prediction.
If the model is always wrong about the same classes -> it lacks generalization.
You can group by classifier to calculate an average rate of precision per model.


#### Learning curves:
learning models drawn from training data.
X-Axis = epochs (training iterations)
Y-axis = loss

The two curves must descend and then stabilize together -> good learning.
If the validation curve (val_loss) remains high -> the model generalizes poorly.
If the losses are very unstable -> non-convergent learning or insufficient data.


#### Which one is the best classifier?
F1-mean score (f1) = Good compromise between accuracy and recall
Validation accuracy (val_acc) = Higher => more reliable
Stability (val_loss) = robust model
Convergence time (number of epochs before stabilization) = Faster => more efficient


#### example:
The DenseMsaClassifier model reaches an average F1 of 0.91 with a stable val_loss,
while AACnnClassifier is capping at 0.84 and showing overfitting after 15 epochs.
Logistic regression, although simpler, obtains 0.78 but converges very quickly.
Overall, DenseMsaClassifier is the most efficient and generalizes best.
"""