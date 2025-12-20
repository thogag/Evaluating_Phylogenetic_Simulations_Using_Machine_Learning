"""
classification.py
==================
Creates the config.json for the simulations-classifiers pipeline
and launches it (single iteration or two-iteration mode).
"""

import json
from pathlib import Path
import subprocess


def run_classification(realali, simali, output, config, tools, two_iterations=False, threshold=0.5, sim_config_2=None):
    """
    Prepare the JSON configuration file and start the pipeline.

    Args:
        realali (str): Path to real alignments.
        simali (str): Path to simulated alignments.
        output (str): Output folder for results.
        config (str): Path to the JSON template configuration file.
        tools (str): Folder of necessary tools.
        two_iterations (bool): If True, enables Run1 + Run2 automatically.
        threshold (float): Decision threshold for flagging 'real' simulations.
        sim_config_2 (dict, optional): Configuration to generate new simulations between run1 and run2.
    """
    output = Path(output)
    real_ali = Path(realali)
    sim_ali = Path(simali)
    tools = Path(tools)

    output.mkdir(parents=True, exist_ok=True)

    # Load the template configuration
    template_path = Path(config)
    if not template_path.exists():
        raise FileNotFoundError(f"Classification config not found: {template_path}")

    with open(template_path, "r") as f:
        data = json.load(f)

    # Inject the real paths into the config
    data["out_path"] = str(output)
    data["real_path"] = str(real_ali)
    data["sim_path"] = str(sim_ali)
    
    # Add sim_config_2 if provided (for generating new simulations between run1 and run2)
    if sim_config_2 is not None:
        data["sim_config_2"] = sim_config_2

        # Also save in run_1/store_1 for future reference
        store_dir = output / "run_1" / "store_1"
        store_dir.mkdir(parents=True, exist_ok=True)
        with open(store_dir / "sim_config.json", "w") as f:
            json.dump(sim_config_2, f, indent=4)

    # Save the final config.json
    final_config = output / "config.json"
    with open(final_config, "w") as f:
        json.dump(data, f, indent=4)

    # Determine the ordered path to the pipeline script
    pipeline_script = tools / "src" / "classifiers" / "pipeline.py"

    if not pipeline_script.exists():
        raise FileNotFoundError(f"Pipeline script not found: {pipeline_script}")

    command = [
        "uv", "run", "python",
        str(pipeline_script),
        "--config", str(final_config),
        "--threshold", str(threshold),
        "--no-progress"
    ]

    # Enable run1 + run2 if specified
    if two_iterations:
        command.append("--two-iterations")

    print("\nLaunching classification pipeline…")
    print(f"-> script: {pipeline_script}")
    print(f"-> mode: {'TWO-ITERATIONS' if two_iterations else 'RUN1 ONLY'}")
    subprocess.run(command, check=True)
