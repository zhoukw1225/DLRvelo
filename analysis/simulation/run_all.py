"""Run the complete Simulation Spiral/Fan comparison, with Spiral first."""

import argparse
import os
import shutil
import subprocess
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# VSCode's Run button supplies no command-line arguments. Reuse the existing
# preprocessed inputs by default; rerun R only when explicitly requested.
SKIP_PREPROCESS_BY_DEFAULT = True


def find_rscript():
    """Return a usable Rscript executable on Windows or POSIX systems."""
    configured = os.environ.get("RSCRIPT") or os.environ.get("RSCRIPT_EXE")
    candidates = [configured] if configured else []
    candidates.append(shutil.which("Rscript"))

    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(
        "Rscript was not found. Add R's bin directory to PATH, or set "
        "RSCRIPT to the full path of Rscript.exe."
    )


def build_commands(skip_preprocess=False):
    commands = []
    if not skip_preprocess:
        commands.extend(
            [
                ["Rscript", "1_proprecess_Fan_data.R"],
                ["Rscript", "1_proprecess_Spiral_data.R"],
            ]
        )
    commands.extend(
        [
            [sys.executable, "2_runCCCvelo_on_Fan_data.py"],
            [sys.executable, "2_runCCCvelo_on_Spiral_data.py"],
            [sys.executable, "4_summarize_simulation.py"],
            [sys.executable, "3_pl_kernel_density.py"],
        ]
    )
    return commands


def validate_inputs(skip_preprocess=False):
    required = [
        "2_runCCCvelo_on_Fan_data.py",
        "2_runCCCvelo_on_Spiral_data.py",
        "4_summarize_simulation.py",
        "3_pl_kernel_density.py",
        "dynamic_truth.py",
    ]
    if not skip_preprocess:
        required.extend(["1_proprecess_Spiral_data.R", "1_proprecess_Fan_data.R"])
    missing = [name for name in required if not os.path.isfile(os.path.join(SCRIPT_DIR, name))]
    if missing:
        raise FileNotFoundError("Missing Simulation files: " + ", ".join(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    preprocess_group = parser.add_mutually_exclusive_group()
    preprocess_group.add_argument(
        "--skip-preprocess",
        dest="skip_preprocess",
        action="store_true",
        help="Reuse existing simulationData/newInput/dynamic_lr_* inputs.",
    )
    preprocess_group.add_argument(
        "--run-preprocess",
        dest="skip_preprocess",
        action="store_false",
        help="Regenerate simulationData/newInput/dynamic_lr_* with the two R scripts.",
    )
    parser.set_defaults(skip_preprocess=SKIP_PREPROCESS_BY_DEFAULT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate Simulation files and print the commands without running them.",
    )
    args = parser.parse_args()

    validate_inputs(args.skip_preprocess)
    commands = build_commands(args.skip_preprocess)
    if not args.skip_preprocess:
        rscript = find_rscript()
        commands = [
            ([rscript] + command[1:]) if command[0] == "Rscript" else command
            for command in commands
        ]
    if args.check:
        print("Simulation file check passed. Commands:")
        for command in commands:
            print("  " + subprocess.list2cmdline(command))
        return

    for index, command in enumerate(commands, start=1):
        print(f"\n[Simulation {index}/{len(commands)}] {subprocess.list2cmdline(command)}", flush=True)
        subprocess.run(command, cwd=SCRIPT_DIR, check=True)

    print("\nSimulation pipeline completed successfully.")


if __name__ == "__main__":
    main()
