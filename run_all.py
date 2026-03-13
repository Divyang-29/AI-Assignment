"""
CMP-6059B/7059B Advanced Artificial Intelligence
CW1 - MASTER RUN SCRIPT

Run this file to execute the full pipeline in order:
  0. Data exploration
  1.1 MLP classifier
  1.2 Deep Learning (TextCNN) classifier
  2.  Topic discovery (LDA + K-Means)

Usage:
  python run_all.py

For demonstration only (load saved models and predict on new samples):
  python run_all.py --demo

Make sure social-media-release.csv is in the same directory.
"""

import argparse
import os, sys

def run_task(script_name, func_name="main"):
    """Import and run a task module."""
    print(f"\n{'#'*70}")
    print(f"# RUNNING: {script_name}")
    print(f"{'#'*70}\n")
    import importlib.util
    spec = importlib.util.spec_from_file_location("module", script_name)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    getattr(mod, func_name)()


def run_demo():
    """Demonstration mode - load saved models and run predictions on samples."""
    SAMPLE_TEXTS = [
    "India launches new space mission to the moon",
    "Vaccines cause autism according to a viral Facebook post",
    "Government increases tax for middle class families"
    ]

    print("\n" + "="*70)
    print("DEMO: MLP Predictions")
    print("="*70)
    try:
        import importlib.util, os
        spec = importlib.util.spec_from_file_location("mlp", "02_task1_mlp.py")
        mlp_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mlp_mod)
        mlp_mod.demo_predict(SAMPLE_TEXTS)
    except Exception as e:
        print(f"[MLP demo error] {e}")

    print("\n" + "="*70)
    print("DEMO: TextCNN Predictions")
    print("="*70)
    try:
        spec = importlib.util.spec_from_file_location("dl", "03_task1_deep_learning.py")
        dl_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl_mod)
        dl_mod.demo_predict(SAMPLE_TEXTS)
    except Exception as e:
        print(f"[CNN demo error] {e}")

    print("\n" + "="*70)
    print("DEMO: Topic Discovery")
    print("="*70)
    try:
        spec = importlib.util.spec_from_file_location("t2", "04_task2_topic_discovery.py")
        t2_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2_mod)
        t2_mod.demo_topics(SAMPLE_TEXTS)
    except Exception as e:
        print(f"[Topic demo error] {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true',
                        help='Run saved models in demo mode (no retraining)')
    parser.add_argument('--task', type=str, default='all',
                        choices=['all', '0', '1_mlp', '1_dl', '2'],
                        help='Run a specific task only')
    args = parser.parse_args()

    if args.demo:
        run_demo()
        sys.exit(0)

    # Full pipeline
    SCRIPTS = {
        '0'    : '00_data_exploration.py',
        '1_mlp': '02_task1_mlp.py',
        '1_dl' : '03_task1_deep_learning.py',
        '2'    : '04_task2_topic_discovery.py',
    }

    if args.task == 'all':
        for key, script in SCRIPTS.items():
            if os.path.exists(script):
                run_task(script)
            else:
                print(f"[SKIP] {script} not found.")
    else:
        script = SCRIPTS[args.task]
        if os.path.exists(script):
            run_task(script)
        else:
            print(f"[ERROR] {script} not found.")
