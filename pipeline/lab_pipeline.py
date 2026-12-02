"""
Kubeflow Pipelines KFP SDK v2 definition
for the AI-Native DevOps lab.

All components use the same pre-built Docker image.

MLFLOW_TRACKING_URI is injected into every task
through the Kubeflow pipeline environment.
"""

import os
from kfp import dsl, compiler


# --------------------------------------------------
# Configuration
# --------------------------------------------------

LAB_IMAGE = "ai-devops-lab:1.0"

# Replace with the VERIFIED Docker network gateway
# reachable from Minikube Pods.
MLFLOW_TRACKING_URI = "http://<gateway-ip>:5000"


# --------------------------------------------------
# Shared task configuration
# --------------------------------------------------

def _with_mlflow_env(task: dsl.PipelineTask) -> dsl.PipelineTask:

    return (
        task
        .set_env_variable(
            name="MLFLOW_TRACKING_URI",
            value=MLFLOW_TRACKING_URI
        )
        .set_caching_options(False)
    )


# --------------------------------------------------
# 1. Training component
# --------------------------------------------------

@dsl.component(base_image=LAB_IMAGE)
def train_op(
    label: str,
    n_estimators: int,
    max_depth: int
) -> str:

    import subprocess
    import sys

    command = [
        "python",
        "/opt/lab/scripts/train.py",
        "--label", label,
        "--n-estimators", str(n_estimators),
        "--max-depth", str(max_depth)
    ]

    print("========== TRAIN OP STARTED ==========", flush=True)
    print("Command:", " ".join(command), flush=True)

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    print("========== TRAIN SCRIPT STDOUT ==========", flush=True)
    print(result.stdout or "No stdout produced", flush=True)

    print("========== TRAIN SCRIPT STDERR ==========", flush=True)
    print(
        result.stderr or "No stderr produced",
        file=sys.stderr,
        flush=True
    )

    print(
        f"TRAIN SCRIPT EXIT CODE: {result.returncode}",
        flush=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Training script failed with exit code "
            f"{result.returncode}. Check the training stderr."
        )

    run_ids = [
        line.split("=", 1)[1].strip()
        for line in result.stdout.splitlines()
        if line.startswith("RUN_ID=")
    ]

    if not run_ids:
        raise RuntimeError(
            "Training completed but RUN_ID was not returned."
        )

    print(f"RUN_ID={run_ids[0]}", flush=True)

    return run_ids[0]


# --------------------------------------------------
# 2. Evaluation gate component
# --------------------------------------------------

@dsl.component(base_image=LAB_IMAGE)
def evaluation_gate_op(run_id: str, threshold: float):

    import subprocess

    subprocess.run(
        [
            "python",
            "/opt/lab/scripts/evaluation_gate.py",
            "--run-id", run_id,
            "--threshold", str(threshold)
        ],
        check=True
    )


# --------------------------------------------------
# 3. Model registration component
# --------------------------------------------------

@dsl.component(base_image=LAB_IMAGE)
def register_model_op(run_id: str) -> str:

    import subprocess
    import sys

    result = subprocess.run(
        [
            "python",
            "/opt/lab/scripts/register_model.py",
            "--run-id", run_id
        ],
        capture_output=True,
        text=True
    )

    print(result.stdout, flush=True)
    print(result.stderr, file=sys.stderr, flush=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"Model registration failed: {result.stderr}"
        )

    versions = [
        line.split("=", 1)[1].strip()
        for line in result.stdout.splitlines()
        if line.startswith("REGISTERED_VERSION=")
    ]

    if not versions:
        raise RuntimeError(
            "REGISTERED_VERSION was not returned."
        )

    return versions[0]


# --------------------------------------------------
# 4. Model alias component
# --------------------------------------------------

@dsl.component(base_image=LAB_IMAGE)
def set_alias_op(version: str, alias: str = "champion"):

    import subprocess

    subprocess.run(
        [
            "python",
            "/opt/lab/scripts/set_alias.py",
            "--version", version,
            "--alias", alias
        ],
        check=True
    )


# --------------------------------------------------
# 5. Production validation component
# --------------------------------------------------

@dsl.component(base_image=LAB_IMAGE)
def production_validate_op(alias: str = "champion"):

    import subprocess

    subprocess.run(
        [
            "python",
            "/opt/lab/scripts/production_validate.py",
            "--alias", alias
        ],
        check=True
    )


# --------------------------------------------------
# Pipeline definition
# --------------------------------------------------

@dsl.pipeline(name="ai-devops-model-lifecycle")
def lab_pipeline(
    label: str = "v1",
    n_estimators: int = 150,
    max_depth: int = 8,
    eval_threshold: float = 0.90,
    promote_alias: str = "champion"
):

    # Training
    train_task = _with_mlflow_env(
        train_op(
            label=label,
            n_estimators=n_estimators,
            max_depth=max_depth
        )
    )

    # Evaluation gate
    gate_task = _with_mlflow_env(
        evaluation_gate_op(
            run_id=train_task.output,
            threshold=eval_threshold
        )
    )

    gate_task.after(train_task)

    # Registration
    register_task = _with_mlflow_env(
        register_model_op(
            run_id=train_task.output
        )
    )

    register_task.after(gate_task)

    # Alias promotion
    promote_task = _with_mlflow_env(
        set_alias_op(
            version=register_task.output,
            alias=promote_alias
        )
    )

    promote_task.after(register_task)

    # Production validation
    validate_task = _with_mlflow_env(
        production_validate_op(
            alias=promote_alias
        )
    )

    validate_task.after(promote_task)


# --------------------------------------------------
# Compile pipeline
# --------------------------------------------------

if __name__ == "__main__":

    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "lab_pipeline.yaml"
    )

    compiler.Compiler().compile(
        lab_pipeline,
        out_path
    )

    print(f"Compiled successfully -> {out_path}")

    print(
        "MLFLOW_TRACKING_URI baked into this compile: "
        f"{MLFLOW_TRACKING_URI}"
    )
