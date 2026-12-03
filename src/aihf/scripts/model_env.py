"""Print a model's serving settings as shell variables, for the sbatch scripts.

    eval "$(python -m aihf.scripts.model_env configs/experiments/e1_llama70b.yaml)"   # an experiment
    eval "$(python -m aihf.scripts.model_env configs/models/qwen38_27b.yaml)"         # or a model

sets MODEL_CONFIG, MODEL_DIR, SERVED_NAME, TP, PP, GPUS and VLLM_ARGS (plus REPEATS for an
experiment). VLLM_ARGS is a bash array holding every `vllm serve` flag from the model yaml's
`vllm:` section, so a job starts the server with

    vllm serve "$MODEL_DIR" --served-model-name "$SERVED_NAME" "${VLLM_ARGS[@]}" --host ... --port ...

One source of truth: the parser, chat template and every other server setting live only in the
model yaml (which is saved with each run), never in a job script.
"""

import json
import shlex
import sys
from pathlib import Path

from aihf.config import (
    REPO,
    ExperimentConfig,
    ModelConfig,
    _read_yaml,
    check_knowledge_cutoff,
    check_modes,
    load_model,
)


def vllm_flags(vllm: dict) -> list[str]:
    """Turn the yaml's `vllm:` section into `vllm serve` flags, in the yaml's order.

        {"tensor_parallel_size": 1}          -> ["--tensor-parallel-size", "1"]
        {"enable_prefix_caching": True}      -> ["--enable-prefix-caching"]
        {"enable_prefix_caching": False}     -> ["--no-enable-prefix-caching"]
        {"structured_outputs_config": {...}} -> ["--structured-outputs-config", '{"backend": ...}']
        {"chat_template": None}              -> []   (left out: the model's own template)
    """
    flags: list[str] = []
    for key, value in vllm.items():
        flag = "--" + key.replace("_", "-")  # tensor_parallel_size -> --tensor-parallel-size
        if value is None:
            continue
        if value is True:
            flags.append(flag)
        elif value is False:
            flags.append("--no-" + flag[2:])
        elif isinstance(value, dict):
            flags += [flag, json.dumps(value)]  # JSON, the format vLLM reads for these settings
        else:
            flags += [flag, str(value)]
    return flags


def load_for_job(path: Path) -> tuple[ModelConfig, ExperimentConfig | None]:
    """A model yaml gives (model, None); an experiment yaml gives (its model, experiment)."""
    raw = _read_yaml(path)
    if "model_profile" not in raw:
        return load_model(path), None
    experiment = ExperimentConfig.model_validate(raw)
    model = load_model(REPO / experiment.model_profile)
    check_knowledge_cutoff(experiment, model)
    check_modes(experiment, model)
    return model, experiment


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("usage: python -m aihf.scripts.model_env <experiment.yaml | model.yaml>", file=sys.stderr)
        return 2
    path = Path(args[0])
    model, experiment = load_for_job(path)
    if "${" in model.path:
        print(f"model path not filled in (is AIHF_LAB set?): {model.path}", file=sys.stderr)
        return 2
    tp = int(model.vllm.get("tensor_parallel_size", 1))
    pp = int(model.vllm.get("pipeline_parallel_size", 1))
    values = {
        "MODEL_CONFIG": str(experiment.model_profile) if experiment else str(path),
        "MODEL_DIR": model.path,
        "SERVED_NAME": model.name,
        "TP": tp, "PP": pp, "GPUS": tp * pp,
    }
    if experiment:
        values["REPEATS"] = experiment.repeats
    for key, value in values.items():
        print(f"{key}={shlex.quote(str(value))}")
    # A bash array: each flag stays one word, even JSON with spaces in it.
    print("VLLM_ARGS=(" + " ".join(shlex.quote(f) for f in vllm_flags(model.vllm)) + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
