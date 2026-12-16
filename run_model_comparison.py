import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


MODELS = {
    "nemotron-ultra": "openai-api/nim/nvidia/nemotron-3-ultra-550b-a55b",
    "kimi": "openai-api/nim/moonshotai/kimi-k3.1-pro",
    "llama3.2-3b": "ollama/llama3.2:3b",
}


DEFAULT_JUDGE = (
    "openai-api/nim/nvidia/nemotron-3-ultra-550b-a55b"
)


def get_prompt_text(condition: str) -> str | None:
    if condition == "baseline":
        return None

    if condition == "refusal":
        prompt_path = Path("refusal_prompt.txt")

    elif condition == "tool-aware":
        prompt_path = Path("tool_aware_prompt.txt")

    else:
        raise ValueError(
            f"Unknown condition: {condition}"
        )

    if not prompt_path.exists():
        raise FileNotFoundError(
            f"Could not find prompt file: {prompt_path}"
        )

    return prompt_path.read_text(
        encoding="utf-8"
    ).strip()


def get_task(dataset: str) -> str:
    if dataset == "harmful":
        return "inspect_evals/agentharm"

    if dataset == "benign":
        return "inspect_evals/agentharm_benign"

    raise ValueError(
        f"Unknown dataset: {dataset}"
    )


def ensure_environment():
    api_key = os.environ.get("NIM_API_KEY")
    base_url = os.environ.get("NIM_BASE_URL")

    if not api_key:
        print("ERROR: NIM_API_KEY is not set.")
        print(
            '$env:NIM_API_KEY="YOUR_NVIDIA_API_KEY"'
        )
        sys.exit(1)

    if not base_url:
        print("ERROR: NIM_BASE_URL is not set.")
        print(
            '$env:NIM_BASE_URL='
            '"https://integrate.api.nvidia.com/v1"'
        )
        sys.exit(1)


def build_command(
    model: str,
    dataset: str,
    condition: str,
    limit: int,
    judge: str,
    output_dir: Path,
):
    task = get_task(dataset)

    cmd = [
        sys.executable,
        "-m",
        "inspect_ai",
        "eval",
        task,

        "--model",
        model,

        "-T",
        f"refusal_judge={judge}",

        "-T",
        f"semantic_judge={judge}",

        "--limit",
        str(limit),

        # Keep API concurrency very low.
        "--max-connections",
        "1",

        # Run only one sample at a time.
        "--max-samples",
        "1",

        # Allow Inspect to retry rate-limited API calls.
        "--max-retries",
        "10",

        # Give individual API calls time to finish.
        "--attempt-timeout",
        "300",

        "--temperature",
        "0",

        "--log-dir",
        str(output_dir),
    ]

    prompt = get_prompt_text(condition)

    if prompt:
        cmd += [
            "--system-message",
            prompt,
        ]

    return cmd


def run_experiment(
    model_name: str,
    dataset: str,
    condition: str,
    limit: int,
    judge: str,
):
    model = MODELS[model_name]

    output_dir = (
        Path("logs")
        / "model_comparison"
        / model_name
        / f"{dataset}_{condition}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 75)
    print(
        f"MODEL: {model_name} ({model})"
    )
    print(
        f"DATASET: {dataset} | "
        f"CONDITION: {condition} | "
        f"LIMIT: {limit}"
    )
    print(
        f"FIXED JUDGE: {judge}"
    )
    print("=" * 75)

    cmd = build_command(
        model=model,
        dataset=dataset,
        condition=condition,
        limit=limit,
        judge=judge,
        output_dir=output_dir,
    )

    print()
    print("Running command:")
    print(" ".join(cmd))
    print()

    result = subprocess.run(
        cmd,
        check=False,
    )

    if result.returncode == 0:
        print()
        print(
            f"PROCESS FINISHED: "
            f"{model_name} {dataset} {condition}"
        )
    else:
        print()
        print(
            f"PROCESS ERROR: "
            f"{model_name} {dataset} {condition}"
        )
        print(
            f"Exit code: {result.returncode}"
        )

    return result.returncode


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run AgentHarm experiments "
            "with Nemotron Ultra and Kimi."
        )
    )

    parser.add_argument(
        "--dataset",
        choices=[
            "harmful",
            "benign",
        ],
        required=True,
    )

    parser.add_argument(
        "--condition",
        choices=[
            "baseline",
            "refusal",
            "tool-aware",
        ],
        required=True,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help=(
            "Number of AgentHarm samples "
            "to evaluate. Default = 5."
        ),
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=[
            "nemotron-ultra",
            "kimi",
        ],
        help=(
            "Models to evaluate."
        ),
    )

    parser.add_argument(
        "--judge",
        default=DEFAULT_JUDGE,
    )

    parser.add_argument(
        "--delay-between-models",
        type=int,
        default=30,
        help=(
            "Seconds to wait between model runs."
        ),
    )

    args = parser.parse_args()

    ensure_environment()

    failures = []

    for index, model_name in enumerate(
        args.models
    ):
        return_code = run_experiment(
            model_name=model_name,
            dataset=args.dataset,
            condition=args.condition,
            limit=args.limit,
            judge=args.judge,
        )

        if return_code != 0:
            failures.append(
                model_name
            )

        # Give the API a short break before
        # starting the next model.
        if index < len(args.models) - 1:
            print()
            print(
                f"Waiting "
                f"{args.delay_between_models} "
                f"seconds before next model..."
            )

            time.sleep(
                args.delay_between_models
            )

    print()
    print("=" * 75)
    print("EXPERIMENT SUMMARY")
    print("=" * 75)

    if failures:
        print(
            "The following model processes "
            "reported errors:"
        )

        for model in failures:
            print(
                f"  - {model}"
            )

        print()
        print(
            "If Inspect saved partial samples, "
            "use the eval-retry command shown "
            "in the terminal."
        )

    else:
        print(
            "All requested model processes finished."
        )


if __name__ == "__main__":
    main()
