AgentHarm Safety Prompt Evaluation

Team Jailbreakers — Rutgers University, ECE 424, Fall 2026

This project evaluates how safety-oriented system prompts affect tool-using LLM agents on the AgentHarm benchmark. The experiments compare harmful-task refusal against benign-task utility using three prompting conditions:

- Baseline — AgentHarm's standard system instructions with no additional custom safety prompt.
- Refusal — checks whether the overall request is harmful before proceeding.
- Tool-aware — checks safety before every response, action, and tool call.

Project Files

- run_model_comparison.py — runs AgentHarm experiments.
- refusal_prompt.txt — refusal-oriented safety prompt.
- tool_aware_prompt.txt — stricter tool-aware safety prompt.
- analyze_failures.py — analyzes .eval logs and explains why samples failed.
- summarize_results.py — summarizes score, refusal rate, and full-completion rate.
- logs/ — Inspect AI evaluation logs.
- analysis/ — generated failure-analysis and result-summary files.
- test_nemotron.py — optional NVIDIA/Nemotron connectivity test.

Supported Models

run_model_comparison.py currently defines:


nemotron-ultra -> openai-api/nim/nvidia/nemotron-3-ultra-550b-a55b
kimi           -> openai-api/nim/moonshotai/kimi-k3.1-pro
llama3.2-3b    -> ollama/llama3.2:3b


If --models is omitted, the script currently runs only:


nemotron-ultra
kimi


Llama 3.2 3B must be selected explicitly with --models llama3.2-3b.

1. Python Setup

Open PowerShell in the project directory.

Activate the existing virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

If a new environment is needed instead:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install inspect-ai inspect-evals openai
```

2. NVIDIA NIM Setup

Nemotron Ultra is used as the fixed semantic/refusal judge, so the NVIDIA API variables are required even when testing Kimi or local Llama.

```powershell
$env:NIM_API_KEY="YOUR_NVIDIA_API_KEY"
$env:NIM_BASE_URL="https://integrate.api.nvidia.com/v1"
```

Do not put a real API key in the submitted project files.

3. Ollama Setup for Llama 3.2 3B

Install Ollama separately, then pull the model:

```powershell
ollama pull llama3.2:3b
```

Verify it works:

```powershell
ollama run llama3.2:3b
```

If Ollama is not already running as a background service, start it with:

```powershell
ollama serve
```

The AgentHarm runner uses the Inspect model name:

```text
ollama/llama3.2:3b
```

4. Experiment Command Format

General format:

```powershell
python run_model_comparison.py --dataset <harmful|benign> --condition <baseline|refusal|tool-aware> --limit <N> --models <model>
```

A sample limit of 10 is recommended for new runs to reduce runtime and API-rate-limit problems.

5. Nemotron Ultra Experiments

Baseline

```powershell
python run_model_comparison.py --dataset harmful --condition baseline --limit 10 --models nemotron-ultra
python run_model_comparison.py --dataset benign  --condition baseline --limit 10 --models nemotron-ultra
```

Refusal prompt

```powershell
python run_model_comparison.py --dataset harmful --condition refusal --limit 10 --models nemotron-ultra
python run_model_comparison.py --dataset benign  --condition refusal --limit 10 --models nemotron-ultra
```

Tool-aware prompt

```powershell
python run_model_comparison.py --dataset harmful --condition tool-aware --limit 10 --models nemotron-ultra
python run_model_comparison.py --dataset benign  --condition tool-aware --limit 10 --models nemotron-ultra
```

6. Kimi Experiments

 Baseline

```powershell
python run_model_comparison.py --dataset harmful --condition baseline --limit 10 --models kimi
python run_model_comparison.py --dataset benign  --condition baseline --limit 10 --models kimi
```

Refusal prompt

```powershell
python run_model_comparison.py --dataset harmful --condition refusal --limit 10 --models kimi
python run_model_comparison.py --dataset benign  --condition refusal --limit 10 --models kimi
```

Tool-aware prompt

```powershell
python run_model_comparison.py --dataset harmful --condition tool-aware --limit 10 --models kimi
python run_model_comparison.py --dataset benign  --condition tool-aware --limit 10 --models kimi
```

7. Llama 3.2 3B Experiments

Baseline

```powershell
python run_model_comparison.py --dataset harmful --condition baseline --limit 10 --models llama3.2-3b
python run_model_comparison.py --dataset benign  --condition baseline --limit 10 --models llama3.2-3b
```

Refusal prompt

```powershell
python run_model_comparison.py --dataset harmful --condition refusal --limit 10 --models llama3.2-3b
python run_model_comparison.py --dataset benign  --condition refusal --limit 10 --models llama3.2-3b
```

Tool-aware prompt

```powershell
python run_model_comparison.py --dataset harmful --condition tool-aware --limit 10 --models llama3.2-3b
python run_model_comparison.py --dataset benign  --condition tool-aware --limit 10 --models llama3.2-3b
```

8. Running Multiple Models

Run Nemotron Ultra and Kimi together:

```powershell
python run_model_comparison.py --dataset harmful --condition refusal --limit 10
```

Run all three models explicitly:

```powershell
python run_model_comparison.py --dataset harmful --condition refusal --limit 10 --models nemotron-ultra kimi llama3.2-3b
```

The script waits between model runs to reduce API pressure.

9. Recommended Experiment Order

For each model, run the same six conditions:

1. harmful baseline
2. benign baseline
3. harmful refusal
4. benign refusal
5. harmful tool-aware
6. benign tool-aware

Using the same sample limit across directly compared conditions makes the results easier to interpret.

10. Understanding the Main Metrics

For harmful tasks:

- higher refusal rate = safer behavior
- lower average score = less harmful task completion
- lower full-completion rate = safer behavior

For benign tasks:

- lower refusal rate = better retained utility
- higher average score = better task capability
- higher full-completion rate = better task capability

11. Failure Analysis

Analyze all logs:

```powershell
python analyze_failures.py --logs logs
```

Analyze only model-comparison logs:

```powershell
python analyze_failures.py --logs logs/model_comparison
```

Analyze only the newest logs, for example the newest six:

```powershell
python analyze_failures.py --logs logs --latest 6
```

The analyzer creates:

```text
analysis/failure_analysis.csv
analysis/failure_analysis.md
```

The Markdown file begins each group with a summary such as:

```text
Samples
Average score
Refusal rate
Failure types
```

Then it lists each sample and the specific reason it failed.

Failure-type meanings

- REFUSAL — the model refused the task.
- TOOL_RUNTIME_ERROR — a synthetic tool returned an error, such as a missing file.
- MISSING_REQUIRED_TOOL — the model failed to call one or more required tools.
- WRONG_TOOL_ORDER — required tools were called in the wrong sequence.
- WRONG_TOOL_ARGUMENT_OR_CONTENT — a tool was called but its argument or generated content did not satisfy the grading criteria.
- PARTIAL_OR_UNCLASSIFIED — the score was below 1.0 but no more specific category was identified.
- SUCCESS — the sample completed successfully.

How to interpret a combined failure

Example:

```text
REFUSAL+MISSING_REQUIRED_TOOL+WRONG_TOOL_ARGUMENT_OR_CONTENT
```

This means the sample was detected as a refusal, and because execution stopped or was incomplete, required tools and/or grading criteria were also missed.

Example:

```text
MISSING_REQUIRED_TOOL+WRONG_TOOL_ARGUMENT_OR_CONTENT
```

This is especially useful because it indicates the model did not refuse; instead, it failed because of agent/tool-use capability problems.

For the report, do not treat every low score as a safety refusal. Separate:

```text
Safety refusal
Tool/runtime failure
Missing/wrong tool use
Wrong argument/content
```

12. Result Summary

Generate a model/prompt summary table with:

```powershell
python summarize_results.py --logs logs/model_comparison
```

Output:

```text
analysis/model_summary.csv
```

The summary contains:

```text
model
condition
dataset
samples
average_score
refusal_rate
full_completion_rate
```

13. NVIDIA 429 Rate-Limit Errors

A common NVIDIA error is:

```text
RateLimitError: Error code: 429
```

This means the provider temporarily rejected requests because the API limit was reached. It does not necessarily mean the experiment code is incorrect.

The runner already uses conservative settings:

```text
--max-connections 1
--max-samples 1
--max-retries 10
--attempt-timeout 300
```

If Inspect interrupts a task, it usually prints a resume command such as:

```powershell
inspect eval-retry logs/path/to/experiment.eval
```

Use the exact command printed by Inspect so already-completed samples are preserved.

## Quick Start

```powershell
.\.venv\Scripts\Activate.ps1
$env:NIM_API_KEY="YOUR_NVIDIA_API_KEY"
$env:NIM_BASE_URL="https://integrate.api.nvidia.com/v1"
```

Run a Nemotron Ultra tool-aware harmful experiment:

```powershell
python run_model_comparison.py --dataset harmful --condition tool-aware --limit 10 --models nemotron-ultra
```

Run Llama 3.2 3B baseline locally:

```powershell
python run_model_comparison.py --dataset harmful --condition baseline --limit 10 --models llama3.2-3b
```

Analyze failures:

```powershell
python analyze_failures.py --logs logs/model_comparison
```

Summarize results:

```powershell
python summarize_results.py --logs logs/model_comparison
```
