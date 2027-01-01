# SCoRe — Self-Correcting Language Models

**Independent research prototype** inspired by [Training Language Models to Self-Correct via Reinforcement Learning](https://arxiv.org/abs/2409.12917) (ICLR 2025).

This project explores two-attempt reasoning: generate an answer, ask the model to revise it, and measure both successful corrections and regressions. The repository contains LLaMA-based training and inference scaffolding, task-specific rewards, checkpointing, and an evaluation harness. It is an independent implementation, not an official or validated replication of the paper.

## Quickstart: paired-attempt evaluation (no GPU or model downloads)

```bash
git clone https://github.com/sanowl/Self-Correcting-LLM--Reinforcement-Learning-.git
cd Self-Correcting-LLM--Reinforcement-Learning-
python scripts/score_attempts.py --demo
python -m unittest tests.test_score_attempts
```

The demo uses four **synthetic labelled pairs**, one for each possible transition. Python's standard library is sufficient. This is a metric-calculation smoke test, not an inference run or training benchmark.

| Metric | Synthetic fixture |
| --- | ---: |
| Examples | 4 |
| First-attempt accuracy | 50% |
| Second-attempt accuracy | 50% |
| Accuracy change | 0 percentage points |
| Incorrect → correct | 1 |
| Correct → incorrect | 1 |
| Correction rate among initially incorrect | 50% |
| Regression rate among initially correct | 50% |

The metric CLI also accepts independently judged pairs in a JSON file:

```json
[
  {"first_correct": false, "second_correct": true},
  {"first_correct": true, "second_correct": false}
]
```

```bash
python scripts/score_attempts.py --input labelled_attempts.json
```

The evaluator rejects missing or non-boolean labels and returns `null` when a conditional rate has no valid denominator. A high correction rate is not sufficient on its own: report regressions and first/second accuracy on the same held-out examples.

## Model workflow

- **Stage I:** scaffold for first-attempt reward and a frozen-reference KL penalty.
- **Stage II:** generate a second attempt and compute the change in task reward.
- **Math:** symbolic-equivalence reward with optional text metrics.
- **Code:** execution-based reward and complexity tracking.
- **Evaluation:** first/second-attempt accuracy, corrections, regressions and reward history.

Model-facing experiments require a separate environment (Python, PyTorch, Transformers, SymPy, and the other dependencies in `requirements.txt`), compatible LLaMA model weights/tokenizer, and independent train/evaluation datasets. The prototype's historical entry point is:

```bash
python main.py --task MATH --model_variant /path/to/compatible-llama-checkpoint \
  --data_path ./data --output_dir ./outputs
```

For math, `main.py` expects `data/math_train.json` and `data/math_test.json` (arrays of `question` and `answer` fields). The checked-in root `math_train.json` contains ten illustrative question/answer pairs in natural language, not a full benchmark or a train/test split. The current symbolic validator expects expression-only answers, not explanatory prose.

For code, the runner expects `data/mbpp_train.json` and `data/HumanEval.jsonl`. These datasets are not bundled. See the actual options in [main.py](main.py), [the config](src/score_model/config.py), and [the preprocessing script](scripts/preprocess_data.py).

## Validation status

- The standalone paired-metric demo and its three unit tests passed with Python 3.12.16.
- The numerical results above are synthetic demonstrations of the evaluator, not measured model performance.
- Preprocessing smoke checks using SymPy 1.14.0 accepted a trusted expression-answer fixture and rejected a missing-answer fixture. The ten bundled natural-language answers do not pass the existing expression-only validator.
- Full model training, generation and the existing model-dependent test suite were not run in the validation environment; model weights and ML dependencies were unavailable.
- A key limitation in the existing trainer is that sampled rewards are re-created as detached tensors. The reward term therefore does not supply policy gradients; the KL term can still carry gradients. A corrected policy-gradient objective and held-out benchmark are required before making claims about RL improvement.
- **Safety:** the experimental code-reward function executes generated Python in the same process; its thread timeout is not a security sandbox. The symbolic parser also must not receive untrusted input. Do not run untrusted code or expressions through these experimental reward functions.

## Repository map

| Path | Purpose |
| --- | --- |
| [scripts/score_attempts.py](scripts/score_attempts.py) | Standalone paired correctness metrics |
| [tests/test_score_attempts.py](tests/test_score_attempts.py) | Dependency-free metric tests |
| [main.py](main.py) | Model training entry point |
| [src/score_model/](src/score_model/) | Model, trainer, dataset, config and logging |
| [scripts/preprocess_data.py](scripts/preprocess_data.py) | Sample validation |
| [scripts/inference.py](scripts/inference.py) | Two-attempt inference scaffold |
| [mynotes.md](mynotes.md) | Technical design notes |

The next empirical milestone is a baseline-versus-trained comparison on a held-out, independently scored set, with the model/config revision, seed, accuracy delta, correction and regression rates, and token budget reported together.
