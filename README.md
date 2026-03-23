# local-llm

Local LLM experimentation: model ensembles, benchmarking, and evaluation.

## Projects

- **[moa/](moa/)** — Mixture-of-Agents ensemble that runs multiple local models simultaneously and aggregates responses via voting, debate, or an OpenAI-compatible server endpoint.
- **[benchmarks/](benchmarks/)** — Benchmark suite comparing local models against Claude using lm-evaluation-harness, with speed benchmarks and Pareto frontier plotting.

## Results

Quality vs speed across 5 benchmarks (GSM8K, HumanEval, IFEval, DROP, Math500) — 100 samples each:

![Quality vs Speed — Pareto Frontier](docs/pareto.png)

![Per-task breakdown](docs/pareto_per_task.png)
