# Mixture-of-Agents (MoA)

Run multiple local LLMs simultaneously and aggregate their responses via voting, debate, or side-by-side comparison.

Uses [mlx-lm](https://github.com/ml-explore/mlx-lm) on Apple Silicon with OpenAI-compatible API servers.

## Models

| Model | Params | Size | Port |
| --- | --- | --- | --- |
| Qwen3-Coder 30B (8-bit) | 30B MoE | ~32 GB | 8001 |
| Devstral-Small-2 (4-bit) | 24B | ~14 GB | 8002 |
| Llama 3.3 70B (4-bit) | 70B | ~40 GB | 8003 |

Total: ~86 GB — fits on 128 GB Apple Silicon. Three different model families (Qwen, Mistral, Meta) for maximum diversity in MOA debate.

Optionally swap Llama for Qwen3-Coder 30B 4-bit (~19 GB) on port 8003 for faster inference — see `serve.sh`.

## Setup

```bash
# Models download automatically on first use.
# Start all three servers:
./serve.sh start

# Check status:
./serve.sh status

# Stop all:
./serve.sh stop
```

## Usage

Three modes, with an optional `--sequential` flag for memory-constrained setups:

```bash
# Simple — query all models, show responses side by side
uv run python moa.py simple "Write a Python function to find the longest palindrome in a string"

# Vote — all models answer, then one judges which response is best
uv run python moa.py vote "Implement a thread-safe LRU cache in Python"

# Debate — models see each other's answers and refine over multiple rounds
uv run python moa.py debate "Design a rate limiter for an API" --rounds 3
```

### Sequential mode

By default, all three models must be running simultaneously (~86 GB). If memory is tight (e.g., Llama 70B pushes total past comfortable limits), use `--sequential` to load one model at a time on a shared port:

```bash
# No need to start serve.sh — sequential mode manages servers itself
uv run python moa.py debate "Design a rate limiter" --sequential
uv run python moa.py vote "Implement an LRU cache" --sequential
```

Sequential mode uses ~40 GB max (largest single model) instead of ~86 GB. It's slower since models load/unload between queries, but avoids swap thrashing.

## How it works

### Vote

All three models answer the prompt in parallel. Then one model (Qwen3-Coder 8-bit) acts as judge — it sees all responses, picks the best, explains why, and outputs it verbatim.

```mermaid
flowchart TD
    P[User Prompt] --> Q1[Qwen3-Coder 8-bit]
    P --> D[Devstral-Small-2]
    P --> L[Llama 3.3 70B]

    Q1 --> R1[Response A]
    D --> R2[Response B]
    L --> R3[Response C]

    R1 --> J[Judge: Qwen3-Coder 8-bit]
    R2 --> J
    R3 --> J

    J --> V[Best Response + Reasoning]
```

This is useful when you want a single best answer and trust that the judge can distinguish quality. The judge sees the original prompt plus all three responses, so it can compare approaches, catch errors, and pick the most complete answer. Since three models independently attempted the problem, you get broader coverage than asking one model alone.

### Debate

Models answer in parallel, then go through multiple refinement rounds. In each round, every model sees all responses from the previous round and produces an improved answer. After the final round, the strongest model (Qwen3-Coder 8-bit) aggregates the best elements into a single definitive answer.

```mermaid
flowchart TD
    P[User Prompt] --> R0[Round 0: All models answer in parallel]

    R0 --> A0[Qwen3 8-bit response]
    R0 --> B0[Devstral response]
    R0 --> C0[Llama 70B response]

    subgraph round1 [Round 1: Refine]
        A0 & B0 & C0 --> ALL1[All responses shared]
        ALL1 --> A1[Qwen3 8-bit refines]
        ALL1 --> B1[Devstral refines]
        ALL1 --> C1[Llama 70B refines]
    end

    subgraph round2 [Round 2: Refine]
        A1 & B1 & C1 --> ALL2[All responses shared]
        ALL2 --> A2[Qwen3 8-bit refines]
        ALL2 --> B2[Devstral refines]
        ALL2 --> C2[Llama 70B refines]
    end

    A2 & B2 & C2 --> AGG[Aggregator: Qwen3 8-bit]
    AGG --> F[Single Best Answer]
```

Each refinement prompt tells the model: "Here's what the others said — incorporate better ideas, point out errors, and give your improved response." This creates a convergence effect where models correct each other's mistakes and combine the strongest elements from each response. Two rounds is the default; more rounds give diminishing returns but can help on complex problems.

### Simple

Fan-out the prompt to all three models in parallel and display responses side by side. No aggregation — useful for quick comparisons or when you want to see how each model approaches a problem differently.

## MOA Server

An OpenAI-compatible server that runs the full debate pipeline behind a single `/v1/chat/completions` endpoint. Any tool that speaks the OpenAI API can use the MOA ensemble as if it were one model.

```bash
# Parallel mode (requires the 3 MLX servers to be running via serve.sh)
uv run python moa_server.py              # default: port 9000, 2 rounds
uv run python moa_server.py --port 9000 --rounds 3

# Sequential mode (no serve.sh needed, manages servers automatically)
uv run python moa_server.py --sequential
```

Then point any client at it:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:9000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="moa-debate",
    messages=[{"role": "user", "content": "Design a rate limiter for an API"}],
)
print(resp.choices[0].message.content)
```

Works with Cursor, Aider, Claude Code, lm-eval, and any OpenAI-compatible tool. Supports both streaming and non-streaming requests.

## Direct API Access

Each individual model is also an OpenAI-compatible server:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8001/v1", api_key="unused")
resp = client.chat.completions.create(
    model="mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit",
    messages=[{"role": "user", "content": "hello"}],
)
```
