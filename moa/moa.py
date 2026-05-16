"""Mixture-of-Agents: query multiple local models and aggregate responses.

Supports two memory modes:
- parallel (default): all models loaded simultaneously, fast but uses ~86 GB
- sequential (--sequential): one model at a time on port 8010, uses ~40 GB max
"""

import argparse
import asyncio
import os
import subprocess
import time
import urllib.request

from openai import AsyncOpenAI

# Parallel mode: each model on its own port (all loaded simultaneously)
MODELS = [
    {
        'name': 'qwen3-coder-8bit',
        'base_url': 'http://localhost:8001/v1',
        'model': 'mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit',
    },
    {
        'name': 'devstral-small-2',
        'base_url': 'http://localhost:8002/v1',
        'model': 'mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit',
    },
    {
        'name': 'llama-3.3-70b',
        'base_url': 'http://localhost:8003/v1',
        'model': 'mlx-community/Llama-3.3-70B-Instruct-4bit',
    },
]

# Sequential mode: shared port, one model at a time
SEQ_PORT = 8010
SEQ_BASE_URL = f'http://localhost:{SEQ_PORT}/v1'

# Set True at runtime via --sequential flag
SEQUENTIAL = False

# Track the sequential server process
_seq_proc: subprocess.Popen | None = None


def _start_model_server(model_id: str) -> subprocess.Popen:
    """Start an mlx-lm server for a single model on SEQ_PORT."""
    global _seq_proc
    _stop_model_server()

    env = {**os.environ, 'HF_HUB_ENABLE_HF_TRANSFER': '1'}
    _seq_proc = subprocess.Popen(
        ['uv', 'run', 'mlx_lm.server', '--model', model_id, '--port', str(SEQ_PORT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )

    # Wait for server to be ready
    for _ in range(120):  # up to 2 minutes for large models
        try:
            urllib.request.urlopen(f'{SEQ_BASE_URL}/models', timeout=1)
            return _seq_proc
        except Exception:
            time.sleep(1)

    raise TimeoutError(f'Server for {model_id} did not start within 120s')


def _stop_model_server():
    """Stop the current sequential server if running."""
    global _seq_proc
    if _seq_proc is not None:
        _seq_proc.terminate()
        try:
            _seq_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _seq_proc.kill()
        _seq_proc = None


async def query_model(
    model_cfg: dict,
    prompt: str,
    system: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> str:
    """Query a single model and return its response."""
    client = AsyncOpenAI(base_url=model_cfg['base_url'], api_key='unused')
    messages = []
    if system:
        messages.append({'role': 'system', 'content': system})
    messages.append({'role': 'user', 'content': prompt})

    resp = await client.chat.completions.create(
        model=model_cfg['model'],
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ''


async def gather_responses(prompt: str, system: str | None = None) -> dict[str, str]:
    """Query all models and collect responses. Sequential or parallel depending on mode."""
    if SEQUENTIAL:
        return await _gather_sequential(prompt, system)

    tasks = {
        m['name']: asyncio.create_task(query_model(m, prompt, system)) for m in MODELS
    }
    results = {}
    for name, task in tasks.items():
        try:
            results[name] = await task
        except Exception as e:
            results[name] = f'[ERROR] {e}'
    return results


async def _gather_sequential(prompt: str, system: str | None = None) -> dict[str, str]:
    """Query models one at a time, starting/stopping servers between each."""
    results = {}
    for m in MODELS:
        print(f'  Loading {m["name"]}...')
        _start_model_server(m['model'])
        seq_cfg = {**m, 'base_url': SEQ_BASE_URL}
        try:
            results[m['name']] = await query_model(seq_cfg, prompt, system)
        except Exception as e:
            results[m['name']] = f'[ERROR] {e}'
        _stop_model_server()
    return results


async def debate_core(
    prompt: str, rounds: int = 2, temperature: float = 0.7, max_tokens: int = 4096
) -> str:
    """Run debate pipeline and return the aggregated answer (no printing)."""
    responses = await gather_responses(prompt)

    for _ in range(rounds):
        refine_prompt = f'Original question: {prompt}\n\n'
        refine_prompt += 'Other models gave these responses:\n\n'
        for name, resp in responses.items():
            refine_prompt += f'### {name}\n{resp}\n\n'
        refine_prompt += (
            'Consider the other responses. If they have better ideas, incorporate them. '
            'If they have errors, point them out. Give your improved response.'
        )
        responses = await gather_responses(refine_prompt)

    # Final aggregation — use first model (strongest)
    aggregator = MODELS[0]
    agg_prompt = f'Original question: {prompt}\n\n'
    agg_prompt += 'Three AI models debated this question over multiple rounds. Here are their final responses:\n\n'
    for name, resp in responses.items():
        agg_prompt += f'### {name}\n{resp}\n\n'
    agg_prompt += (
        'Synthesize the best elements from all responses into a single, definitive answer. '
        'Use the strongest reasoning and most accurate information from each. '
        'Do not mention the other models or the debate process — just give the best possible answer.'
    )

    if SEQUENTIAL:
        _start_model_server(aggregator['model'])
        agg_cfg = {**aggregator, 'base_url': SEQ_BASE_URL}
        result = await query_model(
            agg_cfg, agg_prompt, temperature=temperature, max_tokens=max_tokens
        )
        _stop_model_server()
        return result

    return await query_model(
        aggregator, agg_prompt, temperature=temperature, max_tokens=max_tokens
    )


async def vote(prompt: str) -> None:
    """All models answer, then the first model picks the best."""
    print(f'Prompt: {prompt}\n')
    print('Querying all models...')
    responses = await gather_responses(prompt)

    for name, resp in responses.items():
        print(f'\n{"=" * 60}')
        print(f'[{name}]')
        print(f'{"=" * 60}')
        print(resp)

    # Use first available model as judge
    judge = MODELS[0]
    judge_prompt = 'You are a judge. Below are responses from different AI models to the same prompt. '
    judge_prompt += 'Pick the best response and explain why in 2-3 sentences. '
    judge_prompt += (
        "Then output the best response verbatim under a '## Best Response' header.\n\n"
    )
    judge_prompt += f'Original prompt: {prompt}\n\n'
    for name, resp in responses.items():
        judge_prompt += f'### {name}\n{resp}\n\n'

    print(f'\n{"=" * 60}')
    print('[JUDGE VERDICT]')
    print(f'{"=" * 60}')
    verdict = await query_model(judge, judge_prompt)
    print(verdict)


async def debate(prompt: str, rounds: int = 2) -> str:
    """Models answer, see each other's responses, then refine. Returns aggregated answer."""
    print(f'Prompt: {prompt}\n')

    responses = await gather_responses(prompt)

    for round_num in range(1, rounds + 1):
        print(f'\n{"#" * 60}')
        print(f'ROUND {round_num}')
        print(f'{"#" * 60}')

        for name, resp in responses.items():
            print(f'\n[{name}]')
            print(resp[:500] + ('...' if len(resp) > 500 else ''))

        refine_prompt = f'Original question: {prompt}\n\n'
        refine_prompt += 'Other models gave these responses:\n\n'
        for name, resp in responses.items():
            refine_prompt += f'### {name}\n{resp}\n\n'
        refine_prompt += (
            'Consider the other responses. If they have better ideas, incorporate them. '
            'If they have errors, point them out. Give your improved response.'
        )

        responses = await gather_responses(refine_prompt)

    # Final aggregation
    print(f'\n{"#" * 60}')
    print('AGGREGATING')
    print(f'{"#" * 60}')

    aggregator = MODELS[0]
    agg_prompt = f'Original question: {prompt}\n\n'
    agg_prompt += 'Three AI models debated this question over multiple rounds. Here are their final responses:\n\n'
    for name, resp in responses.items():
        agg_prompt += f'### {name}\n{resp}\n\n'
    agg_prompt += (
        'Synthesize the best elements from all responses into a single, definitive answer. '
        'Use the strongest reasoning and most accurate information from each. '
        'Do not mention the other models or the debate process — just give the best possible answer.'
    )

    if SEQUENTIAL:
        _start_model_server(aggregator['model'])
        agg_cfg = {**aggregator, 'base_url': SEQ_BASE_URL}
        final = await query_model(agg_cfg, agg_prompt)
        _stop_model_server()
    else:
        final = await query_model(aggregator, agg_prompt)

    print(f'\n{"=" * 60}')
    print('[AGGREGATED ANSWER]')
    print(f'{"=" * 60}')
    print(final)

    return final


async def simple(prompt: str) -> None:
    """Query all models and display responses side by side."""
    print(f'Prompt: {prompt}\n')
    responses = await gather_responses(prompt)
    for name, resp in responses.items():
        print(f'\n{"=" * 60}')
        print(f'[{name}]')
        print(f'{"=" * 60}')
        print(resp)


def main():
    global SEQUENTIAL

    parser = argparse.ArgumentParser(description='Mixture-of-Agents harness')
    parser.add_argument(
        'mode', choices=['vote', 'debate', 'simple'], help='Aggregation mode'
    )
    parser.add_argument('prompt', help='The prompt to send')
    parser.add_argument(
        '--rounds', type=int, default=2, help='Debate rounds (default: 2)'
    )
    parser.add_argument(
        '--sequential',
        action='store_true',
        help='Load one model at a time to save memory (~40 GB max vs ~86 GB)',
    )
    args = parser.parse_args()

    SEQUENTIAL = args.sequential
    if SEQUENTIAL:
        print('[sequential mode] Models will load one at a time\n')

    try:
        if args.mode == 'vote':
            asyncio.run(vote(args.prompt))
        elif args.mode == 'debate':
            asyncio.run(debate(args.prompt, args.rounds))
        else:
            asyncio.run(simple(args.prompt))
    finally:
        _stop_model_server()


if __name__ == '__main__':
    main()
