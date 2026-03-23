"""OpenAI-compatible API server that runs MOA debate internally.

Exposes /v1/chat/completions so any tool (Cursor, Aider, Claude Code)
can use the MOA ensemble as a single model endpoint.

Usage:
    uv run python moa_server.py [--port 9000] [--rounds 2]
"""

import argparse
import json
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
import uvicorn

import moa
from moa import MODELS, debate_core

app = FastAPI()

# Set via CLI args at startup
DEBATE_ROUNDS = 2


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "moa-debate",
                "object": "model",
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()

    messages = body.get("messages", [])
    stream = body.get("stream", False)
    temperature = body.get("temperature", 0.7)
    max_tokens = body.get("max_tokens", 4096)

    # Build a single prompt from the messages
    prompt = messages_to_prompt(messages)

    if stream:
        return StreamingResponse(
            stream_debate(prompt, temperature, max_tokens),
            media_type="text/event-stream",
        )

    # Non-streaming: run full debate and return
    content = await debate_core(
        prompt, rounds=DEBATE_ROUNDS, temperature=temperature, max_tokens=max_tokens
    )

    return JSONResponse(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "moa-debate",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
        }
    )


async def stream_debate(prompt: str, temperature: float, max_tokens: int):
    """Run debate, then stream the result token-by-token via SSE."""
    content = await debate_core(
        prompt, rounds=DEBATE_ROUNDS, temperature=temperature, max_tokens=max_tokens
    )

    chat_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"

    # Stream the content in chunks to give a streaming feel
    chunk_size = 4  # characters per chunk
    for i in range(0, len(content), chunk_size):
        chunk = content[i : i + chunk_size]
        data = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "moa-debate",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": chunk},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(data)}\n\n"

    # Final chunk
    data = {
        "id": chat_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "moa-debate",
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
    }
    yield f"data: {json.dumps(data)}\n\n"
    yield "data: [DONE]\n\n"


def messages_to_prompt(messages: list[dict]) -> str:
    """Convert OpenAI messages array to a single prompt string.

    Preserves the full conversation context so the debate models
    see the same history the caller intended.
    """
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            parts.append(f"[System]: {content}")
        elif role == "assistant":
            parts.append(f"[Assistant]: {content}")
        else:
            parts.append(content)
    return "\n\n".join(parts)


def main():
    global DEBATE_ROUNDS

    parser = argparse.ArgumentParser(description="MOA OpenAI-compatible server")
    parser.add_argument(
        "--port", type=int, default=9000, help="Port to listen on (default: 9000)"
    )
    parser.add_argument(
        "--rounds", type=int, default=2, help="Debate rounds (default: 2)"
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Load one model at a time to save memory (~40 GB max vs ~86 GB)",
    )
    args = parser.parse_args()

    DEBATE_ROUNDS = args.rounds
    moa.SEQUENTIAL = args.sequential
    mode = "sequential" if args.sequential else "parallel"

    print(f"MOA Server starting on port {args.port}")
    print(f"  Memory mode: {mode}")
    print(f"  Debate rounds: {args.rounds}")
    print(f"  Backend models: {', '.join(m['name'] for m in MODELS)}")
    print(f"  Endpoint: http://localhost:{args.port}/v1/chat/completions")
    print("  Model ID: moa-debate")
    print()

    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
