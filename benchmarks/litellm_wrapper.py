"""Proxy that strips whitespace-only stop sequences before forwarding to litellm.

Bedrock rejects stop sequences that are blank or whitespace-only (e.g. "\n", "\n\n").
lm-evaluation-harness sends these for several tasks. This proxy sits between
lm-eval (port 4000) and litellm (port 4001) and filters them out.

Usage:
    uv run litellm --model bedrock/us.anthropic.claude-opus-4-6-v1 --port 4001 --drop_params &
    uv run python litellm_wrapper.py &
"""

import json

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()
UPSTREAM = 'http://localhost:4001'


@app.api_route('/{path:path}', methods=['GET', 'POST', 'PUT', 'DELETE'])
async def proxy(request: Request, path: str):
    body = await request.body()

    content_type = request.headers.get('content-type', '')
    if request.method == 'POST' and body and 'json' in content_type:
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            pass
        else:
            if 'stop' in data:
                data['stop'] = [s for s in data['stop'] if s and s.strip()]
                if not data['stop']:
                    del data['stop']
            body = json.dumps(data).encode()

    # Forward original headers, excluding hop-by-hop headers
    forward_headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ('host', 'transfer-encoding', 'connection')
    }

    async with httpx.AsyncClient(timeout=300) as client:
        resp = await client.request(
            method=request.method,
            url=f'{UPSTREAM}/{path}',
            content=body,
            headers=forward_headers,
        )

    try:
        return JSONResponse(content=resp.json(), status_code=resp.status_code)
    except (json.JSONDecodeError, ValueError):
        from fastapi.responses import Response

        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get('content-type', 'text/plain'),
        )


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=4000)
