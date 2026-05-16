import re

import evaluate as hf_evaluate

compute_ = hf_evaluate.load('code_eval')


def pass_at_k(references: list[str], predictions: list[list[str]], k: list[int] = None):
    assert k is not None
    if isinstance(k, int):
        k = [k]
    res = compute_.compute(
        references=references,
        predictions=predictions,
        k=k,
    )
    return res[0][f'pass@{k[0]}']


def _extract_code_body(response: str) -> str:
    """Extract the function body from a model response.

    Handles both:
    1. Raw code (model directly outputs function body)
    2. Markdown code blocks (model wraps code in ```python ... ```)
    """
    # Try to find code inside a markdown code block
    # Match ```python or ``` followed by code, then closing ```
    match = re.search(r'```(?:python)?\s*\n(.*?)```', response, re.DOTALL)
    if match:
        code = match.group(1)
        # The code block may contain the full function — extract just the body
        # by finding lines after the function signature
        lines = code.split('\n')
        body_lines = []
        found_def = False
        for line in lines:
            if not found_def:
                if line.strip().startswith('def '):
                    found_def = True
                continue
            # Stop at the next top-level def/class/if (not indented)
            if (
                line
                and not line[0].isspace()
                and line.strip()
                and not line.strip().startswith('#')
            ):
                if any(
                    line.strip().startswith(kw)
                    for kw in ('def ', 'class ', 'if ', 'print(')
                ):
                    break
            body_lines.append(line)
        if found_def and body_lines:
            return '\n'.join(body_lines)
        # If no def found, return the whole code block content
        return code

    # No code block — treat as raw code continuation (original behavior)
    return response


def build_predictions_instruct(
    resps: list[list[str]], docs: list[dict]
) -> list[list[str]]:
    return [
        [doc['prompt'] + _extract_code_body(r) for r in resp]
        for resp, doc in zip(resps, docs)
    ]
