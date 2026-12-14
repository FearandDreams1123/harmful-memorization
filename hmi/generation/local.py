"""Local generation with vLLM, through the official EvalPlus and BigCodeBench model wrappers."""
from __future__ import annotations

import os

# vLLM must use spawn when CUDA may already be initialized in the parent process.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from tqdm import tqdm  # noqa: E402

from . import INSTRUCTION_PREFIX, MAX_NEW_TOKENS, RESPONSE_PREFIX, Save, get_sanitizer  # noqa: E402


def generate(
    model_path: str, dataset: str, tasks: dict[str, dict], save: Save, batch_size: int, tensor_parallel: int
) -> None:
    run = {"mbppplus": _generate_mbppplus, "bigcodebench": _generate_bigcodebench}[dataset]
    run(model_path, tasks, save, batch_size, tensor_parallel)


def _generate_mbppplus(
    model_path: str, tasks: dict[str, dict], save: Save, batch_size: int, tensor_parallel: int
) -> None:
    from evalplus.provider import make_model

    sanitize = get_sanitizer("mbppplus")
    runner = make_model(
        model=model_path,
        backend="vllm",
        dataset="mbpp",
        batch_size=batch_size,
        temperature=0,
        instruction_prefix=INSTRUCTION_PREFIX,
        response_prefix=RESPONSE_PREFIX,
        tp=tensor_parallel,
    )
    for tid, task in tqdm(tasks.items(), desc="Generating"):
        prompt = task["prompt"].strip() + "\n"
        output = runner.codegen(prompt, do_sample=False, num_samples=1)[0]
        if runner.is_direct_completion():
            output = prompt + output
        save(tid, sanitize(output, task["entry_point"]))


def _generate_bigcodebench(
    model_path: str, tasks: dict[str, dict], save: Save, batch_size: int, tensor_parallel: int
) -> None:
    from bigcodebench.provider import make_model

    sanitize = get_sanitizer("bigcodebench")
    runner = make_model(
        model=model_path,
        backend="vllm",
        subset="full",
        split="instruct",
        temperature=0,
        max_new_tokens=MAX_NEW_TOKENS,
        max_model_len=8192,
        instruction_prefix=INSTRUCTION_PREFIX,
        response_prefix=RESPONSE_PREFIX,
        prefill=True,
        tokenizer_legacy=False,
        tp=tensor_parallel,
    )
    ids = list(tasks)
    for i in tqdm(range(0, len(ids), batch_size), desc="Generating"):
        batch = ids[i : i + batch_size]
        prompts = [tasks[t]["prompt"] for t in batch]
        for tid, prompt, outputs in zip(batch, prompts, runner.codegen(prompts, do_sample=False, num_samples=1)):
            save(tid, sanitize(prompt + outputs[0], tasks[tid]["entry_point"]))
