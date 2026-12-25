"""Cache only the pinned model files used by the macOS Jev edition."""

import argparse
import asyncio
from pathlib import Path

from huggingface_hub import hf_hub_download

from skydive_agent.audio.asr import QWEN_REPO, QWEN_REVISION, LocalQwenASR
from skydive_agent.audio.vad import make_vad
from skydive_agent.config import ASRConfig


def prepare_onejev(runtime: Path) -> None:
    for repo, revision, files in (
        ("mradermacher/OneJev1.6-0.8B-GGUF", "6d88aee6cb19c7999924063be57ded2e27d022e0",
         ("OneJev1.6-0.8B.Q8_0.gguf", "OneJev1.6-0.8B.mmproj-f16.gguf")),
        ("OmniJev/OneJev1.6-0.8B", "8125a8bede3b1ef65e179a14cf0d44c2bc5d2df4",
         ("tokenizer.json", "tokenizer_config.json", "config.json", "decision_config.json",
          "generation_config.json", "processor_config.json", "chat_template.jinja")),
    ):
        print(f"OneJev: {repo}", flush=True)
        for name in files:
            hf_hub_download(repo, name, revision=revision, local_dir=runtime / "models")


async def prepare_speech(offline: bool) -> None:
    print("Silero VAD + Qwen3-ASR 0.6B", flush=True)
    make_vad()
    # Check each file: a snapshot directory can exist after an interrupted download.
    for name in ("weights.safetensors", "config.json", "quantization_config.json",
                 "tokenizer_config.json", "merges.txt", "vocab.json"):
        hf_hub_download(QWEN_REPO, name, revision=QWEN_REVISION, local_files_only=offline)
    asr = LocalQwenASR(ASRConfig())
    try:
        await asr.prewarm()
    finally:
        await asr.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--runtime", type=Path, help="Managed OneJev installation directory")
    mode.add_argument("--check", action="store_true", help="Load existing speech models offline")
    args = parser.parse_args()
    if args.runtime:
        prepare_onejev(args.runtime)
    asyncio.run(prepare_speech(args.check))
