"""Exercise both runtime layouts without real models, external services or signing."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="macOS installer uses Bash")


@pytest.mark.parametrize("managed", [True, False])
def test_runtime_preflight_and_startup(tmp_path, managed):
    runtime = tmp_path / "测试 Jev"
    qev = runtime / ".venv/bin/qev"
    llama = runtime / "llama-b13368/llama-server"
    for binary in (qev, llama):
        binary.parent.mkdir(parents=True)
        binary.write_text('#!/bin/bash\nprintf "%s\\n" "$HF_HUB_OFFLINE" "$@"\n')
        binary.chmod(0o755)

    def model_dir(repo):
        if managed:
            return runtime / "models"
        cache = runtime / "hf/hub" / f"models--{repo}"
        (cache / "refs").mkdir(parents=True)
        (cache / "refs/main").write_text("revision")
        return cache / "snapshots/revision"

    weights = model_dir("mradermacher--OneJev1.6-0.8B-GGUF")
    tokenizer = model_dir("OmniJev--OneJev1.6-0.8B")
    weights.mkdir(parents=True, exist_ok=True)
    tokenizer.mkdir(parents=True, exist_ok=True)
    gguf = weights / "OneJev1.6-0.8B.Q8_0.gguf"
    projection = weights / "OneJev1.6-0.8B.mmproj-f16.gguf"
    for file in [gguf, projection, tokenizer / "config.json", tokenizer / "tokenizer.json"]:
        file.write_text("fixture")
    cmd = ["bash", ROOT / "scripts/serve_onejev.sh", runtime]
    check = subprocess.run([*cmd, "--check"], capture_output=True, check=True)
    assert check.stdout == b""  # no qev process in check mode
    args = subprocess.check_output(cmd, text=True).splitlines()
    assert args[:2] == ["1", "serve"]
    for flag, path in [("--gguf", gguf), ("--mmproj", projection), ("--tokenizer", tokenizer)]:
        assert Path(args[args.index(flag) + 1]).samefile(path)

    projection.write_bytes(b"")
    failed = subprocess.run([*cmd, "--check"], capture_output=True, text=True)
    assert failed.returncode != 0 and projection.name in failed.stderr


def test_install_help_and_invalid_options_do_not_install(tmp_path):
    cmd = ["bash", ROOT / "Install-Jev.command"]
    env = dict(os.environ, HOME=str(tmp_path))
    assert "--check" in subprocess.check_output([*cmd, "--help"], env=env, text=True)
    assert subprocess.run([*cmd, "--invalid"], env=env, capture_output=True).returncode != 0
    assert not list(tmp_path.iterdir())
