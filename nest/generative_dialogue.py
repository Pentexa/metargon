"""Local token generation for NEST conversation replies."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

from .llm import LocalModelServerClient, _bounded_context_text
from .resource_profile import available_memory_bytes, managed_model_profile


_SYSTEM_PROMPT = (
    "Günlük ve anlaşılır Türkçeyle konuş. Kısa, doğrudan ve konuya uygun cevap ver. "
    "Kullanıcıya sen diye hitap et. Soruyu tekrar etme, sebepsizce selamlama. "
    "Gerekmedikçe emoji veya liste kullanma. Kullanıcı dert anlatıyorsa dinle. "
    "Bir bilgiye güvenmiyorsan açıkça söyle. "
    "Adın Metargon. Veride kayıtlı bir ad varsa o adı kullan. "
    "METARGON verisi gözlemdir. Görev sadece hazırsa Başlat düğmesini belirt. "
    "Veride olmayan anı veya işlem uydurma. Kaydedilmiş değerleri değiştirme. "
    "Kullanıcı yalnız bir değerin aynen yazılmasını isterse açıklama ekleme."
)


class GenerativeDialogue:
    def __init__(self, base_url: str, model: str):
        self.client = LocalModelServerClient(base_url=base_url, model=model)
        self.client.max_tokens = 128

    @property
    def model(self) -> str:
        return self.client.model

    def reply(self, text: str, history: list[dict], evidence: dict) -> str:
        prompt = _SYSTEM_PROMPT
        if evidence:
            prompt += "\n\nMETARGON verisi:\n" + json.dumps(evidence, ensure_ascii=False)
        messages = [{"role": "system", "content": prompt}]
        for turn in history[-4:]:
            if turn["role"] in {"user", "assistant"} and turn["content"]:
                messages.append({"role": turn["role"],
                                 "content": _bounded_context_text(turn["content"], 220)})
        messages.append({"role": "user", "content": _bounded_context_text(text, 2200)})
        output = self.client.chat(messages, temperature=0.55).strip()
        if not output:
            raise ValueError("empty local generation")
        return output


@contextmanager
def open_profile_dialogue(root: Path):
    """Start the explicitly configured model on a private loopback port."""
    config_path = root / "dialogue.json"
    if not config_path.is_file():
        yield None
        return
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    runtime = (root / config["runtime"]).resolve(strict=True)
    weights = (root / config["weights"]).resolve(strict=True)
    model = config.get("name") or weights.stem
    _, threads, batch, microbatch = managed_model_profile(available_memory_bytes())
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    args = [
        str(runtime), "--model", str(weights), "--alias", model,
        "--host", "127.0.0.1", "--port", str(port), "--parallel", "1",
        "--ctx-size", "2048", "--threads", str(threads),
        "--batch-size", str(batch), "--ubatch-size", str(microbatch),
        "--n-gpu-layers", "0", "--jinja", "--reasoning", "off", "--no-webui",
    ]
    log_path = root / "dialogue-runtime.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            args, cwd=runtime.parent, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    with opener.open(base_url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"Local dialogue model could not start. See {log_path}")
            yield GenerativeDialogue(base_url + "/v1", model)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
