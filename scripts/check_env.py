from __future__ import annotations

import importlib.util
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


BASE_IMPORTS = {
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "rank_bm25": "rank-bm25",
    "matplotlib": "matplotlib",
    "requests": "requests",
    "openai": "openai",
    "tiktoken": "tiktoken",
    "tqdm": "tqdm",
    "pydantic": "pydantic",
    "datasets": "datasets",
    "huggingface_hub": "huggingface_hub",
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_client import ModelConfig


def print_python_info() -> None:
    print("Python executable:", sys.executable)
    print("Python version:", sys.version.replace("\n", " "))


def check_imports() -> None:
    print("\nBase package imports:")
    missing = []
    for module_name, package_name in BASE_IMPORTS.items():
        if importlib.util.find_spec(module_name) is None:
            print(f"  [missing] {package_name} ({module_name})")
            missing.append(package_name)
        else:
            print(f"  [ok]      {package_name} ({module_name})")

    if missing:
        print("Install missing base packages with: .\\scripts\\setup_venv.ps1")
    else:
        print("All base packages are importable.")


def hf_cache_roots() -> list[Path]:
    roots = []
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home) / "hub")

    cache_home = os.environ.get("XDG_CACHE_HOME")
    if cache_home:
        roots.append(Path(cache_home) / "huggingface" / "hub")

    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    roots.append(Path.home() / ".cache" / "huggingface")

    seen = set()
    unique_roots = []
    for root in roots:
        key = str(root).lower()
        if key not in seen:
            unique_roots.append(root)
            seen.add(key)
    return unique_roots


def check_hf_cache() -> None:
    print("\nHugging Face cache check:")
    matches = []
    for root in hf_cache_roots():
        print(f"  scanned: {root}")
        if not root.exists():
            continue

        candidates = []
        candidates.extend(root.glob("models--BAAI--bge*"))
        candidates.extend(root.glob("*bge*"))
        for candidate in candidates:
            if candidate.is_dir():
                matches.append(candidate)

    if not matches:
        print("  No local BAAI/bge-m3 or similar bge model cache was found.")
        return

    for match in sorted(set(matches)):
        name = match.name
        if name == "models--BAAI--bge-m3":
            label = "BAAI/bge-m3"
        elif "bge" in name.lower():
            label = "similar bge model"
        else:
            label = "candidate"
        print(f"  [found] {label}: {match}")


def check_qwen_endpoint() -> None:
    print("\nQwen endpoint check:")
    config = ModelConfig.from_env()
    models_url = f"{config.api_base_url.rstrip('/')}/models"
    headers = {"Accept": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    request = urllib.request.Request(models_url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            body = response.read(16384)
            status = response.status
    except urllib.error.HTTPError as exc:
        print(f"  Endpoint responded with HTTP {exc.code}: {models_url}")
        return
    except urllib.error.URLError as exc:
        print(f"  Endpoint is not reachable within timeout: {models_url}")
        print(f"  Reason: {exc.reason}")
        return
    except TimeoutError:
        print(f"  Endpoint timed out: {models_url}")
        return

    print(f"  [ok] HTTP {status}: {models_url}")
    print(f"  Configured model: {config.model_name}")
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        print("  Response is not valid JSON.")
        return

    model_ids = []
    for item in payload.get("data", []):
        model_id = item.get("id")
        if model_id:
            model_ids.append(model_id)

    if model_ids:
        print("  Models:", ", ".join(model_ids))
    else:
        print("  Response JSON did not include model ids under data[].id.")


def main() -> int:
    print_python_info()
    check_imports()
    check_hf_cache()
    check_qwen_endpoint()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
