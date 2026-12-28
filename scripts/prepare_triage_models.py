"""Fetch pinned public weights only. No user reports or credentials are sent."""
from pathlib import Path
import requests

CACHE = Path(__file__).resolve().parents[1] / ".cache/triage"
MODELS = [
    ("Xenova/bge-small-zh-v1.5", "75c43b069aac4d136ba6bc1122f995fedcfd2781",
     "bge-small-zh-v1.5", ["tokenizer.json", "onnx/model_quantized.onnx"]),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775",
     "qwen", ["config.json", "tokenizer_config.json", "tokenizer.json",
              "generation_config.json", "model.safetensors"]),
]


def main():
    for repo, rev, subdir, files in MODELS:
        folder = CACHE / subdir
        folder.mkdir(parents=True, exist_ok=True)
        for file in files:
            dest = folder / Path(file).name
            if dest.is_file():
                continue
            with requests.get(f"https://huggingface.co/{repo}/resolve/{rev}/{file}",
                              stream=True, timeout=120) as response:
                response.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as stream:
                    for part in response.iter_content(1024 * 1024):
                        stream.write(part)
                if "Content-Length" in response.headers and tmp.stat().st_size != int(response.headers["Content-Length"]):
                    raise IOError(f"Incomplete download: {file}")
                tmp.replace(dest)
            print(dest)


if __name__ == "__main__":
    main()
