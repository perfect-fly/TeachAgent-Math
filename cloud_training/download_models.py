"""Download public weights used by training or the existing evaluations."""
import argparse
from hashlib import file_digest
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

MODELS = Path(__file__).resolve().parents[1] / "models"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--retrieval", action="store_true")
    selection.add_argument("--open-eval", action="store_true")
    args = parser.parse_args()
    if args.retrieval:
        snapshot_download("BAAI/bge-m3", local_dir=MODELS / "bge-m3",
                          allow_patterns=["*.json", "*.model", "pytorch_model.bin"])
        snapshot_download("BAAI/bge-reranker-base", local_dir=MODELS / "bge-reranker-base",
                          allow_patterns=["*.json", "*.model", "model.safetensors"])
    elif args.open_eval:
        path = hf_hub_download("unsloth/Qwen3-4B-Instruct-2507-GGUF",
                               "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
                               revision="a06e946bb6b655725eafa393f4a9745d460374c9",
                               local_dir=MODELS / "qwen3-4b-open-eval")
        with Path(path).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597":
                raise SystemExit("GGUF hash does not match the archived evaluation.")
    else:
        snapshot_download("Qwen/Qwen2.5-7B-Instruct", revision="a09a35458c702b33eeacc393d103063234e8bc28",
                          local_dir=MODELS / "qwen2.5-7b-instruct",
                          allow_patterns=["*.json", "*.txt", "*.safetensors", "LICENSE"])


if __name__ == "__main__":
    main()
