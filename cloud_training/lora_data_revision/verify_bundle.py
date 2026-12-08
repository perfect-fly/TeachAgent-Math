"""Verify the unpacked LoRA retraining files without running training."""

from hashlib import sha256
import json
from pathlib import Path


def read_yaml_fields(path):
    return {
        key.strip(): value.strip()
        for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        for key, value in [line.split(":", 1)]
    }


def verify_directory(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        if sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")

    data = folder / "datasets"
    datasets = json.loads((data / "dataset_info.json").read_text(encoding="utf-8"))
    assert set(datasets) == {"format_train", "format_val", "capability_train", "capability_val"}
    for key, info in datasets.items():
        assert info["formatting"] == "sharegpt" and info["columns"]["messages"] == "conversations"
        rows = [json.loads(line) for line in (data / info["file_name"]).read_text(encoding="utf-8").splitlines()]
        assert len(rows) == manifest["rows"][key] and rows
        for row in rows:
            messages = row["conversations"]
            assert len(messages) >= 3 and len(messages) % 2 == 1
            assert messages[0]["from"] == "system"
            assert all(message["from"] == role and message["value"].strip()
                       for role, message in zip(["human", "gpt"] * (len(messages) // 2), messages[1:]))

    format_cfg = read_yaml_fields(folder / "stage1_format_sft.yaml")
    capability_cfg = read_yaml_fields(folder / "stage2_capability_sft.yaml")
    for stage, config in (("format", format_cfg), ("capability", capability_cfg)):
        assert config["dataset_dir"] == "cloud_training/lora_data_revision/datasets"
        assert config["dataset"] == stage + "_train" and config["eval_dataset"] == stage + "_val"
        assert config["model_name_or_path"] == "models/qwen2.5-7b-instruct"
        assert config["overwrite_output_dir"] == "false" and config["do_train"] == "true"
        assert config["output_dir"].startswith("outputs/lora_data_revision/")
    assert capability_cfg["adapter_name_or_path"] == format_cfg["output_dir"]
    assert capability_cfg["output_dir"] != format_cfg["output_dir"]
    print("PASS: files, ShareGPT counts and stage configuration links verified.")
    print(manifest["rows"])


if __name__ == "__main__":
    verify_directory(Path(__file__).resolve().parent)
