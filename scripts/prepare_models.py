"""Download Kazakh ASR weights and convert for faster-whisper; no training."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import KAZAKH_MODEL

SOURCE = "shyngys879/kazakh-whisper-large-v3-turbo"
REVISION = "dafae810c95496f66184605824be5a0a971d3c09"


def main() -> None:
    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    output = Path(KAZAKH_MODEL)
    if all((output / name).is_file() for name in ("model.bin", "tokenizer.json", "provenance.json")):
        print(f"Already prepared: {output}")
        return
    source = snapshot_download(SOURCE, revision=REVISION,
                               allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="kbtu-conversion-") as directory:
        staging = Path(directory)
        for path in Path(source).iterdir():
            if path.name != "tokenizer_config.json":
                (staging / path.name).symlink_to(path.resolve())
        config = json.loads((Path(source) / "tokenizer_config.json").read_text())
        if isinstance(config.get("extra_special_tokens"), list):
            config["additional_special_tokens"] = config.pop("extra_special_tokens")
        (staging / "tokenizer_config.json").write_text(json.dumps(config))
        TransformersConverter(str(staging), copy_files=["preprocessor_config.json"], load_as_float16=True).convert(
            str(output), quantization="float16", force=True,
        )
        AutoTokenizer.from_pretrained(staging).save_pretrained(output)
    (output / "provenance.json").write_text(json.dumps({"source": SOURCE, "revision": REVISION,
                                                       "quantization": "float16"}, indent=2))
    print(f"Prepared Kazakh faster-whisper model: {output}")


if __name__ == "__main__":
    main()
