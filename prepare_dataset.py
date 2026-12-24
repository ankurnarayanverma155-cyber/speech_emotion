"""Convert the original RAVDESS speech ZIP to the 16 kHz project dataset."""
import argparse
import csv
from io import BytesIO, StringIO
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.io import wavfile

from audio_features import SAMPLE_RATE, load_wav

EMOTIONS = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")
VAL_ACTORS = {3, 6, 15, 20}
TEST_ACTORS = {7, 12, 17, 24}
FIELDS = ("file", "actor", "emotion", "intensity", "statement", "repetition", "split")


def metadata(name):
    modality, channel, emotion, intensity, statement, repetition, actor = map(int, Path(name).stem.split("-"))
    if (modality, channel) != (3, 1):
        raise ValueError(f"Expected audio-only speech, found {name}")
    split = "test" if actor in TEST_ACTORS else "validation" if actor in VAL_ACTORS else "train"
    return {
        "file": f"audio/Actor_{actor:02d}/{name}",
        "actor": actor,
        "emotion": EMOTIONS[emotion - 1],
        "intensity": "strong" if intensity == 2 else "normal",
        "statement": statement,
        "repetition": repetition,
        "split": split,
    }


def prepare(source, output):
    with ZipFile(source) as original:
        members = {
            PurePosixPath(member).name: member for member in original.namelist()
            if PurePosixPath(member).name.startswith("03-01-") and member.endswith(".wav")
        }
        if len(members) != 1440:
            raise ValueError(f"Expected 1,440 unique RAVDESS WAVs, found {len(members)}.")
        with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=5) as dataset:
            manifest = StringIO(newline="")
            writer = csv.DictWriter(manifest, fieldnames=FIELDS)
            writer.writeheader()
            for name in sorted(members):
                row = metadata(name)
                waveform = load_wav(BytesIO(original.read(members[name])))
                pcm = np.clip(np.rint(waveform * 32768), -32768, 32767).astype(np.int16)
                buffer = BytesIO()
                wavfile.write(buffer, SAMPLE_RATE, pcm)
                dataset.writestr(row["file"], buffer.getvalue())
                writer.writerow(row)
            dataset.writestr("metadata.csv", manifest.getvalue())
            dataset.write(Path(__file__).with_name("DATASET.md"), "DATASET.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_zip", type=Path)
    parser.add_argument("output_zip", type=Path)
    args = parser.parse_args()
    prepare(args.original_zip, args.output_zip)
