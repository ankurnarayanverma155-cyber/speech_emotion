"""Predict the expressed emotion in WAV files with the trained CNN."""
import argparse
import json
from pathlib import Path

import torch

from audio_features import extract_features, load_wav
from model import EmotionCNN, collate_examples

DEFAULT_MODEL = Path(__file__).resolve().parent / "results" / "speech_emotion_cnn.pt"


@torch.inference_mode()
def predict(model_path, paths):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = EmotionCNN().eval()
    model.load_state_dict(checkpoint["state_dict"])
    mean = checkpoint["mean"].numpy()
    scale = checkpoint["scale"].numpy()
    emotions = checkpoint["emotions"]
    results = []
    for path in paths:
        features = (extract_features(load_wav(path)) - mean) / scale
        batch, mask, _ = collate_examples([(features, 0)])
        scores = model(batch, mask).softmax(dim=1)[0]
        results.append({
            "file": str(path),
            "predicted_emotion": emotions[scores.argmax().item()],
            "class_scores": {emotion: round(score, 6) for emotion, score in zip(emotions, scores.tolist())},
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wavs", type=Path, nargs="+")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        print(json.dumps(predict(args.model, args.wavs), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
