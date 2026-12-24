# CodeAlpha Speech Emotion Recognition

Machine Learning Internship · Task 2

A PyTorch 1D CNN assigns one of eight acted emotion labels to a WAV clip. It uses MFCCs, their first and second derivatives, log energy and the zero-crossing rate.

## Run a prediction

Use Python 3.11 or 3.12. From this folder, install the dependencies and CPU-only PyTorch. The trained checkpoint is included.

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python predict.py path/to/audio.wav
```

You can pass multiple WAV paths in a single call. The script returns the predicted label and eight softmax scores. The scores are relative model outputs and have not been calibrated. The `examples/` directory contains three held-out WAVs used in the demo. Their filenames start with the dataset label, and the model derives its prediction from the audio samples.

## Dataset and training

The separately supplied `RAVDESS_Speech_Dataset_16kHz.zip` contains all 1,440 audio-only speech WAVs, the speaker-disjoint manifest and dataset attribution. Training reads the ZIP directly.

```bash
python train.py path/to/RAVDESS_Speech_Dataset_16kHz.zip
```

To rebuild the prepared dataset with the original [RAVDESS speech archive](https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1), run:

```bash
python prepare_dataset.py Audio_Speech_Actors_01-24.zip RAVDESS_Speech_Dataset_16kHz.zip
```

See [DATASET.md](DATASET.md) for the speaker IDs, conversion details, and CC BY-NC-SA 4.0 attribution. The example WAVs use the same license.

| Split | Actors | Clips |
| --- | ---: | ---: |
| Train | 16 | 960 |
| Validation | 4 | 240 |
| Test | 4 | 240 |

The feature extractor uses 25 ms frames at 10 ms intervals and produces 56 values per frame. It peak-normalizes the clipped speech segment and limits input to about four seconds after trimming, center-cropping longer segments. For a long recording, select a short utterance before passing it to the predictor.

Training fits feature scaling only on training frames and augments training batches with light noise and short time masks. The CNN applies three convolution blocks followed by masked temporal mean and max pooling. Training uses weighted cross-entropy and AdamW. The checkpoint comes from the epoch with the highest validation macro F1. Test speakers are evaluated once after selection.

## Held-out test results

| Metric | Value |
| --- | ---: |
| Accuracy | 57.5% |
| Macro F1 | 0.545 |
| Majority-class accuracy baseline | 13.3% |
| Correct predictions | 138 of 240 |
| Selected epoch | 22 of 40 |

Neutral was the weakest label (F1 0.300), followed by sad (0.438) and fearful (0.448). Acted speech from four test speakers does not establish performance on spontaneous speech, other languages, or different microphones.

- [Per-class metrics](results/metrics.json)
- [Confusion matrix](results/confusion_matrix.png)
- [Training history](results/training_history.csv)
- [Held-out predictions](results/test_predictions.csv)

## CodeAlpha submission

Create the repository as `CodeAlpha_SpeechEmotionRecognition` and upload this folder's contents. Add the actual repository URL and select the official @CodeAlpha tag before publishing the accompanying MP4. Submit through the form shared in the CodeAlpha WhatsApp group.

**LinkedIn project post**

> For Task 2 of my Machine Learning internship with @CodeAlpha, I built a speech emotion recognition model using RAVDESS audio. I extracted MFCC features and trained a 1D CNN to classify eight acted expressions. On 240 clips from four actors held out from training and validation, the model achieved 57.5% accuracy and 0.545 macro F1. The demo includes sample predictions and a misclassification.
>
> GitHub repository: [paste the published repository URL]
