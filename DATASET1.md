# RAVDESS speech dataset (16 kHz)

Livingstone, Steven R. and Russo, Frank A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). Version 1.0.0. Zenodo. [DOI 10.5281/zenodo.1188976](https://doi.org/10.5281/zenodo.1188976).

Original recording archive: [Audio_Speech_Actors_01-24.zip](https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1).
Both the original audio and these resampled audio files are provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The adapted archive contains the 1,440 audio-only speech recordings from 24 actors, converted to 16 kHz mono 16-bit PCM WAV using polyphase resampling from the 48 kHz originals. Filenames are preserved. No recordings were removed or added.

The eight acted labels are neutral, calm, happy, sad, angry, fearful, disgust and surprised. The CSV manifest maps each WAV path in the ZIP to its actor ID, label, intensity, statement code, repetition and project split. Validation uses actors 03, 06, 15 and 20. Test uses actors 07, 12, 17 and 24. The other 16 actors form the training set. No actor appears in multiple splits.

Each actor recorded 60 speech clips. Neutral has 96 clips overall and each other class has 192. The two statement codes identify different scripted sentences. These recordings are acted English speech in controlled conditions. They describe expressed labels and do not establish a person's internal emotional state.
