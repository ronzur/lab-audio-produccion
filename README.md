# lab-audio-produccion

Colab notebooks and experimental workflows for audio transcription, timbre transfer, and neural/spectral sound resynthesis.

## Notebooks Included

- **Instrument-to-MIDI Transcriber (`Transcriptor_de_instrumento_(piano_o_guitarra)_a_MIDI.ipynb`):** Standardizes input audio to 16 kHz mono, transcribes notes using `piano_transcription_inference`, filters short or low-velocity notes, exports a `.mid` file with `mido`, and renders an audio preview via FluidSynth.
- **Multi-Instrument & Piano Transcription (`Transcriptor_de_Música_con_Molde.ipynb`):** Sets up `magenta/mt3` (`ismir2021` and `mt3` models) with JAX/T5X, transcribes uploaded audio into a `NoteSequence`, previews it with FluidSynth, and exports a `.mid` file.
- **Timbre Transfer with DDSP (`Transferencia_de_Timbre.ipynb`):** Prepares an isolated Miniconda environment with TensorFlow 2.11 and `ddsp==3.7.0`, captures audio from the microphone or file upload, and runs timbre synthesis (`Violin`, `Flute`, `Trumpet`, `Tenor_Saxophone`) with pitch and loudness controls.
- **Audio Cloning & Resynthesis (`Clonación_y_Resíntesis_de_Audio.ipynb`):** Extracts STFT magnitude/phase data (`.npz` and `.wav`), configures `acids-ircam/ddsp_pytorch` with compatibility patches (`torchcrepe` and `librosa` loudness extraction), and encodes/decodes audio in latent space with `descript-audio-codec` (`44khz`), including block-permutation variations and storage cleanup.

## Requirements & Runtime Notes

- Designed to run in **Google Colab with GPU acceleration** (e.g., T4) where indicated inside each notebook.
- Some pipelines create isolated environments or download external checkpoints/models at runtime, and experimental cells may require cleanup or completion before production use.

## License

MIT License. See `LICENSE` for details.
