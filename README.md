# SyncFace

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/NeRF-Tri--Plane%20Hash-539bf5?style=flat-square" alt="NeRF" />
  <img src="https://img.shields.io/badge/Audio-Whisper%20%7C%20AVE%20%7C%20SpeechT5-2ea043?style=flat-square" alt="Audio Encoders" />
  <img src="https://img.shields.io/badge/Task-Talking%20Head%20Synthesis-8957e5?style=flat-square" alt="Talking Head Synthesis" />
</p>

**SyncFace** is an audio-driven talking-head synthesis framework built upon [SyncTalk (CVPR 2024)](https://github.com/ZiqiaoPeng/SyncTalk), extending tri-plane hash NeRF rendering with emotion-aware blendshape conditioning and foundation-model audio encoders for expressive, synchronized speech-to-video generation.

---

## Key Features & Extensions

- **Emotion-Aware Conditioning (`nerf_triplane/emotion_integration.py`, `emotion_module.py`, `simple_emotion.py`)**: Extracts emotional representations from speech audio, maps them to 52 blendshape adjustments, and conditions facial deformation features.
- **Enhanced Audio Encoders (`nerf_triplane/enhanced_audio_encoder.py`, `audio_encoder_adapter.py`)**: Supports foundation-model backbones (`Whisper`, `SpeechT5`, `EnCodec`) alongside `ProsodyExtractor` (pitch, energy, rhythm) and standard `AVE` / `DeepSpeech` / `Hubert` ASR encoders.
- **Tri-Plane Hash Neural Rendering (`nerf_triplane/network.py`, `renderer.py`)**: Preserves subject identity, lip synchronization, head pose stability, and torso/hair detail using hash-encoded tri-planes (`gridencoder`, `freqencoder`, `shencoder`, `raymarching`).

---

## Architecture Overview

```mermaid
flowchart LR
    A["Driving Speech Audio"] --> B["Audio Encoder & Prosody Extractor (AVE / Whisper / SpeechT5)"]
    A --> C["Emotion Recognition & Blendshape Mapper"]
    D["Portrait Video & OpenFace / 3DMM Landmarks"] --> E["Tri-Plane Hash NeRF + Emotion Conditioning"]
    B --> E
    C --> E
    E --> F["Volume Renderer & Torso Synthesis"]
    F --> G["Synchronized Talking-Head Video"]
```

---

## Repository Structure

```text
SyncFace/
├── nerf_triplane/
│   ├── network.py                 # Tri-plane hash NeRF network
│   ├── renderer.py                # Neural volume renderer
│   ├── provider.py                # NeRF dataset loader
│   ├── asr.py                     # ASR audio feature interface
│   ├── enhanced_audio_encoder.py  # Whisper / SpeechT5 / EnCodec + prosody
│   ├── audio_encoder_adapter.py   # Adapter for enhanced audio encoders
│   ├── emotion_module.py          # Audio emotion & blendshape mapper
│   ├── emotion_integration.py     # EmotionAwareNeRFModule integration
│   ├── simple_emotion.py          # Lightweight emotion conditioning
│   └── gui.py                     # Interactive GUI utilities
├── freqencoder/                   # Frequency CUDA encoder extension
├── gridencoder/                   # Multi-resolution hash grid CUDA extension
├── shencoder/                     # Spherical harmonics CUDA extension
├── raymarching/                   # Raymarching CUDA extension
├── data_utils/                    # Video, landmark, and audio preprocessing
├── OpenFace/                      # Facial landmark / AU extraction tools
├── scripts/                       # Setup & training scripts (train_may.sh, install_pytorch3d.py)
├── docs/                          # Audio encoder & emotion module notes
├── main.py                        # Training and inference entry point
├── train_macron.py                # Enhanced audio-encoder training script
├── train_macron_complete.sh       # End-to-end training shell script
└── requirements.txt               # Python dependencies
```

---

## Installation & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
python scripts/install_pytorch3d.py
```

Compile the CUDA extensions if needed (`freqencoder`, `gridencoder`, `shencoder`, `raymarching`).

### 2. Training & Inference

Standard SyncTalk-style training:

```bash
python main.py data/<subject> --workspace output/<subject> --asr_model ave --iters 200000 -O
```

Training with the enhanced Whisper audio encoder and prosody extraction (see `train_macron.py`):

```bash
python main.py data/Macron \
    --workspace output/Macron_enhanced_whisper \
    --use_enhanced_encoder \
    --enhanced_encoder_type whisper \
    --use_prosody \
    --freeze_audio_backbone \
    --asr_model ave \
    --iters 100000 \
    -O
```

---

## Acknowledgments

Built on top of [**SyncTalk: The Devil is in the Synchronization for Talking Head Synthesis (CVPR 2024)**](https://github.com/ZiqiaoPeng/SyncTalk) by Ziqiao Peng et al.
