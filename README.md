# Sidaamu Afoo AI

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25421657.svg)](https://doi.org/10.5281/zenodo.25421657)

An open-source, zero-cost AI ecosystem for Sidaamu Afoo, a Cushitic language spoken by approximately 10 million people in Ethiopia. 

**Published Preprint:** [Sidaamu Afoo AI: A Zero-Cost, Efficient Translation Deployment for a Low-Resource Cushitic Language](https://doi.org/10.5281/zenodo.25421657) (Zenodo, v1, December 2026)

This repository contains the code for the live Telegram bots deployed on Hugging Face Spaces:

1.  **`speech_ai.py`**: Handles Speech-to-Text (ASR), Text-to-Speech (TTS), and Video Captioning.
    *   Models: `badrex/Ethio-ASR-sidaama` (ASR), `facebook/mms-tts-sid` (TTS).
2.  **`translation_ai.py`**: Handles English to Sidaamu Afoo translation.
    *   Models: `facebook/nllb-200-distilled-600M` + `Anley-dev` LoRA adapter, optimized with CTranslate2 INT8.

## Evaluation
The `eval/` directory contains the 26-sentence formal set and the 300-sentence conversational set used to measure the domain bias reported in the paper. 

It also contains `evaluate.py`, the script used to run the ablation study (FP32 vs INT8) on CPU, measuring the latency and RAM trade-offs between the models.

## Citation
If you use this work, please cite:

```bibtex
@misc{hatiso2026sidaamu,
  author       = {Hatiso, Shimelis},
  title        = {Sidaamu Afoo AI: A Zero-Cost, Efficient Translation Deployment for a Low-Resource Cushitic Language},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1},
  doi          = {10.5281/zenodo.25421657},
  url          = {https://doi.org/10.5281/zenodo.25421657}
}
