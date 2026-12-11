# Sidaamu Afoo AI

An open-source, zero-cost AI ecosystem for Sidaamu Afoo, a Cushitic language spoken by approximately 10 million people in Ethiopia. 

This repository contains the code for the live Telegram bots deployed on Hugging Face Spaces:

1.  **`speech_ai.py`**: Handles Speech-to-Text (ASR), Text-to-Speech (TTS), and Video Captioning.
    *   Models: `badrex/Ethio-ASR-sidaama` (ASR), `facebook/mms-tts-sid` (TTS).
2.  **`translation_ai.py`**: Handles English to Sidaamu Afoo translation.
    *   Models: `facebook/nllb-200-distilled-600M` + `Anley-dev` LoRA adapter, optimized with CTranslate2 INT8.

## Evaluation
The `eval/` directory contains the 26-sentence formal set and the 300-sentence conversational set used to measure the domain bias reported in the paper. 

It also contains `evaluate.py`, the script used to run the ablation study (FP32 vs INT8) on CPU, measuring the latency and RAM trade-offs between the models.

## Licensing
*   **Wrapper code (this repo):** MIT License.
*   **Model weights:** The underlying NLLB-200 and MMS weights are licensed under **CC-BY-NC-4.0**. They may not be used for commercial purposes.
