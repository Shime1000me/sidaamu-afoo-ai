# Sidaamu Afoo AI

An open-source, zero-cost, multi-modal AI ecosystem for Sidaamu Afoo, a Cushitic language spoken by approximately 10 million people in Ethiopia. 

This repository contains the code for the Telegram bots deployed on Hugging Face Spaces, providing:
*   **Translation:** English -> Sidaamu Afoo (via NLLB-200 + CTranslate2 INT8).
*   **Speech-to-Text:** Transcribes Sidaamu Afoo voice notes (via Ethio-ASR).
*   **Text-to-Speech:** Generates Sidaamu Afoo audio (via MMS-TTS).

## Evaluation
The `eval/` directory will contain the test sets used to measure the domain bias reported in the paper (BLEU 16.13 on formal text vs. 2.43 on conversational text).

## Licensing
*   **Wrapper code (this repo):** MIT License.
*   **Model weights:** The underlying NLLB-200 and MMS weights are licensed under **CC-BY-NC-4.0**. They may not be used for commercial purposes.
