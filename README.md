# transcribe2Nano-ablation

Nepali ASR adaptation of [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), with an ablation over which components are trained (decoder only / projector + decoder / all components).

- **Models and eval results:** https://huggingface.co/W4ashabii/transcribe2Albation
- **Report:** see the project report for the full methodology, results and bug log.

FLEURS `ne_np` test (726 clips, greedy):

| Variant | WER | CER |
|---|---|---|
| decoder only | 1.033 | 0.821 |
| projector + decoder | 1.040 | 0.818 |
| all components (full FT) | **0.458** | **0.203** |
| Whisper large-v3-turbo (zero-shot) | 0.920 | 0.291 |

## Scripts

- `prep_data.py` - FLEURS manifests
- `build_tokenizer.py` - 6,000-token Nepali extension of Cohere's tokenizer
- `cache_encoder.py`, `cache_nepalivoice.py`, `cache_mel.py` - feature caches
- `train_decoder.py` - decoder-only / projector+decoder training on cached features
- `train_encoder.py` - end-to-end full fine-tuning
- `eval_asr.py` - FLEURS WER/CER (`--live` runs the encoder for end-to-end checkpoints)
- `whisper_baseline.py` - Whisper reference
- `run_pipeline.sh`, `run_overnight.sh` - run chains

## License

Apache-2.0. See [LICENSE](LICENSE).

Data: FLEURS (CC BY 4.0; Conneau et al., 2022), OpenSLR-54 Nepali ASR corpus (Google, CC BY-SA 4.0; Kjartansson et al., SLTU 2018), and CC-100 Nepali (CC0-1.0). Base model: Cohere Transcribe 2 (Apache-2.0). Released weights: Apache-2.0. I work on Nepali OCR at Himalaya AI Labs; this was an independent project.
