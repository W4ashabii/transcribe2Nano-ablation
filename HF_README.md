---
license: apache-2.0
---

# Transcribe 2 Nano - Nepali ablation

Fine-tuning of [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456M) for Nepali ASR, ablating which components are trained.

**Tokenizer:** Cohere's 16,384-token vocab + 6,000 Nepali pieces from `himalaya-ai/nepali-tokenizer-bpe-128k-5b` (added with `lstrip=False`, round-trip exact) -> 22,384 tokens.

**Training data:** FLEURS `ne_np` train (3,332 clips) + [ManojRoka/nepalivoice-asr-clean](https://huggingface.co/datasets/ManojRoka/nepalivoice-asr-clean) (97,979 clips, ~88 h cached; the full fine-tune was capped at 30k rows for time).

**Benchmark:** FLEURS `ne_np` test, 726 clips, greedy decoding, fixed decoder prefix (`<|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|> <|ne|>`).

| Variant | Trainable | WER | CER |
|---|---|---|---|
| decoder only | 90.0M | 1.033 | 0.821 |
| projector + decoder | 90.8M | 1.040 | 0.818 |
| all components (full FT) | 448.6M | **0.458** | **0.203** |
| Whisper large-v3-turbo (zero-shot reference) | - | 0.920 | 0.291 |

Key finding: training only the decoder (or decoder + projector) over frozen encoder features does not learn the audio->text mapping; fine-tuning the encoder end-to-end is what makes Nepali transcription work.

## Folders
- `nano_nepali_init/` - base checkpoint with the extended tokenizer (no Nepali training)
- `decoder_only/` - best checkpoint, decoder trained on cached encoder features
- `proj_decoder/` - best checkpoint, projector + decoder trained on cached encoder features
- `all_components/` - best checkpoint, full fine-tune (encoder + projector + decoder)

Eval outputs: `eval_*.json`, `whisper_eval.json`.

## Data and licenses

Data: FLEURS (CC BY 4.0; Conneau et al., 2022), OpenSLR-54 Nepali ASR corpus (Google, CC BY-SA 4.0; Kjartansson et al., SLTU 2018), and CC-100 Nepali (CC0-1.0). Base model: Cohere Transcribe 2 (Apache-2.0). Released weights: Apache-2.0. I work on Nepali OCR at Himalaya AI Labs; this was an independent project.

Note: the training data was used via the `ManojRoka/nepalivoice-asr-clean` mirror, which lists no separate license and is derived from OpenSLR-54, so the corpus terms above apply.

Code: https://github.com/W4ashabii/transcribe2Nano-ablation
