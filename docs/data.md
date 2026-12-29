# Prepared clips

Use one JSON object per line. Each file is a safetensors dictionary for one sample, with paths relative to the manifest directory. A row explicitly selects a supervised modality. Sample the modality when creating the manifest. The loader shuffles rows without reassigning labels. The reference loader expects a common shape within each batch. For multiple resolution buckets, use a separate loader via `--input-factory module:factory` in the Python training entry point.

```json
{"file":"clips/00001.safetensors","modality_id":1,"instruction":"Place the cup on the coaster."}
```

IDs 0 through 4 denote RGB, depth, surface normals, semantic segmentation and optical flow in that order. All visual targets are pre-rendered three-channel floats in [0,1]. Encode auxiliary signals consistently across stages. The loader consumes the output of these conversions.

| Key | Unbatched shape | Meaning |
|---|---|---|
| `first_frame` | 3 × H × W | Current RGB, shared across modalities |
| `target` | T × 3 × H × W | Future frames in the selected modality |
| `valid` | T + 1 | Optional Stage 1 Boolean mask including the current frame |
| `state` | 14 | Current raw joint positions for Stage 2 |
| `actions` | 16 × 14 | Future absolute joint positions for Stage 2 |
| `language_embeddings` | 512 × 4096 | Stage 2 frozen UMT5 instruction context with zero padding |
| `rgb` | 8 × 3 × 352 × 320 | Student target for paired W2AD clips |
| `pixel_mask` | 352 × 320 | Boolean mask for paired W2AD clips, true for valid pixels |

**Stage 1.** Use one camera per sample. Provide the first two fields and an instruction in the manifest. The loader prepends the RGB condition, so T must be divisible by four. H and W must be multiples of 32. For 49-frame clips, T is 48. Any padded future frames should be marked invalid.

**Action-query tuning.** Use all five modalities across the training set. Include state, actions and instruction embeddings. Use T = 8 and a 352 × 320 canvas. At observation index c, choose action targets at c + 3, 6, …, 48 and video targets at c + 6, 12, …, 48. For three 240 × 320 RGB views, drop the top six rows of the head image. Resize each wrist image to 120 × 160, remove the top two rows, and append both wrists side by side below the head. Keep auxiliary views spatially aligned.

**W2AD.** Use the Stage 2 layout above. Encode instructions with the same `prompt_prefix` as the [policy](../configs/model_config.json). The loader shuffles full batches of each type and drops incomplete batches within each group.

- **Paired clips (IDs 1–4)** use the auxiliary `target` for the teacher. Supply synchronized `rgb` for the student and a `pixel_mask` for the alignment loss. Match the cameras, timestamps and instruction across the pair.
- **RGB-only clips (ID 0)** use RGB frames as `target`. Omit `rgb` and `pixel_mask`. These clips skip the teacher and the alignment loss.
