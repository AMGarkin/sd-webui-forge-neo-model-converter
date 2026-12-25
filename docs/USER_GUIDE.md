# User guide

[Back to README](../README.md)

- [Requirements](#requirements)
- [Choosing a source](#choosing-a-source)
- [Formats and compatibility](#formats-and-compatibility)
- [Optimization](#optimization)
- [Layer policies and precision rules](#layer-policies-and-precision-rules)
- [Output paths and saved defaults](#output-paths-and-saved-defaults)
- [Disk space, memory and cancellation](#disk-space-memory-and-cancellation)
- [Diagnostics and troubleshooting](#diagnostics-and-troubleshooting)
- [Command-line use](#command-line-use)

## Requirements

Install into Forge Neo as described in the [README](../README.md#installation).
Use the host's Python environment; do not install another Torch, CUDA or Kitchen
build just for this extension. ComfyUI, CTQ and StarNodes installations are not required.

Tested software versions include Python 3.13,
Torch 2.15.0 (CUDA 13.2 and later 13.4 builds), safetensors 0.8.0,
comfy-kitchen 0.2.41 and Gradio 4.40.0. HF acquisition was tested with
huggingface-hub 0.36.2; optional Prodigy must be exactly 2.0.1. These are tested
versions, not upgrade instructions or a minimum-version guarantee. Coverage varies across hardware and operating systems. Concrete API probes check the
selected format and optimization mode before writing.

Audited snapshots include Forge Neo `b0c9f6c3eecf1adaeb940e12a0c73ae40bfc758a`
for format/rotation checks, Forge `a057d9ede903eb51c38ceb20e186b6841665d250`
for saved defaults, and ComfyUI `860a7fdc7772bcb53f74a675d0592d89f94fa265`
for layer/adapter checks. These do not establish every future revision's compatibility.

**Conversion device** defaults to **Automatic**: CUDA when available, otherwise
CPU. Explicit CPU/CUDA conversion is also available. Errors do not trigger an
automatic device change. The extension does not unload an active Forge model;
free that memory yourself if needed. Original-precision and BF16/FP16 exports run on CPU.

## Choosing a source

### Local files and shards

Use **Model folder**, then **Model file, or paste a full path**. Both lists are
searchable. Refresh after adding files. Quoted Windows paths are accepted.

Discovery includes nonempty `Stable-diffusion` and `text_encoder` trees under
Forge's model roots, configured external diffusion/text-encoder directories, and
retained converter downloads. LoRA/LyCORIS and VAE folders are excluded by name.
Paste a full path for other weights under Forge's model roots or configured
diffusion and text-encoder directories. The folder picker only lists discovered
directories. To use an external directory, add it to Forge's model search paths
or use the CLI. Links that leave a model root are excluded from discovery.
Inventory is not a compatibility check.

Inputs can be unquantized BF16/FP16/FP32 safetensors or PyTorch ZIP weights, complete numbered
shard sets, explicit shard indexes, or component directories with one unambiguous
set. Selecting any numbered shard resolves the full set. A file with a custom
name also resolves to its sibling index when that index lists the file. If
several indexes list it, select the intended index directly. Local shard indexes
are limited to 100 MiB and component and model configs to 16 MiB. An index, when present,
must agree with all files/tensors. Missing shards, duplicates, conflicting metadata
and already quantized inputs outside Repack and the Original precision GPTQ case below
fail. Multiple variants/components require a choice;
they are not merged automatically. Legacy non-ZIP pickle checkpoints, GGUF and LoRA merging are
outside this converter. Do not replace source files during conversion.

### PyTorch ZIP inputs

Select a local `.bin`, a `.bin.index.json`, or a Hugging Face weight set such
as `google/umt5-xxl` → `pytorch_model.bin`. The reader accepts plain state
dictionaries with contiguous, little-endian, uncompressed tensor storage.
It interprets a limited set of metadata instructions without unpickling
objects. Unsupported layouts fail explicitly. Output is always safetensors.

For indexed HF PyTorch weights, Automatic, Text + image, Text encoder only
and Custom use bounded ZIP metadata requests to select whole shards before
downloading. A mixed shard is needed even if only one tensor survives.
Preview reports missing bytes and skipped shards. Keep the cached index and
metadata together. Select the HF source again to acquire additional shards.
Full model downloads all shards and writes tied keys separately.

For T5 / UMT5, Automatic keeps `shared.weight` and drops the encoder embedding
alias only when both reference the exact same storage span and layout.
The savings table compares logical safetensors payloads, which can exceed
the PyTorch download size when keys share storage.

### Hugging Face

Enter `owner/repository`, optionally a branch/tag/commit under **Revision**, and
click **List repository components**. Select the component and weight set/dtype
variant. The resolved immutable commit is used for every file. Only the selected
set, metadata and required dependencies are acquired, not the whole repository.
LTX-2/2.5 also needs sibling connectors from that revision; original MiniMax H3
Image needs its PDD schedule. Repository Python is never executed.

Accept gated-model terms with the same account used for your Hugging Face login.
The host login takes priority. When Forge redirects `HF_HOME` to `diffusers`
and no token is available there, the converter also checks the standard Hub
login under `~/.cache/huggingface/token` (respecting `XDG_CACHE_HOME`).
This fallback applies only to huggingface.co and respects `HF_TOKEN_PATH`
and `HF_HUB_DISABLE_IMPLICIT_TOKEN`. The converter never copies the token
into its settings or download cache. Authentication and revision errors
do not silently select cached alternatives.

**Keep downloaded source files after conversion** defaults on. Sources live under
`<configured models root>/ModelConverterSources` and appear by repository/commit/
component in Local disk. Complete retained sources work offline there. HF offline
reuse of a retained catalog is reported. Partial downloads remain for retry.
The converter checks file sizes and available LFS checksums.
A failed SHA-256 check moves the rejected data to a separate `.corrupt` file.
Retrying starts a fresh transfer. The error shows where to inspect the rejected file.

With Keep off, successful conversion removes only files acquired by that job,
after output publication. Pre-existing sources, local files, other jobs' inputs
and the global HF cache are preserved. Failed/cancelled jobs retain inputs.
Small metadata/manifests can remain. Close Forge and standalone workers before
manually removing retained sources.

HF preview fetches bounded metadata without downloading weights. With complete
retained weights, the normal detailed layer plan is available.

## Formats and compatibility

### Output formats

All quantized formats support Standard, Balanced and Thorough. Individual
layers must satisfy format dimensions and loader requirements.

Standard quantization processes large matrices in row tiles. FP8, tensorwise
INT8 and NVFP4 use a shared scale across all tiles. NVFP4 and MXFP8 align
internal tile boundaries to 128 rows for canonical block-scale storage.
The worker keeps the packed output for one layer in CPU memory while
processing its tiles.

| UI format | Filename suffix | Storage |
| --- | --- | --- |
| FP8 E4M3FN | `fp8_e4m3` | E4M3FN weights and a scalar scale |
| FP8 E5M2 | `fp8_e5m2` | E5M2 weights and a scalar scale |
| INT8 | `int8` | Tensorwise INT8 |
| INT8 ConvRot | `int8_convrot` | Rotated INT8 with row scales |
| INT4 ConvRot (W4A4) | `w4a4_convrot` | Packed INT4 with row scales |
| W3A8 | `w3a8_convrot` | Grouped 3-bit codes with a shared eight-value codebook and INT8 reconstruction |
| W4A8 | `w4a8_convrot` | Symmetric grouped 4-bit codes with INT8 reconstruction |
| W5A8 | `w5a8_convrot` | Symmetric grouped 5-bit codes with INT8 reconstruction |
| W6A8 | `w6a8_convrot` | Symmetric grouped 6-bit codes with INT8 reconstruction |
| NVFP4 | `nvfp4` | Packed FP4, FP8 block scales and an FP32 global scale |
| MXFP8 | `mxfp8` | FP8 weights and E8M0 block scales |
| BF16 (dtype conversion) | `bf16` | Floating tensors cast to BF16; no quantization metadata |
| FP16 (dtype conversion) | `fp16` | Floating tensors cast to FP16; no quantization metadata |
| Original precision (no quantization) | `original` | Original dtypes; can merge packed GPTQ INT4 |
| Repack | `repack` | Exact copy of retained tensors, including existing packed weights |

W3A8 and W5A8 require Kitchen APIs tested with comfy-kitchen 0.2.42 and a loader
that registers `w3a8_int8` and `w5a8_int8`. W3A8 uses Kitchen's default
eight-value codebook for the whole layer, including across optimization tiles.
Both formats passed synthetic layer loading and forward checks in Forge Neo
and ComfyUI 0.47.0 on CPU and CUDA. Full-model loading and generation remain
unverified for these two formats.

There is no single best format for all models. Lower bit widths can reduce size
further but change generation more. Protected weights stay in source precision,
so size is not simply parameter count times bit width. Compare representative
prompts against the original before relying on a conversion.

Quantized exports use per-module `comfy_quant`, canonical names, packed weights and scales.
All request `full_precision_matrix_mult=true`: the host dequantizes for compute-dtype
multiplication. This does not force FP32 or establish accelerated low-bit inference,
speed gains or total VRAM savings. NVFP4/MXFP8 conversion explicitly uses Kitchen
eager on CPU/CUDA. Successful export does not establish hardware acceleration.
NVFP4 uses groups of 16 and pads weights to multiples of 16; MXFP8 uses groups
of 32 and pads to 32. Their scale storage uses Kitchen's blocked layout.

### Gemma 2 2B for Lumina and PiD

For PiD, choose `google/gemma-2-2b-it` or the Gemma 2 IT encoder under
`Comfy-Org/PixelDiT` → `text_encoders`. The label uses the source repository
or an explicit Gemma 2 2B IT filename. Unidentified local variants display
Gemma 2 2B because tensor shapes alone cannot distinguish instruction tuning.


Choose `Alpha-VLLM/Lumina-Image-2.0` → `text_encoder` → `model` with Original
precision or a conversion format. These modes add the required `model.`
prefix to bare Gemma weights. The standalone `google/gemma-2-2b` namespace
already has that prefix. HF access to Google weights may require approval.
For ComfyUI the converter embeds the matching SentencePiece tokenizer as
`spiece_model`. Local inputs can supply the original `tokenizer.model` beside
the weights or under `tokenizer/` next to `text_encoder/`. The converter
checks its SHA-256 against the common Lumina and Google tokenizer.
Repack normally preserves existing names and never adds an external tokenizer.
The MOSS Vision Patch explicitly normalizes the visual prefix.

### MOSS Vision Patch

Start with a complete Qwen3.5 9B MOSS encoder. Under **Component removal** choose
**MOSS Vision only (Patch)** to write a companion using the main output format,
or **MOSS Text + separate Vision Patch** to produce a text-only encoder and
`<output-stem>-vision.safetensors`. The latter exposes a separate patch format.
Choose Repack to preserve the stored weights, including existing INT8 weights.
For an unpacked tower you can also select BF16, FP16 or INT8 ConvRot.
The split uses Standard for the
companion and the selected optimizer for text. Both files are validated before
publication. Each file is published atomically without replacement. A race
on the second path can leave the validated patch alone and fails the job.

In Forge Neo select both matching files under **VAE / Text Encoder** for
reference images. The patch exports `visual.*` including the merger. Repack
copies the tensor payloads unchanged. INT8 ConvRot uses rotation groups
64, 16 and 256 for the 110 projections. A stripped encoder cannot supply
missing vision weights. The patch does not contain a VAE or a text model.
For ComfyUI use a complete encoder unless your workflow combines the two
state dictionaries. Krea2 uses an integrated tower and DeepStack mergers.

Worker requests use `removal_mode` of `vision` or `split`. For split exports
`vision_format` defaults to `repack`. The combined report includes a
`vision_patch` section with its own destination, validation and layer list.

### Mixed precision maps

Choose a quantized output, fixed ConvRot 256, a **Mixed /** profile, model
protection and **Use profile format overrides**. Leave the precision policy
uniform to follow the map. Preview the actual format counts before exporting.
Select the checkpoint variant explicitly. Matching shapes cannot distinguish
fine-tunes. Unlisted tensors remain in source precision.

| Model | Manual variants |
|---|---|
| Anima Base v1.0, Aesthetic v1.1, Turbo v1.2b, 2.9B preview | Quality, Balanced, Compact |
| MOSS-Image Base and SFT | Quality, Balanced, Compact |
| Krea2 Raw and Turbo | Compact, Compact Plus |
| MOSS Qwen3.5 9B | Quality, Compact for language weights. Use split for a separate INT8 tower. |
| Krea2 Qwen3-VL 4B | Quality, Compact including 104 INT8 visual projections. Keep vision enabled. |

These are static assignments derived from [NekoPatsu](https://huggingface.co/NekoPatsu)
checkpoint headers. Each entry in `model_converter/mixed_maps.json` pins the
source file and revision. The worker uses local symmetric Kitchen grids,
FP8 relative scales, INT8 ConvRot embeddings and the selected local optimizer.
It does not reproduce learned codebooks, SafeD008, sensitivity calibration or
the author's output quality. Profile tiers and optimizer modes are independent.

**W3–W6 weight group size** (`quant_group`) accepts 16 (default), 32 or 64.
This controls how many weights share a scale, independently of ConvRot.
Mixed profiles override this setting with W4 groups of 32 and W5/W6 groups
of 64, except Anima Balanced which uses W6 groups of 16 based on stored scale
shapes. MiniMax Compact requires 16. Use Preview to check the installed Kitchen.

### Component removal and Repack

Selecting a local file or a Hugging Face weight set resets removal settings.
**Encoder components** appears when the header identifies removable encoder
weights. The menu and savings estimate stay hidden for recognized diffusion
models, VAEs and encoders without removable components. Custom checkboxes
list only groups that can actually lose tensors after loader protections.
Both MOSS patch choices require a complete compatible vision tower.
For unclassified weights, expand **Advanced component removal** and choose
**Custom** to enter patterns. Check the preview before exporting.

For an existing Qwen 3.5 W4A8 MOSS-Image encoder, choose **Output format → Repack**
and **Component removal → Automatic**. Open **Diagnostic details → Preview
conversion** to review omitted bytes, example names, estimated output payload and
warnings. The full JSON report lists every omission. For uncached Hugging Face
weights, selection shows the live header comparison and Preview checks disk
requirements. Use a local or retained source for a full layer plan. Choose **Repack model** to save a
separate file. Allow temporary disk space for two copies of the output payload.

Component removal also works with quantization, dtype conversion and original
precision. Selection runs before precision rules, so protected layers can be
removed explicitly. Omitted bytes refer to tensors before conversion. Only
Repack preserves those byte sizes exactly. File sizes include a variable header.
RAM and VRAM use depend on the loader.

Selecting a local file or Hugging Face weight set automatically compares source payloads.
The table shows bytes retained by component and savings relative to the source.
It uses the same selection rules as the worker, including detection weights,
packed scales and overlapping custom patterns. A zero applies only to the
current file and preset. N/A means the rule could not be applied. Only bounded
metadata ranges are requested for this analysis. The HF panel requests the selected index
and ranges for each safetensors header or PyTorch ZIP directory and metadata
at the listed commit. The header budget is 100 MB across the set. A server
that ignores ranges, incomplete shards or unavailable access leave the estimate
unavailable. The last successful selection is reused in the current session.
Conversion validates downloaded files independently. Indexed PyTorch sets use the shard selection described above.
The table shows source bytes before casting, layout changes or quantization.

- **Automatic** applies the Text + image rules to recognized encoders in all
  formats, including ordinary quantization and dtype exports. Unclassified
  sources retain all components. Select Full model for the previous behavior.
  For example, choose an original HF text encoder, INT8 and Automatic to
  omit optional heads and quantize retained layers in one job.
- **Text + image** keeps available vision weights. **Text encoder only**
  additionally drops the recognized vision tower and image projector. Neither
  mode adds missing weights. Rebuild from the complete source for image use.

| Recognized source | Removed when present in Text + image | Preserved for text conditioning |
|---|---|---|
| Qwen VL and Qwen3.5 | LM and MTP heads | Language MLP and loader probes |
| Qwen3 0.6B (Anima), 1.7B, 4B, 8B, 14B and 32B | LM head | Token embeddings and language layers |
| Qwen3 MoE 30B-A3B, 235B-A22B, Coder 480B-A35B, Next 80B-A3B and Coder Next | LM head | Experts, routers and language layers |
| Gemma 2 2B (Lumina 2 and PiD) | LM head when present | Language weights and embedded SentencePiece tokenizer |
| Gemma 3, Gemma 4 and LTX Gemma | LM head and audio input tower and projector | Per-layer embeddings, text embedding projections and LTX audio/video connectors |
| ERNIE Image Ministral 3 3B and Prompt Enhancer | None | Tokenizer, embeddings and any LM head |
| Mistral Small | LM head | Language stack |
| CLIP-L, CLIP-G and OpenCLIP | None | Text projection and logit scale |
| T5 and UMT5 | Decoder and LM head | Shared embeddings and encoder |

These presets target prompt encoding. Keep Full model for language generation,
audio input or CLIP similarity scoring. Support is based on tensor names and
shapes. Repack preserves the source namespace and does not add host support
for a new architecture. Verify the loader before relying on a new variant.

- **Full model** keeps all components and ignores custom settings. Removal
  settings are excluded from saved defaults.
- **Text encoder only** on supported Qwen layouts removes available
  `visual`, `lm_head` and `mtp` components. Language `mlp` weights stay intact.
  Qwen3 size coverage here refers to component removal only. Host support and
  quantization profiles vary by architecture. Keep Full model for generation of text.
  For Qwen3-VL, Text encoder only and Custom retain detection modules used
  by Forge Neo and ComfyUI. Krea2 uses the first DeepStack merger norm and
  final merger projection. MiniMax H3 uses the unprefixed visual DeepStack
  norm and the query projection in layer 49. Detection alone does not
  preserve image conditioning.
  Recognized T5 encoder-decoder layouts lose the decoder and LM head. Use these
  outputs only for prompt encoding. Image input, text generation or multi-token
  prediction may be unavailable. Loaders may warn about missing weights or fail.
- **Custom** combines selected components with up to 256 case-sensitive glob
  patterns, one per line. For example, `model.visual.*` matches the entire vision
  subtree. Repack matches source tensor names. Other formats match canonical
  names after layout adaptation. Empty selections, unmatched rules, removal of
  all tensors and partial removal of recognized packed weight groups fail.
  Custom rules can still break dependencies between modules.

Repack uses Standard on CPU and copies tensors in chunks up to 8 MiB. It skips
layout conversion, calibration and quantization. It validates retained names,
shapes, dtypes, metadata and per-tensor SHA-256 before atomic publication. It
keeps file metadata unchanged, including any references to removed components.
External configuration files are not embedded. These checks do not establish
loader support or generation quality.

Worker requests use `"format": "repack"` and default to `"removal_mode": "auto"`.
Other modes are `full`, `multimodal`, `text_only` and `custom`. Custom accepts `remove_components`
as a list of component names and `remove_patterns` as multiline text.

### ERNIE Image and Prompt Enhancer

For ComfyUI select `Comfy-Org/ERNIE-Image`, folder `text_encoders`, and choose
`ministral-3-3b` for image conditioning or `ernie-image-prompt-enhancer`
for prompt expansion. Convert each file separately. Both use the Mistral
policy. Text encoder only removes the vision tower and projector when present.
Automatic and Text + image retain them. All presets retain the embedded
`tekken_model` and any `lm_head` because prompt expansion needs vocabulary
logits. Use quantization to shrink the enhancer. Custom removal can break it.

The stripped encoder and enhancer can have identical tensor names and shapes.
The shared text / Prompt Enhancer label describes this layout. Their trained
weights serve different purposes. Baidu ERNIE-Image and ERNIE-Image-Turbo
use `text_encoder` and `pe` respectively for the two roles. These sources
lack the embedded Tekken tokenizer used by ComfyUI. The converter does not
synthesize it or add an ERNIE generation pipeline to Forge Neo.

### Precision exports

Original precision assembles shards and applies implemented layout adaptations
without quantizing or casting. It requires Standard, is not dequantization, and
cannot supply a missing target architecture.

For a packed 4-bit GPTQ checkpoint, select its shard index or Hugging Face
component and choose **Original precision (no quantization)**. The source must
include its GPTQ `config.json`. The output retains the original tensor names,
dtypes and values, and embeds the source configuration as
`model_converter_hf_config` safetensors metadata. For Prompt Refiner, keep a
copy of the original configuration beside the output as
`<output-stem>.config.json`. Check the loader's GPTQ layout requirements.
Prompt Refiner commit `8bdd9e3` expects symmetric INT4 with sequential groups
of 128.

**BF16 / FP16 (dtype conversion)** uses the same canonical adapters and shard
assembly, then casts every floating tensor (including norms, biases, embeddings
and buffers) to the chosen dtype. Integer/bool buffers and metadata are retained.
These exports require Standard and ignore quantization protections, precision
presets and per-layer format rules. Existing tensors in the target dtype retain
their values. This is lossy precision conversion, without scales or `comfy_quant`.

For example, select the `transformer` component from `Tongyi-MAI/Z-Image-Turbo`
and choose **BF16 (dtype conversion)** to save its FP32 weights as BF16. For
FP32 tensors the output payload uses half as many bytes; download size is unchanged.
FP16 has a narrower numeric range than BF16. Non-finite sources or cast overflow
fail explicitly before publication; no values are clamped or format substituted.
Preview estimates payload size but cannot detect overflow without reading weights.
Casting alone does not establish full-model loading, generation quality or speed.

### Compatibility

Conversion structurally validates output before publication. It does not execute
a complete model or generate a test image. Structural validation, quantized-layer
loading/forwards, full-model loading and generation are separate evidence levels.

BF16/FP16 dtype exports have synthetic file, strict Linear loading and forward
checks in both Forge Neo and ComfyUI on CPU/CUDA. Full Z-Image conversion and
generation from these new exports have not been independently verified.

These user-generated examples provide representative functional evidence, not a
complete compatibility matrix or a general quality ranking:

| Model / converted component | Format and modes | Generation evidence |
| --- | --- | --- |
| MOSS-Image SFT canonical diffusion checkpoint | FP8 E4M3FN/E5M2, INT8, INT8 ConvRot, W4A8, W6A8; original MOSS policy | Forge Neo, user-reported |
| Anima diffusion model | INT8 ConvRot; Standard, Balanced, Thorough AdamW/Prodigy; additional Prodigy SPEED examples | Forge Neo, matched user-generated examples |
| Z-Image Turbo diffusion model | INT4 ConvRot; Standard, Balanced, Thorough AdamW/Prodigy/SPEED | Forge Neo, three matched prompt/seed groups |
| Qwen3 4B text encoder in a Z-Image workflow | NVFP4; Standard, Balanced, Thorough AdamW/Prodigy | Forge Neo, three matched prompt/seed groups |
| FLUX.2 Klein 9B diffusion model | W4A8, include-MLP policy, general protection off; Standard, Balanced, Thorough AdamW/Prodigy/SPEED | ComfyUI, three matched prompt/seed groups; Forge generation of this combination is not established |

W6A8 Thorough has structural and target-layer evidence, but no recorded full-model
generation. These examples do not validate every mixed rule, source layout, model
version or jointly quantized component. Generation-time Git revisions were not
independently established for every user run; Klein PNG metadata records comfy-core
0.46.0. Treat the examples as case-specific evidence rather than release certification.

### Source layouts and host limits

Adapters cover audited variants of MOSS, FLUX.1/2, Z-Image, SD3, PixArt, AuraFlow,
Diffusers UNet, Wan (including VACE/Animate), Hunyuan Video 1/1.5, LTX Video and
LTX-2/2.5, Mochi, Lumina2, HiDream, Chroma, Cosmos/Predict2, Ideogram, Krea, Ming,
MiniMax H3, Fibo 2.0, RMBG-3.0 and YuE2. Native/Transformers namespaces are
retained where appropriate, including multimodal Qwen3-VL.

Automatic policy selection reads the selected component's keys and applicable
config after acquisition. This allows the transformer and text encoder from
one repository to use different policies. Known Fibo layouts select the Fibo
recipe. An official BRIA RMBG-3.0 HF source with those same keys selects
RMBG-3.0. Select the RMBG-3.0 policy manually for a standalone copy with no
retained HF source record.

Known limits:

- A host may support quantized Linear layers while lacking the complete model.
  Audited Forge snapshots lacked detectors for several added architectures,
  including Hunyuan Video, Mochi, LTX-2, HiDream, Cosmos and Ideogram. Check the
  current host's architecture support separately.
- Sana had no implementation in the inspected hosts. Alternate FLUX.3 layouts,
  unspecified Lens/NeRF architectures and arbitrary new Wan extensions
  are not established by catalog labels.
- Generic text/visual profiles do not prove component-loader support. The inspected
  SheetSage2 audio loader does not consume `comfy_quant`.
- VAE mapping, convolution quantization and VAE encode/decode validation are outside
  supported functionality. Convolution-only inputs have no eligible linear weights.
  VAE-labelled reference recipes do not remove this limit.
- PixArt sources can omit the unused eval-time `y_embedder.y_embedding` buffer;
  this is reported instead of replaced with invented values.
- LTX-2 requires matching companion text encoder/projection handling. MiniMax Image
  requires its validated PDD schedule. Layer success alone does not prove a pipeline.
- Unknown inputs keep names and receive an experimental/unverified notice. Known
  unsupported variants report their adapter gap. Universal cannot invent arbitrary
  key remapping or a missing architecture.

The model/recipe choices include pinned StarNodes/CTQ data and a separate manual
MiniMax Compact map. HQ, MaxQ and All Versions
are recipe names, not compatibility/quality guarantees. GGUF, AWQ, SVDQuant, CTQ
blockwise FP8/INT8 and hybrid MXFP8 are not aliases for these exporters.
See [layout sources](HF_LAYOUT_SOURCES.md) and the README's license notices.

## Optimization

Modes change offline effort and reconstructed weights, not bit width, enabled
protections or the host inference kernel.

| Mode | Work | Extra optimizer package |
| --- | --- | --- |
| Standard | Direct Kitchen conversion; default | None |
| Balanced | Searches scales/clipping; retains Standard when no better candidate is found | None |
| Thorough | Balanced plus adjacent-grid learned rounding using a weight-derived SVD objective | None with AdamW; Prodigy 2.0.1 when selected |

See [optional Prodigy installation](../README.md#optional-prodigy). Thorough defaults
to **Prodigy**. Choose **AdamW** explicitly if Prodigy is absent.
Missing/incompatible Prodigy fails preflight rather than silently choosing AdamW.

Under **Advanced options → Thorough optimization settings**:

- Choose **Prodigy + SPEED** in **Learned-rounding optimizer** to change how
  Prodigy estimates step size. Conversion may take more or less time. If you
  previously enabled SPEED with the checkbox, select this option and save
  your defaults again.
- **Maximum learned steps per tile**: zero/empty means automatic **2000** for either
  optimizer. An explicit integer 1–4000 takes priority.
- **Optimization seed** defaults to 0; range 0–4294967295. It controls rounding,
  not image-generation seeds.
- **Early stopping** defaults on, with 100-step patience and 0.1% minimum cumulative
  relative improvement. Checks run every 25 steps after at least 100; exact
  reconstruction can stop immediately. Patience accepts 25–4000; the UI improvement
  threshold accepts 0–99.9 percent. Disable for a fixed maximum budget. An early
  stop is not a failure or proof of a global optimum.

The second progress bar shows the current block and preceding stop result. Higher
caps can increase runtime despite early stopping. AdamW is automatic: learning
rate 0.05, betas (0.9, 0.99), decay 0, epsilon 1e-8. Prodigy uses rate 1,
initial distance 1e-4, the same betas/decay/epsilon, factored FP32 moments and no
stochastic optimizer rounding. These optimize rounding decisions, not model training.

Balanced measures actual discrete reconstructions and stored scales. Thorough
uses source-weight tiles and up to 16 right singular vectors `V`:

```text
J = mean((D - W)^2) + mean(((D - W) @ V)^2)
```

`W` is the source tile and `D` the decoded candidate, in the rotated basis where
applicable. There is no prompt/image or captured-activation calibration. Thorough
keeps the best hard-rounded candidate only when this objective improves and
original-basis weight MSE is at most 105% of Balanced's. Ordinary MSE can therefore
be slightly higher than Balanced. A binary regularizer ramps over
`min(maximum steps, 400)`; larger caps extend that trajectory. Grouped W3A8 through W6A8 fitting
includes their rounded/clamped INT8 decode grid.

Weight MSE, SVD objective and image quality are different measures. Lower objective
or longer conversion does not guarantee closer/better images. Retentions/fallbacks
include reasons. Aggregate counts are per-layer/reason entries, not failed-layer
counts; some tiles can retain Balanced while the layer improves overall. OOM,
missing APIs and invalid output fail rather than changing format/device/budget.

### GPTQ for diffusion models

1. Select the original floating-point checkpoint in Forge with its matching
   text encoder and VAE. Use a plain text-to-image workflow without LoRA,
   ControlNet, image references or inpainting.
2. Select a quantized output and **GPTQ (calibrated)**. Set **Calibration
   target** to **Diffusion model** and click **Use Forge checkpoint as source**.
3. Choose representative prompts and click **Capture activations**. Forge
   runs a separate Euler / Simple pass without decoding or saving images.
   Defaults are up to four prompts, eight steps each, 512 square, CFG 1 and
   seed 42. Each prompt increments the seed. Use Forge Interrupt to stop.
4. Preview the conversion to check projection coverage. Reuse the activation
   file for the same source when changing formats or **GPTQ damping (%)**.
   Start at 1%. Higher values regularize the covariance more strongly.
   Compare results on other prompts before choosing a setting.

The recorder divides up to 2,048 input rows per projection across prompts
and timesteps. Allow several GB of disk space for the capture plus temporary
storage. The MOSS-Image SFT pilot used about 3 GB per capture. Increasing
resolution or CFG can raise peak VRAM use. Capture requires a compatible
Forge workflow and matching linear projections. After capture, the converter
asks Forge to offload the models used for calibration and release cached VRAM.

With Forge Neo Memory, capture can verify deferred floating-point weights
directly against their safetensors file, version, dtype, shape and byte range.
If the host cannot provide an unambiguous mapping, reload with standard
loading and capture again.

Forge moves Anima's `llm_adapter` to the Qwen text encoder. New captures
record its inputs during prompt encoding. Older diffusion captures without
adapter inputs keep those matrices in source precision and report the change.
Capture again to apply the full mixed profile. Missing denoiser projections
still block conversion.

### Adaptive precision for diffusion GPTQ

Use **W4A8 ConvRot**, **GPTQ (calibrated)** and **Diffusion model**.
Choose Auto or a regular protection profile, disable profile format overrides
and keep fixed ConvRot 256. Enable **Adaptive precision (W4A8 ConvRot)**.
Start with an existing diffusion capture from the same source. Preview
reads samples from the weights and activations, so it takes longer than
an ordinary header preview. Conversion recomputes the plan.

**Extra precision budget (%)** controls how much space can be spent above
the W4A8 plan. At 35%, if W4A8 needs 6 GB and INT8 needs 10 GB, the limit
is 7.4 GB. The limit covers tensor payloads, scales and per-module metadata.
The safetensors header and optional report are separate. Protected weights,
explicit layer rules and attention overrides retain their assignments.
The slider sets a ceiling. Whole-matrix choices and conservative rounding
of costs can leave space unused. For API requests set `allocation_percent`
to 0–100 or omit it to disable allocation.

The planner samples up to 128 weight rows and 128 activation rows per
eligible matrix. It measures relative output error after decoding Kitchen
W4A8, W5A8, W6A8 and INT8 ConvRot candidates. Dynamic programming selects
one format per matrix. GPTQ then optimizes rounding for the chosen formats.
The scores estimate sensitivity before GPTQ. They do not predict image quality.

For an additional measurement, enable **Measure denoiser sensitivity during
capture** before recording. This can add hundreds of forward passes, especially
expensive with disk streaming. Forge replays one middle step of the first
prompt with seeded noise at 5% of each projection's RMS output, one projection
at a time. The relative change in the denoiser prediction weights that
projection's error. Replay inputs are excluded from the calibration samples.
The measurement covers one denoising step, not a full generation. Projections
without a measurement use local error alone. Reuse the resulting file to
compare multiple budgets. The report lists each candidate's cost and error,
the chosen formats and the number of measured projections.

### GPTQ for text encoders

Choose a quantized **Output format** and **GPTQ (calibrated)** in the Model
Converter tab. Supported formats are FP8 E4M3FN, FP8 E5M2, INT8, INT8 ConvRot,
W3A8 through W6A8 ConvRot, INT4 ConvRot (W4A4), NVFP4 and MXFP8. BF16, FP16,
Original precision and Repack use Standard.

1. In Forge, select the original standalone encoder under **VAE / Text Encoder**.
   Forge uses this selection to run the workflow's text conditioning.
2. In the converter, click **Use Forge encoder as source**. This sets **Source
   model file** to the weights to convert. If Forge has several original
   encoders selected, choose the one to convert manually under **Local disk**.
3. Keep **Built-in image prompts** to calibrate offline with 32 examples.
   Choose **Hugging Face dataset** to use text from a public dataset with a
   Data Studio preview. The field starts with the
   [T2I-Prompts-3M dataset](https://huggingface.co/datasets/Lakonik/t2i-prompts-3m).
   Paste a dataset ID or URL to change it. A Data Studio URL can pick a split.
   Add `?column=NAME` if automatic text-column selection is ambiguous.
   The capture uses up to 32 excerpts. General text corpora and image prompts
   provide different calibration inputs. Choose **My prompts** to enter your
   own examples, one per line.
4. Click **Capture activations**, then preview or start conversion. Forge
   loads the selected workflow if needed and runs its normal text conditioning.
   Each capture writes a new safetensors file under `models/ModelConverterCalibration`
   and fills the activation path. A large encoder can produce a multi-gigabyte
   capture. To reuse an existing file, paste its path under **Reuse a
   captured activation file**.

### GPTQ coverage and rounding for both targets

Each selected linear matrix needs captured inputs. The preview reports
missing projections by name. Capture them on a workflow that exercises
them, or explicitly preserve them with the layer policy. This matters for
unused multimodal branches, alternative heads and host-specific weight
remapping. For a different runtime, use
`model_converter.capture.capture_activations(source, output, modules, batches, forward)`.
Pass a mapping from the canonical source weight names to the loaded PyTorch
linear modules and a callable that runs real conditioning on each batch.
The capture verifies the loaded weights and binds the artifact to the
original source file or shard set. Reuse the same artifact across formats and
layer policies for that source when it covers every selected projection.

GPTQ keeps each format's Balanced scales and packed layout. ConvRot uses
the same rotation for calibration inputs and weight rounding. The worker
decodes each candidate to audit layer-output MSE on the original captured
inputs and keeps Balanced where the candidate fails to improve that metric.
W3A8 through W6A8 use symmetric grouped grids with the stored codebook for W3A8. The scope of
automatic capture depends on what the loaded Forge workflow
exposes. A successful export adds structural validation. Check the target
loader for the model's particular architecture. For large input widths, the
dense covariance and its factorization can exceed available VRAM. A CPU
conversion is also available.

On the tested Forge Neo and ComfyUI revisions the default CLIP-L loaders
reject packed NVFP4 weights. A calibration run does not change the host's
loader contract. Use a quantization-aware CLIP workflow for this layout.

For the JSON worker, set `"format"` to a supported quantized format,
`"optimization_mode": "gptq"`, and `"calibration"` to the activation file path.

## Layer policies and precision rules

### Automatic and manual policies

Default **Detect model profile (otherwise universal)** uses an audited signature
or Universal. Native signatures include canonical MOSS SFT, FLUX.1, FLUX.2/Klein,
Z-Image, Anima, Qwen3 and SenseNova 8B MoT. Qwen3-VL signatures select the Qwen
VLM policy.
FLUX.2/Klein with W4A8/W6A8 selects include-MLP; other formats use the BFL policy.
A manual policy takes priority.

**Bonsai Image 4B** recognizes unpacked Prism ML Binary and Ternary
transformers by their Klein 4B layout plus a Bonsai repository or local name.
For a renamed file with no source record select the profile manually.
Packed GemLite and MLX weights are unsupported. The profile selects 70
projections and preserves text attention, modulation, inputs and outputs.
The 169-tensor Diffusers input maps to 149 tensors after QKV fusion.
A native file may include four additional biases.

**Kandinsky ImageSR 2.0 Flash** detects both published Flash transformers,
including the Diffusers release. It selects 188 matrices across 47 blocks
and preserves the bridge, patch embedding, baked tables and final output.
Use a loader that explicitly implements Flash. The inspected Forge Neo
has no ImageSR detector and the inspected ComfyUI Kandinsky implementation
expects separate projections and uniform widths. Successful conversion
does not establish generation support in either host.

**Kandinsky ImageSR 2.0** detects the released 50-block layout with baked
conditioning. It selects six attention and feed-forward projections per block
and preserves the baked tables, patch embedding and final projection. Start
with the official baked BF16 transformer and **INT8 ConvRot**, fixed group 256,
for ComfyUI with native ImageSR support. The profile is also available manually.

**Ideogram 4.6** detects the canonical ComfyUI diffusion checkpoint with its
reference-image projection and indicator embedding. The policy preserves the
reference inputs, conditioning projection, timestep MLP, norms and final
projection. Start with the official BF16 diffusion file and **INT8 ConvRot** in
ComfyUI with Ideogram 4.6 support. The older **Ideogram-4** recipe remains
available separately. The audited Forge Neo checkout has neither architecture.

The manually selected **Text encoder** policy recognizes Qwen3-VL checkpoints
with visual deepstack keys and without linear-attention keys. The variant
protects the vision tower and `mtp.fc`. The **Text encoder HQ** and
**Text encoder MaxQ** policies also protect `mtp.fc`. Embedding lookup tables
retain their source precision by default.

For the Comfy-Org MOSS Qwen3.5 9B or Krea2 Qwen3-VL 4B BF16 encoder, choose
**Qwen VLM text encoder** or **Text encoder** and enable **Use profile format
overrides** with model protection on. Use Standard and INT8 ConvRot with
group 256 to follow the published module selections. This enables all
language blocks and INT8 ConvRot token embeddings. Retained language heads
also use INT8 ConvRot. The vision tower stays in source precision for Krea2.
MOSS vision blocks use INT8 ConvRot groups 64 and 16 for widths 1152 and
4304, respectively. The merger, linear-attention gates, `mtp.fc`, and the
original FP32 recurrent parameters remain untouched. Component removal still
applies first. Full model selects 317 MOSS or 253 Krea2 weights. Automatic
selects 309 MOSS or 253 Krea2 weights. Keep Text + image or Automatic for
visual references. Other text encoder families retain their existing rules.

Universal selects eligible FP32/FP16/BF16 `*.weight` matrices with both dimensions
at least 64. Validated native policies allow dimensions from 8. Default protections
preserve lookup tables, sensitive names, biases, buffers, convolutions and incompatible
shapes. Names/shapes are heuristics, not proof of module type. Preserved tensors
keep values/dtypes; metadata is retained subject to canonical layout adaptations.

**SenseNova-U1.6 8B MoT (Native rules)** detects the original sharded source and
the published BF16 checkpoints from SenseNova Native and Comfy-Org. Keep **Enable
layer protections** and **Model-specific layer protection** on to select only
the 588 attention and MLP weights in both Native recipes. The output head,
embeddings and other tensors retain source precision. Use **INT8 ConvRot** with
fixed group 256 for the Native INT8 layer and rotation settings, or **FP8 E4M3FN**
for the same layer selection with this converter's standard FP8 exporter.
Compatible U1.5 8B MoT checkpoints share the same tensor signature and also
select this policy. [Source and verification details](HF_LAYOUT_SOURCES.md#sensenova-u16-8b-mot)

The Forge Neo engine policies cover Iris 3B, Idol's denoiser, P-JiT 21K, PAN2
and its standalone text encoder, and Ming-Image Design. Iris-Z uses the
existing FLUX.2 policies. For P-JiT 21K **INT8 ConvRot**, enable **Dynamic ConvRot
groups** and set **ConvRot group size** to **64** to reproduce the reference
layer selection and rotation groups. For Iris Depth, select the `nynxz` BF16
repack. The Iris-Z Forge Neo engine supports the Small variant.
[Engine sources and verification details](HF_LAYOUT_SOURCES.md#forge-neo-model-engines)

### Protection controls

Keep **Enable layer protections** on unless deliberately testing its effects.
Turning the master switch off bypasses all preservation heuristics: lookups,
small matrices, custom keep rules, boundary blocks, attention preservation and
packed architecture probes. It also disables profile format recipes. This can
reduce quality or produce a structurally valid file that the target cannot run.
Tensor-type, storage, format-dimension and no-overwrite checks still apply.

With the master on:

- **General sensitive-layer protection** defaults on: name exclusions informed by
  comfy-model-tools and CTQ.
- **Model-specific layer protection** defaults on: applicable native/CTQ/StarNodes
  family rules are combined.
- **Use profile format overrides** defaults off: opt in to a recipe's per-layer
  formats instead of only the main format/preset/custom rules.
- **Extra protection for pruned models** defaults off, available only for recipes
  with extra rules and enabled model protection. It does not prune weights. The
  additional-preserved count excludes redundant matches.

Turning off the two name switches alone does not bypass lookup/type/shape or
loader-probe protections. Packed Flux input projections, for example, stay in
source precision when storage shape would mislead architecture detection. Turning
the master off bypasses that safeguard too.

### Presets and custom rules

The default **Attention precision** setting keeps the format assigned by the selected output and profile rules.
Other presets keep attention in source precision or use FP8 E4M3FN/INT8 ConvRot.
Fused attention/MLP projections use one format for the entire tensor.

**Keep first/last blocks** protects a count per numerically ordered transformer
stack. Zero disables it; a count exceeding a stack protects all of it. Protecting
every candidate fails rather than labelling an unchanged checkpoint quantized.

**Keep layers in original precision** accepts one full tensor-name, case-sensitive
glob per line, such as `*.mlp.down_proj.weight`. **Layer format overrides (JSON)**
accepts an ordered list:

```json
[
  {"pattern": "*.self_attn.k_proj.weight", "format": "int8_convrot"},
  {"pattern": "*.mlp.down_proj.weight", "format": "fp8_e4m3"}
]
```

Use a filename suffix from the format table, canonical format ID, or `preserve`.
Enabled protections win, followed by preserve globs, boundary blocks, the first
matching JSON rule, attention preset, enabled profile rules and the main format.
Rules cannot force unsupported tensor types/dimensions. Unmatched rules and blocked
overrides are reported. Filenames identify the main format; inspect details for mixtures.

### MiniMax H3 Compact W4/W6/INT8

Select **MiniMax H3 Compact W4/W6/INT8 (LokkenJP map)** under Conversion policy,
then enable **Use profile format overrides**. Keep **Enable layer protections**
and **Model-specific layer protection** on, the default **Attention precision** setting, zero
first/last-block keeps, and no custom keep/format rules for the exact map.
Use fixed **ConvRot group size 256**, with Dynamic off. **W4A8 ConvRot** is a
convenient main-format choice; the enabled recipe sets each target's actual format.
Choose Standard, Balanced or Thorough according to the existing optimization
settings. The profile remains manual and does not change automatic detection.

This reproduces the precision assignments from
[LokkenJP's ErosMax v1 Compact report](https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned/blob/3415250db9e2cb89b886f5375c1306fc933e215f/10Eros_Max_8stepTurbo_v1.0_hybrid_activation_learned_compact_w4w6int8_14.50gb.safetensors.quantization.json):
64 W4A8 and 122 W6A8 main matrices, plus 14 main and eight token-refiner INT8
ConvRot matrices. Other tensors retain their dtypes and values after canonical
layout adaptation. Exactly 50 main blocks and two refiner blocks are required;
the recipe fails on incompatible layouts instead of extrapolating indices.
Advanced settings can change assignments and are reported as a modified recipe.

With profile format overrides enabled, Compact stores W4A8/W6A8 group scales in
**FP8 E4M3**, with FP32 channel scales. Other recipes keep their existing FP32
group scales. Standard quantizes directly with the selected scale precision;
Balanced and Thorough fit and measure candidates on that same stored FP8 grid.
The converter never casts already optimized FP32 scales afterward.

Group scales are fractional multipliers read directly by the W4A8/W6A8 loader,
not Linear weights. INT8 ConvRot quantizes and rotates weight matrices; it is
not a replacement scale dtype. Both grouped weight formats already use ConvRot.
Quantizing the scale buffers to integers would need another scale and a different
loader contract, not just another per-module `comfy_quant` entry. Compact retains
FP8 scales to reduce storage while representing their varying fractional values;
FP32 scales are the existing higher-precision alternative in other recipes.

For the audited fused source, 1,141,604,352 group scales account for 4.57 decimal
GB in FP32 and 1.14 GB in FP8. Compact's planned payload is now approximately
**14.51 GB**, saving 3.42 GB versus its earlier FP32-scale implementation.
This excludes the safetensors header. Source FP32 folded biases/F64 buffers
remain intact; the result need not match the original artifact byte for byte.

The author's checkpoint also uses activation-calibrated learned weights, an
optimized W4 codebook and discrete polishing. This converter uses symmetric
codebook-free grids and data-free optimization. Matching the precision map
and scale storage does not reproduce learned values or generation quality.
The reference's 64 small W4 codebooks total only 4096 bytes; their purpose is
reconstruction quality rather than the multi-gigabyte size saving. See the author's
[technical overview](https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned/blob/3415250db9e2cb89b886f5375c1306fc933e215f/H3_EROSMAX_V1_TECHNICAL_OVERVIEW.md)
for the original method and source-specific evidence.

The HF adapter supports the audited rank-8 folded AdaLN variant in
`ibyteohdear/10Eros-Max-Transformer_8stepTURBO_v1.0_hybrid_VBVR_FUSED`.
Select its root component and `diffusion_pytorch_model` set; all five shards
form one input. It maps the timestep table, folded biases and QKV, and swaps
Diffusers SwiGLU halves from up/gate to native gate/up without executing
repository Python.
Earlier pruned-adapter exports retained the wrong SwiGLU half order and need
regeneration. Changing protection or quantization settings cannot repair them.
It retains FP32 folded biases and the F64 basis buffer. `adaln_basis` and
`adaln_mean` remain in the file for provenance/adapter use; the ordinary ComfyUI
model does not consume them. The existing **Extra protection for pruned models**
switch is unrelated and is unavailable for this recipe.

Actual source-header planning and ComfyUI constructor/shape checks passed, along
with synthetic mixed export and layer forwards on CPU/CUDA. Generation results for other MiniMax variants
and formats require separate verification.
The audited Forge installation has no MiniMax model detector; supported quantized
layers do not supply it.

### ConvRot groups

**ConvRot group size** supports 4/16/64/256/1024 for INT8 ConvRot and INT4 ConvRot.
Default: fixed 256. **Dynamic ConvRot groups** chooses the largest compatible group
per layer between the selected minimum and 1024. Minimum 256 does not recover width
1152; minimum 64 can. INT8 widths such as 4304 can use minimum 16. Actual groups/
counts appear in results/reports.

INT4 independently requires width divisible by 64. Grouped W3A8 through W6A8
use rotation groups of 256 and scale groups of 16. Other formats and original
precision ignore these controls.
Smaller/dynamic groups can make more matrices eligible but do not prove quality
improvement or bypass layer protections.

## Output paths and saved defaults

Local outputs default beside the source. HF diffusion/transformer/uncertain
components use Forge's diffusion directory. Both `text_encoder` and `text_encoders`,
including numbered variants, use its text-encoder directory. Configured external destinations are respected.
Retained HF inputs keep HF destination routing.

**Output path (optional)** accepts:

| Input | Result |
| --- | --- |
| Empty | Automatic destination and model/format filename |
| `custom.safetensors` | Explicit filename beside the local source |
| Absolute `.safetensors` filename | Exact file; parent must already exist |
| Existing folder, trailing `/` or `\`, or extensionless name | Folder, created if needed, with an automatic filename |
| `exports` | Folder under the Forge root |
| Relative path with directories | Resolved against the Forge root in the UI |

Automatic names replace a trailing BF16/FP16/FP32 token or append the format suffix.
HF names include repository/component identity. Automatic collisions receive
numeric suffixes, including report collisions. Occupied explicit destinations
and racing writers fail without replacement.

**Save converter defaults** at the end of Advanced options saves this tab's
preferences in Forge's `ui-config.json`. **Settings → Defaults → Apply** includes
them too. Restart the UI to apply them. Source folders/files, HF source identity
and conversion policy are excluded; policy always starts automatic. Format,
optimization, destination override, device, rules and remaining preferences are
retained. Other tabs' defaults are preserved.

## Disk space, memory and cancellation

The writer needs about twice the output payload in free temporary space, plus
the source. Before HF acquisition, missing source bytes and a conservative
two-times-source output/staging estimate are reserved, with a margin. Shared
volumes sum those requirements. Complete retained sources skip the source-sized
guess; the actual layer plan checks output/staging afterward. Pre-download guesses
can exceed what a particular quantized export needs.

A separate worker reads and writes large preserved tensors and BF16/FP16 casts
in batches of whole rows. A single wide row must still fit in memory.
Quantization also needs space for packed layer output, scales, intermediate
values and any optimizer state. Output size alone cannot predict peak memory.

UI jobs use Forge's temporary directory where possible. Empty settings use system
TEMP for requests/diagnostics and staging beside the output. Across filesystems,
staging explicitly falls back beside the output. Atomic no-overwrite publication
needs hard-link support, which some network/removable filesystems lack.

**Cancel** is cooperative: the in-flight operation finishes first. Downloads may
wait for a network timeout. Final writing/validation can take time without an
ETA. Completion requires a clean worker exit and cleanup. An error after output
publication can leave a valid checkpoint while the job is failed; read the result
before retrying.

The parent cleans job files after success/cancellation/worker crashes. If Forge
itself dies, converter-owned abandoned directories under its configured temporary
root can be removed at the next startup with Forge's startup temp cleanup enabled.
Parent/worker locks protect live jobs. Beside-output staging and unsupervised CLI
leftovers may need manual cleanup after confirming no converter uses them.
Retained HF sources are separate from temporary cleanup.

## Diagnostics and troubleshooting

**Diagnostic details → Preview conversion** shows the estimated size and a sample
of layer choices. The same checks run automatically during conversion.
**Prepare full JSON report** makes the complete preview or conversion report
available as a download. It includes per-layer formats, preservation reasons,
resolved settings, metrics, retentions and validation details.
Download it before starting another job. Forge retains up to eight completed
jobs across sessions in memory. Saved reports on disk are unaffected.

After updating the extension and restarting Forge, refresh any open Forge tabs.
An older page can send a button click to a different action on the restarted server.

The Status field shows disk flushing, validation and cleanup as separate steps.
Conversion reaches 100% after the worker has finished and temporary cleanup is
complete.

**Save detailed JSON report beside the checkpoint** retains details as
`<output>.report.json`; default is off. Report publication is separate from the
checkpoint. Report-write failure remains an error even if the checkpoint is saved.
Existing reports are never replaced.

| Symptom | Action |
| --- | --- |
| Missing/incompatible Prodigy | Install exactly 2.0.1 with the host interpreter, or explicitly choose AdamW/another mode. |
| Missing Kitchen API / unsupported format | Read the capability error and choose a supported format/environment. Do not replace host dependencies blindly. |
| No eligible weights | Check source linear weights and protection reasons. A convolution-only VAE is unsupported. |
| Output exists | Choose a new explicit filename or automatic naming. |
| Not enough disk | Free space on the source/output/staging volumes named in the message. |
| Out of memory | Unload the active Forge model, close other workloads, or use CPU where appropriate. CPU still needs RAM. |
| Model loads but generation fails | Check architecture/component support and protections; recreate from originals if packed dimension probes were quantized. |
| Windows `0xC0000005` | Native access violation: inspect last operation/diagnostics. The code alone does not establish OOM. |
| Cleanup/report failure after saving | The checkpoint may remain; inspect the result/path before retrying. |

For bug reports include extension revision, host/package versions, model repository/
revision or architecture, format/mode/device, settings, final error and diagnostic
tail. Review reports before sharing: they can include local paths and repository
identifiers. Do not post access tokens or model weights.

## Command-line use

Optional: run from the extension folder with the host interpreter. The tab does
not require JSON requests or CLI setup.

```powershell
# Activate the Forge Python environment before running these commands.
python -m model_converter.worker capabilities --device cuda
python -m model_converter.worker plan --request request.json
python -m model_converter.worker convert --request request.json --cancel-file cancel.flag
```

Example request with paths relative to the invocation directory:

```json
{
  "source": "models/model_bf16.safetensors",
  "output": "models/model_int8_convrot.safetensors",
  "profile": "auto",
  "format": "int8_convrot",
  "device": "auto",
  "allow_experimental": true,
  "save_report": true,
  "optimization_mode": "thorough",
  "optimization_optimizer": "adamw",
  "optimization_steps": null,
  "optimization_early_stop": true,
  "optimization_patience": 100,
  "optimization_min_delta": 0.001
}
```

Unlike the UI, the worker needs an explicit output filename and existing parent.
Relative directories use the invocation directory; bare local output filenames
remain source-relative. Format IDs: `float8_e4m3fn`, `float8_e5m2`,
`int8_tensorwise`, `int8_convrot`, `convrot_w4a4`, `w3a8_int8`, `asym_w4a8_int8`,
`w5a8_int8`, `w6a8_int8`,
`nvfp4`, `mxfp8`, `bf16`, `fp16`, `original`, `repack`.

Mode IDs: `standard`, `balanced`, `thorough`; optimizer IDs: `adamw`, `prodigy`.
Omitted/null steps mean 2000; numeric zero is rejected unlike the UI sentinel.
Use `optimization_use_speed` for SPEED and `optimization_seed` for seed. API gain
is a fraction: 0.001 means 0.1 percent. Additional fields are declared in
[Request](../model_converter/core.py).

HF requests set `source_kind: "huggingface"`, `hf_repo`, `hf_revision`,
`hf_component` (empty for root), `hf_set`, an application-owned `hf_cache_dir`,
and `hf_keep`. An explicit output path remains required.

Stdout is JSON lines, diagnostics use stderr. Exit codes: 0 success, 1 failure,
2 cancellation. Create the cancellation file to cancel; remove it before reusing
that path for another job.
