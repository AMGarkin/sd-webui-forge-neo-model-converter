# Additional HF/Diffusers layout sources

## Forge Neo model engines

The following policies were checked against public safetensors headers and the
engine source. Header checks and conversion plans cover tensor selection and
storage shapes. Full checkpoint loading and generation were not exercised.

| Model | Source and policy decision |
| --- | --- |
| Iris 3B | Base, Turbo and full Upscaler from [Speridlabs](https://huggingface.co/speridlabs/iris-3b/tree/adc05b909fb05d4276d26aae5a52b36406b2ef26) and the unquantized Base/Depth from [nynxz](https://huggingface.co/nynxz/iris-3b/tree/1a49f7b495f1a99e41a898d94caccbcf74d8414c) use the 639-tensor Iris layout. The policy selects the same 276 names as the nynxz INT8 reference. Its INT8 release pads the trunk SwiGLU width from 6826 to 6912. The converter retains 32 incompatible down projections in source precision for ConvRot and leaves the original width intact. The original Depth file has an additional input channel and a separate output reducer. The nynxz BF16 Depth repack folds these changes into the normal layout and supplies the `iris_task=depth` marker used by the [Iris engine](https://github.com/eduardoabreu81/iris-3b-forge-neo/tree/28bd0ed2226085ba89a453c5481cd6212634aab6). |
| Iris-Z | Both sharded variants from [Speridlabs](https://huggingface.co/speridlabs/iris-z/tree/5d35ec0d3ebd55b7438cdaed93457a7231d6711f) retain the FLUX.2 layout with an extra `modality_in` embedding. Reuse the FLUX.2 profiles and keep that lookup in source precision. The existing profiles protect the 16 double-stream text-attention matrices that [Eddie's 112-layer Small build](https://huggingface.co/eduardoabreu81/iris-z-small-quantized/tree/1ab564894bff3ce695e47291bb7c2ed1f5f7b175) quantizes. Small is Klein 9B-based. Big is Dev-based and requires the Mistral encoder that the [Iris-Z engine](https://github.com/eduardoabreu81/iris-z-forge-neo/tree/20ad92044fb6a0d9b24d2e0b6b1c45709c5b3989) cannot load. |
| Idol | [Speridlabs](https://huggingface.co/speridlabs/idol/tree/2731c2291fc65a797c5cb627a5e5526fc1490902) and [Comfy-Org](https://huggingface.co/Comfy-Org/Idol/tree/e907d8dca6c465735eaf4ce9b3a3c2c6401d5705) denoiser shapes match for 559 keys. The SDK additionally stores `pos_pe`, which the [Idol engine](https://github.com/eduardoabreu81/idol-forge-neo/tree/b994b19715c3b95d2e97c5727c9bf93a3161c083) discards and rebuilds. The conservative policy covers 96 main-block attention and MLP matrices. Decoders, vision encoder and background removal are separate components. |
| P-JiT 21K | [Linum AI](https://huggingface.co/Linum-AI/pjit-21k/tree/251725ad9a0618f0a4ba3cdf4a488d35312be352) and the [ComfyUI repack](https://huggingface.co/PedroMarinhoDev/P-JiT-21K-ComfyUI/tree/d7739edec30f3e0ad816311fb5b9e68321cc7ecd) share 538 tensor names and shapes. Dynamic ConvRot with minimum 64 matches all 156 INT8 assignments, 130 at group 64 and 26 at 256. The [P-JiT engine](https://github.com/eduardoabreu81/pjit-21k-forge-neo/tree/87e70632c01b1e82141491b1a022d51046497a19) reads text and timestep input widths from raw projection shapes. Those projections stay unquantized in the profile. |
| PAN2 | The [IFM shards](https://huggingface.co/IFM/PAN2/tree/82f54c6cea3e20a9c451b61d7360016e5970503d) and [Comfy-Org BF16](https://huggingface.co/Comfy-Org/PAN2/tree/a97db318eab044a42abba9841b16b308078c6db2) share all 1,418 transformer tensor names and shapes. The transformer policy selects the same 528 matrices as the INT8 release with the standard group 256. It retains the timestep MLP and original modulation width used by the [PAN2 engine](https://github.com/eduardoabreu81/pan2-forge-neo/tree/49bf829ea341e61059779e1a445e06d262ae49b4). The Comfy-Org INT8 file also folds timestep conditioning into `adaln_t_table` and narrower modulation weights. The separate IFM text-only Qwen3.5 9B policy matches the 200 quantized language-block projections in the Comfy-Org VLM reference. |
| Ming-Image 0.1 Design | The [original transformer](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design/tree/c57c49689d12ef7d4e24a170014f1dc43d3ce258) and [Comfy-Org BF16](https://huggingface.co/Comfy-Org/Ming-Image/tree/a9c56d4ca8f91013ed55b698fa43197856769a39) have 519 split-layout tensors. The existing lazy Z-Image mapping produces the 451 fused names and shapes of the INT8 reference, with the 202 quantized matrices in the same locations. Metadata identifies `ming_image` to the [ComfyUI detector](https://github.com/Comfy-Org/ComfyUI/blob/3b4c0b0e457cf0a51cf3038e0a6750d8f96ce251/comfy/model_detection.py) used by [Project Invisible Ming Image](https://github.com/mishrasiddharth08/Project-Invisible-Ming-Image/tree/a1a59158bf68a6366932b78c394edd83bd374f1e). The reference also stores optional attention backend records. Use the released Ling encoder and VAE. The Ling encoder has separate original components and its INT8 reference includes rank-3 expert banks. |

## SenseNova U1.6 8B MoT

The original `sensenova/SenseNova-U1.6-8B-MoT` at
`e90ed88a9645ce5a416f70c1322103db70377dfe`, the consolidated SenseNova Native BF16
at `9b9c8ff526211695daa654342a566c945a1e7b10`, and the Comfy-Org BF16 at
`1945bcc8fbd56b9ed09aee3e207ea269ad64858d` share all 1,116 tensor names, shapes
and dtypes. The adapter retains those keys. The U1.5 8B MoT headers have the
same names and shapes, so this signature identifies the layout rather than a
specific release of the weights.

Both Native JSONs list the same 14 projections per block across 42 blocks. The
INT8 JSON specifies rotation group 256 throughout. The profile implements that
shared layer selection with the existing model-protection control. Export
format, rotation settings and user precision rules remain configurable. Native
FP8 uses per-output-channel scales. The converter writes its standard scalar
FP8 scale and ComfyUI metadata. The Comfy-Org INT8 release additionally quantizes
the language model head and token embedding. The profile preserves both as in
the Native recipes. This evidence covers layout and selection. Full-model
loading and generation remain unverified.

[Native FP8 recipe](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native/blob/9b9c8ff526211695daa654342a566c945a1e7b10/SenseNova-U1.6-FP8-E4M3FN-W8A8.quantization_config.json) ·
[Native INT8 recipe](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native/blob/9b9c8ff526211695daa654342a566c945a1e7b10/SenseNova-U1.6-INT8-ConvRot-W8A8.quantization_config.json) ·
[SenseNova Native license](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-Native/blob/9b9c8ff526211695daa654342a566c945a1e7b10/LICENSE) ·
[Comfy-Org checkpoints](https://huggingface.co/Comfy-Org/SenseNova-U1/tree/1945bcc8fbd56b9ed09aee3e207ea269ad64858d/checkpoints)

## Fibo 2.0 and RMBG-3.0 (2026-11-27)

The original `briaai/Fibo-2.0-dev` (`b01e5a34a0a9540c65f585c2c281535deabac16d`),
`briaai/Fibo-2.0-edit-turbo` (`f14db8d1c94a314a5cb803d2fafb9db5664e1ddc`),
and `briaai/RMBG-3.0` (`87330e3f87d9d856a21453e5acd120219984a66b`) headers
share the same transformer namespace and shapes. The adapter assembles Q/K/V
for block self-attention and K/V for the other attention modules in projection
order. It retains the original separate MLP matrices and width 9536. ComfyUI
commit `7c78b5641ab2d6cb7f7766a183a8a43a59de0a8b` detects the split-MLP
configuration and its meta constructor matches all 682 keys and shapes in
each mapped checkpoint. The independent mapping uses the existing lazy tensor
recipes. No upstream source code or weight values are bundled.

The published fused RMBG checkpoints in `briaai/RMBG-3.0-Comfy` at
`63880aa074782b09e7ae17184960dfd6de70ab85` have width 9728 after padding.
The bundled Star RMBG policy selects the same 215 matrix names as the INT8
ConvRot records when planned against the matching published BF16 header.
The source adapter retains the split storage. This is structural and
selection evidence. Full-model loading and generation were not exercised.

## MiniMax H3 pruned ErosMax adapter (2026-11-24)

Source repository: `ibyteohdear/10Eros-Max-Transformer_8stepTURBO_v1.0_hybrid_VBVR_FUSED`,
commit `9c0c2f88016fd1cc06c94e6e47da4fc225f767c3`. Audited root `config.json`,
all five safetensors headers and `modeling_minimax_h3_pruned.py` as text only.
No remote Python was imported/executed or copied into production. The independently
authored adapter renames the already folded timestep table/biases, fuses Q/K/V
and swaps Diffusers up/gate MLP halves to native gate/up. The `_10eros` ordering
flag describes provenance and does not override stored Diffusers layout. The
owner's actual source/export/reference row comparisons exposed and corrected
the earlier erroneous no-swap interpretation. FP32/F64 buffers retain source
dtypes. Both `adaln_basis` and `adaln_mean` remain, although ordinary ComfyUI does
not consume them. The source's baked LoRA and timestep approximation are retained;
the converter does not merge another LoRA or reconstruct the removed timestep MLP.

Target: ComfyUI `2fcb6cef9ab1b6dc556b7cff1765a0724ad5e884`,
`comfy/model_detection.py` and `comfy/ldm/minimax/model.py` native
`adaln_t_table` path, with `apply_silu=False` and FP32 folded-bias projection.
The source computes a BF16 projection followed by FP32 bias addition; the target
curve projection computes in FP32, so bitwise source-forward parity is not claimed.
Meta constructor/shape agreement, sampled synthetic expressions and quantized
layer forwards are distinct from populated full-model loading/generation.
The owner subsequently confirms ComfyUI video generation with the repaired ErosMax
INT8 file and a fresh conversion after the SwiGLU fix. The fresh run's exact
settings were not supplied; this does not verify all formats or MiniMax variants.
The audited Forge `a057d9ede903eb51c38ceb20e186b6841665d250` has no MiniMax detector.

Separate precision-map reference: LokkenJP/TenEros_Max_optimized_learned at
`3415250db9e2cb89b886f5375c1306fc933e215f`, the ErosMax v1 Compact assembly report
and technical overview. The new profile implements the 208 published assignments
as facts; no upstream converter/learner Python, weights or activation data are
copied. The reference weights remain subject to their upstream MiniMax license.
Compact now uses FP8 group scales and FP32 channel scales, matching the
reference's scale storage precision. Its symmetric codebook-free grids still
differ from the reference learned W4 codebook. This map is not its activation
learner or allocator and does not inherit its generation evidence.

Updated: 2026-11-21. The new assembly/read/transport code is independently
implemented. No upstream converter Python is executed or imported in production.
The separate bundled Comfy contract tables retain their GPL notice and license in
`COMFY_LAYOUT_NOTICE.md` and `COMFY_LAYOUT_LICENSE.md`.

## Executable target and constructor references

Revalidation used installed Forge Neo commit
`5998fb39ea347dfe3a72a8ec88a971e909ed8738` and ComfyUI commit
`860a7fdc7772bcb53f74a675d0592d89f94fa265`, with installed Diffusers **0.39.0**.
No host dependencies were installed or upgraded. Target contracts were inspected
in ComfyUI's `comfy/ldm/{hunyuan_video,genmo,lumina,lightricks,hidream,chroma,cosmos,wan,ernie,ideogram4,krea2}`,
`comfy/model_detection.py`, and the corresponding Forge loader/detector modules.

- ComfyUI target snapshot: https://github.com/Comfy-Org/ComfyUI/tree/860a7fdc7772bcb53f74a675d0592d89f94fa265/comfy/ldm
- Forge target snapshot: https://github.com/Haoming02/sd-webui-forge-classic/tree/5998fb39ea347dfe3a72a8ec88a971e909ed8738
- Diffusers upstream audit `a3608b512ed7248499a44c61d954965ed9bdae4d`:
  https://github.com/huggingface/diffusers/tree/a3608b512ed7248499a44c61d954965ed9bdae4d/scripts
  (`convert_ltx2_to_diffusers.py`, `convert_cosmos_to_diffusers.py`,
  `convert_wan_to_diffusers.py`, including the Wan Animate fixed antialias kernel).
- MiniMax newer conversion audit `f53d552036a0d1bd5570782a39cd40cfabf112bc`:
  https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/scripts/convert_minimax_h3_to_diffusers.py

Diffusers is Apache-2.0; the installed host code retains its own licenses. Reading
these implementations establishes names, permutations and persistent-state
contracts; it is not copying their conversion algorithms into this project.

## Immutable model header references

The read-only audits used bounded headers/configs, not full-size weights. The
commits below identify the inspected sources; they do not establish generation.

| Repository | Audited commit |
| --- | --- |
| ACE-Step/ACE-Step-v1-3.5B | `82cd0d7b6322bd28cd4e830fe675ddb6180ce36c` |
| circlestone-labs/Anima | `6e0b2da2112573380abfb6a1435a60a994b254f2` |
| Boogu/Boogu-Image-0.1-Base | `334ad7e5c6343d33308b306127e047b133e86926` |
| baidu/ERNIE-Image | `5346b31d68c9c23758ba56ef8be5e9dc174c7f99` |
| inclusionAI/Ming-Image-0.1-Design | `c57c49689d12ef7d4e24a170014f1dc43d3ce258` |
| MiniMaxAI/MiniMax-H3 | `0919fb684102ef115126612f3fbb84d1027e7317` |
| MiniMaxAI/MiniMax-H3-Image | `8ced60068623def5b74b4d10558117cb61d6482d` |
| m-a-p/YuE2-3B | `8f24312f187763b9854adeec87e437e2b03bbff1` |
| Qwen/Qwen-Image-2.1 | `d26bb61231c349cf6b7896fa83353113880e1ba3` |
| lodestones/Chroma1-Radiance | `82d788e482ddcd8b0498952f446307ad0c96c953` |
| Comfy-Org/Fibo-2.0 | `4742d4bec410034142c8e65559e5f00c6f29eccb` |
| Comfy-Org/SeedVR2 | `df48879708206a403d2a61acd55578c2e80fd233` |
| Comfy-Org/MiniMax-H3-Image | `0bb149f51e3156ed4b90dd45d5620346bfe1df8f` |

Four 32-byte payload samples from original MiniMax H3 Image and its canonical
checkpoint confirmed the head-interleaved QKV row permutation. They do not
establish whole-file equality.
Image variants require their original PDD sigma schedule in `pdd_config.json`;
the converter validates and embeds it as target transformer config metadata.

Original Fibo, FLUX.3, Ideogram and Krea weight-header requests in this audit
returned HTTP 403. This is an access/evidence limit, not a successful conversion.
Fibo's public canonical header and Ideogram/Krea real constructor contracts were
checked separately; FLUX.3 alternate-key conversion remains unverified.

No model weights or repository Python from these publishers are redistributed.
Names/configuration facts and measured contract evidence do not grant model-use
rights or establish visual quality, acceleration or full-pipeline compatibility.
