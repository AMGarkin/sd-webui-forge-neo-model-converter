"""Projection selections for independently audited Forge Neo model engines."""

from typing import NamedTuple


class EngineProfile(NamedTuple):
    label: str
    description: str
    anchors: tuple[str, ...]
    projections: str


MING = "ming-image-design"
PAN2_TEXT = "pan2-text-encoder"
IRIS_Z_ANCHOR = "modality_in.weight"
PROFILES = {
    "iris-3b": EngineProfile(
        "Iris 3B", "Convert trunk and selected pixel-stage projections. Preserve conditioning and the pixel MLP.",
        ("s_embedder.proj.weight", "pixel_embedder.proj.weight", "y_pos_embedding", "blocks.0.attn.q_proj_x.weight"),
        r"(?:blocks\.\d+\.(?:attn\.(?:[qkv]_proj|proj)_[xy]|attn_gate(?:_[xy])?|attn_proj|[qkv]_proj|mlp(?:_[xy])?\.w[123])"
        r"|pixel_blocks\.\d+\.(?:adaln|attn\.(?:proj|qkv)|compress|expand))\.weight",
    ),
    "idol-denoiser": EngineProfile(
        "Idol denoiser", "Convert main-block attention and MLP. Preserve camera, conditioning, refiners and repository layers.",
        ("cam_out_layer.weight", "cam_refiner.mlp.0.weight", "noise_refiner.0.attn.qkv.weight", "context_refiner.0.norm1.weight"),
        r"blocks\.\d+\.(?:attn\.(?:qkv|out)|mlp\.mlp\.[02])\.weight",
    ),
    "pjit-21k": EngineProfile(
        "P-JiT 21K", "Convert block and refiner attention/MLP. For the published INT8 layer groups, set ConvRot to Dynamic with minimum 64.",
        ("patch_embed.proj1.weight", "image_refiner.0.adaln_up.weight", "text_refiner.0.adaln_up.weight", "head.modulation"),
        r"(?:blocks|image_refiner|text_refiner)\.\d+\.(?:attn\.[kqvo]|ffn\.w(?:13|2))\.weight",
    ),
    "pan2": EngineProfile(
        "PAN2 transformer", "Convert main joint-attention and feed-forward projections. Preserve the context refiner and conditioning.",
        ("transformer_blocks.0.scale_shift_table_context", "context_refiner.0.attn.to_q.weight", "x_embedder.weight"),
        r"transformer_blocks\.\d+\.(?:attn\.(?:to_[qkv]|add_[qkv]_proj|to_out\.0|to_add_out)|ff(?:_context)?\.net\.(?:0\.proj|2))\.weight",
    ),
    PAN2_TEXT: EngineProfile(
        "PAN2 text encoder (Qwen3.5 9B)", "Convert the standalone language model's attention and MLP. Preserve embeddings, linear-attention gates and recurrent parameters.",
        ("embed_tokens.weight", "layers.0.linear_attn.in_proj_qkv.weight", "layers.31.self_attn.q_proj.weight", "norm.weight"),
        r"layers\.\d+\.(?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)|self_attn\.[kqvo]_proj|mlp\.(?:down|gate|up)_proj)\.weight",
    ),
    MING: EngineProfile(
        "Ming-Image Design (Comfy-Org)", "Convert fused attention, feed-forward and block modulation following the published INT8 checkpoint.",
        ("x_embedder.weight", "cap_embedder.1.weight", "noise_refiner.0.attention.k_norm.weight", "layers.29.attention.qkv.weight"),
        r"(?:layers|noise_refiner|context_refiner)\.\d+\.(?:attention\.(?:qkv|out)|feed_forward\.w[123]|adaLN_modulation\.0)\.weight",
    ),
}


def is_ming_design(tensors):
    """Identify an audited Ming component design from its tensor keys."""
    if any(name in tensors for name in ("cap_pad_token", "x_pad_token", "dec_net.cond_embed.weight", "siglip_embedder.0.weight")):
        return False
    return (tensors.get("cap_embedder.1.weight", {}).get("shape") == [3840, 2560]
            and any(tensors.get(name, {}).get("shape") == [3840, 64]
                    for name in ("all_x_embedder.2-1.weight", "x_embedder.weight")))


def matches(profile, tensors):
    """Check the tensor signature for an engine-specific profile."""
    if not all(name in tensors for name in PROFILES[profile].anchors):
        return False
    if profile == MING:
        return is_ming_design(tensors)
    if profile == PAN2_TEXT:
        return tensors["embed_tokens.weight"].get("shape") == [248320, 4096]
    return True
