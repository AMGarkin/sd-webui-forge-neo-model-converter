"""SenseNova 8B MoT layout and the published U1.6 Native layer selection."""

import re


PROFILE = "sensenova-u1.6-8b-mot"
_BLOCK_COUNT = 42
_BLOCK_INDICES = "|".join(map(str, range(_BLOCK_COUNT)))
PROJECTIONS = re.compile(
    rf"language_model\.model\.layers\.(?:{_BLOCK_INDICES})\."
    r"(?:mlp(?:_mot_gen)?\.(?:down|gate|up)_proj|self_attn\.[kqvo]_proj(?:_mot_gen)?)\.weight$"
)
_ANCHOR_SHAPES = {
    "language_model.model.embed_tokens.weight": [151936, 4096],
    "language_model.lm_head.weight": [151936, 4096],
    "vision_model.embeddings.patch_embedding.weight": [1024, 3, 16, 16],
    "fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight": [1024, 3, 16, 16],
    "fm_modules.fm_head.conv2.weight": [192, 256, 3, 3],
}


def matches_layout(tensors):
    """Check the complete SenseNova tensor signature required by the native recipe."""
    return (all(tensors.get(name, {}).get("shape") == shape for name, shape in _ANCHOR_SHAPES.items())
            and sum(bool(PROJECTIONS.fullmatch(name)) for name in tensors) == _BLOCK_COUNT * 14)
