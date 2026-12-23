"""Adapt licensed StarNodes profile data without importing its converter code."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

from .profiles import universal_selection
from .formats import GROUPED_INT8_BITS


SOURCE_URL = "https://github.com/Starnodes2024/comfyui-starnodes-modelconverter"
SOURCE_COMMIT = "b3852dae4383520c8c9aa2003795edf525d097fe"
SOURCE_SHA256 = "d45f7e607accafe43bc02fad6d23cc3d7259dc30cf63f01dabecf7257e4d6254"
STAR_REFRESH_SOURCE = ("28290f43f958e4e09897005b1cdd325a27b84b9a",
                       "f843cd315a00e5d0ffcf7002795983249a4edb0f95e87a09312cc83b9f04c813")
STAR_BONSAI_SOURCE = ("cd91a8f05236e7b280752047f81feae02261d546",
                      "3884ec0686ec0d9dad871f3be477291ef6e7959b53457b6cbf5f04c9d1019b46")
RECIPE_SOURCES = {
    "Bonsai Image 4B": STAR_BONSAI_SOURCE,
    "RMBG-3.0": ("1810656675b0bc7872a29ee25377f3a7a6414d3c",
                 "d91f93f9ef3bb483abe2e276a3c1d64190b7301a634fd5f03d69eacad854e5f6"),
    **dict.fromkeys(("KandinskyImageSR", "Text-Encoder HQ", "Text-Encoder MaxQ"), STAR_REFRESH_SOURCE),
    "Ideogram-4.6": ("584bd2a00fe886b75fc9324177a8d5710a27a571",
                     "096bf0539dd7e7b223191737bf7e67aa98959fc62e4c93a7bb1c5e48ab08c74a"),
}
KANDINSKY_BLOCK_PROJECTION = re.compile(
    r"(?:model\.diffusion_model\.|diffusion_model\.)?visual_transformer_blocks\.\d+\."
    r"(?:self_attention\.(?:to_query|to_key|to_value|out_layer)|feed_forward\.(?:in_layer|out_layer))\.weight")


@lru_cache(maxsize=1)
def catalog_data():
    """Load the bundled Star profiles and compute their file digest."""
    raw = Path(__file__).with_name("starnodes_models.json").read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def catalog_choices():
    """List available Star recipes for profile selection."""
    data, _ = catalog_data()
    return [(f"Star: {name}", "star:" + name) for name in sorted(data["models"], key=str.casefold)]


def catalog_description(profile):
    """Describe the protection policy for a Star profile."""
    recipe = CatalogProfile(profile)
    scope = (" This variant changes MLP protection for W4A8/W6A8; other formats can match the base profile."
             if recipe.name == "Flux 2 Tight" else "")
    return (f"{recipe.name}: reference protection rules for this model family. "
            "Matching CTQ/Star protections and profile format recipes can be enabled below. Protected layers retain their original precision; "
            "custom rules can refine eligible layers. No architecture/key remapping is performed." + scope)


def qwen_recipe(tensors):
    """Limit the Star embedding exception to audited Comfy-Org encoder layouts."""
    root = "model.language_model."
    shape = tensors.get(root + "embed_tokens.weight", {}).get("shape")
    if shape == [248320, 4096] and root + "layers.0.linear_attn.A_log" in tensors:
        count, variant = 32, "Qwen3.5 9B"
    elif shape == [151936, 2560] and "model.visual.deepstack_merger_list.0.norm.weight" in tensors:
        count, variant = 36, "Qwen3-VL 4B"
    else:
        return None
    if (root + f"layers.{count}.input_layernorm.weight" not in tensors
            and all(root + f"layers.{i}.input_layernorm.weight" in tensors for i in range(count))):
        return variant
    return None


class CatalogProfile:
    def __init__(self, profile, pruned=False, *, tensors=(), qwen=None):
        """Load a Star recipe and resolve an applicable checkpoint variant."""
        data, self.catalog_hash = catalog_data()
        self.name = profile.removeprefix("star:")
        if self.name not in data["models"]:
            raise ValueError(f"Unknown Star model profile: {self.name}")
        self.recipe = {**data["default"], **data["models"][self.name]}
        self.variant = qwen
        if qwen:
            self.recipe.update(data["qwen_text"])
        if self.name == "Text-Encoder" and tensors:
            for variant in self.recipe.get("variants", ()):
                if (all(any(token in key for key in tensors) for token in variant["when_has"])
                        and not any(token in key for key in tensors for token in variant["when_missing"])):
                    self.variant = qwen or "Qwen3-VL"
                    if qwen:
                        self.recipe["int8_convrot_layers"] = variant["int8_convrot_layers"]
                    self.recipe["blacklist"] = list(dict.fromkeys([*self.recipe["blacklist"], *variant["blacklist_add"]]))
                    break
        self.pruned = pruned
        self.overrides = (
            ("force_int8_layers", "int8_tensorwise"),
            ("int4_convrot_layers", "convrot_w4a4"),
            ("int8_convrot_layers", "int8_convrot"),
            ("fp8_layers", "float8_e4m3fn"),
        )

    def protection(self, name, format=None):
        """Return the first matching protection rule for a tensor."""
        fields = ["blacklist", "keep_fp32", "keep_fp16"]
        if self.pruned:
            fields.append("pruned_extra_blacklist")
        if format in GROUPED_INT8_BITS:
            fields.extend(("w4a8_blacklist", "w4a8_keep_fp32", "w4a8_keep_fp16"))
        for field in fields:
            for token in self.recipe.get(field, []):
                # Upstream uses case-sensitive literal substring matching, not
                # globs. Keep that contract for imported protection patterns.
                if token in name:
                    return f"Star {self.name} preserves original precision: {field} matches {token}"
        if self.name == "KandinskyImageSR" and not KANDINSKY_BLOCK_PROJECTION.fullmatch(name):
            return f"Star {self.name} preserves tensors outside the six visual block projections"
        return None

    def selection(self, name, spec):
        """Apply recipe protection and check general matrix eligibility."""
        reason = self.protection(name)
        if reason:
            return False, reason
        return universal_selection(name, spec, "float8_e4m3fn", protect_general=not self.internal_output(name))

    def internal_output(self, name):
        """Identify Kandinsky block projections exempt from the general output-boundary rule."""
        return (self.name == "KandinskyImageSR" and name.endswith(".out_layer.weight")
                and KANDINSKY_BLOCK_PROJECTION.fullmatch(name) is not None)

    def format_override(self, name, format):
        """Resolve the first applicable format override."""
        for field, target in self.overrides:
            for token in self.recipe.get(field, []):
                if token in name:
                    return target, f"Star {self.name} format rule: {field} matches {token} -> {target}"
        return format, None

    def check_format(self, format):
        """Reject export formats incompatible with the selected recipe."""
        if format == "nvfp4":
            if self.name == "SDXL (Not NVFP4)":
                raise ValueError("The Star SDXL profile excludes NVFP4; select another supported format")
            if self.recipe.get("nvfp4_group_size") not in (None, 16):
                raise ValueError("This Star recipe requires an unsupported NVFP4 group size")

    def details(self, tensors):
        """Report recipe provenance and matching rule counts."""
        protection_fields = ("blacklist", "keep_fp32", "keep_fp16", "pruned_extra_blacklist",
                             "w4a8_blacklist", "w4a8_keep_fp32", "w4a8_keep_fp16")
        fields = (*protection_fields, *(field for field, _ in self.overrides))
        matches = {field: {token: sum(token in name for name in tensors)
                          for token in self.recipe.get(field, [])} for field in fields}
        variant_source = STAR_BONSAI_SOURCE if self.variant in ("Qwen3.5 9B", "Qwen3-VL 4B") else STAR_REFRESH_SOURCE
        commit, source_hash = RECIPE_SOURCES.get(self.name, (SOURCE_COMMIT, SOURCE_SHA256))
        return {"name": self.name, "source": SOURCE_URL, "commit": commit,
                "source_sha256": source_hash, "catalog_sha256": self.catalog_hash, "license": "MIT; see docs/STARNODES_LICENSE.md",
                "variant": self.variant,
                "variant_source_commit": variant_source[0] if self.variant else None,
                "variant_source_sha256": variant_source[1] if self.variant else None,
                "pruned_extra_protection": self.pruned, "pattern_matches": matches,
                "matching": "case-sensitive literal substring (upstream semantics)",
                "dtype_hints": "keep_fp16/keep_fp32 preserve source precision; no implicit casting",
                "eligibility": "additional Universal exclusions and dimension-anchor safety remain enforced",
                "verification": "profile rule engine tested; full-model validation is separate"}

    def notes(self, tensors):
        """Describe applicable recipe adaptations and unmatched patterns."""
        notes = []
        if not any(self.protection(name) for name in tensors):
            notes.append(f"Star {self.name}: no protection patterns matched; check that the selected family matches the checkpoint tensor names.")
        if any(self.recipe.get(field) for field in ("keep_fp16", "keep_fp32", "w4a8_keep_fp16", "w4a8_keep_fp32")):
            notes.append("Star profile precision hints retain source dtypes; protected tensors are not implicitly cast to FP16/FP32.")
        if self.recipe.get("awq_prescale_layers") or self.recipe.get("awq_w4a16_layers"):
            notes.append("This Star profile also describes AWQ controls; AWQ is not an implemented target and its prescaling is not applied.")
        if "int4_tensorwise" in self.name:
            notes.append("The reference profile name mentions experimental tensorwise INT4; only its protection rules are used. The output uses the selected supported format, not a tensorwise INT4 exporter.")
        return notes
