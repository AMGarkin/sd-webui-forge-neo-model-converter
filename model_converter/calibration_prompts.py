"""Bounded, public text samples for encoder calibration."""

import json
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlsplit


DEFAULT_DATASET = "https://huggingface.co/datasets/Lakonik/t2i-prompts-3m"
DATASET_VIEWER = "https://datasets-server.huggingface.co"
EXAMPLE_SOURCES = [("Built-in image prompts", "builtin"), ("Hugging Face dataset", "hf"),
                   ("My prompts", "custom")]
SAMPLE_COUNT = 32
VIEWER_ROWS = 64
MAX_RESPONSE_BYTES = 8 * 1024**2
MAX_EXCERPT_CHARS = 512


def _dataset_locator(value):
    """Parse a Hugging Face dataset identifier and optional viewer selections."""
    value = (value or "").strip()
    config = split = column = None
    if "://" in value:
        url = urlsplit(value)
        if url.scheme != "https" or url.netloc.casefold() != "huggingface.co":
            raise ValueError("Enter a public https://huggingface.co/datasets/… URL or a dataset ID.")
        match = re.fullmatch(r"/datasets/([^/]+/[^/]+?)(?:/viewer/([^/]+)/([^/]+))?/?", url.path)
        if not match:
            raise ValueError("Use a Hugging Face dataset page or its Data Studio viewer URL.")
        value, config, split = match.groups()
        query = parse_qs(url.query)
        config = query.get("config", [unquote(config) if config else None])[0]
        split = query.get("split", [unquote(split) if split else None])[0]
        column = query.get("column", [None])[0]
    if not re.fullmatch(r"[\w.-]{1,96}(?:/[\w.-]{1,96})?", value, flags=re.ASCII):
        raise ValueError("Enter a Hugging Face dataset ID such as Lakonik/t2i-prompts-3m.")
    return value, config, split, column


def _viewer(endpoint, parameters):
    """Fetch and decode a bounded response from the dataset viewer."""
    import requests

    try:
        with requests.get(f"{DATASET_VIEWER}/{endpoint}", params=parameters, stream=True,
                          timeout=(8, 15), allow_redirects=False) as response:
            if response.status_code != 200:
                raise ValueError(f"Hugging Face Dataset Viewer returned HTTP {response.status_code}. "
                                 "Use a public dataset with a working Data Studio preview.")
            data = bytearray()
            for chunk in response.iter_content(65536):
                data.extend(chunk)
                if len(data) > MAX_RESPONSE_BYTES:
                    raise ValueError("Hugging Face Dataset Viewer response exceeds the calibration size limit.")
        value = json.loads(data)
    except (requests.RequestException, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Could not read a public Hugging Face dataset sample.") from error
    if not isinstance(value, dict):
        raise ValueError("Unexpected response from Hugging Face Dataset Viewer.")
    return value


def dataset_examples(locator):
    """Sample text excerpts and record their source rows."""
    dataset, config, split, column = _dataset_locator(locator)
    items = _viewer("splits", {"dataset": dataset}).get("splits", [])
    splits = {(item["config"], item["split"]) for item in items
              if isinstance(item, dict) and isinstance(item.get("config"), str) and isinstance(item.get("split"), str)
              and (config is None or item["config"] == config) and (split is None or item["split"] == split)}
    if not splits:
        raise ValueError(f"No ready Dataset Viewer split matches {dataset}.")
    if config is None and any(pair[0] == "default" for pair in splits):
        splits = {pair for pair in splits if pair[0] == "default"}
    if split is None and any(pair[1] == "train" for pair in splits):
        splits = {pair for pair in splits if pair[1] == "train"}
    if len(splits) != 1:
        raise ValueError("The dataset has several matching splits. Paste the Data Studio URL for a specific split.")
    config, split = splits.pop()
    sample = _viewer("rows", {"dataset": dataset, "config": config, "split": split, "offset": 0, "length": VIEWER_ROWS})
    fields = [feature["name"] for feature in sample.get("features", [])
              if isinstance(feature, dict) and isinstance(feature.get("name"), str)
              and isinstance(feature.get("type"), dict) and feature["type"].get("dtype") in ("string", "large_string")]
    if column is None:
        column = next((field for field in ("text", "prompt", "caption") if field in fields),
                      fields[0] if len(fields) == 1 else None)
    if column not in fields:
        raise ValueError("Choose a string column by adding ?column=NAME to the dataset URL.")
    examples = {}
    for row in sample.get("rows", []):
        raw = row.get("row", {}).get(column)
        if isinstance(raw, str):
            excerpt = " ".join(raw.split())[:MAX_EXCERPT_CHARS].strip()
            if excerpt:
                examples.setdefault(excerpt, row["row_idx"])
    if not examples:
        raise ValueError("The sampled dataset rows contain no usable text in the selected column.")
    prompts = list(examples)[:SAMPLE_COUNT]
    return prompts, {"kind": "huggingface_dataset", "dataset": dataset, "config": config, "split": split,
                     "column": column, "row_indices": [examples[prompt] for prompt in prompts]}


def calibration_examples(mode, dataset="", prompts=""):
    """Resolve prompts and provenance for the selected calibration source."""
    if mode == "builtin":
        examples = json.loads(Path(__file__).with_name("gptq_image_prompts.json").read_text(encoding="utf-8"))
        return examples, {"kind": "builtin_image_prompts"}
    if mode == "hf":
        return dataset_examples(dataset)
    if mode == "custom":
        return (prompts or "").splitlines(), {"kind": "manual_prompts"}
    raise ValueError("Select a source of GPTQ calibration examples.")
