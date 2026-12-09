"""End-to-end contract chunking, clause prediction, and risk scoring."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.chunking import chunk_text, section_chunk_text
from src.risk_scoring import risk_level, score_chunk


DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "contract-category-model"


def _contract_paragraphs(contract: str | dict[str, Any]) -> tuple[str | None, list[str]]:
    if isinstance(contract, str):
        return None, [contract]

    if not isinstance(contract, dict):
        raise TypeError("contract must be text or a contract dictionary")

    title = contract.get("title")
    if "paragraphs" not in contract:
        text = contract.get("text")
        if not isinstance(text, str):
            raise ValueError("contract dictionary must contain 'paragraphs' or string 'text'")
        return title, [text]

    paragraphs = contract["paragraphs"]
    if not isinstance(paragraphs, list):
        raise TypeError("contract 'paragraphs' must be a list")

    texts = []
    for index, paragraph in enumerate(paragraphs):
        if not isinstance(paragraph, dict) or not isinstance(paragraph.get("context"), str):
            raise ValueError(f"paragraph {index} must contain string 'context'")
        texts.append(paragraph["context"])
    return title, texts


def _load_model_and_tokenizer(model, tokenizer, model_dir):
    if model is not None and tokenizer is not None:
        return model, tokenizer

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if model is None:
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    return model, tokenizer


def run_pipeline(
    contract: str | dict[str, Any],
    model=None,
    tokenizer=None,
    *,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    max_tokens: int = 450,
    overlap: int = 75,
    strategy: str = "sliding",
    prediction_threshold: float = 0.5,
    category_thresholds: dict[str, float] | None = None,
    batch_size: int = 8,
    policy: dict | None = None,
) -> list[dict[str, Any]]:
    """Return chunk-level category predictions and substantive risk results.

    `contract` may be plain contract text, a dictionary with a `text` field, or
    the project format containing `title` and `paragraphs[].context`. Pass a
    loaded model and tokenizer to reuse them; otherwise the local checkpoint is
    loaded from `model_dir`.
    """
    if strategy not in ("sliding", "section"):
        raise ValueError("strategy must be 'sliding' or 'section'")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if strategy == "sliding" and not 0 <= overlap < max_tokens:
        raise ValueError("overlap must be between 0 and max_tokens - 1")
    if not 0 <= prediction_threshold <= 1:
        raise ValueError("prediction_threshold must be between 0 and 1")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    thresholds = category_thresholds or {}
    if any(not 0 <= threshold <= 1 for threshold in thresholds.values()):
        raise ValueError("category thresholds must be between 0 and 1")

    title, paragraphs = _contract_paragraphs(contract)
    if not any(paragraphs):
        return []

    model, tokenizer = _load_model_and_tokenizer(model, tokenizer, model_dir)
    max_positions = getattr(model.config, "max_position_embeddings", None)
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    if max_positions is not None and max_tokens + special_tokens > max_positions:
        raise ValueError(
            f"max_tokens ({max_tokens}) plus special tokens ({special_tokens}) "
            f"exceeds the model limit ({max_positions})"
        )

    chunks = []
    for paragraph_index, text in enumerate(paragraphs):
        chunker = chunk_text if strategy == "sliding" else section_chunk_text
        chunk_options = {"max_tokens": max_tokens}
        if strategy == "sliding":
            chunk_options["overlap"] = overlap

        for chunk_index, chunk in enumerate(chunker(text, tokenizer, **chunk_options)):
            chunks.append({
                **chunk,
                "contract_title": title,
                "paragraph_index": paragraph_index,
                "chunk_index": chunk_index,
            })

    if not chunks:
        return []

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    id2label = model.config.id2label
    if not isinstance(id2label, dict) or not id2label:
        raise ValueError("model.config.id2label must be a non-empty dictionary")
    labels = []
    for index in range(len(id2label)):
        label = id2label.get(index, id2label.get(str(index)))
        if not isinstance(label, str):
            raise ValueError(f"model.config.id2label is missing label index {index}")
        labels.append(label)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        inputs = tokenizer(
            [chunk["text"] for chunk in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_tokens + special_tokens,
        ).to(device)

        with torch.no_grad():
            logits = model(**inputs).logits
            probabilities = torch.sigmoid(logits).detach().cpu().tolist()

        if len(probabilities) != len(batch):
            raise ValueError("model output batch size does not match input batch size")
        if any(len(row) != len(labels) for row in probabilities):
            raise ValueError("model output size does not match model.config.id2label")

        for offset, (chunk, scores) in enumerate(zip(batch, probabilities)):
            category_scores = dict(zip(labels, scores))
            predicted_categories = [
                category
                for category, score in category_scores.items()
                if score >= thresholds.get(category, prediction_threshold)
            ]
            predicted = {
                **chunk,
                "category_scores": category_scores,
                "predicted_categories": predicted_categories,
                "predicted_scores": [
                    category_scores[category] for category in predicted_categories
                ],
            }
            predicted["risk_results"] = [
                asdict(result)
                for result in score_chunk(
                    predicted,
                    category_thresholds=thresholds,
                    default_threshold=prediction_threshold,
                    policy=policy,
                )
            ]
            chunks[start + offset] = predicted

    return chunks


def calculate_contract_risk(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize pipeline results using the highest clause score in a contract.

    Using the maximum avoids diluting a serious clause risk across a long
    contract. The evidence list contains each scored clause and identifies the
    clause or clauses that determine the overall score.
    """
    contract_title = next(
        (chunk.get("contract_title") for chunk in chunks if chunk.get("contract_title")),
        None,
    )
    evidence = []

    for chunk in chunks:
        for result in chunk.get("risk_results", []):
            evidence.append({
                "chunk_index": chunk.get("chunk_index"),
                "paragraph_index": chunk.get("paragraph_index"),
                "category": result["category"],
                "score": float(result["substantive_score"]),
                "risk_level": result["risk_level"],
                "classification_probability": result["classification_probability"],
                "evidence": result["evidence"],
                "rule_hits": result["rule_hits"],
            })

    if not evidence:
        return {
            "contract_title": contract_title,
            "overall_score": None,
            "overall_risk_level": "Not assessed",
            "evidence": [],
        }

    overall_score = max(item["score"] for item in evidence)
    for item in evidence:
        item["drives_overall_score"] = item["score"] == overall_score

    return {
        "contract_title": contract_title,
        "overall_score": overall_score,
        "overall_risk_level": risk_level(overall_score),
        "evidence": evidence,
    }