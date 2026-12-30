"""Fixed Medical Pathology RAG Corpus Retriever (MedRAG/textbooks + StatPearls) for Axis J.

Approved fixed component (not counted in the 12-method budget) to provide real clinical pathology
knowledge for MedXpertQA-MM and SLAKE Axis J experiments.

Supports:
  1. Loading MedRAG/textbooks (and optionally MedRAG/statpearls or local JSONL chunks) from HuggingFace.
  2. Fast pure-Python / rank_bm25 BM25 retrieval (zero heavy GPU index requirement).
  3. Optional BiomedCLIP cross-modal reranking using image + retrieved snippets.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable

from cka_med.inference.methods.biomedclip_crag import CrossModalScorer


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "which", "what", "who", "when", "where",
        "how", "why", "into", "about", "than", "then", "there", "their", "these",
        "those", "most", "more", "some", "such", "only", "also", "been", "being",
        "patient", "presents", "following", "likely", "diagnosis", "image", "shown",
    }
)


def tokenize_medical(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(str(text or "").lower()) if len(t) > 2 and t not in _STOPWORDS]


@dataclass
class Passage:
    doc_id: str
    source: str
    title: str
    content: str


class BM25MedicalRetriever:
    """Lightweight BM25 retriever over MedRAG/textbooks + StatPearls chunks with optional BiomedCLIP rerank."""

    def __init__(self, passages: list[Passage], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = list(passages)
        self.k1 = float(k1)
        self.b = float(b)
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._inverted: dict[str, list[int]] = {}

        for idx, p in enumerate(self.passages):
            toks = tokenize_medical(f"{p.title} {p.content}")
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(toks))
            for tok in tf:
                self._df[tok] += 1
                self._inverted.setdefault(tok, []).append(idx)

        self.n_docs = len(self.passages)
        self.avg_dl = (sum(self._doc_lens) / self.n_docs) if self.n_docs else 1.0
        self._cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_pool: int = 25,
        image_path: str | None = None,
        visual_scorer: CrossModalScorer | None = None,
        visual_weight: float = 0.35,
    ) -> list[dict[str, Any]]:
        """Retrieve top_k passages using BM25 and optional BiomedCLIP visual reranking."""
        if not self.passages:
            return []
        cache_key = (
            query,
            int(top_k),
            int(candidate_pool),
            str(image_path) if image_path is not None else "",
            visual_scorer is not None,
            round(float(visual_weight), 4),
        )
        if cache_key in self._cache:
            return self._cache[cache_key]
        q_toks = tokenize_medical(query)
        if not q_toks:
            return []

        scores: dict[int, float] = {}
        for tok in set(q_toks):
            posting = self._inverted.get(tok)
            if not posting:
                continue
            idf = self._idf(tok)
            for doc_idx in posting:
                tf = self._doc_tfs[doc_idx][tok]
                dl = self._doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_dl, 1e-6)))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-6)

        if not scores:
            return []

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: max(top_k, candidate_pool)]
        max_bm25 = max(s for _, s in ranked) or 1.0

        results: list[dict[str, Any]] = []
        if visual_scorer is not None and image_path is not None:
            texts = [f"{self.passages[idx].title}: {self.passages[idx].content[:300]}" for idx, _ in ranked]
            vis_sims = visual_scorer.score_lines(image_path, texts)
            for (doc_idx, bm_sc), v_sc in zip(ranked, vis_sims):
                bm_norm = bm_sc / max_bm25
                fused = (1.0 - float(visual_weight)) * bm_norm + float(visual_weight) * float(v_sc)
                p = self.passages[doc_idx]
                results.append(
                    {
                        "doc_id": p.doc_id,
                        "source": p.source,
                        "title": p.title,
                        "content": p.content,
                        "bm25_score": round(float(bm_sc), 4),
                        "visual_sim": round(float(v_sc), 4),
                        "fused_score": round(float(fused), 4),
                    }
                )
            results.sort(key=lambda r: r["fused_score"], reverse=True)
        else:
            for doc_idx, bm_sc in ranked:
                p = self.passages[doc_idx]
                results.append(
                    {
                        "doc_id": p.doc_id,
                        "source": p.source,
                        "title": p.title,
                        "content": p.content,
                        "bm25_score": round(float(bm_sc), 4),
                        "visual_sim": None,
                        "fused_score": round(float(bm_sc / max_bm25), 4),
                    }
                )

        out = results[: int(top_k)]
        self._cache[cache_key] = out
        return out

    def retrieve_context_text(
        self,
        query: str,
        *,
        top_k: int = 3,
        max_chars_per_doc: int = 420,
        image_path: str | None = None,
        visual_scorer: CrossModalScorer | None = None,
        visual_weight: float = 0.35,
    ) -> tuple[str, list[dict[str, Any]]]:
        hits = self.retrieve(
            query,
            top_k=top_k,
            image_path=image_path,
            visual_scorer=visual_scorer,
            visual_weight=visual_weight,
        )
        lines = [
            f"- [{h['source']}] {h['title']}: {h['content'][:max_chars_per_doc].strip()}"
            for h in hits
        ]
        return "\n".join(lines), hits


def load_passages_from_jsonl(paths: Iterable[str | Path]) -> list[Passage]:
    passages: list[Passage] = []
    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                passages.append(
                    Passage(
                        doc_id=str(obj.get("id") or f"{path.stem}_{i}"),
                        source=str(obj.get("source") or path.stem),
                        title=str(obj.get("title") or ""),
                        content=str(obj.get("content") or obj.get("contents") or obj.get("text") or ""),
                    )
                )
    return passages


def load_medrag_hf_corpus(
    *,
    include_textbooks: bool = True,
    include_statpearls: bool = True,
    max_textbooks: int | None = None,
    max_statpearls: int | None = 50000,
    cache_dir: str | Path | None = None,
) -> BM25MedicalRetriever:
    """Load public MedRAG/textbooks (+ optional MedRAG/statpearls) from HuggingFace datasets."""
    from datasets import load_dataset

    passages: list[Passage] = []
    if include_textbooks:
        ds_tb = load_dataset("MedRAG/textbooks", split="train", cache_dir=str(cache_dir) if cache_dir else None)
        limit = len(ds_tb) if max_textbooks is None else min(len(ds_tb), int(max_textbooks))
        for i in range(limit):
            row = ds_tb[i]
            passages.append(
                Passage(
                    doc_id=str(row.get("id") or f"tb_{i}"),
                    source="MedRAG/textbooks",
                    title=str(row.get("title") or ""),
                    content=str(row.get("content") or row.get("contents") or ""),
                )
            )

    if include_statpearls:
        try:
            ds_sp = load_dataset("MedRAG/statpearls", split="train", cache_dir=str(cache_dir) if cache_dir else None)
            limit = len(ds_sp) if max_statpearls is None else min(len(ds_sp), int(max_statpearls))
            for i in range(limit):
                row = ds_sp[i]
                passages.append(
                    Passage(
                        doc_id=str(row.get("id") or f"sp_{i}"),
                        source="MedRAG/statpearls",
                        title=str(row.get("title") or ""),
                        content=str(row.get("content") or row.get("contents") or ""),
                    )
                )
        except Exception:
            # StatPearls may require NCBI fetch in some environments; fall back cleanly to textbooks.
            pass

    return BM25MedicalRetriever(passages)
