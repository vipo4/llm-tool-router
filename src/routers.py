from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from typing import Any, Optional

import numpy as np


TOKEN_RE = re.compile(r"[A-Za-z0-9А-Яа-яЁё]+", re.UNICODE)
CAMEL_SPLIT_RE = re.compile(r"(?<=[a-zа-яё0-9])(?=[A-ZА-ЯЁ])|(?<=[A-ZА-ЯЁ])(?=[A-ZА-ЯЁ][a-zа-яё])")
BENCHMARK_SPLIT_CATEGORIES = {
    "simple_python",
    "simple_java",
    "simple_javascript",
    "irrelevance",
    "live_simple",
    "live_multiple",
    "live_irrelevance",
    "unknown",
}


def _json_text(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def split_identifier(identifier: str) -> str:
    """Split snake_case, kebab-case, dotted, and camelCase identifiers into words."""
    if not identifier:
        return ""
    spaced = re.sub(r"[_\-./]+", " ", str(identifier))
    spaced = CAMEL_SPLIT_RE.sub(" ", spaced)
    return " ".join(spaced.split())


def tool_name(tool: Any) -> str:
    if not isinstance(tool, dict):
        return str(tool)
    return str(tool.get("name") or tool.get("id") or "")


def _summarize_schema(schema: Any) -> str:
    """Extract semantic parameter names, descriptions, and enums without JSON boilerplate."""
    if not isinstance(schema, dict) or not schema:
        return ""
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else None
    if props is None:
        props = {
            key: value
            for key, value in schema.items()
            if key not in {"type", "required", "additionalProperties", "title"}
        }
    if not props:
        return ""

    entries: list[str] = []
    for param_name, spec in props.items():
        readable_param = split_identifier(str(param_name))
        if isinstance(spec, dict):
            desc = str(spec.get("description") or "").strip()
            enum_vals = spec.get("enum")
            enum_part = ""
            if isinstance(enum_vals, list) and enum_vals:
                enum_part = f" [options: {', '.join(str(v) for v in enum_vals[:10])}]"
            if desc:
                entries.append(f"{readable_param}: {desc}{enum_part}")
            else:
                entries.append(f"{readable_param}{enum_part}")
        elif isinstance(spec, str) and spec.strip():
            entries.append(f"{readable_param}: {spec.strip()}")
        else:
            entries.append(readable_param)
    return "; ".join(entry for entry in entries if entry)


def tool_to_text(tool: dict[str, Any]) -> str:
    """Build a clean, searchable representation of a tool without JSON/split noise."""
    if not isinstance(tool, dict):
        return str(tool)

    raw_name = _json_text(tool.get("name"))
    readable_name = split_identifier(raw_name)
    description = _json_text(tool.get("description"))

    category = _json_text(tool.get("category"))
    if category.lower() in BENCHMARK_SPLIT_CATEGORIES:
        category = ""

    examples = tool.get("examples") or tool.get("example_queries") or []
    if isinstance(examples, list):
        examples_text = " | ".join(_json_text(item) for item in examples if _json_text(item))
    else:
        examples_text = _json_text(examples)

    schema_obj = None
    for key in ("input_schema", "schema", "parameters", "args_schema"):
        if tool.get(key):
            schema_obj = tool.get(key)
            break
    params_text = _summarize_schema(schema_obj)

    parts: list[str] = []
    if readable_name:
        if readable_name.lower() != raw_name.lower():
            parts.append(f"Tool: {readable_name} ({raw_name})")
        else:
            parts.append(f"Tool: {readable_name}")
    if description:
        parts.append(f"Description: {description}")
    if category:
        parts.append(f"Domain: {split_identifier(category)}")
    if params_text:
        parts.append(f"Parameters: {params_text}")
    if examples_text:
        parts.append(f"Examples: {examples_text}")
    return "\n".join(parts)


def _tokenize(text: str) -> list[str]:
    expanded = split_identifier(text)
    return TOKEN_RE.findall(expanded.lower())


def _rank_from_scores(
    tools: list[dict[str, Any]], scores: list[float]
) -> list[dict[str, Any]]:
    fixed_scores = list(scores[: len(tools)])
    if len(fixed_scores) < len(tools):
        fixed_scores.extend([0.0] * (len(tools) - len(fixed_scores)))

    ranked = sorted(
        enumerate(tools),
        key=lambda item: (-fixed_scores[item[0]], item[0]),
    )
    return [
        {"tool": tool, "score": float(fixed_scores[index])}
        for index, tool in ranked
    ]


def _normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    low = min(scores)
    high = max(scores)
    if math.isclose(low, high):
        return [0.0 for _ in scores]
    return [(score - low) / (high - low) for score in scores]


def _cosine_dict(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(value * right.get(term, 0.0) for term, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def _simple_tfidf_scores(query: str, docs: list[str]) -> list[float]:
    tokenized_docs = [_tokenize(doc) for doc in docs]
    query_tokens = _tokenize(query)
    if not docs:
        return []

    document_frequency: Counter[str] = Counter()
    for tokens in tokenized_docs:
        document_frequency.update(set(tokens))

    doc_count = len(docs)

    def vectorize(tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        length = len(tokens) or 1
        values: dict[str, float] = {}
        for term, count in counts.items():
            if term not in document_frequency:
                continue
            idf = math.log((1 + doc_count) / (1 + document_frequency[term])) + 1
            values[term] = (count / length) * idf
        return values

    query_vector = vectorize(query_tokens)
    return [_cosine_dict(query_vector, vectorize(tokens)) for tokens in tokenized_docs]


def _simple_bm25_scores(query: str, docs: list[str]) -> list[float]:
    tokenized_docs = [_tokenize(doc) for doc in docs]
    query_terms = _tokenize(query)
    if not docs:
        return []

    doc_count = len(tokenized_docs)
    avg_doc_len = sum(len(tokens) for tokens in tokenized_docs) / max(doc_count, 1)
    avg_doc_len = avg_doc_len or 1.0

    document_frequency: Counter[str] = Counter()
    for tokens in tokenized_docs:
        document_frequency.update(set(tokens))

    k1 = 1.5
    b = 0.75
    scores: list[float] = []
    for tokens in tokenized_docs:
        term_frequency = Counter(tokens)
        doc_len = len(tokens) or 1
        score = 0.0
        for term in query_terms:
            df = document_frequency.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
            tf = term_frequency.get(term, 0)
            denom = tf + k1 * (1 - b + b * doc_len / avg_doc_len)
            score += idf * (tf * (k1 + 1)) / denom if denom else 0.0
        scores.append(score)
    return scores


class BaseRouter:
    backend = "base"

    def index_catalog(self, tools: list[dict[str, Any]]) -> None:
        """Optional hook to pre-index a tool catalog before scoring queries."""
        return None

    def scores(self, query: str, tools: list[dict[str, Any]]) -> list[float]:
        raise NotImplementedError

    def rank(self, query: str, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return _rank_from_scores(tools, self.scores(query, tools))

    def route(
        self, query: str, tools: list[dict[str, Any]], k: int
    ) -> list[dict[str, Any]]:
        return [item["tool"] for item in self.rank(query, tools)[:k]]


class RandomRouter(BaseRouter):
    backend = "random"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def scores(self, query: str, tools: list[dict[str, Any]]) -> list[float]:
        scores = []
        for index, tool in enumerate(tools):
            payload = f"{self.seed}\0{query}\0{tool_name(tool)}\0{index}".encode("utf-8")
            value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
            scores.append(value / float(2**64))
        return scores


class TfidfRouter(BaseRouter):
    def __init__(self) -> None:
        self._vectorizer_cls = None
        self._cosine_similarity = None
        self._catalog_vectorizer = None
        self._catalog_vectors: dict[str, Any] = {}
        self.backend = "simple_tfidf_fallback"
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            self._vectorizer_cls = TfidfVectorizer
            self._cosine_similarity = cosine_similarity
            self.backend = "sklearn_tfidf"
        except Exception:
            pass

    def index_catalog(self, tools: list[dict[str, Any]]) -> None:
        if not tools or self._vectorizer_cls is None:
            return
        docs = [tool_to_text(tool) for tool in tools]
        vectorizer = self._vectorizer_cls(tokenizer=_tokenize, token_pattern=None, lowercase=False)
        try:
            matrix = vectorizer.fit_transform(docs)
        except ValueError:
            return
        self._catalog_vectorizer = vectorizer
        self._catalog_vectors = {doc: matrix[idx] for idx, doc in enumerate(docs)}

    def scores(self, query: str, tools: list[dict[str, Any]]) -> list[float]:
        docs = [tool_to_text(tool) for tool in tools]
        if not docs:
            return []
        if self._vectorizer_cls is None or self._cosine_similarity is None:
            return _simple_tfidf_scores(query, docs)

        if self._catalog_vectorizer is not None and all(doc in self._catalog_vectors for doc in docs):
            from scipy.sparse import vstack

            query_vec = self._catalog_vectorizer.transform([query])
            doc_matrix = vstack([self._catalog_vectors[doc] for doc in docs])
            scores = self._cosine_similarity(query_vec, doc_matrix).ravel()
            return [float(score) for score in scores]

        try:
            # Fit strictly on candidate docs only — never include the query in IDF fitting.
            vectorizer = self._vectorizer_cls(tokenizer=_tokenize, token_pattern=None, lowercase=False)
            doc_vectors = vectorizer.fit_transform(docs)
            query_vector = vectorizer.transform([query])
            scores = self._cosine_similarity(query_vector, doc_vectors).ravel()
            return [float(score) for score in scores]
        except ValueError:
            return [0.0 for _ in docs]


class BM25Router(BaseRouter):
    def __init__(self) -> None:
        self._bm25_cls = None
        self.backend = "simple_bm25_fallback"
        try:
            from rank_bm25 import BM25Okapi

            self._bm25_cls = BM25Okapi
            self.backend = "rank_bm25"
        except Exception:
            pass

    def scores(self, query: str, tools: list[dict[str, Any]]) -> list[float]:
        docs = [tool_to_text(tool) for tool in tools]
        if not docs:
            return []
        tokenized_docs = [_tokenize(doc) for doc in docs]

        if self._bm25_cls is None:
            return _simple_bm25_scores(query, docs)

        try:
            bm25 = self._bm25_cls(tokenized_docs)
            scores = bm25.get_scores(_tokenize(query))
            return [float(score) for score in scores]
        except Exception:
            self.backend = "simple_bm25_fallback"
            return _simple_bm25_scores(query, docs)


def _resolve_device(device: Optional[str]) -> str:
    if device:
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


class SemanticRouter(BaseRouter):
    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: Optional[str] = None,
        local_files_only: bool = False,
        batch_size: int = 32,
        query_instruction: str = "",
        torch_dtype: Optional[str] = None,
        trust_remote_code: bool = False,
        allow_fallback: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self.model = None
        self._fallback: Optional[TfidfRouter] = None
        self._doc_cache: dict[str, np.ndarray] = {}
        self.backend = "uninitialized"

        try:
            import torch
            from sentence_transformers import SentenceTransformer

            model_kwargs: dict[str, Any] = {}
            if torch_dtype == "bfloat16":
                model_kwargs["torch_dtype"] = torch.bfloat16
            elif torch_dtype == "float16":
                model_kwargs["torch_dtype"] = torch.float16

            self.model = SentenceTransformer(
                model_name,
                device=self.device,
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
                model_kwargs=model_kwargs or None,
            )
            self.backend = f"sentence_transformers:{model_name}@{self.device}"
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(
                    f"Failed to load SemanticRouter model '{model_name}' on device '{self.device}'. "
                    "Install GPU/embedding dependencies or pass allow_fallback=True explicitly."
                ) from exc
            self._fallback = TfidfRouter()
            self.backend = "tfidf_fallback"

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        assert self.model is not None
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def index_catalog(self, tools: list[dict[str, Any]]) -> None:
        if self.model is None or not tools:
            return
        missing_docs = list(dict.fromkeys(
            doc for doc in (tool_to_text(tool) for tool in tools) if doc not in self._doc_cache
        ))
        if not missing_docs:
            return
        vectors = self._encode_texts(missing_docs)
        for doc, vec in zip(missing_docs, vectors):
            self._doc_cache[doc] = vec

    def scores(self, query: str, tools: list[dict[str, Any]]) -> list[float]:
        if self.model is None:
            if self._fallback is not None:
                return self._fallback.scores(query, tools)
            raise RuntimeError("SemanticRouter model is not initialized.")

        docs = [tool_to_text(tool) for tool in tools]
        if not docs:
            return []

        missing_docs = list(dict.fromkeys(doc for doc in docs if doc not in self._doc_cache))
        if missing_docs:
            vectors = self._encode_texts(missing_docs)
            for doc, vec in zip(missing_docs, vectors):
                self._doc_cache[doc] = vec

        doc_matrix = np.vstack([self._doc_cache[doc] for doc in docs])
        query_text = f"{self.query_instruction}{query}" if self.query_instruction else query
        query_vec = self._encode_texts([query_text])[0]
        similarities = doc_matrix @ query_vec
        return [float(score) for score in similarities]


class HybridRouter(BaseRouter):
    def __init__(
        self,
        alpha: float = 0.5,
        lexical_router: Optional[BaseRouter] = None,
        semantic_router: Optional[BaseRouter] = None,
        fusion: str = "zero_gated_rrf",
        rrf_k: int = 60,
        allow_fallback: bool = False,
    ) -> None:
        if fusion not in {"rrf", "zero_gated_rrf", "linear"}:
            raise ValueError(
                f"Unsupported fusion mode: {fusion!r}. Expected 'zero_gated_rrf', 'rrf', or 'linear'."
            )
        self.alpha = alpha
        self.fusion = fusion
        self.rrf_k = rrf_k
        self.lexical_router = lexical_router or BM25Router()
        self.semantic_router = semantic_router or SemanticRouter(allow_fallback=allow_fallback)
        self.backend = self._backend()

    def _backend(self) -> str:
        return f"{self.fusion}({self.lexical_router.backend}+{self.semantic_router.backend})"

    def index_catalog(self, tools: list[dict[str, Any]]) -> None:
        self.lexical_router.index_catalog(tools)
        self.semantic_router.index_catalog(tools)

    def scores(self, query: str, tools: list[dict[str, Any]]) -> list[float]:
        size = len(tools)
        if not size:
            return []

        lexical_raw = self.lexical_router.scores(query, tools)
        semantic_raw = self.semantic_router.scores(query, tools)
        lexical_raw = list(lexical_raw[:size]) + [0.0] * max(0, size - len(lexical_raw))
        semantic_raw = list(semantic_raw[:size]) + [0.0] * max(0, size - len(semantic_raw))
        self.backend = self._backend()

        if self.fusion == "linear":
            lexical = _normalize_scores(lexical_raw)
            semantic = _normalize_scores(semantic_raw)
            return [
                (1.0 - self.alpha) * lexical[i] + self.alpha * semantic[i]
                for i in range(size)
            ]

        lex_order = sorted(range(size), key=lambda i: (-lexical_raw[i], i))
        sem_order = sorted(range(size), key=lambda i: (-semantic_raw[i], i))
        lex_rank = {idx: rank + 1 for rank, idx in enumerate(lex_order)}
        sem_rank = {idx: rank + 1 for rank, idx in enumerate(sem_order)}

        if self.fusion == "zero_gated_rrf":
            # Only inject lexical rank signal for tools with strictly positive lexical score.
            # Prevents zero-score catalog-order ties from corrupting cross-lingual dense rankings.
            return [
                (
                    (1.0 - self.alpha) / (self.rrf_k + lex_rank[i])
                    if lexical_raw[i] > 0.0
                    else 0.0
                )
                + self.alpha / (self.rrf_k + sem_rank[i])
                for i in range(size)
            ]

        return [
            (1.0 - self.alpha) / (self.rrf_k + lex_rank[i])
            + self.alpha / (self.rrf_k + sem_rank[i])
            for i in range(size)
        ]


class CrossEncoderRerankRouter(BaseRouter):
    """Two-stage Retrieve-then-Rerank router with calibrated sigmoid probabilities."""

    def __init__(
        self,
        first_stage: Optional[BaseRouter] = None,
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
        stage1_k: int = 20,
        device: Optional[str] = None,
        local_files_only: bool = False,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        self.first_stage = first_stage or HybridRouter(
            fusion="rrf",
            semantic_router=SemanticRouter(device=device, local_files_only=local_files_only),
        )
        self.reranker_model = reranker_model
        self.stage1_k = stage1_k
        self.device = _resolve_device(device)
        self.batch_size = batch_size
        self.max_length = max_length

        try:
            from sentence_transformers import CrossEncoder

            self.cross_encoder = CrossEncoder(
                reranker_model,
                device=self.device,
                max_length=max_length,
                local_files_only=local_files_only,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load CrossEncoder '{reranker_model}' on device '{self.device}'."
            ) from exc

        self.backend = f"rerank({self.first_stage.backend}->{reranker_model}@{self.device})"

    def index_catalog(self, tools: list[dict[str, Any]]) -> None:
        self.first_stage.index_catalog(tools)

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            z = math.exp(-value)
            return 1.0 / (1.0 + z)
        z = math.exp(value)
        return z / (1.0 + z)

    def scores(self, query: str, tools: list[dict[str, Any]]) -> list[float]:
        if not tools:
            return []

        stage1_scores = self.first_stage.scores(query, tools)
        top_indices = sorted(
            range(len(tools)),
            key=lambda i: (-stage1_scores[i], i),
        )[: min(self.stage1_k, len(tools))]

        pairs = [(query, tool_to_text(tools[i])) for i in top_indices]
        raw_logits = self.cross_encoder.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        probs = [self._sigmoid(float(logit)) for logit in raw_logits]

        # Non-reranked tail gets strictly smaller scores than reranked candidates (<= 1e-6)
        final_scores = [0.0 for _ in tools]
        for idx, prob in zip(top_indices, probs):
            final_scores[idx] = prob
        return final_scores


class Qwen3CausalRerankRouter(BaseRouter):
    """Two-stage reranker using Qwen3-Reranker CausalLM yes/no calibrated probabilities."""

    def __init__(
        self,
        first_stage: BaseRouter,
        reranker_model: str = "Qwen/Qwen3-Reranker-4B",
        stage1_k: int = 20,
        device: Optional[str] = None,
        batch_size: int = 16,
        max_length: int = 1024,
        instruction: str = "Given a user request, retrieve the most relevant API tool description",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.first_stage = first_stage
        self.reranker_model = reranker_model
        self.stage1_k = stage1_k
        self.device = _resolve_device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self.instruction = instruction

        self.tokenizer = AutoTokenizer.from_pretrained(reranker_model, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            reranker_model,
            torch_dtype=dtype,
        ).to(self.device).eval()

        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.prefix = (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
            "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
            "<|im_start|>user\n"
        )
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(self.suffix, add_special_tokens=False)
        self.backend = f"qwen3_rerank({self.first_stage.backend}->{reranker_model}@{self.device})"

    def index_catalog(self, tools: list[dict[str, Any]]) -> None:
        self.first_stage.index_catalog(tools)

    def _format_pair(self, query: str, doc: str) -> str:
        return f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {doc}"

    def scores(self, query: str, tools: list[dict[str, Any]]) -> list[float]:
        import torch

        if not tools:
            return []

        stage1_scores = self.first_stage.scores(query, tools)
        top_indices = sorted(range(len(tools)), key=lambda i: (-stage1_scores[i], i))[
            : min(self.stage1_k, len(tools))
        ]
        pairs = [self._format_pair(query, tool_to_text(tools[i])) for i in top_indices]

        probs: list[float] = []
        max_body = self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        with torch.no_grad():
            for start in range(0, len(pairs), self.batch_size):
                batch_texts = pairs[start : start + self.batch_size]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=False,
                    truncation=True,
                    max_length=max_body,
                    add_special_tokens=False,
                )
                input_ids_list = [
                    self.prefix_tokens + ids + self.suffix_tokens
                    for ids in encoded["input_ids"]
                ]
                padded = self.tokenizer.pad(
                    {"input_ids": input_ids_list},
                    padding=True,
                    return_tensors="pt",
                )
                padded = {k: v.to(self.device) for k, v in padded.items()}
                logits = self.model(**padded).logits[:, -1, :]
                yes_logits = logits[:, self.token_true_id].float()
                no_logits = logits[:, self.token_false_id].float()
                stacked = torch.stack([no_logits, yes_logits], dim=1)
                batch_probs = torch.softmax(stacked, dim=1)[:, 1].cpu().tolist()
                probs.extend(float(p) for p in batch_probs)

        final_scores = [0.0 for _ in tools]
        for idx, prob in zip(top_indices, probs):
            final_scores[idx] = prob
        return final_scores


class JinaListwiseRerankRouter(BaseRouter):
    """Two-stage listwise reranker using jinaai/jina-reranker-v3 (last-but-not-late interaction)."""

    def __init__(
        self,
        first_stage: BaseRouter,
        reranker_model: str = "jinaai/jina-reranker-v3",
        stage1_k: int = 20,
        device: Optional[str] = None,
    ) -> None:
        import torch
        from transformers import AutoModel

        self.first_stage = first_stage
        self.reranker_model = reranker_model
        self.stage1_k = stage1_k
        self.device = _resolve_device(device)

        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(
            reranker_model,
            dtype=dtype,
            trust_remote_code=True,
        ).to(self.device).eval()
        self.backend = f"jina_listwise({self.first_stage.backend}->{reranker_model}@{self.device})"

    def index_catalog(self, tools: list[dict[str, Any]]) -> None:
        self.first_stage.index_catalog(tools)

    def scores(self, query: str, tools: list[dict[str, Any]]) -> list[float]:
        import torch

        if not tools:
            return []

        stage1_scores = self.first_stage.scores(query, tools)
        top_indices = sorted(range(len(tools)), key=lambda i: (-stage1_scores[i], i))[
            : min(self.stage1_k, len(tools))
        ]
        docs = [tool_to_text(tools[i]) for i in top_indices]
        with torch.no_grad():
            results = self.model.rerank(query, docs)

        final_scores = [0.0 for _ in tools]
        for item in results:
            local_idx = int(item["index"])
            if 0 <= local_idx < len(top_indices):
                final_scores[top_indices[local_idx]] = float(item["relevance_score"])
        return final_scores


__all__ = [
    "BM25Router",
    "BaseRouter",
    "CrossEncoderRerankRouter",
    "HybridRouter",
    "JinaListwiseRerankRouter",
    "Qwen3CausalRerankRouter",
    "RandomRouter",
    "SemanticRouter",
    "TfidfRouter",
    "split_identifier",
    "tool_name",
    "tool_to_text",
]
