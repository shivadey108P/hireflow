"""Candidate retrieval utilities using Pinecone RAG."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from sentence_transformers import SentenceTransformer, CrossEncoder

from utils.pinecone_storage import get_pinecone_index, get_embedding_model, INDEX_NAME

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["PINECONE_API_KEY"] = os.getenv("PINECONE_API_KEY")


class QueryExpansionOutput(BaseModel):
    queries: list[str] = Field(description="List of expanded query variations")


class RetrievedCandidate(BaseModel):
    id: str = Field(description="Candidate ID")
    name: str = Field(description="Candidate name")
    email: str = Field(description="Candidate email")
    phone: str = Field(default="", description="Candidate phone")
    summary: str = Field(default="", description="Candidate summary")
    resume_url: str = Field(default="", description="Resume URL")
    similarity_score: float = Field(description="Similarity score from retrieval")


def expand_query(query: str, num_variations: int = 3) -> list[str]:
    """Expand user query into multiple variations for better retrieval."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)
    query_llm = llm.with_structured_output(QueryExpansionOutput)

    prompt = f"""
Expand this user query for candidate retrieval.
Add a few useful similar words and phrasings.
Return a list of {num_variations} short, distinct query variations.
Query: {query}
"""

    response = query_llm.invoke(prompt)
    return response.queries


def retrieve_single_query(
    query_text: str,
    top_k: int = 5,
) -> list[dict]:
    """Retrieve candidates for a single query."""
    model = get_embedding_model()
    index = get_pinecone_index()

    query_vector = model.encode([query_text])[0].tolist()

    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
    )

    response = []
    for rank, match in enumerate(results["matches"], start=1):
        response.append(
            {
                "id": match["id"],
                "score": float(match["score"]),
                "rank": rank,
                "metadata": match["metadata"],
            }
        )

    return response


def fuse_results_rrf(
    list_of_ranked_lists: list[list[dict]], final_top_k: int = 5, k: int = 60
) -> list[dict]:
    """
    Reciprocal Rank Fusion (RRF) to combine multiple ranked lists.
    score(doc) += 1 / (k + rank)
    """
    doc_store = {}
    rrf_scores = defaultdict(float)

    for ranked_list in list_of_ranked_lists:
        for item in ranked_list:
            doc_id = item["id"]
            rank = item["rank"]
            doc_store[doc_id] = item
            rrf_scores[doc_id] += 1 / (k + rank)

    fused = []
    for doc_id, item in doc_store.items():
        item["rrf_score"] = rrf_scores[doc_id]
        fused.append(item)

    fused = sorted(fused, key=lambda x: x["rrf_score"], reverse=True)
    return fused[:final_top_k]


def retrieve_multiple_queries(
    queries: list[str],
    top_k_per_query: int = 4,
    final_top_k: int = 5,
) -> list[dict]:
    """Retrieve candidates using multiple query variations and fuse results."""
    all_ranked_lists = []

    for q in queries:
        docs = retrieve_single_query(q, top_k=top_k_per_query)
        all_ranked_lists.append(docs)

    fused_results = fuse_results_rrf(all_ranked_lists, final_top_k=final_top_k, k=60)

    return fused_results


def rerank_candidates(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """Rerank candidates using cross-encoder for improved relevance."""
    if not candidates:
        return []

    cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    pairs = [
        [query, candidate["metadata"].get("summary", "")] for candidate in candidates
    ]

    scores = cross_encoder.predict(pairs)

    for i, candidate in enumerate(candidates):
        candidate["cross_encoder_score"] = float(scores[i])

    reranked = sorted(candidates, key=lambda x: x["cross_encoder_score"], reverse=True)

    return reranked[:top_k]


def search_candidates(
    query: str,
    job_description: Optional[str] = None,
    top_k: int = 5,
) -> list[RetrievedCandidate]:
    """
    Search for candidates matching a query and optional job description.

    Args:
        query: Natural language search query or requirements
        job_description: Optional job description to enhance search context
        top_k: Number of top candidates to return

    Returns:
        List of RetrievedCandidate objects ranked by relevance
    """
    search_text = query
    if job_description:
        search_text = f"{query}\n{job_description}"

    query_variations = expand_query(search_text, num_variations=3)

    retrieved = retrieve_multiple_queries(
        query_variations, top_k_per_query=4, final_top_k=top_k * 2
    )

    reranked = rerank_candidates(search_text, retrieved, top_k=top_k)

    candidates = []
    for item in reranked:
        metadata = item["metadata"]
        candidate = RetrievedCandidate(
            id=item["id"],
            name=metadata.get("candidate_name", ""),
            email=metadata.get("email", ""),
            phone=metadata.get("phone", ""),
            summary=metadata.get("summary", ""),
            resume_url=metadata.get("resume_url", ""),
            similarity_score=item.get(
                "cross_encoder_score", item.get("rrf_score", 0.0)
            ),
        )
        candidates.append(candidate)

    return candidates
