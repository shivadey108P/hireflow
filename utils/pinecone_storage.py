"""Pinecone storage utilities for candidate resumes."""

from __future__ import annotations

import os
import re
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["PINECONE_API_KEY"] = os.getenv("PINECONE_API_KEY")


INDEX_NAME = "hireflow-resume"
EMBEDDING_MODEL = "paraphrase-MiniLM-L6-v2"


def get_pinecone_index():
    """Initialize and return Pinecone index."""
    pc = Pinecone()

    if INDEX_NAME not in [idx["name"] for idx in pc.list_indexes()]:
        pc.create_index(
            name=INDEX_NAME,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    index_info = pc.describe_index(INDEX_NAME)
    return pc.Index(INDEX_NAME, host=index_info.host)


def get_embedding_model():
    """Initialize and return sentence transformer model."""
    return SentenceTransformer(EMBEDDING_MODEL)


class KeywordExtractionOutput(BaseModel):
    keywords: list[str] = Field(
        description="Maximum 8 important keywords or short keyword phrases from the text"
    )


class CandidateMetadata(BaseModel):
    candidate_id: str = Field(description="Stable candidate id")
    candidate_name: str = Field(description="Full name of the candidate")
    email: str = Field(default="", description="Primary email address")
    phone: str = Field(default="", description="Primary phone number")
    location: str = Field(default="", description="City/State/Country if available")
    years_of_experience: float = Field(
        default=0.0, description="Total years of relevant experience"
    )
    current_role: str = Field(default="", description="Most recent or current role")
    summary: str = Field(default="", description="2-4 line professional summary")
    skillset: list[str] = Field(
        default_factory=list, description="List of core skills/technologies"
    )
    education: list[str] = Field(
        default_factory=list, description="Highest education details"
    )
    certifications: list[str] = Field(
        default_factory=list, description="Relevant certifications"
    )
    keywords: list[str] = Field(
        default_factory=list, description="Important normalized keywords"
    )
    resume_url: str = Field(default="", description="Resume URL (Catbox or similar)")


def clean_keyword(keyword: str) -> str:
    """Clean and normalize keyword."""
    keyword = keyword.lower().strip()
    keyword = re.sub(r"[^a-z0-9\s]", "", keyword)
    keyword = re.sub(r"\s+", "_", keyword)
    return keyword


def extract_keywords(text: str) -> list[str]:
    """Extract keywords from resume text using LLM."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    keyword_llm = llm.with_structured_output(KeywordExtractionOutput)

    response = keyword_llm.invoke(
        [
            (
                "system",
                """
You are a keyword extraction assistant.
Extract the most important keywords from the given text.
Rules:
- Return maximum 8 keywords.
- Use only important business/domain/topic words.
- Avoid generic words like introduction, document, information, data.
- Prefer short phrases where needed.
- Return lowercase keywords.
""",
            ),
            ("human", text),
        ]
    )

    cleaned_keywords = []
    for keyword in response.keywords:
        keyword = clean_keyword(keyword)
        if keyword and keyword not in cleaned_keywords:
            cleaned_keywords.append(keyword)

    return cleaned_keywords[:8]


def clean_metadata_for_pinecone(metadata_dict: dict) -> dict:
    """Remove None/null values and incompatible types from metadata."""
    cleaned = {}
    for key, value in metadata_dict.items():
        if value is None:
            if key == "years_of_experience":
                cleaned[key] = 0.0
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        elif isinstance(value, list):
            if all(isinstance(item, str) for item in value):
                cleaned[key] = value

    if "years_of_experience" not in cleaned:
        cleaned["years_of_experience"] = 0.0

    return cleaned


def extract_metadata(
    resume_text: str, candidate_email: str, keywords: list[str]
) -> dict:
    """Extract structured candidate metadata from resume using LLM."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    metadata_llm = llm.with_structured_output(CandidateMetadata)

    metadata = metadata_llm.invoke(
        [
            (
                "system",
                """
You are a resume parsing assistant.
Extract structured candidate metadata.
Rules:
- Return valid structured output only.
- Keep skillset concise and deduplicated.
- If a value is missing, return empty string or empty list.
- If years_of_experience is missing, return 0.
- candidate_id should be lowercase, with underscores, and derived from email when possible.
- Make sure to extract candidate_name.
""",
            ),
            (
                "human",
                f"""
CANDIDATE_EMAIL: {candidate_email}
PRECOMPUTED_KEYWORDS: {keywords}

RESUME_TEXT:
{resume_text}
""",
            ),
        ]
    )

    metadata.email = candidate_email
    metadata.resume_url = ""

    if not metadata.keywords:
        metadata.keywords = keywords

    if metadata.years_of_experience is None:
        metadata.years_of_experience = 0.0

    return clean_metadata_for_pinecone(metadata.model_dump())


def store_candidate_in_pinecone(
    candidate_email: str,
    resume_text: str,
    resume_url: str,
    candidate_id: Optional[str] = None,
) -> dict:
    """
    Process resume, extract metadata, create embeddings, and store in Pinecone.

    Args:
        candidate_email: Email of the candidate
        resume_text: Full resume text content
        resume_url: Public URL of the resume (Catbox)
        candidate_id: Optional custom candidate ID. If not provided, will be generated.

    Returns:
        dict with candidate metadata and storage status
    """
    index = get_pinecone_index()
    model = get_embedding_model()

    keywords = extract_keywords(resume_text)
    metadata = extract_metadata(resume_text, candidate_email, keywords)

    if not candidate_id:
        candidate_id = metadata.get("candidate_id", candidate_email.split("@")[0])

    metadata["resume_url"] = resume_url

    summary = metadata.get("summary", resume_text[:500])
    embeddings = model.encode(summary).tolist()

    vector_record = {
        "id": candidate_id,
        "values": embeddings,
        "metadata": metadata,
    }

    index.upsert(vectors=[vector_record])

    return metadata
