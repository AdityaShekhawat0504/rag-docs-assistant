"""Retrieval-augmented question answering with citations and a grounding check.

Pipeline
1. Retrieve the top-k chunks from Chroma (with relevance scores).
2. If nothing is relevant enough, refuse instead of guessing.
3. Ask the LLM to answer ONLY from the numbered context and cite [n] after every sentence.
4. Grounding check (no extra LLM call): every sentence must cite a real chunk, and the
   cited chunk must share enough content words with the sentence. Weak sentences are flagged.
"""
import warnings
from dataclasses import dataclass, field
from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag import config
from rag.grounding import grounding_flags
from rag.store import get_store

# Chroma's L2-based relevance can dip below 0 for unrelated questions; those are refused anyway.
warnings.filterwarnings("ignore", message="Relevance scores must be between 0 and 1")

MIN_RELEVANCE = 0.25  # below this the question is treated as out of scope

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions using ONLY the numbered context passages. "
     "After every sentence put the passage number(s) you used, like [1] or [2][3]. "
     "If the context does not contain the answer, reply exactly: "
     "\"I could not find this in the documents.\" Do not use outside knowledge."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

@dataclass
class Answer:
    question: str
    text: str
    sources: list = field(default_factory=list)   # [(n, source, page, score)]
    flags: list = field(default_factory=list)     # sentences that failed the grounding check
    refused: bool = False


@lru_cache(maxsize=1)
def _chain():
    return PROMPT | ChatOpenAI(model=config.LLM_MODEL, temperature=0) | StrOutputParser()


def ask(question: str, k: int | None = None) -> Answer:
    k = k or config.TOP_K
    hits = get_store().similarity_search_with_relevance_scores(question, k=k)
    if not hits or max(score for _, score in hits) < MIN_RELEVANCE:
        return Answer(question, "I could not find this in the documents.", refused=True)

    chunks = [doc for doc, _ in hits]
    context = "\n\n".join(
        f"[{i}] ({d.metadata.get('source')}, p. {d.metadata.get('page')})\n{d.page_content}"
        for i, d in enumerate(chunks, 1)
    )
    text = _chain().invoke({"context": context, "question": question})

    sources = [(i, d.metadata.get("source"), d.metadata.get("page"), round(s, 3))
               for i, (d, s) in enumerate(hits, 1)]
    refused = text.strip().startswith("I could not find")
    flags = [] if refused else grounding_flags(text, chunks)
    return Answer(question, text, sources, flags, refused)
