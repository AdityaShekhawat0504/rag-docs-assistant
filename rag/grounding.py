"""Grounding check: every answer sentence must cite a real passage that supports it.

Pure Python with no model or network calls, so it is cheap to run and easy to test.
"""
import re

SUPPORT_THRESHOLD = 0.5  # share of a sentence's content words found in its cited chunks

STOP = set("""a an the and or of to in on for with by is are was were be been this that these those it its as at from
which who whom what when where how not no shall may must can will would should could under into than then there their
any all each such other also per""".split())


def _words(s: str) -> set:
    return {w for w in re.findall(r"[a-zA-ZäöüÄÖÜß0-9]+", s.lower()) if len(w) > 2 and w not in STOP}


def _sentences(text: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"])", text) if s.strip()]


def grounding_flags(answer: str, chunks: list) -> list:
    flags = []
    for sent in _sentences(answer):
        cited = [int(n) for n in re.findall(r"\[(\d+)\]", sent)]
        body = re.sub(r"\[\d+\]", "", sent)
        if not cited:
            flags.append(("no citation", body))
            continue
        if any(n < 1 or n > len(chunks) for n in cited):
            flags.append(("cites a passage that does not exist", body))
            continue
        words = _words(body)
        if not words:
            continue
        support_text = " ".join(chunks[n - 1].page_content for n in cited)
        support = len(words & _words(support_text)) / len(words)
        if support < SUPPORT_THRESHOLD:
            flags.append((f"weak support ({support:.0%})", body))
    return flags
