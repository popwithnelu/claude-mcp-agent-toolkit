"""Real tools exposed by the MCP server (also directly unit-testable)."""
import ast
import operator
import os
import re
from collections import Counter

DOCS = {
    "rag-guide": "Retrieval augmented generation grounds a language model on retrieved documents. Chunking, embeddings and vector search are the core building blocks of a RAG pipeline.",
    "mcp-intro": "The Model Context Protocol (MCP) is an open standard for connecting AI applications to external tools and data sources through a common client-server protocol.",
    "prompt-caching": "Prompt caching lets you reuse stable prompt prefixes across Claude API calls, reducing latency and cost for repeated context such as long instructions or documents.",
}

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow}


def document_search(query: str) -> list[dict]:
    q = set(query.lower().split())
    hits = []
    for doc_id, text in DOCS.items():
        score = len(q & set(text.lower().split()))
        if score:
            hits.append({"doc_id": doc_id, "score": score, "text": text})
    return sorted(hits, key=lambda h: -h["score"])


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    raise ValueError("unsupported expression")


def calculator(expression: str) -> float:
    """Safely evaluate an arithmetic expression (no names, no calls)."""
    return _eval_node(ast.parse(expression, mode="eval"))


def text_stats(text: str) -> dict:
    """Basic statistics for a piece of text: size, sentences, top words."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    top = Counter(w for w in words if len(w) > 2).most_common(3)
    return {"characters": len(text), "words": len(words),
            "sentences": len(sentences),
            "avg_words_per_sentence": round(len(words) / len(sentences), 2) if sentences else 0.0,
            "top_words": [{"word": w, "count": c} for w, c in top]}

_STOPWORDS = frozenset(
    "a an the and or but if then else of at by for with about to from in on is are was were be been it its this that these those as".split())


def word_frequency(text: str, limit: int = 10) -> dict:
    """Word frequencies for a text, excluding common stopwords.

    Returns the total/distinct word counts and the most frequent
    content words (ties broken alphabetically for stable output).
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    words = re.findall(r"[a-z0-9']+", text.lower())
    counts = Counter(w for w in words if w not in _STOPWORDS)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return {"total_words": len(words), "distinct_words": len(counts),
            "frequencies": [{"word": w, "count": c} for w, c in ranked]}

def file_summarizer(path: str, max_chars: int = 200) -> dict:
    with open(path) as f:
        text = f.read()
    words = text.split()
    return {"path": os.path.basename(path), "word_count": len(words),
            "summary": text[:max_chars].strip()}


TOOLS = {
    "document_search": {
        "description": "Search the built-in document collection for a query.",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        "handler": lambda a: document_search(a["query"]),
    },
    "calculator": {
        "description": "Evaluate an arithmetic expression safely.",
        "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
        "handler": lambda a: calculator(a["expression"]),
    },
    "text_stats": {
        "description": "Compute word, sentence and top-word statistics for a text.",
        "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        "handler": lambda a: text_stats(a["text"]),
    },
    "word_frequency": {
        "description": "Count word frequencies in a text, excluding common stopwords.",
        "input_schema": {"type": "object", "properties": {"text": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["text"]},
        "handler": lambda a: word_frequency(a["text"], a.get("limit", 10)),
    },
    "file_summarizer": {
        "description": "Summarize a local text file (word count + excerpt).",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        "handler": lambda a: file_summarizer(a["path"]),
    },
}
