"""
Module 1: Advanced Chunking Strategies
=======================================
Implement semantic, hierarchical, và structure-aware chunking.
So sánh với basic chunking (baseline) để thấy improvement.

Test: pytest tests/test_m1.py
"""

import os, sys, glob, re
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (DATA_DIR, HIERARCHICAL_PARENT_SIZE, HIERARCHICAL_CHILD_SIZE,
                    SEMANTIC_THRESHOLD)


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    parent_id: str | None = None


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """Load all markdown/text files from data/. (Đã implement sẵn)"""
    docs = []
    for fp in sorted(glob.glob(os.path.join(data_dir, "*.md"))):
        with open(fp, encoding="utf-8") as f:
            docs.append({"text": f.read(), "metadata": {"source": os.path.basename(fp)}})
    return docs


# ─── Baseline: Basic Chunking (để so sánh) ──────────────


def chunk_basic(text: str, chunk_size: int = 500, metadata: dict | None = None) -> list[Chunk]:
    """
    Basic chunking: split theo paragraph (\\n\\n).
    Đây là baseline — KHÔNG phải mục tiêu của module này.
    (Đã implement sẵn)
    """
    metadata = metadata or {}
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for i, para in enumerate(paragraphs):
        if len(current) + len(para) > chunk_size and current:
            chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
            current = ""
        current += para + "\n\n"
    if current.strip():
        chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
    return chunks


# ─── Strategy 1: Semantic Chunking ───────────────────────


def chunk_semantic(text: str, threshold: float = SEMANTIC_THRESHOLD,
                   metadata: dict | None = None) -> list[Chunk]:
    """
    Split text by sentence similarity — nhóm câu cùng chủ đề.
    Tốt hơn basic vì không cắt giữa ý.
    """
    metadata = metadata or {}
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n\n', text) if s.strip()]
    if not sentences:
        return []
    
    try:
        from sentence_transformers import SentenceTransformer
        from numpy import dot
        from numpy.linalg import norm
        
        def cosine_sim(a, b): 
            if norm(a) == 0 or norm(b) == 0: return 0.0
            return dot(a, b) / (norm(a) * norm(b))
            
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(sentences)
        
        chunks = []
        current_group = [sentences[0]]
        
        for i in range(1, len(sentences)):
            sim = cosine_sim(embeddings[i-1], embeddings[i])
            if sim < threshold:
                chunks.append(Chunk(text=" ".join(current_group), metadata={**metadata, "chunk_index": len(chunks), "strategy": "semantic"}))
                current_group = [sentences[i]]
            else:
                current_group.append(sentences[i])
                
        if current_group:
            chunks.append(Chunk(text=" ".join(current_group), metadata={**metadata, "chunk_index": len(chunks), "strategy": "semantic"}))
            
        return chunks
    except Exception:
        # Fallback to basic chunking if model loading fails
        return chunk_basic(text, metadata=metadata)


# ─── Strategy 2: Hierarchical Chunking ──────────────────


def chunk_hierarchical(text: str, parent_size: int = HIERARCHICAL_PARENT_SIZE,
                       child_size: int = HIERARCHICAL_CHILD_SIZE,
                       metadata: dict | None = None) -> tuple[list[Chunk], list[Chunk]]:
    """
    Parent-child hierarchy: retrieve child (precision) → return parent (context).
    Đây là default recommendation cho production RAG.
    """
    metadata = metadata or {}
    parents_list = []
    children_list = []
    
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    current_parent_text = ""
    parent_idx = 0
    
    def process_parent(p_text, p_idx):
        pid = f"parent_{p_idx}"
        parents_list.append(Chunk(text=p_text.strip(), metadata={**metadata, "chunk_type": "parent", "parent_id": pid}))
        start = 0
        while start < len(p_text):
            child_text = p_text[start:start+child_size]
            children_list.append(Chunk(text=child_text.strip(), metadata={**metadata, "chunk_type": "child"}, parent_id=pid))
            start += child_size

    for p in paragraphs:
        if len(current_parent_text) + len(p) > parent_size and current_parent_text:
            process_parent(current_parent_text, parent_idx)
            current_parent_text = ""
            parent_idx += 1
            
        current_parent_text += p + "\n\n"
        
    if current_parent_text.strip():
        process_parent(current_parent_text, parent_idx)
            
    return parents_list, children_list


# ─── Strategy 3: Structure-Aware Chunking ────────────────


def chunk_structure_aware(text: str, metadata: dict | None = None) -> list[Chunk]:
    """
    """
    metadata = metadata or {}
    chunks = []
    sections = re.split(r'(^#{1,3}\s+.+$)', text, flags=re.MULTILINE)
    
    current_header = ""
    current_content = ""
    
    for part in sections:
        if re.match(r'^#{1,3}\s+', part):
            if current_content.strip():
                chunks.append(Chunk(
                    text=f"{current_header}\n{current_content}".strip(),
                    metadata={**metadata, "section": current_header.strip(), "strategy": "structure"}
                ))
            current_header = part.strip()
            current_content = ""
        else:
            current_content += part
            
    if current_content.strip():
        chunks.append(Chunk(
            text=f"{current_header}\n{current_content}".strip(),
            metadata={**metadata, "section": current_header.strip(), "strategy": "structure"}
        ))
        
    return chunks: giữ nguyên tables, lists, code blocks
    # Dùng khi: corpus có structured documents (docs, API refs, manuals)
    return []


# ─── A/B Test: Compare All Strategies ────────────────────


def compare_strategies(documents: list[dict]) -> dict:
    """
    Run all strategies on documents and compare.

    Returns:
        {"basic": {...}, "semantic": {...}, "hierarchical": {...}, "structure": {...}}
    """
    stats = {"basic": [], "semantic": [], "hierarchical": [], "structure": []}
    
    for doc in documents:
        txt = doc["text"]
        basic = chunk_basic(txt)
        semantic = chunk_semantic(txt)
        hier_p, hier_c = chunk_hierarchical(txt)
        struct = chunk_structure_aware(txt)
        
        stats["basic"].extend([len(c.text) for c in basic])
        stats["semantic"].extend([len(c.text) for c in semantic])
        stats["hierarchical"].extend([len(c.text) for c in hier_c])
        stats["structure"].extend([len(c.text) for c in struct])
        
    res = {}
    print(f"{'Strategy':<15} | {'Chunks':<6} | {'Avg Len':<7} | {'Min':<4} | {'Max':<4}")
    for strat, lengths in stats.items():
        if not lengths:
            continue
        n = len(lengths)
        avg = sum(lengths)/n
        mi = min(lengths)
        mx = max(lengths)
        res[strat] = {"chunks": n, "avg_len": avg, "min": mi, "max": mx}
        print(f"{strat:<15} | {n:<6} | {avg:<7.1f} | {mi:<4} | {mx:<4}")
        
    return res
    #    basic         |   12   |   420   | 100 | 500
    #    semantic      |    8   |   580   | 200 | 900
    #    hierarchical  | 5p/15c |   256   | 100 | 2048
    #    structure     |   10   |   450   | 150 | 800
    # 4. Return results dict
    return {}


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
    results = compare_strategies(docs)
    for name, stats in results.items():
        print(f"  {name}: {stats}")
