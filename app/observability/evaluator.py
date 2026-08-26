import re
from typing import List, Dict, Any, Tuple, Optional
from app.observability.models import RetrievedChunk, RerankedChunk


class RAGEvaluator:
    """
    Evaluator for RAG pipeline outputs:
    1. Faithfulness: Degree to which generated claims are substantiated by retrieved context.
    2. Citation Coverage: Proportion of factual sentences supported with explicit [Doc: chunk_id] citations.
    3. Grounding Verification: Verifies alignment and refusal safety.
    """

    REFUSAL_PATTERNS = [
        r"insufficient context",
        r"not enough information",
        r"cannot answer based on the provided context",
        r"context does not contain",
        r"context does not provide",
        r"i do not have enough information",
    ]

    def __init__(self):
        pass

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences while preserving citation brackets with dots e.g. [doc.md:chunk_0]."""
        if not text:
            return []
        placeholders = []
        def replace_bracket(match):
            placeholders.append(match.group(0))
            return f"__CIT_TAG_{len(placeholders)-1}__"
        
        masked = re.sub(r"\[[^\]]+\]", replace_bracket, text)
        raw_sentences = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", masked) if s.strip()]
        
        restored = []
        for s in raw_sentences:
            for i, ph in enumerate(placeholders):
                s = s.replace(f"__CIT_TAG_{i}__", ph)
            if s.strip():
                restored.append(s.strip())
        return restored

    def extract_claims(self, text: str) -> List[str]:
        """Split text into distinct sentences/claims, stripping citations."""
        if not text:
            return []
        sentences = self._split_into_sentences(text)
        cleaned_sentences = []
        for s in sentences:
            cleaned = re.sub(r"\[(?:Doc:\s*)?[a-zA-Z0-9_\.\-:]+\]", "", s).strip()
            if cleaned:
                cleaned_sentences.append(cleaned)
        return cleaned_sentences

    def extract_citations(self, text: str) -> List[str]:
        """Extract all inline citations e.g. [Doc: chunk_123], [doc.md:chunk_1], or [chunk_123]."""
        if not text:
            return []
        patterns = [
            r"\[Doc:\s*([a-zA-Z0-9_\.\-:]+)\]",
            r"\[([a-zA-Z0-9_\.\-:]+)\]",
        ]
        citations = []
        for pat in patterns:
            matches = re.findall(pat, text, re.IGNORECASE)
            for m in matches:
                if m not in citations:
                    citations.append(m)
                # If compound citation like doc.md:chunk_1, also allow matching either part
                if ":" in m:
                    parts = m.split(":")
                    for p in parts:
                        if p and p not in citations:
                            citations.append(p)
        return citations

    def is_refusal(self, text: str) -> bool:
        """Check if LLM returned an honest refusal due to missing context."""
        if not text:
            return False
        text_lower = text.lower()
        for pat in self.REFUSAL_PATTERNS:
            if re.search(pat, text_lower):
                return True
        return False

    def evaluate_faithfulness(
        self,
        answer: str,
        retrieved_contexts: List[str]
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """
        Evaluate faithfulness score between 0.0 and 1.0.
        Returns: (faithfulness_score, claim_audit_list)
        """
        if not answer:
            return 0.0, []

        if self.is_refusal(answer):
            # An honest refusal is 100% faithful to the grounding constraint
            return 1.0, [{"claim": answer, "supported": True, "reason": "Appropriate refusal"}]

        if not retrieved_contexts:
            return 0.0, [{"claim": answer, "supported": False, "reason": "No context available"}]

        claims = self.extract_claims(answer)
        if not claims:
            return 1.0, []

        combined_context = " ".join(retrieved_contexts).lower()
        context_words = set(re.findall(r"\b\w{3,}\b", combined_context))

        claim_audits = []
        supported_count = 0

        for claim in claims:
            claim_words = re.findall(r"\b\w{3,}\b", claim.lower())
            if not claim_words:
                continue

            # Check overlap and key entity presence
            matched_words = [w for w in claim_words if w in context_words]
            overlap_ratio = len(matched_words) / len(claim_words) if claim_words else 0.0

            # Substring matching or high keyword overlap
            is_supported = (overlap_ratio >= 0.55) or any(
                claim.lower()[:30] in ctx.lower() for ctx in retrieved_contexts
            )

            if is_supported:
                supported_count += 1
                claim_audits.append({
                    "claim": claim,
                    "supported": True,
                    "overlap_ratio": round(overlap_ratio, 2)
                })
            else:
                claim_audits.append({
                    "claim": claim,
                    "supported": False,
                    "overlap_ratio": round(overlap_ratio, 2),
                    "reason": "Claim words not found in retrieved context"
                })

        score = supported_count / len(claims) if claims else 1.0
        return round(score, 4), claim_audits

    def evaluate_citation_coverage(
        self,
        answer: str,
        valid_chunk_ids: List[str]
    ) -> Tuple[float, List[str], List[str]]:
        """
        Calculate citation coverage score [0.0, 1.0].
        Returns: (coverage_score, valid_citations, invalid_citations)
        """
        if not answer:
            return 0.0, [], []

        if self.is_refusal(answer):
            return 1.0, [], []

        raw_sentences = self._split_into_sentences(answer)
        if not raw_sentences:
            return 1.0, [], []

        valid_chunk_set = set(valid_chunk_ids)
        all_citations = self.extract_citations(answer)

        valid_citations = [c for c in all_citations if c in valid_chunk_set]
        invalid_citations = [c for c in all_citations if c not in valid_chunk_set]

        # Check how many factual sentences contain at least one valid citation
        cited_sentences_count = 0
        for s in raw_sentences:
            s_cits = self.extract_citations(s)
            if any(c in valid_chunk_set for c in s_cits):
                cited_sentences_count += 1

        coverage = cited_sentences_count / len(raw_sentences) if raw_sentences else 0.0
        return round(coverage, 4), valid_citations, invalid_citations

    def evaluate_trace(
        self,
        query: str,
        answer: str,
        retrieved_chunks: List[RetrievedChunk],
        reranked_chunks: Optional[List[RerankedChunk]] = None
    ) -> Dict[str, Any]:
        """Complete evaluation of a RAG query execution."""
        # Use reranked chunks if available, else retrieved
        chunks_to_check = reranked_chunks if reranked_chunks else retrieved_chunks
        contexts = [c.text for c in chunks_to_check]
        valid_ids = [c.chunk_id for c in chunks_to_check] + [c.doc_id for c in chunks_to_check]

        faithfulness, claim_audits = self.evaluate_faithfulness(answer, contexts)
        citation_cov, valid_cits, invalid_cits = self.evaluate_citation_coverage(answer, valid_ids)

        is_grounded = (faithfulness >= 0.85) and (citation_cov >= 0.70 or self.is_refusal(answer))

        return {
            "faithfulness_score": faithfulness,
            "citation_coverage": citation_cov,
            "is_grounded": is_grounded,
            "valid_citations": valid_cits,
            "invalid_citations": invalid_cits,
            "claim_audits": claim_audits,
            "is_refusal": self.is_refusal(answer),
        }


# Global instance
rag_evaluator = RAGEvaluator()
