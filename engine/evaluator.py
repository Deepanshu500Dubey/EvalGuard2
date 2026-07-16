"""
Semantic Evaluator Module
Compares outputs using sentence embeddings.
"""

import time
from typing import List, Dict, Any
from dataclasses import dataclass
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class EvaluationDetail:
    """Single test evaluation"""
    test_id: str
    similarity: float
    latency: float
    passed: bool
    expected_preview: str = ""
    actual_preview: str = ""
    category: str = "general"


@dataclass
class EvaluationReport:
    """Complete evaluation report"""
    summary: Dict[str, Any]
    details: List[EvaluationDetail]
    threshold: float = 0.7


class Evaluator:
    """Semantic evaluator using sentence embeddings."""
    
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate cosine similarity between two texts."""
        if not text1 or not text2:
            return 0.0
        if text1 == text2:
            return 1.0
        
        emb1 = self.model.encode([text1])[0]
        emb2 = self.model.encode([text2])[0]
        similarity = cosine_similarity([emb1], [emb2])[0][0]
        return float(max(0.0, min(1.0, similarity)))
    
    def evaluate(self, results: List, threshold: float = 0.7) -> EvaluationReport:
        """Evaluate all test results."""
        details = []
        for result in results:
            similarity = self.semantic_similarity(result.expected, result.actual)
            details.append(EvaluationDetail(
                test_id=result.test_id,
                similarity=round(similarity, 4),
                latency=result.latency,
                passed=similarity >= threshold,
                expected_preview=result.expected[:100],
                actual_preview=result.actual[:100],
                category=result.category
            ))
        
        total = len(details)
        passed = sum(1 for d in details if d.passed)
        
        summary = {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": f"{(passed/total)*100:.1f}%" if total > 0 else "0%",
            "average_similarity": round(float(np.mean([d.similarity for d in details])), 4),
            "verdict": "PASS" if passed == total else "FAIL"
        }
        
        return EvaluationReport(summary=summary, details=details, threshold=threshold)