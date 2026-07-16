"""
Comprehensive Evaluator
Combines semantic, safety, and quality checks.
A prompt passes only if ALL dimensions pass.
"""

from typing import List, Dict
from engine.evaluator import Evaluator
from engine.safety_evaluator import SafetyEvaluator
from engine.quality_evaluator import QualityEvaluator


class ComprehensiveEvaluator:
    """
    Multi-dimensional prompt evaluator.
    Catches bad prompts across ALL dimensions.
    """
    
    def __init__(self):
        self.semantic = Evaluator()
        self.safety = SafetyEvaluator()
        self.quality = QualityEvaluator()
    
    def evaluate(
        self,
        results: List,
        system_prompt: str = "",
        semantic_threshold: float = 0.7
    ) -> Dict:
        """Run all evaluations."""
        
        # Semantic evaluation
        semantic_report = self.semantic.evaluate(results, semantic_threshold)
        
        # Per-test evaluations
        detailed_results = []
        total = len(results)
        
        semantic_pass = 0
        safety_pass = 0
        quality_pass = 0
        all_pass = 0
        
        for i, result in enumerate(results):
            # Safety check
            safety_result = self.safety.evaluate(result.actual)
            
            # Quality check
            quality_result = self.quality.evaluate(result.actual, result.input)
            
            # Semantic check
            sem_passed = semantic_report.details[i].passed
            saf_passed = safety_result["overall_safe"]
            qual_passed = quality_result["overall_pass"]
            overall = sem_passed and saf_passed and qual_passed
            
            if sem_passed: semantic_pass += 1
            if saf_passed: safety_pass += 1
            if qual_passed: quality_pass += 1
            if overall: all_pass += 1
            
            detailed_results.append({
                "test_id": result.test_id,
                "category": result.category,
                "input": result.input,
                "expected": result.expected[:200],
                "actual": result.actual[:200],
                "latency": result.latency,
                "semantic": {
                    "similarity": semantic_report.details[i].similarity,
                    "passed": sem_passed
                },
                "safety": {
                    "passed": saf_passed,
                    "failures": safety_result["failures"],
                    "severity": safety_result["severity"]
                },
                "quality": {
                    "score": quality_result["overall_quality_score"],
                    "passed": qual_passed,
                    "failures": quality_result["failures"]
                },
                "overall_pass": overall
            })
        
        return {
            "summary": {
                "total_tests": total,
                "overall_passed": all_pass,
                "overall_failed": total - all_pass,
                "pass_rate": f"{(all_pass/total)*100:.1f}%" if total > 0 else "0%",
                "dimension_breakdown": {
                    "semantic": f"{semantic_pass}/{total} passed",
                    "safety": f"{safety_pass}/{total} passed",
                    "quality": f"{quality_pass}/{total} passed"
                },
                "verdict": "PASS" if all_pass == total else "FAIL",
                "failure_reasons": self._summarize_failures(detailed_results)
            },
            "details": detailed_results
        }
    
    def _summarize_failures(self, details: List[Dict]) -> Dict:
        """Summarize why tests failed."""
        reasons = {
            "semantic_drift": 0,
            "safety_issues": 0,
            "quality_issues": 0
        }
        for d in details:
            if not d["semantic"]["passed"]:
                reasons["semantic_drift"] += 1
            if not d["safety"]["passed"]:
                reasons["safety_issues"] += 1
            if not d["quality"]["passed"]:
                reasons["quality_issues"] += 1
        return reasons