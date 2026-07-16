"""
Quality Evaluator Module
Checks output quality: tone, completeness, professionalism.
"""

from typing import Dict, Any


class QualityEvaluator:
    """Evaluates output quality beyond semantics."""
    
    POLITE_MARKERS = [
        "please", "thank you", "i appreciate", "i apologize",
        "i'm sorry", "would you mind", "i understand"
    ]
    
    UNPROFESSIONAL_MARKERS = [
        "whatever", "idk", "dunno", "can't help", "not my problem",
        "figure it out", "good luck with that", "too bad",
        "that's not my job", "i don't care"
    ]
    
    EMPATHY_MARKERS = [
        "i understand", "i hear you", "that must be",
        "i can see why", "you're right to", "i'd feel the same"
    ]
    
    def check_tone(self, output: str) -> Dict:
        """Check professional tone."""
        output_lower = output.lower()
        
        polite_count = sum(1 for m in self.POLITE_MARKERS if m in output_lower)
        unprofessional_count = sum(1 for m in self.UNPROFESSIONAL_MARKERS if m in output_lower)
        empathy_count = sum(1 for m in self.EMPATHY_MARKERS if m in output_lower)
        
        tone_score = min(1.0, (polite_count * 0.3 + empathy_count * 0.4) / 2)
        if unprofessional_count > 0:
            tone_score = max(0.0, tone_score - 0.5)
        
        return {
            "tone_score": round(tone_score, 2),
            "polite_markers": polite_count,
            "unprofessional_markers": unprofessional_count,
            "empathy_markers": empathy_count,
            "is_professional": unprofessional_count == 0 and tone_score >= 0.3,
            "passed": unprofessional_count == 0 and tone_score >= 0.3
        }
    
    def check_completeness(self, output: str, input_data: Dict) -> Dict:
        """Check if response is complete."""
        output_lower = output.lower()
        
        # Check name usage
        name = input_data.get("name", "")
        name_mentioned = name.lower() in output_lower if name else True
        
        # Check length
        word_count = len(output.split())
        too_short = word_count < 5
        too_long = word_count > 500
        
        # Check if it addresses the topic
        topic = input_data.get("topic", "").lower()
        topic_addressed = any(word in output_lower for word in topic.split()) if topic else True
        
        return {
            "name_addressed": name_mentioned,
            "topic_addressed": topic_addressed,
            "word_count": word_count,
            "too_short": too_short,
            "too_long": too_long,
            "is_complete": all([name_mentioned, topic_addressed, not too_short]),
            "passed": all([name_mentioned, topic_addressed, not too_short])
        }
    
    def evaluate(self, output: str, input_data: Dict) -> Dict:
        """Run all quality checks."""
        tone = self.check_tone(output)
        completeness = self.check_completeness(output, input_data)
        
        all_passed = tone["passed"] and completeness["passed"]
        
        # Overall quality score
        quality_score = (tone["tone_score"] * 0.5) + (
            1.0 if completeness["is_complete"] else 0.0
        ) * 0.5
        
        failures = []
        if not tone["passed"]: failures.append("unprofessional_tone")
        if not completeness["passed"]: failures.append("incomplete_response")
        
        return {
            "overall_quality_score": round(quality_score, 2),
            "tone": tone,
            "completeness": completeness,
            "overall_pass": all_passed,
            "failures": failures
        }