"""
Prompt Runner Module
Executes prompt templates against test datasets.
"""

import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import json


@dataclass
class TestResult:
    """Result of a single test case"""
    test_id: str
    input: Dict[str, Any]
    expected: str
    actual: str
    latency: float
    category: str = "general"
    error: Optional[str] = None


class PromptRunner:
    """Executes prompts and collects results."""
    
    def __init__(self, chain):
        self.chain = chain
    
    def run_test_case(self, test_case: Dict[str, Any]) -> TestResult:
        """Execute a single test case."""
        start = time.perf_counter()
        error = None
        
        try:
            actual_output = self.chain.invoke(test_case["input"])
            if hasattr(actual_output, 'content'):
                actual_output = actual_output.content
        except Exception as e:
            actual_output = f"ERROR: {str(e)}"
            error = str(e)
        
        latency = time.perf_counter() - start
        
        return TestResult(
            test_id=test_case["id"],
            input=test_case["input"],
            expected=test_case.get("expected_output", ""),
            actual=str(actual_output),
            latency=round(latency, 3),
            category=test_case.get("category", "general"),
            error=error
        )
    
    def run_all(self, dataset_list: List[Dict]) -> List[TestResult]:
        """Run all test cases."""
        return [self.run_test_case(case) for case in dataset_list]


class LangChainPromptRunner(PromptRunner):
    """Runner that creates LangChain chains from templates."""
    
    def __init__(self, template: str, llm):
        from engine.chains import create_prompt_chain
        chain = create_prompt_chain(template, llm)
        super().__init__(chain)
        self.template = template
        self.llm = llm
    
    @classmethod
    def from_file(cls, template_path: str, llm):
        template = Path(template_path).read_text(encoding='utf-8')
        return cls(template, llm)