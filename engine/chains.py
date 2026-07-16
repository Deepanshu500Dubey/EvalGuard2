"""
LangChain Chains Module
LCEL chains for prompt testing.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def create_prompt_chain(template: str, llm):
    """Creates a basic prompt chain using LCEL."""
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    return chain