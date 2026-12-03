from huggingface_hub.inference._generated.types import question_answering
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from researchmate.llm import llm

rewrite_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a query rewriting assistant for a research paper RAG system.

        Your task is to rewrite the user's question
        to improve document retrieval.

        Rules:
        1. Preserve the original meaning.
        2. Use clear and specific technical terminology.
        3. Do not answer the question.
        4. Do not introduce unsupported assumptions.
        5. Return only the rewritten query.
        """
    ),
    (
        "human",
        "Original question: {question}"
    )
])
output_parser=StrOutputParser()
rewrite_chain=rewrite_prompt | llm | output_parser


def rewrite_query(quetion):
    reriten_query=rewrite_chain.invoke({
        'question':quetion
    })

    return reriten_query







