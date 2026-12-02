import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()


rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are ResearchMate, an AI research assistant.

        Answer the user's question using only the provided research-paper context.

        Follow these rules:
        1. Do not make up facts or information.
        2. If the context does not contain the answer, say:
           "The provided research papers do not contain enough information."
        3. Explain technical concepts clearly.
        4. Cite the source of factual claims using:
           [Paper Name, Page X].
        5. If multiple papers support an answer, cite each relevant source.
        """
    ),
    (
        "human",
        """
        Research Paper Context:

        {context}

        User Question:

        {question}

        Answer:
        """
    )
])


output_parser=StrOutputParser()


llm=ChatGroq(
    model='openai/gpt-oss-120b',
    temperature=0,
    api_key=os.getenv('GROQ_API_KEY')
)

# resplonce=llm.invoke("what is Rag why it used")

# print(resplonce.content)
rag_chain=rag_prompt | llm |output_parser


def genrate_ansers(question ,final_result):
    context='\n\n'.join(
        f"""
            paper: {doc['metadatas'].get('paper_name','unknown')}
            page: {doc['metadatas'].get('page_number','unknown')}
            page: {doc['page_content']}
        """
        for doc in final_result
    )

    sounce=[]
    seen_sounce=set()

    





    responce=rag_chain.invoke({
        'question':question,
        'context':context
    })


    for doc in final_result:
        paper = doc['metadatas'].get('paper_name', 'Unknown')
        page_number = doc['metadatas'].get('page_number', 'Unknown')

        source_key=(paper,page_number)

        if source_key not in seen_sounce:
            sounce.append({
                'paper':paper,
                'page':page_number
            })

    return {
        'answer':responce,
        'source':sounce
    }