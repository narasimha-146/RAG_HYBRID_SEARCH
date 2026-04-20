import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from app.config import GOOGLE_API_KEY
from app.utils import extract_clean_context

os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)


def build_prompt(context_list, query):
    context = "\n\n".join(context_list[:5])

    return f"""
You are a helpful AI assistant.

Use the context below to answer the question.
If the context is insufficient, use general knowledge.

Context:
{context}

---------------------

Question:
{query}

Answer:
"""


def run_rag(query, retriever_fn):
    results = retriever_fn(query)

    context = extract_clean_context(results)

    prompt = build_prompt(context, query)

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    return context, response.content
