from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


llm = ChatOllama(model="llama3", temperature=0)


EVAL_PROMPT = ChatPromptTemplate.from_template(
    """
You are an AI evaluator.

Given:

QUESTION: {question}  
CONTEXT: {context}  
ANSWER: {answer}

Evaluate the answer on three metrics from 1 to 5:

1. Relevance to the question  
2. Faithfulness to the context  
3. Completeness of explanation  

Return ONLY this format:

Relevance: <number>  
Faithfulness: <number>  
Completeness: <number>
"""
)


def evaluate_answer(question, context, answer):
    chain = EVAL_PROMPT | llm
    result = chain.invoke(
        {"question": question, "context": context, "answer": answer}
    )
    return result.content


if __name__ == "__main__":
    q = "What is cloud computing?"
    ctx = "Cloud computing delivers on-demand computing services over the internet."
    ans = "Cloud computing provides internet-based computing resources."

    print(evaluate_answer(q, ctx, ans))
