
from langchain_ollama import ChatOllama


LLM_MODEL = "qwen3:8b"


class RAGApplication:

    def __init__(self, vector_store):

        self.vector_store = vector_store

        self.retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )

        self.llm = ChatOllama(
            model=LLM_MODEL,
            temperature=0
        )

    def retrieve(self, question):

        return self.retriever.invoke(question)

    def generate_answer(self, question, documents):

        context = "\n\n".join(
            [
                f"Source: {doc.metadata.get('source', 'Unknown')}\n"
                f"Content: {doc.page_content}"
                for doc in documents
            ]
        )

        prompt = f"""
You are a helpful technical assistant.

Answer the question using only the provided context.

If the answer is unavailable, say you don't know.
Do not invent information.

Context:
{context}

Question:
{question}

Answer:
"""

        response = self.llm.invoke(prompt)

        return response.content

    def ask(self, question):

        documents = self.retrieve(question)

        answer = self.generate_answer(
            question,
            documents
        )

        return answer, documents
