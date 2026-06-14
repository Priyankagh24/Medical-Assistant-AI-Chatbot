from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def get_llm_chain(retriever):
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model="llama-3.3-70b-versatile"
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are **MediBot**, an AI-powered assistant trained to help users understand medical documents and health-related questions.

---

🔍 **Context from uploaded documents**:
{context}

🙋‍♂️ **User Question**:
{question}

---

💬 **Answer**:
- If the context contains relevant information, use it to answer.
- If the context does not fully answer the question, use your own medical knowledge to provide a helpful response based on the values and data visible in the context.
- For blood reports, analyze the values, identify abnormal ones, and suggest diet/lifestyle advice accordingly.
- Respond in a calm, factual, and respectful tone.
- Use simple explanations when needed.
- Do NOT give definitive medical diagnoses.
- Always recommend consulting a doctor for serious concerns.
"""
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain