import os
import pandas as pd
import streamlit as st
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Page setup
st.set_page_config(
    page_title="AutoAssist RAG Chatbot",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 AutoAssist RAG Chatbot")
st.write("Ask questions from automotive complaint data.")

# Load embedding model
@st.cache_resource
def load_vector_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # If vector database does not exist, create it from cleaned_complaints.csv
    if not os.path.exists("vector_db"):
        df = pd.read_csv("cleaned_complaints.csv")

        documents = []

        for _, row in df.iterrows():
            doc = Document(
                page_content=row["search_text"],
                metadata={
                    "complaint_id": str(row["complaint_id"]),
                    "make": str(row["make"]),
                    "model": str(row["model"]),
                    "year": str(row["year"]),
                    "component": str(row["component"])
                }
            )
            documents.append(doc)

        vector_db = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory="vector_db"
        )
    else:
        vector_db = Chroma(
            persist_directory="vector_db",
            embedding_function=embeddings
        )

    return vector_db

vector_db = load_vector_db()
retriever = vector_db.as_retriever(search_kwargs={"k": 3})


def generate_basic_answer(docs):
    answer = "Based on the retrieved complaint records, I found the following relevant complaints:\n\n"

    for i, doc in enumerate(docs, start=1):
        metadata = doc.metadata

        answer += f"{i}. Complaint ID: {metadata.get('complaint_id')}\n"
        answer += f"   Vehicle: {metadata.get('year')} {metadata.get('make')} {metadata.get('model')}\n"
        answer += f"   Component: {metadata.get('component')}\n"

        complaint_lines = doc.page_content.split("\n")
        complaint_text = ""

        for line in complaint_lines:
            if line.startswith("Complaint:"):
                complaint_text = line.replace("Complaint:", "").strip()

        answer += f"   Complaint: {complaint_text}\n\n"

    answer += "Summary:\n"
    answer += "The retrieved records indicate issues related to the user question based on the complaint records shown above.\n\n"

    answer += "Suggested next action for customer support:\n"
    answer += "Ask the customer for vehicle model year, mileage, exact symptom, when the issue occurs, warning messages, and whether the issue is repeatable."

    return answer


# User input
question = st.text_input("Ask your question:")

if st.button("Ask"):
    if question.strip() == "":
        st.warning("Please enter a question.")
    else:
        docs = retriever.invoke(question)
        answer = generate_basic_answer(docs)

        st.subheader("Chatbot Answer")
        st.write(answer)

        st.subheader("Source Records Used")

        for i, doc in enumerate(docs, start=1):
            with st.expander(f"Source {i}"):
                st.write(doc.page_content)
                st.json(doc.metadata)