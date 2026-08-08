import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import Chroma

from langchain_mistralai import (
    ChatMistralAI,
    MistralAIEmbeddings
)

from langchain_core.prompts import ChatPromptTemplate


# =========================================================
# 1. LOAD ENVIRONMENT VARIABLES
# =========================================================

load_dotenv()

if not os.getenv("MISTRAL_API_KEY"):
    st.error("❌ MISTRAL_API_KEY not found in .env file")
    st.stop()


# =========================================================
# 2. STREAMLIT PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Multi-Document RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Multi-Document RAG Assistant")

st.write(
    "Upload PDF and TXT files together and ask questions "
    "from all uploaded documents."
)


# =========================================================
# 3. UPLOAD PDF + TXT FILES
# =========================================================

uploaded_files = st.file_uploader(
    "📂 Upload PDF and TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)


# =========================================================
# 4. FUNCTION TO LOAD DOCUMENTS
# =========================================================

def load_documents(uploaded_files):

    all_documents = []

    for uploaded_file in uploaded_files:

        file_name = uploaded_file.name

        # -------------------------------------------------
        # PDF FILE
        # -------------------------------------------------

        if file_name.lower().endswith(".pdf"):

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as tmp_file:

                tmp_file.write(uploaded_file.getvalue())
                pdf_path = tmp_file.name

            loader = PyPDFLoader(pdf_path)

            documents = loader.load()

            # Add file name to metadata
            for doc in documents:
                doc.metadata["source"] = file_name
                doc.metadata["file_type"] = "PDF"

            all_documents.extend(documents)

            # Delete temporary file
            os.remove(pdf_path)


        # -------------------------------------------------
        # TXT FILE
        # -------------------------------------------------

        elif file_name.lower().endswith(".txt"):

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".txt"
            ) as tmp_file:

                tmp_file.write(uploaded_file.getvalue())
                txt_path = tmp_file.name

            loader = TextLoader(
                txt_path,
                encoding="utf-8"
            )

            documents = loader.load()

            # Add file name to metadata
            for doc in documents:
                doc.metadata["source"] = file_name
                doc.metadata["file_type"] = "TXT"

            all_documents.extend(documents)

            # Delete temporary file
            os.remove(txt_path)

    return all_documents


# =========================================================
# 5. SPLIT DOCUMENTS
# =========================================================

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    return chunks


# =========================================================
# 6. CREATE EMBEDDINGS
# =========================================================

@st.cache_resource
def get_embeddings():

    embeddings = MistralAIEmbeddings(
        model="mistral-embed"
    )

    return embeddings


# =========================================================
# 7. CREATE VECTOR DATABASE
# =========================================================

def create_vectorstore(chunks):

    embeddings = get_embeddings()

    # IMPORTANT:
    # No persist_directory here.
    #
    # This avoids:
    # "attempt to write a readonly database"

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vectorstore


# =========================================================
# 8. CREATE LLM
# =========================================================

@st.cache_resource
def get_llm():

    llm = ChatMistralAI(
        model="mistral-small-2506",
        temperature=0.2
    )

    return llm


# =========================================================
# 9. PROMPT
# =========================================================

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are an expert Multi-Document AI Assistant.

Answer ONLY using the provided context.

Rules:

1. Do not hallucinate.
2. Do not use outside knowledge.
3. If the answer is not present in the context,
   say exactly:

   "I could not find the answer in the uploaded documents."

4. Give clear and concise answers.
5. If possible, mention the source file.
6. If information comes from multiple documents,
   combine the relevant information.
"""
        ),

        (
            "human",
            """
Context:

{context}


Question:

{question}
"""
        )
    ]
)


# =========================================================
# 10. MAIN APPLICATION
# =========================================================

if uploaded_files:

    st.divider()

    st.subheader("📁 Uploaded Files")

    for file in uploaded_files:

        if file.name.lower().endswith(".pdf"):

            st.write(f"📕 {file.name}")

        elif file.name.lower().endswith(".txt"):

            st.write(f"📄 {file.name}")


    # -----------------------------------------------------
    # CREATE VECTOR DATABASE BUTTON
    # -----------------------------------------------------

    if st.button(
        "🚀 Create Vector Database",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "📖 Reading PDF and TXT files..."
            ):

                documents = load_documents(
                    uploaded_files
                )


            st.success(
                f"✅ Documents loaded: {len(documents)}"
            )


            # -------------------------------------------------
            # SPLIT
            # -------------------------------------------------

            with st.spinner(
                "✂️ Splitting documents into chunks..."
            ):

                chunks = split_documents(
                    documents
                )


            st.success(
                f"✅ Created {len(chunks)} chunks"
            )


            # -------------------------------------------------
            # VECTOR DATABASE
            # -------------------------------------------------

            with st.spinner(
                "🧠 Creating Mistral embeddings..."
            ):

                vectorstore = create_vectorstore(
                    chunks
                )


            st.session_state["vectorstore"] = vectorstore

            st.session_state["documents"] = documents

            st.session_state["ready"] = True


            st.success(
                "🎉 Vector Database Created Successfully!"
            )


        except Exception as e:

            st.error(
                f"❌ Error while processing files:\n\n{e}"
            )


# =========================================================
# 11. QUESTION ANSWERING
# =========================================================

if st.session_state.get("ready", False):

    st.divider()

    st.subheader("💬 Ask Questions From Your Documents")


    vectorstore = st.session_state["vectorstore"]


    # -----------------------------------------------------
    # RETRIEVER
    # -----------------------------------------------------

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )


    # -----------------------------------------------------
    # LLM
    # -----------------------------------------------------

    llm = get_llm()


    # -----------------------------------------------------
    # QUESTION
    # -----------------------------------------------------

    query = st.text_input(
        "🔎 Enter your question"
    )


    if query:

        with st.spinner(
            "🤔 Searching documents..."
        ):

            retrieved_docs = retriever.invoke(
                query
            )


        # -------------------------------------------------
        # CREATE CONTEXT
        # -------------------------------------------------

        context_parts = []

        for doc in retrieved_docs:

            source = doc.metadata.get(
                "source",
                "Unknown"
            )

            context_parts.append(
                f"""
SOURCE FILE: {source}

CONTENT:
{doc.page_content}
"""
            )


        context = "\n\n".join(
            context_parts
        )


        # -------------------------------------------------
        # CREATE PROMPT
        # -------------------------------------------------

        final_prompt = prompt.invoke(
            {
                "context": context,
                "question": query
            }
        )


        # -------------------------------------------------
        # ASK MISTRAL
        # -------------------------------------------------

        with st.spinner(
            "🤖 Generating answer..."
        ):

            response = llm.invoke(
                final_prompt
            )


        # -------------------------------------------------
        # DISPLAY ANSWER
        # -------------------------------------------------

        st.subheader("🤖 AI Answer")

        st.markdown(
            response.content
        )


        # -------------------------------------------------
        # SHOW RETRIEVED DOCUMENTS
        # -------------------------------------------------

        with st.expander(
            "📄 View Retrieved Context"
        ):

            for i, doc in enumerate(
                retrieved_docs
            ):

                source = doc.metadata.get(
                    "source",
                    "Unknown"
                )

                st.markdown(
                    f"### 📌 Chunk {i + 1}"
                )

                st.write(
                    f"**Source:** {source}"
                )

                st.write(
                    doc.page_content
                )

                st.markdown("---")


# =========================================================
# 12. INFORMATION
# =========================================================

else:

    st.info(
        "👆 Upload one or more PDF/TXT files, "
        "then click 'Create Vector Database'."
    )# /usr/local/bin/python3.14 -m streamlit run "document loaders/text.py"