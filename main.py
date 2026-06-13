import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv  
import os
import shutil
import google.generativeai as genai

load_dotenv()

# Set the environment variable for Google Cloud authentication
os.environ["GOOGLE_API_KEY"] = "AQ.Ab8RN6Lrp60Ss0JHXmX_UWKnb7a3gOs2_J64SuYLe_Ty_e_cwQ"

# Configure API Key
genai.configure(api_key="GOOGLE_API_KEY")

# Path to the FAISS index folder
INDEX_FOLDER = "faiss_index"

# Function to clear the FAISS index folder
def clear_index_folder():
    if os.path.exists(INDEX_FOLDER):
        shutil.rmtree(INDEX_FOLDER)
        st.success("Previous PDF memory data cleared!")

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        try:
            pdf_reader = PdfReader(pdf)
            for page in pdf_reader.pages:
                if page.extract_text():
                    text += page.extract_text()
        except Exception as e:
            st.error(f"Error reading {pdf.name}: {e}")
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    return text_splitter.split_text(text)

def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY"))
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local(INDEX_FOLDER)
    return vector_store

def get_conversational_chain():
    prompt_template = """
    Answer the question as detailed as possible from the provided context. If the answer is not in the provided context, just say, "answer is not available in the provided context." Do not provide a wrong answer.

    Context: {context}

    Question: {question}

    Answer:
    """
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    return load_qa_chain(llm=llm, chain_type="stuff", prompt=prompt)

def user_input(user_question):
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY"))
        vector_store = FAISS.load_local(INDEX_FOLDER, embeddings, allow_dangerous_deserialization=True)
        docs = vector_store.similarity_search(user_question)
        chain = get_conversational_chain()
        response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
        return response["output_text"]
    except RuntimeError as e:
        if "could not open" in str(e):
            st.error("Error: FAISS index not found. Please upload and process a PDF first.")
        else:
            st.error(f"An unexpected error occurred: {e}")
        return None

def main():
    st.set_page_config(page_title="Chat with PDF", layout="wide")
    st.header("RAG APPLICATION - Chat with PDF Files")

    # Initialize session state for the input field, uploaded files, and PDF history
    if "user_query" not in st.session_state:
        st.session_state.user_query = ""
    if "pdf_docs" not in st.session_state:
        st.session_state.pdf_docs = None  # To track uploaded files
    if "pdf_uploaded" not in st.session_state:
        st.session_state.pdf_uploaded = False

    with st.sidebar:
        st.title("Menu")

        # File uploader and processing
        pdf_docs = st.file_uploader(
            "Upload your PDF files", accept_multiple_files=True, type=["pdf"], key="pdf_uploader"
        )

        # Update session state for uploaded files
        if pdf_docs:
            st.session_state.pdf_docs = pdf_docs

        if st.button("Submit & Process") and st.session_state.pdf_docs:
            with st.spinner("Processing..."):
                raw_text = get_pdf_text(st.session_state.pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                get_vector_store(text_chunks)
                st.session_state.pdf_uploaded = True  # Update PDF history status
                st.success("PDF processing completed.")

    # Input field for user question
    user_question = st.text_input("Ask a Question from the PDF Files", key="user_query")
    if user_question and st.session_state.pdf_uploaded:
        with st.spinner("Processing your query..."):
            response = user_input(user_question)
            if response:
                st.success("Query processed successfully!")
                st.write("Reply:", response)
    elif not st.session_state.pdf_uploaded:
        st.info("Please upload and process a PDF first.")

if __name__ == "__main__":
    main()
