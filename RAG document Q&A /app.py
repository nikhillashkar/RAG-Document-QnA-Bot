from dotenv import load_dotenv
load_dotenv()
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import InMemoryVectorStore
import streamlit as st
from time import sleep

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "messages" not in st.session_state:
    st.session_state.messages = []

def document_process(path):
    ## document loading
    loader = PyPDFLoader(path)
    docs = loader.load()

    ## splitting
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = splitter.split_documents(docs)


    ## embedding and vector store
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
    vector_db = InMemoryVectorStore.from_documents(documents=docs, embedding=embeddings)

    st.session_state.vector_db = vector_db
    st.session_state.document_uploaded = True
## user query
#query = "which states women most likely to buy Food, Clothing & Electronics ?"
#documents = vector_db.similarity_search(query=query, k=2)
#print(len(documents), documents[0])

st.subheader("Document Q&A ChatBot - Ask Anything")

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

#### document upload
if not st.session_state.document_uploaded:
    file = st.file_uploader(label="Select Your PDF File", type="pdf")
    if file:
        with open("uploaded_document.pdf", "wb") as f:
            f.write(file.getvalue())

        with st.spinner("processing..."): 
            document_process("./uploaded_document.pdf")
            
        st.markdown("Document Uploaded Successfully")
        sleep(2)
        st.rerun()

##ui chat

if st.session_state.document_uploaded and st.session_state.vector_db:
    for oneMessage in st.session_state.messages:
        role = oneMessage["role"]
        content = oneMessage["content"]

        st.chat_message(role).markdown(content)
    query = st.chat_input("Ask Anything...")
    if query:

        st.session_state.messages.append({"role": "user", "content": query})

        st.chat_message("user").markdown(query)

        documents = st.session_state.vector_db.similarity_search(query, k=2)
        context = ""
        for doc in documents:
            context = context + doc.page_content + "\n\n"

        prompt = f""" You are helpful assistant. Answer the question based only the provided content.
              Give a short and direct answer. Do not include any introduction or explanation.
              content: {context}, question: {query}
              Answer 
         """

        result = llm.invoke(prompt)
        print(result.text)

        st.session_state.messages.append({"role": "ai", "content": result.text})
        st.chat_message("ai").markdown(result.text)








