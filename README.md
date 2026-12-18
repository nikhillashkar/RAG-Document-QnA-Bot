# RAG-Based Document Q&A Chatbot

## Project Overview
Developed an AI-powered Document Q&A Chatbot using Retrieval-Augmented Generation (RAG) that allows users to upload PDF documents and ask questions based on their content. The application retrieves relevant information from the uploaded document and generates short, context-based answers using Google's Gemini LLM.

## Key Features
- **PDF Document Upload:** Upload PDF files through an interactive Streamlit interface.
- **Document Loading:** Extract text and content from PDF documents using PyPDFLoader.
- **Text Splitting:** Split documents into smaller chunks using RecursiveCharacterTextSplitter (1000 chunk size and 100 overlap).
- **Text Embeddings:** Convert text chunks into vector embeddings using Google's Gemini Embedding Model.
- **Vector Storage:** Store document embeddings in an InMemoryVectorStore.
- **Semantic Search:** Retrieve the top 2 most relevant document chunks based on user queries.
- **Context-Based Responses:** Generate answers using Google's Gemini LLM based on retrieved document content.
- **Interactive Chat Interface:** Ask multiple questions and view chat history using Streamlit session state.

## RAG Pipeline
1. **Document Loading:** Load and extract content from uploaded PDF files.
2. **Text Chunking:** Divide extracted text into smaller overlapping chunks.
3. **Embedding Generation:** Convert text chunks into numerical vector representations.
4. **Vector Storage:** Store embeddings in an in-memory vector database.
5. **Retrieval:** Perform similarity search to find relevant document chunks for user queries.
6. **Augmentation:** Provide retrieved content as context to the LLM.
7. **Generation:** Generate relevant answers using Google's Gemini model.

## Technologies Used
- Python
- LangChain
- Google Gemini LLM
- Google Gemini Embeddings
- PyPDFLoader
- RecursiveCharacterTextSplitter
- InMemoryVectorStore
- Streamlit
- Python-dotenv

## Application Workflow
Upload PDF → Load Document → Split Text → Generate Embeddings → Store Vectors → User Query → Similarity Search → Retrieve Context → Gemini LLM → Answer

## Key Learning Outcomes
- Understanding the Retrieval-Augmented Generation (RAG) architecture.
- Implementing document loading and text chunking.
- Working with embedding models and vector databases.
- Understanding semantic search and similarity-based retrieval.
- Integrating LLMs with retrieved document context.
- Building an interactive AI application using Streamlit.
