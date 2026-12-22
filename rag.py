from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from ddgs import DDGS

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
docs = PyPDFDirectoryLoader("docs").load()
chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(docs)
db = InMemoryVectorStore.from_documents(chunks, FastEmbedEmbeddings())
ask = lambda p: llm.invoke(p).content