from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.embeddings import Embeddings
from fastembed import TextEmbedding
from ddgs import DDGS


class FastEmb(Embeddings):
    def __init__(self):
        self.model = TextEmbedding()

    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.embed(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
docs = PyPDFDirectoryLoader("docs").load()
chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(docs)
db = InMemoryVectorStore.from_documents(chunks, FastEmb())
ask = lambda p: llm.invoke(p).content


class S(TypedDict):
    question: str
    context: list
    answer: str


def retrieve(s):
    return {"context": [d.page_content for d in db.similarity_search(s["question"], k=4)]}


def grade(s):
    good = [c for c in s["context"] if "yes" in ask(
        f"Does this text help answer '{s['question']}'? Reply yes or no.\n{c}").lower()]
    return {"context": good}


def web(s):
    q = ask("Turn this question into search keywords. Do not answer or refuse it. "
            f"Return only the keywords: {s['question']}").strip().strip('"')
    for query in [q, s["question"], s["question"]]:
        try:
            return {"context": [r["body"] for r in DDGS().text(query, max_results=4)]}
        except Exception:
            pass
    return {"context": ["No web results found."]}


def generate(s):
    return {"answer": ask("Answer only from the context. If it is not there, say 'I don't know'.\n"
                          f"Context: {s['context']}\nQuestion: {s['question']}")}


g = StateGraph(S)
for f in (retrieve, grade, web, generate):
    g.add_node(f.__name__, f)
g.add_edge(START, "retrieve")
g.add_edge("retrieve", "grade")
g.add_conditional_edges("grade", lambda s: "generate" if s["context"] else "web")
g.add_edge("web", "generate")
g.add_edge("generate", END)
app = g.compile()


def naive(q):
    s = {"question": q}
    s.update(retrieve(s))
    s.update(generate(s))
    return s
