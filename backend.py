import os
import time
import matplotlib.pyplot as plt
import networkx as nx

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder



load_dotenv()
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectordb = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

retriever = vectordb.as_retriever(
    search_kwargs={"k": 5}
)

from rank_bm25 import BM25Okapi

# Load documents stored in ChromaDB
stored_data = vectordb.get()

chunk_texts = stored_data["documents"]

# Convert stored texts back into LangChain Documents
from langchain_core.documents import Document

chunks = [
    Document(page_content=text)
    for text in chunk_texts
]

# Build BM25 index
tokenized_corpus = [
    text.lower().split()
    for text in chunk_texts
]

bm25 = BM25Okapi(tokenized_corpus)

print(f"BM25 Ready - {len(chunks)} chunks loaded")

def bm25_search(query, k=5):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:k]
    return [chunks[i] for i in ranked_indices]

def retrieve_relationship_docs(question):
    return retrieve_documents(question)

def hybrid_search(query, k=5):
    dense_docs = retriever.invoke(query)
    sparse_docs = bm25_search(
        query,
        k=k
    )
    combined = []
    seen = set()
    for doc in dense_docs + sparse_docs:
        content = doc.page_content
        if content not in seen:
            combined.append(doc)
            seen.add(content)
    return combined[:10]

##Query rewriter
def rewrite_query(question):
    return question

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)



def rerank_docs(question, docs):
    pairs = [
        (question, doc.page_content)
        for doc in docs
    ]
    scores = reranker.predict(pairs)
    ranked = sorted(
        zip(scores, docs),
        key=lambda x: x[0],
        reverse=True
    )
    top_docs = [
        doc
        for score, doc in ranked[:5]
    ]
    return top_docs

def generate_queries(question):

    return [
        question,
        f"main characters in {question}",
        f"important events in {question}",
        f"ending of {question}",
        f"summary of {question}"
    ]

def retrieve_documents(question):

    rewritten = rewrite_query(question)

    queries = generate_queries(rewritten)

    queries.append(rewritten)

    all_docs = []

    for q in queries:

        docs = hybrid_search(q)

        all_docs.extend(docs)

    unique_docs = []

    seen = set()

    for doc in all_docs:

        if doc.page_content not in seen:

            unique_docs.append(doc)

            seen.add(doc.page_content)

    reranked_docs = rerank_docs(
        question,
        unique_docs
    )

    return reranked_docs

import time

def safe_invoke(prompt):

    for attempt in range(3):

        try:
            return llm.invoke(prompt)

        except Exception as e:

            print(f"Attempt {attempt + 1} failed")

            time.sleep(3)

    raise Exception("Gemini failed after 3 retries")

def generate_timeline(story_name):
    question = f"""
    Create timeline for {story_name}
    """
    docs = retrieve_documents(question)
    docs = docs[:5]
    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )
    prompt = f"""
    You are an expert literary analyst.
    Story:
    {story_name}
    Context:
    {context}
    Extract major events.
    Return:
    Event 1
    Event 2
    Event 3
    Event 4
    Event 5
    in chronological order.
    """
    response = safe_invoke(prompt)
    return response.content

def ask_question(question):

    docs = retriever.invoke(question)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    response = llm.invoke(
        f"""
        Context:
        {context}

        Question:
        {question}
        """
    )

    sources = []

    for i, doc in enumerate(docs):
        sources.append(
            f"Chunk {i+1}"
        )

    return {
        "answer": response.content,
        "sources": sources
    }

def analyze_character(character_name):
    question = f"""
    Tell me everything about {character_name}
    """
    docs = retrieve_documents(
        question
    )
    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )
    prompt = f"""
    You are a literary analyst.
    Analyze the character.
    Character:{character_name}
    Context:{context}
    Return:
    1. Role in Story
    2. Personality Traits
    3. Key Relationships
    4. Important Events
    5. Strengths
    6. Weaknesses
    7. Overall Character Summary
    """
    response = llm.invoke(prompt)
    return response.content

def analyze_relationship(
    character1,
    character2
):

    question = (
        f"Relationship between "
        f"{character1} and {character2}"
    )

    docs = retrieve_relationship_docs(
        question
    )

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    print("Retrieved Docs:", len(docs))
    print("Context Length:", len(context))


    prompt = f"""
    You are an expert literary analyst.

    Analyze the relationship between:

    Character 1:
    {character1}

    Character 2:
    {character2}

    Context:
    {context}

    Return your answer in this format:

    1. Relationship Type

    2. Key Interactions

    3. Supporting Evidence

    4. Evolution of Relationship

    5. Impact on Story

    6. Final Summary

    Only use information from the provided context.
    """

    response = safe_invoke(prompt)

    return {
        "analysis": response.content,
        "sources": [
            doc.page_content[:200]
            for doc in docs
        ]
    }

def extract_relationships(text):
    prompt = f"""
            Extract ONLY relationships between story characters.

                Ignore:

                - Authors
                - Publishers
                - Project Gutenberg
                - Book metadata
                - Chapter titles

                Return ONLY relationships between fictional characters.

                Format:

                Character1 | Relationship | Character2

                Text:
                {text}
                """
    

def build_graph():

    G = nx.Graph()

    G.add_edge(
        "Sherlock Holmes",
        "Dr Watson",
        relationship="Friend"
    )

    G.add_edge(
        "Sherlock Holmes",
        "Jabez Wilson",
        relationship="Investigates"
    )

    G.add_edge(
        "Sherlock Holmes",
        "John Clay",
        relationship="Opposes"
    )

    G.add_edge(
        "Jabez Wilson",
        "Red Headed League",
        relationship="Member Of"
    )

    G.add_edge(
        "John Clay",
        "Red Headed League",
        relationship="Behind Scheme"
    )

    return G


def draw_graph():

    G = build_graph()

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    pos = nx.spring_layout(
        G,
        seed=42
    )

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=3000,
        font_size=10,
        ax=ax
    )

    edge_labels = nx.get_edge_attributes(
        G,
        "relationship"
    )

    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=edge_labels,
        ax=ax
    )

    return fig