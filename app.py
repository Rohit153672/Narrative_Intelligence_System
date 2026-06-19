import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
from backend import *

st.set_page_config(
    page_title="Narrative Intelligence Engine",
    layout="wide"
)

st.title("📚 Narrative Intelligence Engine")
st.markdown(
    "Advanced RAG + Character Intelligence + GraphRAG"
)

##Create Tabs

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Ask Question",
    "Character Analysis",
    "Relationship Analysis",
    "Timeline",
    "Knowledge Graph"
])

with tab1:
    st.header("Ask Questions")
    question = st.text_input(
        "Enter your question"
    )
    if st.button("Ask"):
        answer = ask_question(question)
        st.write(answer)
with tab2:
    st.header("Character Analysis")
    character = st.text_input(
        "Character Name"
    )
    if st.button("Analyze Character"):
        result = analyze_character(
            character
        )
        st.write(result)

with tab3:
    st.header("Relationship Analysis")
    col1, col2 = st.columns(2)
    with col1:
        char1 = st.text_input(
            "Character 1"
        )
    with col2:
        char2 = st.text_input(
            "Character 2"
        )
    if st.button("Analyze Relationship"):
        result = analyze_relationship(
            char1,
            char2
        )
        st.write(result)

with tab4:
    st.header("Story Timeline")
    story = st.text_input(
        "Story Name"
    )
    if st.button(
        "Generate Timeline"
    ):
        result = generate_timeline(
            story
        )
        st.write(result)

def draw_graph():
    plt.figure(figsize=(10,6))
    pos = nx.spring_layout(
        G,
        seed=42
    )
    nx.draw(
        G,
        pos,
        with_labels=True
    )
    return plt

with tab5:

    st.header(
        "Knowledge Graph"
    )

    fig = draw_graph()

    st.pyplot(fig)

with st.sidebar:

    st.title("Project Info")

    st.markdown("""
    ### Features

    - Hybrid Search
    - Multi Query Retrieval
    - Query Rewriting
    - Cross Encoder Reranking
    - Character Analysis
    - Relationship Analysis
    - Timeline Generation
    - Knowledge Graph
    - GraphRAG
    """)


st.markdown("---")

st.markdown("""
### Architecture

Question
→ Query Rewriting
→ Multi Query Retrieval
→ Hybrid Search
→ Reranking
→ GraphRAG
→ Gemini 2.5 Flash
""")