# Narrative_Intelligence_System

An advanced Retrieval-Augmented Generation (RAG) system designed for deep narrative understanding of literary texts. Unlike traditional RAG applications that focus only on question answering, this project incorporates Character Intelligence, Relationship Analysis, Timeline Extraction, and Knowledge Graph Reasoning to enable richer story comprehension.

Problem Statement

Traditional RAG systems retrieve relevant text passages but often fail to understand narrative structure, character relationships, and event progression within long-form documents.

This project addresses that limitation by combining advanced retrieval techniques with narrative intelligence modules to extract deeper insights from stories.

Features
Hybrid Search

Combines dense vector retrieval and sparse keyword retrieval to improve document recall and retrieval accuracy.

Multi-Query Retrieval

Generates multiple reformulations of a user query to retrieve context from different semantic perspectives.

Cross-Encoder Reranking

Uses reranking techniques to reorder retrieved documents and prioritize the most relevant context before passing it to the language model.

Character Intelligence

Generates comprehensive character profiles including:

Role in the story
Personality traits
Motivations
Key relationships
Character significance
Relationship Analysis

Analyzes interactions and relationships between characters using contextual evidence extracted from the narrative.

Timeline Generation

Extracts major events and organizes them into a chronological timeline to improve story understanding.

Knowledge Graph Construction

Builds graph-based representations of entities and their relationships to support graph-aware retrieval and reasoning.

GraphRAG Concepts

Integrates graph context with retrieval pipelines to provide more structured and explainable responses.

Dataset

The Adventures of Sherlock Holmes
Author: Arthur Conan Doyle

The system was developed and evaluated using the Sherlock Holmes stories to demonstrate narrative understanding capabilities.

Technology Stack
Python
LangChain
ChromaDB
HuggingFace Embeddings
Google Gemini 2.5 Flash
NetworkX
Matplotlib
Rank-BM25
Sentence Transformers
Architecture

Document
↓
Text Chunking
↓
Embeddings Generation
↓
Vector Database (ChromaDB)
↓
Hybrid Retrieval
↓
Multi-Query Expansion
↓
Cross-Encoder Reranking
↓
LLM Reasoning (Gemini)
↓
Narrative Intelligence Modules

Example Queries
Question Answering
Who is Sherlock Holmes?
Summarize The Red-Headed League.
Why did John Clay create the Red-Headed League?
Character Analysis
Analyze Sherlock Holmes.
Analyze John Clay.
Relationship Analysis
Analyze the relationship between Sherlock Holmes and Dr. Watson.
Analyze the relationship between Sherlock Holmes and John Clay.
Timeline Extraction
Generate a timeline for The Red-Headed League.
Generate a timeline for The Red-Headed League.

