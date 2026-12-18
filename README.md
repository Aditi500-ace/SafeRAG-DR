# SafeRAG-DR: Safety-Aware RAG for Disaster Response

SafeRAG-DR is an AI-powered disaster response assistance framework that uses **Retrieval-Augmented Generation (RAG)** to deliver reliable, context-aware, and evidence-grounded answers to disaster-related queries.

The system builds a trusted knowledge base from official disaster management documents and uses a hybrid retrieval mechanism combining **semantic search and BM25 keyword search** to retrieve relevant information.

Retrieved evidence is passed to a Large Language Model (LLM) to generate contextual responses. A dedicated **Safety Validation Layer** evaluates generated answers through source verification, confidence estimation, and safety checks to identify unsupported or potentially unsafe recommendations.

### Key Features
- **Trusted Knowledge Base:** Uses official disaster management documents.
- **Hybrid Retrieval:** Combines semantic search and BM25 keyword-based search.
- **LLM-Based Generation:** Generates context-aware disaster response information.
- **Safety Validation:** Checks source consistency, confidence, and response safety.
- **Explainable Responses:** Provides source citations and supporting evidence.
- **Hallucination Reduction:** Grounds AI-generated answers in retrieved information.

### Objective
To improve the reliability, transparency, and safety of AI-powered disaster response assistance while minimizing hallucinations and unsupported recommendations.

### Domain
Artificial Intelligence | Machine Learning | Generative AI | Retrieval-Augmented Generation (RAG) | Disaster Management
