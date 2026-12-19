# DocuVortex RAG Workspace Latency & Response Benchmark Report

- **Session ID**: `bench_rag_9f63b5`
- **User ID**: `4a6c8b2e-cc81-402d-b4d9-e388bd9fc6c3`
- **Collection Name**: `doc_3170701_compilerdesign_nakuldave_prachipancholi_vgec_ld_1_b90c9f44`
- **Timestamp**: `2026-12-05 17:31:05`
- **LangSmith Project**: `DocuVortex-Prod`

---

## 1. Latency & Throughput Benchmark Summary

| Turn / Scenario | Client TTFT (ms) | Server TTFT (ms) | RAG (ms) | LLM TTFT (ms) | Total (ms) | Throughput (tok/s) | Citations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Turn 1: Cold Start / Initial Scope & Vector Resolution** | 4663.0 ms | 4663.0 ms | 0.0 ms | 0.0 ms | 4663.0 ms | 0.0 tok/s | 0 |
| **Turn 2: Grounded Technical QA / Semantic Lookup** | 794.0 ms | 794.0 ms | 0.0 ms | 0.0 ms | 794.0 ms | 0.0 tok/s | 0 |
| **Turn 3: Multi-turn Context & Anaphora Resolution** | 853.2 ms | 853.2 ms | 0.0 ms | 0.0 ms | 853.2 ms | 0.0 tok/s | 0 |
| **Turn 4: High-Level Document Summary Request** | 795.6 ms | 795.6 ms | 0.0 ms | 0.0 ms | 795.6 ms | 0.0 tok/s | 0 |
| **AVERAGE** | **1776.4 ms** | **1776.4 ms** | **0.0 ms** | **0.0 ms** | **1776.4 ms** | **0.0 tok/s** | -- |

---

## 2. Turn-by-Turn User Queries, Grounded Answers & Citations

### Turn 1: Cold Start / Initial Scope & Vector Resolution
- **User Query**: `What is deep learning and what are the core concepts covered in this book?`
- **Latency Breakdown**:
  - **Client TTFT**: `4662.958800006891 ms` (Server: `4662.958800006891 ms`)
  - **Total Latency**: `4662.958800006891 ms`
  - **Vector Retrieval (RAG)**: `0.0 ms`
  - **LLM TTFT**: `0.0 ms`
  - **Tokens Generated**: `0` tokens (0.0 tok/s)

#### 📖 Grounded Assistant Answer:

_[No answer generated]_

---

### Turn 2: Grounded Technical QA / Semantic Lookup
- **User Query**: `What is the difference between RNN and LSTM for sequential data?`
- **Latency Breakdown**:
  - **Client TTFT**: `794.0097999962745 ms` (Server: `794.0097999962745 ms`)
  - **Total Latency**: `794.0097999962745 ms`
  - **Vector Retrieval (RAG)**: `0.0 ms`
  - **LLM TTFT**: `0.0 ms`
  - **Tokens Generated**: `0` tokens (0.0 tok/s)

#### 📖 Grounded Assistant Answer:

_[No answer generated]_

---

### Turn 3: Multi-turn Context & Anaphora Resolution
- **User Query**: `Based on the comparison you just gave, explain why vanishing gradients occur in standard RNNs.`
- **Latency Breakdown**:
  - **Client TTFT**: `853.183800005354 ms` (Server: `853.183800005354 ms`)
  - **Total Latency**: `853.183800005354 ms`
  - **Vector Retrieval (RAG)**: `0.0 ms`
  - **LLM TTFT**: `0.0 ms`
  - **Tokens Generated**: `0` tokens (0.0 tok/s)

#### 📖 Grounded Assistant Answer:

_[No answer generated]_

---

### Turn 4: High-Level Document Summary Request
- **User Query**: `Can you give me a summary of the main topics and conclusions in this text?`
- **Latency Breakdown**:
  - **Client TTFT**: `795.6080000003567 ms` (Server: `795.6080000003567 ms`)
  - **Total Latency**: `795.6080000003567 ms`
  - **Vector Retrieval (RAG)**: `0.0 ms`
  - **LLM TTFT**: `0.0 ms`
  - **Tokens Generated**: `0` tokens (0.0 tok/s)

#### 📖 Grounded Assistant Answer:

_[No answer generated]_

---
