# The RAG Challenge

## Introduction

This is based off the InsureLLM project from Week 5 of the course.

The data in knowledge-base is an extended version of the knowledge base from week 5 of the fictional company, InsureLLM.

## How this is organized

In the root directory:

[lab.ipynb](lab.ipynb) is a walk-through notebook
`cd implementation` and then `uv run ingest.py` to ingest data
From project root, `uv run app.py` to run the Q&A Chatbot
From project root, `uv run evaluator.py` to run the evaluation

In the implementation directory:

[answer.py](implementation/answer.py) is the module that answers a user's question. You can change or rewrite `fetch_context()` and `answer_question()`

[ingest.py](implementation/ingest.py) is the module that loads in the data. You can change any of this!

In the evaluation directory:

Private code that runs the evaluation on test data. Don't change this!

## Your mission

1. Work through the lab to understand the current state and ingest data
2. Reimplement `ingest.py` and `answer.py` with your ideas
3. Beat Solisoma and beat the other teams!

Good luck!

## Test Results

### Initial

**Mean Reciprocal Rank (MRR):** 0.7236
**Normalized DCG (nDCG):** 0.7390
**Keyword Coverage:** 80.5%

**Accuracy:** 4.13/5
**Completeness:** 3.43/5
**Relevance:** 4.78/5

### After Rechunking

**Mean Reciprocal Rank (MRR):** 0.8116
**Normalized DCG (nDCG):** 0.8299
**Keyword Coverage:** 89.5%

**Accuracy:** 4.20/5
**Completeness:** 3.68/5
**Relevance:** 4.81/5

### After Increasing RETRIEVAL_K from 3 to 6

**Mean Reciprocal Rank (MRR):** 0.8241
**Normalized DCG (nDCG):** 0.8350
**Keyword Coverage:** 95.0%

**Accuracy:** 4.50/5
**Completeness:** 3.74/5
**Relevance:** 4.94/5

### After Increasing chunk size to 700 and chunk overlap to 120 and RETRIEVAL_K to 7 (Reverted)

**Mean Reciprocal Rank (MRR):** 0.8254
**Normalized DCG (nDCG):** 0.8322
**Keyword Coverage:** 95.9%

**Accuracy:** 4.54/5
**Completeness:** 3.65/5
**Relevance:** 4.93/5

### After Implementing Hybrid Retrieval with BM25 and Vector Search

**Mean Reciprocal Rank (MRR):** 0.9235
**Normalized DCG (nDCG):** 0.9121
**Keyword Coverage:** 95.6%

**Accuracy:** 4.59/5 (4.55/5)
**Completeness:** 3.68/5 (3.72/5)
**Relevance:** 4.92/5

### After Capping Context to 5000 characters

**Mean Reciprocal Rank (MRR):** 0.9243
**Normalized DCG (nDCG):** 0.9135
**Keyword Coverage:** 95.7%

**Accuracy:** 4.61/5
**Completeness:** 3.80/5
**Relevance:** 4.92/5
