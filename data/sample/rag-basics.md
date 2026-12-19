# RAG basics

Retrieval-Augmented Generation (RAG) combines a search step with a language model. Instead of
relying only on what the model learned during training, the application first retrieves relevant
passages from a knowledge base and sends them to the model together with the question.

## Why use RAG

- Answers can use private or recent information that the model has never seen.
- Each answer can cite the passages it was based on, which makes it easier to verify.
- Updating knowledge means re-indexing documents, not retraining a model.

## Main steps

1. **Ingestion:** documents are split into chunks and each chunk is turned into an embedding.
2. **Retrieval:** the question is embedded and the most similar chunks are found.
3. **Generation:** the model answers the question using only the retrieved chunks.
