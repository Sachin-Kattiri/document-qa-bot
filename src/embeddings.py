"""
Custom Gemini embedding function for ChromaDB.

We avoid chromadb.utils.embedding_functions.GoogleGenerativeAiEmbeddingFunction
because, depending on installed package versions, it passes a 'headers' option
into google.generativeai.configure() that some versions of google-generativeai
do not accept, raising:
    ValueError: ClientOptions does not accept an option 'headers'

This class implements Chroma's EmbeddingFunction interface directly using the
google-generativeai SDK, sidestepping that incompatibility.
"""

import google.generativeai as genai
from chromadb import Documents, EmbeddingFunction, Embeddings


class GeminiEmbeddingFunction(EmbeddingFunction):
    def __init__(
        self,
        api_key: str,
        model_name: str = "models/gemini-embedding-001",
        output_dimensionality: int = 768,
    ):
        genai.configure(api_key=api_key)
        self.model_name = model_name
        self.output_dimensionality = output_dimensionality

    def __call__(self, input: Documents) -> Embeddings:
        embeddings = []
        for text in input:
            result = genai.embed_content(
                model=self.model_name,
                content=text,
                task_type="retrieval_document",
                output_dimensionality=self.output_dimensionality,
            )
            embeddings.append(result["embedding"])
        return embeddings
