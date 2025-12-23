
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import EMBEDDING_MODEL

def get_embedding_model(model_name: str = EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """
    Initialize and return a HuggingFace embedding model.

    Args:
        model_name (str): Name of the HuggingFace embedding model. Defaults to config EMBEDDING_MODEL.

    Returns:
        HuggingFaceEmbeddings: Embedding model object to convert text into vectors.
    """
    return HuggingFaceEmbeddings(model_name=model_name)

