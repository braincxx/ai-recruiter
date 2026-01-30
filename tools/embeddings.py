"""
Модуль для работы с эмбеддингами через Ollama nomic-embed-text:latest
"""
from typing import List
from langchain_ollama import OllamaEmbeddings


# Инициализация эмбеддинг модели
EMBEDDING_MODEL = "nomic-embed-text:latest"

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)


def get_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Получает эмбеддинги для списка текстов.
    
    Args:
        texts: Список текстов для векторизации
        
    Returns:
        Список векторов эмбеддингов
    """
    try:
        return embeddings.embed_documents(texts)
    except Exception as e:
        print(f"Error generating embeddings: {e}")
        raise


def get_embedding(text: str) -> List[float]:
    """
    Получает эмбеддинг для одного текста.
    
    Args:
        text: Текст для векторизации
        
    Returns:
        Вектор эмбеддинга
    """
    try:
        return embeddings.embed_query(text)
    except Exception as e:
        print(f"Error generating embedding: {e}")
        raise


def get_embedding_dimension() -> int:
    """
    Определяет размерность эмбеддингов, генерируя тестовый эмбеддинг.
    
    Returns:
        Размерность вектора эмбеддинга
    """
    try:
        test_embedding = get_embedding("test")
        return len(test_embedding)
    except Exception as e:
        print(f"Error determining embedding dimension: {e}")
        # Возвращаем значение по умолчанию для nomic-embed-text
        return 768
