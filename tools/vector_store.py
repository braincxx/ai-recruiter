"""
Модуль для работы с векторным хранилищем FAISS
"""
import os
import pickle
from typing import List, Tuple, Optional
import faiss
import numpy as np
from pathlib import Path

from tools.embeddings import get_embeddings, get_embedding, get_embedding_dimension


class FAISSVectorStore:
    """
    Векторное хранилище на основе FAISS для хранения и поиска документов.
    """
    
    def __init__(self, index_path: Optional[str] = None, dimension: Optional[int] = None):
        """
        Инициализация векторного хранилища.
        
        Args:
            index_path: Путь к сохраненному индексу (если есть)
            dimension: Размерность векторов эмбеддингов (если None, определяется автоматически)
        """
        # Определяем размерность автоматически, если не указана
        if dimension is None:
            dimension = get_embedding_dimension()
        self.dimension = dimension
        self.index_path = index_path or "knowledge_base/faiss_index"
        self.metadata_path = self.index_path + "_metadata.pkl"
        
        # Инициализация индекса FAISS (L2 расстояние)
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            self._load_index()
        else:
            # Создаем новый индекс
            self.index = faiss.IndexFlatL2(dimension)
            self.metadata = []  # Список метаданных для каждого документа
    
    def _load_index(self):
        """Загружает индекс и метаданные с диска."""
        try:
            self.index = faiss.read_index(self.index_path)
            with open(self.metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            print(f"Loaded FAISS index with {self.index.ntotal} vectors")
        except Exception as e:
            print(f"Error loading index: {e}, creating new index")
            self.index = faiss.IndexFlatL2(self.dimension)
            self.metadata = []
    
    def _save_index(self):
        """Сохраняет индекс и метаданные на диск."""
        try:
            # Создаем директорию если её нет
            os.makedirs(os.path.dirname(self.index_path) if os.path.dirname(self.index_path) else ".", exist_ok=True)
            
            faiss.write_index(self.index, self.index_path)
            with open(self.metadata_path, 'wb') as f:
                pickle.dump(self.metadata, f)
            print(f"Saved FAISS index with {self.index.ntotal} vectors to {self.index_path}")
        except Exception as e:
            print(f"Error saving index: {e}")
    
    def add_documents(self, texts: List[str], metadatas: Optional[List[dict]] = None, batch_size: int = 100):
        """
        Добавляет документы в индекс батчами для избежания проблем с памятью и кодировкой.
        
        Args:
            texts: Список текстов для добавления
            metadatas: Список метаданных для каждого текста (опционально)
            batch_size: Размер батча для обработки (по умолчанию 100)
        """
        if not texts:
            return
        
        if metadatas is None:
            metadatas = [{}] * len(texts)
        
        total = len(texts)
        print(f"Processing {total} documents in batches of {batch_size}...")
        
        # Обрабатываем батчами
        for batch_start in range(0, total, batch_size):
            batch_end = min(batch_start + batch_size, total)
            batch_texts = texts[batch_start:batch_end]
            batch_metadatas = metadatas[batch_start:batch_end]
            
            try:
                # Генерируем эмбеддинги для батча
                print(f"Generating embeddings for batch {batch_start//batch_size + 1}/{(total-1)//batch_size + 1} ({batch_end - batch_start} documents)...")
                vectors = get_embeddings(batch_texts)
                vectors = np.array(vectors).astype('float32')
                
                # Добавляем в индекс
                self.index.add(vectors)
                
                # Сохраняем метаданные
                for i, (text, metadata) in enumerate(zip(batch_texts, batch_metadatas)):
                    self.metadata.append({
                        'text': text,
                        'chunk_index': batch_start + i,
                        **metadata
                    })
                
                print(f"Added batch {batch_start//batch_size + 1}. Total vectors: {self.index.ntotal}")
                
                # Сохраняем промежуточный результат каждые 10 батчей
                if (batch_start // batch_size) % 10 == 0:
                    self._save_index()
                    
            except Exception as e:
                print(f"Error processing batch {batch_start//batch_size + 1}: {e}")
                print(f"Skipping batch {batch_start}-{batch_end}")
                continue
        
        print(f"Added {self.index.ntotal} documents to index. Total: {self.index.ntotal}")
        self._save_index()
    
    def search(self, query: str, k: int = 5) -> List[Tuple[str, float, dict]]:
        """
        Ищет наиболее похожие документы.
        
        Args:
            query: Поисковый запрос
            k: Количество результатов для возврата
            
        Returns:
            Список кортежей (текст, расстояние, метаданные)
        """
        if self.index.ntotal == 0:
            return []
        
        # Генерируем эмбеддинг для запроса
        query_vector = np.array([get_embedding(query)]).astype('float32')
        
        # Поиск
        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query_vector, k)
        
        # Формируем результаты
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.metadata):
                metadata = self.metadata[idx].copy()
                text = metadata.pop('text', '')
                results.append((text, float(distance), metadata))
        
        return results
    
    def get_stats(self) -> dict:
        """Возвращает статистику индекса."""
        return {
            'total_vectors': self.index.ntotal,
            'dimension': self.dimension,
            'index_path': self.index_path
        }


# Глобальный экземпляр векторного хранилища
_vector_store: Optional[FAISSVectorStore] = None


def get_vector_store() -> FAISSVectorStore:
    """Получает глобальный экземпляр векторного хранилища."""
    global _vector_store
    if _vector_store is None:
        _vector_store = FAISSVectorStore()
    return _vector_store
