"""
Модуль для работы с RAG (Retrieval-Augmented Generation) - поиск в базе знаний
"""
import os
import re
from typing import List, Tuple, Optional
from pathlib import Path
import PyPDF2
from tqdm import tqdm

try:
    # Для новых версий LangChain
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    # Для старых версий LangChain
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except ImportError:
        # Fallback: простая реализация разбиения текста
        class RecursiveCharacterTextSplitter:
            def __init__(self, chunk_size=1000, chunk_overlap=200, length_function=len, separators=None):
                self.chunk_size = chunk_size
                self.chunk_overlap = chunk_overlap
                self.length_function = length_function
                self.separators = separators or ["\n\n", "\n", ". ", " ", ""]
            
            def split_text(self, text: str) -> List[str]:
                """Простое разбиение текста на чанки."""
                chunks = []
                start = 0
                while start < len(text):
                    end = start + self.chunk_size
                    if end >= len(text):
                        chunks.append(text[start:])
                        break
                    # Пытаемся найти хорошую точку разрыва
                    chunk = text[start:end]
                    # Ищем последний разделитель
                    best_split = end
                    for sep in self.separators:
                        last_sep = chunk.rfind(sep)
                        if last_sep > self.chunk_size * 0.5:  # Если разделитель не слишком близко к началу
                            best_split = start + last_sep + len(sep)
                            break
                    chunks.append(text[start:best_split])
                    start = best_split - self.chunk_overlap
                    if start < 0:
                        start = 0
                return chunks

from tools.vector_store import get_vector_store, FAISSVectorStore


# Настройки для разбиения текста на чанки
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""]
)


def clean_text(text: str) -> str:
    """
    Очищает текст от некорректных UTF-8 символов и суррогатов.
    
    Args:
        text: Исходный текст
        
    Returns:
        Очищенный текст
    """
    if not text:
        return ""
    
    # Удаляем суррогатные символы
    try:
        # Кодируем в UTF-8 с обработкой ошибок, затем декодируем обратно
        text = text.encode('utf-8', errors='ignore').decode('utf-8', errors='ignore')
    except Exception:
        pass
    
    # Удаляем суррогатные пары вручную
    import re
    # Удаляем суррогатные символы (U+D800-U+DFFF)
    text = re.sub(r'[\ud800-\udfff]', '', text)
    
    # Удаляем другие проблемные символы
    text = ''.join(char for char in text if ord(char) < 0x110000)
    
    return text


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Извлекает текст из PDF файла.
    
    Args:
        pdf_path: Путь к PDF файлу
        
    Returns:
        Извлеченный текст
    """
    try:
        text = ""
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        
        # Очищаем текст от некорректных символов
        text = clean_text(text)
        return text
    except Exception as e:
        print(f"Error extracting text from {pdf_path}: {e}")
        return ""


def index_pdf_files(knowledge_base_dir: str = "knowledge_base", force_rebuild: bool = False):
    """
    Индексирует все PDF файлы из директории knowledge_base.
    
    Args:
        knowledge_base_dir: Путь к директории с PDF файлами
        force_rebuild: Если True, пересоздает индекс с нуля
    """
    knowledge_base_path = Path(knowledge_base_dir)
    
    if not knowledge_base_path.exists():
        print(f"Knowledge base directory {knowledge_base_dir} does not exist")
        return
    
    # Получаем векторное хранилище
    vector_store = get_vector_store()
    
    # Если индекс уже существует и не требуется пересборка, пропускаем
    if not force_rebuild and vector_store.index.ntotal > 0:
        print(f"Index already exists with {vector_store.index.ntotal} vectors. Use force_rebuild=True to rebuild.")
        return
    
    # Если требуется пересборка, создаем новый индекс
    if force_rebuild:
        from tools.vector_store import _vector_store as vs_module_store
        import tools.vector_store as vs_module
        # Удаляем старый индекс если существует
        if os.path.exists(vector_store.index_path):
            try:
                os.remove(vector_store.index_path)
                os.remove(vector_store.metadata_path)
            except:
                pass
        # Создаем новый экземпляр
        vs_module._vector_store = FAISSVectorStore()
        vector_store = vs_module._vector_store
    
    # Находим все PDF файлы
    pdf_files = list(knowledge_base_path.glob("*.pdf"))
    
    if not pdf_files:
        print(f"No PDF files found in {knowledge_base_dir}")
        return
    
    print(f"Found {len(pdf_files)} PDF files. Starting indexing...")
    
    all_texts = []
    all_metadatas = []
    
    for pdf_file in pdf_files:
        print(f"Processing {pdf_file.name}...")
        text = extract_text_from_pdf(str(pdf_file))
        
        if not text.strip():
            print(f"  Warning: No text extracted from {pdf_file.name}")
            continue
        
        # Разбиваем на чанки
        chunks = text_splitter.split_text(text)
        
        # Добавляем метаданные и очищаем текст
        for i, chunk in tqdm(enumerate(chunks)):
            # Очищаем чанк от некорректных символов
            cleaned_chunk = clean_text(chunk)
            if cleaned_chunk.strip():  # Пропускаем пустые чанки
                all_texts.append(cleaned_chunk)
                all_metadatas.append({
                    'source': pdf_file.name,
                    'source_path': str(pdf_file),
                    'chunk_index': i,
                    'total_chunks': len(chunks)
                })
        
        print(f"  Extracted {len(chunks)} chunks from {pdf_file.name}")
    
    # Добавляем все чанки в индекс
    if all_texts:
        print(f"\nAdding {len(all_texts)} chunks to vector store...")
        vector_store.add_documents(all_texts, all_metadatas)
        print(f"Indexing complete! Total vectors: {vector_store.index.ntotal}")
    else:
        print("No text chunks to index")


def search_knowledge_base(query: str, k: int = 5) -> List[Tuple[str, float, dict]]:
    """
    Ищет релевантную информацию в базе знаний.
    
    Args:
        query: Поисковый запрос
        k: Количество результатов для возврата
        
    Returns:
        Список кортежей (текст, расстояние, метаданные)
    """
    vector_store = get_vector_store()
    
    # Если индекс пуст, пытаемся создать его
    if vector_store.index.ntotal == 0:
        print("Vector store is empty. Attempting to index PDF files...")
        try:
            index_pdf_files()
            # Перезагружаем хранилище после индексации
            vector_store = get_vector_store()
        except Exception as e:
            print(f"Warning: Failed to index PDF files: {e}")
            # Возвращаем пустой результат, если индексация не удалась
            return []
    
    # Выполняем поиск
    results = vector_store.search(query, k=k)
    
    return results


def get_relevant_context(query: str, k: int = 3) -> str:
    """
    Получает релевантный контекст из базы знаний в виде форматированной строки.
    
    Args:
        query: Поисковый запрос
        k: Количество фрагментов для возврата
        
    Returns:
        Форматированная строка с релевантным контекстом
    """
    results = search_knowledge_base(query, k=k)
    
    if not results:
        return "Релевантная информация в базе знаний не найдена."
    
    context_parts = []
    for i, (text, distance, metadata) in enumerate(results, 1):
        source = metadata.get('source', 'Unknown')
        context_parts.append(
            f"[Источник {i}: {source}]\n{text[:500]}..."  # Ограничиваем длину для читаемости
        )
    
    return "\n\n---\n\n".join(context_parts)
