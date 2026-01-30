"""
Скрипт для индексации PDF файлов из knowledge_base в FAISS индекс.
Запустите этот скрипт один раз для создания индекса перед использованием RAG.
"""
from tools.rag_tools import index_pdf_files
import sys

if __name__ == "__main__":
    print("=" * 60)
    print("Индексация PDF файлов из knowledge_base")
    print("=" * 60)
    
    # Проверяем аргументы командной строки
    force_rebuild = "--rebuild" in sys.argv or "-r" in sys.argv
    
    if force_rebuild:
        print("Режим: Пересоздание индекса (--rebuild)")
    else:
        print("Режим: Индексация (пропуск если индекс уже существует)")
        print("Используйте --rebuild для принудительной пересборки")
    
    print("\nНачинаем индексацию...\n")
    
    try:
        index_pdf_files(force_rebuild=force_rebuild)
        print("\n" + "=" * 60)
        print("Индексация завершена успешно!")
        print("=" * 60)
    except Exception as e:
        print(f"\nОшибка при индексации: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
