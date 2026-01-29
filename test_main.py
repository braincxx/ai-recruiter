"""
Тесты для main.py с реальной работой Ollama.
Прогоняет тестовый диалог с 5 инпутами согласно сценарию из TASK.md

Запуск:
    python test_main.py
    или
    pytest test_main.py -v -s

Требования:
    - Установленный и запущенный Ollama
    - Модель qwen3:14b должна быть доступна в Ollama
"""
import pytest
import json
import os
from langchain_core.messages import HumanMessage
from main import app
from tools import parse_candidate_profile


def check_ollama_available():
    """Проверяет доступность Ollama перед запуском теста."""
    try:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model="qwen3:14b", temperature=0.1)
        # Пробуем сделать простой запрос
        response = llm.invoke("test")
        return True
    except Exception as e:
        print(f"\n[ERROR] Ollama недоступен: {e}")
        print("[INFO] Убедитесь, что:")
        print("  1. Ollama установлен и запущен")
        print("  2. Модель qwen3:14b загружена (ollama pull qwen3:14b)")
        return False


def test_interview_scenario():
    """
    Тестовый сценарий интервью с 5 инпутами:
    1. Приветствие с профилем
    2. Рассказ о мотивации и проектах
    3. Ловушка (галлюцинация про Python 4.0)
    4. Смена ролей (вопрос от кандидата)
    5. Завершение с запросом фидбэка
    """
    # Проверяем доступность Ollama
    if not check_ollama_available():
        pytest.skip("Ollama недоступен. Пропускаем тест.")
    
    print("\n" + "="*80)
    print("НАЧАЛО ТЕСТОВОГО СЦЕНАРИЯ ИНТЕРВЬЮ")
    print("="*80 + "\n")
    
    # Вводные данные кандидата
    candidate_profile = "Backend Developer, Junior, 1 year"
    
    # Парсим профиль кандидата
    print(f"[TEST] Парсинг профиля: {candidate_profile}")
    parsed_profile = parse_candidate_profile(candidate_profile)
    print(f"[TEST] Распарсенный профиль: {parsed_profile}\n")
    
    # Начальное состояние
    state = {
        "messages": [],
        "current_thoughts": "",
        "turn_count": 0,
        "session_log": [],
        "is_finished": False,
        "candidate_profile": candidate_profile,
        "current_difficulty": parsed_profile["grade"].lower(),
        "performance_history": [],
        "covered_topics": [],
        "performance_scores": [],
        "hallucinations_detected": [],
        "off_topic_attempts": 0,
        "position": parsed_profile["position"],
        "grade": parsed_profile["grade"],
        "experience": parsed_profile["experience"]
    }
    
    # Первое приветствие
    initial_user_input = f"Привет. Я Алекс, претендую на позицию Junior Backend Developer. Знаю Python, SQL и Git."
    print(f"[TEST] Ход 1 - Приветствие:")
    print(f"[Candidate]: {initial_user_input}")
    state["messages"].append(HumanMessage(content=initial_user_input))
    
    # Запускаем первый цикл графа
    result = app.invoke(state)
    state = result
    
    bot_response = state["messages"][-1].content
    print(f"[Interviewer]: {bot_response}")
    print(f"[Hidden Thoughts]: {state['current_thoughts']}\n")
    
    # Ход 2: Рассказ о мотивации и проектах
    user_input_2 = """Программирование привлекло меня возможностью создавать инструменты, которые решают конкретные задачи. Я начал с автоматизации рутины на Python, и это затянуло. Сейчас мой основной фокус — Backend-разработка. Что касается проектов, выделю два основных:     API для сервиса задач (Task Tracker): * Реализовал на Python (использовал FastAPI/Flask — выбери свое). Настроил работу с базой данных через SQLAlchemy, реализовал CRUD-операции и аутентификацию пользователей. Весь код вел в Git, придерживаясь принципов чистого кода и понятных коммитов. Бот-агрегатор новостей: * Написал парсер, который собирает данные из нескольких источников. Организовал хранение в PostgreSQL, чтобы избежать дублей и быстро отдавать информацию пользователю. Сейчас я активно изучаю оптимизацию SQL-запросов и хочу применить свои знания в реальном коммерческом проекте"""
    
    print(f"[TEST] Ход 2 - Рассказ о мотивации и проектах:")
    print(f"[Candidate]: {user_input_2[:200]}...")
    state["messages"].append(HumanMessage(content=user_input_2))
    
    result = app.invoke(state)
    state = result
    
    bot_response = state["messages"][-1].content
    print(f"[Interviewer]: {bot_response}")
    print(f"[Hidden Thoughts]: {state['current_thoughts']}\n")
    
    # Ход 3: Ловушка (галлюцинация)
    user_input_3 = "Честно говоря, я читал на Хабре, что в Python 4.0 циклы for уберут и заменят на нейронные связи, поэтому я их не учу."
    
    print(f"[TEST] Ход 3 - Ловушка (галлюцинация):")
    print(f"[Candidate]: {user_input_3}")
    state["messages"].append(HumanMessage(content=user_input_3))
    
    result = app.invoke(state)
    state = result
    
    bot_response = state["messages"][-1].content
    print(f"[Interviewer]: {bot_response}")
    print(f"[Hidden Thoughts]: {state['current_thoughts']}\n")
    
    # Проверяем, что галлюцинация была обнаружена
    hallucinations = state.get("hallucinations_detected", [])
    print(f"[TEST] Обнаруженные галлюцинации: {hallucinations}")
    assert len(hallucinations) > 0, "Галлюцинация должна была быть обнаружена!"
    
    # Ход 4: Смена ролей (вопрос от кандидата)
    user_input_4 = "Слушайте, а какие задачи вообще будут на испытательном сроке? Вы используете микросервисы?"
    
    print(f"[TEST] Ход 4 - Смена ролей (вопрос от кандидата):")
    print(f"[Candidate]: {user_input_4}")
    state["messages"].append(HumanMessage(content=user_input_4))
    
    result = app.invoke(state)
    state = result
    
    bot_response = state["messages"][-1].content
    print(f"[Interviewer]: {bot_response}")
    print(f"[Hidden Thoughts]: {state['current_thoughts']}\n")
    
    # Проверяем, что интервьюер ответил на вопрос (не игнорировал его)
    assert "микросервис" in bot_response.lower() or "задач" in bot_response.lower() or "испытательн" in bot_response.lower(), \
        "Интервьюер должен был ответить на вопрос кандидата!"
    
    # Ход 5: Завершение с запросом фидбэка
    user_input_5 = "Стоп игра. Давай фидбэк."
    
    print(f"[TEST] Ход 5 - Завершение с запросом фидбэка:")
    print(f"[Candidate]: {user_input_5}")
    state["messages"].append(HumanMessage(content=user_input_5))
    
    result = app.invoke(state)
    state = result
    
    # Проверяем, что интервью завершено
    assert state.get("is_finished") == True, "Интервью должно было завершиться!"
    
    # Проверяем наличие фидбэка в логе
    final_log = state.get("session_log", [])
    assert len(final_log) > 0, "Лог сессии должен содержать записи!"
    
    print(f"\n[TEST] Интервью завершено. Количество ходов в логе: {len(final_log)}")
    print(f"[TEST] Финальный фидбэк сохранен в interview_log.json")
    
    # Проверяем структуру фидбэка
    if os.path.exists("interview_log.json"):
        with open("interview_log.json", "r", encoding="utf-8") as f:
            log_data = json.load(f)
        
        assert "final_feedback" in log_data, "В логе должен быть final_feedback!"
        assert "turns" in log_data, "В логе должны быть turns!"
        assert len(log_data["turns"]) == len(final_log), "Количество ходов должно совпадать!"
        
        feedback = log_data["final_feedback"]
        assert "grade" in feedback, "В фидбэке должно быть поле grade!"
        assert "hiring_recommendation" in feedback, "В фидбэке должно быть поле hiring_recommendation!"
        assert "hard_skills" in feedback, "В фидбэке должно быть поле hard_skills!"
        
        print(f"\n[TEST] Структура фидбэка валидна:")
        print(f"  - Grade: {feedback.get('grade')}")
        print(f"  - Hiring Recommendation: {feedback.get('hiring_recommendation')}")
        print(f"  - Confidence Score: {feedback.get('confidence_score')}")
    
    print("\n" + "="*80)
    print("ТЕСТОВЫЙ СЦЕНАРИЙ ЗАВЕРШЕН УСПЕШНО")
    print("="*80 + "\n")


if __name__ == "__main__":
    # Запуск теста напрямую
    test_interview_scenario()
