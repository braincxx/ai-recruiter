import json
import uuid
import re
from typing import TypedDict, List, Annotated
import operator
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

from states.states import InterviewState


from nodes import observer_node, interviewer_node, logger_node, feedback_node, fact_checker_node, judge_node

from tools import check_stop_condition, parse_candidate_profile


workflow = StateGraph(InterviewState)
# Добавляем узлы
workflow.add_node("fact_checker", fact_checker_node)  # Проверка фактов
workflow.add_node("observer", observer_node)          # Анализ и извлечение тем
workflow.add_node("judge", judge_node)                # Оценка качества ответов
workflow.add_node("interviewer", interviewer_node)    # Диалог с кандидатом
workflow.add_node("logger", logger_node)              # Логирование
workflow.add_node("feedback", feedback_node)         # Финальный фидбэк

# Строим связи
# 1. Start -> Fact Checker (проверяет факты)
workflow.set_entry_point("fact_checker")
# 2. Fact Checker -> Observer (анализирует ответ)
workflow.add_edge("fact_checker", "observer")
# 3. Observer -> Judge (оценивает качество)
workflow.add_edge("observer", "judge")
# 4. Judge -> Interviewer (генерирует следующий вопрос)
workflow.add_edge("judge", "interviewer")
# 5. Interviewer -> Logger (записываем ход)
workflow.add_edge("interviewer", "logger")
# 4. Logger -> Conditional (или к юзеру, или финиш)
workflow.add_conditional_edges(
    "logger",
    check_stop_condition,
    {
        "wait_user": END,   # В LangGraph END означает "ждем ввода извне" или конец шага
        "feedback": "feedback"
    }
)
workflow.add_edge("feedback", END)
app = workflow.compile()

# --- 6. ЗАПУСК (MAIN LOOP) ---
def run_chat():
    print("--- AI INTERVIEWER (Local Ollama) ---")
    print("Сначала введите вводные: Позиция, Грейд, Опыт (например: 'Backend Developer, Junior, 1 year').")
    print("Затем пишите ответы. Напишите 'стоп' для завершения.\n")
    
    # Динамический ввод профиля
    profile_input = input("[Candidate Profile]: ")
    candidate_profile = profile_input.strip()
    
    # Парсим профиль кандидата используя LLM с structured output
    print("\n[System]: Парсинг профиля кандидата...")
    parsed_profile = parse_candidate_profile(candidate_profile)
    print(f"[System]: Распарсенный профиль - Позиция: {parsed_profile['position']}, Грейд: {parsed_profile['grade']}, Опыт: {parsed_profile['experience']}\n")
    
    # Начальное состояние с новыми полями для отслеживания
    state = {
        "messages": [],
        "current_thoughts": "",
        "turn_count": 0,
        "session_log": [],
        "is_finished": False,
        "candidate_profile": candidate_profile,
        # Новые поля для отслеживания состояния
        "current_difficulty": parsed_profile["grade"].lower(),  # Начинаем с уровня кандидата
        "performance_history": [],
        "covered_topics": [],
        "performance_scores": [],
        "hallucinations_detected": [],
        "off_topic_attempts": 0,
        "judge_evaluation": None,  # Оценка от Judge-агента
        "position": parsed_profile["position"],
        "grade": parsed_profile["grade"],
        "experience": parsed_profile["experience"],
        "last_agent_question": None  # Для правильного логирования
    }
    
    # Первое приветствие (триггерим систему с вводными как первым сообщением)
    initial_user_input = f"Привет, я готов к собеседованию. Мой профиль: {candidate_profile}."
    state["messages"].append(HumanMessage(content=initial_user_input))
    
    # Запускаем первый цикл графа для приветствия от агента
    result = app.invoke(state)
    state = result
    
    # Вывод первого ответа агента
    bot_response = state["messages"][-1].content
    print(f"\n[Interviewer]: {bot_response}")
    print(f"\033[90m[Hidden Thoughts]: {state['current_thoughts']}\033[0m")
    
    while True:
        # Ввод пользователя для следующего круга
        user_input = input("\n[Candidate]: ")
        
        # Добавляем ввод пользователя в состояние
        state["messages"].append(HumanMessage(content=user_input))
       
        # Запускаем граф
        result = app.invoke(state)
       
        # Обновляем локальное состояние из результата графа
        state = result
       
        # Если интервью закончено, выходим из цикла
        if state.get("is_finished"):
            break
        
        # Логирование мыслей в консоль (для отладки, по ТЗ это должно быть скрыто, но нам интересно)
        #print(f"\033[90m[Hidden Thoughts]: {state['current_thoughts']}\033[0m")
        if state.get("session_log"):
            last_log_entry = state["session_log"][-1]
            saved_thoughts = last_log_entry["internal_thoughts"]
            print(f"\033[90m[Hidden Thoughts]: {saved_thoughts}\033[0m")
        else:
            # На случай первого запуска или ошибки
            print(f"\033[90m[Hidden Thoughts]: {state.get('current_thoughts', '')}\033[0m")
            
        # Вывод ответа агента (последнее сообщение в истории)
        bot_response = state["messages"][-1].content
        print(f"\n[Interviewer]: {bot_response}")
        
        

if __name__ == "__main__":
    run_chat()