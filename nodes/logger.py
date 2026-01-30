from states import InterviewState
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage
from pydantic import BaseModel, Field


# Модель для генерации финальных размышлений
LLM_MODEL = "qwen3:14b"
llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0.1,
    format=""
)


def check_if_wants_to_end(user_msg: str) -> bool:
    """
    Проверяет, хочет ли кандидат завершить интервью.
    Использует ту же логику, что и check_stop_condition в tools/tools.py.
    """
    user_msg_lower = user_msg.lower()
    
    # ПЕРВЫЙ ЭТАП: Проверка явных ключевых слов (быстрая проверка)
    stop_words = ["стоп", "stop", "фидбэк", "завершить", "давай фидбэк", "заверши", "конец", "закончи", "хочу получить оценку"]
    
    # Проверяем, есть ли явные команды завершения
    if any(word in user_msg_lower for word in stop_words):
        return True
    
    # ВТОРОЙ ЭТАП: Если явных команд нет, используем LLM для сложных случаев
    # Но только если сообщение короткое (длинные ответы - это точно не запрос на завершение)
    if len(user_msg_lower.split()) > 20:
        return False
    
    # Используем LLM для определения намерения (может распознать опечатки типа "законччи")
    class CheckFeedback(BaseModel):
        is_wanna_end: bool = Field(
            default=False,
            description="Хочет ли пользователь завершить диалог. True ТОЛЬКО если явно просит завершить интервью, получить фидбэк или остановиться. False для всех остальных случаев."
        )
    
    try:
        structured_llm = llm.with_structured_output(CheckFeedback)
        parse_prompt = f"""Определи, хочет ли пользователь ЗАВЕРШИТЬ интервью по последнему сообщению.

ВАЖНО: 
- True ТОЛЬКО если пользователь ЯВНО просит завершить интервью, получить фидбэк, остановиться, закончить
- False для всех остальных случаев: технические ответы, вопросы, развернутые объяснения, продолжение диалога

Примеры True:
- "Стоп", "Заверши интервью", "Давай фидбэк", "Хочу получить оценку"
- "Остановись", "Закончи", "Достаточно", "законччи" (опечатка от "закончи")

Примеры False:
- Любые технические ответы на вопросы
- Вопросы к интервьюеру
- Развернутые объяснения
- Продолжение диалога

Последнее сообщение пользователя: "{user_msg}"

Ответь True или False."""
        
        result = structured_llm.invoke(parse_prompt)
        return result.is_wanna_end
    except Exception as e:
        # В случае ошибки - используем простую проверку
        print(f"Warning: Error in check_if_wants_to_end: {e}")
        return any(word in user_msg_lower for word in stop_words)


def generate_final_thoughts(state: InterviewState) -> str:
    """Генерирует финальные размышления о фидбеке от Observer и Judge."""
    messages = state['messages']
    performance_scores = state.get('performance_scores', [])
    hallucinations = state.get('hallucinations_detected', [])
    covered_topics = state.get('covered_topics', [])
    performance_history = state.get('performance_history', [])
    candidate_grade = state.get('grade', 'Middle')
    position = state.get('position', 'Developer')
    
    # Формируем сводку интервью
    avg_score = sum(performance_scores) / len(performance_scores) if performance_scores else 3
    total_turns = len(performance_scores)
    
    # Формируем историю диалога для контекста
    history_summary = "\n".join([
        f"{'Interviewer' if isinstance(msg, AIMessage) else 'Candidate'}: {msg.content}" 
        for msg in messages[-10:]  # Последние 10 сообщений для контекста
    ])
    
    observer_prompt = f"""Интервью завершено. Кандидат запросил финальный фидбэк.

Контекст интервью:
- Позиция: {position}
- Заявленный уровень: {candidate_grade}
- Количество вопросов: {total_turns}
- Средняя оценка: {avg_score:.1f}/5
- Покрытые темы: {', '.join(covered_topics) if covered_topics else 'Нет'}
- Обнаруженные галлюцинации: {len(hallucinations)}

История диалога:
{history_summary}

Твоя задача: Проведи финальный анализ всего интервью и подготовь размышления для финального фидбэка.
Сфокусируйся на:
1. Общей оценке hard skills кандидата
2. Выявленных пробелах в знаниях
3. Рекомендациях по развитию

Ответь кратко (2-3 предложения) в формате: "Анализ: [твой анализ]. Рекомендации: [твои рекомендации]."
"""
    
    judge_prompt = f"""Интервью завершено. Кандидат запросил финальный фидбэк.

Контекст интервью:
- Позиция: {position}
- Заявленный уровень: {candidate_grade}
- История оценок: {[entry.get('score', 'N/A') for entry in performance_history]}
- Средняя оценка: {avg_score:.1f}/5
- Обнаруженные галлюцинации: {len(hallucinations)}

Твоя задача: Проведи финальную оценку кандидата и подготовь размышления для финального фидбэка.
Сфокусируйся на:
1. Финальной оценке уровня кандидата (Junior/Middle/Senior)
2. Рекомендации по найму (Strong Hire/Hire/No Hire)
3. Обосновании оценки

Ответь кратко (2-3 предложения) в формате: "Оценка: [твоя оценка]. Рекомендация: [твоя рекомендация]. Обоснование: [твое обоснование]."
"""
    
    try:
        # Генерируем мысли от Observer
        observer_response = llm.invoke([
            SystemMessage(content="Ты — Observer (Наблюдатель) на техническом интервью. Твоя задача — анализировать ответы кандидата и давать рекомендации."),
            HumanMessage(content=observer_prompt)
        ])
        observer_thought = observer_response.content.strip()
        
        # Генерируем мысли от Judge
        judge_response = llm.invoke([
            SystemMessage(content="Ты — Judge (Судья) на техническом интервью. Твоя задача — объективно оценивать качество ответов кандидата."),
            HumanMessage(content=judge_prompt)
        ])
        judge_thought = judge_response.content.strip()
        
        # Формируем финальные thoughts в правильном формате
        final_thoughts = f"[OBSERVER]: {observer_thought}\n[JUDGE]: {judge_thought}\n"
        
        return final_thoughts
    except Exception as e:
        print(f"Warning: Failed to generate final thoughts: {e}")
        # Fallback на базовые thoughts
        return f"[OBSERVER]: Анализ завершен. Подготовка финального фидбэка на основе {total_turns} вопросов.\n[JUDGE]: Оценка завершена. Средняя оценка: {avg_score:.1f}/5. Формирование вердикта.\n"


def logger_node(state: InterviewState):
    """Узел для логирования (выполняется после ответа интервьюера).
    
    Правильная последовательность логирования:
    - Вопрос интервьюера (из last_agent_question) - ответ кандидата (из messages[-1]) - размышления
    - Логируем как turn_id: N после анализа ответа пользователя
    - Если это последний turn (кандидат просит завершить), генерируем финальные thoughts о фидбеке
    """
    messages = state['messages']
    
    # Находим последнее HumanMessage (ответ пользователя)
    user_msg = ""
    last_user_index = -1
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            user_msg = messages[i].content
            last_user_index = i
            break
    
    # Находим последнее AIMessage ПЕРЕД последним HumanMessage (вопрос, на который отвечает пользователь)
    # Сначала пытаемся использовать last_agent_question из состояния (более надежно)
    last_question = state.get('last_agent_question', '')
    
    # Если last_agent_question не найден, ищем в истории сообщений
    if not last_question and last_user_index > 0:
        for i in range(last_user_index - 1, -1, -1):
            if isinstance(messages[i], AIMessage):
                last_question = messages[i].content
                break
    
    # Если не нашли ответ пользователя или вопрос, значит это первый запуск (инициализация)
    if not user_msg or not last_question:
        # Инициализация - не логируем
        current_log = state.get('session_log', [])
        return {
            "session_log": current_log,
            "current_thoughts": ""
        }
    
    # Проверяем, хочет ли кандидат завершить интервью
    is_final_turn = check_if_wants_to_end(user_msg)
    
    # Если это последний turn, генерируем финальные thoughts о фидбеке
    # ВАЖНО: Мы перезаписываем обычные thoughts финальными thoughts о фидбеке
    if is_final_turn:
        #print(f"[DEBUG] Detected final turn. User message: '{user_msg}'. Generating final thoughts about feedback...")
        final_thoughts = generate_final_thoughts(state)
        # Убеждаемся, что мы используем именно финальные thoughts, а не обычные из state
        thoughts = final_thoughts
        #print(f"[DEBUG] Final thoughts generated (first 300 chars): {thoughts[:300]}...")
    else:
        # Для обычных turns используем thoughts из state (от observer и judge)
        thoughts = state['current_thoughts']
    
    # Используем длину session_log + 1 для правильной нумерации turn_id
    # Это гарантирует последовательность: 1, 2, 3, ... независимо от turn_count
    current_log = state.get('session_log', [])
    turn_id = len(current_log) + 1

    # Логируем начиная с первого вопроса (turn_id >= 1)
    # turn_id = 0 - это инициализация, не логируем
    if turn_id >= 1:
        # Формируем запись лога по ТЗ:
        # - agent_visible_message: вопрос интервьюера (из предыдущего шага)
        # - user_message: ответ кандидата на этот вопрос
        # - internal_thoughts: размышления после анализа ответа (или финальные thoughts для последнего turn)
        log_entry = {
            "turn_id": turn_id,
            "agent_visible_message": last_question,
            "user_message": user_msg,
            "internal_thoughts": thoughts
        }
        
        # Обновляем лог в состоянии (append)
        updated_log = current_log + [log_entry]

        return {
            "session_log": updated_log,
            "current_thoughts": ""
        }
        
    else:
        # turn_id = 0 - инициализация, не логируем
        current_log = state.get('session_log', [])

        return {
            "session_log": current_log,
            "current_thoughts": ""
        }