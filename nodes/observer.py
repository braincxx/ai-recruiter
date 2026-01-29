import json
import re
from typing import List, Dict
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from states import InterviewState

#LLM_MODEL = "gpt-oss:latest"
LLM_MODEL = "qwen3:14b"

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0.1,  # Снижаем температуру для стабильности
    format="json"     # Используем JSON для структурированного ответа
)

# --- ПРОМПТЫ ---
OBSERVER_SYSTEM_PROMPT = """Ты — Ментор и Наблюдатель (Observer) на техническом интервью.
Твоя задача — детально анализировать ответы кандидата и давать скрытые инструкции Интервьюеру.
ТЫ НЕ ОБЩАЕШЬСЯ С КАНДИДАТОМ НАПРЯМУЮ.

ТВОИ ЗАДАЧИ:

1. **Проверка фактов и галлюцинаций**:
   - Проверь техническую корректность ответа
   - Обнаружь ложные факты (например: "Python компилируется в машинный код напрямую", "Python 4.0 циклы for уберут", "SQL инъекции невозможны в Django ORM")
   - Если обнаружена галлюцинация, укажи её в поле "hallucination"

2. **Извлечение тем**:
   - Явно извлеки все технические темы, которые упомянул кандидат
   - Примеры тем: "Python basics", "SQL queries", "Django ORM", "REST API", "Docker", "Git", "Algorithms"
   - Укажи темы в виде списка строк

3. **Оценка качества ответа (score 1-5)**:
   - 1-2: Очень слабый ответ, много ошибок, непонимание базовых концепций
   - 3: Средний ответ, базовое понимание, но есть пробелы
   - 4: Хороший ответ, уверенное понимание, небольшие неточности
   - 5: Отличный ответ, глубокое понимание, правильные детали

4. **Оценка уровня ответа**:
   - "junior": Базовые знания, простые концепции
   - "middle": Понимание среднего уровня, может объяснить детали
   - "senior": Глубокое понимание, архитектурное мышление, знание edge cases

5. **Проверка истории**:
   - Проверь, не повторяются ли темы из предыдущих ответов
   - Если тема уже обсуждалась, укажи "Смени тему"

6. **Инструкция для Интервьюера**:
   - Если ответ слабый (score 1-2) -> "Задай наводящий вопрос" или "Упрости вопрос"
   - Если ответ средний (score 3) -> "Уточни детали" или "Задай вопрос на том же уровне"
   - Если ответ сильный (score 4-5) -> "Углубись в детали" или "Смени тему на более сложную"
   - Если кандидат уходит от темы -> "Верни в русло"
   - Если обнаружена галлюцинация -> "Уточни факты, вежливо исправь ошибку"

ФОРМАТ ТВОЕГО ОТВЕТА (строго JSON):
{
  "analysis": "Детальный анализ ответа: что хорошо, что плохо, какие ошибки",
  "topics": ["тема1", "тема2", "тема3"],
  "score": 3,
  "quality_level": "middle",
  "hallucination": "текст галлюцинации или null",
  "is_off_topic": false,
  "instruction": "Конкретная инструкция для Интервьюера"
}
"""


def parse_observer_response(response_text: str) -> Dict:
    """Парсит ответ Observer, извлекая структурированные данные."""
    try:
        # Пытаемся извлечь JSON из ответа (может быть обернут в markdown)
        json_match = re.search(r'\{[\s\S]*\}', response_text)
        if json_match:
            json_str = json_match.group(0)
            parsed = json.loads(json_str)
        else:
            # Если JSON не найден, пытаемся распарсить весь текст
            parsed = json.loads(response_text)
        
        # Валидация и нормализация
        result = {
            "analysis": parsed.get("analysis", "Анализ не предоставлен"),
            "topics": parsed.get("topics", []),
            "score": int(parsed.get("score", 3)),
            "quality_level": parsed.get("quality_level", "middle"),
            "hallucination": parsed.get("hallucination"),
            "is_off_topic": parsed.get("is_off_topic", False),
            "instruction": parsed.get("instruction", "Продолжи интервью")
        }
        
        # Ограничиваем score в диапазоне 1-5
        result["score"] = max(1, min(5, result["score"]))
        
        return result
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        # Fallback: если парсинг не удался, возвращаем базовую структуру
        print(f"Warning: Failed to parse observer response: {e}")
        return {
            "analysis": response_text,
            "topics": [],
            "score": 3,
            "quality_level": "middle",
            "hallucination": None,
            "is_off_topic": False,
            "instruction": "Продолжи интервью"
        }


def calculate_new_difficulty(performance_history: List[dict], current_difficulty: str, candidate_grade: str) -> str:
    """Вычисляет новую сложность на основе истории производительности."""
    if not performance_history:
        return current_difficulty
    
    # Берем последние 3 оценки для анализа тренда
    recent_scores = [entry.get("score", 3) for entry in performance_history[-3:]]
    if not recent_scores:
        return current_difficulty
    
    avg_score = sum(recent_scores) / len(recent_scores)
    
    # Маппинг уровней сложности
    difficulty_order = ["junior", "middle", "senior"]
    current_idx = difficulty_order.index(current_difficulty) if current_difficulty in difficulty_order else 1
    
    # Логика адаптации:
    # - Если средний score >= 4.5 и текущий уровень не senior -> повышаем
    # - Если средний score <= 2 и текущий уровень не junior -> понижаем
    # - Если средний score между 3-4 -> оставляем текущий уровень
    
    if avg_score >= 4.5 and current_idx < len(difficulty_order) - 1:
        new_idx = min(current_idx + 1, len(difficulty_order) - 1)
        return difficulty_order[new_idx]
    elif avg_score <= 2 and current_idx > 0:
        new_idx = max(current_idx - 1, 0)
        return difficulty_order[new_idx]
    else:
        return current_difficulty


def observer_node(state: InterviewState):
    """Агент-наблюдатель. Думает, но не говорит."""
    messages = state['messages']
    
    # Если это самый первый ход и сообщений от юзера нет - пропускаем
    if len(messages) <= 1:
        return {"current_thoughts": "Начало интервью. Нужно познакомиться."}
    
    # Берем последнее сообщение кандидата
    last_user_msg = messages[-1].content
    
    # Проверяем, не является ли это командой завершения
    last_user_msg_lower = last_user_msg.lower()
    stop_words = ["стоп", "stop", "фидбэк", "завершить", "давай фидбэк"]
    if any(word in last_user_msg_lower for word in stop_words):
        return {
            "current_thoughts": "[Analysis]: Кандидат запросил завершение интервью.\n[Instruction]: Заверши интервью и перейди к фидбэку."
        }
    
    # Собираем контекст для анализа
    covered_topics = state.get("covered_topics", [])
    performance_history = state.get("performance_history", [])
    current_difficulty = state.get("current_difficulty", "middle")
    candidate_grade = state.get("grade", "Middle")
    position = state.get("position", "Developer")
    
    # Формируем историю диалога
    history_summary = "\n".join([f"{'Interviewer' if isinstance(msg, AIMessage) else 'Candidate'}: {msg.content}" 
                                 for msg in messages[:-1]])
    
    # Формируем промпт с контекстом
    prompt = f"""Контекст интервью:
- Позиция кандидата: {position}
- Ожидаемый уровень: {candidate_grade}
- Текущая сложность вопросов: {current_difficulty}
- Уже покрытые темы: {', '.join(covered_topics) if covered_topics else 'Нет'}
- История оценок (последние 3): {[entry.get('score', 'N/A') for entry in performance_history[-3:]] if performance_history else 'Нет'}

История диалога:
{history_summary}

Последний ответ кандидата:
"{last_user_msg}"

Проанализируй ответ кандидата и предоставь структурированный анализ в формате JSON."""
    
    try:
        response = llm.invoke([SystemMessage(content=OBSERVER_SYSTEM_PROMPT), HumanMessage(content=prompt)])
        response_text = response.content
        
        # Парсим структурированный ответ
        parsed = parse_observer_response(response_text)
        
        # Формируем обновления состояния
        updates = {
            "current_thoughts": f"[Analysis]: {parsed['analysis']}\n[Topics]: {', '.join(parsed['topics']) if parsed['topics'] else 'Не определены'}\n[Score]: {parsed['score']}/5 ({parsed['quality_level']})\n[Instruction]: {parsed['instruction']}"
        }
        
        # Добавляем новые темы
        new_topics = [topic for topic in parsed['topics'] if topic not in covered_topics]
        if new_topics:
            updates["covered_topics"] = new_topics
        
        # Добавляем оценку в историю
        performance_entry = {
            "turn": state.get("turn_count", 0),
            "score": parsed["score"],
            "quality": parsed["quality_level"],
            "topics": parsed["topics"]
        }
        updates["performance_history"] = [performance_entry]
        updates["performance_scores"] = [parsed["score"]]
        
        # Обрабатываем галлюцинации
        if parsed.get("hallucination"):
            updates["hallucinations_detected"] = [parsed["hallucination"]]
        
        # Обрабатываем попытки уйти от темы
        if parsed.get("is_off_topic"):
            current_off_topic = state.get("off_topic_attempts", 0) or 0
            updates["off_topic_attempts"] = current_off_topic + 1
        
        # Вычисляем новую сложность на основе истории
        new_difficulty = calculate_new_difficulty(
            performance_history + [performance_entry],
            current_difficulty,
            candidate_grade
        )
        if new_difficulty != current_difficulty:
            updates["current_difficulty"] = new_difficulty
        
        return updates
        
    except Exception as e:
        print(f"Error in observer_node: {e}")
        # Fallback на простой анализ
        return {
            "current_thoughts": f"Ошибка анализа. Ответ кандидата: {last_user_msg[:100]}..."
        }