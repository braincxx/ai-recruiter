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

ВАЖНО: Оценку качества ответов делает отдельный агент-Judge. Ты фокусируйся на анализе и извлечении информации.

ТВОИ ЗАДАЧИ:

1. **Детальный анализ ответа**:
   - Проанализируй, что кандидат сказал хорошо
   - Выяви ошибки, неточности, пробелы в знаниях
   - Оцени глубину понимания (но не ставь числовую оценку - это делает Judge)

2. **Извлечение тем**:
   - Явно извлеки все технические темы, которые упомянул кандидат
   - Примеры тем: "Python basics", "SQL queries", "Django ORM", "REST API", "Docker", "Git", "Algorithms"
   - Укажи темы в виде списка строк

3. **Обнаружение галлюцинаций** (предварительная проверка):
   - Обнаружь явные ложные факты (например: "Python 4.0 циклы for уберут")
   - Если обнаружена галлюцинация, укажи её в поле "hallucination"
   - Примечание: Детальную проверку фактов делает Fact Checker

4. **Проверка истории тем**:
   - Проверь, не повторяются ли темы из предыдущих ответов
   - Если тема уже обсуждалась, укажи "Смени тему"

5. **Определение off-topic**:
   - Определи, пытается ли кандидат уйти от темы
   - Если да, укажи "is_off_topic": true

6. **Инструкция для Интервьюера** (на основе анализа, без оценки):
   - Если обнаружена галлюцинация -> "Уточни факты, вежливо исправь ошибку"
   - Если кандидат уходит от темы -> "Верни в русло"
   - Если тема повторяется -> "Смени тему"
   - Если ответ поверхностный -> "Уточни детали"
   - Если ответ глубокий -> "Можно углубиться"
   - Примечание: Конкретные рекомендации по адаптации сложности даст Judge

7. Когда задаешь вопрос, ни в коем случае не давай варианты ответа
пример вопроса  "Какие конкретные методы аугментации вы применяли в своих проектах?"

ФОРМАТ ТВОЕГО ОТВЕТА (строго JSON):
{
  "analysis": "Детальный анализ ответа: что хорошо, что плохо, какие ошибки, глубина понимания",
  "topics": ["тема1", "тема2", "тема3"],
  "hallucination": "текст галлюцинации или null",
  "is_off_topic": false,
  "instruction": "Конкретная инструкция для Интервьюера на основе анализа"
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
            "hallucination": parsed.get("hallucination"),
            "is_off_topic": parsed.get("is_off_topic", False),
            "instruction": parsed.get("instruction", "Продолжи интервью")
        }
        
        # Убираем score и quality_level - это теперь делает Judge
        
        return result
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        # Fallback: если парсинг не удался, возвращаем базовую структуру
        print(f"Warning: Failed to parse observer response: {e}")
        return {
            "analysis": response_text,
            "topics": [],
            "hallucination": None,
            "is_off_topic": False,
            "instruction": "Продолжи интервью"
        }


def observer_node(state: InterviewState):
    """Агент-наблюдатель. Думает, но не говорит."""
    messages = state['messages']
    
    # Если это самый первый ход и сообщений от юзера нет - пропускаем
    if len(messages) <= 1:
        return {"current_thoughts": "[OBSERVER]: Начало интервью. Нужно познакомиться.\n"}
    
    # Берем последнее сообщение кандидата
    last_user_msg = messages[-1].content
    
    # Проверяем, не является ли это командой завершения
    last_user_msg_lower = last_user_msg.lower()
    stop_words = ["стоп", "stop", "фидбэк", "завершить", "давай фидбэк"]
    if any(word in last_user_msg_lower for word in stop_words):
        return {
            "current_thoughts": state.get("current_thoughts", "") + "\n[OBSERVER]: Analysis: Кандидат запросил завершение интервью. Instruction: Заверши интервью и перейди к фидбэку.\n"
        }

    #fact check
    fact_check = state.get("fact_check_result")
    
    fact_check_prompt_addendum = ""
    is_hallucination = False
    if fact_check and not fact_check['is_factually_correct']:
        if fact_check['error_type'] == 'critical_hallucination':
            is_hallucination = True
            fact_check_prompt_addendum = f"""
            ВНИМАНИЕ! Агент-Фактчекер обнаружил КРИТИЧЕСКУЮ ЛОЖЬ (Галлюцинацию):
            Ошибка: {fact_check['correction']}
            Твоя задача: В поле 'instruction' ОБЯЗАТЕЛЬНО скажи интервьюеру жестко, но вежливо поправить кандидата.
            Поставь score: 1.
            """
        elif fact_check['error_type'] == 'minor_inaccuracy':
            fact_check_prompt_addendum = f"""
            Фактчекер заметил неточность: {fact_check['correction']}.
            Учти это при оценке.
            """
    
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
РЕЗУЛЬТАТ ПРОВЕРКИ ФАКТОВ:
    {fact_check_prompt_addendum if fact_check_prompt_addendum else "Фактических ошибок не обнаружено."}
История диалога:
{history_summary}

Последний ответ кандидата:
"{last_user_msg}"

Проанализируй ответ кандидата и предоставь структурированный анализ в формате JSON."""
    
    preview_thoughts = state.get("current_thoughts", "") 
    try:
        response = llm.invoke([SystemMessage(content=OBSERVER_SYSTEM_PROMPT), HumanMessage(content=prompt)])
        response_text = response.content
        
        # Парсим структурированный ответ
        parsed = parse_observer_response(response_text)
        
        # Формируем обновления состояния (одна строка для одного агента)
        observer_thought = f"Analysis: {parsed['analysis']}. Topics: {', '.join(parsed['topics']) if parsed['topics'] else 'Не определены'}. Instruction: {parsed['instruction']}"
        updates = {
            "current_thoughts": preview_thoughts + f"\n[OBSERVER]: {observer_thought}\n"
        }
        
        # Добавляем новые темы
        new_topics = [topic for topic in parsed['topics'] if topic not in covered_topics]
        if new_topics:
            updates["covered_topics"] = new_topics
        
        # Обрабатываем галлюцинации
        if parsed.get("hallucination"):
            updates["hallucinations_detected"] = [parsed["hallucination"]]
        
        # Обрабатываем попытки уйти от темы
        if parsed.get("is_off_topic"):
            current_off_topic = state.get("off_topic_attempts", 0) or 0
            updates["off_topic_attempts"] = current_off_topic + 1
        
        # Примечание: Оценка качества и адаптация сложности теперь делается Judge-агентом
        if is_hallucination:
            parsed['hallucination'] = fact_check['correction']
            
        return updates
        
    except Exception as e:
        print(f"Error in observer_node: {e}")
        # Fallback на простой анализ
        return {
            "current_thoughts": state.get("current_thoughts", "") + f"\n[OBSERVER]: Ошибка анализа. Ответ кандидата: {last_user_msg[:100]}...\n"
        }