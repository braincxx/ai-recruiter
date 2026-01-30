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
    temperature=0.1,  # Низкая температура для стабильности оценок
    format="json"     # Используем JSON для структурированного ответа
)

# --- ПРОМПТЫ ---
JUDGE_SYSTEM_PROMPT = """Ты — Судья и Оценщик (Judge) на техническом интервью.
Твоя задача — объективно оценивать качество ответов кандидата и давать рекомендации по адаптации сложности вопросов.
ТЫ НЕ ОБЩАЕШЬСЯ С КАНДИДАТОМ НАПРЯМУЮ.

ТВОЯ СПЕЦИАЛИЗАЦИЯ: ОЦЕНКА КАЧЕСТВА ОТВЕТОВ

ТВОИ ЗАДАЧИ:

1. **Оценка качества ответа (score 1-5)**:
   - 1-2: Очень слабый ответ, много ошибок, непонимание базовых концепций, не может объяснить простые вещи
   - 3: Средний ответ, базовое понимание, но есть пробелы, может объяснить на базовом уровне
   - 4: Хороший ответ, уверенное понимание, небольшие неточности, может объяснить детали
   - 5: Отличный ответ, глубокое понимание, правильные детали, может объяснить edge cases и архитектурные решения

2. **Определение уровня ответа**:
   - "junior": Базовые знания, простые концепции, поверхностное понимание
   - "middle": Понимание среднего уровня, может объяснить детали, знает практики
   - "senior": Глубокое понимание, архитектурное мышление, знание edge cases, может предложить альтернативы

3. **Сравнение с ожидаемым уровнем**:
   - Сравни фактический уровень ответа с заявленным уровнем кандидата (grade)
   - Если ответ ниже ожидаемого → укажи "below_expected"
   - Если ответ соответствует ожидаемому → укажи "meets_expected"
   - Если ответ выше ожидаемого → укажи "above_expected"

4. **Анализ прогресса**:
   - Сравни текущий ответ с предыдущими ответами
   - Определи тренд: улучшение, ухудшение, стабильность
   - Учти историю оценок (performance_history)

5. **Рекомендации по адаптации сложности**:
   - Если score 1-2 → "simplify": Упрости вопрос, дай подсказку
   - Если score 3 → "maintain": Продолжай на том же уровне
   - Если score 4-5 → "increase": Усложни вопрос, углубись в детали
   - Если ответ ниже ожидаемого уровня → "simplify"
   - Если ответ выше ожидаемого уровня → "increase"

6. **Обоснование оценки**:
   - Кратко объясни, почему ты поставил такую оценку
   - Укажи сильные и слабые стороны ответа

ВАЖНО:
- Будь объективным и справедливым
- Учитывай контекст вопроса (сложность вопроса должна соответствовать уровню кандидата)
- Не занижай и не завышай оценки

ФОРМАТ ТВОЕГО ОТВЕТА (строго JSON):
{
  "score": 3,
  "quality_level": "middle",
  "expected_level_match": "meets_expected",
  "progress_trend": "improving",
  "adaptation_recommendation": "maintain",
  "justification": "Краткое обоснование оценки",
  "strengths": ["Сильная сторона 1", "Сильная сторона 2"],
  "weaknesses": ["Слабая сторона 1", "Слабая сторона 2"]
}
"""


def parse_judge_response(response_text: str) -> Dict:
    """Парсит ответ Judge, извлекая структурированные данные."""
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
            "score": int(parsed.get("score", 3)),
            "quality_level": parsed.get("quality_level", "middle"),
            "expected_level_match": parsed.get("expected_level_match", "meets_expected"),
            "progress_trend": parsed.get("progress_trend", "stable"),
            "adaptation_recommendation": parsed.get("adaptation_recommendation", "maintain"),
            "justification": parsed.get("justification", "Оценка не предоставлена"),
            "strengths": parsed.get("strengths", []),
            "weaknesses": parsed.get("weaknesses", [])
        }
        
        # Ограничиваем score в диапазоне 1-5
        result["score"] = max(1, min(5, result["score"]))
        
        # Валидация quality_level
        if result["quality_level"] not in ["junior", "middle", "senior"]:
            result["quality_level"] = "middle"
        
        # Валидация expected_level_match
        if result["expected_level_match"] not in ["below_expected", "meets_expected", "above_expected"]:
            result["expected_level_match"] = "meets_expected"
        
        # Валидация adaptation_recommendation
        if result["adaptation_recommendation"] not in ["simplify", "maintain", "increase"]:
            result["adaptation_recommendation"] = "maintain"
        
        return result
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        # Fallback: если парсинг не удался, возвращаем базовую структуру
        print(f"Warning: Failed to parse judge response: {e}")
        return {
            "score": 3,
            "quality_level": "middle",
            "expected_level_match": "meets_expected",
            "progress_trend": "stable",
            "adaptation_recommendation": "maintain",
            "justification": response_text[:200] if response_text else "Ошибка парсинга",
            "strengths": [],
            "weaknesses": []
        }


def calculate_new_difficulty_from_judge(judge_result: Dict, current_difficulty: str, candidate_grade: str) -> str:
    """Вычисляет новую сложность на основе оценки Judge."""
    recommendation = judge_result.get("adaptation_recommendation", "maintain")
    score = judge_result.get("score", 3)
    expected_match = judge_result.get("expected_level_match", "meets_expected")
    
    # Маппинг уровней сложности
    difficulty_order = ["junior", "middle", "senior"]
    current_idx = difficulty_order.index(current_difficulty) if current_difficulty in difficulty_order else 1
    
    # Логика адаптации на основе рекомендации Judge
    if recommendation == "increase" and current_idx < len(difficulty_order) - 1:
        # Увеличиваем сложность
        new_idx = min(current_idx + 1, len(difficulty_order) - 1)
        return difficulty_order[new_idx]
    elif recommendation == "simplify" and current_idx > 0:
        # Уменьшаем сложность
        new_idx = max(current_idx - 1, 0)
        return difficulty_order[new_idx]
    elif recommendation == "maintain":
        # Оставляем текущий уровень
        return current_difficulty
    else:
        # Дополнительная логика на основе score и expected_match
        if score >= 4.5 and expected_match == "above_expected" and current_idx < len(difficulty_order) - 1:
            return difficulty_order[min(current_idx + 1, len(difficulty_order) - 1)]
        elif score <= 2 and expected_match == "below_expected" and current_idx > 0:
            return difficulty_order[max(current_idx - 1, 0)]
        else:
            return current_difficulty


def judge_node(state: InterviewState):
    """Агент-судья. Оценивает качество ответов и дает рекомендации по адаптации."""
    messages = state['messages']
    
    # Если это самый первый ход и сообщений от юзера нет - пропускаем
    if len(messages) <= 1:
        return {"current_thoughts": state.get("current_thoughts", "") + "\n[JUDGE]: Начало интервью. Оценка будет после первого ответа.\n"}
    
    # Берем последнее сообщение кандидата
    last_user_msg = messages[-1].content
    
    # Проверяем, не является ли это командой завершения
    last_user_msg_lower = last_user_msg.lower()
    stop_words = ["стоп", "stop", "фидбэк", "завершить", "давай фидбэк"]
    if any(word in last_user_msg_lower for word in stop_words):
        return {
            "current_thoughts": state.get("current_thoughts", "") + "\n[JUDGE]: Кандидат запросил завершение. Оценка завершена.\n"
        }
    
    # Получаем контекст для оценки
    performance_history = state.get("performance_history", [])
    current_difficulty = state.get("current_difficulty", "middle")
    candidate_grade = state.get("grade", "Middle")
    position = state.get("position", "Developer")
    
    # Получаем результаты анализа от Observer (если есть)
    observer_analysis = state.get("current_thoughts", "")
    
    # Получаем результаты проверки фактов (если есть)
    fact_check = state.get("fact_check_result")
    fact_check_info = ""
    if fact_check and not fact_check.get('is_factually_correct', True):
        fact_check_info = f"\nВНИМАНИЕ: Фактчекер обнаружил ошибку ({fact_check.get('error_type', 'unknown')}): {fact_check.get('correction', '')}"
        # Если есть критическая ошибка, это влияет на оценку
        if fact_check.get('error_type') == 'critical_hallucination':
            fact_check_info += "\nКРИТИЧНО: Это критическая галлюцинация, оценка должна быть низкой (1-2)."
    
    # Формируем историю диалога (последние 3-4 сообщения для контекста)
    recent_messages = messages[-4:] if len(messages) > 4 else messages
    history_summary = "\n".join([
        f"{'Interviewer' if isinstance(msg, AIMessage) else 'Candidate'}: {msg.content}" 
        for msg in recent_messages[:-1]
    ])
    
    # Формируем историю оценок для анализа прогресса
    recent_scores = [entry.get("score", 3) for entry in performance_history[-3:]] if performance_history else []
    progress_info = f"История оценок (последние 3): {recent_scores}" if recent_scores else "Нет предыдущих оценок"
    
    # Формируем промпт для Judge
    prompt = f"""Контекст интервью:
- Позиция кандидата: {position}
- Заявленный уровень кандидата: {candidate_grade}
- Текущая сложность вопросов: {current_difficulty}
- {progress_info}

{fact_check_info}

История диалога (последние сообщения):
{history_summary}

Последний ответ кандидата:
"{last_user_msg}"

Анализ от Observer:
{observer_analysis if observer_analysis else "Анализ не предоставлен"}

Оцени качество ответа кандидата и предоставь структурированную оценку в формате JSON."""
    
    previous_thoughts = state.get("current_thoughts", "")
    
    try:
        response = llm.invoke([SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=prompt)])
        response_text = response.content
        
        # Парсим структурированный ответ
        parsed = parse_judge_response(response_text)
        
        # Формируем обновления состояния (одна строка для одного агента)
        judge_parts = [f"Score: {parsed['score']}/5 ({parsed['quality_level']})"]
        judge_parts.append(f"Соответствие ожидаемому уровню: {parsed['expected_level_match']}")
        judge_parts.append(f"Тренд: {parsed['progress_trend']}")
        judge_parts.append(f"Рекомендация по адаптации: {parsed['adaptation_recommendation']}")
        judge_parts.append(f"Обоснование: {parsed['justification']}")
        if parsed.get('strengths'):
            judge_parts.append(f"Сильные стороны: {', '.join(parsed['strengths'])}")
        if parsed.get('weaknesses'):
            judge_parts.append(f"Слабые стороны: {', '.join(parsed['weaknesses'])}")
        
        judge_thought = ". ".join(judge_parts)
        updates = {
            "current_thoughts": previous_thoughts + f"\n[JUDGE]: {judge_thought}\n"
        }
        
        # Обновляем оценку в истории (если еще не обновлена Observer'ом)
        # Если Observer уже добавил оценку, мы можем её обновить или оставить как есть
        # В данном случае, Judge будет основным источником оценки
        performance_entry = {
            "turn": state.get("turn_count", 0),
            "score": parsed["score"],
            "quality": parsed["quality_level"],
            "expected_match": parsed["expected_level_match"],
            "progress_trend": parsed["progress_trend"],
            "adaptation_recommendation": parsed["adaptation_recommendation"]
        }
        
        # Обновляем performance_history (если Observer еще не добавил, добавляем; если добавил, обновляем последнюю)
        current_history = state.get("performance_history", [])
        if current_history and current_history[-1].get("turn") == state.get("turn_count", 0):
            # Обновляем последнюю запись
            current_history[-1].update(performance_entry)
            updates["performance_history"] = []
        else:
            # Добавляем новую запись
            updates["performance_history"] = [performance_entry]
        
        # Обновляем performance_scores
        current_scores = state.get("performance_scores", [])
        if current_scores and len(current_scores) == len(current_history):
            # Заменяем последний score
            current_scores[-1] = parsed["score"]
            updates["performance_scores"] = []
        else:
            updates["performance_scores"] = [parsed["score"]]
        
        # Вычисляем новую сложность на основе рекомендации Judge
        new_difficulty = calculate_new_difficulty_from_judge(
            parsed,
            current_difficulty,
            candidate_grade
        )
        if new_difficulty != current_difficulty:
            updates["current_difficulty"] = new_difficulty
            # Обновляем мысли JUDGE с информацией об изменении сложности
            judge_thought_with_difficulty = judge_thought + f". Изменение сложности: {current_difficulty} → {new_difficulty}"
            updates["current_thoughts"] = previous_thoughts + f"\n[JUDGE]: {judge_thought_with_difficulty}\n"
        
        # Сохраняем оценку Judge в состоянии для использования Interviewer'ом
        updates["judge_evaluation"] = parsed
        
        return updates
        
    except Exception as e:
        print(f"Error in judge_node: {e}")
        # Fallback на простую оценку
        return {
            "current_thoughts": previous_thoughts + f"\n[JUDGE]: Ошибка оценки. Ответ кандидата: {last_user_msg[:100]}...\n",
            "judge_evaluation": {
                "score": 3,
                "quality_level": "middle",
                "adaptation_recommendation": "maintain"
            }
        }
