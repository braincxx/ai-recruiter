import json
import re
from states import InterviewState
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage

# Унифицируем модель с остальными узлами
LLM_MODEL = "qwen3:14b"
llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0.1,  # Снижаем температуру для стабильности
    format="json"     # Используем JSON для структурированного ответа
)

# Файл для логов
LOG_FILE = "interview_log.json"

FEEDBACK_PROMPT_TEMPLATE = """Интервью завершено. Твоя задача — провести глубокий аудит диалога и составить обучающий артефакт.

РАЗМЫШЛЕНИЯ АГЕНТОВ О ФИНАЛЬНОМ ФИДБЕКЕ:
{internal_thoughts}

Верни ТОЛЬКО валидный JSON со следующей структурой (без markdown обертки, только чистый JSON):
{{
  "grade": "Junior / Middle / Senior (на основе качества ответов)",
  "hiring_recommendation": "Strong Hire / Hire / No Hire",
  "confidence_score": "0-100%",
  "hard_skills": {{
     "confirmed": ["Список навыков, которые кандидат подтвердил делом"],
     "gaps": [
        {{
          "topic": "Название темы",
          "correct_answer": "Краткий и технически верный ответ, который должен был дать кандидат"
        }}
     ]
  }},
  "soft_skills": {{
     "clarity": "Оценка четкости речи",
     "honesty": "Оценка честности (заметил ли ты попытки обмана или галлюцинации?)",
     "engagement": "Задавал ли кандидат встречные вопросы и как взаимодействовал?",
     "adaptability": "Как кандидат реагировал на усложнение вопросов?"
  }},
  "roadmap": ["3-4 конкретных шага для профессионального роста"]
}}
Важно: 
- Верни ТОЛЬКО валидный JSON, без дополнительного текста, без markdown обертки.
- Используй размышления агентов выше для формирования фидбэка.
"""


def parse_feedback_json(response_text: str) -> dict:
    """
    Парсит JSON из ответа LLM, убирая markdown обертку если она есть.
    Возвращает валидный словарь или None если парсинг не удался.
    """
    try:
        # Пытаемся найти JSON в тексте (может быть обернут в markdown)
        json_match = re.search(r'\{[\s\S]*\}', response_text)
        if json_match:
            json_str = json_match.group(0)
            parsed = json.loads(json_str)
            return parsed
        else:
            # Если JSON не найден, пытаемся распарсить весь текст
            parsed = json.loads(response_text)
            return parsed
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"Warning: Failed to parse feedback JSON: {e}")
        return None


def create_fallback_feedback(state: InterviewState) -> dict:
    """
    Создает структурированный фидбэк на основе данных из состояния,
    если парсинг ответа LLM не удался.
    """
    performance_scores = state.get("performance_scores", [])
    hallucinations = state.get("hallucinations_detected", [])
    covered_topics = state.get("covered_topics", [])
    
    # Вычисляем средний score
    avg_score = sum(performance_scores) / len(performance_scores) if performance_scores else 3
    
    # Определяем grade на основе среднего score
    if avg_score >= 4:
        grade = "Senior"
        hiring = "Strong Hire"
    elif avg_score >= 3:
        grade = "Middle"
        hiring = "Hire"
    else:
        grade = "Junior"
        hiring = "No Hire" if avg_score < 2.5 else "Hire"
    
    # Формируем gaps на основе галлюцинаций
    gaps = []
    if hallucinations:
        for hallucination in hallucinations:
            gaps.append({
                "topic": "Техническая ошибка / Галлюцинация",
                "correct_answer": f"Кандидат утверждал: '{hallucination}'. Это неверная информация. Необходимо проверить факты перед ответом."
            })
    
    return {
        "grade": grade,
        "hiring_recommendation": hiring,
        "confidence_score": f"{min(100, max(50, int(avg_score * 20)))}%",
        "hard_skills": {
            "confirmed": covered_topics if covered_topics else ["Базовые навыки"],
            "gaps": gaps if gaps else [{"topic": "Требуется дополнительная оценка", "correct_answer": "Недостаточно данных для анализа"}]
        },
        "soft_skills": {
            "clarity": "Требуется дополнительная оценка",
            "honesty": "Высокая" if not hallucinations else "Обнаружены технические ошибки",
            "engagement": "Требуется дополнительная оценка",
            "adaptability": "Требуется дополнительная оценка"
        },
        "roadmap": [
            "Улучшить технические знания в области разработки",
            "Практиковаться в решении технических задач",
            "Изучить best practices в выбранной области"
        ]
    }


def validate_feedback_structure(feedback: dict) -> dict:
    """
    Валидирует и нормализует структуру фидбэка.
    Заполняет отсутствующие поля значениями по умолчанию.
    """
    if not isinstance(feedback, dict):
        return None
    
    # Обязательные поля верхнего уровня
    validated = {
        "grade": feedback.get("grade", "Junior"),
        "hiring_recommendation": feedback.get("hiring_recommendation", "No Hire"),
        "confidence_score": feedback.get("confidence_score", "50%"),
        "hard_skills": feedback.get("hard_skills", {}),
        "soft_skills": feedback.get("soft_skills", {}),
        "roadmap": feedback.get("roadmap", [])
    }
    
    # Валидация hard_skills
    if not isinstance(validated["hard_skills"], dict):
        validated["hard_skills"] = {}
    validated["hard_skills"]["confirmed"] = validated["hard_skills"].get("confirmed", [])
    validated["hard_skills"]["gaps"] = validated["hard_skills"].get("gaps", [])
    
    # Валидация soft_skills
    if not isinstance(validated["soft_skills"], dict):
        validated["soft_skills"] = {}
    validated["soft_skills"]["clarity"] = validated["soft_skills"].get("clarity", "Не оценено")
    validated["soft_skills"]["honesty"] = validated["soft_skills"].get("honesty", "Не оценено")
    validated["soft_skills"]["engagement"] = validated["soft_skills"].get("engagement", "Не оценено")
    validated["soft_skills"]["adaptability"] = validated["soft_skills"].get("adaptability", "Не оценено")
    
    # Валидация roadmap
    if not isinstance(validated["roadmap"], list):
        validated["roadmap"] = []
    
    return validated

def format_feedback_as_string(feedback: dict) -> str:
    """
    Форматирует фидбэк как строку в указанном структурированном формате.
    """
    output = "Вердикт\n"
    output += f"Grade: {feedback['grade']}\n"
    output += f"Hiring Recommendation: {feedback['hiring_recommendation']}\n"
    output += f"Confidence Score: {feedback['confidence_score']}\n\n"
    
    output += "Анализ Hard Skills\n"
    output += "✅ Confirmed Skills:\n"
    for skill in feedback['hard_skills']['confirmed']:
        output += f"- {skill}\n"
    output += "\n❌ Knowledge Gaps:\n"
    for gap in feedback['hard_skills']['gaps']:
        output += f"- Topic: {gap['topic']}\n  Correct Answer: {gap['correct_answer']}\n"
    output += "\n"
    
    output += "Анализ Soft Skills & Communication\n"
    output += f"Clarity: {feedback['soft_skills']['clarity']}\n"
    output += f"Honesty: {feedback['soft_skills']['honesty']}\n"
    output += f"Engagement: {feedback['soft_skills']['engagement']}\n"
    # Adaptability не в описанной структуре, но оставим если есть
    if 'adaptability' in feedback['soft_skills']:
        output += f"Adaptability: {feedback['soft_skills']['adaptability']}\n"
    output += "\n"
    
    output += "Персональный Roadmap (Next Steps)\n"
    for step in feedback['roadmap']:
        output += f"- {step}\n"
    
    # Опционально: Ссылки (если добавлены в будущем, можно расширить)
    
    return output


def feedback_node(state: InterviewState):
    """Генерация финального отчета на основе internal_thoughts из последнего turn."""
    messages = state['messages']
    
    # Получаем internal_thoughts из последнего turn (они уже должны быть залогированы в logger_node)
    internal_thoughts = ""
    if state.get('session_log'):
        last_turn = state['session_log'][-1]
        internal_thoughts = last_turn.get('internal_thoughts', '')
    
    # Если thoughts не найдены, используем текущие thoughts из состояния
    if not internal_thoughts:
        internal_thoughts = state.get('current_thoughts', '')
        if not internal_thoughts:
            # Fallback на базовые thoughts
            internal_thoughts = "[OBSERVER]: Анализ завершен. Подготовка финального фидбэка.\n[JUDGE]: Оценка завершена. Формирование вердикта.\n"
    
    # Формируем промпт с internal_thoughts
    feedback_prompt = FEEDBACK_PROMPT_TEMPLATE.format(internal_thoughts=internal_thoughts)
    
    # Добавляем запрос на фидбэк
    try:
        response = llm.invoke(messages + [SystemMessage(content=feedback_prompt)])
        response_text = response.content
    except Exception as e:
        print(f"Error generating feedback: {e}")
        response_text = ""
    
    # Парсим JSON из ответа
    feedback_json = parse_feedback_json(response_text)
    
    # Если парсинг не удался, создаем fallback фидбэк
    if feedback_json is None:
        print("Warning: Failed to parse feedback from LLM. Using fallback feedback.")
        feedback_json = create_fallback_feedback(state)
    
    # Валидируем структуру фидбэка
    feedback_json = validate_feedback_structure(feedback_json)
    
    if feedback_json is None:
        print("Error: Could not create valid feedback structure.")
        feedback_json = create_fallback_feedback(state)
    
    # Форматируем фидбэк в строку
    final_feedback_str = format_feedback_as_string(feedback_json)
    
    # Сохраняем итоговый файл
    final_json = {
        "participant_name": "Невров Денис Юрьевич",
        "turns": state['session_log'],
        "final_feedback": final_feedback_str
    }
    
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(final_json, f, ensure_ascii=False, indent=2)
    
    print(f"\n--- ИНТЕРВЬЮ ЗАВЕРШЕНО. ЛОГ СОХРАНЕН В {LOG_FILE} ---")
    return {"is_finished": True}