
from states.states import InterviewState
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
import re

# Pydantic модель для структурированного парсинга профиля
class CandidateProfile(BaseModel):
    """Структурированный профиль кандидата, извлеченный из текста."""
    position: str = Field(
        description="Позиция кандидата (например: Backend Developer, Frontend Developer, Fullstack Developer, DevOps Engineer)"
    )
    grade: str = Field(
        description="Уровень кандидата: Junior, Middle или Senior"
    )
    experience: str = Field(
        description="Опыт работы кандидата (например: '1 year', '3 years', 'pet projects', '6 months')"
    )


def parse_candidate_profile(profile_text: str) -> dict:
    """
    Парсит профиль кандидата из текста используя LLM с structured output (tool use).
    """
    # Создаем LLM для парсинга
    LLM_MODEL = "qwen3:14b"
    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0.1,
    )
    
    # Используем structured output для парсинга
    structured_llm = llm.with_structured_output(CandidateProfile)
    
    # Промпт для извлечения информации
    parse_prompt = f"""Извлеки структурированную информацию о кандидате из следующего текста.

Текст профиля кандидата:
{profile_text}

Извлеки:
1. Позицию (Position) - например: Backend Developer, Frontend Developer, Fullstack Developer, DevOps Engineer, Data Engineer и т.д.
2. Грейд (Grade) - Junior, Middle или Senior. Если не указан явно, определи на основе опыта и описания.
3. Опыт (Experience) - конкретный опыт работы, например: "1 year", "3 years", "pet projects", "6 months", "2 года" и т.д.

Если какая-то информация не указана явно, попробуй определить её из контекста. Если определить невозможно, используй разумные значения по умолчанию."""
    
    try:
        # Вызываем LLM для парсинга
        parsed_profile = structured_llm.invoke(parse_prompt)
        
        # Преобразуем Pydantic модель в словарь
        return {
            "position": parsed_profile.position,
            "grade": parsed_profile.grade,
            "experience": parsed_profile.experience
        }
    except Exception as e:
        # Fallback на простой парсинг в случае ошибки
        print(f"Warning: LLM parsing failed ({e}), using fallback parser")
        text_lower = profile_text.lower()
        
        # Простой fallback парсинг
        grade = "Junior"
        if "senior" in text_lower:
            grade = "Senior"
        elif "middle" in text_lower or "mid" in text_lower:
            grade = "Middle"
        elif "junior" in text_lower or "джун" in text_lower:
            grade = "Junior"
        
        position = "Developer"
        if "backend" in text_lower:
            position = "Backend Developer"
        elif "frontend" in text_lower:
            position = "Frontend Developer"
        elif "fullstack" in text_lower or "full stack" in text_lower:
            position = "Fullstack Developer"
        elif "devops" in text_lower:
            position = "DevOps Engineer"
        
        experience = profile_text
        exp_match = re.search(r'(\d+\s*(год|лет|year|years|месяц|месяцев|month|months))', text_lower)
        if exp_match:
            experience = exp_match.group(0)
        elif "pet" in text_lower or "pet-проект" in text_lower or "пет-проект" in text_lower:
            experience = "Pet projects"
        
        return {
            "position": position,
            "grade": grade,
            "experience": experience
        }


def check_stop_condition(state: InterviewState):
    """
    Проверяет, хочет ли пользователь завершить интервью.
    Сначала проверяет явные ключевые слова, затем использует LLM для сложных случаев.
    """
    messages = state['messages']
    # Ищем последнее сообщение именно от человека
    user_messages = [m.content for m in messages if isinstance(m, HumanMessage)]
    
    if not user_messages:
        return "wait_user"
    
    last_user_msg = user_messages[-1].lower()
    
    # ПЕРВЫЙ ЭТАП: Проверка явных ключевых слов (быстрая проверка)
    stop_words = ["стоп", "stop", "фидбэк", "завершить", "давай фидбэк", "заверши", "конец", "закончи"]
    
    # Проверяем, есть ли явные команды завершения
    if any(word in last_user_msg for word in stop_words):
        return "feedback"
    
    # ВТОРОЙ ЭТАП: Если явных команд нет, используем LLM для сложных случаев
    # Но только если сообщение короткое (длинные ответы - это точно не запрос на завершение)
    if len(last_user_msg.split()) > 20:
        # Длинные ответы - это точно не запрос на завершение
        return "wait_user"
    
    class CheckFeedback(BaseModel):
        is_wanna_end: bool = Field(
            default=False,
            description="Хочет ли пользователь завершить диалог. True ТОЛЬКО если явно просит завершить интервью, получить фидбэк или остановиться. False для всех остальных случаев, включая технические ответы, вопросы, развернутые объяснения."
        )

    LLM_MODEL = "qwen3:14b"
    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0.1,
    )
    
    # Используем structured output для парсинга
    structured_llm = llm.with_structured_output(CheckFeedback)
    
    # Улучшенный промпт для более точного определения
    parse_prompt = f"""Определи, хочет ли пользователь ЗАВЕРШИТЬ интервью по последнему сообщению.

ВАЖНО: 
- True ТОЛЬКО если пользователь ЯВНО просит завершить интервью, получить фидбэк, остановиться, закончить
- False для всех остальных случаев: технические ответы, вопросы, развернутые объяснения, продолжение диалога

Примеры True:
- "Стоп", "Заверши интервью", "Давай фидбэк", "Хочу получить оценку"
- "Остановись", "Закончи", "Достаточно"

Примеры False:
- Любые технические ответы на вопросы
- Вопросы к интервьюеру
- Развернутые объяснения
- Продолжение диалога

Последнее сообщение пользователя: "{user_messages[-1]}"

Ответь True или False."""
    
    try:
        # Вызываем LLM для парсинга
        result = structured_llm.invoke(parse_prompt)
        if result.is_wanna_end:
            return "feedback"
    except Exception as e:
        # В случае ошибки - не завершаем интервью (безопаснее)
        print(f"Warning: Error in check_stop_condition: {e}")
        return "wait_user"
    
    return "wait_user"