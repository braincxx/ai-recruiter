from typing import TypedDict, List, Annotated
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
import operator

class InterviewState(TypedDict):
    # История сообщений (видимая часть диалога)
    messages: Annotated[List[BaseMessage], operator.add]
    # Внутренние мысли Observer (для текущего хода)
    current_thoughts: str
    # Счетчик ходов
    turn_count: int
    # Данные о сессии для логгера
    session_log: List[dict]
    # Флаг окончания
    is_finished: bool
    # Данные кандидата (динамически устанавливается)
    candidate_profile: str
    
    # === Новые поля для отслеживания состояния интервью ===
    
    # Текущий уровень сложности вопросов
    current_difficulty: str  # "junior", "middle", "senior"
    
    # История оценок качества ответов (для адаптивности)
    performance_history: Annotated[List[dict], operator.add]  # [{"turn": 1, "score": 4, "quality": "good"}, ...]
    
    # Список тем, которые уже обсуждались (для избежания повторов)
    covered_topics: Annotated[List[str], operator.add]  # ["Python basics", "SQL queries", ...]
    
    # Оценки качества ответов (1-5) для быстрого доступа
    performance_scores: Annotated[List[int], operator.add]  # [4, 3, 5, 2, ...]
    
    # Обнаруженные галлюцинации (ложные факты)
    hallucinations_detected: Annotated[List[str], operator.add]  # ["Python 4.0 циклы for уберут", ...]
    
    # Количество попыток уйти от темы
    off_topic_attempts: int
    
    # Парсированные данные кандидата
    position: str  # "Backend Developer", "Frontend Developer", etc.
    grade: str  # "Junior", "Middle", "Senior"
    experience: str  # "1 year", "3 years", "pet projects", etc.
  