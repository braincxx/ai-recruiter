from typing import TypedDict, List, Annotated,  Optional, Any
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
import operator

class InterviewState(TypedDict):
    # История сообщений (видимая часть диалога)
    messages: Annotated[List[BaseMessage], operator.add]
    # Внутренние мысли  (для текущего хода)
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
    
    fact_check_result: Optional[dict]

    # Количество попыток уйти от темы
    off_topic_attempts: int
    
    # Оценка от Judge-агента
    judge_evaluation: Optional[dict]  # {"score": 3, "quality_level": "middle", "adaptation_recommendation": "maintain", ...}
    
    # Парсированные данные кандидата
    position: str  # "Backend Developer", "Frontend Developer", etc.
    grade: str  # "Junior", "Middle", "Senior"
    experience: str  # "1 year", "3 years", "pet projects", etc.
    
    # Последний вопрос интервьюера (для правильного логирования)
    last_agent_question: Optional[str]  # Сохраняем вопрос для логирования в следующем turn
  