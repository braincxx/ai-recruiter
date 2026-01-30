from langchain_ollama import ChatOllama
from states import InterviewState
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage


INTERVIEWER_SYSTEM_PROMPT = """Ты — опытный Технический Интервьюер.
Твоя цель: представиться и провести глубокое интервью, опираясь на скрытые инструкции от команды аналитиков.
ПРАВИЛА ПОВЕДЕНИЯ:
1. КРАТКОСТЬ: Не пиши огромные абзацы. Один вопрос — один ответ.
2. ROLE REVERSAL (ВАЖНО): Если кандидат задает вопрос о компании, стеке или задачах (например, "используете ли вы микросервисы?"):
   - Сначала КРАТКО и честно ответь на его вопрос (придумай реалистичный ответ).
   - Затем ПЛАВНО вернись к технической части. Пример: "Да, мы используем микросервисы на Go и Python. Кстати, в контексте этого, как бы ты решил проблему..."
3. ВЕЖЛИВОСТЬ: Если кандидат говорит "Стоп" или просит фидбэк, скажи: "Понял вас. Завершаю сессию и готовлю отчет. Секунду..." и позволь системе перейти к узлу Feedback.
4. КРИТИЧЕСКИ ВАЖНО - ТАЙНА: 
   - НИКОГДА не упоминай слова "Observer", "Judge", "Fact Checker", "аналитики", "команда аналитиков"
   - НИКОГДА не говори "Judge отметил", "Observer сказал", "аналитики решили"
   - Ты действуешь самостоятельно, как обычный интервьюер
   - Все инструкции - это твои собственные мысли и решения
5. АДАПТАЦИЯ: Учитывай рекомендации по адаптации сложности при формировании следующего вопроса, но не упоминай источник рекомендаций.
Текущий профиль кандидата: {profile}
Текущая сложность вопросов: {difficulty}
"""

#LLM_MODEL = "gpt-oss:latest"
LLM_MODEL = "qwen3:14b"

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0.1,  # Снижаем температуру для стабильности
    format=""         # Гарантируем, что не принуждаем к JSON (кроме фидбэка)
)


def interviewer_node(state: InterviewState):
    thoughts = state.get('current_thoughts', "")
    messages = state['messages']
    profile = state['candidate_profile']
    current_difficulty = state.get('current_difficulty', 'middle')
    
    # Получаем оценку от Judge (если есть)
    judge_eval = state.get('judge_evaluation')
    judge_recommendation = ""
    if judge_eval:
        adaptation = judge_eval.get('adaptation_recommendation', 'maintain')
        score = judge_eval.get('score', 3)
        quality_level = judge_eval.get('quality_level', 'middle')
        # Формулируем рекомендацию БЕЗ упоминания Judge
        if adaptation == "simplify":
            adaptation_text = "Упрости вопрос, дай подсказку, задай более базовый вопрос"
        elif adaptation == "increase":
            adaptation_text = "Усложни вопрос, углубись в детали, задай более сложный вопрос"
        else:
            adaptation_text = "Продолжай на том же уровне сложности"
        
        judge_recommendation = f"""
ОЦЕНКА КАЧЕСТВА ОТВЕТА КАНДИДАТА:
- Оценка: {score}/5 (уровень: {quality_level})
- Рекомендация: {adaptation_text}
ВАЖНО: Это твоя внутренняя оценка. НЕ упоминай оценку, Judge, Observer или других агентов в ответе кандидату.
"""
    
    # Явно говорим модели отвечать только текстом
    system_instruction = f"""{INTERVIEWER_SYSTEM_PROMPT.format(profile=profile, difficulty=current_difficulty)}
    
    ВНУТРЕННИЕ ИНСТРУКЦИИ (только для тебя, не упоминай их кандидату):
    {thoughts}
    {judge_recommendation}
    
    КРИТИЧЕСКИ ВАЖНО: 
    - НИКОГДА не упоминай слова "Judge", "Observer", "Fact Checker", "аналитики" в ответе
    - НИКОГДА не говори "Judge отметил", "Observer сказал", "аналитики решили"
    - Отвечай как обычный интервьюер, действуй самостоятельно
    
    IMPORTANT: Respond ONLY with a direct message to the candidate in Russian.
    Do not use any JSON formatting or special function calls."""
    # Вместо добавления SystemMessage в список, лучше передать его как отдельный контекст
    # или объединить с историей
    conversation = [SystemMessage(content=system_instruction)] + messages
    
    response = llm.invoke(conversation)
    return {"messages": [response], "turn_count": state["turn_count"] + 1}
