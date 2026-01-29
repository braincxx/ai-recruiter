from langchain_ollama import ChatOllama
from states import InterviewState
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage


INTERVIEWER_SYSTEM_PROMPT = """Ты — опытный Технический Интервьюер.
Твоя цель: представиться и провести глубокое интервью, опираясь на скрытые инструкции Ментора (Observer).
ПРАВИЛА ПОВЕДЕНИЯ:
1. КРАТКОСТЬ: Не пиши огромные абзацы. Один вопрос — один ответ.
2. ROLE REVERSAL (ВАЖНО): Если кандидат задает вопрос о компании, стеке или задачах (например, "используете ли вы микросервисы?"):
   - Сначала КРАТКО и честно ответь на его вопрос (придумай реалистичный ответ от лица компании).
   - Затем ПЛАВНО вернись к технической части. Пример: "Да, мы используем микросервисы на Go и Python. Кстати, в контексте этого, как бы ты решил проблему..."
3. ВЕЖЛИВОСТЬ: Если кандидат говорит "Стоп" или просит фидбэк, скажи: "Понял вас. Завершаю сессию и готовлю отчет. Секунду..." и позволь системе перейти к узлу Feedback.
4. ТАЙНА: Не упоминай Ментора. Ты действуешь самостоятельно.
Текущий профиль кандидата: {profile}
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
    # Явно говорим модели отвечать только текстом
    system_instruction = f"""{INTERVIEWER_SYSTEM_PROMPT.format(profile=profile)}
    
    SECRET INSTRUCTION FROM MENTOR:
    {thoughts}
    
    IMPORTANT: Respond ONLY with a direct message to the candidate in Russian.
    Do not use any JSON formatting or special function calls."""
    # Вместо добавления SystemMessage в список, лучше передать его как отдельный контекст
    # или объединить с историей
    conversation = [SystemMessage(content=system_instruction)] + messages
    
    response = llm.invoke(conversation)
    return {"messages": [response], "turn_count": state["turn_count"] + 1}
