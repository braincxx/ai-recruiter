import json
from typing import Literal, Optional, List
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field

from states import InterviewState
from tools.rag_tools import search_knowledge_base, get_relevant_context, index_pdf_files

# Рекомендую модель qwen2.5-coder для технических фактов, она точнее.
# Если нет, можно оставить qwen3:14b или llama3
FACT_CHECK_MODEL = "qwen3:14b" 

llm = ChatOllama(
    model=FACT_CHECK_MODEL,
    temperature=0.0, # Строгий ноль для фактов
    format="json"
)

class FactCheckOutput(BaseModel):
    is_factually_correct: bool = Field(
        ..., 
        description="True, если утверждение технически верно или это вопрос/мнение. False, только если это объективная ложь."
    )
    # Исправление ошибки валидации: добавляем default значения
    error_type: Literal["none", "minor_inaccuracy", "critical_hallucination", "conceptual_error"] = Field(
        default="none", 
        description="Тип ошибки. Если верно, ставь 'none'."
    )
    error_description: str = Field(
        default="", 
        description="Описание ошибки (если она была). Если верно, оставь пустым."
    )
    correction: str = Field(
        default="", 
        description="Правильный факт (если была ошибка). Если верно, оставь пустым."
    )
    confidence: int = Field(
        default=100, 
        description="Уверенность 0-100."
    )

# --- 2. Промпт ---
FACT_CHECKER_SYSTEM_PROMPT = """Ты — Строгий Технический Аудитор (Fact Checker).
Твоя задача — бинарная проверка истины. Ты проверяешь последнее сообщение кандидата.

ПРАВИЛА:
1. Если кандидат задает вопрос или говорит "не знаю" -> is_factually_correct: true.
2. Если кандидат высказывает субъективное мнение -> is_factually_correct: true.
3. ОШИБКОЙ считается только объективное противоречие документации (Python, SQL, и т.д.).

КЛАССИФИКАЦИЯ ОШИБОК:
- "critical_hallucination": Выдумка несуществующего синтаксиса или версий (напр. "Python 4.0 уберет while").
- "conceptual_error": Грубое непонимание (напр. "TCP это протокол прикладного уровня").
- "minor_inaccuracy": Мелкая путаница в терминах.

ВАЖНО: Выведи ответ строго в формате JSON.
Если ошибок нет, верни: {"is_factually_correct": true, "error_type": "none", "correction": "", "error_description": "", "confidence": 100}

Если ты не уверен в ответе (confidence < 80), используй RAG для поиска в базе знаний.
"""

FACT_CHECKER_SYSTEM_PROMPT_WITH_RAG = """Ты — Строгий Технический Аудитор (Fact Checker).
Твоя задача — бинарная проверка истины. Ты проверяешь последнее сообщение кандидата.

У тебя есть доступ к базе знаний из технических PDF документов. Используй эту информацию для точной проверки фактов.

ПРАВИЛА:
1. Если кандидат задает вопрос или говорит "не знаю" -> is_factually_correct: true.
2. Если кандидат высказывает субъективное мнение -> is_factually_correct: true.
3. ОШИБКОЙ считается только объективное противоречие документации (Python, SQL, и т.д.).

КЛАССИФИКАЦИЯ ОШИБОК:
- "critical_hallucination": Выдумка несуществующего синтаксиса или версий (напр. "Python 4.0 уберет while").
- "conceptual_error": Грубое непонимание (напр. "TCP это протокол прикладного уровня").
- "minor_inaccuracy": Мелкая путаница в терминах.

ВАЖНО: Выведи ответ строго в формате JSON.
Если ошибок нет, верни: {"is_factually_correct": true, "error_type": "none", "correction": "", "error_description": "", "confidence": 100}

Используй предоставленный контекст из базы знаний для повышения точности проверки.
"""

# --- 3. Логика узла ---
def fact_checker_node(state: InterviewState):
    """
    Узел проверки фактов. Запускается перед Observer.
    """
    messages = state.get('messages', [])

    # Получаем текущие мысли (обычно пустые в начале хода, но на всякий случай берем)
    previous_thoughts = state.get("current_thoughts", "")
    
    # Если истории мало или последний ход был не от человека - пропускаем
    if len(messages) <= 1 or isinstance(messages[-1], AIMessage):
        return {"fact_check_result": None}

    last_user_msg = messages[-1].content
    
    # Игнорируем короткие реплики
    if len(last_user_msg.split()) < 2:
        return {"fact_check_result": None}

    # Контекст (вопрос бота)
    last_bot_msg = messages[-2].content if len(messages) >= 2 else "Контекст отсутствует"

    user_prompt = f"""
    ВОПРОС ИНТЕРВЬЮЕРА: "{last_bot_msg}"
    ОТВЕТ КАНДИДАТА: "{last_user_msg}"
    
    Проверь этот ответ на наличие технических галлюцинаций или лжи.
    """

    try:
        # Первая попытка проверки без RAG
        response = llm.invoke([
            SystemMessage(content=FACT_CHECKER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt)
        ])
        
        # Парсинг JSON
        data = json.loads(response.content)
        
        # Валидация через Pydantic
        result_model = FactCheckOutput(**data)
        
        # Если уверенность низкая (< 80) или обнаружена ошибка, используем RAG
        use_rag = result_model.confidence < 80 or not result_model.is_factually_correct
        
        if use_rag:
            # Извлекаем ключевые термины из ответа кандидата для поиска
            search_query = f"{last_bot_msg} {last_user_msg}"
            
            # Ищем релевантную информацию в базе знаний
            try:
                rag_context = get_relevant_context(search_query, k=3)
                
                # Повторная проверка с контекстом из RAG
                user_prompt_with_rag = f"""
ВОПРОС ИНТЕРВЬЮЕРА: "{last_bot_msg}"
ОТВЕТ КАНДИДАТА: "{last_user_msg}"

КОНТЕКСТ ИЗ БАЗЫ ЗНАНИЙ:
{rag_context}

Проверь ответ кандидата на наличие технических галлюцинаций или лжи, используя предоставленный контекст из базы знаний.
"""
                
                response_with_rag = llm.invoke([
                    SystemMessage(content=FACT_CHECKER_SYSTEM_PROMPT_WITH_RAG),
                    HumanMessage(content=user_prompt_with_rag)
                ])
                
                # Парсинг результата с RAG
                data_with_rag = json.loads(response_with_rag.content)
                result_model = FactCheckOutput(**data_with_rag)
                
                fc_thought = f"\n[Fact Checker]: Correct={result_model.is_factually_correct}, Error={result_model.error_type}, {result_model.error_description} Correction: {result_model.correction}. Confidence: {result_model.confidence} [RAG использован]\n"
            except Exception as rag_error:
                # Если RAG не сработал, используем исходный результат
                print(f"Warning: RAG search failed: {rag_error}. Using initial fact check result.")
                fc_thought = f"\n[Fact Checker]: Correct={result_model.is_factually_correct}, Error={result_model.error_type}, {result_model.error_description} Correction: {result_model.correction}. Confidence: {result_model.confidence} [RAG недоступен]\n"
        else:
            fc_thought = f"\n[Fact Checker]: Correct={result_model.is_factually_correct}, Error={result_model.error_type}, {result_model.error_description} Correction: {result_model.correction}. Confidence: {result_model.confidence}\n"
        
        hallucinations_detected = state.get("hallucinations_detected", [])

        # Логируем для отладки
        if not result_model.is_factually_correct:
            print(f"\n[FactChecker Alert]: Обнаружена ошибка! {result_model.error_type} -> {result_model.correction}")
            hallucinations_detected.append(result_model.error_description)
        
        return {
            "fact_check_result": result_model.dict(),
            "current_thoughts": previous_thoughts + fc_thought,
            "hallucinations_detected": hallucinations_detected
        }

    except Exception as e:
        print(f"FactChecker Error (пропускаем шаг): {e}")
        # Возвращаем дефолтный результат "всё ок", чтобы не ломать пайплайн
        return {
            "fact_check_result": {
                "is_factually_correct": True,
                "error_type": "none",
                "correction": "",
                "confidence": 0
            },
            "current_thoughts": previous_thoughts
        }