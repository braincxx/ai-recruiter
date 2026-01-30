from states import InterviewState



def logger_node(state: InterviewState):
    """Узел для логирования (выполняется после ответа интервьюера)."""
    messages = state['messages']
    
    # Последнее сообщение - это ответ Интервьюера (AIMessage)
    ai_msg = messages[-1].content
    # Предпоследнее - это ответ Юзера (HumanMessage)
    user_msg = messages[-2].content if len(messages) > 1 else "Initial greeting or profile input"
    
    thoughts = state['current_thoughts']
    turn_id = state['turn_count']
    # Формируем запись лога по ТЗ
    log_entry = {
        "turn_id": turn_id,
        "agent_visible_message": ai_msg,
        "user_message": user_msg,
        "internal_thoughts": thoughts
    }
   # state['current_thoughts'] = ""
    
    # Обновляем лог в состоянии (append)
    current_log = state.get('session_log', [])
    updated_log = current_log + [log_entry]

    return {"session_log": updated_log,
           "current_thoughts": ""}