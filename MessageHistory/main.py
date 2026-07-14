from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.chat_history import (
    BaseChatMessageHistory,
    InMemoryChatMessageHistory
)
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder



load_dotenv()   
model = ChatGroq(model="openai/gpt-oss-120b")

store = {}


def get_session_history(session_id : str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

promt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer all questions to the best of your ability.",

        ),
        MessagesPlaceholder(variable_name="messages"),

    ]
)

chain = promt | model
config = {"configurable" : {"session_id" : "fistChat"}}
with_message_history = RunnableWithMessageHistory(chain,get_session_history)



if __name__ == '__main__':
    while True:
        user_input= input("> ")
        for r in with_message_history.stream(
            {
                "messages" : [HumanMessage(content=user_input)]
            },
            config=config,
        ):
            print(r.content , end=" ")