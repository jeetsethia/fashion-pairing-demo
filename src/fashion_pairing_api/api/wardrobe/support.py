"""HTTP contracts for the in-app support assistant."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class SupportChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=1200)


class SupportChatRequest(BaseModel):
    messages: list[SupportChatMessage] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def require_user_message_last(self):
        if self.messages[-1].role != "user":
            raise ValueError("The last message must be from the user.")
        return self


class SupportChatResponse(BaseModel):
    answer: str
