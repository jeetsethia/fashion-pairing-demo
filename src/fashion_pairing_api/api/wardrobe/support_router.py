"""Authenticated support chat backed by the configured Gemini connection."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from fashion_pairing_api.api.common.llm import get_fashion_llm, run_llm
from fashion_pairing_api.api.common.supabase import get_current_user_id
from fashion_pairing_api.api.wardrobe.support import SupportChatRequest, SupportChatResponse

router = APIRouter(prefix="/wardrobe/support", tags=["support"])


@router.post("/chat", response_model=SupportChatResponse)
def chat(
    request: SupportChatRequest,
    http_request: Request,
    _user_id: Annotated[str, Depends(get_current_user_id)],
) -> SupportChatResponse:
    llm = get_fashion_llm(http_request)
    request_id = http_request.state.request_id
    messages = [message.model_dump() for message in request.messages]
    answer = run_llm(
        "support_chat", lambda: llm.support_chat(messages, request_id), request_id
    )
    return SupportChatResponse(answer=answer)
