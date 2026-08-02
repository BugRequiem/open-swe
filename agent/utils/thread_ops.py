"""Shared LangGraph thread helpers for the dashboard.

The webhook triggers (Slack / Linear / GitHub) dispatch through
``agent.dispatch.dispatch_agent_run`` with ``multitask_strategy="interrupt"``,
so they no longer need a busy-check or an in-process lock. The store-queue
below is retained for the dashboard's deliberate "inject a follow-up into a
run that's already in flight" path (``thread_api.send_dashboard_message``).
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any

from langgraph_sdk import get_client

logger = logging.getLogger(__name__)

MAX_QUEUED_MESSAGES = 100


def langgraph_url() -> str:
    return os.environ.get("LANGGRAPH_URL") or os.environ.get(
        "LANGGRAPH_URL_PROD", "http://localhost:2024"
    )


def langgraph_client():
    return get_client(url=langgraph_url())


async def get_thread_active_status(thread_id: str) -> bool | None:
    """Return whether the thread is active, or None when status cannot be determined."""
    try:
        thread = await langgraph_client().threads.get(thread_id)
        status = thread.get("status", "idle") if isinstance(thread, dict) else "idle"
        logger.info("Thread %s status check: status=%s", thread_id, status)
        return status == "busy"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to get thread status for %s: %s", thread_id, exc)
        return None


async def queue_message_for_thread(
    thread_id: str, message_content: str | list[dict[str, Any]] | dict[str, Any]
) -> bool:
    """Queue a follow-up message for a busy thread (FIFO store namespace).

    Used by the dashboard to inject a follow-up into a run that's already in
    flight; webhook triggers use ``multitask_strategy="interrupt"`` instead.
    """
    client = langgraph_client()
    try:
        namespace = ("queue", thread_id)
        key = "pending_messages"
        new_message = {
            "id": uuid.uuid4().hex,
            "content": message_content,
            "created_at_ms": _queued_now_ms(),
        }

        existing_messages: list[dict[str, Any]] = []
        try:
            existing_item = await client.store.get_item(namespace, key)
            if existing_item and existing_item.get("value"):
                existing_messages = existing_item["value"].get("messages", [])
        except Exception:  # noqa: BLE001
            logger.debug("No existing queued messages for thread %s", thread_id)

        existing_messages.append(new_message)
        if len(existing_messages) > MAX_QUEUED_MESSAGES:
            existing_messages = existing_messages[-MAX_QUEUED_MESSAGES:]
            logger.warning(
                "Thread %s queue capped at %d messages (dropped oldest)",
                thread_id,
                MAX_QUEUED_MESSAGES,
            )
        await client.store.put_item(namespace, key, {"messages": existing_messages})
        logger.info(
            "Queued message for thread %s (total queued: %d)",
            thread_id,
            len(existing_messages),
        )
        return True
    except Exception:
        logger.exception("Failed to queue message for thread %s", thread_id)
        return False


def _queued_now_ms() -> int:
    from datetime import UTC, datetime

    return int(datetime.now(UTC).timestamp() * 1000)


async def list_queued_messages_for_thread(thread_id: str) -> list[dict[str, Any]]:
    client = langgraph_client()
    namespace = ("queue", thread_id)
    try:
        item = await client.store.get_item(namespace, "pending_messages")
    except Exception:
        logger.debug("Failed to read queued messages for thread %s", thread_id, exc_info=True)
        return []
    value = item.get("value") if isinstance(item, dict) else getattr(item, "value", None)
    messages = value.get("messages") if isinstance(value, dict) else None
    if not isinstance(messages, list):
        return []
    result: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        text = ""
        images: list[dict[str, Any]] = []
        if isinstance(content, str):
            text = content
        elif isinstance(content, dict):
            text = str(content.get("display_text") or content.get("text") or "")
            raw_images = content.get("images")
            if isinstance(raw_images, list):
                images = _queued_image_chunks(raw_images)
        elif isinstance(content, list):
            texts = [
                str(block.get("text") or "")
                for block in content
                if isinstance(block, dict) and block.get("type") in {"text", "input_text"}
            ]
            text = "\n".join(item for item in texts if item)
            images = _queued_image_chunks(content)
        result.append(
            {
                "id": str(message.get("id") or f"queued-{index}"),
                "content": text,
                "images": images,
                "createdAt": int(message.get("created_at_ms") or 0),
            }
        )
    return result


def _queued_image_chunks(blocks: list[Any]) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        raw_base64 = block.get("base64")
        raw_mime = block.get("mimeType") or block.get("mime_type")
        if not isinstance(raw_base64, str) or not isinstance(raw_mime, str):
            continue
        image: dict[str, Any] = {
            "kind": "image",
            "base64": raw_base64,
            "mimeType": raw_mime,
        }
        file_name = block.get("fileName") or block.get("file_name")
        if isinstance(file_name, str) and file_name:
            image["fileName"] = file_name
        images.append(image)
    return images
