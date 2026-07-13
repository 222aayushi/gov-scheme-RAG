import time
from flask import has_request_context, session

class ConversationContextManager:
    """
    Manages conversational context (memory) for the Government Scheme chatbot.
    Uses Flask session for per-user session storage, and falls back to an
    in-memory dictionary when request context is not active (e.g. during testing).
    """
    def __init__(self, expiry_seconds: int = 1800):
        self.expiry_seconds = expiry_seconds
        # Fallback context dictionary for testing outside Flask request context
        self._test_context = {}

    def _get_storage(self) -> dict:
        if has_request_context():
            if "chat_context" not in session:
                session["chat_context"] = {}
            return session["chat_context"]
        else:
            return self._test_context

    def _check_expiry(self, storage: dict):
        if "timestamp" in storage:
            elapsed = time.time() - storage["timestamp"]
            if elapsed > self.expiry_seconds:
                # Expired! Clear the context.
                storage.clear()

    def get_last_context(self) -> dict:
        storage = self._get_storage()
        self._check_expiry(storage)
        return storage

    def get_last_scheme(self) -> str:
        context = self.get_last_context()
        return context.get("last_scheme")

    def get_last_language(self) -> str:
        context = self.get_last_context()
        return context.get("language")

    def set_last_scheme(self, scheme_name: str, intent: str, attribute: str, confidence: float, matched_schemes=None, language=None):
        storage = self._get_storage()
        storage["last_scheme"] = scheme_name
        storage["last_intent"] = intent
        storage["last_attribute"] = attribute
        storage["confidence"] = confidence
        storage["matched_schemes"] = matched_schemes or [scheme_name]
        storage["is_comparison"] = len(storage["matched_schemes"]) > 1
        if language:
            storage["language"] = language
        storage["timestamp"] = time.time()
        if has_request_context():
            session.modified = True

    def set_last_language(self, language: str):
        storage = self._get_storage()
        storage["language"] = language
        storage["timestamp"] = time.time()
        if has_request_context():
            session.modified = True

    def clear_context(self):
        storage = self._get_storage()
        storage.clear()
        if has_request_context():
            session.modified = True

    def is_comparison_context(self) -> bool:
        context = self.get_last_context()
        return context.get("is_comparison", False)
