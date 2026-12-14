"""Limite globale de taille des requêtes (protection contre les envois volumineux).

La limite par fichier (``MAX_UPLOAD_MB``) n'est vérifiée qu'après l'analyse multipart par
Starlette, qui écrit déjà le corps dans des fichiers temporaires. Ce middleware ASGI refuse
plus tôt toute requête dont le corps dépasse le maximum utile : trois justificatifs (CV,
diplôme, CIN) à la taille maximale, plus une marge pour les champs du formulaire. Le
contrôle porte sur l'en-tête ``Content-Length`` et sur le volume réellement reçu (corps
envoyé en morceaux sans longueur déclarée).
"""

from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from app.config import get_settings

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

FORM_MARGIN_BYTES = 1024 * 1024
DOCUMENTS_PER_APPLICATION = 3


def max_request_bytes() -> int:
    per_file = get_settings().max_upload_mb * 1024 * 1024
    return DOCUMENTS_PER_APPLICATION * per_file + FORM_MARGIN_BYTES


class _TooLarge(Exception):
    pass


async def _reject(send: Send) -> None:
    body = "Requête trop volumineuse.".encode()
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"text/plain; charset=utf-8"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class RequestSizeLimitMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = max_request_bytes()
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    declared = limit + 1
                if declared > limit:
                    await _reject(send)
                    return
        received = 0
        exceeded = False
        replaced = False

        async def limited_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    exceeded = True
                    raise _TooLarge
            return message

        async def guarded_send(message: Message) -> None:
            # FastAPI convertit l'erreur de lecture en 400 : on la remplace par un 413 explicite.
            nonlocal replaced
            if exceeded:
                if not replaced and message["type"] == "http.response.start":
                    replaced = True
                    await _reject(send)
                return
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except _TooLarge:
            if not replaced:
                await _reject(send)
