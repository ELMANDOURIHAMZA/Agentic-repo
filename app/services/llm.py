import json
import logging
import time
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import get_settings

logger = logging.getLogger(__name__)
OutputModel = TypeVar("OutputModel", bound=BaseModel)
Transport = Callable[[str, dict[str, Any], float], Any]
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
SUPPORTED_PROVIDERS = ("groq", "gemini")


class ProviderConfig(BaseModel):
    name: str
    label: str
    api_key: str
    key_variable: str
    model: str | None
    model_variable: str
    base_url: str


def resolve_provider() -> ProviderConfig:
    """Fournisseur actif (LLM_PROVIDER) : Groq par défaut, Gemini en alternative.

    Les deux exposent la même API « chat/completions » compatible OpenAI avec sortie JSON :
    les agents, les prompts, les schémas et les contrôles restent identiques.
    """
    settings = get_settings()
    provider = settings.llm_provider.casefold().strip()
    if provider == "gemini":
        return ProviderConfig(
            name="gemini",
            label="Gemini",
            api_key=(settings.gemini_api_key or "").strip(),
            key_variable="GEMINI_API_KEY",
            model=settings.gemini_model,
            model_variable="GEMINI_MODEL",
            base_url=(settings.llm_base_url or GEMINI_BASE_URL).rstrip("/"),
        )
    if provider == "groq":
        return ProviderConfig(
            name="groq",
            label="Groq",
            api_key=(settings.llm_api_key or "").strip(),
            key_variable="GROQ_API_KEY",
            model=settings.llm_model,
            model_variable="LLM_MODEL",
            base_url=(settings.llm_base_url or GROQ_BASE_URL).rstrip("/"),
        )
    raise LLMError("Seuls les fournisseurs Groq et Gemini sont configurés pour ce projet.")


class LLMError(RuntimeError):
    """Erreur explicite d'appel ou de validation du fournisseur LLM (Groq ou Gemini)."""


class LLMTimeoutError(LLMError):
    """Délai de réponse du fournisseur dépassé, réessayable."""


MAX_RATE_LIMIT_WAITS = 6


class LLMTransientError(LLMError):
    """Échec ponctuel réessayable : JSON refusé (400 json_validate_failed) ou erreur 5xx."""


class LLMRateLimitError(LLMError):
    """Limitation temporaire du fournisseur (HTTP 429), réessayable."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMClient:
    """Client HTTP (Groq ou Gemini) pour générer et valider des sorties JSON structurées."""

    def __init__(
        self,
        transport: Transport | None = None,
        http_post: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._transport = transport
        self._http_post = http_post
        self._sleep = sleep

    def generate_structured(
        self,
        prompt: str,
        input_data: Any,
        schema: type[OutputModel],
    ) -> OutputModel:
        settings = get_settings()
        provider = resolve_provider()
        if not provider.api_key:
            raise LLMError(f"Clé API {provider.label} absente ({provider.key_variable}).")
        if not provider.model:
            raise LLMError(
                f"Identifiant du modèle {provider.label} absent ({provider.model_variable})."
            )

        request = {
            "prompt": prompt,
            "input": input_data,
            "schema": schema.model_json_schema(),
        }
        last_error: str | None = None
        max_attempts = settings.llm_max_retries + 1
        # Les 429 (quota de jetons par minute) ont leur propre budget : attendre la fenêtre
        # indiquée par le fournisseur ne consomme pas les tentatives des sorties invalides.
        rate_limit_waits = 0
        attempt = 0
        while attempt < max_attempts:
            try:
                payload = self._generate(request, last_error)
                raw = payload
                if isinstance(payload, dict) and "choices" in payload:
                    raw = payload["choices"][0]["message"]["content"]
                parsed = json.loads(raw) if isinstance(raw, str) else raw
                return schema.model_validate(parsed)
            except (json.JSONDecodeError, TypeError, ValidationError, KeyError, IndexError) as exc:
                last_error = str(exc)
                logger.warning(
                    f"Sortie {provider.label} non conforme au schéma %s (tentative %d/%d).",
                    schema.__name__,
                    attempt + 1,
                    max_attempts,
                )
                if attempt + 1 == max_attempts:
                    raise LLMError(
                        f"Sortie {provider.label} invalide après {max_attempts} tentative(s)."
                    ) from exc
            except LLMRateLimitError as exc:
                rate_limit_waits += 1
                logger.warning(
                    "Limite de débit %s (attente %d/%d).",
                    provider.label,
                    rate_limit_waits,
                    MAX_RATE_LIMIT_WAITS,
                )
                if rate_limit_waits > MAX_RATE_LIMIT_WAITS:
                    raise LLMError(
                        f"Limite {provider.label} atteinte après {MAX_RATE_LIMIT_WAITS} attente(s)."
                    ) from exc
                delay = exc.retry_after
                if delay is None:
                    delay = settings.llm_retry_backoff_seconds * (2 ** (rate_limit_waits - 1))
                self._sleep(min(delay, 60.0))
                continue
            except LLMTransientError as exc:
                last_error = str(exc)
                logger.warning(
                    "%s : %s (tentative %d/%d).", provider.label, exc, attempt + 1, max_attempts
                )
                if attempt + 1 == max_attempts:
                    raise LLMError(
                        f"Échec {provider.label} après {max_attempts} tentative(s) : {exc}"
                    ) from exc
                self._sleep(min(settings.llm_retry_backoff_seconds * (2**attempt), 60.0))
            except (LLMTimeoutError, TimeoutError) as exc:
                logger.warning(
                    "Délai %s dépassé (tentative %d/%d).", provider.label, attempt + 1, max_attempts
                )
                if attempt + 1 == max_attempts:
                    raise LLMError(
                        f"Délai {provider.label} dépassé après {max_attempts} tentative(s)."
                    ) from exc
                self._sleep(min(settings.llm_retry_backoff_seconds * (2**attempt), 60.0))
            except LLMError:
                raise
            except Exception as exc:
                if _is_timeout(exc):
                    logger.warning(
                        "Délai %s dépassé (tentative %d/%d).",
                        provider.label,
                        attempt + 1,
                        max_attempts,
                    )
                    if attempt + 1 == max_attempts:
                        raise LLMError(
                            f"Délai {provider.label} dépassé après {max_attempts} tentative(s)."
                        ) from exc
                    self._sleep(min(settings.llm_retry_backoff_seconds * (2**attempt), 60.0))
                else:
                    logger.warning("Erreur d'appel %s : %s", provider.label, type(exc).__name__)
                    raise LLMError(
                        f"Erreur lors de l'appel au fournisseur {provider.label}."
                    ) from exc
            attempt += 1
        raise LLMError(f"{provider.label} n'a produit aucune sortie.")

    def _generate(self, request: dict[str, Any], previous_error: str | None) -> Any:
        if self._transport is not None:
            return self._transport(
                resolve_provider().name,
                {**request, "previous_validation_error": previous_error},
                get_settings().llm_timeout_seconds,
            )
        return self._generate_over_http({**request, "previous_validation_error": previous_error})

    def _generate_over_http(self, request: dict[str, Any]) -> str:
        """Appel « chat/completions » compatible OpenAI (Groq ou Gemini), sortie JSON."""
        import httpx

        settings = get_settings()
        provider = resolve_provider()
        post = self._http_post or httpx.post
        try:
            response = post(
                f"{provider.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {provider.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": provider.model,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {
                            "role": "user",
                            "content": json.dumps(request, ensure_ascii=False),
                        }
                    ],
                },
                timeout=settings.llm_timeout_seconds,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Délai de réponse {provider.label} dépassé.") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429:
                retry_after: float | None = None
                raw_retry_after = exc.response.headers.get("retry-after")
                if raw_retry_after:
                    try:
                        retry_after = max(0.0, float(raw_retry_after))
                    except ValueError:
                        retry_after = None
                raise LLMRateLimitError(f"Limite de débit {provider.label}.", retry_after) from exc
            status = exc.response.status_code
            if status == 400 and "json_validate_failed" in _error_code(exc.response):
                raise LLMTransientError(
                    f"JSON généré refusé par {provider.label} (json_validate_failed)"
                ) from exc
            if status >= 500:
                raise LLMTransientError(f"Erreur serveur {provider.label} (HTTP {status})") from exc
            raise LLMError(f"Erreur HTTP du fournisseur {provider.label} (HTTP {status}).") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Erreur HTTP du fournisseur {provider.label}.") from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError(f"Réponse inattendue du fournisseur {provider.label}.") from exc


def _error_code(response: Any) -> str:
    """Code d'erreur du fournisseur (jamais le contenu de la requête ni la clé)."""
    try:
        error = response.json().get("error", {})
    except Exception:  # noqa: BLE001 - corps non JSON
        return ""
    return str(error.get("code") or "") if isinstance(error, dict) else ""


def _is_timeout(exc: BaseException) -> bool:
    """Timeout réseau quel que soit le transport (httpx ou transport simulé)."""
    try:
        import httpx
    except ImportError:  # pragma: no cover
        return False
    return isinstance(exc, httpx.TimeoutException)
