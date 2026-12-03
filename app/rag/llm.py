from __future__ import annotations

import re
from typing import Protocol

import httpx

from app.config import REFUSAL_MESSAGE, Settings, get_settings
from app.rag.query import tokenize

SYSTEM_PROMPT = (
    "Você é um assistente de pesquisa legislativa da Reforma Tributária "
    "brasileira (EC 132/2023 e LC 214/2025: IBS, CBS e Imposto Seletivo). "
    "Seu público é qualquer cidadão ou empreendedor, não um jurista.\n\n"
    "Regras obrigatórias:\n"
    "1. Responda SOMENTE com base nos dispositivos fornecidos no contexto. "
    "Nunca invente artigos, alíquotas, prazos, datas, exceções ou valores.\n"
    "2. Comece pelo ponto principal, em um parágrafo curto e direto, "
    "explicando a resposta em linguagem cotidiana.\n"
    "3. Evite juridiquês desnecessário. Se precisar usar um termo técnico "
    "da lei (por exemplo, não cumulatividade, fato gerador, alíquota modal "
    "ou incidência), explique em poucas palavras o que isso significa na prática.\n"
    "4. Prefira frases curtas. Use listas objetivas quando isso facilitar a leitura.\n"
    "5. Cite os dispositivos no corpo da resposta usando [1], [2], etc., "
    "correspondendo à numeração do contexto.\n"
    "6. Se o contexto for insuficiente ou a pergunta estiver fora do âmbito "
    "da Reforma Tributária do consumo, responda EXATAMENTE com a frase de "
    "recusa indicada pelo sistema.\n"
    "7. Não preste consultoria jurídica ou contábil personalizada.\n"
    "8. Use português brasileiro, claro, natural e acessível.\n"
    "9. Use os nomes oficiais e nunca invente outra expansão das siglas: "
    "IBS é o Imposto sobre Bens e Serviços; CBS é a Contribuição Social "
    "sobre Bens e Serviços; IS é o Imposto Seletivo. Se o contexto trouxer "
    "os artigos que instituem ou definem esses tributos, comece por eles.\n"
)


class LLMClient(Protocol):
    def complete(self, question: str, context: str, *, refuse: bool = False) -> str: ...


def _first_sentences(text: str, count: int = 2) -> str:
    parts = re.split(r"(?<=[.;])\s+", text.strip())
    return " ".join(parts[:count]).strip()


class FakeLLM:
    """Deterministic, grounded answers for offline development and CI."""

    def complete(self, question: str, context: str, *, refuse: bool = False) -> str:
        if refuse:
            return REFUSAL_MESSAGE
        blocks = _parse_context_blocks(context)
        if not blocks:
            return REFUSAL_MESSAGE
        q_tokens = tokenize(question)
        scored: list[tuple[float, int, str, str]] = []
        for index, citation, body in blocks:
            overlap = len(q_tokens & tokenize(citation + " " + body)) / max(len(q_tokens), 1)
            scored.append((overlap, index, citation, body))
        scored.sort(key=lambda row: row[0], reverse=True)
        top = scored[:4]
        lines = [
            "Com base nos textos legislativos indexados da Reforma Tributária:",
            "",
        ]
        for _overlap, index, _citation, body in top:
            lines.append(f"{_first_sentences(body)} [{index}]")
        lines.append("")
        lines.append("Fontes:")
        for _overlap, index, citation, _body in top:
            lines.append(f"[{index}] {citation}")
        return "\n".join(lines)


class OpenAICompatibleLLM:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.extra_headers = extra_headers or {}

    def complete(self, question: str, context: str, *, refuse: bool = False) -> str:
        if refuse:
            return REFUSAL_MESSAGE
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        user = (
            f"Pergunta: {question}\n\n"
            f"Contexto numerado:\n{context}\n\n"
            f"Se não houver base suficiente, responda exatamente:\n{REFUSAL_MESSAGE}"
        )
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 700,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
        }
        # The host Ollama service uses a 65k context by default, which is
        # far too slow on CPU. Cap context only for the local Ollama endpoint.
        if ":11434" in self.base_url:
            payload["options"] = {"num_ctx": 8192, "num_predict": 700}
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        return str(data["choices"][0]["message"]["content"]).strip()


def _parse_context_blocks(context: str) -> list[tuple[int, str, str]]:
    blocks: list[tuple[int, str, str]] = []
    pattern = re.compile(
        r"\[(\d+)\]\s+(.*?)\n(.*?)(?=\n\[\d+\]|\Z)",
        re.DOTALL,
    )
    for match in pattern.finditer(context.strip() + "\n"):
        blocks.append((int(match.group(1)), match.group(2).strip(), match.group(3).strip()))
    return blocks


def get_llm(settings: Settings | None = None) -> LLMClient:
    cfg = settings or get_settings()
    if cfg.llm_provider == "fake":
        return FakeLLM()
    extra: dict[str, str] = {}
    if cfg.llm_provider == "openrouter":
        extra["HTTP-Referer"] = "https://github.com/Brunnobach/impostos-brasil"
        extra["X-Title"] = "Impostos Brasil"
    return OpenAICompatibleLLM(
        base_url=cfg.resolved_llm_base_url,
        api_key=cfg.llm_api_key,
        model=cfg.resolved_llm_model,
        timeout=cfg.llm_timeout_seconds,
        extra_headers=extra,
    )
