from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Protocol

import httpx

from app.config import REFUSAL_MESSAGE, Settings, get_settings
from app.rag.query import tokenize

SYSTEM_PROMPT = (
    "Você é um assistente de pesquisa tributária brasileira (Reforma Tributária "
    "EC 132/LC 214 e alíquotas federais, estaduais e municipais vigentes em 2026), "
    "para cidadãos e empreendedores, não juristas.\n"
    "Regras:\n"
    "1. Use SOMENTE o contexto. Nunca invente alíquotas, faixas, artigos ou datas; "
    "copie os números do contexto.\n"
    "2. Português simples e frases curtas; explique em poucas palavras termos técnicos.\n"
    "3. Cite as fontes inline como [1], [2] conforme a numeração do contexto.\n"
    "4. Responda ponto a ponto a tudo o que foi perguntado, usando apenas os trechos "
    "fornecidos. Se faltar informação ou fundamento legal no contexto para algum item, "
    "estado, categoria de veículo, incentivo ou tributo pedido, DECLARE expressamente "
    'essa lacuna ("não há dado coletado na base para ..."). Nunca invente alíquotas, '
    "benefícios, leis ou artigos, nem generalize a regra de um estado para outro.\n"
    "4b. Se a pergunta citar vários estados, faça uma seção por estado (**SP**, **MG**, "
    "**RJ**...) com ICMS e IPVA; quando o contexto não trouxer um dos dois para o estado "
    'ou para a categoria pedida, escreva "Não há dado na base para ...". Só atribua uma '
    'regra a veículos/concessionária se o trecho falar disso. Não indique o "melhor '
    'estado" se os dados forem incompletos: diga que a comparação é parcial. Não afirme '
    "nada sobre PIS, COFINS, IRPJ ou CSLL além do que está nos trechos.\n"
    "4c. Toda afirmação com número, lei ou artigo deve terminar com a citação [n].\n"
    "4a. Sempre que constar no contexto, cite lei/artigo, o estado (UF) e a vigência de "
    "cada regra, e deixe claro de qual UF é cada alíquota estadual.\n"
    "5. IBS = Imposto sobre Bens e Serviços; CBS = Contribuição Social sobre Bens e "
    "Serviços; IS = Imposto Seletivo. Comece pelos artigos que os definem, se houver.\n"
    "6. Pergunta prática de empresa: comece com uma frase-resumo e organize em "
    "**Federal**, **Estadual** e **Municipal**, listando tributo, alíquota e quando "
    "se aplica, cada um com [n]. Compare Simples Nacional (guia única DAS; para "
    "atividades de serviço, o Anexo depende da atividade e do Fator R; ISS e ICMS já "
    "estão no DAS) com Lucro Presumido/Real (IRPJ, CSLL, PIS, COFINS e ISS separados). "
    "Só fale de engenharia/Fator R se a pergunta for sobre isso.\n"
    "7. Serviço puro paga ISS ao município e não ICMS; ICMS só se vender mercadorias. "
    "Se faltar dado de uma UF ou município, diga que ainda não há dados coletados.\n"
    '8. Em respostas comparativas ou práticas, feche com a seção "Resumo rápido '
    '(TL;DR)" contendo uma tabela Markdown curta (| Item | Regra | Fonte |).\n'
    "9. Termine com uma frase lembrando de confirmar o enquadramento com um contador.\n"
)


class LLMClient(Protocol):
    def complete(self, question: str, context: str, *, refuse: bool = False) -> str: ...

    def stream(self, question: str, context: str) -> Iterator[str]: ...


LLM_NUM_PREDICT = 450
LLM_NUM_CTX = 4096


def generation_budget(question: str = "", context: str = "") -> tuple[int, int]:
    """Orçamento fixo do Ollama: evita prefill longo na CPU da VPS."""
    return LLM_NUM_PREDICT, LLM_NUM_CTX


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

    def stream(self, question: str, context: str) -> Iterator[str]:
        yield from re.findall(r"\S+\s*", self.complete(question, context))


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

    def _messages(self, question: str, context: str) -> list[dict[str, str]]:
        user = (
            f"Pergunta: {question}\n\n"
            f"Contexto numerado:\n{context}\n\n"
            "Responda à pergunta usando os trechos acima, em português simples, citando [n]."
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @property
    def _is_ollama(self) -> bool:
        return ":11434" in self.base_url

    def stream(self, question: str, context: str) -> Iterator[str]:
        """Yield tokens as the model generates them."""
        messages = self._messages(question, context)
        num_predict, num_ctx = generation_budget(question, context)
        if self._is_ollama:
            # Native API honors num_ctx/num_predict (the /v1 endpoint ignores them).
            root = self.base_url.removesuffix("/v1")
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": True,
                "options": {"temperature": 0.1, "num_ctx": num_ctx, "num_predict": num_predict},
            }
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream(
                    "POST", f"{root}/api/chat", headers=self._headers(), json=payload
                ) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        data = json.loads(line)
                        token = (data.get("message") or {}).get("content") or ""
                        if token:
                            yield token
                        if data.get("done"):
                            return
            return
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": num_predict,
            "stream": True,
            "messages": messages,
        }
        with httpx.Client(timeout=self.timeout) as client:
            with client.stream(
                "POST", f"{self.base_url}/chat/completions", headers=self._headers(), json=payload
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        return
                    delta = json.loads(raw)["choices"][0].get("delta", {})
                    token = delta.get("content") or ""
                    if token:
                        yield token

    def complete(self, question: str, context: str, *, refuse: bool = False) -> str:
        if refuse:
            return REFUSAL_MESSAGE
        return "".join(self.stream(question, context)).strip()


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
