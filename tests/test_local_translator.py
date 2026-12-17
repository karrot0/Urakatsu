"""The local translator's chat template environment."""

from __future__ import annotations

from datetime import datetime

import jinja2
import pytest

from urakatsu.providers.translation.local import LocalTranslator

MESSAGES = [{"role": "system", "content": "Translate."}, {"role": "user", "content": "こんにちは"}]

# The head of tokenizer.chat_template from TheDrummer_Cydonia-24B-v4.3-GGUF.
MISTRAL_TEMPLATE = """{%- set today = strftime_now("%Y-%m-%d") %}
{%- set default_system_message = "The current date is " + today + "." %}
{{- bos_token }}
{%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content'] %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set system_message = default_system_message %}
    {%- set loop_messages = messages %}
{%- endif %}
{{- '[SYSTEM_PROMPT]' + system_message + '[/SYSTEM_PROMPT]' }}
{%- for message in loop_messages %}
    {{- '[INST]' + message['content'] + '[/INST]' }}
{%- endfor %}"""


def render(template: str, messages: list[dict] = MESSAGES) -> str:
    translator = LocalTranslator()
    translator._template = template
    translator._bos = "<s>"
    translator._eos = "</s>"
    return translator._render(messages, enable_thinking=False)


def test_loop_controls_work_when_nothing_else_imported_the_extension(monkeypatch):
    # ``import jinja2`` alone does not set ``jinja2.ext``; another import used to hide this.
    monkeypatch.delattr(jinja2, "ext", raising=False)
    template = "{% for m in messages %}{% if loop.first %}{% continue %}{% endif %}{{ m.content }}{% break %}{% endfor %}"
    assert render(template) == "こんにちは"


def test_mistral_template_renders():
    assert render(MISTRAL_TEMPLATE) == "<s>[SYSTEM_PROMPT]Translate.[/SYSTEM_PROMPT][INST]こんにちは[/INST]"


def test_strftime_now_is_the_current_local_time():
    today = render(MISTRAL_TEMPLATE, [{"role": "user", "content": "hi"}])
    assert f"The current date is {datetime.now():%Y-%m-%d}." in today


def test_raise_exception_reaches_the_caller():
    with pytest.raises(ValueError, match="no tools"):
        render("{{ raise_exception('no tools') }}")


def test_knowledge_is_dropped_until_the_prompt_fits_the_window():
    from PIL import Image

    from urakatsu.providers.translation import local
    from urakatsu.providers.translation.backend import TranslationContext, TranslationRequest, TranslationTerm

    class Server:
        """Counts a character as a token; the room is set so only part of the context fits."""

        def strip_bos(self, text: str) -> str:
            return text

        def count_tokens(self, text: str) -> int:
            return len(text)

    translator = LocalTranslator()
    translator._template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    translator._server = Server()
    lines = [TranslationContext(source=f"line {i}", translation=f"Line {i}") for i in range(200)]
    request = TranslationRequest(
        segments=["こんにちは"],
        target_language="en-US",
        context=list(lines),
        glossary=[TranslationTerm(source="アリス", translation="Alice", note="A knight.")],
        image=Image.new("RGB", (4, 4)),
    )
    room = local.N_CTX - 1000 - local.FIT_MARGIN - local.IMAGE_RESERVE
    system, payload = translator._fit(request, enable_thinking=False, max_tokens=1000)
    assert len(system) + len(payload) <= room
    # The oldest lines go first; the newest context and the glossary stay.
    assert 0 < len(request.context) < len(lines) and request.context[-1] == lines[-1]
    assert request.glossary[0].note == "A knight."


# -- built-in catalog, target_lang, blank retry ------------------------------------------------


def test_builtin_descriptors_resolve():
    from urakatsu.providers.translation.local import descriptor_for, sampling_options, weight_sources
    from urakatsu.core.config import GenerationConfig

    qwen = descriptor_for("qwen4-35b-a3b-uncensored")
    assert qwen.reasoning and qwen.repository == "HauhauCS/Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced"
    assert qwen.revision == "0750406588815b19857082c9c05c7ba4ba05ce21"
    assert [q.id for q in qwen.quantizations][:2] == ["Q4_K_P", "IQ2_M"] and len(qwen.quantizations) == 10
    files = [s.filename for s in weight_sources("qwen4-35b-a3b-uncensored", None)]
    assert files == [
        "Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf",
        "mmproj-Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-f16.gguf",
    ]
    options = sampling_options(qwen, GenerationConfig())
    assert (options.temperature, options.top_k, options.top_p, options.repeat_penalty) == (0.2, 20, 0.8, 1.0)

    for size in ("0.8b", "2b", "8b", "31b"):
        plamo = descriptor_for(f"plamo-3-translate-{size}")
        assert plamo.projector is None and not plamo.reasoning
        assert plamo.repository == f"pfnet/plamo-3-translate-{size}-GGUF"
        assert plamo.quantization(None).filename == f"plamo-3-translate-{size}-Q4_K_M.gguf"
        sampling = sampling_options(plamo, GenerationConfig())
        assert (sampling.temperature, sampling.top_k, sampling.top_p, sampling.repeat_penalty) == (0.0, None, None, 1.0)


def test_general_models_have_no_repeat_penalty_unless_configured():
    from urakatsu.core.config import GenerationConfig
    from urakatsu.providers.translation.local import descriptor_for, sampling_options

    gemma = descriptor_for("gemma4-12b-it")
    assert sampling_options(gemma, GenerationConfig()).repeat_penalty == 1.0
    assert sampling_options(gemma, GenerationConfig(repeat_penalty=1.3)).repeat_penalty == 1.3


def test_target_lang_tags():
    from urakatsu.providers.translation.language import Language

    assert [Language.parse(t).template_tag for t in ("ja", "en", "zh-Hans", "zh-Hant", "pt-BR", "pt")] == [
        "ja", "en", "zh-hans", "zh-hant", "pt", "pt",
    ]


def test_target_lang_reaches_the_template():
    template = "{{ target_lang }}|{% if target_lang is defined %}set{% else %}unset{% endif %}"
    translator = LocalTranslator()
    translator._template = template
    assert translator._render(MESSAGES, False, "zh-hans") == "zh-hans|set"
    assert translator._render(MESSAGES, False) == "|unset"


def test_target_lang_is_rendered_from_the_request_language():
    from urakatsu.providers.translation.backend import TranslationRequest

    class Server:
        def strip_bos(self, text):
            return text

        def count_tokens(self, text):
            return len(text)

    translator = LocalTranslator()
    translator._template = "{{ target_lang }}"
    translator._server = Server()
    captured = []
    translator._render = lambda messages, thinking, target=None: captured.append(target) or ""
    translator._fit(TranslationRequest(segments=["a"], target_language="zh-TW"), False, 1000)
    assert captured == ["zh-hant"]


def test_a_page_answered_with_a_blank_text_is_asked_again(monkeypatch):
    import asyncio

    from urakatsu.core.config import GenerationConfig
    from urakatsu.providers.translation import local
    from urakatsu.providers.translation.backend import TranslationRequest

    calls = []
    answers = [["Your umbrella?", ""], ["Your umbrella?", "I found it."]]

    async def fake(self, request, generation):
        calls.append(generation.temperature)
        return answers[len(calls) - 1]

    monkeypatch.setattr(local.LocalTranslator, "_translate", fake)
    translator = LocalTranslator({"translation": {"model": {"model": "gemma4-12b-it"}}})
    request = TranslationRequest(segments=["君の傘を", "見つけたんだ"], target_language="en-US")
    result = asyncio.run(translator.translate(request))
    assert result == ["Your umbrella?", "I found it."]
    assert calls == [None, 0.4]  # greedy-ish local models are asked again warmer


def test_a_blank_page_is_asked_only_once(monkeypatch):
    import asyncio

    from urakatsu.providers.translation import local
    from urakatsu.providers.translation.backend import TranslationRequest

    calls = []

    async def fake(self, request, generation):
        calls.append(1)
        return ["ok", ""]

    monkeypatch.setattr(local.LocalTranslator, "_translate", fake)
    translator = LocalTranslator({"translation": {"model": {"model": "gemma4-12b-it"}}})
    request = TranslationRequest(segments=["a", "b"], target_language="en-US")
    assert asyncio.run(translator.translate(request)) == ["ok", ""]
    assert len(calls) == 2


def test_blank_source_with_blank_translation_is_not_retried(monkeypatch):
    import asyncio

    from urakatsu.providers.translation import local
    from urakatsu.providers.translation.backend import TranslationRequest

    calls = []

    async def fake(self, request, generation):
        calls.append(1)
        return ["ok", ""]

    monkeypatch.setattr(local.LocalTranslator, "_translate", fake)
    translator = LocalTranslator({"translation": {"model": {"model": "gemma4-12b-it"}}})
    asyncio.run(translator.translate(TranslationRequest(segments=["a", " "], target_language="en-US")))
    assert len(calls) == 1
