"""Local GGUF translation model catalog.

Ported from the commit-pinned upstream catalog: the ids, quantizations (Hugging Face
filenames), generation defaults, pinned revisions, vision projectors and supported target
languages are copied from it. New upstream entries (Qwen 4 35B A3B Uncensored, PLaMo 3
Translate) are added by hand with the same fields.
"""

from __future__ import annotations

from dataclasses import dataclass

from urakatsu.providers.translation.language import Language

DEFAULT_MODEL = "gemma4-12b-it"
DEFAULT_QUANTIZATION = "Q4_K_XL"


@dataclass(frozen=True)
class QuantizationDefinition:
    id: str
    name: str
    filename: str


@dataclass(frozen=True)
class ModelGeneration:
    """``ModelGeneration``: per-model sampling defaults; ``None`` means unset."""

    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    max_tokens: int | None = None
    repeat_penalty: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None


@dataclass(frozen=True)
class LocalModelDescriptor:
    id: str
    name: str
    reasoning: bool
    quantizations: tuple[QuantizationDefinition, ...]
    generation: ModelGeneration
    repository: str
    revision: str
    projector: str | None
    # None means every language.
    target_languages: frozenset[Language] | None

    def supports_language(self, language: Language) -> bool:
        return self.target_languages is None or language in self.target_languages

    def quantization(self, quantization_id: str | None) -> QuantizationDefinition:
        """``LocalModelDescriptor::filename``: the named quantization, else the first one."""
        wanted = quantization_id or (self.quantizations[0].id if self.quantizations else None)
        if wanted is None:
            raise ValueError(f"local model '{self.id}' has no quantizations")
        for definition in self.quantizations:
            if definition.id == wanted:
                return definition
        raise ValueError(f"unknown quantization '{wanted}' for '{self.id}'")

# Greedy decoding: temperature 0, no other sampler, no repeat penalty (translation-only models).
GREEDY = ModelGeneration(temperature=0.0)

# The default and a few curated models are built in (Gemma 4 12B, Qwen 4 35B A3B Uncensored and
# PLaMo 3 Translate, as in Koharu). Every other local model comes from the Models page
# (Hugging Face catalog).
MODELS: tuple[LocalModelDescriptor, ...] = (
    LocalModelDescriptor(
        id='gemma4-12b-it',
        name='Gemma 4 12B Instruct',
        reasoning=True,
        quantizations=(
            QuantizationDefinition('Q4_K_XL', 'Q4_K XL', 'gemma-4-12B-it-qat-UD-Q4_K_XL.gguf'),
        ),
        generation=ModelGeneration(temperature=0.2, top_k=64, top_p=0.9, min_p=0.05, max_tokens=1000, repeat_penalty=None, frequency_penalty=None, presence_penalty=None),
        repository='unsloth/gemma-4-12B-it-qat-GGUF',
        revision='980b060c40a8539ac159e0501a3e0f66a6365af3',
        projector='mmproj-F16.gguf',
        target_languages=None,
    ),
    LocalModelDescriptor(
        id='qwen4-35b-a3b-uncensored',
        name='Qwen 4 35B A3B Uncensored',
        reasoning=True,
        quantizations=(
            QuantizationDefinition('Q4_K_P', 'Q4_K P', 'Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf'),
            QuantizationDefinition('IQ2_M', 'IQ2 M', 'Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-IQ2_M.gguf'),
            QuantizationDefinition('IQ3_M', 'IQ3 M', 'Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-IQ3_M.gguf'),
            QuantizationDefinition('IQ3_XS', 'IQ3 XS', 'Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-IQ3_XS.gguf'),
            QuantizationDefinition('IQ4_XS', 'IQ4 XS', 'Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-IQ4_XS.gguf'),
            QuantizationDefinition('Q2_K_P', 'Q2_K P', 'Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q2_K_P.gguf'),
            QuantizationDefinition('Q3_K_P', 'Q3_K P', 'Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q3_K_P.gguf'),
            QuantizationDefinition('Q5_K_P', 'Q5_K P', 'Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q5_K_P.gguf'),
            QuantizationDefinition('Q6_K_P', 'Q6_K P', 'Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q6_K_P.gguf'),
            QuantizationDefinition('Q8_K_P', 'Q8_K P', 'Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q8_K_P.gguf'),
        ),
        generation=ModelGeneration(temperature=0.2, top_k=20, top_p=0.8, min_p=0.05, max_tokens=1000, repeat_penalty=None, frequency_penalty=None, presence_penalty=None),
        repository='HauhauCS/Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced',
        revision='0750406588815b19857082c9c05c7ba4ba05ce21',
        projector='mmproj-Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-f16.gguf',
        target_languages=None,
    ),
    LocalModelDescriptor(
        id='plamo-3-translate-0.8b',
        name='PLaMo 3 Translate 0.8B',
        reasoning=False,
        quantizations=(
            QuantizationDefinition('Q4_K_M', 'Q4_K_M', 'plamo-3-translate-0.8b-Q4_K_M.gguf'),
            QuantizationDefinition('Q2_K', 'Q2_K', 'plamo-3-translate-0.8b-Q2_K.gguf'),
            QuantizationDefinition('Q3_K_M', 'Q3_K_M', 'plamo-3-translate-0.8b-Q3_K_M.gguf'),
            QuantizationDefinition('Q4_0', 'Q4_0', 'plamo-3-translate-0.8b-Q4_0.gguf'),
        ),
        generation=GREEDY,
        repository='pfnet/plamo-3-translate-0.8b-GGUF',
        revision='7de4409f84a9d70e3a5e87b81e84883d49f77b58',
        projector=None,
        target_languages=None,
    ),
    LocalModelDescriptor(
        id='plamo-3-translate-2b',
        name='PLaMo 3 Translate 2B',
        reasoning=False,
        quantizations=(
            QuantizationDefinition('Q4_K_M', 'Q4_K_M', 'plamo-3-translate-2b-Q4_K_M.gguf'),
            QuantizationDefinition('Q2_K', 'Q2_K', 'plamo-3-translate-2b-Q2_K.gguf'),
            QuantizationDefinition('Q3_K_M', 'Q3_K_M', 'plamo-3-translate-2b-Q3_K_M.gguf'),
            QuantizationDefinition('Q4_0', 'Q4_0', 'plamo-3-translate-2b-Q4_0.gguf'),
        ),
        generation=GREEDY,
        repository='pfnet/plamo-3-translate-2b-GGUF',
        revision='caf0267797e8a4ae418e7d8c480746be2ea6040c',
        projector=None,
        target_languages=None,
    ),
    LocalModelDescriptor(
        id='plamo-3-translate-8b',
        name='PLaMo 3 Translate 8B',
        reasoning=False,
        quantizations=(
            QuantizationDefinition('Q4_K_M', 'Q4_K_M', 'plamo-3-translate-8b-Q4_K_M.gguf'),
            QuantizationDefinition('Q2_K', 'Q2_K', 'plamo-3-translate-8b-Q2_K.gguf'),
            QuantizationDefinition('Q3_K_M', 'Q3_K_M', 'plamo-3-translate-8b-Q3_K_M.gguf'),
        ),
        generation=GREEDY,
        repository='pfnet/plamo-3-translate-8b-GGUF',
        revision='724c63780fbdbd821c86d7b3378a630b10176246',
        projector=None,
        target_languages=None,
    ),
    LocalModelDescriptor(
        id='plamo-3-translate-31b',
        name='PLaMo 3 Translate 31B',
        reasoning=False,
        quantizations=(
            QuantizationDefinition('Q4_K_M', 'Q4_K_M', 'plamo-3-translate-31b-Q4_K_M.gguf'),
            QuantizationDefinition('Q2_K', 'Q2_K', 'plamo-3-translate-31b-Q2_K.gguf'),
            QuantizationDefinition('Q3_K_M', 'Q3_K_M', 'plamo-3-translate-31b-Q3_K_M.gguf'),
        ),
        generation=GREEDY,
        repository='pfnet/plamo-3-translate-31b-GGUF',
        revision='7d170d025221a9301f2eec5e38cb3d2361814339',
        projector=None,
        target_languages=None,
    ),
)
