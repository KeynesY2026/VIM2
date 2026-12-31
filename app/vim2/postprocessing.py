from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from vim2.hallucination import RepetitionHallucinationSuppressor
from vim2.transcript import format_mixed_language_spacing


class TextPostProcessor(Protocol):
    def process(self, text: str) -> str: ...


class TextPostProcessingPipeline:
    def __init__(self, processors: Iterable[TextPostProcessor] = ()) -> None:
        self._processors = tuple(processors)

    def process(self, text: str, *, reference_text: str = "") -> str:
        for processor in self._processors:
            with_ref = getattr(processor, "process_with_reference", None)
            if reference_text and callable(with_ref):
                text = with_ref(text, reference_text=reference_text)
            else:
                text = processor.process(text)
        return format_mixed_language_spacing(text)


def create_text_postprocessor(
    *,
    normalize_numbers: bool,
    polisher: TextPostProcessor | None = None,
    suppress_hallucinations: bool = True,
) -> TextPostProcessingPipeline:
    processors: list[TextPostProcessor] = []
    if suppress_hallucinations:
        processors.append(RepetitionHallucinationSuppressor())
    if polisher is not None:
        processors.append(polisher)
    if normalize_numbers:
        from vim2.number_normalizer import NumberNormalizer

        processors.append(NumberNormalizer())
    return TextPostProcessingPipeline(processors)
