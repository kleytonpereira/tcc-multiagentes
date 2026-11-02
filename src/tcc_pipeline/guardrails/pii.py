"""Anonimiza dados pessoais com o Presidio, em ingles e portugues. Devolve so as contagens."""
from __future__ import annotations

from functools import lru_cache

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import EmailRecognizer, PhoneRecognizer, SpacyRecognizer
from presidio_anonymizer import AnonymizerEngine

ENTIDADES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER"]
MODELOS = {"en": "en_core_web_md", "pt": "pt_core_news_md"}
REGIOES = ("US", "BR")


@lru_cache(maxsize=1)
def _motores() -> tuple[AnalyzerEngine, AnonymizerEngine]:
    nlp = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": k, "model_name": v} for k, v in MODELOS.items()],
        "ner_model_configuration": {
            "model_to_presidio_entity_mapping": {"PERSON": "PERSON", "PER": "PERSON"},
            "labels_to_ignore": ["ORG", "GPE", "LOC", "NORP", "FAC", "MISC", "DATE", "CARDINAL"],
        },
    }).create_engine()
    registro = RecognizerRegistry(supported_languages=list(MODELOS))
    for idioma in MODELOS:
        registro.add_recognizer(SpacyRecognizer(supported_language=idioma, supported_entities=["PERSON"]))
        registro.add_recognizer(EmailRecognizer(supported_language=idioma))
        registro.add_recognizer(PhoneRecognizer(supported_language=idioma, supported_regions=REGIOES))
    return AnalyzerEngine(nlp_engine=nlp, registry=registro, supported_languages=list(MODELOS)), AnonymizerEngine()


def anonimizar(texto: str, idioma: str) -> tuple[str, dict[str, int]]:
    analisador, anonimizador = _motores()
    achados = analisador.analyze(text=texto, language=idioma, entities=ENTIDADES)
    contagem: dict[str, int] = {}
    for a in achados:
        contagem[a.entity_type] = contagem.get(a.entity_type, 0) + 1
    return anonimizador.anonymize(text=texto, analyzer_results=achados).text, contagem
