"""High-level HARA predictor."""

from __future__ import annotations

from typing import Any

from .constants import ASIL_FIELD, OUTPUT_FIELDS, RISK_FIELDS
from .empirical import EmpiricalRiskModel
from .index import TrainingIndex
from .kb import KnowledgeRetriever
from .llm import LLMClient
from .rules import build_asil_lookup, normalize_output
from .templates import hazardous_event, public_reasoning


class HaraPredictor:
    def __init__(
        self,
        train_records: list[dict[str, Any]],
        *,
        knn_k: int = 41,
        llm_client: LLMClient | None = None,
        llm_low_confidence_threshold: float = 0.78,
        llm_every_record: bool = True,
        llm_update_labels: bool = False,
        require_llm_success: bool = False,
        knowledge_retriever: KnowledgeRetriever | None = None,
    ):
        self.train_records = train_records
        self.index = TrainingIndex(train_records, knn_k=knn_k)
        self.risk_model = EmpiricalRiskModel(train_records)
        self.asil_lookup = build_asil_lookup(train_records)
        self.llm_client = llm_client
        self.llm_low_confidence_threshold = llm_low_confidence_threshold
        self.llm_every_record = llm_every_record
        self.llm_update_labels = llm_update_labels
        self.require_llm_success = require_llm_success
        self.knowledge_retriever = knowledge_retriever

    def predict_one(self, record: dict[str, Any]) -> dict[str, Any]:
        inp = record["input"]
        vote = self.index.vote(record)
        risk = self.risk_model.predict(inp)
        output = {field: "" for field in OUTPUT_FIELDS}
        output.update(risk.values)
        subtype = self.index.road_subtype(inp, vote.neighbors)
        output["hazardous event"] = hazardous_event(inp, subtype)
        output = normalize_output(
            inp,
            output,
            asil_lookup=self.asil_lookup,
            ftti_fallback=self.index.ftti_fallback(record),
        )

        if self._should_use_llm(risk.confidence):
            knowledge = self.knowledge_retriever.retrieve(inp, record_id=str(record.get("id", ""))) if self.knowledge_retriever else []
            if self.llm_update_labels:
                llm_result = self.llm_client.adjudicate(  # type: ignore[union-attr]
                    inp=inp,
                    candidates=risk.candidates,
                    current=output,
                    knowledge=knowledge,
                )
            else:
                llm_result = self.llm_client.reason(  # type: ignore[union-attr]
                    inp=inp,
                    current=output,
                    knowledge=knowledge,
                )
            if llm_result:
                if self.llm_update_labels:
                    for field in RISK_FIELDS:
                        if field in llm_result:
                            output[field] = str(llm_result[field])
                llm_reasoning = llm_result.get("reasoning_process")
            else:
                if self.require_llm_success:
                    raise RuntimeError(f"LLM adjudication failed for record {record.get('id')}")
                llm_reasoning = None
        else:
            if self.require_llm_success:
                raise RuntimeError(f"LLM is required but unavailable for record {record.get('id')}")
            llm_reasoning = None

        output = normalize_output(
            inp,
            output,
            asil_lookup=self.asil_lookup,
            ftti_fallback=self.index.ftti_fallback(record),
        )
        reasoning = llm_reasoning or public_reasoning(
            inp,
            output,
            vote_source=vote.source if vote.source == "exact" else risk.source,
            confidence=risk.confidence,
        )

        return {
            "id": record["id"],
            "input": inp,
            "reasoning_process": reasoning,
            "output": output,
        }

    def _should_use_llm(self, confidence: float) -> bool:
        return (
            self.llm_client is not None
            and self.llm_client.available
            and (self.llm_every_record or confidence < self.llm_low_confidence_threshold)
        )

    @staticmethod
    def strict_record(prediction: dict[str, Any]) -> dict[str, Any]:
        return {"id": prediction["id"], "output": prediction["output"]}
