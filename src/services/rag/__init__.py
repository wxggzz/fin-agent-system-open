"""RAG 深化服务层：查询改写、证据包与多路召回。"""

from src.services.rag.evidence import EvidencePackBuilder
from src.services.rag.evidence_retriever import EvidenceRetriever, ToolSearchFn
from src.services.rag.query_rewrite import DeterministicQueryRewriteService
from src.services.rag.refinement import RefinementDecision, RefinementQuery, decide_refinement
from src.services.rag.schemas import EvidenceItem, EvidencePack, QueryRewriteOutput, QueryVariant

__all__ = [
    "DeterministicQueryRewriteService",
    "EvidenceItem",
    "EvidencePack",
    "EvidencePackBuilder",
    "EvidenceRetriever",
    "QueryRewriteOutput",
    "QueryVariant",
    "RefinementDecision",
    "RefinementQuery",
    "ToolSearchFn",
    "decide_refinement",
]
