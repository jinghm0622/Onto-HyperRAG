"""Apply the V3.5 verification and evidence-based alignment steps in order."""

from .requirement_alignment import align_translation
from .resource_scope import scope_response
from .retrieved_properties import align_properties


def refine_translation(question, raw, evidence, ontology, contexts):
    result = align_translation("onto_hyperrag", question, raw, evidence, ontology)
    if result["status"] in {"invalid_frame", "bypassed"}:
        return result
    scoped, resources = scope_response(question, result["response"], evidence, ontology)
    context_map = {c["id"]: c for c in contexts}
    response, properties = align_properties(question, scoped, evidence, ontology, context_map)
    if resources or properties:
        result.update(status="revised", response=response,
                      alignment={"resource_scope": resources, "properties": properties})
    return result
