"""Reference-free GPT/Pi measurement contracts at the Diana boundary.

Concrete Pi/direct-call runners import this package; the core contracts remain
provider-neutral and the #10 ``Observation`` type is loaded only by
``project_observation``.
"""

from alphahebe.integrations.diana.measurement.contracts import (
    ANSWER_TYPES,
    IDENTITY_FIELDS,
    INVALID_REASONS,
    JUDGMENT_OUTPUT_SCHEMA,
    JUDGMENT_RESULT_FIELDS,
    JUDGMENT_VERDICTS,
    MEASUREMENT_CONTRACT_SCHEMA,
    MEASUREMENT_SCOPES,
    PROTECTED_FIELD_NAMES,
    REQUEST_FIELDS,
    VALIDITY_INVALID,
    VALIDITY_VALID,
    JudgeIdentity,
    JudgmentRequest,
    JudgmentResult,
    MeasurementContractError,
    MeasurementUsage,
    ProtectedFieldError,
    ProtectedMeasurementError,
    RequestValidationError,
    invalid_judgment,
    judgment_request_digest,
    parse_judgment_output,
    project_solver_record,
    validate_judgment_request,
)
from alphahebe.integrations.diana.measurement.dataset import (
    HLE_EVALUATION_DATASET_SCHEMA,
    HLE_VERIFIED_DATASET,
    EvaluationSample,
    HLEEvaluationDataset,
    HLELabel,
    build_hle_evaluation_dataset,
    label_hle_answer,
    summarize_exact_match_audit,
)
from alphahebe.integrations.diana.measurement.evaluation import (
    ARMS,
    MEASUREMENT_REPORT_SCHEMA,
    evaluate_measurements,
    write_evaluation_report,
)
from alphahebe.integrations.diana.measurement.observation import (
    project_observation,
)

__all__ = [
    "ANSWER_TYPES",
    "ARMS",
    "EvaluationSample",
    "HLEEvaluationDataset",
    "HLELabel",
    "HLE_EVALUATION_DATASET_SCHEMA",
    "HLE_VERIFIED_DATASET",
    "IDENTITY_FIELDS",
    "INVALID_REASONS",
    "JUDGMENT_OUTPUT_SCHEMA",
    "JUDGMENT_RESULT_FIELDS",
    "JUDGMENT_VERDICTS",
    "MEASUREMENT_CONTRACT_SCHEMA",
    "MEASUREMENT_REPORT_SCHEMA",
    "MEASUREMENT_SCOPES",
    "PROTECTED_FIELD_NAMES",
    "REQUEST_FIELDS",
    "JudgeIdentity",
    "JudgmentRequest",
    "JudgmentResult",
    "MeasurementContractError",
    "MeasurementUsage",
    "ProtectedFieldError",
    "ProtectedMeasurementError",
    "RequestValidationError",
    "VALIDITY_INVALID",
    "VALIDITY_VALID",
    "invalid_judgment",
    "build_hle_evaluation_dataset",
    "evaluate_measurements",
    "judgment_request_digest",
    "parse_judgment_output",
    "project_observation",
    "project_solver_record",
    "label_hle_answer",
    "summarize_exact_match_audit",
    "validate_judgment_request",
    "write_evaluation_report",
]
