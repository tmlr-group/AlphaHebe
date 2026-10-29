"""Reference-free GPT/Pi measurement contracts at the Diana boundary.

Concrete Pi/direct-call runners import this package; the core contracts remain
provider-neutral and the #10 ``Observation`` type is loaded only by
``project_observation``. Import dataset and evaluation adapters explicitly from
their concrete modules when the optional Diana dependency is installed.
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
from alphahebe.integrations.diana.measurement.observation import (
    project_observation,
)

__all__ = [
    "ANSWER_TYPES",
    "IDENTITY_FIELDS",
    "INVALID_REASONS",
    "JUDGMENT_OUTPUT_SCHEMA",
    "JUDGMENT_RESULT_FIELDS",
    "JUDGMENT_VERDICTS",
    "MEASUREMENT_CONTRACT_SCHEMA",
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
    "judgment_request_digest",
    "parse_judgment_output",
    "project_observation",
    "project_solver_record",
    "validate_judgment_request",
]
