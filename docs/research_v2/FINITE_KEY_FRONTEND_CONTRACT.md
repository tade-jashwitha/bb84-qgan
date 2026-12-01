# Frontend integration contract (future work only)

This contract documents possible presentation of the separate Phase 13 and Phase 14 outputs. No frontend is built in Phase 14.

| Display concept | Source/status | Required presentation |
|---|---|---|
| Observed QBER | Phase 13 descriptive observation | Label as observed communication statistic with sample context; do not label as security. |
| Wilson interval | Phase 13 statistical uncertainty | Display interval and confidence level as statistical uncertainty, not a finite-key theorem bound. |
| Communication reliability assessment | Phase 13 defensive assessment | Preserve its own status and limitations; do not promote reliability to secrecy. |
| Conditional theorem arithmetic | Phase 14 `numerical_evaluation.components` | Show TLGR citation, Eqs. S3–S4, input allocation, terms, sample abort, and conditional/provisional label. Never label a result “secure key.” |
| Missing theorem prerequisites | Phase 14 missing numerical inputs / assumptions | Display each missing input or evidence item. False assumption must show unsupported. |
| Expert-review status | Phase 14 fixed output | Display `not_performed`; user input cannot change it. |
| Security applicability | Phase 14 `security_applicability` | Preserve `unsupported`, `insufficient_evidence`, or `provisional_unreviewed`. `certified` remains false. |

Keep Phase 13 communication assessment and Phase 14 theorem arithmetic as independent panels with no implicit conversion. Do not feed learned predictions or Wilson interval endpoints into the theorem inputs. No real-session or key-acceptance workflow is supported by the current API.
