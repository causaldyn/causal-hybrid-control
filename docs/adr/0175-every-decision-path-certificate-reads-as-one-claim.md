# ADR 0175 — Every decision-path certificate reads as one claim

**Status:** accepted, 2026-12-08. Experimental. No stored field, record field, schema version or
number moves.

## Context

The library has 24 `*Certificate` classes, 75 `*_certificate` functions and 41 classes with an
`ok: bool`. They share no base, no Protocol and no premises field. The one uniform contract is the
Scopes table of `docs/concepts/certificates.md`, which is prose that no test parses. A caller that
must decide whether a certificate may drive a decision, whether a person or an agent, reads each
class's own fields and docstring.

Each certificate answers the same five questions in its own words: what it bounds, on what object,
over what scope, under which premises, and with which errors. The premises differ in kind. Some
are checked on the data: the graph identifies the channel, the calibration split is large enough.
Some are tested and not rejected: the dither contrast, the lag check. The rest are assumed: the
graph is right, the noise is Gaussian. A boolean `ok` hides which kind failed.

## Decision

- **`chc.claim` holds the contract, in the experimental tier.** `Premise(name, status,
  evidence)` has `status` one of `checked`, `tested` and `assumed`. `ErrorPart(kind, name,
  value)` has `kind` one of `statistical`, `numerical` and `model`. `Claim` is frozen and holds
  `what`, `object` (`mean_path`, `realisation`, `population` or `estimate`), `scope` (a mapping of
  states, horizon and steps), `premises`, `level` (a probability, or `None` for a deterministic
  bound), `error_parts`, `data_digest`, `refusals` and `basis` (the proof and validation files,
  and the fuzzer or the tests that measure what the claim bounds).
  `Claimed` is the Protocol of an object with a `claim()` read.
- **`decision_use` is derived and never set.** It is `refused` when `refusals` is not empty;
  otherwise `conditional` when a premise is not `checked`, and `Claim.unchecked` names those
  premises; otherwise `certified_within_scope`. Three values, not a boolean, because a boolean
  hides which premise was not checked.
- **`claim()` reads stored fields only.** It is an experimental method on 16 objects:
  `DecisionCertificate`, `DitherCheck`, `SafetyCertificate`, `CausalPlan`, `PlanRegretBound`,
  `EvaluationCertificate`, `PlanEvaluation`, `LoggerCheck`, `DeploymentGate`, `SplitConformal`,
  `HorizonConformal`, `OmittedConfounderBound`, `MisspecificationCost` and `ExitProbability`, the
  14 the plan named, and `LagCheck` and `LiftFit`. The plan named the gate's `Verdict`, which is
  a `Literal` type and cannot carry a method; `DeploymentGate` holds the `GateConfig` whose
  `alpha` the gate's claim bounds. `LagCheck` and `LiftFit` are there because two of the nine
  planted wrong certificates (`tests/mutants/chc_mutants.py`) move their numbers, and each planted
  wrong certificate must change the claim of its object.
- **A test that rejects refuses the claim.** A premise read by a test keeps status `tested` and
  carries its p-value as evidence. At or below `REJECTION_LEVEL`, 0.05, the claim also gains a
  refusal. So does a check that failed, a certificate not evaluated and a value that is not
  finite. This is stricter than two of the objects themselves: `DecisionCertificate` only warns
  on a rejected `noise_persistence_p` and still counts its steps, and an evaluation with
  `ci_reliable` false still reports its interval. The claim says what may drive a decision, and
  neither may.
- **The claim is a read, not part of the record.** `Prescription.to_json()` does not carry it, and
  `SCHEMA_VERSION` stays. `Claim.to_json()` and `Claim.from_json()` give a strict JSON form of their
  own: a non-finite value is written as the string `"inf"`, `"-inf"` or `"nan"`.
- **Each class states its claim's fixed half once,** as a class-level `ClaimForm`: what it
  bounds, the object, the premises' names and their meaning, and the basis. `claim()` adds the instance's
  half: the statuses, the numbers, the scope and the refusals. `scripts/claims_table.py` writes
  the Scopes table of `docs/concepts/certificates.md` from the fixed halves, one row per class,
  and a test fails when the page is stale, so the table has no hand-written row.
- **The basis agrees with `FORMAL_LINKS`.** A test checks that the proof and validation files a
  claim's `basis` names are the ones the object's `FORMAL_LINKS` entry cites, where it has one.

## Consequences

- A caller reads `obj.claim().decision_use` and `obj.claim().unchecked` the same way on all 16
  objects.
- A planted wrong certificate changes a premise status, an error part or `decision_use` in its
  object's claim. A test plants each of the nine and checks this.
- A completeness test (`tests/test_claim_registry.py`) reads the syntax tree: every public
  `*Certificate` class and `*_certificate` function of a stable or evolving module has a claim, or
  is listed in an `UNREGISTERED` literal with a reason. A function is covered by the class its
  return annotation names, claimed or listed. The research tier is one listed entry; 24 entries
  name the others, each a check of a derivation or of the code, a curve or a float, which no
  decision path reads.
- The Scopes table has one row per claimed class. The certificates its hand-written rows covered
  that have no claim, the LQ regret, the interference regret and the delay margin, are a
  hand-written list under it, and a test checks that each item quotes its `UNREGISTERED` reason.
- `Prescription.report()` gains a "Claims" section: one line for each certificate the
  prescription carries, with its `decision_use`, its refusals and the premises not checked.
  `explain()` keeps its meaning.

## Alternatives

- **A shared base class.** Rejected: 16 frozen dataclasses in five tiers would gain a parent whose
  change moves all of them, and a stable class would inherit from an experimental one.
- **Write the claim into the JSON record.** Rejected for v0: it is a schema change, and the claim
  is derived from fields the record already holds, so a replay can recompute it.
- **`Prescription.explain()` prints the claims.** The plan proposed it, but `explain()` ranks the
  levers by reach; it keeps that meaning. The report gains the claims instead, with the generated
  table.
