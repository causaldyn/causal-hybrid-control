"""One reading of every certificate a decision rests on: what it bounds, on what object, over what
scope, under which premises, and with which errors. *Experimental.*

Each certificate of the library answers those five questions in its own fields and words. A
:class:`Claim` answers them in one shape, so that a caller, a person or an agent, reads whether a
certificate may drive a decision the same way on every object that has a ``claim()`` read
(:class:`Claimed`).

A premise is ``checked`` where the library verified it on this data: the adjustment criterion
found the set identifies the channel, the calibration split is large enough. It is ``tested``
where a statistical test of it was run, and its p-value is the premise's ``evidence``. It is
``assumed`` where nothing here checks it: the graph is right, the noise is Gaussian. A premise a
check or a test refutes, at a p-value of at most :data:`REJECTION_LEVEL` for a test, keeps its
status, and the refutation is one of the claim's ``refusals``, as is a certificate that was not
evaluated or did not come out finite.

:attr:`Claim.decision_use` is derived from those and never set: ``refused`` where a refusal
stands, ``conditional`` where a premise is not ``checked``, and :attr:`Claim.unchecked` names those
premises, and ``certified_within_scope`` otherwise.

A claim is a read of fields the object already stores, not part of any record: a decision
record does not carry it, and a replay computes it again. :meth:`Claim.to_json` gives it a strict
JSON form of its own, in which a number that is not finite is the string ``"inf"``, ``"-inf"`` or
``"nan"`` (ADR 0175).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, get_args, runtime_checkable

__all__ = [
    "REJECTION_LEVEL",
    "Claim",
    "ClaimForm",
    "ClaimObject",
    "Claimed",
    "DecisionUse",
    "ErrorKind",
    "ErrorPart",
    "Premise",
    "PremiseStatus",
]

PremiseStatus = Literal["checked", "tested", "assumed"]
"""How a premise stands: verified by the library on this data, tested by a statistical test, whose
p-value is its evidence, or assumed, which nothing here checks."""

ErrorKind = Literal["statistical", "numerical", "model"]
"""What an error part is: the sampling error of an estimate, the error of a computation, or the
error of the model against the plant."""

ClaimObject = Literal["mean_path", "realisation", "population", "estimate"]
"""What a claim is about: the model's predicted path, one realised path of the plant with its
noise, an expectation over a population or a law, or a fitted quantity."""

DecisionUse = Literal["refused", "conditional", "certified_within_scope"]
"""What a claim may do for a decision (:attr:`Claim.decision_use`)."""

REJECTION_LEVEL = 0.05
"""The p-value at or below which a claim reads a tested premise as refuted: the level the
library's checks report a rejection at."""

_NOT_FINITE = {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}


@dataclass(frozen=True)
class Premise:
    """One premise of a claim, how it stands, and the p-value of its test where it was tested."""

    name: str
    status: PremiseStatus
    evidence: float | None = None


@dataclass(frozen=True)
class ErrorPart:
    """One error a claim carries, by kind, in the units of what the claim bounds."""

    kind: ErrorKind
    name: str
    value: float


@dataclass(frozen=True)
class Claim:
    """What a certificate bounds, on what object, over what scope, under which premises, with
    which errors, and what that leaves it fit for.

    ``scope`` maps the states, the horizon and the steps the claim covers, and any other count it
    is read over. ``level`` is the probability the claim holds at, or None for a deterministic
    bound. ``data_digest`` is the sha256 of the data it was read from, where the object keeps one.
    ``basis`` names the proof and validation files its argument rests on.
    """

    what: str
    object: ClaimObject
    scope: Mapping[str, float | None] = field(hash=False)
    premises: tuple[Premise, ...]
    level: float | None
    error_parts: tuple[ErrorPart, ...]
    data_digest: str | None
    refusals: tuple[str, ...]
    basis: tuple[str, ...]

    @property
    def unchecked(self) -> tuple[str, ...]:
        """The premises that are not ``checked``, by name."""
        return tuple(p.name for p in self.premises if p.status != "checked")

    @property
    def decision_use(self) -> DecisionUse:
        """``refused`` where a refusal stands, else ``conditional`` where a premise is not
        ``checked``, else ``certified_within_scope``."""
        if self.refusals:
            return "refused"
        return "conditional" if self.unchecked else "certified_within_scope"

    def to_json(self) -> dict[str, Any]:
        """The claim as strict JSON values: a number that is not finite is ``"inf"``, ``"-inf"``
        or ``"nan"``. ``decision_use`` and ``unchecked`` are written beside the fields for a
        reader, and :meth:`from_json` derives them again."""
        return {
            "what": self.what,
            "object": self.object,
            "scope": {key: _number(value) for key, value in self.scope.items()},
            "premises": [
                {"name": p.name, "status": p.status, "evidence": _number(p.evidence)}
                for p in self.premises
            ],
            "level": _number(self.level),
            "error_parts": [
                {"kind": e.kind, "name": e.name, "value": _number(e.value)}
                for e in self.error_parts
            ],
            "data_digest": self.data_digest,
            "refusals": list(self.refusals),
            "basis": list(self.basis),
            "decision_use": self.decision_use,
            "unchecked": list(self.unchecked),
        }

    @classmethod
    def from_json(cls, record: Mapping[str, Any]) -> Claim:
        """The claim :meth:`to_json` wrote.

        Raises:
            ValueError: on a status, a kind or an object outside their values, or a
                ``decision_use`` or ``unchecked`` that the fields do not give.
        """
        claim = cls(
            what=record["what"],
            object=_member(record["object"], ClaimObject),
            scope={key: _read(value) for key, value in record["scope"].items()},
            premises=tuple(
                Premise(p["name"], _member(p["status"], PremiseStatus), _read(p["evidence"]))
                for p in record["premises"]
            ),
            level=_read(record["level"]),
            error_parts=tuple(_part(e) for e in record["error_parts"]),
            data_digest=record["data_digest"],
            refusals=tuple(record["refusals"]),
            basis=tuple(record["basis"]),
        )
        for name, derived in (
            ("decision_use", claim.decision_use),
            ("unchecked", list(claim.unchecked)),
        ):
            if name in record and record[name] != derived:
                raise ValueError(
                    f"the record states {name} {record[name]!r}; its fields give {derived!r}"
                )
        return claim


@dataclass(frozen=True)
class ClaimForm:
    """The half of a class's claims that every instance shares: what they bound, on what object,
    each premise's name with its meaning, and the basis. :meth:`fill` adds an instance's half."""

    what: str
    object: ClaimObject
    premises: tuple[tuple[str, str], ...]  # (name, what the premise says)
    basis: tuple[str, ...] = ()

    def fill(
        self,
        statuses: Mapping[str, PremiseStatus],
        *,
        evidence: Mapping[str, float] | None = None,
        scope: Mapping[str, float | None] | None = None,
        level: float | None = None,
        errors: Mapping[str, tuple[ErrorKind, float | None]] | None = None,
        data_digest: str | None = None,
        refusals: Sequence[str] = (),
    ) -> Claim:
        """The claim of one instance, its premises in this form's order. ``errors`` maps each
        error part's name to its kind and value, and a part whose value is None is left out.

        Raises:
            ValueError: where ``statuses`` names other premises than this form's.
        """
        names = [name for name, _ in self.premises]
        if sorted(statuses) != sorted(names):
            raise ValueError(
                f"the statuses name {sorted(statuses)}; the form's premises are {sorted(names)}"
            )
        evidence = evidence or {}
        return Claim(
            what=self.what,
            object=self.object,
            scope=dict(scope or {}),
            premises=tuple(Premise(name, statuses[name], evidence.get(name)) for name in names),
            level=level,
            error_parts=tuple(
                ErrorPart(kind, name, float(value))
                for name, (kind, value) in (errors or {}).items()
                if value is not None
            ),
            data_digest=data_digest,
            refusals=tuple(refusals),
            basis=self.basis,
        )


@runtime_checkable
class Claimed(Protocol):
    """An object with a :class:`Claim` read."""

    def claim(self) -> Claim: ...


def _number(value: float | None) -> float | str | None:
    if value is None or isinstance(value, int) or math.isfinite(value):
        return value
    return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")


def _read(value: float | str | None) -> float | None:
    if isinstance(value, str):
        if value not in _NOT_FINITE:
            raise ValueError(
                f"{value!r} is no number: a number that is not finite is one of "
                f"{sorted(_NOT_FINITE)}"
            )
        return _NOT_FINITE[value]
    return value


def _part(record: Mapping[str, Any]) -> ErrorPart:
    value = _read(record["value"])
    if value is None:
        raise ValueError(f"the error part {record['name']!r} has no value")
    return ErrorPart(_member(record["kind"], ErrorKind), record["name"], float(value))


def _member(value: str, literal: Any) -> Any:
    if value not in get_args(literal):
        raise ValueError(f"{value!r} is not one of {get_args(literal)}")
    return value
