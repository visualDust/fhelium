"""Parser for the generic textual form of MLIR.

The parser reads the output of ``mlir-opt``-style tools printed with ``--mlir-print-op-generic --mlir-print-local-scope``: every operation uses the quoted generic syntax and every attribute and type is printed inline without aliases. Attribute and type values are returned as a small tree (:class:`Dialect`, :class:`Params`, :class:`Shaped`, :class:`Number`, :class:`Dense`, ...); dialect parameter lists keep their ``key = value`` structure, and parameter text that is not an attribute or type, such as a polynomial ``1 + x**16384``, is kept as :class:`Raw` text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

__all__ = [
    "Array",
    "Block",
    "Builtin",
    "Dense",
    "Dialect",
    "FunctionType",
    "Ident",
    "Number",
    "Op",
    "Params",
    "ParseError",
    "Raw",
    "Region",
    "Shaped",
    "Symbol",
    "UNIT",
    "parse",
]


class ParseError(ValueError):
    """Malformed or unsupported generic MLIR text."""


@dataclass(frozen=True)
class Dialect:
    """A dialect attribute (``#d.name<...>``) or type (``!d.name<...>``)."""

    sigil: str
    name: str
    params: tuple[tuple[str | None, Any], ...] = ()

    def get(self, key: str, default: Any = None) -> Any:
        return _lookup(self.params, key, default)


@dataclass(frozen=True)
class Params:
    """A parameter list printed without its attribute or type name."""

    params: tuple[tuple[str | None, Any], ...]

    def get(self, key: str, default: Any = None) -> Any:
        return _lookup(self.params, key, default)


def _lookup(params, key, default):
    for name, value in params:
        if name == key:
            return value
    return default


@dataclass(frozen=True)
class Shaped:
    """A builtin shaped type: ``tensor``, ``vector`` or ``memref``; ``None`` marks a dynamic extent."""

    kind: str
    shape: tuple[int | None, ...]
    element: Any


@dataclass(frozen=True)
class Builtin:
    """A builtin type named by a keyword, such as ``i32``, ``f64`` or ``index``."""

    name: str


@dataclass(frozen=True)
class FunctionType:
    inputs: tuple[Any, ...]
    results: tuple[Any, ...]


@dataclass(frozen=True)
class Number:
    """An integer or floating-point attribute with its optional type."""

    value: int | float
    type: Any = None


@dataclass(frozen=True)
class Dense:
    """A ``dense<...>`` elements attribute: a hex string, a nested list or a splat scalar."""

    payload: Any
    type: Any


@dataclass(frozen=True)
class Array:
    """A ``array<type: values>`` attribute."""

    element: Any
    values: tuple[Any, ...]


@dataclass(frozen=True)
class Symbol:
    name: str


@dataclass(frozen=True)
class Ident:
    """A bare keyword such as an enum case."""

    name: str


@dataclass(frozen=True)
class Raw:
    """Parameter text that is not an attribute or type."""

    text: str


class _Unit:
    def __repr__(self) -> str:
        return "unit"


UNIT = _Unit()


@dataclass
class Block:
    arguments: list[tuple[str, Any]]
    operations: list[Op]


@dataclass
class Region:
    blocks: list[Block]


@dataclass
class Op:
    name: str
    results: list[str]
    operands: list[str]
    properties: dict[str, Any] = field(default_factory=dict)
    attributes: dict[str, Any] = field(default_factory=dict)
    regions: list[Region] = field(default_factory=list)
    operand_types: tuple[Any, ...] = ()
    result_types: tuple[Any, ...] = ()

    def attribute(self, key: str, default: Any = None) -> Any:
        """A property or a discardable attribute."""
        if key in self.properties:
            return self.properties[key]
        return self.attributes.get(key, default)


_NUMBER = re.compile(
    r"[-+]?(?:0x[0-9a-fA-F]+|(?:\d+\.\d*|\d+)(?:[eE][-+]?\d+)?|inf|nan)"
)
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_$.]*")
_SUFFIX_ID = re.compile(r"[A-Za-z0-9_$.\-]+")
_DIM = re.compile(r"(\d+|\?)x")
_BUILTIN_TYPE = re.compile(r"(?:[su]?i\d+|f\d+|bf16|tf32|index|none)$")


class _Parser:
    def __init__(self, text: str) -> None:
        self.s = text
        self.i = 0

    # -- lexical helpers ---------------------------------------------------
    def error(self, message: str) -> ParseError:
        line = self.s.count("\n", 0, self.i) + 1
        return ParseError(f"line {line}: {message}")

    def ws(self) -> None:
        s, n = self.s, len(self.s)
        while self.i < n:
            c = s[self.i]
            if c in " \t\r\n":
                self.i += 1
            elif s.startswith("//", self.i):
                end = s.find("\n", self.i)
                self.i = n if end < 0 else end + 1
            else:
                break

    def peek(self, token: str) -> bool:
        self.ws()
        return self.s.startswith(token, self.i)

    def accept(self, token: str) -> bool:
        if self.peek(token):
            self.i += len(token)
            return True
        return False

    def expect(self, token: str) -> None:
        if not self.accept(token):
            found = self.s[self.i : self.i + 40]
            raise self.error(f"expected {token!r}, found {found!r}")

    def ident(self) -> str:
        self.ws()
        match = _IDENT.match(self.s, self.i)
        if not match:
            raise self.error("expected an identifier")
        self.i = match.end()
        return match.group()

    def string(self) -> str:
        self.expect('"')
        out = []
        s = self.s
        while True:
            c = s[self.i]
            if c == '"':
                self.i += 1
                return "".join(out)
            if c == "\\":
                nxt = s[self.i + 1]
                if nxt in '"\\':
                    out.append(nxt)
                    self.i += 2
                elif nxt == "n":
                    out.append("\n")
                    self.i += 2
                elif nxt == "t":
                    out.append("\t")
                    self.i += 2
                else:
                    out.append(chr(int(s[self.i + 1 : self.i + 3], 16)))
                    self.i += 3
                continue
            out.append(c)
            self.i += 1

    def value_name(self) -> str:
        self.ws()
        if self.s[self.i] != "%":
            raise self.error("expected an SSA value")
        match = _SUFFIX_ID.match(self.s, self.i + 1)
        if not match:
            raise self.error("malformed SSA value")
        self.i = match.end()
        name = "%" + match.group()
        if self.s.startswith("#", self.i):
            match = re.compile(r"#\d+").match(self.s, self.i)
            if match:
                self.i = match.end()
                name += match.group()
        return name

    # -- operations ----------------------------------------------------------
    def operation(self) -> Op:
        results: list[str] = []
        self.ws()
        if self.s.startswith("%", self.i):
            while True:
                name = self.value_name()
                if self.accept(":"):
                    count = int(self.number_token())
                    results.extend(f"{name}#{k}" for k in range(count))
                else:
                    results.append(name)
                if not self.accept(","):
                    break
            self.expect("=")
        self.ws()
        if not self.s.startswith('"', self.i):
            raise self.error(
                "expected a generic operation; print the input with "
                "--mlir-print-op-generic --mlir-print-local-scope"
            )
        name = self.string()
        self.expect("(")
        operands: list[str] = []
        if not self.accept(")"):
            while True:
                operands.append(self.value_name())
                if self.accept(")"):
                    break
                self.expect(",")
        if self.accept("["):
            depth = 1
            while depth:
                c = self.s[self.i]
                depth += {"[": 1, "]": -1}.get(c, 0)
                self.i += 1
        properties: dict[str, Any] = {}
        if self.accept("<{"):
            properties = self.dictionary_body("}>")
        regions: list[Region] = []
        if self.peek("({"):
            self.expect("(")
            while True:
                regions.append(self.region())
                if self.accept(")"):
                    break
                self.expect(",")
        attributes: dict[str, Any] = {}
        if self.accept("{"):
            attributes = self.dictionary_body("}")
        self.expect(":")
        ftype = self.value()
        if not isinstance(ftype, FunctionType):
            raise self.error(f"operation {name} lacks a function type")
        self.location()
        return Op(
            name,
            results,
            operands,
            properties,
            attributes,
            regions,
            ftype.inputs,
            ftype.results,
        )

    def location(self) -> None:
        if self.peek("loc("):
            self.i += 4
            depth = 1
            while depth:
                c = self.s[self.i]
                if c == '"':
                    self.string()
                    continue
                depth += {"(": 1, ")": -1}.get(c, 0)
                self.i += 1

    def region(self) -> Region:
        self.expect("{")
        blocks: list[Block] = []
        while not self.accept("}"):
            arguments: list[tuple[str, Any]] = []
            if self.accept("^"):
                self.ident()
                if self.accept("("):
                    if not self.accept(")"):
                        while True:
                            name = self.value_name()
                            self.expect(":")
                            arguments.append((name, self.value()))
                            self.location()
                            if self.accept(")"):
                                break
                            self.expect(",")
                self.expect(":")
            operations: list[Op] = []
            while not (self.peek("}") or self.peek("^")):
                operations.append(self.operation())
            blocks.append(Block(arguments, operations))
        return Region(blocks)

    def dictionary_body(self, close: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.accept(close):
            return result
        while True:
            self.ws()
            key = (
                self.string()
                if self.s.startswith('"', self.i)
                else self.ident()
            )
            result[key] = self.value() if self.accept("=") else UNIT
            if self.accept(close):
                return result
            self.expect(",")

    # -- attributes and types --------------------------------------------------
    def number_token(self) -> str:
        self.ws()
        match = _NUMBER.match(self.s, self.i)
        if not match:
            raise self.error("expected a number")
        self.i = match.end()
        return match.group()

    def number(self) -> int | float:
        token = self.number_token()
        body = token.lstrip("+-")
        if body.startswith("0x"):
            return int(token, 16)
        if re.fullmatch(r"\d+", body):
            return int(token)
        return float(token)

    def typed(self, value: Any) -> Any:
        """Attach a ``: type`` suffix to a number or dense attribute."""
        save = self.i
        if self.accept(":") and not self.peek(":"):
            self.ws()
            if self.s[self.i] in "!(" or _IDENT.match(self.s, self.i):
                return self.value(), True
        self.i = save
        return value, False

    def value(self) -> Any:
        self.ws()
        s, i = self.s, self.i
        c = s[i]
        if c == '"':
            return self.string()
        if c in "#!":
            self.i += 1
            match = _SUFFIX_ID.match(s, self.i)
            if not match:
                raise self.error("malformed dialect name")
            self.i = match.end()
            name = match.group()
            params: tuple = ()
            if self.peek("<"):
                self.i += 1
                params = self.params_body()
            elif c == "!" and "." not in name:
                raise self.error(f"type alias !{name} is not supported")
            elif c == "#" and "." not in name:
                raise self.error(f"attribute alias #{name} is not supported")
            return Dialect(c, name, params)
        if c == "<":
            self.i += 1
            return Params(self.params_body())
        if c == "[":
            self.i += 1
            items: list[Any] = []
            if not self.accept("]"):
                while True:
                    items.append(self.value())
                    if self.accept("]"):
                        break
                    self.expect(",")
            return items
        if c == "{":
            self.i += 1
            return self.dictionary_body("}")
        if c == "(":
            self.i += 1
            inputs: list[Any] = []
            if not self.accept(")"):
                while True:
                    inputs.append(self.value())
                    if self.accept(")"):
                        break
                    self.expect(",")
            self.expect("->")
            if self.peek("("):
                self.i += 1
                results: list[Any] = []
                if not self.accept(")"):
                    while True:
                        results.append(self.value())
                        if self.accept(")"):
                            break
                        self.expect(",")
                return FunctionType(tuple(inputs), tuple(results))
            return FunctionType(tuple(inputs), (self.value(),))
        if c == "@":
            self.i += 1
            if s.startswith('"', self.i):
                return Symbol(self.string())
            match = _SUFFIX_ID.match(s, self.i)
            if not match:
                raise self.error("malformed symbol")
            self.i = match.end()
            return Symbol(match.group())
        if (
            c.isdigit()
            or c in "+-"
            and (s[i + 1].isdigit() or s[i + 1 : i + 4] in ("inf", "nan"))
        ):
            number = self.number()
            typed, ok = self.typed(number)
            return Number(number, typed if ok else None)
        word = self.ident()
        if word in ("true", "false"):
            return word == "true"
        if word == "unit":
            return UNIT
        if word == "dense":
            self.expect("<")
            if self.accept(">"):
                payload: Any = []
            else:
                payload = self.dense_payload()
                self.expect(">")
            typed, ok = self.typed(None)
            return Dense(payload, typed if ok else None)
        if word == "array":
            self.expect("<")
            element = self.value()
            values: list[Any] = []
            if self.accept(":"):
                while True:
                    values.append(self.number())
                    if not self.accept(","):
                        break
            self.expect(">")
            return Array(element, tuple(values))
        if word in ("tensor", "vector", "memref") and self.peek("<"):
            self.i += 1
            shape: list[int | None] = []
            self.ws()
            if self.s.startswith("*x", self.i):
                raise self.error("unranked shaped types are not supported")
            while True:
                self.ws()
                match = _DIM.match(self.s, self.i)
                if not match:
                    break
                self.i = match.end()
                shape.append(
                    None if match.group(1) == "?" else int(match.group(1))
                )
            element = self.value()
            depth = 0
            while not (depth == 0 and self.s[self.i] == ">"):
                depth += {"<": 1, ">": -1}.get(self.s[self.i], 0)
                self.i += 1
            self.i += 1
            return Shaped(word, tuple(shape), element)
        if word in (
            "complex",
            "affine_map",
            "affine_set",
            "opaque",
        ) and self.peek("<"):
            return Raw(word + self.balanced("<", ">"))
        if _BUILTIN_TYPE.match(word):
            return Builtin(word)
        return Ident(word)

    def balanced(self, open_: str, close: str) -> str:
        self.ws()
        start = self.i
        depth = 0
        while True:
            c = self.s[self.i]
            if c == '"':
                self.string()
                continue
            if c == open_:
                depth += 1
            elif c == close:
                depth -= 1
                if depth == 0:
                    self.i += 1
                    return self.s[start : self.i]
            self.i += 1

    def dense_payload(self) -> Any:
        self.ws()
        c = self.s[self.i]
        if c == '"':
            return self.string()
        if c == "[":
            self.i += 1
            items: list[Any] = []
            if not self.accept("]"):
                while True:
                    items.append(self.dense_payload())
                    if self.accept("]"):
                        break
                    self.expect(",")
            return items
        if c == "(":
            self.i += 1
            real = self.number()
            self.expect(",")
            imag = self.number()
            self.expect(")")
            return complex(real, imag)
        word_match = _IDENT.match(self.s, self.i)
        if word_match and word_match.group() in ("true", "false"):
            self.i = word_match.end()
            return word_match.group() == "true"
        return self.number()

    def params_body(self) -> tuple[tuple[str | None, Any], ...]:
        items: list[tuple[str | None, Any]] = []
        if self.accept(">"):
            return ()
        while True:
            self.ws()
            start = self.i
            key = None
            match = _IDENT.match(self.s, self.i)
            if match:
                after = match.end()
                rest = self.s[after : after + 3].lstrip()
                if rest.startswith("=") and not rest.startswith("=="):
                    key = match.group()
                    self.i = after
                    self.expect("=")
            item_start = self.i
            try:
                value = self.value()
                self.ws()
                if self.s[self.i] not in ",>":
                    raise ParseError("raw parameter")
            except (ParseError, IndexError):
                self.i = item_start
                value = Raw(self.raw_parameter())
            if key is None and isinstance(value, Raw) and start != item_start:
                value = Raw(self.s[start : self.i].strip())
            items.append((key, value))
            if self.accept(">"):
                return tuple(items)
            self.expect(",")

    def raw_parameter(self) -> str:
        start = self.i
        depth = 0
        s = self.s
        while True:
            c = s[self.i]
            if c == '"':
                self.string()
                continue
            if s.startswith("->", self.i):
                self.i += 2
                continue
            if c in "<([{":
                depth += 1
            elif c in ">)]}":
                if depth == 0:
                    break
                depth -= 1
            elif c == "," and depth == 0:
                break
            self.i += 1
        return s[start : self.i].strip()


def parse(text: str) -> Op:
    """Parse generic MLIR text and return its top-level ``builtin.module`` operation."""

    parser = _Parser(text)
    parser.ws()
    operations = []
    while parser.i < len(parser.s):
        operations.append(parser.operation())
        parser.ws()
    if len(operations) != 1 or operations[0].name != "builtin.module":
        raise ParseError("expected exactly one top-level builtin.module")
    return operations[0]
