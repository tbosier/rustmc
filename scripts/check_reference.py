#!/usr/bin/env python3
"""Check the API reference in docs/reference/ against the installed rustmc.

Fails when a public name (one in ``rustmc.__all__``) has no entry, when a
signature in the reference is not the real one, when a class entry leaves out a
public member, or when the index page does not link to an entry.

How the pages are read:

- An entry is a heading that holds only a name in backticks, such as
  ``### `crps` ``. It ends at the next entry, or at the next heading of the same
  or a higher level.
- Signatures are in ``py`` fences, one after another, as ``rmc.crps(samples,
  actual)`` or ``FitResult.predict(data=None, ...)``. A class that has no
  constructor is written ``class rmc.FitResult``, and an exception ``class
  rmc.InferenceError(ValueError)``. Code to run is in ``python`` fences, which
  this script does not read.
- A signature can be wrapped over lines. Names, order, defaults and the kind of
  each argument are compared, not the layout. Return types belong in the text.
- A public method needs its signature in any ``py`` fence of the reference, and a
  public property needs to be named in backticks in the entry of its class.

It checks the installed package, so install the tree you are documenting first.
It cannot check what the text says about a name.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import inspect
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs" / "reference"

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*(?:\{[^}]*\})?\s*$")
ENTRY_TITLE = re.compile(r"^`([A-Za-z_]\w*)`$")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})\s*([^\s`]*)")
QUALIFIED = re.compile(r"^(class\s+)?(?:rmc\.)?([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)\s*(\(.*\))?$", re.S)
EMPTY = inspect.Parameter.empty


class Argument(NamedTuple):
    """One argument, in a form in which a documented and a real one can be equal."""

    kind: str  # "", "*" for keyword-only, "*args" or "**kwargs"
    name: str
    default: str | None  # the repr of the value, or None when it is required


class Entry(NamedTuple):
    name: str
    page: str
    line: int
    text: str  # everything under the heading, without fences
    signatures: list[str]  # the py fences under the heading


class Problem(Exception):
    """A documented signature that cannot be read."""


# --- what the package says -------------------------------------------------


def real_arguments(owner: Any, target: Any, bound: bool) -> list[Argument] | None:
    """The arguments of ``target``, or None when it has no signature to compare."""
    try:
        parameters = list(inspect.signature(target).parameters.values())
    except (TypeError, ValueError):
        return None
    if bound:  # an instance method, seen through its class, still lists self
        parameters = parameters[1:]
    factories = {}
    if dataclasses.is_dataclass(owner):
        factories = {
            field.name: field.default_factory
            for field in dataclasses.fields(owner)
            if field.default_factory is not dataclasses.MISSING
        }
    kinds = {
        inspect.Parameter.KEYWORD_ONLY: "*",
        inspect.Parameter.VAR_POSITIONAL: "*args",
        inspect.Parameter.VAR_KEYWORD: "**kwargs",
    }
    found = []
    for item in parameters:
        default = None if item.default is EMPTY else repr(item.default)
        if default is not None and target is owner and item.name in factories:
            default = repr(factories[item.name]())
        found.append(Argument(kinds.get(item.kind, ""), item.name, default))
    return found


def members(cls: type) -> tuple[dict[str, tuple[Any, bool]], list[str]]:
    """Public methods, with whether they take self, and public properties."""
    methods, properties = {}, []
    fields = {field.name for field in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set()
    for name in sorted(set(dir(cls)) | fields):
        if name.startswith("_"):
            continue
        static = inspect.getattr_static(cls, name, None)
        value = getattr(cls, name, None)
        if name not in fields and callable(value):
            plain = isinstance(static, (staticmethod, classmethod)) or inspect.isbuiltin(static)
            methods[name] = (value, not plain)
        else:
            properties.append(name)
    return methods, properties


def is_exception(value: Any) -> bool:
    return inspect.isclass(value) and issubclass(value, BaseException)


def render(prefix: str, arguments: list[Argument]) -> str:
    """The signature as the reference writes it, wrapped when it is long."""
    parts, keyword_only = [], False
    for item in arguments:
        if item.kind == "*" and not keyword_only:
            parts.append("*")
        keyword_only |= item.kind in ("*", "*args")
        stars = {"*args": "*", "**kwargs": "**"}.get(item.kind, "")
        # Double quotes, which the rest of the documentation uses.
        default = "" if item.default is None else "=" + re.sub(r"^'([^'\"]*)'$", r'"\1"', item.default)
        parts.append(stars + item.name + default)
    line = f"{prefix}({', '.join(parts)})"
    if len(line) <= 88:
        return line
    body = textwrap.wrap(", ".join(parts) + ",", 84, break_long_words=False, break_on_hyphens=False)
    return "\n".join([f"{prefix}(", *("    " + row for row in body), ")"])


def signature_block(name: str, rustmc: Any) -> str:
    """Every signature an entry for ``name`` needs, ready to paste into a py fence."""
    value = getattr(rustmc, name)
    if is_exception(value):
        return f"class rmc.{name}({', '.join(base.__name__ for base in value.__bases__)})"
    arguments = real_arguments(value, value, bound=False)
    first = f"class rmc.{name}" if arguments is None else render(f"rmc.{name}", arguments)
    methods = []
    if inspect.isclass(value):
        for method, (target, bound) in members(value)[0].items():
            found = real_arguments(value, target, bound)
            if found is not None:
                methods.append(render(f"{name}.{method}", found))
    return "\n\n".join([first, "\n".join(methods)] if methods else [first])


# --- what the reference says -----------------------------------------------


def split_statements(source: str) -> list[str]:
    """The signatures of one fence: a new one starts where all brackets are closed."""
    statements, current, depth = [], [], 0
    for line in source.splitlines():
        if not line.strip() and depth == 0:
            continue
        current.append(line.strip())
        depth += sum(line.count(c) for c in "([{") - sum(line.count(c) for c in ")]}")
        if depth <= 0:
            statements.append(" ".join(current))
            current, depth = [], 0
    if current:
        statements.append(" ".join(current))
    return statements


def documented_arguments(source: str) -> list[Argument]:
    """The arguments between the parentheses of a documented signature."""
    try:
        node = ast.parse(f"def documented{source}: pass").body[0]
    except SyntaxError as error:
        raise Problem(f"is not a signature: {error.msg}") from error
    spec = node.args

    def argument(kind: str, item: ast.arg, default: ast.expr | None) -> Argument:
        if default is None:
            return Argument(kind, item.arg, None)
        try:
            return Argument(kind, item.arg, repr(ast.literal_eval(default)))
        except ValueError as error:
            raise Problem(f"has a default for {item.arg!r} that is not a literal") from error

    positional = [*spec.posonlyargs, *spec.args]
    defaults = [None] * (len(positional) - len(spec.defaults)) + list(spec.defaults)
    found = [argument("", item, default) for item, default in zip(positional, defaults)]
    if spec.vararg:
        found.append(Argument("*args", spec.vararg.arg, None))
    found += [argument("*", item, default) for item, default in zip(spec.kwonlyargs, spec.kw_defaults)]
    if spec.kwarg:
        found.append(Argument("**kwargs", spec.kwarg.arg, None))
    return found


def read_page(path: Path) -> tuple[list[Entry], list[tuple[int, str]]]:
    """The entries of a page and every signature on it, with its line number."""
    entries: list[Entry] = []
    signatures: list[tuple[int, str]] = []
    open_entry: tuple[str, int, int] | None = None  # name, line, heading level
    text: list[str] = []
    own: list[str] = []
    fence = language = None
    block: list[str] = []
    start = 0

    def close() -> None:
        if open_entry is not None:
            entries.append(Entry(open_entry[0], path.name, open_entry[1], "\n".join(text), list(own)))
        text.clear()
        own.clear()

    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        marker = FENCE.match(line)
        if fence is not None:
            if marker and marker.group(1).startswith(fence) and not marker.group(2):
                if language == "py":
                    found = split_statements("\n".join(block))
                    signatures += [(start, statement) for statement in found]
                    own += found
                fence = None
            else:
                block.append(line)
            continue
        if marker:
            fence, language, block, start = marker.group(1), marker.group(2), [], number
            continue
        heading = HEADING.match(line)
        if heading:
            level, title = len(heading.group(1)), ENTRY_TITLE.match(heading.group(2))
            if title or (open_entry is not None and level <= open_entry[2]):
                close()
                open_entry = (title.group(1), number, level) if title else None
            continue
        text.append(line)
    close()
    return entries, signatures


# --- the comparison --------------------------------------------------------


def show(item: Argument | None) -> str:
    if item is None:
        return "nothing"
    stars = {"*args": "*", "**kwargs": "**"}.get(item.kind, "")
    default = "" if item.default is None else "=" + item.default
    return f"{stars}{item.name}{default}{' (keyword only)' if item.kind == '*' else ''}"


def compare(statement: str, rustmc: Any) -> tuple[str, str]:
    """The documented name and what is wrong with its signature, "" when nothing is."""
    match = QUALIFIED.match(statement)
    if not match:
        return "", f"cannot read this line as a signature: {statement}"
    is_class, name, arguments = bool(match.group(1)), match.group(2), match.group(3)
    owner_name, _, method = name.partition(".")
    if owner_name not in rustmc.__all__:
        return name, f"{owner_name} is not a public name of rustmc"
    owner = getattr(rustmc, owner_name)
    target, bound = owner, False
    if method:
        methods = members(owner)[0] if inspect.isclass(owner) else {}
        if method not in methods:
            return name, f"{owner_name} has no public method {method!r}"
        target, bound = methods[method]

    if is_exception(target):
        expected = signature_block(name, rustmc)
        return name, "" if " ".join(statement.split()) == expected else f"write it as: {expected}"
    real = real_arguments(owner, target, bound)
    prefix = name if method else f"rmc.{name}"
    if real is None:
        if is_class and arguments is None:
            return name, ""
        return name, f"it has no constructor signature; write it as: class {prefix}"
    expected = render(prefix, real)
    if is_class or arguments is None:
        return name, f"write it with its arguments:\n{expected}"
    try:
        documented = documented_arguments(arguments)
    except Problem as error:
        return name, f"the documented signature {error}. The real one is:\n{expected}"
    for index in range(max(len(documented), len(real))):
        ours = documented[index] if index < len(documented) else None
        theirs = real[index] if index < len(real) else None
        if ours != theirs:
            return name, f"documented {show(ours)}, real {show(theirs)}. The real signature is:\n{expected}"
    return name, ""


def check(directory: Path, rustmc: Any) -> tuple[list[str], int, int]:
    """Every problem found, and how many entries and signatures were compared."""
    problems: list[str] = []
    entries: dict[str, Entry] = {}
    documented: set[str] = set()
    compared = 0
    pages = sorted(directory.glob("*.md"))
    if not pages:
        return [f"no reference pages in {directory}"], 0, 0

    for page in pages:
        found, signatures = read_page(page)
        for entry in found:
            where = f"{entry.page}:{entry.line}"
            if entry.name not in rustmc.__all__:
                problems.append(f"{where}: entry for `{entry.name}`, which is not a public name of rustmc")
            elif entry.name in entries:
                first = entries[entry.name]
                problems.append(f"{where}: second entry for `{entry.name}`; the first is {first.page}:{first.line}")
            else:
                entries[entry.name] = entry
        for line, statement in signatures:
            name, problem = compare(statement, rustmc)
            compared += 1
            if problem:
                problems.append(f"{page.name}:{line}: {name or 'signature'}: {problem}")
            if name in documented:
                problems.append(f"{page.name}:{line}: {name}: its signature is in the reference twice")
            documented.add(name)

    index = directory / "index.md"
    index_text = index.read_text(encoding="utf-8") if index.exists() else ""
    for name in rustmc.__all__:
        entry = entries.get(name)
        if entry is None:
            problems.append(f"no entry for `{name}`: add a heading '### `{name}`' and its signature to a page")
            continue
        where = f"{entry.page}:{entry.line}"
        own = {match.group(2) for match in map(QUALIFIED.match, entry.signatures) if match}
        if name not in own:
            problems.append(f"{where}: the entry for `{name}` has no signature in a py fence")
        if not re.search(rf"\[`{name}`\]\({re.escape(entry.page)}#[\w-]+\)", index_text):
            problems.append(f"index.md: no link to the entry for `{name}` in {entry.page}")
        value = getattr(rustmc, name)
        if not inspect.isclass(value) or is_exception(value):
            continue
        methods, properties = members(value)
        # Two public names can be one class, and either entry can hold its members.
        aliases = [other for other in rustmc.__all__ if getattr(rustmc, other) is value]
        for method in methods:
            if not any(f"{alias}.{method}" in documented for alias in aliases):
                problems.append(f"{where}: no signature for the method {name}.{method}()")
        text = "\n".join(entries[alias].text for alias in aliases if alias in entries)
        named = {word for span in re.findall(r"`([^`]+)`", text) for word in re.findall(r"\w+", span)}
        for item in properties:
            if item not in named:
                problems.append(f"{where}: the entry does not mention the property {name}.{item}")
    return problems, len(entries), compared


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--reference", type=Path, default=REFERENCE, metavar="DIR", help="the pages to check (default: docs/reference)"
    )
    parser.add_argument(
        "--show", nargs="+", metavar="NAME", help="print the signatures an entry for NAME needs, and check nothing"
    )
    args = parser.parse_args()

    import rustmc

    if args.show:
        for name in args.show:
            if name not in rustmc.__all__:
                parser.error(f"{name} is not a public name of rustmc {rustmc.__version__}")
            print(signature_block(name, rustmc))
        return 0

    problems, entries, compared = check(args.reference, rustmc)
    where = f"rustmc {rustmc.__version__} at {Path(rustmc.__file__).parent}"
    if problems:
        for problem in problems:
            print(problem.replace("\n", "\n    "), file=sys.stderr)
        print(f"\n{len(problems)} problem(s) in {args.reference}, checked against {where}", file=sys.stderr)
        return 1
    print(f"ok: {entries} of {len(rustmc.__all__)} public names have an entry, {compared} signatures match {where}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
