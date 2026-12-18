"""Local preflight for the account's REGULAR Fast Expression simulations."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import re
import sys


from brain_data import OUTPUT
OPERATORS = OUTPUT / "base-factor-catalog-20261115/is-baseline-20261116/operators.json"
FIELDS = OUTPUT / "level1-expansion-20261129/field-inventory.json"
FIELD_SCOPE = {"instrumentType": "EQUITY", "region": "USA", "universe": "TOP3000", "delay": 1}
LIMIT = 64
# These names were rejected as reserved by the platform even though they are
# absent from the current field directory (12-05 independent Idea receipts).
EXTRA_RESERVED = {"acquired_goodwill", "keep", "tail", "delta", "step"}
LITERALS = {"true", "false", "True", "False", "NaN", "nan"}
NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
IDENT = r"[A-Za-z_]\w*"
TOKEN = re.compile(rf'(?P<string>"[^"\n]*"|\x27[^\x27\n]*\x27)|(?P<number>{NUMBER})|'
                   rf'(?P<name>{IDENT})|&&|\|\||>=|<=|==|!=|\S')
PRECEDENCE = {"||": 1, "&&": 2, "==": 3, "!=": 3, ">": 4, "<": 4,
              ">=": 4, "<=": 4, "+": 5, "-": 5, "*": 6, "/": 6, "^": 7}
SYMBOLS = set(PRECEDENCE) | {"!", "?"}
PREFIX = {"(", "=", ";", ",", ":", *SYMBOLS}
GROUP_ARG = {"group_rank": 1, "group_neutralize": 1, "group_scale": 1,
             "group_zscore": 1, "group_backfill": 1, "group_mean": 2}
VECTOR_OPS = {"vec_avg", "vec_sum"}
MATRIX_OPS = {"rank", "quantile", "zscore", "normalize", "scale", "winsorize",
              *GROUP_ARG}
ARITHMETIC = {"add", "subtract", "multiply", "divide", "power", "signed_power",
              "abs", "reverse", "sqrt", "log", "max", "min", "inverse", "sign"}


@lru_cache(maxsize=1)
def operator_names():
    rows = json.loads(OPERATORS.read_text(encoding="utf-8-sig"))["body"]
    return frozenset(row["name"] for row in rows if "REGULAR" in row["scope"])


@lru_cache(maxsize=1)
def field_types():
    rows = json.loads(FIELDS.read_text(encoding="utf-8-sig"))["fields"]
    return {name: row["type"] for name, row in rows.items()}


def tokens(code):
    return list(TOKEN.finditer(code))


@lru_cache(maxsize=8192)
def input_names(code):
    """Direct inputs, excluding functions, strings, local names and named arguments."""
    parts = tokens(code)
    assigned = {t[0] for i, t in enumerate(parts[:-1]) if parts[i+1][0] == '='}
    return frozenset(t[0] for i, t in enumerate(parts) if t.lastgroup == 'name'
                     and t[0] not in assigned and t[0] not in LITERALS
                     and (i+1 == len(parts) or parts[i+1][0] != '('))


def lookup_retry(receipt):
    import time
    retry = (receipt.get('headers') or {}).get('retry-after')
    return time.time() + max(60, float(retry or 0))


def field_batch(ready, jobs, active, measured, lookup=None):
    """Use one simulation for each shared unconfirmed input while independent requests proceed."""
    verified = set(measured)
    running, errors = set(), {}
    for row in jobs:
        req = row.get('request') or {}
        universe = req.get('settings', {}).get('universe')
        if row['state'] == 'failed':
            message = row.get('disposition') or ''
            match = re.search(r'Attempted to use unknown variable "([A-Za-z_]\w*)"', message)
            if match:
                errors[universe, match[1]] = (row['id'], message)
        elif row['state'] == 'complete' or row['state'] in active:
            target = verified if row['state'] == 'complete' else running
            target.update((universe, name) for name in input_names(req.get('regular', '')))
    batch, changed, catalog = [], [], {}
    for job in ready:
        req = job['request']
        universe = req['settings']['universe']
        inputs = {(universe, name) for name in input_names(req['regular'])}
        conflict = next((errors[k] for k in sorted(inputs) if k in errors), None)
        if conflict:
            source, message = conflict
            job.update(state='invalid_formula', disposition=message, fieldErrorSource=source,
                       formulaPreflight=dict(errors=[issue(req['regular'], 'unknown_field', message)]))
            changed.append(job)
            continue
        unseen = inputs - verified
        if unseen.intersection(running):
            continue
        scoped = all(req['settings'].get(k) == v for k, v in FIELD_SCOPE.items())
        missing = sorted(name for _, name in unseen if name not in field_types()) if scoped and lookup else []
        for name in missing:
            if name not in catalog:
                catalog[name] = lookup('/data-fields/' + name)
            receipt = catalog[name]
            body = receipt.get('body')
            if receipt.get('status') == 200 and isinstance(body, dict) and body.get('id') == name:
                continue
            job['fieldLookup'] = receipt
            if receipt.get('status') == 404:
                message = f'字段 {name} 未在本地目录中精确匹配，平台单字段查询返回 404'
                job.update(state='invalid_formula', disposition=message,
                           formulaPreflight=dict(errors=[issue(req['regular'], 'unknown_field', message)]))
            else:
                job['fieldAttempts'] = job.get('fieldAttempts', 0) + 1
                if job['fieldAttempts'] >= 3:
                    job.update(state='field_review', disposition=f'字段 {name} 连续三次未获明确回执，保留待核')
                else:
                    job['dispatchDue'] = lookup_retry(receipt)
            changed.append(job)
            break
        else:
            batch.append(job)
            running.update(unseen)
    return batch, changed


def signed_literal(items, i):
    return (items[i][0] in {"+", "-"} and (i == 0 or items[i-1][0] in PREFIX)
            and i + 1 < len(items) and items[i+1].lastgroup == "number")


def count_tokens(items):
    return sum(bool((item.lastgroup == "name" and i + 1 < len(items) and items[i+1][0] == "(")
                    or (item[0] in SYMBOLS and not signed_literal(items, i)))
               for i, item in enumerate(items))


def operator_count(code):
    return count_tokens(tokens(code))


def issue(code, category, message, token=None):
    result = {"category": category, "message": message}
    if token is not None:
        start = token.start()
        result.update(line=code.count("\n", 0, start) + 1,
                      column=start - code.rfind("\n", 0, start),
                      start=start, end=token.end())
    return result


@dataclass
class Value:
    kind: str | None
    token: re.Match


class UnparsedExpression(Exception):
    pass


class Types:
    """Infer only definite Group, Vector and numeric input mismatches."""

    def __init__(self, code, items, fields, verify_units):
        self.code, self.items, self.fields = code, items, fields
        self.verify_units = verify_units
        self.i = 0
        self.variables = {}
        self.declared = {}
        self.used = set()
        self.issues = []

    def peek(self, offset=0):
        i = self.i + offset
        return self.items[i][0] if i < len(self.items) else None

    def take(self, expected=None):
        if self.peek() is None or expected is not None and self.peek() != expected:
            raise UnparsedExpression()
        token = self.items[self.i]
        self.i += 1
        return token

    def report(self, token, message, category="type"):
        self.issues.append(issue(self.code, category, message, token))

    def numeric(self, value, name, *, arithmetic=False):
        if arithmetic and self.verify_units and value.kind == "GROUP":
            self.report(value.token, f"{name} requires numeric input, found a GROUP expression")
        elif value.kind == "VECTOR":
            self.report(value.token, f"{name} requires a single value per stock/day; "
                         "reduce the VECTOR using vec_avg or vec_sum first")

    def call(self, name, token, args, kwargs):
        # Named argument labels do not count as variable reads.
        if name == "kth_element" and "k" not in kwargs:
            self.report(token, "kth_element requires a named k argument, e.g. kth_element(x, 14, k=2)",
                        "missing_argument")
        if name in VECTOR_OPS:
            arg = args[0] if args else kwargs.get("x")
            if arg and arg.kind in {"VALUE", "GROUP"}:
                self.report(arg.token, f"{name} requires VECTOR input, found {arg.kind}")
            return Value("VALUE", token)
        if name == "densify":
            arg = args[0] if args else kwargs.get("x")
            if self.verify_units and arg and arg.kind == "VALUE":
                self.report(arg.token, "densify requires GROUP input, found a numeric expression")
            return Value("GROUP", token)
        if name == "bucket":
            # bucket is intended to produce groups; some argument combinations
            # return a non-group unit on BRAIN. The local catalog cannot decide.
            return Value(None, token)
        if name == "if_else":
            branches = args[1:3]
            kinds = {v.kind for v in branches if v.kind != "NAN"}
            return Value(kinds.pop() if len(branches) == 2 and len(kinds) == 1 else None, token)
        if name in GROUP_ARG:
            index = GROUP_ARG[name]
            group = args[index] if len(args) > index else kwargs.get("group")
            if group and group.kind in {"VALUE", "VECTOR"} and self.verify_units:
                self.report(group.token, f"{name} argument {index + 1} requires GROUP, found {group.kind}")
            if args:
                self.numeric(args[0], name)
            return Value("VALUE", token)
        if name in MATRIX_OPS or name.startswith("ts_") and name in operator_names():
            if args:
                self.numeric(args[0], name)
            return Value("VALUE" if args and args[0].kind == "VALUE" else None, token)
        if name in ARITHMETIC:
            for arg in args:
                self.numeric(arg, name, arithmetic=True)
            return Value("VALUE" if all(a.kind in {"VALUE", "NAN"} for a in args) else None, token)
        if name in {"is_nan", "and", "or", "not", "equal", "not_equal", "less",
                    "less_equal", "greater", "greater_equal"}:
            return Value("VALUE", token)
        return Value(None, token)

    def expression(self, minimum=0):
        token = self.take()
        name = token[0]
        if name == "(":
            value = self.expression()
            self.take(")")
        elif name in {"+", "-", "!"}:
            value = self.expression(8)
            if name in {"+", "-"}:
                self.numeric(value, name, arithmetic=True)
            value = Value(value.kind, token)
        elif token.lastgroup == "number":
            value = Value("VALUE", token)
        elif token.lastgroup == "string":
            value = Value(None, token)
        elif token.lastgroup == "name":
            if self.peek() == "(":
                self.take("(")
                args, kwargs = [], {}
                while self.peek() != ")":
                    if self.peek(1) == "=":
                        key = self.take()[0]
                        self.take("=")
                        kwargs[key] = self.expression()
                    else:
                        args.append(self.expression())
                    if self.peek() != ",":
                        break
                    self.take(",")
                self.take(")")
                value = self.call(name, token, args, kwargs)
            else:
                self.used.add(name)
                kind = self.variables.get(name)
                if name not in self.variables:
                    kind = self.fields.get(name)
                    if kind == "MATRIX" or name in LITERALS - {"NaN", "nan"}:
                        kind = "VALUE"
                    elif name in {"NaN", "nan"}:
                        kind = "NAN"
                value = Value(kind, token)
        else:
            raise UnparsedExpression()
        while (op := self.peek()) in PRECEDENCE and PRECEDENCE[op] >= minimum:
            self.take()
            rhs = self.expression(PRECEDENCE[op] + (op != "^"))
            if op in {"+", "-", "*", "/", "^"}:
                self.numeric(value, op, arithmetic=True)
                self.numeric(rhs, op, arithmetic=True)
                kind = "VALUE" if value.kind in {"VALUE", "NAN"} and rhs.kind in {"VALUE", "NAN"} else None
            else:
                kind = "VALUE"
            value = Value(kind, value.token)
        if minimum == 0 and self.peek() == "?":
            self.take("?")
            yes = self.expression()
            self.take(":")
            no = self.expression()
            kinds = {v.kind for v in (yes, no) if v.kind != "NAN"}
            value = Value(kinds.pop() if len(kinds) == 1 else None, token)
        return value

    def run(self):
        while self.peek() is not None:
            if self.peek(1) == "=":
                key = self.take()
                self.take("=")
                value = self.expression()
                self.declared[key[0]] = key
                self.variables[key[0]] = value.kind
            else:
                self.expression()
            if self.peek() is not None:
                self.take(";")
        for name, token in self.declared.items():
            if name not in self.used:
                self.report(token, f"Unused variable {name!r}; remove it or use its value", "unused_variable")
        return self.issues


def inspect_request(request):
    """Return count and actionable local errors; leave undetermined types to BRAIN."""
    if not isinstance(request, dict):
        return {"operatorCount": None, "errors": []}
    settings = request.get("settings") or {}
    if request.get("type") != "REGULAR" or settings.get("language") != "FASTEXPR":
        return {"operatorCount": None, "errors": []}
    code = request.get("regular")
    if not isinstance(code, str) or not code.strip():
        return {"operatorCount": 0, "errors": [issue("", "empty_formula", "Empty REGULAR formula")]}
    items = tokens(code)
    count = count_tokens(items)
    errors = []
    if count > LIMIT:
        errors.append(issue(code, "operator_limit", f"Formula has {count} operators; BRAIN limit is {LIMIT}"))
    ops = operator_names()
    scoped = all(settings.get(k) == v for k, v in FIELD_SCOPE.items())
    fields = field_types() if scoped else {}
    reserved = ops | fields.keys() | EXTRA_RESERVED | LITERALS
    opened = []
    assigned = set()
    for i, token in enumerate(items):
        if token[0] == "(":
            opened.append(token)
        elif token[0] == ")":
            if opened:
                opened.pop()
            else:
                errors.append(issue(code, "parenthesis", "Closing parenthesis has no matching '('", token))
        elif token.lastgroup == "number" and "e" in token[0].lower():
            errors.append(issue(code, "number_format", f"Write {token[0]!r} in ordinary decimal notation", token))
        if token.lastgroup != "name" or i + 1 >= len(items):
            continue
        if items[i+1][0] == "(" and token[0] not in ops:
            errors.append(issue(code, "unknown_operator", f"Operator {token[0]!r} is absent "
                                "from the account's REGULAR operator catalog", token))
        elif items[i+1][0] == "=" and (i == 0 or items[i-1][0] == ";"):
            if token[0] in reserved:
                errors.append(issue(code, "reserved_variable", f"Reserved variable name {token[0]!r}; "
                                    "rename the local variable", token))
            if token[0] in assigned:
                errors.append(issue(code, "redefined_variable", f"Local variable {token[0]!r} is assigned twice", token))
            assigned.add(token[0])
    for token in opened:
        errors.append(issue(code, "parenthesis", "Opening parenthesis has no matching ')'", token))
    try:
        errors.extend(Types(code, items, fields, settings.get("unitHandling") == "VERIFY").run())
    except UnparsedExpression:
        # An unfamiliar expression form does not establish a type or unused-variable error.
        pass
    result = {"operatorCount": count, "errors": errors}
    if scoped and (missing := input_names(code) - fields.keys()):
        result['unlistedFields'] = sorted(missing)
    return result


def describe(errors):
    return "; ".join(f"line {e['line']}, column {e['column']}: {e['message']}"
                     if "line" in e else e["message"] for e in errors)


def validate_request(request):
    result = inspect_request(request)
    if result["errors"]:
        raise ValueError(describe(result["errors"]))
    return result["operatorCount"]


def local_rejection(request):
    result = inspect_request(request)
    if not result["errors"]:
        return None
    return {"at": datetime.now(timezone.utc).isoformat(), "path": "/simulations",
            "status": 422, "headers": {}, "localPreflight": True,
            "body": {"status": "LOCAL_FORMULA_ERROR", "message": describe(result["errors"]), **result}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", nargs="?", type=Path, help="final simulation request JSON; otherwise read stdin")
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8-sig") if args.request else sys.stdin.read())
    result = inspect_request(request)
    print(json.dumps(result, ensure_ascii=False))
    return int(bool(result["errors"]))


if __name__ == "__main__":
    sys.exit(main())
