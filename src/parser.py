from __future__ import annotations
import ast as py_ast
from collections import Counter
import hashlib
from pathlib import Path
import re
from typing import Any

try:
    from tree_sitter import Parser as TSParser
    from tree_sitter_language_pack import get_language as ts_get_language
    HAS_TREESITTER = True
except Exception:
    HAS_TREESITTER = False

BRANCH_NODES = {
    "if_statement", "elif_clause", "for_statement", "for_in_statement",
    "while_statement", "switch_statement", "match_statement", "case_clause",
    "try_statement", "except_clause", "catch_clause", "conditional_expression",
    "binary_expression", "boolean_operator", "if_expression", "match_expression",
}

FUNC_NODES = {
    "function_definition", "function_declaration", "method_definition",
    "method_declaration", "function_item", "arrow_function",
}

CLASS_NODES = {
    "class_definition", "class_declaration", "struct_item", "impl_item",
    "interface_declaration", "type_declaration", "trait_item", "enum_item",
}

IMPORT_NODES = {
    "import_statement", "import_from_statement", "import_declaration",
    "use_declaration", "preproc_include", "using_directive",
}

CALL_NODES = {"call", "call_expression", "invocation_expression"}

ENTRYPOINT_HINTS = (
    "main.py", "app.py", "cli.py", "server.py", "__main__.py", "wsgi.py", "asgi.py",
    "index.ts", "index.js", "main.ts", "main.js", "server.ts", "app.ts",
    "main.go", "main.rs", "lib.rs", "program.cs",
)


class CodeParser:
    """Extracts a lightweight multi-language AST summary (imports, symbols, calls, complexity)."""

    def __init__(self) -> None:
        self._parsers: dict[str, Any] = {}

    def _get_ts_parser(self, language: str) -> Any | None:
        if not HAS_TREESITTER:
            return None
        if language in self._parsers:
            return self._parsers[language]
        try:
            # Parser(get_language(...)) ensures standard tree_sitter.Node across 0.x & 1.x
            parser = TSParser(ts_get_language(language))
            self._parsers[language] = parser
            return parser
        except Exception:
            self._parsers[language] = None
            return None

    def parse_repo(
        self,
        selected_files: list[tuple[str, Path, str]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
        file_records: list[dict[str, Any]] = []
        all_symbols: list[dict[str, Any]] = []
        lang_loc: Counter[str] = Counter()

        for rel_path, abs_path, language in selected_files:
            raw_bytes = abs_path.read_bytes()
            text = raw_bytes.decode("utf-8", errors="ignore")
            content_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
            loc = sum(1 for ln in text.splitlines() if ln.strip())
            lang_loc[language] += loc

            parsed = self._parse_file(rel_path, raw_bytes, text, language)
            is_ep = self._detect_entrypoint(rel_path, text, parsed["symbols"])

            file_records.append({
                "rel_path": rel_path,
                "language": language,
                "loc": loc,
                "complexity": parsed["complexity"],
                "is_entrypoint": is_ep,
                "centrality": 0.0,
                "imports": parsed["imports"][:40],
                "content_hash": content_hash,
            })
            all_symbols.extend(parsed["symbols"])

        self._compute_centrality(file_records)
        return file_records, all_symbols, dict(lang_loc)

    def _parse_file(self, rel_path: str, raw_bytes: bytes, text: str, language: str) -> dict[str, Any]:
        parser = self._get_ts_parser(language)
        if parser is not None:
            return self._parse_with_treesitter(parser, rel_path, raw_bytes)
        if language == "python":
            return self._parse_python_stdlib(rel_path, text)
        return self._parse_regex_fallback(rel_path, text)

    def _parse_with_treesitter(self, parser: Any, rel_path: str, raw_bytes: bytes) -> dict[str, Any]:
        tree = parser.parse(raw_bytes)
        root = tree.root_node

        imports: list[str] = []
        symbols: list[dict[str, Any]] = []
        complexity = 1

        stack = [root]
        while stack:
            node = stack.pop()
            ntype = node.type

            if ntype in BRANCH_NODES:
                complexity += 1

            if ntype in IMPORT_NODES:
                snippet = raw_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")
                imports.append(" ".join(snippet.split())[:140])

            elif ntype in CLASS_NODES or ntype in FUNC_NODES:
                name = self._extract_node_name(node, raw_bytes)
                if name:
                    kind = "class" if ntype in CLASS_NODES else "function"
                    sig_raw = raw_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")
                    sig = sig_raw.splitlines()[0].strip()[:140] if sig_raw else name
                    calls = self._extract_calls(node, raw_bytes)[:15]
                    symbols.append({
                        "file_path": rel_path,
                        "name": name,
                        "kind": kind,
                        "line_start": node.start_point[0] + 1,
                        "line_end": node.end_point[0] + 1,
                        "signature": sig,
                        "calls": calls,
                    })

            for child in reversed(node.children):
                stack.append(child)

        return {"imports": imports, "symbols": symbols[:80], "complexity": complexity}

    @staticmethod
    def _extract_node_name(node: Any, raw_bytes: bytes) -> str | None:
        name_node = node.child_by_field_name("name")
        if name_node is not None:
            return raw_bytes[name_node.start_byte:name_node.end_byte].decode("utf-8", errors="ignore")
        for child in node.children:
            if child.type in ("identifier", "type_identifier", "property_identifier"):
                return raw_bytes[child.start_byte:child.end_byte].decode("utf-8", errors="ignore")
        return None

    @staticmethod
    def _extract_calls(func_node: Any, raw_bytes: bytes) -> list[str]:
        calls: list[str] = []
        seen: set[str] = set()
        stack = list(func_node.children)
        while stack and len(calls) < 15:
            n = stack.pop()
            if n.type in CALL_NODES and n.children:
                fn_node = n.child_by_field_name("function") or n.children[0]
                txt = raw_bytes[fn_node.start_byte:fn_node.end_byte].decode("utf-8", errors="ignore").strip()
                txt = txt.split("(")[0].strip()[:60]
                if txt and txt not in seen:
                    seen.add(txt)
                    calls.append(txt)
            stack.extend(n.children)
        return calls

    @staticmethod
    def _parse_python_stdlib(rel_path: str, text: str) -> dict[str, Any]:
        imports: list[str] = []
        symbols: list[dict[str, Any]] = []
        complexity = 1
        try:
            tree = py_ast.parse(text)
        except SyntaxError:
            return {"imports": imports, "symbols": symbols, "complexity": complexity}

        lines = text.splitlines()
        for node in py_ast.walk(tree):
            if isinstance(node, (py_ast.If, py_ast.For, py_ast.While, py_ast.Try, py_ast.Match)):
                complexity += 1
            elif isinstance(node, py_ast.Import):
                imports.extend(a.name for a in node.names)
            elif isinstance(node, py_ast.ImportFrom) and node.module:
                imports.append(node.module)
            elif isinstance(node, (py_ast.FunctionDef, py_ast.AsyncFunctionDef, py_ast.ClassDef)):
                kind = "class" if isinstance(node, py_ast.ClassDef) else "function"
                line_start = getattr(node, "lineno", 1)
                line_end = getattr(node, "end_lineno", line_start)
                sig = lines[line_start - 1].strip()[:140] if line_start <= len(lines) else node.name
                calls = []
                for sub in py_ast.walk(node):
                    if isinstance(sub, py_ast.Call):
                        if isinstance(sub.func, py_ast.Name):
                            calls.append(sub.func.id)
                        elif isinstance(sub.func, py_ast.Attribute):
                            calls.append(sub.func.attr)
                symbols.append({
                    "file_path": rel_path,
                    "name": node.name,
                    "kind": kind,
                    "line_start": line_start,
                    "line_end": line_end,
                    "signature": sig,
                    "calls": list(dict.fromkeys(calls))[:15],
                })
        return {"imports": imports, "symbols": symbols[:80], "complexity": complexity}

    @staticmethod
    def _parse_regex_fallback(rel_path: str, text: str) -> dict[str, Any]:
        imports = re.findall(r"^(?:import|from|use|#include)\s+[^\n;]+", text, flags=re.M)
        symbols = []
        for i, line in enumerate(text.splitlines(), 1):
            m = re.match(r"^\s*(?:export\s+)?(?:async\s+)?(?:def|func|fn|function|class|struct|interface)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
            if m:
                kind = "class" if any(k in line for k in ("class ", "struct ", "interface ")) else "function"
                symbols.append({
                    "file_path": rel_path,
                    "name": m.group(1),
                    "kind": kind,
                    "line_start": i,
                    "line_end": i,
                    "signature": line.strip()[:140],
                    "calls": [],
                })
        complexity = 1 + len(re.findall(r"\b(if|for|while|switch|match|catch|except)\b", text))
        return {"imports": imports[:40], "symbols": symbols[:80], "complexity": complexity}

    @staticmethod
    def _detect_entrypoint(rel_path: str, text: str, symbols: list[dict[str, Any]]) -> bool:
        low = rel_path.lower()
        if low.endswith(ENTRYPOINT_HINTS) or "/cmd/" in f"/{low}":
            return True
        if 'if __name__ == "__main__"' in text or "if __name__ == '__main__'" in text:
            return True
        if any(s["name"] in ("main", "cli", "create_app") for s in symbols):
            return True
        return False

    @staticmethod
    def _compute_centrality(files: list[dict[str, Any]]) -> None:
        stem_map = {f["rel_path"]: Path(f["rel_path"]).stem for f in files}
        in_degree: Counter[str] = Counter()
        for src in files:
            imp_blob = " ".join(src["imports"])
            for target_path, stem in stem_map.items():
                if target_path == src["rel_path"] or len(stem) < 3 or stem in ("__init__", "index"):
                    continue
                if re.search(rf"\b{re.escape(stem)}\b", imp_blob):
                    in_degree[target_path] += 1
        max_deg = max(in_degree.values(), default=1)
        for f in files:
            f["centrality"] = round(in_degree[f["rel_path"]] / max_deg, 3)
