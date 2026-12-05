from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#1B2A4A")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
ACCENT = colors.HexColor("#0F766E")
LIGHT_BG = colors.HexColor("#F1F5F9")
ROW_ALT = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")

INLINE_MATH_RE = re.compile(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$|(?<!\\)\$(.+?)(?<!\\)\$", re.DOTALL)
LATEX_PARENS_RE = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", re.DOTALL)

# Replace Unicode glyphs unsupported by standard WinAnsi Helvetica so .notdef boxes never appear
WINANSI_REPLACEMENTS = {
    "\u200b": "",   # zero-width space
    "\u200c": "",   # zero-width non-joiner
    "\u200d": "",   # zero-width joiner
    "\ufeff": "",   # BOM
    "\u00a0": " ",  # non-breaking space
    "\u2192": "->",
    "\u2190": "<-",
    "\u2194": "<->",
    "\u2265": ">=",
    "\u2264": "<=",
    "\u2260": "!=",
    "\u2713": "[ok]",
    "\u2714": "[ok]",
    "\u2717": "[x]",
    "\u2718": "[x]",
}


def _clean_text(value: Any) -> str:
    text = str(value if value is not None else "")
    for bad, good in WINANSI_REPLACEMENTS.items():
        text = text.replace(bad, good)
    text = INLINE_MATH_RE.sub(lambda match: match.group(1) or match.group(2) or "", text)
    text = LATEX_PARENS_RE.sub(lambda match: match.group(1) or match.group(2) or "", text)
    text = text.replace("`", "")
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"\1", text, flags=re.DOTALL)
    return text.strip()


def _esc(value: Any) -> str:
    # No &#8203; injection — Helvetica/WinAnsi renders U+200B as a visible box
    escaped = escape(_clean_text(value))
    return escaped.replace("\n", "<br/>")


def _paragraph(value: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_esc(value), style)


def _paragraphs(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    if value is None:
        return []
    return [part.strip() for part in re.split(r"\n\s*\n", str(value)) if part.strip()]


def _items(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    if value is None:
        return []
    text = str(value).strip()
    return [text] if text else []


def _first_sentence(text: str, max_chars: int = 240) -> str:
    """Return a clean, complete opening sentence without mid-word '...' truncation."""
    cleaned = re.sub(r"\s+", " ", _clean_text(text)).strip()
    if not cleaned:
        return "Not provided."
    # Split only on a sentence period followed by whitespace + uppercase letter (avoids .py / e.g. / rbi.org.in)
    parts = re.split(r"(?<!e\.g)(?<!i\.e)\.\s+(?=[A-Z])", cleaned, maxsplit=1)
    first = parts[0].rstrip(".")
    if len(first) > max_chars and "; " in first:
        lead_clause = first.split("; ", 1)[0].rstrip(".")
        if len(lead_clause) >= 70:
            first = lead_clause
    return f"{first}."


def _bullet(value: Any, style: ParagraphStyle, lead: str | None = None) -> Paragraph:
    raw = str(value if value is not None else "").strip()
    raw = re.sub(r"^\s*[-*•]\s*", "", raw)

    if lead is not None:
        heading = _clean_text(lead).rstrip(":")
        body = _clean_text(raw)
        return Paragraph(f"&#8226; <b>{_esc(heading)}:</b> {_esc(body)}", style)

    bold_lead = re.match(r"^\*\*(.+?)\*\*:?\s*(.*)$", raw, re.DOTALL)
    if bold_lead:
        heading = _clean_text(bold_lead.group(1)).rstrip(":")
        body = _clean_text(bold_lead.group(2))
        if body:
            return Paragraph(f"&#8226; <b>{_esc(heading)}:</b> {_esc(body)}", style)
        return Paragraph(f"&#8226; <b>{_esc(heading)}</b>", style)

    cleaned = _clean_text(raw)
    label_match = re.match(r"^([^:\n]{3,65}):\s+(.+)$", cleaned, re.DOTALL)
    if label_match and "/" not in label_match.group(1):
        heading = label_match.group(1).strip()
        body = label_match.group(2).strip()
        return Paragraph(f"&#8226; <b>{_esc(heading)}:</b> {_esc(body)}", style)

    return Paragraph(f"&#8226; {_esc(cleaned)}", style)


def _winner_label(key: str, repo_a_id: str, repo_b_id: str) -> str:
    if key == "repo_a":
        return repo_a_id
    if key == "repo_b":
        return repo_b_id
    return "TIE"


def _winner_for_dimension(
    verdict: dict[str, Any],
    dimension: str,
    fallback_field: str,
    repo_a_id: str,
    repo_b_id: str,
) -> str:
    winners = verdict.get("category_winners") or {}
    key = winners.get(dimension, verdict.get(fallback_field, "tie"))
    return _winner_label(key, repo_a_id, repo_b_id)


def _table_widths(doc: SimpleDocTemplate, weights: tuple[float, ...]) -> list[float]:
    total = sum(weights)
    widths = [doc.width * weight / total for weight in weights]
    widths[-1] = doc.width - sum(widths[:-1])
    return widths


def _table_style(header_color: colors.Color = SLATE) -> TableStyle:
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_color),
        ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
        ("VALIGN", (0, 1), (-1, -1), "TOP"),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ])


def _repo_rollup(repo: dict[str, Any]) -> dict[str, Any]:
    rollup = repo.get("rollup")
    return rollup if isinstance(rollup, dict) else {}


def _rollup_text(rollup: dict[str, Any], key: str, fallback: str = "Not provided.") -> str:
    value = rollup.get(key)
    if value is None or value == "":
        return str(rollup.get("core_purpose") or fallback)
    return str(value)


def _stack_text(rollup: dict[str, Any]) -> str:
    stack = rollup.get("tech_stack") or []
    if isinstance(stack, (list, tuple)):
        return ", ".join(str(item) for item in stack)
    return str(stack)


def _profile_use_case(rollup: dict[str, Any]) -> str:
    use_case = _rollup_text(rollup, "real_world_usecase")
    target_users = rollup.get("target_users")
    if target_users:
        use_case += f" Target users: {target_users}"
    return use_case


def _profile_architecture(rollup: dict[str, Any]) -> str:
    architecture = _rollup_text(rollup, "architecture_overview")
    stack = _stack_text(rollup)
    if stack:
        architecture += f" Technology stack: {stack}."
    modules = rollup.get("core_modules") or []
    if isinstance(modules, list) and modules:
        module_names = []
        for module in modules:
            if isinstance(module, dict) and module.get("file"):
                degree = module.get("in_degree")
                if degree is not None:
                    unit = "file" if degree == 1 else "files"
                    suffix = f" (imported by {degree} {unit})"
                else:
                    suffix = ""
                module_names.append(f"{module['file']}{suffix}")
        if module_names:
            architecture += f" Core modules: {', '.join(module_names)}."
    return architecture


def _coverage(repo: dict[str, Any]) -> str:
    languages = repo.get("languages") or {}
    language_loc = ", ".join(
        f"{name}: {loc:,} LOC"
        for name, loc in sorted(languages.items(), key=lambda item: (-item[1], item[0]))
    )
    coverage = (
        f"{repo.get('analyzed_files', 0)}/{repo.get('total_files_found', 0)} files | "
        f"{repo.get('total_loc', 0):,} LOC | branch: {repo.get('branch', 'unknown')}"
    )
    if language_loc:
        coverage += f" ({language_loc})"
    return coverage


def _engineering_signal(repo: dict[str, Any]) -> str:
    rollup = _repo_rollup(repo)
    signals = rollup.get("production_signals") or {}
    if not isinstance(signals, dict):
        return "Production signals unavailable."
    test_files = signals.get("test_file_count", "not reported")
    assertions = signals.get("test_assertion_count", "not reported")
    infrastructure = signals.get("infrastructure") or {}
    if isinstance(infrastructure, dict):
        enabled = [name.replace("_", " ") for name, present in infrastructure.items() if present]
        infra_text = ", ".join(enabled) if enabled else "no CI/container markers"
    else:
        infra_text = "infrastructure markers unavailable"
    return f"{test_files} test files, {assertions} assertions; {infra_text}"


def _executive_summary(
    repo_a: dict[str, Any],
    repo_b: dict[str, Any],
    verdict: dict[str, Any],
    styles: dict[str, ParagraphStyle],
) -> list[Paragraph]:
    repo_a_id = str(repo_a["repo_id"])
    repo_b_id = str(repo_b["repo_id"])
    rationale = _paragraphs(verdict.get("verdict_rationale"))
    summary: list[Paragraph] = []
    for idx, text in enumerate(rationale):
        lead = "Comparative verdict" if idx == 0 else "Key trade-offs"
        summary.append(Paragraph(f"<b>{lead}:</b> {_esc(text)}", styles["body"]))

    summary.append(Paragraph(
        f"<b>Engineering rigor &amp; scope:</b> {_esc(repo_a_id)} ({_esc(_engineering_signal(repo_a))}) vs. "
        f"{_esc(repo_b_id)} ({_esc(_engineering_signal(repo_b))}).",
        styles["body"],
    ))
    return summary


def _score_rows(
    repo_a: dict[str, Any],
    repo_b: dict[str, Any],
    verdict: dict[str, Any],
    styles: dict[str, ParagraphStyle],
) -> list[list[Paragraph]]:
    repo_a_id, repo_b_id = str(repo_a["repo_id"]), str(repo_b["repo_id"])
    scores = verdict.get("scores") or {}
    scores_a = scores.get("repo_a") or {}
    scores_b = scores.get("repo_b") or {}
    categories = [
        ("Real-World Usecase & Impact", "usecase_impact", "winner_usecase"),
        ("Technical Implementation", "technical_implementation", "winner_technical"),
        ("Code Quality & Maintainability", "code_quality", "winner_code_quality"),
        ("Evidence & Citation Rigor", "evidence_rigor", "winner_evidence_rigor"),
    ]
    rows = [[
        _paragraph("Criterion (1-10)", styles["table_header"]),
        _paragraph(repo_a_id, styles["table_header_center"]),
        _paragraph(repo_b_id, styles["table_header_center"]),
        _paragraph("Winner", styles["table_header"]),
    ]]
    for label, dimension, fallback in categories:
        rows.append([
            _paragraph(label, styles["table_body"]),
            _paragraph(scores_a.get(dimension, "-"), styles["score"]),
            _paragraph(scores_b.get(dimension, "-"), styles["score"]),
            _paragraph(
                _winner_for_dimension(verdict, dimension, fallback, repo_a_id, repo_b_id),
                styles["table_body"],
            ),
        ])
    rows.append([
        _paragraph("TOTAL (out of 40)", styles["table_body_bold"]),
        _paragraph(scores_a.get("total", "-"), styles["score_bold"]),
        _paragraph(scores_b.get("total", "-"), styles["score_bold"]),
        _paragraph(
            _winner_label(verdict.get("winner_overall", "tie"), repo_a_id, repo_b_id),
            styles["table_body_bold"],
        ),
    ])
    return rows


def _profile_section(
    story: list[Any],
    repo_label: str,
    repo: dict[str, Any],
    styles: dict[str, ParagraphStyle],
) -> None:
    rollup = _repo_rollup(repo)
    languages = repo.get("languages") or {}
    language_loc = ", ".join(
        f"{name}: {loc:,} LOC"
        for name, loc in sorted(languages.items(), key=lambda item: (-item[1], item[0]))
    )
    heading = f"{repo_label} — {repo['repo_id']} (branch: {repo.get('branch', 'unknown')})"
    story.append(Paragraph(_esc(heading), styles["h2"]))
    stats = (
        f"Files analyzed: {repo.get('analyzed_files', 0)} / {repo.get('total_files_found', 0)}"
        f" | Total LOC: {repo.get('total_loc', 0):,}"
    )
    if language_loc:
        stats += f" | {language_loc}"
    story.append(_paragraph(stats, styles["meta"]))

    story.append(Paragraph("Use case", styles["h3"]))
    story.append(_paragraph(_profile_use_case(rollup), styles["body"]))

    story.append(Paragraph("Architecture", styles["h3"]))
    story.append(_paragraph(_profile_architecture(rollup), styles["body"]))

    for section_title, key in (
        ("Strengths", "notable_strengths"),
        ("Risks", "technical_gaps_or_risks"),
    ):
        story.append(Paragraph(section_title, styles["h3"]))
        items = _items(rollup.get(key))
        if not items:
            items = ["No details were provided in the repository rollup."]
        story.extend(_bullet(item, styles["bullet"]) for item in items)


def _score_description(
    verdict: dict[str, Any],
    repo_a_id: str,
    repo_b_id: str,
    dimension: str,
    fallback: str,
    label: str,
) -> str:
    scores = verdict.get("scores") or {}
    scores_a = scores.get("repo_a") or {}
    scores_b = scores.get("repo_b") or {}
    winner = _winner_for_dimension(verdict, dimension, fallback, repo_a_id, repo_b_id)
    score_a = scores_a.get(dimension, "-")
    score_b = scores_b.get(dimension, "-")
    if winner == "TIE":
        return f"Tied on {label} ({score_a} vs {score_b})."
    return f"{winner} won {label} ({score_a} vs {score_b})."


def generate_pdf_report(
    output_path: Path,
    repo_a: dict[str, Any],
    repo_b: dict[str, Any],
    turns: list[dict[str, Any]],
    verdict: dict[str, Any],
    telemetry: dict[str, Any],
) -> Path:
    _ = (turns, telemetry)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = {
        "title": ParagraphStyle(
            "ReportTitle",
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=22,
            textColor=NAVY,
            spaceAfter=2,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.5,
            textColor=MUTED,
            spaceAfter=4,
        ),
        "h1": ParagraphStyle(
            "ReportH1",
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16.5,
            textColor=NAVY,
            spaceBefore=9,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "ReportH2",
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=ACCENT,
            spaceBefore=7,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "ReportH3",
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=NAVY,
            spaceBefore=4,
            spaceAfter=2,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "ReportBody",
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.8,
            textColor=SLATE,
            spaceAfter=4,
            splitLongWords=1,
        ),
        "meta": ParagraphStyle(
            "ReportMeta",
            fontName="Helvetica",
            fontSize=7.8,
            leading=10.5,
            textColor=MUTED,
            spaceAfter=3,
            splitLongWords=1,
        ),
        "bullet": ParagraphStyle(
            "ReportBullet",
            fontName="Helvetica",
            fontSize=8.3,
            leading=11.4,
            textColor=SLATE,
            leftIndent=11,
            firstLineIndent=-9,
            spaceAfter=2.5,
            splitLongWords=1,
        ),
        "banner_header": ParagraphStyle(
            "BannerHeader",
            fontName="Helvetica-Bold",
            fontSize=7.2,
            leading=9.5,
            textColor=colors.white,
            alignment=TA_CENTER,
            splitLongWords=1,
        ),
        "banner_winner": ParagraphStyle(
            "BannerWinner",
            fontName="Helvetica-Bold",
            fontSize=8.2,
            leading=11,
            textColor=NAVY,
            alignment=TA_CENTER,
            splitLongWords=1,
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            fontName="Helvetica-Bold",
            fontSize=7.4,
            leading=9.8,
            textColor=colors.white,
            splitLongWords=1,
        ),
        "table_header_center": ParagraphStyle(
            "TableHeaderCenter",
            fontName="Helvetica-Bold",
            fontSize=7.4,
            leading=9.8,
            textColor=colors.white,
            alignment=TA_CENTER,
            splitLongWords=1,
        ),
        "table_body": ParagraphStyle(
            "TableBody",
            fontName="Helvetica",
            fontSize=7.8,
            leading=10.6,
            textColor=SLATE,
            splitLongWords=1,
        ),
        "table_body_bold": ParagraphStyle(
            "TableBodyBold",
            fontName="Helvetica-Bold",
            fontSize=7.8,
            leading=10.6,
            textColor=NAVY,
            splitLongWords=1,
        ),
        "score": ParagraphStyle(
            "ScoreCell",
            fontName="Helvetica",
            fontSize=8.2,
            leading=11,
            textColor=SLATE,
            alignment=TA_CENTER,
        ),
        "score_bold": ParagraphStyle(
            "ScoreCellBold",
            fontName="Helvetica-Bold",
            fontSize=8.4,
            leading=11.2,
            textColor=NAVY,
            alignment=TA_CENTER,
        ),
    }

    repo_a_id, repo_b_id = str(repo_a["repo_id"]), str(repo_b["repo_id"])
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=13 * mm,
        bottomMargin=14 * mm,
        title=f"RepoDebate Executive Report: {repo_a_id} vs {repo_b_id}",
        author="RepoDebate AI",
    )
    story: list[Any] = []
    generated_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    story.append(Paragraph("RepoDebate AI — Executive Report", styles["title"]))
    story.append(Paragraph(
        f"<b>{_esc(repo_a_id)} vs {_esc(repo_b_id)}</b> &nbsp;|&nbsp; Generated {generated_date}",
        styles["subtitle"],
    ))
    story.append(HRFlowable(width="100%", thickness=1.2, color=NAVY, spaceAfter=6))

    overall_winner = _winner_label(verdict.get("winner_overall", "tie"), repo_a_id, repo_b_id)
    usecase_winner = _winner_for_dimension(
        verdict, "usecase_impact", "winner_usecase", repo_a_id, repo_b_id,
    )
    technical_winner = _winner_for_dimension(
        verdict, "technical_implementation", "winner_technical", repo_a_id, repo_b_id,
    )
    banner = Table(
        [
            [
                _paragraph("OVERALL WINNER", styles["banner_header"]),
                _paragraph("REAL-WORLD USECASE WINNER", styles["banner_header"]),
                _paragraph("TECHNICAL IMPLEMENTATION WINNER", styles["banner_header"]),
            ],
            [
                _paragraph(overall_winner, styles["banner_winner"]),
                _paragraph(usecase_winner, styles["banner_winner"]),
                _paragraph(technical_winner, styles["banner_winner"]),
            ],
        ],
        colWidths=_table_widths(doc, (1, 1, 1)),
        repeatRows=1,
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("BACKGROUND", (0, 1), (-1, 1), LIGHT_BG),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([banner, Spacer(1, 6)])

    score_table = Table(
        _score_rows(repo_a, repo_b, verdict, styles),
        colWidths=_table_widths(doc, (0.31, 0.22, 0.22, 0.25)),
        repeatRows=1,
    )
    score_table.setStyle(_table_style())
    score_table.setStyle(TableStyle([
        ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, ROW_ALT]),
        ("BACKGROUND", (0, -1), (-1, -1), LIGHT_BG),
        ("LINEABOVE", (0, -1), (-1, -1), 0.9, NAVY),
        ("VALIGN", (0, 1), (-1, -1), "MIDDLE"),
    ]))
    story.append(score_table)

    story.append(Paragraph("Comprehensive Executive Summary", styles["h1"]))
    story.extend(_executive_summary(repo_a, repo_b, verdict, styles))

    # Concise Quick Comparison (avoids duplicating full multi-sentence Repository Profiles)
    rollup_a, rollup_b = _repo_rollup(repo_a), _repo_rollup(repo_b)
    comparison_rows = [
        [
            _paragraph("Dimension", styles["table_header"]),
            _paragraph(repo_a_id, styles["table_header"]),
            _paragraph(repo_b_id, styles["table_header"]),
        ],
        [
            _paragraph("Use case", styles["table_body_bold"]),
            _paragraph(_first_sentence(_rollup_text(rollup_a, "real_world_usecase")), styles["table_body"]),
            _paragraph(_first_sentence(_rollup_text(rollup_b, "real_world_usecase")), styles["table_body"]),
        ],
        [
            _paragraph("Architecture", styles["table_body_bold"]),
            _paragraph(_first_sentence(_rollup_text(rollup_a, "architecture_overview")), styles["table_body"]),
            _paragraph(_first_sentence(_rollup_text(rollup_b, "architecture_overview")), styles["table_body"]),
        ],
        [
            _paragraph("Tech stack", styles["table_body_bold"]),
            _paragraph(_stack_text(rollup_a) or "Not reported", styles["table_body"]),
            _paragraph(_stack_text(rollup_b) or "Not reported", styles["table_body"]),
        ],
        [
            _paragraph("Tests & infra", styles["table_body_bold"]),
            _paragraph(_engineering_signal(repo_a), styles["table_body"]),
            _paragraph(_engineering_signal(repo_b), styles["table_body"]),
        ],
        [
            _paragraph("Coverage", styles["table_body_bold"]),
            _paragraph(_coverage(repo_a), styles["table_body"]),
            _paragraph(_coverage(repo_b), styles["table_body"]),
        ],
    ]
    comparison_table = Table(
        comparison_rows,
        colWidths=_table_widths(doc, (0.16, 0.42, 0.42)),
        repeatRows=1,
    )
    comparison_table.setStyle(_table_style())
    comparison_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 1), (0, -1), LIGHT_BG),
        ("ROWBACKGROUNDS", (1, 1), (-1, -1), [colors.white, ROW_ALT]),
    ]))
    story.append(Paragraph("Quick Comparison", styles["h2"]))
    story.append(comparison_table)

    story.append(Paragraph("Repository Profiles", styles["h1"]))
    _profile_section(story, "Repo A", repo_a, styles)
    _profile_section(story, "Repo B", repo_b, styles)

    story.append(Paragraph("Judge Details", styles["h1"]))
    story.append(Paragraph("Category Outcomes", styles["h3"]))
    dimensions = (
        ("Use case & impact", "usecase_impact", "winner_usecase"),
        ("Technical implementation", "technical_implementation", "winner_technical"),
        ("Code quality", "code_quality", "winner_code_quality"),
        ("Evidence rigor", "evidence_rigor", "winner_evidence_rigor"),
    )
    for label, dimension, fallback in dimensions:
        story.append(_bullet(
            _score_description(verdict, repo_a_id, repo_b_id, dimension, fallback, label),
            styles["bullet"],
            lead=label,
        ))

    decisive = _items(verdict.get("decisive_factors"))
    if decisive:
        story.append(Paragraph("Decisive Factors", styles["h3"]))
        story.extend(_bullet(item, styles["bullet"]) for item in decisive)

    story.append(Paragraph("Accepted Concessions", styles["h3"]))
    concessions = _items(verdict.get("key_concessions_accepted"))
    if concessions:
        story.extend(_bullet(item, styles["bullet"]) for item in concessions)
    else:
        story.append(_bullet(
            "No explicit concessions were accepted by the judge.",
            styles["bullet"],
        ))

    def _footer(canvas: Any, doc_obj: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(A4[0] - 15 * mm, 8 * mm, f"RepoDebate AI  |  Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return output_path