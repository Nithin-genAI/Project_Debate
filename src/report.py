from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    PageBreak,
)

NAVY = colors.HexColor("#1B2A4A")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
ACCENT = colors.HexColor("#0F766E")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
WARN_BG = colors.HexColor("#FEF3C7")


def _esc(val: Any) -> str:
    text = str(val or "")
    text = re.sub(r"(?<!\\)\$+(.*?)(?<!\\)\$+", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"\\\(|\\\)|\\\[|\\\]", "", text)
    text = text.replace("`", "")
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"\1", text, flags=re.DOTALL)
    return escape(text).replace("\n", "<br/>")


def _clip(val: Any, limit: int) -> str:
    text = " ".join(str(val or "").split())
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return _esc(text)


def _winner_label(key: str, repo_a_id: str, repo_b_id: str) -> str:
    if key == "repo_a":
        return repo_a_id
    if key == "repo_b":
        return repo_b_id
    return "TIE"


def generate_pdf_report(
    output_path: Path,
    repo_a: dict[str, Any],
    repo_b: dict[str, Any],
    turns: list[dict[str, Any]],
    verdict: dict[str, Any],
    telemetry: dict[str, Any],
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()

    title_s = ParagraphStyle("TitleCustom", parent=styles["Title"], textColor=NAVY, fontSize=20, leading=24, spaceAfter=6)
    h1_s = ParagraphStyle("H1Custom", parent=styles["Heading1"], textColor=NAVY, fontSize=13, leading=16, spaceBefore=12, spaceAfter=5)
    h2_s = ParagraphStyle("H2Custom", parent=styles["Heading2"], textColor=ACCENT, fontSize=10.5, leading=13, spaceBefore=8, spaceAfter=3)
    body_s = ParagraphStyle("BodyCustom", parent=styles["BodyText"], textColor=SLATE, fontSize=9.2, leading=13, spaceAfter=5)
    meta_s = ParagraphStyle(
        "MetaCustom",
        parent=styles["BodyText"],
        textColor=MUTED,
        fontSize=8.2,
        leading=11,
        spaceAfter=4,
        splitLongWords=1,
    )
    citation_s = ParagraphStyle(
        "CitationCustom",
        parent=meta_s,
        fontName="Courier",
        fontSize=7.5,
        leading=9,
        splitLongWords=1,
        wordWrap="CJK",
    )

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"RepoDebate Report: {repo_a['repo_id']} vs {repo_b['repo_id']}",
    )

    story: list[Any] = []
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    winner_overall = _winner_label(verdict.get("winner_overall", "tie"), repo_a["repo_id"], repo_b["repo_id"])
    winner_usecase = _winner_label(verdict.get("winner_usecase", "tie"), repo_a["repo_id"], repo_b["repo_id"])
    winner_tech = _winner_label(verdict.get("winner_technical", "tie"), repo_a["repo_id"], repo_b["repo_id"])

    story.append(Paragraph("RepoDebate AI — Factual Technical & Usecase Verdict", title_s))
    story.append(Paragraph(
        f"<b>{_esc(repo_a['repo_id'])}</b> vs <b>{_esc(repo_b['repo_id'])}</b> &nbsp;|&nbsp; "
        f"Generated: {ts} &nbsp;|&nbsp; Model: {_esc(telemetry.get('model_id'))}",
        meta_s,
    ))
    story.append(HRFlowable(width="100%", thickness=1.2, color=NAVY, spaceAfter=8))

    banner = Table(
        [
            ["OVERALL WINNER", "REAL-WORLD USECASE WINNER", "TECHNICAL IMPLEMENTATION WINNER"],
            [
                Paragraph(f"<b>{_esc(winner_overall)}</b>", body_s),
                Paragraph(f"<b>{_esc(winner_usecase)}</b>", body_s),
                Paragraph(f"<b>{_esc(winner_tech)}</b>", body_s),
            ],
        ],
        colWidths=[59 * mm, 59 * mm, 59 * mm],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("BACKGROUND", (0, 1), (-1, 1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(banner)
    story.append(Spacer(1, 8))

    scores = verdict.get("scores", {})
    sa = scores.get("repo_a", {})
    sb = scores.get("repo_b", {})
    category_winners = verdict.get("category_winners") or {}
    score_table = Table(
        [
            ["Criterion", repo_a["repo_id"], repo_b["repo_id"], "Winner"],
            [
                "Real-World Usecase & Impact",
                sa.get("usecase_impact", "-"),
                sb.get("usecase_impact", "-"),
                Paragraph(_esc(_winner_label(category_winners.get("usecase_impact", "tie"), repo_a["repo_id"], repo_b["repo_id"])), meta_s),
            ],
            [
                "Technical Implementation",
                sa.get("technical_implementation", "-"),
                sb.get("technical_implementation", "-"),
                Paragraph(_esc(_winner_label(category_winners.get("technical_implementation", "tie"), repo_a["repo_id"], repo_b["repo_id"])), meta_s),
            ],
            [
                "Code Quality & Maintainability",
                sa.get("code_quality", "-"),
                sb.get("code_quality", "-"),
                Paragraph(_esc(_winner_label(category_winners.get("code_quality", "tie"), repo_a["repo_id"], repo_b["repo_id"])), meta_s),
            ],
            [
                "Evidence & Citation Rigor",
                sa.get("evidence_rigor", "-"),
                sb.get("evidence_rigor", "-"),
                Paragraph(_esc(_winner_label(category_winners.get("evidence_rigor", "tie"), repo_a["repo_id"], repo_b["repo_id"])), meta_s),
            ],
            [
                "TOTAL (out of 40)",
                sa.get("total", "-"),
                sb.get("total", "-"),
                Paragraph(_esc(winner_overall), meta_s),
            ],
        ],
        colWidths=[59 * mm, 32 * mm, 32 * mm, 48 * mm],
    )
    score_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SLATE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("BACKGROUND", (0, -1), (-1, -1), LIGHT_BG),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.8),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, BORDER),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(score_table)
    story.append(Spacer(1, 6))

    story.append(Paragraph("Executive Summary", h1_s))
    story.append(Paragraph(_clip(verdict.get("verdict_rationale", ""), 650), body_s))

    profile_rows: list[list[Any]] = [["Comparison", repo_a["repo_id"], repo_b["repo_id"]]]
    for label, key in [
        ("Use case", "real_world_usecase"),
        ("Architecture", "architecture_overview"),
    ]:
        cells: list[Any] = [label]
        for repo in [repo_a, repo_b]:
            rollup = repo.get("rollup") or {}
            value = rollup.get(key) or rollup.get("core_purpose", "")
            cells.append(Paragraph(_clip(value, 190), meta_s))
        profile_rows.append(cells)

    profile_rows.append([
        "Coverage",
        f"{repo_a['analyzed_files']}/{repo_a['total_files_found']} files | "
        f"{repo_a['total_loc']:,} LOC | {repo_a['branch']}",
        f"{repo_b['analyzed_files']}/{repo_b['total_files_found']} files | "
        f"{repo_b['total_loc']:,} LOC | {repo_b['branch']}",
    ])

    profile_table = Table(profile_rows, colWidths=[28 * mm, 76 * mm, 76 * mm])
    profile_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SLATE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, BORDER),
        ("BACKGROUND", (0, 1), (-1, -1), LIGHT_BG),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(profile_table)

    valid_citations = {citation for turn in turns for citation in turn.get("cited_valid", [])}
    decisive = [
        item for item in (verdict.get("decisive_evidence") or [])
        if item.get("citation") in valid_citations
    ][:3]
    story.append(Paragraph("Evidence highlights", h2_s))
    if decisive:
        for item in decisive:
            repo_label = _winner_label(item.get("repo", ""), repo_a["repo_id"], repo_b["repo_id"])
            story.append(Paragraph(
                f"<b>{_esc(repo_label)} — {_clip(item.get('citation', ''), 100)}</b>: "
                f"{_clip(item.get('why_it_mattered', ''), 180)}",
                meta_s,
            ))
    else:
        story.append(Paragraph("No judge-selected citation also appeared as verified in the debate.", meta_s))

    story.append(Paragraph(
        "<b>Scope:</b> Static source analysis and model-assisted review; code is not executed and "
        "scores are not runtime benchmarks.",
        meta_s,
    ))
    story.append(Paragraph(
        f"<b>Model usage:</b> {telemetry.get('total_calls', 0)} calls | "
        f"{telemetry.get('prompt_tokens', 0) + telemetry.get('completion_tokens', 0):,} tokens | "
        f"{len(valid_citations)} unique verified citations",
        meta_s,
    ))

    story.append(PageBreak())
    story.append(Paragraph("Appendix — Full Debate Record", h1_s))

    story.append(Paragraph("Repository Profiles", h2_s))
    for label, repo in [("Repo A", repo_a), ("Repo B", repo_b)]:
        rollup = repo.get("rollup") or {}
        languages = ", ".join(
            f"{name}: {loc} LOC"
            for name, loc in sorted(repo["languages"].items(), key=lambda item: -item[1])[:5]
        )
        story.append(Paragraph(f"{label}: {_esc(repo['repo_id'])} ({_esc(repo['branch'])})", h2_s))
        story.append(Paragraph(
            f"{repo['analyzed_files']} / {repo['total_files_found']} source files | "
            f"{repo['total_loc']:,} LOC | {_esc(languages)}",
            meta_s,
        ))
        for title, key in [
            ("Use case", "real_world_usecase"),
            ("Architecture", "architecture_overview"),
        ]:
            content = rollup.get(key) or rollup.get("core_purpose", "")
            if content:
                story.append(Paragraph(f"<b>{title}:</b> {_esc(content)}", body_s))
        for title, key in [
            ("Strengths", "notable_strengths"),
            ("Risks", "technical_gaps_or_risks"),
        ]:
            details = rollup.get(key) or []
            if details:
                story.append(Paragraph(f"<b>{title}:</b> " + "; ".join(_esc(value) for value in details[:4]), body_s))

    story.append(Paragraph("Judge Details", h2_s))
    if verdict.get("verdict_rationale"):
        story.append(Paragraph(_esc(verdict["verdict_rationale"]), body_s))
    concessions = verdict.get("key_concessions_accepted") or []
    if concessions:
        story.append(Paragraph(
            "<b>Accepted concessions:</b> " + "; ".join(_esc(value) for value in concessions),
            body_s,
        ))
    all_decisive = verdict.get("decisive_evidence") or []
    if all_decisive:
        rows: list[list[Any]] = [["Repo", "Citation", "Why it mattered"]]
        for item in all_decisive[:8]:
            rows.append([
                _esc(_winner_label(item.get("repo", ""), repo_a["repo_id"], repo_b["repo_id"])),
                Paragraph(_esc(item.get("citation", "")), citation_s),
                Paragraph(_esc(item.get("why_it_mattered", "")), meta_s),
            ])
        evidence_table = Table(rows, colWidths=[38 * mm, 52 * mm, 87 * mm], repeatRows=1)
        evidence_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SLATE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.2),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.3, BORDER),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(evidence_table)

    story.append(Paragraph("Full Debate Transcript & Citation Checks", h2_s))
    total_valid = 0
    total_invalid = 0
    for t in turns:
        vc = t.get("cited_valid", [])
        ic = t.get("cited_invalid", [])
        total_valid += len(vc)
        total_invalid += len(ic)
        story.append(Paragraph(
            f"Round {t['round_num']} — {_esc(t['speaker'])} | Topic: {_esc(t['topic'])}",
            h2_s,
        ))
        badge = f"Verified citations ({len(vc)}): {', '.join(vc) or 'none'}"
        if ic:
            badge += f"  |  UNVERIFIED ({len(ic)}): {', '.join(ic)}"
        story.append(Paragraph(f"<font color='#0F766E'>{_esc(badge)}</font>", meta_s))
        story.append(Paragraph(_esc(t["content"]), body_s))

    story.append(Paragraph("Telemetry & Limitations", h2_s))
    story.append(Paragraph(
        f"<b>Model:</b> {_esc(telemetry.get('model_id') or 'configured model')} | "
        f"<b>Calls:</b> {telemetry.get('total_calls', 0)} | "
        f"Prompt tokens={telemetry.get('prompt_tokens', 0):,} | "
        f"Completion tokens={telemetry.get('completion_tokens', 0):,} | "
        f"Avg latency={telemetry.get('avg_latency_s', 0)}s | "
        f"Skeletonized files={telemetry.get('files_skeletonized', 0)} | "
        f"Skipped files={telemetry.get('files_skipped', 0)} | "
        f"Citation accuracy={total_valid}/{max(total_valid + total_invalid, 1)}",
        body_s,
    ))

    limitations = [
        f"This is an informed first-pass static analysis generated by {_esc(telemetry.get('model_id') or 'the configured model')} over AST summaries — not runtime benchmark truth.",
        *repo_a.get("caveats", []),
        *repo_b.get("caveats", []),
        *(verdict.get("caveats") or []),
    ]
    seen_lim: set[str] = set()
    lim_lines = []
    for item in limitations:
        if item and item not in seen_lim:
            seen_lim.add(item)
            lim_lines.append(f"• {_esc(item)}")
        if len(lim_lines) >= 5:
            break
    if lim_lines:
        lim_box = Table([[Paragraph("<br/>".join(lim_lines), body_s)]], colWidths=[177 * mm])
        lim_box.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
            ("PADDING", (0, 0), (-1, -1), 7),
        ]))
        story.append(lim_box)

    def _footer(canvas: Any, doc_obj: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(A4[0] - 16 * mm, 10 * mm, f"RepoDebate AI  |  Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return output_path
