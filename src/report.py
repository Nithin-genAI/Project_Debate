from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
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
)

NAVY = colors.HexColor("#1B2A4A")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
ACCENT = colors.HexColor("#0F766E")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
WARN_BG = colors.HexColor("#FEF3C7")


def _esc(val: Any) -> str:
    return escape(str(val or "")).replace("\n", "<br/>")


def _winner_label(key: str, repo_a_id: str, repo_b_id: str) -> str:
    if key == "repo_a":
        return repo_a_id
    if key == "repo_b":
        return repo_b_id
    return "Tie / Too Close to Call"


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
    meta_s = ParagraphStyle("MetaCustom", parent=styles["BodyText"], textColor=MUTED, fontSize=8.2, leading=11, spaceAfter=4)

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
    score_table = Table(
        [
            ["Criterion (1–10)", repo_a["repo_id"], repo_b["repo_id"]],
            ["Real-World Usecase & Impact", sa.get("usecase_impact", "-"), sb.get("usecase_impact", "-")],
            ["Technical Implementation", sa.get("technical_implementation", "-"), sb.get("technical_implementation", "-")],
            ["Code Quality & Maintainability", sa.get("code_quality", "-"), sb.get("code_quality", "-")],
            ["Evidence & Citation Rigor", sa.get("evidence_rigor", "-"), sb.get("evidence_rigor", "-")],
            ["TOTAL (out of 40)", sa.get("total", "-"), sb.get("total", "-")],
        ],
        colWidths=[75 * mm, 51 * mm, 51 * mm],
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

    story.append(Paragraph("1. Repository Technical & Real-World Profiles", h1_s))
    for label, r in [("Repo A", repo_a), ("Repo B", repo_b)]:
        ru = r.get("rollup") or {}
        langs = ", ".join(f"{k}: {v} LOC" for k, v in sorted(r["languages"].items(), key=lambda x: -x[1])[:5])
        story.append(Paragraph(f"{label}: {_esc(r['repo_id'])} (branch: {_esc(r['branch'])})", h2_s))
        story.append(Paragraph(
            f"<b>AST Footprint:</b> {r['analyzed_files']} analyzed / {r['total_files_found']} total source files | "
            f"{r['total_loc']:,} LOC | Languages: {_esc(langs)}",
            meta_s,
        ))
        story.append(Paragraph(f"<b>Real-World Usecase:</b> {_esc(ru.get('real_world_usecase', ru.get('core_purpose', '')))}", body_s))
        story.append(Paragraph(f"<b>Architecture:</b> {_esc(ru.get('architecture_overview', ''))}", body_s))
        if ru.get("notable_strengths"):
            story.append(Paragraph("<b>Key Strengths:</b> " + "; ".join(_esc(x) for x in ru["notable_strengths"][:4]), body_s))
        if ru.get("technical_gaps_or_risks"):
            story.append(Paragraph("<b>Observed Risks / Gaps:</b> " + "; ".join(_esc(x) for x in ru["technical_gaps_or_risks"][:4]), body_s))

    story.append(Paragraph("2. Neutral Judge Verdict", h1_s))
    story.append(Paragraph(_esc(verdict.get("verdict_rationale", "")), body_s))

    concessions = verdict.get("key_concessions_accepted") or []
    if concessions:
        story.append(Paragraph("Factual Concessions Accepted by Both Sides", h2_s))
        for c in concessions:
            story.append(Paragraph(f"• {_esc(c)}", body_s))

    decisive = verdict.get("decisive_evidence") or []
    if decisive:
        story.append(Paragraph("Decisive Cited Evidence", h2_s))
        rows = [["Repo", "Verified Citation", "Impact on Verdict"]]
        for d in decisive[:8]:
            rows.append([
                _esc(_winner_label(d.get("repo", ""), repo_a["repo_id"], repo_b["repo_id"])),
                Paragraph(f"<font face='Courier' size='8'>{_esc(d.get('citation', ''))}</font>", body_s),
                Paragraph(_esc(d.get("why_it_mattered", "")), body_s),
            ])
        ev_tbl = Table(rows, colWidths=[38 * mm, 52 * mm, 87 * mm])
        ev_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SLATE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.2),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.3, BORDER),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(ev_tbl)

    story.append(Paragraph("3. Evidence-Checked Debate Transcript", h1_s))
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
        badge = f"Verified citations ({len(vc)}): {', '.join(vc[:8]) or 'none'}"
        if ic:
            badge += f"  |  UNVERIFIED ({len(ic)}): {', '.join(ic[:5])}"
        story.append(Paragraph(f"<font color='#0F766E'>{_esc(badge)}</font>", meta_s))
        story.append(Paragraph(_esc(t["content"]), body_s))

    story.append(Paragraph("4. Model Telemetry & Honest Limitations", h1_s))
    story.append(Paragraph(
        f"<b>Nemotron Telemetry:</b> Calls={telemetry.get('total_calls', 0)} | "
        f"Prompt tokens={telemetry.get('prompt_tokens', 0):,} | "
        f"Completion tokens={telemetry.get('completion_tokens', 0):,} | "
        f"Avg latency={telemetry.get('avg_latency_s', 0)}s | "
        f"Citation accuracy={total_valid}/{max(total_valid + total_invalid, 1)}",
        body_s,
    ))

    limitations = [
        "This verdict is an informed first-pass static analysis generated by a 30B-A3B MoE model over AST summaries — not runtime benchmark truth.",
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
