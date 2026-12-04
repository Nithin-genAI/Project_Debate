from __future__ import annotations
import re
from typing import Any, Callable, TypedDict
from langgraph.graph import StateGraph, END
from .llm_client import NemotronClient, extract_json


ROUND_TOPICS = [
    ("Real-World Usecase & Problem Value", "Argue why your repo delivers stronger real-world impact and practical utility; scrutinize opponent's real-world limitations."),
    ("Core Architecture & Technical Implementation", "Compare concrete technical architecture, algorithms, and design choices using exact file:symbol evidence."),
    ("Engineering Rigor, Complexity & Maintainability", "Debate modularity, complexity hotspots, edge-case handling, extensibility, and production readiness."),
    ("Closing Rebuttal & Honest Concessions", "Deliver your closing argument AND explicitly concede at least one factually verified area where the opponent's project is stronger."),
]


class DebateState(TypedDict):
    run_id: str
    repo_a_id: str
    repo_b_id: str
    dossier_a: str
    dossier_b: str
    evidence_a: set[str]
    evidence_b: set[str]
    round_num: int
    max_rounds: int
    turns: list[dict[str, Any]]
    cited_symbols: dict[str, list[str]]
    verdict: dict[str, Any]


CITATION_RE = re.compile(r"`([A-Za-z0-9_./-]+(?::[A-Za-z0-9_]+)?)`")
WEB_TLDS = {
    "ai", "app", "au", "biz", "ca", "cloud", "co", "com", "de", "dev",
    "edu", "fr", "gg", "gov", "in", "info", "int", "io", "jp", "me",
    "mil", "net", "org", "tech", "tv", "uk", "us", "xyz",
}


def _is_bare_web_domain(reference: str) -> bool:
    if "/" in reference or ":" in reference:
        return False
    labels = reference.lower().rstrip(".").split(".")
    return (
        len(labels) >= 2
        and all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label) for label in labels)
        and labels[-1] in WEB_TLDS
    )


def verify_citations(text: str, valid_a: set[str], valid_b: set[str]) -> tuple[list[str], list[str]]:
    """Deterministically checks every backticked `file` or `file:symbol` against SQLite AST tables."""
    all_valid = valid_a | valid_b
    raw_refs = CITATION_RE.findall(text)
    valid_found: list[str] = []
    invalid_found: list[str] = []
    seen: set[str] = set()
    for ref in raw_refs:
        if "/" not in ref and "." not in ref and ":" not in ref:
            continue
        if ref in seen:
            continue
        seen.add(ref)
        if ref in all_valid:
            valid_found.append(ref)
        elif _is_bare_web_domain(ref):
            continue
        else:
            invalid_found.append(ref)
    return valid_found, invalid_found


def _debater_system(own_repo: str, opp_repo: str, role_bias: str) -> str:
    return f"""You are an engineering advocate representing **{own_repo}** in a factual technical debate against **{opp_repo}**.
Primary angle: {role_bias}

STRICT RULES:
1. EVIDENCE-CITATION RULE: Every technical claim MUST cite an exact backticked `file` or `file:symbol` from the provided Evidence Catalogs (e.g., `src/app.py:create_app`). Uncited claims are penalized by the Judge. Never invent file names or symbols.
2. FACTUAL HONESTY & CONCESSION: If {opp_repo} has a genuinely better implementation or real-world advantage backed by evidence, explicitly acknowledge and concede that specific point before pivoting to your strongest counter-evidence.
3. NO FLATTERY DRIFT: Be crisp, analytical, and adversarial where evidence warrants. Keep your turn to 160–240 words with bullet points."""


SCORE_DIMENSIONS = {
    "usecase_impact": "winner_usecase",
    "technical_implementation": "winner_technical",
    "code_quality": "winner_code_quality",
    "evidence_rigor": "winner_evidence_rigor",
}


def _numeric_score(value: Any) -> int:
    try:
        score = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return 5
    return max(1, min(10, score))


def finalize_judge_scores(verdict: dict[str, Any]) -> dict[str, Any]:
    """Recompute totals and winners from numeric judge scores, never model declarations."""
    scores = verdict.get("scores")
    if not isinstance(scores, dict):
        scores = {}
    normalized: dict[str, dict[str, int]] = {}
    for repo_key in ("repo_a", "repo_b"):
        raw_repo_scores = scores.get(repo_key)
        if not isinstance(raw_repo_scores, dict):
            raw_repo_scores = {}
        normalized[repo_key] = {
            dimension: _numeric_score(raw_repo_scores.get(dimension, 5))
            for dimension in SCORE_DIMENSIONS
        }
        normalized[repo_key]["total"] = sum(normalized[repo_key].values())

    def winner(dimension: str | None) -> str:
        score_a = normalized["repo_a"]["total" if dimension is None else dimension]
        score_b = normalized["repo_b"]["total" if dimension is None else dimension]
        if score_a == score_b:
            return "tie"
        return "repo_a" if score_a > score_b else "repo_b"

    verdict["scores"] = normalized
    verdict["winner_overall"] = winner(None)
    verdict["category_winners"] = {
        dimension: winner(dimension) for dimension in SCORE_DIMENSIONS
    }
    for dimension, field in SCORE_DIMENSIONS.items():
        verdict[field] = verdict["category_winners"][dimension]
    return verdict


JUDGE_SYSTEM = """You are a strict, neutral Principal Engineer judging a factual comparison between Repo A and Repo B.
You evaluate TWO dimensions equally:
1. Real-World Usecase & Impact (practical value, problem significance, usability)
2. Real Technical Implementation (architecture, engineering quality, maintainability, complexity discipline)

JUDGING RULES:
- Base your decision strictly on the AST Dossiers and VERIFIED citations.
- Discount any claim that lacked verified `file:symbol` backing or had unverified/hallucinated citations.
- Reward honest, evidence-backed concessions rather than rhetorical hype.
- Return ONLY valid JSON matching this schema:
{
  "winner_overall": "repo_a" | "repo_b" | "tie",
  "winner_usecase": "repo_a" | "repo_b" | "tie",
  "winner_technical": "repo_a" | "repo_b" | "tie",
  "scores": {
    "repo_a": {"usecase_impact": 1-10, "technical_implementation": 1-10, "code_quality": 1-10, "evidence_rigor": 1-10, "total": 4-40},
    "repo_b": {"usecase_impact": 1-10, "technical_implementation": 1-10, "code_quality": 1-10, "evidence_rigor": 1-10, "total": 4-40}
  },
  "key_concessions_accepted": ["<factual concession both sides agreed on>"],
  "decisive_evidence": [{"repo": "repo_a|repo_b", "citation": "file:symbol", "why_it_mattered": "..."}],
  "verdict_rationale": "<2 concise paragraphs explaining why the winner won on usecase and technical execution>",
  "caveats": ["<honest limitation of this static/summary-based evaluation>"]
}"""


def build_debate_graph(
    llm: NemotronClient,
    on_turn_start: Callable[[int, int, str, str], None] | None = None,
    on_token: Callable[[str], None] | None = None,
    on_thought: Callable[[str], None] | None = None,
    on_turn_end: Callable[[dict[str, Any]], None] | None = None,
    on_judge_start: Callable[[], None] | None = None,
) -> Any:
    def _format_history(turns: list[dict[str, Any]]) -> str:
        if not turns:
            return "(Opening round — no prior turns.)"
        parts = []
        for t in turns[-4:]:
            parts.append(
                f"[Round {t['round_num']} | {t['speaker']} | Verified citations: {len(t['cited_valid'])}, Unverified: {len(t['cited_invalid'])}]\n{t['content']}"
            )
        return "\n\n".join(parts)

    def _run_debater(state: DebateState, side: str) -> dict[str, Any]:
        r_idx = state["round_num"]
        topic, guidance = ROUND_TOPICS[min(r_idx - 1, len(ROUND_TOPICS) - 1)]
        turn_num = len(state["turns"]) + 1

        if side == "A":
            own, opp = state["repo_a_id"], state["repo_b_id"]
            bias = "Defend technical implementation depth AND real-world value of Repo A."
            speaker = f"Agent A ({own})"
        else:
            own, opp = state["repo_b_id"], state["repo_a_id"]
            bias = "Defend real-world utility AND technical pragmatism of Repo B."
            speaker = f"Agent B ({own})"

        previously_cited = state.get("cited_symbols", {}).get(side, [])
        if on_turn_start:
            on_turn_start(r_idx, turn_num, speaker, topic)

        repetition_guidance = ""
        if r_idx > 1:
            repetition_guidance = (
                "Rounds 2–4: Do not repeat your earlier arguments verbatim. Refer to an earlier point only "
                "to rebut a new opponent claim; otherwise add a distinct argument grounded in fresh evidence. "
                "Prefer symbols not previously cited by you.\n"
                f"SYMBOLS YOU ALREADY CITED: {', '.join(previously_cited) or 'none'}\n\n"
            )
        user_prompt = (
            f"ROUND {r_idx}/{state['max_rounds']} — TOPIC: {topic}\n"
            f"INSTRUCTION: {guidance}\n\n"
            f"{repetition_guidance}"
            f"{state['dossier_a']}\n\n{state['dossier_b']}\n\n"
            f"RECENT DEBATE TRANSCRIPT:\n{_format_history(state['turns'])}\n\n"
            f"Deliver {speaker}'s turn now."
        )

        res = llm.chat(
            _debater_system(own, opp, bias),
            user_prompt,
            enable_thinking=True,
            reasoning_budget=768,
            output_tokens=550,
            temperature=0.35,
            stream=True,
            on_token=on_token,
            on_thought=on_thought,
        )

        valid_c, invalid_c = verify_citations(res.content, state["evidence_a"], state["evidence_b"])
        turn_record = {
            "turn_num": turn_num,
            "round_num": r_idx,
            "speaker": speaker,
            "side": side,
            "topic": topic,
            "content": res.content,
            "cited_valid": valid_c,
            "cited_invalid": invalid_c,
            "latency_s": res.latency_s,
        }
        if on_turn_end:
            on_turn_end(turn_record)

        cited_symbols = {
            key: list(values)
            for key, values in state.get("cited_symbols", {"A": [], "B": []}).items()
        }
        cited_symbols.setdefault(side, [])
        cited_symbols[side] = list(dict.fromkeys([*cited_symbols[side], *valid_c]))
        updates: dict[str, Any] = {
            "turns": state["turns"] + [turn_record],
            "cited_symbols": cited_symbols,
        }
        if side == "B":
            updates["round_num"] = r_idx + 1
        return updates

    def agent_a_node(state: DebateState) -> dict[str, Any]:
        return _run_debater(state, "A")

    def agent_b_node(state: DebateState) -> dict[str, Any]:
        return _run_debater(state, "B")

    def route_after_b(state: DebateState) -> str:
        return "agent_a" if state["round_num"] <= state["max_rounds"] else "judge"

    def judge_node(state: DebateState) -> dict[str, Any]:
        if on_judge_start:
            on_judge_start()

        transcript_digest = []
        for t in state["turns"]:
            transcript_digest.append(
                f"Round {t['round_num']} — {t['speaker']} ({t['topic']})\n"
                f"VERIFIED CITATIONS: {t['cited_valid']}\n"
                f"UNVERIFIED/REJECTED CITATIONS: {t['cited_invalid']}\n"
                f"ARGUMENT:\n{t['content']}"
            )

        judge_prompt = (
            f"REPO A = {state['repo_a_id']}\nREPO B = {state['repo_b_id']}\n\n"
            f"{state['dossier_a']}\n\n{state['dossier_b']}\n\n"
            f"=== VERIFIED DEBATE RECORD ===\n" + "\n\n---\n\n".join(transcript_digest)
        )

        res = llm.chat(
            JUDGE_SYSTEM,
            judge_prompt,
            enable_thinking=True,
            reasoning_budget=2048,
            output_tokens=1400,
            temperature=0.15,
            stream=False,
        )
        try:
            verdict = extract_json(res.content)
            if not isinstance(verdict, dict):
                raise ValueError("Judge response must be a JSON object.")
        except Exception:
            verdict = {
                "winner_overall": "tie",
                "winner_usecase": "tie",
                "winner_technical": "tie",
                "scores": {
                    "repo_a": {"usecase_impact": 5, "technical_implementation": 5, "code_quality": 5, "evidence_rigor": 5, "total": 20},
                    "repo_b": {"usecase_impact": 5, "technical_implementation": 5, "code_quality": 5, "evidence_rigor": 5, "total": 20},
                },
                "key_concessions_accepted": [],
                "decisive_evidence": [],
                "verdict_rationale": f"Fallback raw verdict (JSON parse error): {res.content[:800]}",
                "caveats": ["Judge output required fallback parsing."],
            }
        return {"verdict": finalize_judge_scores(verdict)}

    graph = StateGraph(DebateState)
    graph.add_node("agent_a", agent_a_node)
    graph.add_node("agent_b", agent_b_node)
    graph.add_node("judge", judge_node)

    graph.set_entry_point("agent_a")
    graph.add_edge("agent_a", "agent_b")
    graph.add_conditional_edges("agent_b", route_after_b, {"agent_a": "agent_a", "judge": "judge"})
    graph.add_edge("judge", END)
    return graph.compile()
