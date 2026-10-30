"""Writer prompt (source episode -> one reusable skill) and copying diagnostics.

The format follows SEED's episode-only analyzer prompt so that the SFT warm start transfers;
the instruction additionally asks for a reusable procedure without question-specific content,
because CHV scores each skill on *other* questions of the same type.
"""

from __future__ import annotations

import copy
import json
import re
from typing import List, Optional, Tuple

from chv.search_episode import Episode

WRITER_TEMPLATE = """Analyze the following agent episode and return ONLY valid JSON.

You need to complete one field:
1. {instruction}

Important constraints:
- Write episode_skill as one short policy-facing skill, not as retrospective explanation of the trajectory.
- The skill must be a reusable procedure for other questions of the same kind. Do not mention the specific entities, titles, dates or answers from this episode.
- Return only this top-level field: episode_skill.

Return format:
{{
  "episode_skill": "string"
}}

Episode context:
- Task description: {question}
- episode_success: {outcome}
- Interaction trajectory: {trajectory}
"""

SUCCESS_INSTRUCTION = ("Write one episode_skill that extracts the successful trajectory into workflow: "
                       "the core decision rule and action ordering that made this trajectory work. ")
FAILURE_INSTRUCTION = ("Write one episode_skill that extracts the failed trajectory into avoidance rules: "
                       "the core mistake and warning signs that agent should avoid. ")


def format_trajectory(ep: Episode) -> str:
    """Mirrors SEEDEpisodeAnalyzer._format_episode_steps with SEED's raw observations
    (``anchor`` obs): the question at step 0, then the information returned by the previous step."""
    lines = []
    for i, t in enumerate(ep.turns):
        obs = ep.q.question if i == 0 else ep.turns[i - 1].information
        lines.append(f"Step {i}\nObservation: {obs}\nResponse: {t.response}\nAction valid: {str(t.valid).lower()}\n")
    return "".join(lines)


def writer_prompt(ep: Episode) -> str:
    success = (ep.reward or 0.0) >= 1.0
    return WRITER_TEMPLATE.format(instruction=SUCCESS_INSTRUCTION if success else FAILURE_INSTRUCTION,
                                  question=ep.q.question, outcome="success" if success else "failure",
                                  trajectory=format_trajectory(ep))


NO_EXPERIENCE_TEMPLATE = """Write a skill for an agent and return ONLY valid JSON.

You need to complete one field:
1. Write one episode_skill for the task type below: the core decision rule and action ordering that make an agent succeed on this kind of question.

Important constraints:
- Write episode_skill as one short policy-facing skill.
- The skill must be a reusable procedure for questions of this kind. Do not mention specific entities, titles, dates or answers.
- Return only this top-level field: episode_skill.

Return format:
{{
  "episode_skill": "string"
}}

Task type: {task_type}
"""

TASK_TYPES = {
    "nq": "single-hop factoid questions answered with a search engine (up to 4 search or answer steps)",
    "hotpotqa": "multi-hop questions that combine facts about two entities, answered with a search engine "
                "(up to 4 search or answer steps)",
}


def no_experience_prompt(data_source: str) -> str:
    """Writer prompt without a source episode: only the task type and the same format requirements."""
    return NO_EXPERIENCE_TEMPLATE.format(task_type=TASK_TYPES[data_source])


STATE_TEMPLATE = """An agent is about to make its next decision. Return ONLY valid JSON.

You need to complete one field:
1. Write one episode_skill that tells the agent how to handle its next step in the current state below.{experience_instruction}

Important constraints:
- Write episode_skill as one short policy-facing skill (at most two sentences).
- You may refer to entities in the current question. Do not state or guess the final answer.
- Return only this top-level field: episode_skill.

Return format:
{{
  "episode_skill": "string"
}}
{experience}
Current state:
- Question: {question}
- Steps taken so far: {history}
"""

STATE_EXPERIENCE_INSTRUCTION = (" Use the lesson from the past experience below where it applies to the current state.")

STATE_EXPERIENCE = """
Past experience (another question of the same kind):
- Task description: {question}
- episode_success: {outcome}
- Interaction trajectory: {trajectory}
"""


def format_state_history(fork) -> str:
    """The steps before the fork decision (observation, response, returned information); empty at turn 0."""
    from chv.search_episode import Turn

    turns = [Turn(**t) if isinstance(t, dict) else t for t in fork.state.get("turns", [])]
    if not turns:
        return "none (this is the first step)"
    return "".join(f"\nStep {i}\nResponse: {t.response}\nReturned information: {t.information or ''}\n"
                   for i, t in enumerate(turns))


def state_prompt(fork, source: Optional[Episode] = None) -> str:
    """Target-state-conditioned writer prompt: the target's visible history (question and earlier steps),
    optionally with a source episode. Sibling actions and returns are never shown."""
    exp = ""
    if source is not None:
        success = (source.reward or 0.0) >= 1.0
        exp = STATE_EXPERIENCE.format(question=source.q.question, outcome="success" if success else "failure",
                                      trajectory=format_trajectory(source))
    return STATE_TEMPLATE.format(experience_instruction=STATE_EXPERIENCE_INSTRUCTION if source is not None else "",
                                 experience=exp, question=fork.state["q"]["question"], history=format_state_history(fork))


def mentions_gold(skill: str, golds) -> bool:
    """Whether a normalized gold answer string appears in the skill (answer-leak check)."""
    s = f" {_norm(skill)} "
    return any(_norm(str(g)) and f" {_norm(str(g))} " in s for g in golds)


def parse_skill(text: str) -> Optional[str]:
    for m in re.finditer(r"\{.*?\}", text, re.S):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        skill = obj.get("episode_skill") if isinstance(obj, dict) else None
        if isinstance(skill, str) and skill.strip():
            return skill.strip()
    return None


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


MASK_TOKEN = "[MASKED]"


def answer_strings(ep: Episode) -> List[str]:
    """Gold answers of the episode plus every answer the agent gave in it (empty strings dropped)."""
    out = [str(a) for a in ep.q.ground_truth.get("target", [])]
    out += [m.group(1) for t in ep.turns for m in re.finditer(r"<answer>(.*?)</answer>", t.action or "", re.S)]
    seen, keep = set(), []
    for a in (a.strip() for a in out):
        if a and a.lower() not in seen:
            seen.add(a.lower()); keep.append(a)
    return keep


def mask_answers(ep: Episode) -> Tuple[Episode, int]:
    """Answer-masked copy of a source episode (preregistered Stage-1 diagnostic, implemented 2026-10-30).

    Every case-insensitive, word-bounded occurrence of a gold answer or of an answer the agent gave is replaced
    by MASK_TOKEN in the question, the responses, the actions and the returned information, longest string
    first. The success label is kept. Returns the copy and the number of replacements."""
    pats = [re.compile(r"(?<!\w)" + re.escape(a) + r"(?!\w)", re.I)
            for a in sorted(answer_strings(ep), key=len, reverse=True)]
    n = 0

    def sub(text: str) -> str:
        nonlocal n
        for p in pats:
            text, k = p.subn(MASK_TOKEN, text)
            n += k
        return text

    out = copy.deepcopy(ep)
    out.q.question = sub(out.q.question)
    for t in out.turns:
        t.prompt, t.response, t.action = sub(t.prompt), sub(t.response), sub(t.action)
        t.information, t.information_raw = sub(t.information), sub(t.information_raw)
    return out, n


def copied_strings(skill: str, ep: Episode, min_len: int = 4) -> List[str]:
    """Answers and capitalized question phrases from the source episode that reappear in the skill."""
    skill_n = f" {_norm(skill)} "
    cands = [str(a) for a in ep.q.ground_truth.get("target", [])]
    cands += re.findall(r"(?:[A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)*)", ep.q.question)
    hits = []
    for c in cands:
        cn = _norm(c)
        if len(cn) >= min_len and f" {cn} " in skill_n and cn not in hits:
            hits.append(cn)
    return hits
