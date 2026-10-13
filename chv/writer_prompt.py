"""Writer prompt (source episode -> one reusable skill) and copying diagnostics.

The format follows SEED's episode-only analyzer prompt so that the SFT warm start transfers;
the instruction additionally asks for a reusable procedure without question-specific content,
because CHV scores each skill on *other* questions of the same type.
"""

from __future__ import annotations

import json
import re
from typing import List, Optional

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
