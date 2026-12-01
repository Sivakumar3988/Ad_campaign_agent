"""LLM layer: explains decisions in plain English. It never makes the decisions.

Keeping the LLM out of the decision loop is deliberate: numeric policy -> measurable,
cheap, deterministic. LLM -> communication. Without OPENAI_API_KEY we fall back to a
template, so the whole project runs offline.
"""
import os


def template_summary(day: int, decisions: list, obs) -> str:
    from collections import Counter
    counts = Counter(a for a, _ in decisions)
    parts = ", ".join(f"{v} {k.lower().replace('_', ' ')}" for k, v in counts.items() if k != "KEEP")
    best = obs.loc[obs["roas"].idxmax()]
    return (f"Day {day}: {parts or 'no changes'}; {counts.get('KEEP', 0)} kept. "
            f"Top campaign {best['campaign_id']} at ROAS {best['roas']:.2f}.")


def explain(day: int, decisions: list, obs) -> str:
    fallback = template_summary(day, decisions, obs)
    if not os.getenv("OPENAI_API_KEY"):
        return fallback
    try:
        from openai import OpenAI
        lines = "\n".join(f"{r['campaign_id']}: {a} ({why}), spend={r['spend']:.0f}, ROAS={r['roas']:.2f}"
                          for r, (a, why) in zip(obs.to_dict("records"), decisions) if a != "KEEP")
        resp = OpenAI().chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.2,
            messages=[{"role": "system", "content": "You are a paid-media analyst. In 2-3 sentences, "
                       "explain today's campaign actions to a marketing manager. Use only the data given."},
                      {"role": "user", "content": f"Day {day} actions:\n{lines or 'none'}"}])
        return resp.choices[0].message.content.strip()
    except Exception:
        return fallback
