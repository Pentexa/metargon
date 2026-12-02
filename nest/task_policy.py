"""Public grid state presented to the METARGON Transformer."""
from academy.envs.gridworld import ACTIONS


def action_tokens(tokenizer, context, observation, geometry, options, suggestion):
    """Serialize observable state, legal moves, and an optional planner suggestion."""
    gx, gy = geometry.goal
    allowed = "".join(str(index) for index, action in enumerate(ACTIONS, 1)
                      if action in options)
    suggested = ACTIONS.index(suggestion) + 1 if suggestion is not None else 0
    text = (
        f"grid {observation.x},{observation.y} "
        f"a{observation.ax},{observation.ay} b{observation.bx},{observation.by} "
        f"goal {gx},{gy}\n"
        f"switch {int(observation.s1)}{int(observation.s2)} "
        f"plate {observation.p1} {observation.p2} "
        f"door {int(observation.d1)}{int(observation.d2)} moves {allowed}\n"
        f"plan {suggested}"
    )
    return tokenizer.encode(text, add_eos=False)[-context:]
