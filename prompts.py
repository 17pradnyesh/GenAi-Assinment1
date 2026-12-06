"""Prompt templates and output schemas for the conflict-detection experiment.

Two strategies are defined. They share the *same* abstract block, the *same*
conflict-type definitions and the *same* rules for the three required output
fields. Only the task instructions differ:

  zero_shot   - direct instruction, answer immediately.
  structured  - a three-step evidence-comparison scaffold (claims -> comparison
                -> classification) before the final answer.

Nothing in this file touches the gold labels.
"""

STRATEGIES = ("zero_shot", "structured")

# Order matters: it is the order in which the types appear in the prompt.
CONFLICT_TYPES = {
    "contradictory_results": (
        "The papers report opposite findings on the same question."
    ),
    "methodological_disagreement": (
        "The papers disagree about how the question should be measured, tested or "
        "evaluated, and this changes what the results mean."
    ),
    "replication_failure": (
        "One paper tries to reproduce the other paper's result and does not obtain "
        "the same result."
    ),
    "definition_scope_mismatch": (
        "The papers study different things (different populations, tasks or settings) "
        "or define a key term differently, so their results are not directly comparable."
    ),
    "effect_size_disagreement": (
        "The papers agree on the direction of an effect but clearly differ in how "
        "large it is."
    ),
    "outdated_information": (
        "Newer evidence or later developments supersede a claim made in the other paper."
    ),
}

# Keys the experiment scores (identical for both strategies).
REQUIRED_KEYS = ("conflicting_claim", "conflict_type", "explanation")
# Extra keys the structured strategy asks for (not scored; kept for error analysis).
SCAFFOLD_KEYS = ("paper_a_claim", "paper_b_claim", "comparison")

OUTPUT_KEYS = {
    "zero_shot": REQUIRED_KEYS,
    "structured": SCAFFOLD_KEYS + REQUIRED_KEYS,
}

# --------------------------------------------------------------------------- #
# Shared blocks (used verbatim by both strategies)
# --------------------------------------------------------------------------- #

INTRO = (
    "You are an expert scientific reviewer. Below are the abstracts of two research "
    "papers that address the same question. The two papers conflict with each other "
    "on at least one claim."
)

PAPERS_BLOCK = """Paper A (abstract):
{abstract_a}

Paper B (abstract):
{abstract_b}"""

RULES_BLOCK = """Rules:
- Use only the information in the two abstracts above. Do not use outside knowledge about these papers.
- Refer to the papers as "Paper A" and "Paper B"."""

TYPES_BLOCK = "Conflict types (choose exactly one label):\n" + "\n".join(
    f"- {label}: {definition}" for label, definition in CONFLICT_TYPES.items()
)

FIELD_RULES = """- conflicting_claim: one or two sentences stating the specific claim on which the papers disagree.
- conflict_type: exactly one of the six labels above.
- explanation: 2-4 sentences explaining why the papers conflict and why you chose this conflict type."""

# --------------------------------------------------------------------------- #
# Strategy 1: zero-shot direct instruction
# --------------------------------------------------------------------------- #

ZERO_SHOT_TEMPLATE = """{intro}

{papers}

Task: Identify the main claim on which Paper A and Paper B conflict, and classify the conflict.

{rules}

{types}

Return a single JSON object with exactly these keys and nothing else:
{{"conflicting_claim": "...", "conflict_type": "...", "explanation": "..."}}
{field_rules}"""

# --------------------------------------------------------------------------- #
# Strategy 2: structured evidence comparison
# --------------------------------------------------------------------------- #

STRUCTURED_TEMPLATE = """{intro}

{papers}

Task: Identify the main claim on which Paper A and Paper B conflict, and classify the conflict. Work through these steps in order.

Step 1 - Claims and evidence: For each paper, state its main claim in one sentence, including the key evidence or result it reports.
Step 2 - Comparison: Say whether the two papers address the same question. Compare their claims, their methods (how they measure or test) and their scope (populations, tasks, settings, definitions). Identify exactly where they differ.
Step 3 - Classification: Based on Step 2, state the conflicting claim, choose the conflict type, and explain your choice.

{rules}

{types}

Return a single JSON object with exactly these keys, in this order, and nothing else:
{{"paper_a_claim": "...", "paper_b_claim": "...", "comparison": "...", "conflicting_claim": "...", "conflict_type": "...", "explanation": "..."}}
- paper_a_claim: Step 1, one sentence about Paper A.
- paper_b_claim: Step 1, one sentence about Paper B.
- comparison: Step 2, two or three sentences.
{field_rules}"""

TEMPLATES = {
    "zero_shot": ZERO_SHOT_TEMPLATE,
    "structured": STRUCTURED_TEMPLATE,
}


def render_prompt(strategy: str, abstract_a: str, abstract_b: str) -> str:
    """Build the full prompt text for one pair and one strategy."""
    if strategy not in TEMPLATES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    papers = PAPERS_BLOCK.format(abstract_a=abstract_a.strip(), abstract_b=abstract_b.strip())
    return TEMPLATES[strategy].format(
        intro=INTRO,
        papers=papers,
        rules=RULES_BLOCK,
        types=TYPES_BLOCK,
        field_rules=FIELD_RULES,
    )


def papers_block(abstract_a: str, abstract_b: str) -> str:
    """The abstract block alone (used to check both strategies see identical text)."""
    return PAPERS_BLOCK.format(abstract_a=abstract_a.strip(), abstract_b=abstract_b.strip())


def response_schema(strategy: str) -> dict:
    """JSON Schema for Gemini structured output (keys in the order asked for in the prompt)."""
    keys = OUTPUT_KEYS[strategy]
    properties = {}
    for key in keys:
        if key == "conflict_type":
            properties[key] = {"type": "string", "enum": list(CONFLICT_TYPES)}
        else:
            properties[key] = {"type": "string"}
    return {
        "type": "object",
        "properties": properties,
        "required": list(keys),
    }
