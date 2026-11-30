# Prompt Engine

`RactoPrompt` is the core of RactoGateway's anti-hallucination prompting system.
It enforces the **RACTO** principle: **R**ole, **A**im, **C**onstraints, **T**one, **O**utput.

| Field | Type | Required | Purpose |
| --- | --- | --- | --- |
| `role` | `str` | yes | Who the model is |
| `aim` | `str` | yes | What it must accomplish |
| `constraints` | `list[str]` | yes (at least one) | Rules it must follow |
| `tone` | `str` | yes | Communication style |
| `output_format` | `str` or Pydantic class | yes | `"json"`, `"text"`, `"markdown"`, a description, or a `BaseModel` subclass whose JSON Schema is embedded |
| `context` | `str` or `None` | no | Background facts |
| `examples` | `list[{"input", "output"}]` or `None` | no | Few-shot examples |
| `anti_hallucination` | `bool` | no (default `True`) | Appends the `[GUARDRAILS]` block |

```python
from pydantic import BaseModel
from ractogateway import RactoPrompt


class Ticket(BaseModel):
    category: str
    priority: str
    summary: str


prompt = RactoPrompt(
    role="You are a support triage assistant.",
    aim="Classify the customer's message.",
    constraints=["Use only the categories Billing, Technical, Account.", "Never promise refunds."],
    tone="Neutral and brief",
    output_format=Ticket,
)

print(prompt.compile())      # the system prompt string
prompt.to_messages("My card was charged twice", provider="anthropic")  # provider-ready messages
```

> The field is `output_format` (not `output`). `update(output=...)` raises an
> `AttributeError` that suggests `output_format`.

## Editing a prompt (new in 0.3.0)

Prompts can be changed after creation, for example to add rules based on the user,
tenant or feature flags. Every mutator is **chainable** (returns the prompt) and
**validated**: a bad edit raises and leaves the prompt unchanged.

### Constraints

```python
prompt.add_constraint("Reply in French.")                    # append
prompt.add_constraint("Be extra careful.", index=0)          # insert at position
prompt.add_constraints(["Cite the order ID.", "No emojis."]) # several at once (atomic)

prompt.drop_constraint(2)          # by index, like a list
prompt.drop_constraint(-1)         # negative index
prompt.drop_constraint("No emojis.")          # by text (case/whitespace-insensitive)
prompt.drop_constraint(99, missing_ok=True)   # ignore if missing
prompt.drop_constraints(0, 1)      # both indices refer to the list *before* removal

last = prompt.pop_constraint()     # remove and return (default: last)
prompt.replace_constraint(0, "Use only the categories Billing, Technical, Account, Sales.")
prompt.set_constraints(["Be accurate.", "Be brief."])
prompt.has_constraint("be accurate.")   # True
```

Edge cases the library handles:

| Situation | Behaviour |
| --- | --- |
| Adding an existing constraint (any case/spacing) | No-op; pass `allow_duplicate=True` to force it |
| Blank or non-string constraint | `ValueError` / `TypeError` |
| Index out of range | `IndexError` (insert positions are not silently clamped like `list.insert`) |
| `drop_constraint(True)` | `TypeError`: booleans are rejected as indices |
| `numpy.int64` index | Accepted |
| Dropping the last constraint | `ValueError`: a prompt always keeps at least one |
| `add_constraints("one string")` | `TypeError`: pass a list |

### Conditional edits with `when=`

Every edit accepts `when=`, a bool or a zero-argument callable. When it is falsy the
call does nothing, so conditional prompt building stays on one line:

```python
(
    prompt
    .add_constraint("Answer in French.", when=user.locale == "fr")
    .add_constraint("Include SLA details.", when=lambda: account.is_enterprise)
    .drop_constraint("Never promise refunds.", when=user.is_admin, missing_ok=True)
)
```

### Role, aim, tone, context and output

```python
prompt.set_role("You are a senior support engineer.")   # alias: update_role
prompt.append_role("You specialise in payments.")         # adds to the existing text
prompt.set_aim("Classify and draft a reply.")             # alias: update_aim
prompt.append_aim("Flag fraud signals.")
prompt.set_tone("Warm and professional")                  # alias: update_tone
prompt.set_context("Customer tier: Gold")                 # alias: update_context
prompt.append_context("Open incidents: none")             # new paragraph
prompt.clear_context()

prompt.set_output_format(Ticket)          # Pydantic class (aliases: set_output, update_output_format)
prompt.set_output_format("markdown")      # or a keyword / description
prompt.set_anti_hallucination(False)

prompt.add_example(input="App crashes on login", output='{"category": "Technical", ...}')
prompt.drop_example(0)
```

`set_output_format(Ticket())` (an *instance*) raises `TypeError` that tells you to
pass the class.

### Several fields at once

`update()` validates all changes together and applies them atomically:

```python
prompt.update(role="You are a SQL expert.", tone="Terse", output_format="json")
prompt.update(output="json")   # AttributeError: ... Did you mean 'output_format'?
```

## Copies vs in-place edits

Mutators change the prompt in place. When a prompt is shared (for example a kit's
`default_prompt` used by many requests or threads), derive a per-request copy
instead:

```python
base = RactoPrompt(...)

per_request = base.with_constraint("Answer in French.")         # new prompt
trimmed     = base.without_constraint(0)                         # new prompt
variant     = base.with_updates(tone="Playful", when=is_beta)    # new prompt
clone       = base.copy_prompt()                                 # deep, independent copy
```

The original `base` is not changed. Edits never mutate a constraint list in place,
so a `model_copy()` of a prompt cannot see later edits to the original.

## Locking

Lock shared prompts so accidental in-place edits fail loudly:

```python
from ractogateway import PromptLockedError

base.lock()
base.is_locked                       # True
base.with_constraint("OK on a copy") # works: copies are unlocked
try:
    base.add_constraint("Not allowed")
except PromptLockedError:
    ...
base.unlock()
```

A lock prevents accidental edits. It is not a security boundary: code that can
call `unlock()` can still change the prompt.

## Chain-of-thought and prompts

`ChatConfig(chain_of_thought=True)` adds a step-by-step reasoning constraint to a
*copy* of the prompt. It is idempotent: the constraint is never added twice, and your
original prompt is untouched. See {doc}`chain_of_thought`.

## Attachments

`RactoFile` wraps images, PDFs and text files for multimodal requests:

```python
from ractogateway import RactoFile

config = ChatConfig(
    user_message="What is on this invoice?",
    attachments=[RactoFile.from_path("invoice.png")],
)
```

For full API details see [api/prompts](../api/prompts.md).
