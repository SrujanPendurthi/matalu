"""matalu meeting-notes sidecar — Qwen3-4B-Instruct via mlx-lm.

Batch tool, like `diarize.py` and unlike the two streaming sidecars: run once
when a meeting stops, it loads the model, writes the notes, and exits. Nothing
stays resident, so a 2.3 GB model costs no RAM between meetings.

    echo '{"notes": "- pricing pushback", "transcript": "Speaker 1: ..."}' \
        | python3 notes.py

Protocol:
  stdin  : one JSON object — {"notes": str, "transcript": str}. `notes` is what
           the user typed during the meeting and may be empty.
  stdout : {"markdown": "## Summary\\n..."}
  failure: exits non-zero with a message on stderr. The Rust side then saves the
           raw notes and transcript unenhanced — a meeting is never lost to a
           model problem.

Run `python3 notes.py --selftest` to exercise the pure text handling without
loading the model.
"""
import json
import os
import sys

REPO_ID = os.environ.get("MATALU_NOTES_MODEL", "")
DEFAULT_REPO_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
_SIDECAR_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLED_DIR = os.path.join(_SIDECAR_DIR, "models", "Qwen3-4B-Instruct-2507-4bit")

# Cap on how much transcript reaches the model. Qwen3 has room for far more, but
# prefill is linear and a two-hour meeting would sit there for minutes.
MAX_CHARS = int(os.environ.get("MATALU_NOTES_MAX_CHARS", "24000"))

# Fixed, not scaled to the input like the cleanup sidecar's `budget()`. Cleanup
# output is bounded by its input; a summary's is not, so an unbounded budget
# would let a repetition loop run for thousands of tokens.
MAX_TOKENS = int(os.environ.get("MATALU_NOTES_MAX_TOKENS", "800"))

SECTIONS = ("Summary", "Key points", "Decisions", "Action items")

SYSTEM_PROMPT = """You write meeting notes from a transcript.

Output exactly these markdown sections, in this order, and nothing else:

## Summary
## Key points
## Decisions
## Action items

Rules:
- Use only what the transcript says. Never add facts, names, dates, or numbers that are not in it.
- The user's own notes are the outline: cover what they wrote about first, and use the transcript to fill in the detail they did not have time to write.
- Attribute to speakers by the names in the transcript when it matters who said it.
- Write "None." under a section the transcript gives you nothing for.
- Be brief. Bullets, not paragraphs. No preamble, no closing remarks."""


def log(msg: str) -> None:
    sys.stderr.write(f"[notes] {msg}\n")
    sys.stderr.flush()


def resolve_model() -> str:
    """Same three-tier precedence as the other two models."""
    if REPO_ID:
        return REPO_ID
    if os.path.isdir(BUNDLED_DIR):
        return BUNDLED_DIR
    return DEFAULT_REPO_ID


def truncate(transcript: str, limit: int = MAX_CHARS) -> str:
    """Keep the *tail* of an over-long transcript.

    Decisions and action items land at the end of a meeting, and those are the
    two sections a reader actually acts on — so the opening is what gets cut.

    ponytail: tail-truncate. Map-reduce over chunks if long meetings start
    losing an opening that mattered.
    """
    if len(transcript) <= limit:
        return transcript
    return "…\n" + transcript[-limit:]


def build_prompt(notes: str, transcript: str) -> str:
    """The user turn. Notes first — they are the outline the model follows."""
    notes = notes.strip()
    notes_block = notes if notes else "(none written)"
    return (
        f"The user's notes from the meeting:\n{notes_block}\n\n"
        f"Transcript:\n{truncate(transcript).strip()}"
    )


def strip_fence(out: str) -> str:
    """Small instruct models like to wrap markdown in a fence. Unwrap it."""
    out = out.strip()
    if not out.startswith("```"):
        return out
    body = out[3:]
    if body.endswith("```"):
        body = body[:-3]
    lines = body.split("\n")
    # Drop an opening language tag ("markdown", "md") but not a real first line.
    if lines and lines[0].strip().lower() in ("markdown", "md", ""):
        lines = lines[1:]
    return "\n".join(lines).strip()


def summarize(notes: str, transcript: str) -> str:
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model_src = resolve_model()
    log(f"loading {model_src}")
    model, tokenizer = load(model_src)

    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(notes, transcript)},
        ],
        add_generation_prompt=True,
    )
    log(f"prompt {len(prompt)} tokens; generating up to {MAX_TOKENS}")
    out = generate(
        model,
        tokenizer,
        prompt,
        max_tokens=MAX_TOKENS,
        sampler=make_sampler(temp=0.0),
    )
    return strip_fence(out)


def selftest() -> None:
    assert resolve_model()  # never empty

    # Truncation keeps the tail, not the head — the whole point.
    long = "a" * 100 + "THE END"
    cut = truncate(long, 10)
    assert cut.endswith("THE END"), cut
    assert "a" * 100 not in cut
    assert truncate("short", 10) == "short"

    p = build_prompt("- pricing", "Speaker 1: hello")
    assert "- pricing" in p and "Speaker 1: hello" in p
    # An empty notes pane must still produce a usable prompt.
    assert "(none written)" in build_prompt("   ", "Speaker 1: hello")

    assert strip_fence("```markdown\n## Summary\nx\n```") == "## Summary\nx"
    assert strip_fence("## Summary\nx") == "## Summary\nx"

    # stdin JSON round trip, exactly as main() reads it.
    req = json.loads('{"notes": "n", "transcript": "t"}')
    assert req["notes"] == "n" and req["transcript"] == "t"

    print("selftest ok")


def main() -> None:
    req = json.loads(sys.stdin.read())
    transcript = req.get("transcript", "").strip()
    if not transcript:
        raise ValueError("empty transcript; nothing to summarize")
    markdown = summarize(req.get("notes", ""), transcript)
    if not markdown:
        raise ValueError("model returned nothing")
    sys.stdout.write(json.dumps({"markdown": markdown}))
    sys.stdout.flush()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        try:
            main()
        except (KeyboardInterrupt, BrokenPipeError):
            pass
        except Exception as e:  # noqa: BLE001 — the exit code is the contract
            log(f"failed: {e}")
            sys.exit(1)
