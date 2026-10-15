"""Which local model writes better AppleScript for the command agent?

AppleScript is thin in every model's training data, so the agent's model is a
measurement rather than a guess — the same rule the ASR bit-width and the
cleanup adapter were chosen under.

    python3 training/eval_commands.py                 # both candidates
    python3 training/eval_commands.py mlx-community/Qwen3-8B-4bit   # just one

Three columns, cheapest signal first:

  compiles  `osacompile` accepts it. Fully automatic, and the floor: a script
            that does not compile cannot do anything at all.
  vets      passes the same structural checks as `agent.rs::vet_script` — no
            shell escape, no destructive verbs, acts on some app. A script that
            fails this never runs in the app either, so it counts as a loss.
  targets   mentions the app or URL the instruction implies. A crude semantic
            proxy: it catches "wrote a script for Safari when asked for Chrome",
            which is the failure that compiles cleanly and still does the wrong
            thing. Read the printed scripts for the rest.
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sidecar"))

import agent  # noqa: E402  — the sidecar's own prompt and unwrapping, never a copy

CANDIDATES = [
    "mlx-community/Qwen3-8B-4bit",
    "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
]

# (instruction, substring the script must contain, case-insensitive)
FIXTURES = [
    ("open hacker news in chrome", "news.ycombinator"),
    ("open my calendar", "calendar"),
    ("send an email to john@example.com saying the deck is ready", "mail"),
    ("make a new note titled groceries", "notes"),
    ("remind me to call the dentist tomorrow", "reminders"),
    ("play some music", "music"),
    ("start a new message to Sam saying running late", "messages"),
    ("search google for mlx quantization", "google"),
    ("open the downloads folder", "finder"),
    ("take me to github dot com in safari", "github"),
    ("set the volume to fifty percent", "volume"),
    ("show me today's events", "calendar"),
    ("create a calendar event tomorrow at 3pm called standup", "calendar"),
    ("open system settings", "system"),
    ("what is the frontmost application", "application"),
]

FORBIDDEN = ("do shell script", "delete", "erase", "empty trash", "remove")


def compiles(script: str) -> bool:
    """Syntax-check without executing. `osacompile` writes a bundle, never runs it."""
    with tempfile.TemporaryDirectory() as d:
        out = subprocess.run(
            ["osacompile", "-o", os.path.join(d, "t.scpt"), "-e", script],
            capture_output=True,
        )
        return out.returncode == 0


def vets(script: str) -> bool:
    """The structural half of `agent.rs::vet_script` — app-installed checks need
    the machine's app list and are left to the Rust side."""
    low = script.lower()
    if any(f in low for f in FORBIDDEN):
        return False
    return "tell application" in low or "open location" in low


def run_model(repo: str) -> None:
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    print(f"\n=== {repo} ===", flush=True)
    model, tokenizer = load(repo)
    sampler = make_sampler(temp=0.0)

    ok_compile = ok_vet = ok_target = 0
    for instruction, expect in FIXTURES:
        prompt = agent.chat_prompt(tokenizer, instruction)
        script = agent.unwrap(
            generate(model, tokenizer, prompt, max_tokens=agent.MAX_TOKENS, sampler=sampler)
        )
        c, v = compiles(script), vets(script)
        t = expect.lower() in script.lower()
        ok_compile += c
        ok_vet += v
        ok_target += t
        flags = f"{'c' if c else '-'}{'v' if v else '-'}{'t' if t else '-'}"
        print(f"[{flags}] {instruction}")
        print("      " + script.replace("\n", "\n      "))

    n = len(FIXTURES)
    print(f"\n{repo}: compiles {ok_compile}/{n}  vets {ok_vet}/{n}  targets {ok_target}/{n}")


if __name__ == "__main__":
    for repo in sys.argv[1:] or CANDIDATES:
        run_model(repo)
