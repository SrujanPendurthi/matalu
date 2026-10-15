"""matalu command agent — spoken instruction to AppleScript, via mlx-lm.

The long-tail half of voice commands. The fast verbs ("open Chrome", "new tab")
never reach here; this handles everything else by writing a script for macOS to
run. Deliberately *not* a GUI agent: macOS is scriptable, so this is code
generation, and a bad output fails to compile instead of clicking the wrong
thing.

Protocol (same shape as clean_sidecar.py — persistent, one line per request):
  stdin  : {"text": "send an email to John saying the deck is ready"}
  stdout : {"type":"ready"} once warm, then one reply per request, in order:
             {"script": "tell application \\"Mail\\" ..."}
           A failure answers {"error": "..."}.
  stderr : human-readable logs.

The Rust side vets every script before running it (`agent.rs::vet_script`) —
nothing here is a safety boundary, and this file must not be treated as one.

Run `python3 agent.py --selftest` to exercise the pure text handling without
loading the model.
"""
import json
import os
import sys

# Measured, not assumed (`training/eval_commands.py`, 15 fixtures): the
# code-specialized 7B ties Qwen3-8B on scripts that compile (10/15) and beats it
# on the other two columns, while being smaller and — unlike Qwen3-8B, a
# reasoning model — not spending the token budget thinking first.
DEFAULT_REPO_ID = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
REPO_ID = os.environ.get("MATALU_AGENT_MODEL", "")
_SIDECAR_DIR = os.path.dirname(os.path.abspath(__file__))

MAX_TOKENS = int(os.environ.get("MATALU_AGENT_MAX_TOKENS", "400"))

SYSTEM_PROMPT = """You turn a spoken instruction into AppleScript for macOS.

Output rules:
- Output AppleScript source and nothing else. No explanation, no markdown fences, no commentary.
- Always act through an application: `tell application "Name" ... end tell`, or `open location "url"` for a web address.
- Use only applications that plainly exist on a Mac (Safari, Google Chrome, Mail, Calendar, Notes, Reminders, Finder, Messages, System Events).
- Never use `do shell script`. Never delete, erase, or empty anything.
- To create something, use `make new <thing> with properties {...}`. Do not drive the interface with `keystroke` or `key code` — those depend on which window has focus and break silently.
- For email, open a visible outgoing message for the user to review. Do not send it.
- If the instruction cannot be done with AppleScript, output exactly: CANNOT

Example
Instruction: open hacker news in chrome
tell application "Google Chrome"
	activate
	open location "https://news.ycombinator.com"
end tell

Example
Instruction: make a note that says buy milk
tell application "Notes"
	activate
	make new note at folder "Notes" with properties {name:"Buy milk", body:"Buy milk"}
end tell

Example
Instruction: email sam@example.com about lunch
tell application "Mail"
	activate
	set msg to make new outgoing message with properties {subject:"Lunch", content:"Are you free for lunch?", visible:true}
	tell msg to make new to recipient at end of to recipients with properties {address:"sam@example.com"}
end tell"""


def log(msg: str) -> None:
    sys.stderr.write(f"[agent] {msg}\n")
    sys.stderr.flush()


def resolve_model() -> str:
    """Same three-tier precedence as the other three models."""
    if REPO_ID:
        return REPO_ID
    bundled = os.path.join(_SIDECAR_DIR, "models", DEFAULT_REPO_ID.split("/")[-1])
    if os.path.isdir(bundled):
        return bundled
    return DEFAULT_REPO_ID


# Chat-template end markers that reach the text when a model's EOS id is not in
# the tokenizer's stop set. Measured: Qwen2.5-Coder-7B ends every script with a
# literal `<|im_end|>`, which made 15/15 otherwise-valid scripts fail to compile.
END_MARKERS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>")


def unwrap(out: str) -> str:
    """Strip the wrappers a model adds no matter what you ask.

    Kept pure and separately tested — a fence or a stray end marker reaches
    osascript as a syntax error, which looks identical to the model writing bad
    AppleScript. That exact confusion scored a good model 0/15 once already.
    """
    out = out.strip()
    for marker in END_MARKERS:
        if marker in out:
            out = out.split(marker)[0]
    # A reasoning model narrates before it answers. `enable_thinking=False` turns
    # this off where it is supported; this is the backstop for where it isn't.
    if "</think>" in out:
        out = out.split("</think>")[-1]
    out = out.strip()
    if out.startswith("```"):
        body = out[3:]
        if body.endswith("```"):
            body = body[:-3]
        lines = body.split("\n")
        if lines and lines[0].strip().lower() in ("applescript", "apple", "script", ""):
            lines = lines[1:]
        out = "\n".join(lines).strip()
    # Some models prefix a stray label even when told not to.
    for label in ("AppleScript:", "Script:"):
        if out.startswith(label):
            out = out[len(label):].strip()
    return out


def chat_prompt(tokenizer, text: str):
    """Render the chat prompt, asking a reasoning model not to reason.

    A thinking model spends the whole token budget narrating and then gets cut
    off mid-thought — measured: Qwen3-8B produced a usable script for 9 of 15
    fixtures and compiled 0, purely from this. `enable_thinking` is a Qwen3
    template variable; templates that don't define it reject the kwarg, hence the
    fallback rather than a version check.
    """
    msgs = build_messages(text)
    try:
        return tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, add_generation_prompt=True)


def build_messages(text: str) -> list:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Instruction: {text}"},
    ]


def main() -> None:
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    import mlx.core as mx

    model_src = resolve_model()
    log(f"loading {model_src}")
    model, tokenizer = load(model_src)
    sampler = make_sampler(temp=0.0)

    def write(text: str) -> str:
        prompt = chat_prompt(tokenizer, text)
        out = generate(model, tokenizer, prompt, max_tokens=MAX_TOKENS, sampler=sampler)
        script = unwrap(out)
        if script.strip() == "CANNOT" or not script:
            raise ValueError("no AppleScript can do that")
        return script

    # Warm the model so the first real command isn't also paying for the first
    # forward pass — the same reason both other sidecars warm before `ready`.
    write("open safari")
    sys.stdout.write(json.dumps({"type": "ready"}) + "\n")
    sys.stdout.flush()
    log("ready")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            reply = {"script": write(json.loads(line)["text"])}
        except Exception as e:  # noqa: BLE001 — every failure is reported, never fatal
            reply = {"error": str(e)}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
        mx.clear_cache()

    log("stdin closed; exiting")


def selftest() -> None:
    assert resolve_model()
    assert unwrap("```applescript\ntell application \"Safari\" to activate\n```") == (
        'tell application "Safari" to activate'
    )
    assert unwrap("```\nfoo\n```") == "foo"
    assert unwrap("AppleScript: tell application \"Mail\" to activate") == (
        'tell application "Mail" to activate'
    )
    assert unwrap("  tell application \"Mail\" to activate  ") == (
        'tell application "Mail" to activate'
    )
    assert unwrap("<think>\nlet me think\n</think>\n\ntell application \"Music\" to play") == (
        'tell application "Music" to play'
    )
    # The end marker that scored Qwen2.5-Coder 0/15 before this existed.
    assert unwrap('tell application "Music" to play<|im_end|>') == (
        'tell application "Music" to play'
    )
    assert unwrap('tell application "Music" to play\n<|im_end|>\ntrailing') == (
        'tell application "Music" to play'
    )
    msgs = build_messages("open chrome")
    assert msgs[0]["role"] == "system" and "AppleScript" in msgs[0]["content"]
    assert msgs[1]["content"] == "Instruction: open chrome"
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        try:
            main()
        except (KeyboardInterrupt, BrokenPipeError):
            pass
        except Exception as e:  # noqa: BLE001
            log(f"failed: {e}")
            sys.exit(1)
