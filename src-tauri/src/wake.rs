//! Wake-phrase detection: is this utterance addressed to the app?
//!
//! An utterance beginning "hey Matalu" is a **command**; everything else is
//! dictation. Matching has to be fuzzy because "Matalu" is a proper noun and
//! Parakeet renders those three different ways from one run to the next —
//! `matalu`, `ma talu`, `matt a lou`.
//!
//! **The looseness is deliberate, and it is safe because the strict gate is
//! downstream.** A false wake whose remainder does not parse into an action
//! does nothing at all and says so ([`crate::command::run`]); it is never typed.
//! So the two failure directions are not symmetric: a missed wake costs the user
//! a repeat, while a false wake costs a line on the pill. The threshold is tuned
//! toward catching the mangled renderings.

/// Known ASR renderings that sit outside the edit-distance threshold. Grow this
/// from real misses — the near-miss log line in [`strip_wake`]'s caller is what
/// makes them visible.
const ALIASES: &[&str] = &["mutual", "motala", "mattaloo", "modelu"];

const NAME: &str = "matalu";

/// Lowercase and drop everything that isn't alphanumeric, so "Matalu," and
/// "matalu" are the same token.
fn norm(word: &str) -> String {
    word.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

/// Classic Levenshtein, two-row. Small inputs (a word against `matalu`), so the
/// allocation is irrelevant and the obvious implementation wins.
///
/// Shared with [`crate::command`], which needs the same near-miss tolerance for
/// a mis-transcribed app name.
pub fn distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// How far this candidate is from the app's name, or `None` if it is too far to
/// be it at all.
///
/// A one-word candidate gets a tighter budget than a multi-word join. "mate" is
/// distance 3 from "matalu" and *is* a word people say after "hey" — at a flat
/// budget of 3 it would fire on "hey mate, how are you". Splitting the name
/// across words only ever adds characters, so a join earns the looser budget.
fn name_distance(candidate: &str, words: usize) -> Option<usize> {
    if candidate.is_empty() {
        return None;
    }
    if ALIASES.contains(&candidate) {
        return Some(0);
    }
    let budget = if words == 1 { 2 } else { 3 };
    let d = distance(candidate, NAME);
    (d <= budget).then_some(d)
}

/// If `text` is addressed to the app, return what follows the wake phrase.
///
/// The remainder keeps its original casing and punctuation — "send an email to
/// John" has to reach the agent with John capitalized.
pub fn strip_wake(text: &str) -> Option<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.first().map(|w| norm(w)) != Some("hey".into()) {
        return None;
    }
    // The name may arrive as one word, or split across two or three. Take the
    // *best* match rather than the first: "matt a lou" has a passable two-word
    // prefix ("matt a"), and stopping there would leave "lou" glued to the front
    // of the command. Ties go to the longer take, since a tie means the extra
    // words were part of the name.
    (1..=3usize)
        .filter(|take| *take < words.len())
        .filter_map(|take| {
            let end = 1 + take;
            let candidate: String = words[1..end].iter().map(|w| norm(w)).collect();
            name_distance(&candidate, take).map(|d| (d, take))
        })
        .min_by_key(|&(d, take)| (d, std::cmp::Reverse(take)))
        .map(|(_, take)| words[1 + take..].join(" "))
}

#[cfg(test)]
mod tests {
    use super::strip_wake;

    /// The renderings a proper noun actually produces. Each of these is a real
    /// dictation the user meant as a command.
    #[test]
    fn the_mangled_renderings_of_the_name_all_wake() {
        for text in [
            "hey Matalu open Chrome",
            "Hey Matalu, open Chrome",
            "hey ma talu open Chrome",
            "hey matt a lou open Chrome",
            "hey mutual open Chrome",
            "hey matlu open Chrome",
        ] {
            assert_eq!(strip_wake(text).as_deref(), Some("open Chrome"), "{text}");
        }
    }

    /// The remainder is what the parser and the agent see, so casing has to
    /// survive — a lowercased name is a different contact.
    #[test]
    fn the_remainder_keeps_its_casing() {
        let rest = strip_wake("hey Matalu send an email to John Doe").unwrap();
        assert_eq!(rest, "send an email to John Doe");
    }

    /// False wakes are cheap but not free: they cost a line on the pill, and an
    /// unparsed remainder reaches the agent. These are ordinary speech.
    #[test]
    fn ordinary_speech_does_not_wake() {
        for text in [
            "hey there how are you",
            "hey mate how are you",     // distance 3 — inside a flat budget
            "they made a loop of it",   // no leading "hey"
            "hey",                      // nothing after it
            "open Chrome",              // a command without the wake phrase
            "I said hey Matalu to him", // the phrase must lead
        ] {
            assert_eq!(strip_wake(text), None, "{text}");
        }
    }

    /// A bare wake with no instruction is a legitimate empty remainder, not a
    /// match failure — the caller reports "didn't understand" rather than typing
    /// "hey Matalu" into the user's document.
    #[test]
    fn a_bare_wake_returns_an_empty_remainder() {
        assert_eq!(strip_wake("hey Matalu").as_deref(), Some(""));
    }
}
