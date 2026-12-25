//! A way out of a thinking loop: a reasoning that repeats one short sequence of tokens (`q= ? q= ? q= ?`) and does not
//! leave it by itself, as each repeat makes the next one likelier. The guard sees the loop in the token ids and bans
//! the loop's own tokens for a moment, so the model goes on with the best of the others. It adds no text, takes nothing
//! back and knows nothing of the model, so any decoder can use it: it gives `saw` each reasoning token, and the
//! `Sampler` applies the ban.

/// The longest sequence that counts as a loop, how often it must stand in a row, and over how many tokens at least.
const PERIOD: usize = 32;
const TIMES: usize = 8;
const TOKENS: usize = 48;
/// Alarms for the same loop: up to `GENTLE` the best token outside the loop goes next, up to `DEEPER` one rank lower
/// each time, up to `RANDOM` one of the best `BEST`; the next one ends the reasoning. So do `ALL` alarms without a pause.
const GENTLE: usize = 6;
const DEEPER: usize = 9;
const RANDOM: usize = 12;
const BEST: usize = 5;
const ALL: usize = 24;
/// The longest ban in tokens; it grows by one from alarm to alarm.
const BAN: usize = 5;
/// A loop is over after this many tokens without an alarm.
const QUIET: usize = 200;

/// What `LoopGuard::saw` found at a token.
#[derive(Debug, PartialEq)]
pub enum Seen {
    /// The sequence repeats; its tokens are banned for a moment. The number counts the alarms for this loop.
    Loop(Vec<u32>, usize),
    /// Nothing helped: the decoder ends the reasoning.
    GiveUp(usize),
    /// The reasoning went on without the loop, after this many alarms.
    Over(usize),
}

#[derive(Clone, Debug, Default)]
pub struct LoopGuard {
    /// The tokens that end a reply: banned with the loop's, as the best of the others may be one of them.
    eos: Vec<u32>,
    /// The last reasoning tokens since the last alarm.
    tail: Vec<u32>,
    /// The tokens of the last loop, and the alarms for it.
    set: Vec<u32>,
    alarm: usize,
    /// All alarms since the last pause, and the tokens since the last one.
    all: usize,
    since: usize,
    /// How many ranks the first token of the ban goes down.
    skip: usize,
}

/// The period with which the end of `t` repeats at least `TIMES` times and over at least `TOKENS` tokens.
fn period(t: &[u32]) -> Option<usize> {
    (1..=PERIOD).find(|&p| {
        let n = p * TIMES.max(TOKENS.div_ceil(p));
        t.len() >= n && t[t.len() - n..].iter().zip(&t[t.len() - n + p..]).all(|(a, b)| a == b)
    })
}

impl LoopGuard {
    /// A guard for a reply that the tokens `eos` end.
    pub fn new(eos: &[u32]) -> Self {
        LoopGuard { eos: eos.to_vec(), ..Default::default() }
    }

    /// Forgets all it saw: the reasoning is over.
    pub fn reset(&mut self) {
        *self = LoopGuard { eos: std::mem::take(&mut self.eos), ..Default::default() };
    }

    /// The reply has the reasoning token `t`.
    pub fn saw(&mut self, t: u32) -> Option<Seen> {
        self.since += 1;
        if self.tail.len() == 2 * PERIOD * TIMES { self.tail.drain(..PERIOD * TIMES); }
        self.tail.push(t);
        if let Some(p) = period(&self.tail) {
            let seq = self.tail[self.tail.len() - p..].to_vec();
            let mut set = seq.clone();
            set.sort_unstable();
            set.dedup();
            self.alarm = if set == self.set { self.alarm + 1 } else { 1 };
            (self.set, self.since) = (set, 0);
            self.all += 1;
            self.tail.clear();
            if self.alarm > RANDOM || self.all > ALL {
                let n = self.all;
                self.reset();
                return Some(Seen::GiveUp(n));
            }
            self.skip = match self.alarm {
                ..=GENTLE => 0,
                ..=DEEPER => self.alarm - GENTLE,
                // The same choice in every run: it hangs on the number of alarms alone.
                _ => (self.all as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29) as usize % BEST,
            };
            return Some(Seen::Loop(seq, self.alarm));
        }
        if self.all > 0 && self.since == QUIET {
            let n = self.all;
            (self.set, self.alarm, self.all) = (vec![], 0, 0);
            return Some(Seen::Over(n));
        }
        None
    }

    /// A ban holds for one of the next two tokens: a decoder then takes them from the logits one by one, without a draft
    /// that skips the sampler. The ban starts with the second token after the alarm, as a draft may have settled the
    /// first already: so a reply is the same with drafts and without.
    pub fn active(&self) -> bool {
        self.alarm > 0 && self.since <= self.alarm.min(BAN)
    }

    /// Bans the loop's tokens in the logits of the next token, where a ban holds.
    pub fn apply(&self, logits: &mut [f32]) {
        if !self.active() || self.since == 0 { return; }
        let mut ban = |t: usize| if let Some(l) = logits.get_mut(t) { *l = f32::NEG_INFINITY; };
        for &t in self.set.iter().chain(&self.eos) { ban(t as usize); }
        if self.since == 1 {
            for _ in 0..self.skip { let best = crate::ops::argmax(logits); logits[best] = f32::NEG_INFINITY; }
        }
    }

    /// `saw` for a decoder, with a line in the log; true: the decoder ends the reasoning.
    pub fn watch(&mut self, t: u32, tok: &crate::tokenizer::Tokenizer) -> bool {
        match self.saw(t) {
            Some(Seen::Loop(seq, n)) => crate::say!("thinking loop: {:?} repeats, its tokens are banned for the next {} (alarm {n})", tok.decode(&seq).unwrap_or_default(), n.min(BAN)),
            Some(Seen::Over(n)) => crate::say!("thinking loop: over after {n} alarms"),
            Some(Seen::GiveUp(n)) => { crate::say!("thinking loop: still there after {n} alarms, the reasoning ends"); return true; }
            None => {}
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::Sampler;

    /// A model that repeats 1 2 3; the best of its other tokens is 4, then 5, and so on. With `leaves` it goes on without
    /// the loop once it wrote a 4.
    fn run(leaves: bool, n: usize) -> (Vec<u32>, Vec<Seen>) {
        let (mut smp, mut out, mut seen) = (Sampler::greedy(), vec![], vec![]);
        while out.len() < n {
            let mut l: Vec<f32> = (0..2000).map(|i| -(i as f32)).collect();
            l[0] = -9999.0;
            let next = if leaves && out.contains(&4) { 100 + out.len() } else { out.last().map_or(1, |&t| if t < 3 { t as usize + 1 } else { 1 }) };
            l[next] = 100.0;
            out.push(smp.pick(&l).unwrap() as u32);
            seen.extend(smp.guard.saw(out[out.len() - 1]));
            if matches!(seen.last(), Some(Seen::GiveUp(_))) { break; }
        }
        (out, seen)
    }

    #[test]
    fn a_short_loop_is_seen_and_a_list_is_not() {
        let looped: Vec<u32> = [9, 8, 7, 6].into_iter().chain([1, 2, 3].into_iter().cycle().take(60)).collect();
        assert_eq!(period(&looped), Some(3));
        assert_eq!(period(&looped[..30]), None);
        let list: Vec<u32> = (0..200).flat_map(|i| [1, 2, 1000 + i]).collect();
        assert_eq!(period(&list), None);
        // seven times is not a loop yet, whatever its length
        assert_eq!(period(&(0..32).cycle().take(7 * 32).collect::<Vec<u32>>()), None);
        assert_eq!(period(&(0..32).cycle().take(8 * 32).collect::<Vec<u32>>()), Some(32));
    }

    /// Without a loop nothing changes: no ban, and the picks are the bare sampler's.
    #[test]
    fn no_loop_no_change() {
        let mut g = LoopGuard::default();
        for t in 0..5000u32 { assert_eq!(g.saw(t % 700), None); assert!(!g.active()); }
        let mut l = vec![1.0, 3.0, 2.0];
        g.apply(&mut l);
        assert_eq!(l, [1.0, 3.0, 2.0]);
    }

    /// The first way out that holds ends it, and the count starts again after a pause.
    #[test]
    fn one_nudge_is_enough_where_the_model_goes_on() {
        let (_, seen) = run(true, 400);
        assert!(matches!(&seen[..], [Seen::Loop(s, 1), Seen::Over(1)] if s.len() == 3), "{seen:?}");
    }

    /// A loop that always comes back: six gentle alarms with a growing ban, three that go one rank deeper each time,
    /// three among the best five, and then the reasoning ends.
    #[test]
    fn a_stubborn_loop_goes_through_all_steps() {
        let (out, seen) = run(false, 5000);
        assert_eq!(seen.len(), RANDOM + 1);
        assert_eq!(seen.last(), Some(&Seen::GiveUp(RANDOM + 1)));
        // the runs of tokens outside the loop: one for each alarm
        let runs: Vec<&[u32]> = out.split(|t| (1..4).contains(t)).filter(|r| !r.is_empty()).collect();
        assert_eq!(runs.iter().map(|r| r.len()).collect::<Vec<_>>(), [1, 2, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5]);
        // the best token outside the loop is 4
        assert!(runs[..6].iter().all(|r| r[0] == 4));
        assert_eq!([runs[6][0], runs[7][0], runs[8][0]], [5, 6, 7]);
        assert!(runs[9..].iter().all(|r| (4..4 + BEST as u32).contains(&r[0])));
        assert!(runs.iter().all(|r| r[1..].iter().all(|&t| t == 4)));
        assert_eq!(run(false, 5000).0, out, "the same in every run");
    }

    /// The end of the reply is no way out, even where it is the best of the other tokens.
    #[test]
    fn a_ban_does_not_end_the_reply() {
        let mut g = LoopGuard::new(&[9]);
        assert!((0..60).any(|_| g.saw(1).is_some()));
        g.saw(1);
        let mut l = vec![0.0; 12];
        (l[1], l[9], l[4]) = (9.0, 8.0, 7.0);
        g.apply(&mut l);
        assert_eq!(crate::ops::argmax(&l), 4);
        g.reset();
        assert!(!g.active() && g.eos == [9]);
    }

    /// Two loops in turns never reach the last step of one: the sum of the alarms ends them.
    #[test]
    fn loops_in_turns_end_too() {
        let (mut g, mut n) = (LoopGuard::default(), 0);
        let end = (0..100).find_map(|k| (0..TOKENS as u32).find_map(|i| { n += 1; g.saw(k % 2 * 10 + i % 2).filter(|s| matches!(s, Seen::GiveUp(_))) }));
        assert_eq!(end, Some(Seen::GiveUp(ALL + 1)));
        assert!(n <= (ALL + 1) * TOKENS);
    }
}
