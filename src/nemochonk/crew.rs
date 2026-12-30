//! The threads that compute a layer's CPU experts beside the route's worker. A token asks for them some 24 times, 100 to 200 us apart: a
//! pool finds its threads asleep each time and wakes them one after the other, 13 us until the average one is there. These are woken when
//! the card says that a layer begins (`wake`), some 40 us before its request, and sleep again once its answer is out, so none spins in a
//! prompt, between two layers or between two answers. The caller waits for the threads that took part, not for one whose core another program has.
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release, SeqCst}};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Awake this long after `wake` when no job comes: a layer without CPU experts.
const AWAKE: Duration = Duration::from_micros(150);

/// `slot`: the job the thread is in (odd), or it is in none.
#[repr(align(128))]
struct Helper { slot: AtomicU64, asleep: AtomicBool, thread: OnceLock<std::thread::Thread> }
#[repr(align(128))]
struct Alone<T>(T);

pub(super) struct Crew {
    /// Odd: that job is open; even: closed.
    state: Alone<AtomicU64>,
    /// Calls of `wake`.
    signal: Alone<AtomicU64>,
    job: UnsafeCell<Option<*const (dyn Fn() + Sync)>>,
    helpers: Vec<Helper>,
    stop: AtomicBool,
    broken: AtomicBool,
}
// SAFETY: `job` is written by `run` alone while the state is even and no helper is in a job, and read by helpers between their two
// stores to `slot`, for which `run` waits.
unsafe impl Sync for Crew {}
unsafe impl Send for Crew {}

impl Crew {
    fn new(helpers: usize) -> Crew {
        Crew { state: Alone(AtomicU64::new(0)), signal: Alone(AtomicU64::new(0)), job: UnsafeCell::new(None), stop: false.into(), broken: false.into(),
            helpers: (0..helpers).map(|_| Helper { slot: 0.into(), asleep: false.into(), thread: OnceLock::new() }).collect() }
    }

    /// Run `f` on the caller and on every helper that comes before the caller is through with it. One caller at a time.
    pub fn run(&self, f: &(dyn Fn() + Sync)) {
        let s = self.state.0.load(Relaxed) + 1;
        debug_assert!(s % 2 == 1);
        // SAFETY: see `Sync`; the pointer is not used after this returns.
        unsafe { *self.job.get() = Some(std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(f)) };
        /// Closes the job and waits for its helpers, also when `f` panics here.
        struct Close<'a>(&'a Crew, u64);
        impl Drop for Close<'_> {
            fn drop(&mut self) {
                self.0.state.0.store(self.1 + 1, SeqCst);
                for h in &self.0.helpers {
                    let mut n = 0u32;
                    while h.slot.load(SeqCst) == self.1 { n += 1; if n < 4096 { std::hint::spin_loop() } else { std::thread::yield_now() } }
                }
            }
        }
        self.state.0.store(s, SeqCst);
        let close = Close(self, s);
        self.unpark();
        f();
        drop(close);
        assert!(!self.broken.load(Relaxed), "a CPU expert thread panicked");
    }

    fn unpark(&self) { for t in self.helpers.iter().filter(|h| h.asleep.load(SeqCst)).filter_map(|h| h.thread.get()) { t.unpark(); } }
    /// A job is about to come: whoever sleeps gets up.
    pub fn wake(&self) { self.signal.0.fetch_add(1, SeqCst); self.unpark(); }
    fn end(&self) { self.stop.store(true, SeqCst); self.unpark(); }

    fn help(&self, i: usize) {
        let h = &self.helpers[i];
        let _ = h.thread.set(std::thread::current());
        let (mut last, mut signal, mut t, mut n, mut awake) = (0u64, 0u64, Instant::now(), 0u32, Duration::ZERO);
        loop {
            let s = self.state.0.load(Acquire);
            if s % 2 == 1 && s != last {
                last = s;
                h.slot.store(s, SeqCst);
                if self.state.0.load(SeqCst) == s {
                    // SAFETY: `run` keeps the job until this slot is left.
                    let f = unsafe { &*(*self.job.get()).unwrap() };
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() { self.broken.store(true, Relaxed); }
                }
                h.slot.store(s + 1, Release);
                // Nothing to wait for: the next look at the signal comes at once.
                (n, awake) = (31, Duration::ZERO);
                continue;
            }
            std::hint::spin_loop();
            n = n.wrapping_add(1);
            if n % 32 != 0 { continue; }
            if self.stop.load(Relaxed) { return; }
            let g = self.signal.0.load(Relaxed);
            if g != signal { (signal, t, awake) = (g, Instant::now(), AWAKE); }
            if t.elapsed() < awake { continue; }
            h.asleep.store(true, SeqCst);
            let s = self.state.0.load(SeqCst);
            if !(s % 2 == 1 && s != last) && self.signal.0.load(SeqCst) == signal && !self.stop.load(SeqCst) { std::thread::park(); }
            h.asleep.store(false, SeqCst);
            t = Instant::now();
        }
    }
}

/// Run `f` on a thread of `pool` with the pool's other threads as its crew, until `f` is through.
pub(super) fn with(pool: &rayon::ThreadPool, f: impl FnOnce(Arc<Crew>) + Send) {
    let crew = Arc::new(Crew::new(pool.current_num_threads() - 1));
    let f = Mutex::new(Some(f));
    pool.broadcast(|c| {
        if c.index() > 0 { crew.help(c.index() - 1); return; }
        struct End<'a>(&'a Crew);
        impl Drop for End<'_> { fn drop(&mut self) { self.0.end(); } }
        let _end = End(&crew);
        let f = f.lock().unwrap().take().unwrap();
        f(crew.clone());
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// Every job is done once however the threads come, sleep and wake; a panic of one reaches the caller, and the pool ends.
    #[test]
    fn jobs_run_once_awake_and_asleep() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(6).build().unwrap();
        with(&pool, |crew| {
            for i in 0..3000usize {
                if i % 3 == 0 { crew.wake(); }
                let (next, sum) = (AtomicUsize::new(0), AtomicUsize::new(0));
                crew.run(&|| loop { let k = next.fetch_add(1, Relaxed); if k >= 40 { break; } sum.fetch_add(k + i, Relaxed); });
                assert_eq!(sum.load(Relaxed), 780 + 40 * i);
                if i % 500 == 0 { let t0 = Instant::now(); while !crew.helpers.iter().all(|h| h.asleep.load(SeqCst)) { assert!(t0.elapsed() < Duration::from_secs(5), "a thread spins on"); std::thread::sleep(AWAKE); } }
            }
            let me = std::thread::current().id();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crew.run(&|| if std::thread::current().id() != me { panic!("on purpose") } else { std::thread::sleep(Duration::from_millis(20)) })));
            assert!(r.is_err());
        });
    }
}
