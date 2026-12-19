//! Conversion on values.
//!
//! Two values are compared by walking them together. Because every value is
//! interned, the first test is that their indices are equal, which settles
//! every pair that shares any construction history: the same definition
//! unfolded twice, the same argument evaluated under two spellings of one
//! environment, the same recursor step reached along two routes. Only when
//! that fails does the comparison reduce.
//!
//! A comparison is a machine whose state is a `Resume` and the frames on
//! `unify_stack`, so a chain of comparisons that each leave one pair to
//! decide runs in a loop.

use crate::util::{ExprPtr, FxHashMap, LevelsPtr};
use crate::nbe::{ConvMode, Resume, UnifyFrame};
use crate::tc::{
    MIXED_SLICE, MIXED_SPAWN, RACE_ARGS_SHARE, RACE_MIXED_DIV, RACE_SLICE, RACE_SLICE_FIRST,
    RACE_STACK,
};
use corosensei::stack::DefaultStack;
use corosensei::{Coroutine, CoroutineResult, Yielder};
use crate::env::{Declar, ReducibilityHint};
use crate::nbe::{ConstKind, Elim, RigidHead, SpineId, ValId, Value};
use crate::tc::TypeChecker;
use crate::util::NamePtr;

/// Whether a comparison is worth recording. A pair of neutrals with the same
/// head is settled by their arguments, which are recorded on their own; the
/// pairs worth a table entry are the ones whose answer took reduction.
fn is_cacheable(v: &Value<'_>) -> bool {
    matches!(
        v,
        Value::Pi { .. }
            | Value::Lam { .. }
            | Value::Unfold { .. }
            | Value::Rigid {
                head: RigidHead::Const(ConstKind::Recursor | ConstKind::QuotConst, ..),
                ..
            }
    )
}

/// Whether a neutral standing on this head can still fire.
fn is_iota_head(h: RigidHead<'_>) -> bool {
    matches!(h, RigidHead::Const(ConstKind::Recursor | ConstKind::QuotConst, ..))
}

fn head_eq(a: RigidHead<'_>, b: RigidHead<'_>) -> bool {
    match (a, b) {
        (RigidHead::BVar(x, _), RigidHead::BVar(y, _)) => x == y,
        (RigidHead::Local(x), RigidHead::Local(y)) => x == y,
        _ => false,
    }
}

/// The outcome of one step of a comparison: its answer, or the pair whose
/// answer it takes. A step that compares several pairs leaves the others on
/// `unify_stack` as `UnifyFrame::Next`, to follow once this pair answers yes.
/// `alt` is what the pair tries if that answer is no.
enum Step {
    Done(bool),
    Tail { depth: u32, x: ValId, y: ValId, alt: Alt },
}

/// What a pair tries before its fallback when the pairs it compared answer
/// no: nothing, or unfold both sides.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Alt {
    None,
    Unfold,
}

impl Step {
    fn tail(depth: u32, x: ValId, y: ValId) -> Step {
        Step::Tail { depth, x, y, alt: Alt::None }
    }
}

/// The work of an attempt: the checker of `nb_conv` as an address, the
/// function that runs the attempt on it, and the pair to compare.
type Job = (usize, unsafe fn(usize, *const (), u32, ValId, ValId) -> bool, u32, ValId, ValId);

/// How a turn of an attempt ends.
pub(crate) enum Turn {
    /// The slice ran out.
    Slice,
    Answer(bool),
    /// The attempt crossed `FUSE_GATE`.
    GiveUp,
    /// The shared attempt met a pair where the strategies differ.
    Fork,
    /// A thread of `ConvMode::Mixed` met such a pair, in `Vals::choice`.
    Choice,
}

pub(crate) type RaceYielder = Yielder<Job, Turn>;
type RaceAttempt = Coroutine<Job, Turn, (), DefaultStack>;

type RaceAttempts = std::cell::RefCell<([Option<RaceAttempt>; 3], Vec<DefaultStack>)>;

/// The threads of `ConvMode::Mixed` by node, the threads waiting for a job,
/// and the stacks of threads abandoned in the middle of a job.
type MixedThreads =
    std::cell::RefCell<(Vec<Option<RaceAttempt>>, Vec<RaceAttempt>, Vec<DefaultStack>)>;

thread_local! {
    /// The three attempts, each waiting for its next job, and the stacks of
    /// attempts abandoned in the middle of a job.
    static RACE_ATTEMPTS: RaceAttempts =
        std::cell::RefCell::new(([None, None, None], Vec::new()));
    static MIXED_THREADS: MixedThreads =
        std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new()));
}

/// Abandon every thread of `ConvMode::Mixed` still in the middle of a job.
fn mixed_discard_all() {
    MIXED_THREADS.with(|m| {
        let (slots, _, stacks) = &mut *m.borrow_mut();
        for mut co in slots.drain(..).flatten() {
            // SAFETY: as for a losing attempt in `nb_conv`.
            unsafe { co.force_reset() };
            stacks.push(co.into_stack());
        }
    });
}

/// A thread of `ConvMode::Mixed`: the pair it answers for its parent, as
/// `(parent, whether it compares arguments)`, the two threads it waits for,
/// which of them answered no, as whether it compares arguments, and its
/// state while another thread runs.
struct MixedNode<'t> {
    parent: Option<(usize, bool)>,
    wait: Option<(usize, usize)>,
    failed: Option<bool>,
    toggle: bool,
    resume: Option<bool>,
    state: Attempt<'t>,
    job: Job,
}

/// A coroutine that runs jobs, or `None` when no stack can be mapped.
fn race_attempt(stacks: &mut Vec<DefaultStack>) -> Option<RaceAttempt> {
    let stack = match stacks.pop() {
        Some(stack) => stack,
        None => DefaultStack::new(RACE_STACK).ok()?,
    };
    Some(Coroutine::with_stack(stack, |yielder: &RaceYielder, mut job: Job| loop {
        let (this, run, depth, x, y) = job;
        // SAFETY: the attempts and `nb_conv` take turns on one thread, and
        // `nb_conv` touches the checker only while every attempt is
        // suspended.
        let r = unsafe { run(this, yielder as *const RaceYielder as *const (), depth, x, y) };
        job = yielder.suspend(Turn::Answer(r));
    }))
}

/// The per-attempt state that `nb_conv` swaps in when it resumes an attempt.
/// The state of the checker that belongs to one attempt: the comparisons
/// it runs, the binders it opened and the caches of one call of
/// instantiation, abstraction or level substitution. A turn swaps it in and out, so an attempt
/// that suspends inside such a call finds its own state when it resumes.
struct Attempt<'t> {
    unify_stack: Vec<UnifyFrame>,
    in_conv: u32,
    conv_nested: u32,
    wrap_count: u64,
    dbj_level_counter: u32,
    eager_mode: bool,
    inst_cache: FxHashMap<(ExprPtr<'t>, u16), ExprPtr<'t>>,
    abstr_cache: FxHashMap<(ExprPtr<'t>, u16), ExprPtr<'t>>,
    abstr_cache_levels: FxHashMap<(ExprPtr<'t>, u32, u32), ExprPtr<'t>>,
    subst_cache: FxHashMap<(ExprPtr<'t>, LevelsPtr<'t>, LevelsPtr<'t>), ExprPtr<'t>>,
}

impl<'x, 't: 'x, 'p: 't> TypeChecker<'x, 't, 'p> {
    fn swap_attempt(&mut self, a: &mut Attempt<'t>) {
        use std::mem::swap;
        let ctx = &mut *self.ctx;
        swap(&mut ctx.nb.unify_stack, &mut a.unify_stack);
        swap(&mut ctx.nb.in_conv, &mut a.in_conv);
        swap(&mut ctx.nb.conv_nested, &mut a.conv_nested);
        swap(&mut ctx.nb.wrap_count, &mut a.wrap_count);
        swap(&mut ctx.dbj_level_counter, &mut a.dbj_level_counter);
        swap(&mut ctx.eager_mode, &mut a.eager_mode);
        swap(&mut ctx.expr_cache.inst_cache, &mut a.inst_cache);
        swap(&mut ctx.expr_cache.abstr_cache, &mut a.abstr_cache);
        swap(&mut ctx.expr_cache.abstr_cache_levels, &mut a.abstr_cache_levels);
        swap(&mut ctx.expr_cache.subst_cache, &mut a.subst_cache);
    }

    /// A top-level conversion alternates an attempt that compares the
    /// arguments of two applications of one constant before unfolding it
    /// (`ConvMode::Args`), one that unfolds at once (`ConvMode::Unfold`) and
    /// one that races the two choices at every such pair (`ConvMode::Mixed`),
    /// and returns the answer of the first to finish. Each attempt runs on a
    /// stack of its own and suspends after every turn. `Args` runs alone
    /// until it meets the first pair where the strategies differ
    /// (`nb_fork`), and the other two start there. A turn of `Mixed` takes
    /// `1 / RACE_MIXED_DIV` of the steps of a turn of `Unfold`. A turn of
    /// `Unfold` takes `RACE_SLICE_FIRST` steps in the first round, doubling
    /// each round up to `RACE_SLICE`, and a turn of `Args` takes
    /// `RACE_ARGS_SHARE` times as many. With `R = RACE_ARGS_SHARE` and
    /// `D = RACE_MIXED_DIV`, a conversion that `Args`, `Unfold` or `Mixed`
    /// answers in `W` steps then takes at most `(1 + 1/R + 1/(R·D)) · W`,
    /// `(R + 1 + 1/D) · W` or `(R·D + D + 1) · W` steps, plus a slice. The first answer wins, an attempt that gives up leaves the race,
    /// and the conversion gives up when every attempt does.
    pub(crate) fn nb_conv(&mut self, depth: u32, x: ValId, y: ValId) -> bool {
        if self.ctx.nb.in_conv > 0 {
            self.ctx.nb.in_conv += 1;
            self.ctx.nb.conv_nested += 1;
            let r = self.nb_unify(depth, x, y);
            self.ctx.nb.conv_nested -= 1;
            self.ctx.nb.in_conv -= 1;
            return r;
        }
        let (x, y) = (self.nb_force(depth, x), self.nb_force(depth, y));
        if x == y {
            return true;
        }
        if let Err(r) = self.nb_conv_lookup(x, y) {
            return r;
        }
        let job: Job = (self as *mut Self as usize, Self::nb_conv_attempt, depth, x, y);
        let cell: *const RaceAttempts = RACE_ATTEMPTS.with(|a| a as *const RaceAttempts);
        // SAFETY: a thread-local lives as long as its thread.
        let mut guard = unsafe { &*cell }.borrow_mut();
        let (attempts, stacks) = &mut *guard;
        let modes = [ConvMode::Args, ConvMode::Unfold, ConvMode::Mixed];
        let ctx = &self.ctx;
        let mut states = [0, 1, 2].map(|_| Attempt {
            unify_stack: Vec::new(),
            in_conv: 1,
            conv_nested: 0,
            wrap_count: ctx.nb.wrap_count,
            dbj_level_counter: ctx.dbj_level_counter,
            eager_mode: ctx.eager_mode,
            inst_cache: Default::default(),
            abstr_cache: Default::default(),
            abstr_cache_levels: Default::default(),
            subst_cache: Default::default(),
        });
        let mut jobs = [job, job, (job.0, Self::nb_conv_mixed, depth, x, y)];
        let mut active = [true, false, false];
        self.ctx.nb.race_shared = true;
        let mut started = [false; 3];
        let mut gave_up = [false; 3];
        let mut used_by = [0u64; 3];
        let mut slice = RACE_SLICE_FIRST;
        let winner = 'race: loop {
            for k in 0..3 {
                if gave_up[k] || !active[k] {
                    continue;
                }
                let co = attempts[k].get_or_insert_with(|| race_attempt(stacks).expect("race stack"));
                let nb = &mut self.ctx.nb;
                nb.conv_mode = modes[k];
                let fuel = match k {
                    0 => slice * RACE_ARGS_SHARE,
                    1 => slice,
                    _ => (slice / RACE_MIXED_DIV).max(1),
                };
                nb.race_fuel = fuel;
                self.swap_attempt(&mut states[k]);
                started[k] = true;
                let job = jobs[k];
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| co.resume(job)));
                // An attempt that panics, such as a fused declaration asking
                // for a retry, ends the race: the other attempt is dropped
                // in the middle of its job and the panic goes on.
                let res = match res {
                    Ok(res) => res,
                    Err(payload) => {
                        self.swap_attempt(&mut states[k]);
                        let nb = &mut self.ctx.nb;
                        nb.race_yield = std::ptr::null();
                        nb.race_fuel = u64::MAX;
                        nb.in_conv = 0;
                        nb.conv_nested = 0;
                        nb.conv_mode = ConvMode::Args;
                        nb.unify_stack.clear();
                        nb.race_shared = false;
                        nb.fork = None;
                        for k in 0..3 {
                            if started[k] {
                                attempts[k] = None;
                            }
                        }
                        mixed_discard_all();
                        drop(guard);
                        std::panic::resume_unwind(payload);
                    }
                };
                self.swap_attempt(&mut states[k]);
                let nb = &mut self.ctx.nb;
                nb.race_yield = std::ptr::null();
                let used = fuel - nb.race_fuel;
                used_by[k] += used;
                match res {
                    // Unfolding first can miss an equality that comparing
                    // the arguments finds, so only its yes answers.
                    CoroutineResult::Yield(Turn::Answer(false)) if k == 1 => gave_up[k] = true,
                    CoroutineResult::Yield(Turn::Answer(r)) => break 'race (k, r),
                    CoroutineResult::Yield(Turn::Slice) => self.ctx.rp.ctrs[26] += 1,
                    CoroutineResult::Yield(Turn::GiveUp) => {
                        gave_up[k] = true;
                        nb.race_shared = false;
                        active = [true; 3];
                    }
                    CoroutineResult::Yield(Turn::Fork) => {
                        active = [true; 3];
                        if let Some((d, fx, fy, below)) = nb.fork.take() {
                            states[2].unify_stack = below.clone();
                            states[1].unify_stack = below;
                            states[1].wrap_count = states[0].wrap_count;
                            states[2].wrap_count = states[0].wrap_count;
                            jobs[1] = (job.0, Self::nb_conv_resume, d, fx, fy);
                            jobs[2] = (job.0, Self::nb_conv_mixed, d, fx, fy);
                        }
                    }
                    CoroutineResult::Yield(Turn::Choice) | CoroutineResult::Return(()) => {
                        unreachable!()
                    }
                }
            }
            // Every attempt gave up, so the conversion does: the declaration
            // is checked again with fusion.
            if (0..3).all(|k| gave_up[k] || !active[k]) {
                let nb = &mut self.ctx.nb;
                nb.race_fuel = u64::MAX;
                nb.in_conv = 0;
                nb.conv_nested = 0;
                nb.conv_mode = ConvMode::Args;
                nb.unify_stack.clear();
                nb.race_shared = false;
                nb.fork = None;
                *attempts = [None, None, None];
                mixed_discard_all();
                drop(guard);
                std::panic::panic_any(crate::fuse::FuseRetry);
            }
            slice = (slice * 2).min(RACE_SLICE);
        };
        let nb = &mut self.ctx.nb;
        nb.wrap_count = states[winner.0].wrap_count;
        nb.race_shared = false;
        nb.fork = None;
        nb.in_conv = 0;
        nb.conv_nested = 0;
        nb.race_fuel = u64::MAX;
        nb.conv_mode = ConvMode::Args;
        nb.unify_stack.clear();
        for loser in (0..3).filter(|&k| k != winner.0 && started[k]) {
            if let Some(mut co) = attempts[loser].take() {
                // SAFETY: no frame of an attempt owns state that its `Drop`
                // must restore. Discarding the stack leaks the buffers its
                // frames hold, which their charged steps bound.
                unsafe { co.force_reset() };
                stacks.push(co.into_stack());
            }
        }
        mixed_discard_all();
        winner.1
    }

    /// The body of an attempt: `this` is the checker of `nb_conv`.
    unsafe fn nb_conv_attempt(this: usize, yielder: *const (), depth: u32, x: ValId, y: ValId) -> bool {
        let tc = unsafe { &mut *(this as *mut Self) };
        tc.ctx.nb.race_yield = yielder as *const RaceYielder;
        tc.nb_unify(depth, x, y)
    }

    /// The body of an attempt that starts where the shared attempt forked:
    /// its frames are already in place, and the pair is the one to compare.
    unsafe fn nb_conv_resume(this: usize, yielder: *const (), depth: u32, x: ValId, y: ValId) -> bool {
        let tc = unsafe { &mut *(this as *mut Self) };
        tc.ctx.nb.race_yield = yielder as *const RaceYielder;
        tc.nb_unify_run(Resume::Compare(depth, x, y), 0)
    }

    /// The body of `ConvMode::Mixed`: a tree of threads, scheduled from the
    /// root. A thread that meets two applications of one constant waits
    /// while two new threads answer for the pair, one comparing the
    /// arguments and one unfolding; each gets half of the turns that reach
    /// the waiting thread. Yes from either answers the pair, and the other
    /// thread is abandoned; no answers the pair once both said no.
    unsafe fn nb_conv_mixed(this: usize, yielder: *const (), depth: u32, x: ValId, y: ValId) -> bool {
        let tc = unsafe { &mut *(this as *mut Self) };
        let outer = yielder as *const RaceYielder;
        tc.ctx.nb.race_yield = outer;
        tc.nb_mixed_schedule(this, outer, depth, x, y)
    }

    fn nb_mixed_schedule(
        &mut self,
        this: usize,
        outer: *const RaceYielder,
        depth: u32,
        x: ValId,
        y: ValId,
    ) -> bool {
        let ctx = &mut *self.ctx;
        let root = Attempt {
            unify_stack: std::mem::take(&mut ctx.nb.unify_stack),
            in_conv: ctx.nb.in_conv,
            conv_nested: ctx.nb.conv_nested,
            wrap_count: ctx.nb.wrap_count,
            dbj_level_counter: ctx.dbj_level_counter,
            eager_mode: ctx.eager_mode,
            inst_cache: Default::default(),
            abstr_cache: Default::default(),
            abstr_cache_levels: Default::default(),
            subst_cache: Default::default(),
        };
        let mut nodes = vec![MixedNode {
            parent: None,
            wait: None,
            failed: None,
            toggle: false,
            resume: None,
            state: root,
            job: (this, Self::nb_conv_resume, depth, x, y),
        }];
        let mut wraps = nodes[0].state.wrap_count;
        let mut outer_fuel = self.ctx.nb.race_fuel;
        loop {
            if outer_fuel == 0 {
                self.ctx.nb.race_fuel = 0;
                // SAFETY: `outer` is the yielder of this attempt.
                unsafe { (*outer).suspend(Turn::Slice) };
                self.ctx.nb.race_yield = outer;
                outer_fuel = self.ctx.nb.race_fuel;
                continue;
            }
            let mut id = 0;
            let mut walked = 1;
            while let Some((a, u)) = nodes[id].wait {
                walked += 1;
                let n = &mut nodes[id];
                id = match n.failed {
                    Some(true) => u,
                    Some(false) => a,
                    None => {
                        n.toggle = !n.toggle;
                        if n.toggle { a } else { u }
                    }
                };
            }
            let co = MIXED_THREADS.with(|m| {
                let (slots, idle, stacks) = &mut *m.borrow_mut();
                if slots.len() <= id {
                    slots.resize_with(id + 1, || None);
                }
                slots[id].take().or_else(|| idle.pop()).or_else(|| race_attempt(stacks))
            });
            let Some(mut co) = co else {
                return self.nb_mixed_give_up(outer, outer_fuel);
            };
            // The walk to thread `id` costs one step per thread on the way,
            // and the turn of thread `id` takes at least as many steps.
            let walk = walked.min(outer_fuel);
            outer_fuel -= walk;
            if outer_fuel == 0 {
                MIXED_THREADS.with(|m| m.borrow_mut().0[id] = Some(co));
                continue;
            }
            let fuel = outer_fuel.min(MIXED_SLICE.max(walk));
            let nb = &mut self.ctx.nb;
            nb.race_fuel = fuel;
            nb.conv_mode = ConvMode::Mixed;
            nb.join_answer = nodes[id].resume.take();
            // The threads share one count of unfolded recursion wrappers.
            nodes[id].state.wrap_count = wraps;
            self.swap_attempt(&mut nodes[id].state);
            let res = co.resume(nodes[id].job);
            self.swap_attempt(&mut nodes[id].state);
            wraps = nodes[id].state.wrap_count;
            let nb = &mut self.ctx.nb;
            nb.race_yield = outer;
            outer_fuel -= fuel - nb.race_fuel;
            let finished = matches!(res, CoroutineResult::Yield(Turn::Answer(_)));
            MIXED_THREADS.with(|m| {
                let (slots, idle, _) = &mut *m.borrow_mut();
                if finished { idle.push(co) } else { slots[id] = Some(co) }
            });
            match res {
                CoroutineResult::Yield(Turn::Slice) => {}
                CoroutineResult::Yield(Turn::Choice) => {
                    let (d, cx, cy) = nb.choice.take().expect("a choice names its pair");
                    let s = &nodes[id].state;
                    let child = |parent, job| MixedNode {
                        parent: Some(parent),
                        wait: None,
                        failed: None,
                        toggle: false,
                        resume: None,
                        state: Attempt {
                            unify_stack: Vec::new(),
                            in_conv: 1,
                            conv_nested: 0,
                            wrap_count: 0,
                            dbj_level_counter: s.dbj_level_counter,
                            eager_mode: s.eager_mode,
                            inst_cache: Default::default(),
                            abstr_cache: Default::default(),
                            abstr_cache_levels: Default::default(),
                            subst_cache: Default::default(),
                        },
                        job,
                    };
                    let a = child((id, true), (this, Self::nb_mixed_args as _, d, cx, cy));
                    let u = child((id, false), (this, Self::nb_mixed_unfold as _, d, cx, cy));
                    let n = nodes.len();
                    nodes.push(a);
                    nodes.push(u);
                    nodes[id].wait = Some((n, n + 1));
                }
                CoroutineResult::Yield(Turn::Answer(r)) => match nodes[id].parent {
                    None => {
                        self.ctx.nb.wrap_count = wraps;
                        return r;
                    }
                    Some((p, args)) if !r && nodes[p].failed != Some(!args) => {
                        nodes[p].failed = Some(args);
                    }
                    Some((p, _)) => {
                        let (a, u) = nodes[p].wait.take().expect("a parent waits");
                        Self::nb_mixed_abandon(&mut nodes, a);
                        Self::nb_mixed_abandon(&mut nodes, u);
                        nodes[p].failed = None;
                        nodes[p].resume = Some(r);
                    }
                },
                CoroutineResult::Yield(Turn::GiveUp) => {
                    return self.nb_mixed_give_up(outer, outer_fuel);
                }
                CoroutineResult::Yield(Turn::Fork) | CoroutineResult::Return(()) => {
                    unreachable!()
                }
            }
        }
    }

    fn nb_mixed_give_up(&mut self, outer: *const RaceYielder, fuel: u64) -> bool {
        self.ctx.nb.race_fuel = fuel;
        // SAFETY: `outer` is the yielder of this attempt.
        unsafe { (*outer).suspend(Turn::GiveUp) };
        unreachable!("an attempt that gave up is never resumed");
    }

    /// Abandon thread `id` and every thread it waits for.
    fn nb_mixed_abandon(nodes: &mut [MixedNode<'t>], id: usize) {
        if let Some((a, u)) = nodes[id].wait.take() {
            Self::nb_mixed_abandon(nodes, a);
            Self::nb_mixed_abandon(nodes, u);
        }
        MIXED_THREADS.with(|m| {
            let (slots, _, stacks) = &mut *m.borrow_mut();
            if let Some(mut co) = slots.get_mut(id).and_then(Option::take) {
                // SAFETY: as for a losing attempt in `nb_conv`.
                unsafe { co.force_reset() };
                stacks.push(co.into_stack());
            }
        });
    }

    /// A thread of `ConvMode::Mixed` that compares the arguments of a pair
    /// of applications of one constant.
    unsafe fn nb_mixed_args(this: usize, yielder: *const (), depth: u32, x: ValId, y: ValId) -> bool {
        let tc = unsafe { &mut *(this as *mut Self) };
        tc.ctx.nb.race_yield = yielder as *const RaceYielder;
        let spine = |v: Value<'_>| match v {
            Value::Unfold { spine, .. } => spine,
            _ => unreachable!("a choice is a pair of unfoldable applications"),
        };
        let (sx, sy) = (spine(tc.ctx.nb.get(x)), spine(tc.ctx.nb.get(y)));
        let step = tc.nb_unify_spine(depth, sx, sy, Alt::None);
        tc.nb_mixed_drive(step)
    }

    /// A thread of `ConvMode::Mixed` that unfolds both sides of such a pair.
    unsafe fn nb_mixed_unfold(this: usize, yielder: *const (), depth: u32, x: ValId, y: ValId) -> bool {
        let tc = unsafe { &mut *(this as *mut Self) };
        tc.ctx.nb.race_yield = yielder as *const RaceYielder;
        let step = tc.nb_unify_unfold_same(depth, x, y);
        tc.nb_mixed_drive(step)
    }

    fn nb_mixed_drive(&mut self, step: Step) -> bool {
        match step {
            Step::Done(r) => r,
            Step::Tail { depth, x, y, .. } => self.nb_unify_run(Resume::Compare(depth, x, y), 0),
        }
    }

    /// A thread of `ConvMode::Mixed` meets a pair where the strategies
    /// differ: it waits for the answer of the two threads its scheduler
    /// starts for the pair.
    #[inline(never)]
    fn nb_choice(&mut self, depth: u32, x: ValId, y: ValId) -> bool {
        self.nb_tick_n(MIXED_SPAWN);
        self.ctx.nb.choice = Some((depth, x, y));
        let yielder = self.ctx.nb.race_yield;
        // SAFETY: `race_yield` is the yielder of the running thread.
        unsafe { (*yielder).suspend(Turn::Choice) };
        self.ctx.nb.race_yield = yielder;
        self.ctx.nb.join_answer.take().expect("the scheduler answers a choice")
    }

    /// The shared attempt meets a pair where the strategies differ, with its
    /// frame on top of the frames. If every frame belongs to the run of the
    /// top-level conversion, the other attempts start from a copy of the
    /// frames below the pair; otherwise they start from the beginning.
    fn nb_fork(&mut self, depth: u32, x: ValId, y: ValId) {
        let nb = &mut self.ctx.nb;
        nb.race_shared = false;
        nb.fork = None;
        if nb.in_conv == 1 {
            let below = nb.unify_stack.len() - 1;
            self.nb_tick_n(below as u64);
            let nb = &mut self.ctx.nb;
            nb.fork = Some((depth, x, y, nb.unify_stack[..below].to_vec()));
        }
        let yielder = self.ctx.nb.race_yield;
        // SAFETY: `race_yield` is the yielder of the running attempt.
        unsafe { (*yielder).suspend(Turn::Fork) };
        self.ctx.nb.race_yield = yielder;
    }

    /// Give up the running conversion: the declaration crossed `FUSE_GATE`.
    /// Outside a race it is checked again with fusion.
    pub(crate) fn nb_give_up(&mut self) {
        let yielder = self.ctx.nb.race_yield;
        if yielder.is_null() {
            std::panic::panic_any(crate::fuse::FuseRetry);
        }
        // SAFETY: `race_yield` is the yielder of the running attempt.
        unsafe { (*yielder).suspend(Turn::GiveUp) };
        unreachable!("an attempt that gave up is never resumed");
    }

    /// Charge one step of conversion or reduction to the running attempt.
    #[inline]
    pub(crate) fn nb_tick(&mut self) {
        self.nb_tick_n(1);
    }

    /// Charge `n` steps at once, for an operation whose work grows with the
    /// size of its operands; see `Vals::tick`.
    #[inline]
    pub(crate) fn nb_tick_n(&mut self, n: u64) {
        self.ctx.nb.tick(n);
    }

    fn nb_unify(&mut self, depth: u32, x: ValId, y: ValId) -> bool {
        let base = self.ctx.nb.unify_stack.len();
        if base == 0 {
            return self.nb_unify_run(Resume::Compare(depth, x, y), 0);
        }
        self.ctx.nb.in_conv += 1;
        let r = self.nb_unify_run(Resume::Compare(depth, x, y), base);
        self.ctx.nb.in_conv -= 1;
        r
    }

    /// Run the comparison machine from `state` until the frames above `base`
    /// are answered. `Compare` steps a pair, pushing a frame for it whose
    /// answer is the answer of the pair after it; `Answer` hands an answer to
    /// the innermost frame. A `Pair` frame that receives no tries its `alt`
    /// and then its fallback, and a `Next` frame that receives yes compares
    /// its pair.
    fn nb_unify_run(&mut self, mut state: Resume, base: usize) -> bool {
        loop {
            state = match state {
                Resume::Compare(depth, x, y) => self.nb_unify_compare(depth, x, y),
                Resume::Answer(r) => {
                    if self.ctx.nb.unify_stack.len() == base {
                        return r;
                    }
                    self.nb_unify_answer(r)
                }
            };
        }
    }

    fn nb_unify_compare(&mut self, depth: u32, x: ValId, y: ValId) -> Resume {
        self.ctx.rp.ctrs[11] += 1;
        let x = self.nb_force(depth, x);
        let y = self.nb_force(depth, y);
        if x == y {
            return Resume::Answer(true);
        }
        self.nb_tick();
        let (key, neg) = match self.nb_conv_lookup(x, y) {
            Ok(k) => k,
            Err(r) => return Resume::Answer(r),
        };
        let height = self.ctx.nb.unify_stack.len();
        self.ctx.nb.unify_stack.push(UnifyFrame::Pair { x, y, depth, key, neg, alt: Alt::None });
        match self.nb_unify_step(depth, x, y) {
            Step::Done(r) => {
                self.ctx.nb.unify_stack.truncate(height);
                self.nb_conv_record(key, neg, r);
                Resume::Answer(r)
            }
            Step::Tail { depth, x, y, alt } => {
                if let UnifyFrame::Pair { alt: a, .. } = &mut self.ctx.nb.unify_stack[height] {
                    *a = alt;
                }
                Resume::Compare(depth, x, y)
            }
        }
    }

    /// Hand `r` to the innermost frame.
    fn nb_unify_answer(&mut self, r: bool) -> Resume {
        let frame = *self.ctx.nb.unify_stack.last().unwrap();
        match frame {
            UnifyFrame::Next { depth, x, y } => {
                self.ctx.nb.unify_stack.pop();
                if r { Resume::Compare(depth, x, y) } else { Resume::Answer(false) }
            }
            UnifyFrame::Pair { x, y, depth, key, neg, alt } => {
                let mut r = r;
                if !r && alt != Alt::None {
                    match self.nb_unify_unfold_same(depth, x, y) {
                        Step::Done(true) => r = true,
                        Step::Done(false) => {}
                        Step::Tail { depth, x, y, .. } => {
                            let n = self.ctx.nb.unify_stack.len() - 1;
                            if let UnifyFrame::Pair { alt: a, .. } = &mut self.ctx.nb.unify_stack[n] {
                                *a = Alt::None;
                            }
                            return Resume::Compare(depth, x, y);
                        }
                    }
                }
                if !r {
                    r = self.nb_unify_fallback(depth, x, y);
                }
                self.ctx.nb.unify_stack.pop();
                self.nb_conv_record(key, neg, r);
                Resume::Answer(r)
            }
        }
    }

    /// The cache key of a pair and whether a failure of it may be recorded,
    /// or the answer the caches already hold.
    fn nb_conv_lookup(&self, x: ValId, y: ValId) -> Result<(Option<(ValId, ValId)>, bool), bool> {
        let cacheable =
            is_cacheable(&self.ctx.nb.get(x)) || is_cacheable(&self.ctx.nb.get(y));
        if !cacheable {
            return Ok((None, false));
        }
        let key = if x < y { (x, y) } else { (y, x) };
        if self.ctx.nb.conv_pos.contains(&key) {
            return Err(true);
        }
        // A lambda pair can still be equal after eta expansion, so a failure
        // to match them directly is not a failure of the pair.
        let neg = !matches!(self.ctx.nb.get(x), Value::Lam { .. })
            && !matches!(self.ctx.nb.get(y), Value::Lam { .. });
        if neg && self.ctx.nb.conv_neg.contains(&key) {
            return Err(false);
        }
        Ok((Some(key), neg))
    }

    /// The strategy of the running comparison: that of the attempt, except
    /// that a conversion nested by reduction or inference in an attempt that
    /// unfolds first compares the arguments first.
    fn nb_mode(&self) -> ConvMode {
        let nb = &self.ctx.nb;
        match nb.conv_mode {
            ConvMode::Unfold if nb.conv_nested > 0 => ConvMode::Args,
            mode => mode,
        }
    }

    fn nb_conv_record(&mut self, key: Option<(ValId, ValId)>, neg: bool, r: bool) {
        let Some(key) = key else {
            return;
        };
        if r {
            self.ctx.nb.conv_pos.insert(key);
        } else if neg && self.nb_mode() != ConvMode::Unfold {
            self.ctx.nb.conv_neg.insert(key);
        }
    }

    fn nb_unify_step(&mut self, depth: u32, x: ValId, y: ValId) -> Step {
        if let Some(s) = self.nb_conv_nat(depth, x, y) {
            return s;
        }
        if let Some(s) = self.nb_conv_str(depth, x, y) {
            return s;
        }
        match self.nb_unify_direct(depth, x, y) {
            Step::Done(false) => Step::Done(self.nb_unify_fallback(depth, x, y)),
            s => s,
        }
    }

    fn nb_unify_fallback(&mut self, depth: u32, x: ValId, y: ValId) -> bool {
        if self.nb_proof_irrel(depth, x, y) {
            return true;
        }
        // eta: a lambda against something that is not one
        match (self.ctx.nb.get(x), self.ctx.nb.get(y)) {
            (Value::Lam { .. }, ref o) if !matches!(o, Value::Lam { .. }) => {
                let domain = self.nb_lam_domain(depth, x);
                let fresh = self.ctx.nb.mk_bvar(depth, domain);
                let lhs = self.nb_open(depth + 1, x, fresh);
                let rhs = self.nb_apply(depth + 1, y, fresh);
                return self.nb_unify(depth + 1, lhs, rhs);
            }
            (ref o, Value::Lam { .. }) if !matches!(o, Value::Lam { .. }) => {
                let domain = self.nb_lam_domain(depth, y);
                let fresh = self.ctx.nb.mk_bvar(depth, domain);
                let lhs = self.nb_apply(depth + 1, x, fresh);
                let rhs = self.nb_open(depth + 1, y, fresh);
                return self.nb_unify(depth + 1, lhs, rhs);
            }
            _ => {}
        }
        self.nb_struct_eta(depth, x, y)
    }

    fn nb_unify_direct(&mut self, depth: u32, x: ValId, y: ValId) -> Step {
        let (vx, vy) = (self.ctx.nb.get(x), self.ctx.nb.get(y));
        match (vx, vy) {
            (Value::Sort { level: lx }, Value::Sort { level: ly }) => {
                Step::Done(self.ctx.eq_antisymm(lx, ly))
            }
            (Value::NatLit { ptr: px }, Value::NatLit { ptr: py }) => Step::Done(px == py),
            (Value::StrLit { ptr: px }, Value::StrLit { ptr: py }) => Step::Done(px == py),

            (Value::Pi { domain: dx, .. }, Value::Pi { domain: dy, .. }) => {
                let dom = self.nb_force(depth, dx);
                let fresh = self.ctx.nb.mk_bvar(depth, dom);
                let bx = self.nb_open(depth + 1, x, fresh);
                let by = self.nb_open(depth + 1, y, fresh);
                self.ctx.nb.unify_stack.push(UnifyFrame::Next { depth: depth + 1, x: bx, y: by });
                Step::tail(depth, dx, dy)
            }

            (Value::Lam { .. }, Value::Lam { .. }) => {
                let dom = self.nb_lam_domain(depth, x);
                let fresh = self.ctx.nb.mk_bvar(depth, dom);
                let bx = self.nb_open(depth + 1, x, fresh);
                let by = self.nb_open(depth + 1, y, fresh);
                Step::tail(depth + 1, bx, by)
            }

            (
                Value::Rigid { head: hx, spine: sx },
                Value::Rigid { head: hy, spine: sy },
            ) => {
                let const_heads_match = match (hx, hy) {
                    (RigidHead::Const(kx, nx, lx), RigidHead::Const(ky, ny, ly)) => {
                        kx == ky && nx == ny && self.ctx.eq_antisymm_many(lx, ly)
                    }
                    _ => false,
                };
                if is_iota_head(hx) || is_iota_head(hy) {
                    return self.nb_unify_iota(depth, x, y, const_heads_match, sx, sy);
                }
                let heads_match = if matches!(hx, RigidHead::Const(..))
                    || matches!(hy, RigidHead::Const(..))
                {
                    const_heads_match
                } else {
                    head_eq(hx, hy)
                };
                if !heads_match {
                    return Step::Done(false);
                }
                self.nb_unify_spine(depth, sx, sy, Alt::None)
            }

            (
                Value::Unfold { name: nx, levels: lx, spine: sx, .. },
                Value::Unfold { name: ny, levels: ly, spine: sy, .. },
            ) => {
                let heads_match = nx == ny && self.ctx.eq_antisymm_many(lx, ly);
                if heads_match {
                    let mode = self.nb_mode();
                    if mode == ConvMode::Mixed {
                        return Step::Done(self.nb_choice(depth, x, y));
                    }
                    if mode == ConvMode::Args {
                        if self.ctx.nb.race_shared {
                            self.nb_fork(depth, x, y);
                        }
                        return match self.nb_unify_spine(depth, sx, sy, Alt::Unfold) {
                            Step::Done(false) => self.nb_unify_unfold_same(depth, x, y),
                            s => s,
                        };
                    }
                    return self.nb_unify_unfold_same(depth, x, y);
                }
                if self.nb_proof_irrel(depth, x, y) {
                    return Step::Done(true);
                }
                // Unfold the one whose definition is nearer the leaves, so
                // the two meet at a shared subterm rather than at normal
                // forms.
                let hx = self.nb_hint(nx);
                let hy = self.nb_hint(ny);
                if hx.is_lt(&hy) {
                    self.nb_unfold_one::<false>(depth, x, y)
                } else if hy.is_lt(&hx) {
                    self.nb_unfold_one::<true>(depth, x, y)
                } else {
                    self.nb_unfold_pair(depth, x, y)
                }
            }

            (Value::Unfold { .. }, _) => {
                if self.nb_proof_irrel(depth, x, y) {
                    return Step::Done(true);
                }
                let mut x2 = self.nb_unfold(depth, x);
                if x2 == x {
                    x2 = self.nb_unfold_demand(depth, x);
                    if x2 == x {
                        return Step::Done(false);
                    }
                }
                Step::tail(depth, x2, y)
            }
            (_, Value::Unfold { .. }) => {
                if self.nb_proof_irrel(depth, x, y) {
                    return Step::Done(true);
                }
                let mut y2 = self.nb_unfold(depth, y);
                if y2 == y {
                    y2 = self.nb_unfold_demand(depth, y);
                    if y2 == y {
                        return Step::Done(false);
                    }
                }
                Step::tail(depth, x, y2)
            }

            (Value::Rigid { head: RigidHead::Const(k, ..), .. }, _)
                if matches!(k, ConstKind::Recursor | ConstKind::QuotConst) =>
            {
                if self.nb_proof_irrel(depth, x, y) {
                    return Step::Done(true);
                }
                match self.nb_iota(depth, x) {
                    Some(x2) => Step::tail(depth, x2, y),
                    None => Step::Done(false),
                }
            }
            (_, Value::Rigid { head: RigidHead::Const(k, ..), .. })
                if matches!(k, ConstKind::Recursor | ConstKind::QuotConst) =>
            {
                if self.nb_proof_irrel(depth, x, y) {
                    return Step::Done(true);
                }
                match self.nb_iota(depth, y) {
                    Some(y2) => Step::tail(depth, x, y2),
                    None => Step::Done(false),
                }
            }

            _ => Step::Done(false),
        }
    }

    /// Two applications of one constant whose arguments differ: compare
    /// them as proofs, else unfold both.
    fn nb_unify_unfold_same(&mut self, depth: u32, x: ValId, y: ValId) -> Step {
        if self.nb_proof_irrel(depth, x, y) {
            return Step::Done(true);
        }
        self.nb_unfold_pair(depth, x, y)
    }

    /// Unfold `x` if `LEFT`, else `y`, and compare again. If that side turns
    /// out not to unfold, try the other.
    fn nb_unfold_one<const LEFT: bool>(&mut self, depth: u32, x: ValId, y: ValId) -> Step {
        let (first, second) = if LEFT { (x, y) } else { (y, x) };
        let f2 = self.nb_unfold(depth, first);
        if f2 != first {
            return if LEFT {
                Step::tail(depth, f2, y)
            } else {
                Step::tail(depth, x, f2)
            };
        }
        let s2 = self.nb_unfold(depth, second);
        if s2 != second {
            return if LEFT {
                Step::tail(depth, first, s2)
            } else {
                Step::tail(depth, s2, first)
            };
        }
        let d2 = self.nb_unfold_demand(depth, first);
        if d2 == first {
            return Step::Done(false);
        }
        if LEFT {
            Step::tail(depth, d2, y)
        } else {
            Step::tail(depth, x, d2)
        }
    }

    fn nb_unfold_pair(&mut self, depth: u32, x: ValId, y: ValId) -> Step {
        let x2 = self.nb_unfold(depth, x);
        let y2 = self.nb_unfold(depth, y);
        if x2 == x && y2 == y {
            let f1 = self.nb_unfold_demand(depth, x);
            let f2 = self.nb_unfold_demand(depth, y);
            if f1 == x && f2 == y {
                return Step::Done(false);
            }
            return Step::tail(depth, f1, f2);
        }
        Step::tail(depth, x2, y2)
    }

    /// Two neutrals of which one stands on a recursor: the sides reduce first,
    /// and the spines decide only once neither steps.
    fn nb_unify_iota(
        &mut self,
        depth: u32,
        x: ValId,
        y: ValId,
        heads_match: bool,
        sx: SpineId,
        sy: SpineId,
    ) -> Step {
        match self.nb_unify_iota_reduce(depth, x, y) {
            Step::Done(false) if heads_match => self.nb_unify_spine(depth, sx, sy, Alt::None),
            s => s,
        }
    }

    /// Compare as proofs, else reduce both sides by iota and compare again.
    fn nb_unify_iota_reduce(&mut self, depth: u32, x: ValId, y: ValId) -> Step {
        if self.nb_proof_irrel(depth, x, y) {
            return Step::Done(true);
        }
        let x2 = self.nb_iota(depth, x).unwrap_or(x);
        let y2 = self.nb_iota(depth, y).unwrap_or(y);
        if x2 != x || y2 != y {
            return Step::tail(depth, x2, y2);
        }
        Step::Done(false)
    }

    /// Compare two spines elimination by elimination, innermost first.
    /// Spines are interned, so a shared prefix is the same spine and ends the
    /// walk. Every argument pair but the innermost goes on `unify_stack` as a
    /// `Next` frame, and the innermost is the tail, with `alt`.
    fn nb_unify_spine(&mut self, depth: u32, mut sx: SpineId, mut sy: SpineId, alt: Alt) -> Step {
        if sx == sy {
            return Step::Done(true);
        }
        if self.ctx.nb.spine_len(sx) != self.ctx.nb.spine_len(sy) {
            return Step::Done(false);
        }
        let height = self.ctx.nb.unify_stack.len();
        while sx != sy {
            let nx = &self.ctx.nb.spines[sx as usize];
            let ny = &self.ctx.nb.spines[sy as usize];
            let (ex, ey) = (nx.elim, ny.elim);
            (sx, sy) = (nx.parent, ny.parent);
            self.nb_tick();
            match (ex, ey) {
                (Elim::App(a), Elim::App(b)) => {
                    self.ctx.nb.unify_stack.push(UnifyFrame::Next { depth, x: a, y: b });
                }
                (
                    Elim::Proj { ty_name: tx, idx: ix },
                    Elim::Proj { ty_name: ty, idx: iy },
                ) if tx == ty && ix == iy => {}
                _ => {
                    self.ctx.nb.unify_stack.truncate(height);
                    return Step::Done(false);
                }
            }
        }
        if self.ctx.nb.unify_stack.len() == height {
            return Step::Done(true);
        }
        match self.ctx.nb.unify_stack.pop() {
            Some(UnifyFrame::Next { depth, x, y }) => Step::Tail { depth, x, y, alt },
            _ => unreachable!(),
        }
    }

    fn nb_hint(&self, name: NamePtr<'t>) -> ReducibilityHint {
        match self.env.get_declar(&name) {
            Some(Declar::Definition { hint, .. }) => *hint,
            _ => ReducibilityHint::Opaque,
        }
    }

    // ---- proof irrelevance ----

    /// Two proofs of one proposition are equal.
    fn nb_proof_irrel(&mut self, depth: u32, x: ValId, y: ValId) -> bool {
        let (vx, vy) = (self.ctx.nb.get(x), self.ctx.nb.get(y));
        if matches!(vx, Value::Lam { .. }) || matches!(vy, Value::Lam { .. }) {
            return self.nb_proof_irrel_lam(depth, x, y);
        }
        if !matches!(vx, Value::Rigid { .. } | Value::Unfold { .. }) {
            return false;
        }
        if !matches!(vy, Value::Rigid { .. } | Value::Unfold { .. }) {
            return false;
        }
        let tx = self.nb_type(depth, x);
        if !self.nb_is_prop(depth, tx) {
            return false;
        }
        let ty = self.nb_type(depth, y);
        if !self.nb_is_prop(depth, ty) {
            return false;
        }
        self.nb_unify(depth, tx, ty)
    }

    /// A function into a proposition is pointwise a proof, so compare the
    /// two under a fresh variable.
    fn nb_proof_irrel_lam(&mut self, depth: u32, x: ValId, y: ValId) -> bool {
        let lam = if matches!(self.ctx.nb.get(x), Value::Lam { .. }) { x } else { y };
        let domain = self.nb_lam_domain(depth, lam);
        let fresh = self.ctx.nb.mk_bvar(depth, domain);
        let xb = self.nb_apply(depth + 1, x, fresh);
        let yb = self.nb_apply(depth + 1, y, fresh);
        self.nb_proof_irrel(depth + 1, xb, yb)
    }

    fn nb_is_prop(&mut self, depth: u32, ty: ValId) -> bool {
        match self.nb_type_level(depth, ty) {
            Some(l) => self.ctx.is_zero(l),
            None => false,
        }
    }

    /// Whether the universe of `ty` may be zero: a universe parameter counts,
    /// since an instantiation may send it there.
    pub(crate) fn nb_may_be_prop(&mut self, depth: u32, ty: ValId) -> bool {
        match self.nb_type_level(depth, ty) {
            Some(l) => self.ctx.may_be_prop(l),
            None => false,
        }
    }

    // ---- structures ----

    /// A value of a structure type is the constructor applied to its
    /// projections, and a structure with one field-free constructor has one
    /// value.
    fn nb_struct_eta(&mut self, depth: u32, x: ValId, y: ValId) -> bool {
        for v in [x, y] {
            if matches!(self.ctx.nb.get(v), Value::Pi { .. } | Value::Lam { .. }) {
                continue;
            }
            let ty = self.nb_type(depth, v);
            let ty = self.nb_whnf(depth, ty);
            let Some((ind_name, _, _)) = self.nb_as_inductive(ty) else { continue };
            // All values of one unit-like type are equal, so the pair is equal
            // when the other side has that type too.
            if self.nb_is_unit(ind_name) {
                let other = if v == x { y } else { x };
                let other_ty = self.nb_type(depth, other);
                if self.nb_unify(depth, ty, other_ty) {
                    return true;
                }
                continue;
            }
            if !self.env.can_be_struct(&ind_name) {
                continue;
            }
            if self.nb_eta_struct(depth, ind_name, x, y)
                || self.nb_eta_struct(depth, ind_name, y, x)
            {
                return true;
            }
        }
        false
    }

    /// `y` is a constructor application; compare each of its fields with the
    /// corresponding projection of `x`.
    fn nb_eta_struct(&mut self, depth: u32, ind_name: NamePtr<'t>, x: ValId, y: ValId) -> bool {
        let Value::Rigid { head: RigidHead::Const(ConstKind::Ctor, ctor, _), spine } =
            self.ctx.nb.get(y)
        else {
            return false;
        };
        let Some(cd) = self.env.get_constructor(&ctor) else { return false };
        let (inductive_name, num_params, num_fields) =
            (cd.inductive_name, usize::from(cd.num_params), usize::from(cd.num_fields));
        if inductive_name != ind_name {
            return false;
        }
        let Some(args) = self.ctx.nb.spine_args(spine) else { return false };
        if args.len() != num_params + num_fields {
            return false;
        }
        for i in 0..num_fields {
            let proj = self.nb_proj(depth, ind_name, i, x);
            if !self.nb_unify(depth, proj, args[num_params + i]) {
                return false;
            }
        }
        true
    }

    fn nb_is_unit(&self, ind_name: NamePtr<'t>) -> bool {
        let Some(ind) = self.env.get_structure(&ind_name, false) else { return false };
        let Some(&ctor) = ind.all_ctor_names.first() else { return false };
        match self.env.get_constructor(&ctor) {
            Some(cd) => cd.num_fields == 0,
            None => false,
        }
    }

    // ---- the Nat extension ----

    /// `Nat.succ a` and `Nat.succ b` are equal exactly when `a` and `b` are,
    /// which settles a pair of literals-as-constructors without unfolding
    /// either into a tower.
    fn nb_conv_nat(&mut self, depth: u32, x: ValId, y: ValId) -> Option<Step> {
        if !self.nb_may_be_nat(x) && !self.nb_may_be_nat(y) {
            return None;
        }
        if matches!(self.ctx.nb.get(x), Value::NatLit { .. })
            && matches!(self.ctx.nb.get(y), Value::NatLit { .. })
        {
            return None;
        }
        let xz = self.nb_is_nat_zero(x);
        let yz = self.nb_is_nat_zero(y);
        if xz && yz {
            return Some(Step::Done(true));
        }
        let px = self.nb_nat_pred(x);
        let py = self.nb_nat_pred(y);
        match (px, py) {
            (Some(a), Some(b)) => Some(Step::tail(depth, a, b)),
            _ => None,
        }
    }

    /// A string literal and the constructor application it denotes stand
    /// for the same string, so `"ab"` meets `String.mk ['a', 'b']` as the
    /// list of characters it spells out.
    fn nb_conv_str(&mut self, depth: u32, x: ValId, y: ValId) -> Option<Step> {
        let lit_x = matches!(self.ctx.nb.get(x), Value::StrLit { .. });
        let lit_y = matches!(self.ctx.nb.get(y), Value::StrLit { .. });
        if lit_x == lit_y {
            return None;
        }
        let (lit, other) = if lit_x { (x, y) } else { (y, x) };
        if !self.nb_is_string_ctor(other) {
            return None;
        }
        let Value::StrLit { ptr } = self.ctx.nb.get(lit) else {
            return None;
        };
        let c = self.nb_str_to_ctor(depth, ptr)?;
        Some(Step::tail(depth, c, other))
    }

    fn nb_is_string_ctor(&self, v: ValId) -> bool {
        match self.ctx.nb.get(v) {
            Value::Rigid { head: RigidHead::Const(_, name, _), .. }
            | Value::Unfold { name, .. } => {
                let nc = &self.ctx.export_file.name_cache;
                Some(name) == nc.string_mk || Some(name) == nc.string_of_list
            }
            _ => false,
        }
    }

    fn nb_may_be_nat(&self, v: ValId) -> bool {
        match self.ctx.nb.get(v) {
            Value::NatLit { .. } => true,
            Value::Rigid { head: RigidHead::Const(ConstKind::Ctor, name, _), .. } => {
                let nc = &self.ctx.export_file.name_cache;
                Some(name) == nc.nat_zero || Some(name) == nc.nat_succ
            }
            _ => false,
        }
    }

    fn nb_is_nat_zero(&self, v: ValId) -> bool {
        match self.ctx.nb.get(v) {
            Value::Rigid { head: RigidHead::Const(ConstKind::Ctor, name, _), spine } => {
                Some(name) == self.ctx.export_file.name_cache.nat_zero
                    && self.ctx.nb.spine_len(spine) == 0
            }
            Value::NatLit { ptr } => {
                use num_traits::Zero;
                self.ctx.read_bignum(ptr).map(|n| n.is_zero()).unwrap_or(false)
            }
            _ => false,
        }
    }

    fn nb_nat_pred(&mut self, v: ValId) -> Option<ValId> {
        match self.ctx.nb.get(v) {
            Value::Rigid { head: RigidHead::Const(ConstKind::Ctor, name, _), spine } => {
                if Some(name) != self.ctx.export_file.name_cache.nat_succ
                    || self.ctx.nb.spine_len(spine) != 1
                {
                    return None;
                }
                match self.ctx.nb.spine_get(spine, 0) {
                    Some(Elim::App(a)) => Some(a),
                    _ => None,
                }
            }
            Value::NatLit { ptr } => {
                use num_traits::Zero;
                let n = self.ctx.read_bignum(ptr)?.clone();
                if n.is_zero() {
                    return None;
                }
                self.nb_tick_n(n.bits().div_ceil(64));
                let p = self.ctx.alloc_bignum(n - 1u8)?;
                Some(self.ctx.nb.mk_nat(p))
            }
            _ => None,
        }
    }
}

