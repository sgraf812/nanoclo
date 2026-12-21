//! Values, environments and spines for evaluation.
//!
//! A value is the result of evaluating an expression under an environment,
//! kept as a graph rather than rebuilt as an expression. Values, their
//! environments and their spines live in arenas and are named by index, and
//! every construction goes through an intern table, so two of them are the
//! same when their indices are equal and asking whether two values are the
//! same term is an integer comparison.
//!
//! An environment maps a de Bruijn index to a value, so it is the delayed
//! substitution the checker was already carrying, with the entries evaluated
//! rather than described. An argument enters as a thunk and is evaluated at
//! most once, and a definition's body is evaluated at most once per
//! constant, so work done under one occurrence is not redone under another.

use crate::expr::BinderStyle;
use crate::util::{
    new_fx_hash_map, new_fx_hash_set, BigUintPtr, ExprPtr, FxHashMap, FxHashSet, LevelPtr,
    LevelsPtr, NamePtr, StringPtr,
};

pub(crate) type ValId = u32;
/// Environments are the checker's interned environments; evaluation extends
/// them through `push_entry` like everything else.
pub(crate) type VEnvId = crate::closure::EnvId;
pub(crate) type SpineId = u32;

/// The empty environment.
pub(crate) const VENV_NIL: VEnvId = crate::closure::ENV_NIL;
/// The spine of a value applied to nothing.
pub(crate) const SPINE_EMPTY: SpineId = 0;

/// How a constant behaves under reduction.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum ConstKind {
    /// An axiom or opaque definition: no body to unfold to.
    Axiom,
    Ctor,
    /// A recursor, which reduces once its major premise is a constructor.
    Recursor,
    /// `Quot.lift` or `Quot.ind`, which reduce once their argument is
    /// `Quot.mk`; also `Quot` and `Quot.mk` themselves, which never reduce.
    QuotConst,
    Inductive,
}

/// What a neutral value is stuck on.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum RigidHead<'t> {
    /// A variable standing for an opened binder, named by its de Bruijn level
    /// and carrying the value of its type.
    BVar(u32, ValId),
    /// A free variable from the surrounding declaration.
    Local(ExprPtr<'t>),
    Const(ConstKind, NamePtr<'t>, LevelsPtr<'t>),
}

/// One step of elimination applied to a neutral value.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Elim<'t> {
    App(ValId),
    Proj { ty_name: NamePtr<'t>, idx: usize },
}

#[derive(Clone, Copy)]
pub(crate) enum Value<'t> {
    /// Stuck: a head that cannot reduce, under a spine of eliminations.
    Rigid { head: RigidHead<'t>, spine: SpineId },
    /// A constant with a body, kept folded until someone needs it. `forced`
    /// holds the result of unfolding it once that has been asked for.
    Unfold {
        name: NamePtr<'t>,
        levels: LevelsPtr<'t>,
        spine: SpineId,
        forced: Option<ValId>,
    },
    /// `binder_type` is the unevaluated domain; `domain` holds its value once
    /// a comparison has needed it.
    Lam {
        binder_name: NamePtr<'t>,
        binder_style: BinderStyle,
        binder_type: ExprPtr<'t>,
        domain: Option<ValId>,
        env: VEnvId,
        body: ExprPtr<'t>,
    },
    Pi {
        binder_name: NamePtr<'t>,
        binder_style: BinderStyle,
        domain: ValId,
        env: VEnvId,
        body: ExprPtr<'t>,
    },
    Sort { level: LevelPtr<'t> },
    NatLit { ptr: BigUintPtr<'t> },
    StrLit { ptr: StringPtr<'t> },
    /// An argument that has not been needed yet.
    Thunk { env: VEnvId, expr: ExprPtr<'t>, forced: Option<ValId> },
}

/// A frame of the comparison machine; see `nb_unify_run`.
#[derive(Clone, Copy)]
pub(crate) enum UnifyFrame {
    /// A pair whose answer is the answer of the pairs compared after it,
    /// unless `alt` or its fallback decides yes.
    Pair {
        x: ValId,
        y: ValId,
        depth: u32,
        key: Option<(ValId, ValId)>,
        neg: bool,
        alt: crate::nbe_conv::Alt,
    },
    /// A pair compared once the pairs before it answered yes.
    Next { depth: u32, x: ValId, y: ValId },
}

/// Where the comparison machine stands: at a pair to compare, or with an
/// answer for the innermost frame.
#[derive(Clone, Copy)]
pub(crate) enum Resume {
    Compare(u32, ValId, ValId),
    Answer(bool),
}

/// How a conversion treats two applications of one constant.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ConvMode {
    /// Unfold.
    Unfold,
    /// Compare the arguments, then unfold.
    Args,
    /// Race comparing the arguments against unfolding at every pair of
    /// applications of one constant; see `nb_conv_mixed`.
    Mixed,
}

pub(crate) struct SpineNode<'t> {
    pub(crate) elim: Elim<'t>,
    pub(crate) parent: SpineId,
    pub(crate) len: u32,
}

/// The arenas, the tables that give equal constructions equal indices, and
/// the memos over them.
pub(crate) struct Vals<'t> {
    pub(crate) vals: Vec<Value<'t>>,
    pub(crate) spines: Vec<SpineNode<'t>>,

    // ---- interning ----
    /// `(parent, elimination) -> spine`
    /// applications keyed `(parent, value)`
    spine_intern_app: FxHashMap<(SpineId, ValId), SpineId>,
    spine_intern_proj: FxHashMap<(SpineId, NamePtr<'t>, usize), SpineId>,
    /// `(head, spine) -> the neutral value`
    rigid_intern: FxHashMap<(RigidHead<'t>, SpineId), ValId>,
    /// `(constant, levels, spine) -> the folded application`
    unfold_intern: FxHashMap<(NamePtr<'t>, LevelsPtr<'t>, SpineId), ValId>,
    /// `(domain expression, environment, body) -> the lambda`
    lam_intern: FxHashMap<(ExprPtr<'t>, VEnvId, ExprPtr<'t>), ValId>,
    /// `(domain value, environment, body) -> the pi`
    pi_intern: FxHashMap<(ValId, VEnvId, ExprPtr<'t>), ValId>,
    sort_intern: FxHashMap<LevelPtr<'t>, ValId>,
    nat_intern: FxHashMap<BigUintPtr<'t>, ValId>,
    str_intern: FxHashMap<StringPtr<'t>, ValId>,
    /// `(environment, expression) -> the thunk over it`
    thunk_intern: FxHashMap<(VEnvId, ExprPtr<'t>), ValId>,

    // ---- memos ----
    /// `(expression, environment) -> its value`, populated only at def-eq
    /// entry points
    pub(crate) clo_val_cache: FxHashMap<(ExprPtr<'t>, VEnvId), ValId>,
    /// `(constant, levels) -> the value of its body`
    pub(crate) unfold_cache: FxHashMap<(NamePtr<'t>, LevelsPtr<'t>), Option<ValId>>,
    /// `(constant, levels) -> the value denoting it`
    pub(crate) const_val_cache: FxHashMap<(NamePtr<'t>, LevelsPtr<'t>), ValId>,
    /// `(constant, levels) -> the value of its type`
    pub(crate) const_ty_cache: FxHashMap<(NamePtr<'t>, LevelsPtr<'t>), ValId>,
    /// `(constant, levels) -> the sort its type ends in`
    pub(crate) const_lvl_cache: FxHashMap<(NamePtr<'t>, LevelsPtr<'t>), Option<LevelPtr<'t>>>,
    /// `(recursor rule body, levels) -> the value of that body`
    pub(crate) rec_rule_cache: FxHashMap<(ExprPtr<'t>, LevelsPtr<'t>), ValId>,
    /// `stuck application -> what it reduces to`, `None` when it is stuck
    pub(crate) iota_cache: FxHashMap<ValId, Option<ValId>>,
    /// The constructor form of each string literal expanded so far.
    pub(crate) str_ctor_cache: FxHashMap<StringPtr<'t>, Option<ValId>>,
    /// `(value, inductive) -> the constructor application it expands to`
    pub(crate) struct_eta_cache: FxHashMap<(ValId, NamePtr<'t>), Option<ValId>>,
    /// `value -> whether an opened binder or free variable occurs in it`
    pub(crate) open_cache: FxHashMap<ValId, bool>,
    /// `value -> the value of its type`
    pub(crate) type_cache: FxHashMap<ValId, ValId>,
    /// `local expression -> the value denoting it`
    pub(crate) local_cache: FxHashMap<ExprPtr<'t>, ValId>,
    /// `rapier environment -> the same bindings as values`

    // ---- conversion results ----
    pub(crate) conv_pos: FxHashSet<(ValId, ValId)>,
    pub(crate) conv_neg: FxHashSet<(ValId, ValId)>,
    /// The strategy of the running attempt at a top-level conversion.
    pub(crate) conv_mode: ConvMode,
    /// Steps the running attempt at a top-level conversion may still take in
    /// its slice, or `u64::MAX` outside such an attempt.
    pub(crate) race_fuel: u64,
    /// Whether the running race still has one attempt only, which has not
    /// yet met a pair where the strategies differ; see `nb_conv`.
    pub(crate) race_shared: bool,
    /// Where `ConvMode::Unfold` starts after the shared attempt meets such a
    /// pair: the pair and the frames below it, or `None` to start over.
    pub(crate) fork: Option<(u32, ValId, ValId, Vec<UnifyFrame>)>,
    /// The pair a thread of `ConvMode::Mixed` hands to its scheduler, and
    /// the answer the scheduler hands back.
    pub(crate) choice: Option<(u32, ValId, ValId)>,
    pub(crate) join_answer: Option<bool>,
    /// The frames of the running comparisons.
    pub(crate) unify_stack: Vec<UnifyFrame>,
    /// The yielder of the running attempt at a top-level conversion, or null
    /// outside such an attempt.
    pub(crate) race_yield: *const crate::nbe_conv::RaceYielder,
    /// The runs of the comparison machine in progress: 1 inside a top-level
    /// conversion, and one more for each conversion or comparison that a
    /// running comparison starts and waits for.
    pub(crate) in_conv: u32,
    /// The conversions in progress that reduction or inference starts
    /// inside a comparison, such as the K rule's comparison of types. They
    /// compare the arguments first in every attempt, since their answers
    /// feed memos that every attempt reads.
    pub(crate) conv_nested: u32,
    /// Whether definitions unfold to their fused values (`fuse.rs`). Fixed
    /// for one attempt at a declaration.
    pub(crate) fuse: bool,
    /// Whether an attempt without fusion gives up at `FUSE_GATE`.
    pub(crate) gate: bool,
    /// Recursion wrapper unfoldings in this attempt, counted while `fuse` is
    /// off.
    pub(crate) wrap_count: u64,
}

impl<'t> Vals<'t> {
    pub(crate) fn new() -> Self {
        // The interning tables are built once per checking thread and kept
        // across declarations, so starting them at the size a mid-sized
        // declaration reaches spends one allocation instead of a rehash per
        // doubling on the way there.
        const PRE: usize = 1 << 14;
        fn pre<K: std::hash::Hash + Eq, V>() -> FxHashMap<K, V> {
            FxHashMap::with_capacity_and_hasher(PRE, Default::default())
        }
        Vals {
            vals: Vec::with_capacity(PRE),
            // index 0 of each of these arenas is the empty case, so that
            // VENV_NIL and SPINE_EMPTY are valid indices needing no special
            // casing on the lookup paths.
            spines: vec![SpineNode {
                elim: Elim::Proj {
                    ty_name: crate::util::Ptr::from(crate::util::DagMarker::ExportFile, 0),
                    idx: 0,
                },
                parent: 0,
                len: 0,
            }],
            spine_intern_app: pre(),
            spine_intern_proj: new_fx_hash_map(),
            rigid_intern: pre(),
            unfold_intern: pre(),
            lam_intern: pre(),
            pi_intern: new_fx_hash_map(),
            sort_intern: new_fx_hash_map(),
            nat_intern: new_fx_hash_map(),
            str_intern: new_fx_hash_map(),
            thunk_intern: pre(),
            clo_val_cache: pre(),
            unfold_cache: new_fx_hash_map(),
            const_val_cache: new_fx_hash_map(),
            const_ty_cache: new_fx_hash_map(),
            const_lvl_cache: new_fx_hash_map(),
            rec_rule_cache: new_fx_hash_map(),
            iota_cache: new_fx_hash_map(),
            str_ctor_cache: new_fx_hash_map(),
            struct_eta_cache: new_fx_hash_map(),
            open_cache: new_fx_hash_map(),
            type_cache: new_fx_hash_map(),
            local_cache: new_fx_hash_map(),
            conv_pos: new_fx_hash_set(),
            conv_neg: new_fx_hash_set(),
            conv_mode: ConvMode::Args,
            race_fuel: u64::MAX,
            race_shared: false,
            fork: None,
            choice: None,
            join_answer: None,
            unify_stack: Vec::new(),
            race_yield: std::ptr::null(),
            in_conv: 0,
            conv_nested: 0,
            fuse: false,
            gate: true,
            wrap_count: 0,
        }
    }

    /// Drop everything: values name arena positions, so nothing survives a
    /// declaration boundary. Capacity is kept where it is not extravagant.
    pub(crate) fn reset_decl(&mut self) {
        const CAP: usize = 1 << 16;
        fn rm<K: std::hash::Hash + Eq, V>(m: &mut FxHashMap<K, V>) {
            if m.capacity() > CAP {
                *m = new_fx_hash_map();
            } else if !m.is_empty() {
                m.clear();
            }
        }
        fn rs<K: std::hash::Hash + Eq>(m: &mut FxHashSet<K>) {
            if m.capacity() > CAP {
                *m = new_fx_hash_set();
            } else if !m.is_empty() {
                m.clear();
            }
        }
        if self.vals.capacity() > (1 << 20) {
            self.vals = Vec::new();
            let sentinel = self.spines.remove(0);
            self.spines = vec![sentinel];
        } else {
            self.vals.clear();
            self.spines.truncate(1);
        }
        rm(&mut self.spine_intern_app);
        rm(&mut self.spine_intern_proj);
        rm(&mut self.rigid_intern);
        rm(&mut self.unfold_intern);
        rm(&mut self.lam_intern);
        rm(&mut self.pi_intern);
        rm(&mut self.sort_intern);
        rm(&mut self.nat_intern);
        rm(&mut self.str_intern);
        rm(&mut self.thunk_intern);
        rm(&mut self.clo_val_cache);
        rm(&mut self.unfold_cache);
        rm(&mut self.const_val_cache);
        rm(&mut self.const_ty_cache);
        rm(&mut self.const_lvl_cache);
        rm(&mut self.rec_rule_cache);
        rm(&mut self.iota_cache);
        rm(&mut self.str_ctor_cache);
        rm(&mut self.struct_eta_cache);
        rm(&mut self.open_cache);
        rm(&mut self.type_cache);
        rm(&mut self.local_cache);
        rs(&mut self.conv_pos);
        rs(&mut self.conv_neg);
        self.conv_mode = ConvMode::Args;
        self.race_fuel = u64::MAX;
        self.unify_stack.clear();
        self.wrap_count = 0;
    }

    #[inline]
    pub(crate) fn get(&self, v: ValId) -> Value<'t> { self.vals[v as usize] }

    #[inline]
    fn alloc(&mut self, v: Value<'t>) -> ValId {
        let id = u32::try_from(self.vals.len()).expect("value arena overflow");
        self.vals.push(v);
        id
    }

    #[inline]

    pub(crate) fn spine_len(&self, s: SpineId) -> u32 { self.spines[s as usize].len }

    /// Extend an environment. Interned, so an environment built twice the
    /// same way is the same environment.
    pub(crate) fn spine_snoc(&mut self, parent: SpineId, elim: Elim<'t>) -> SpineId {
        self.tick(1);
        match elim {
            Elim::App(a) => {
                let Vals { spines, spine_intern_app, .. } = self;
                match spine_intern_app.entry((parent, a)) {
                    std::collections::hash_map::Entry::Occupied(o) => *o.get(),
                    std::collections::hash_map::Entry::Vacant(v) => {
                        let len = spines[parent as usize].len + 1;
                        let id =
                            u32::try_from(spines.len()).expect("spine arena overflow");
                        spines.push(SpineNode { elim, parent, len });
                        v.insert(id);
                        id
                    }
                }
            }
            Elim::Proj { ty_name, idx } => {
                let Vals { spines, spine_intern_proj, .. } = self;
                match spine_intern_proj.entry((parent, ty_name, idx)) {
                    std::collections::hash_map::Entry::Occupied(o) => *o.get(),
                    std::collections::hash_map::Entry::Vacant(v) => {
                        let len = spines[parent as usize].len + 1;
                        let id =
                            u32::try_from(spines.len()).expect("spine arena overflow");
                        spines.push(SpineNode { elim, parent, len });
                        v.insert(id);
                        id
                    }
                }
            }
        }
    }

    /// The eliminations of a spine, outermost last.
    pub(crate) fn spine_to_vec(&mut self, mut s: SpineId) -> Vec<Elim<'t>> {
        self.tick(self.spine_len(s) as u64);
        let mut out = Vec::with_capacity(self.spine_len(s) as usize);
        while self.spines[s as usize].len != 0 {
            let node = &self.spines[s as usize];
            out.push(node.elim);
            s = node.parent;
        }
        out.reverse();
        out
    }

    /// The arguments of a spine of applications, or `None` if a projection
    /// stands anywhere in it.
    pub(crate) fn spine_args(&mut self, mut s: SpineId) -> Option<Vec<ValId>> {
        self.tick(self.spine_len(s) as u64);
        let mut out = Vec::with_capacity(self.spine_len(s) as usize);
        while self.spines[s as usize].len != 0 {
            let node = &self.spines[s as usize];
            match node.elim {
                Elim::App(a) => out.push(a),
                Elim::Proj { .. } => return None,
            }
            s = node.parent;
        }
        out.reverse();
        Some(out)
    }

    /// The `i`th elimination counting from the innermost application.
    pub(crate) fn spine_get(&mut self, s: SpineId, i: usize) -> Option<Elim<'t>> {
        let len = self.spine_len(s) as usize;
        let mut steps = len.checked_sub(i + 1)?;
        self.tick(steps as u64);
        let mut cur = s;
        loop {
            let node = &self.spines[cur as usize];
            if node.len == 0 {
                return None;
            }
            if steps == 0 {
                return Some(node.elim);
            }
            steps -= 1;
            cur = node.parent;
        }
    }

    // ---- interned constructors ----

    /// Charge `n` steps to the running attempt at a top-level conversion.
    /// Every allocation in an interning table charges one step, and every
    /// walk charges one per node it visits, so a step is a bounded amount of
    /// work. A charge larger than what is left of the slice suspends the
    /// attempt as often as it takes to pay it in full.
    #[inline]
    pub(crate) fn tick(&mut self, mut n: u64) {
        while n > self.race_fuel {
            n -= self.race_fuel;
            self.race_fuel = 0;
            self.suspend();
        }
        self.race_fuel -= n;
    }

    /// Suspend the running attempt. The other attempt changes `self` before
    /// this returns, so the suspension is a call that receives `self` and is
    /// never inlined: no caller keeps a field of `self` across it.
    #[inline(never)]
    fn suspend(&mut self) {
        let yielder = std::hint::black_box(self.race_yield);
        // SAFETY: `race_yield` is the yielder of the running attempt.
        unsafe { (*yielder).suspend(crate::nbe_conv::Turn::Slice) };
        self.race_yield = yielder;
        std::hint::black_box(&mut *self);
    }

    pub(crate) fn mk_rigid(&mut self, head: RigidHead<'t>, spine: SpineId) -> ValId {
        self.tick(1);
        let Vals { vals, rigid_intern, .. } = self;
        match rigid_intern.entry((head, spine)) {
            std::collections::hash_map::Entry::Occupied(o) => *o.get(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                let id = u32::try_from(vals.len()).expect("value arena overflow");
                vals.push(Value::Rigid { head, spine });
                slot.insert(id);
                id
            }
        }
    }

    /// The variable standing for a binder opened at `level`. Interned on the
    /// level and the type, so two openings of the same binder are the same
    /// variable and everything built over them coincides.
    pub(crate) fn mk_bvar(&mut self, level: u32, ty: ValId) -> ValId {
        self.mk_rigid(RigidHead::BVar(level, ty), SPINE_EMPTY)
    }

    pub(crate) fn mk_unfold(
        &mut self,
        name: NamePtr<'t>,
        levels: LevelsPtr<'t>,
        spine: SpineId,
    ) -> ValId {
        self.tick(1);
        let Vals { vals, unfold_intern, .. } = self;
        match unfold_intern.entry((name, levels, spine)) {
            std::collections::hash_map::Entry::Occupied(o) => *o.get(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                let id = u32::try_from(vals.len()).expect("value arena overflow");
                vals.push(Value::Unfold { name, levels, spine, forced: None });
                slot.insert(id);
                id
            }
        }
    }

    pub(crate) fn mk_lam(
        &mut self,
        binder_name: NamePtr<'t>,
        binder_style: BinderStyle,
        binder_type: ExprPtr<'t>,
        env: VEnvId,
        body: ExprPtr<'t>,
    ) -> ValId {
        self.tick(1);
        let Vals { vals, lam_intern, .. } = self;
        match lam_intern.entry((binder_type, env, body)) {
            std::collections::hash_map::Entry::Occupied(o) => *o.get(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                let id = u32::try_from(vals.len()).expect("value arena overflow");
                vals.push(Value::Lam {
                    binder_name,
                    binder_style,
                    binder_type,
                    domain: None,
                    env,
                    body,
                });
                slot.insert(id);
                id
            }
        }
    }

    pub(crate) fn mk_pi(
        &mut self,
        binder_name: NamePtr<'t>,
        binder_style: BinderStyle,
        domain: ValId,
        env: VEnvId,
        body: ExprPtr<'t>,
    ) -> ValId {
        self.tick(1);
        let Vals { vals, pi_intern, .. } = self;
        match pi_intern.entry((domain, env, body)) {
            std::collections::hash_map::Entry::Occupied(o) => *o.get(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                let id = u32::try_from(vals.len()).expect("value arena overflow");
                vals.push(Value::Pi { binder_name, binder_style, domain, env, body });
                slot.insert(id);
                id
            }
        }
    }

    pub(crate) fn mk_sort(&mut self, level: LevelPtr<'t>) -> ValId {
        self.tick(1);
        if let Some(&v) = self.sort_intern.get(&level) {
            return v;
        }
        let v = self.alloc(Value::Sort { level });
        self.sort_intern.insert(level, v);
        v
    }

    pub(crate) fn mk_nat(&mut self, ptr: BigUintPtr<'t>) -> ValId {
        self.tick(1);
        if let Some(&v) = self.nat_intern.get(&ptr) {
            return v;
        }
        let v = self.alloc(Value::NatLit { ptr });
        self.nat_intern.insert(ptr, v);
        v
    }

    pub(crate) fn mk_str(&mut self, ptr: StringPtr<'t>) -> ValId {
        self.tick(1);
        if let Some(&v) = self.str_intern.get(&ptr) {
            return v;
        }
        let v = self.alloc(Value::StrLit { ptr });
        self.str_intern.insert(ptr, v);
        v
    }

    /// A thunk interned under `key_env`, the environment projected onto the
    /// entries `expr` reads, and forced under `env`, the environment whose
    /// indices `expr`'s variables name. Two closures agreeing on the read
    /// entries share the thunk, and with it the forced cell.
    pub(crate) fn mk_thunk_keyed(
        &mut self,
        key_env: VEnvId,
        env: VEnvId,
        expr: ExprPtr<'t>,
    ) -> ValId {
        self.tick(1);
        let Vals { vals, thunk_intern, .. } = self;
        match thunk_intern.entry((key_env, expr)) {
            std::collections::hash_map::Entry::Occupied(o) => *o.get(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                let id = u32::try_from(vals.len()).expect("value arena overflow");
                vals.push(Value::Thunk { env, expr, forced: None });
                slot.insert(id);
                id
            }
        }
    }

    /// Record what a thunk evaluated to, so it is evaluated once.
    pub(crate) fn set_forced(&mut self, v: ValId, r: ValId) {
        match &mut self.vals[v as usize] {
            Value::Thunk { forced, .. } | Value::Unfold { forced, .. } => *forced = Some(r),
            _ => {}
        }
    }

    /// Record the value of a lambda's domain, so it is evaluated once.
    pub(crate) fn set_domain(&mut self, v: ValId, d: ValId) {
        if let Value::Lam { domain, .. } = &mut self.vals[v as usize] {
            *domain = Some(d);
        }
    }
}
