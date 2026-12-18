/-
Mechanism: recursion on a large literal, one predecessor per step, in the
attempt that loses a race.

`walk h c y` takes the predecessor of the literal `h` once for each unit of
`c`, then returns `y`. `f x := walk (2^(64K)) T x`. The declaration compares

  f (repA M)   with   f (repB M)

Comparing arguments answers in Θ(M) and never builds the literal.
Unfolding takes T predecessors of a K-limb literal. A checker that charges
a predecessor one step lets the losing attempt spend Θ(K) per step of its
slices; one that charges the limbs spends a constant per step.

For lean-kernel-arena:
  lean4export literal-recursion-race.lean > test.jsonl
  # declaration to check: kernel_literal_recursion_race
-/
import Lean
open Lean Elab Command
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

inductive N where
  | O : N
  | S : N → N

noncomputable def repA (m : Nat) : N :=
  Nat.rec (motive := fun _ => N) N.O (fun _ ih => N.S ih) m

noncomputable def repB (m : Nat) : N :=
  Nat.rec (motive := fun _ => N) N.O (fun _ ih => (fun z => N.S z) ih) m

/-- `walk h c y` steps down the literal `h` once per unit of `c`, then returns `y`. -/
noncomputable def walk (h c : Nat) (y : N) : N :=
  Nat.rec (motive := fun _ => Nat → N → N) (fun _ y => y)
    (fun _ ih c y => Nat.rec (motive := fun _ => N) y (fun c' _ => ih c' y) c) h c y

run_elab do
  let k := 100000
  let t := 10000
  let m := 5000
  let nTy := mkConst ``N
  -- f x := walk (1 <<< (64*k)) t x
  let huge := mkApp2 (mkConst ``Nat.shiftLeft) (mkRawNatLit 1) (mkRawNatLit (64 * k))
  Lean.addDecl (.defnDecl {
    name := `f, levelParams := [], type := .forallE `x nTy nTy .default
    value := .lam `x nTy (mkApp3 (mkConst ``walk) huge (mkRawNatLit t) (.bvar 0)) .default
    hints := .regular 10, safety := .safe })
  let lhs := mkApp (mkConst `f) (mkApp (mkConst ``repA) (mkRawNatLit m))
  let rhs := mkApp (mkConst `f) (mkApp (mkConst ``repB) (mkRawNatLit m))
  Lean.addDecl (.thmDecl {
    name := `kernel_literal_recursion_race, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) nTy lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) nTy lhs })
