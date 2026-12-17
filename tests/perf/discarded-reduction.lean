/-
Mechanism: comparing the arguments of two applications of the same constant
when that constant discards its argument, and the comparison reduces a
recursor whose major premise is expensive to bring to weak head normal form.

Write `#k` for the unary numeral `N.S (N.S (... N.O))` with k successors.
`exp2 #k` evaluates to `#(2^k)`, and `drain m` reaches its weak head normal
form `N.O` after one recursor step per successor of `m`, so the weak head
normal form of `drain (exp2 #k)` costs Θ(2^k). `dropArg` maps every numeral
to `N.O`.

Write `A z` for `N.rec (motive := fun _ => N) z (fun _ _ => N.O) (drain (exp2 #k))`.
The declaration compares

  dropArg (A N.O)   with   dropArg (A (N.S N.O))

The arguments of `dropArg` differ in their minor premise. Deciding them
unequal fires the recursor on both sides, which brings the major premise to
weak head normal form at cost Θ(2^k), and the answer is then thrown away:
unfolding `dropArg` on both sides leaves `N.O` against `N.O`. An engine that
unfolds `dropArg` before looking at its argument answers in Θ(1). Running at
k, k+2, k+4 separates the two behaviours as a cost that is constant in k
against one that grows as 2^k.

`dbl`, `exp2` and `drain` are written with `N.rec` applied directly, so each
exported definition is a single recursor application, with no
`WellFounded.fix` or `brecOn` wrapper in between.

For lean-kernel-arena:
  lean4export discarded-reduction.lean > test.jsonl
  # declaration to check: kernel_discarded_reduction
-/
import Lean

open Lean Elab Command

set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

inductive N where
  | O : N
  | S : N → N

noncomputable def dbl (m : N) : N :=
  N.rec (motive := fun _ => N) N.O (fun _ ih => N.S (N.S ih)) m

noncomputable def exp2 (m : N) : N :=
  N.rec (motive := fun _ => N) (N.S N.O) (fun _ ih => dbl ih) m

noncomputable def drain (m : N) : N :=
  N.rec (motive := fun _ => N) N.O (fun _ ih => ih) m

def dropArg (_ : N) : N := N.O

run_elab do
  let k := 18
  let ty := mkConst ``N
  let num : Nat → Expr := fun k => Id.run do
    let mut e := mkConst ``N.O
    for _ in [:k] do
      e := mkApp (mkConst ``N.S) e
    return e
  let major := mkApp (mkConst ``drain) (mkApp (mkConst ``exp2) (num k))
  let motive := Expr.lam `_ ty ty .default
  let step := Expr.lam `_ ty (.lam `_ ty (mkConst ``N.O) .default) .default
  let a : Expr → Expr := fun z => mkApp4 (mkConst ``N.rec [1]) motive z step major
  let lhs := mkApp (mkConst ``dropArg) (a (mkConst ``N.O))
  let rhs := mkApp (mkConst ``dropArg) (a (mkApp (mkConst ``N.S) (mkConst ``N.O)))
  Lean.addDecl (.thmDecl {
    name := `kernel_discarded_reduction
    levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) ty lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) ty lhs
  })
