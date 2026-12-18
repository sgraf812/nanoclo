/-
Mechanism: the attempt that loses a race unfolds enough recursion wrappers
to cross the fusion gate of the declaration.

`W.match_1 n x` is `N.S` applied 2^n times to `x`, by recursion on a literal
through the wrapper `V.match_1 z := z`. `F` and `G` both have the body
`fun x => W.match_1 n x`. The declaration compares

  F (repA M)   with   G (repB M)

Comparing arguments meets `W.match_1 n a` against `W.match_1 n b` and
answers in Θ(M) without unfolding a wrapper. Unfolding walks the 2^n
constructors through `V.match_1`, crossing the gate. A checker whose losing
attempt can trigger the fused recheck of the declaration spends Θ(2^n);
one where only the winner's unfoldings count spends Θ(M).

For lean-kernel-arena:
  lean4export fusion-gate-race.lean > test.jsonl
  # declaration to check: kernel_fusion_gate_race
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

def V.match_1 (z : N) : N := z

/-- `W.match_1 n x` is `N.S` applied `2^n` times to `x`. -/
noncomputable def W.match_1 (n : Nat) (x : N) : N :=
  Nat.rec (motive := fun _ => N → N) (fun y => N.S y)
    (fun _ ih y => V.match_1 (ih (ih y))) n x

run_elab do
  let n := 19
  let m := 100000
  let nTy := mkConst ``N
  let ty := Expr.forallE `x nTy nTy .default
  let body := Expr.lam `x nTy (mkApp2 (mkConst ``W.match_1) (mkRawNatLit n) (.bvar 0)) .default
  for nm in [`F, `G] do
    Lean.addDecl (.defnDecl {
      name := nm, levelParams := [], type := ty, value := body
      hints := .regular 10, safety := .safe })
  let lhs := mkApp (mkConst `F) (mkApp (mkConst ``repA) (mkRawNatLit m))
  let rhs := mkApp (mkConst `G) (mkApp (mkConst ``repB) (mkRawNatLit m))
  Lean.addDecl (.thmDecl {
    name := `kernel_fusion_gate_race, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) nTy lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) nTy lhs })
