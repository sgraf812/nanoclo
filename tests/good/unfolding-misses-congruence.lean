/-
Mechanism: two applications of one constant that are equal by comparing
the arguments but not after unfolding.

  def f (_ : Nat) {x : Nat} (h : Acc Nat.lt x) : Nat := Acc.rec (fun _ _ _ => 0) h

`s` takes 1000 steps of `Nat.rec` to reach 1000, and `t` is the literal
1000. The theorem states

  ∀ x (hh : Acc Nat.lt x) g, f s hh = f t (Acc.intro x g)

Comparing the arguments answers yes: `s` reduces to `t`, and the two proofs
are equal by proof irrelevance. Unfolding both sides first leaves
`Acc.rec _ hh` against `0`, which are not convertible, since `Acc` has no K
rule. A checker must accept this declaration.

For lean-kernel-arena:
  lean4export unfolding-misses-congruence.lean > test.jsonl
  # declaration to check: kernel_unfolding_misses_congruence
-/
import Lean
open Lean Elab Command
set_option maxRecDepth 1000000
set_option maxHeartbeats 0

noncomputable def f (_ : Nat) {x : Nat} (h : Acc Nat.lt x) : Nat :=
  Acc.rec (motive := fun _ _ => Nat) (fun _ _ _ => 0) h

run_elab do
  let n := 1000
  let nat := mkConst ``Nat
  let motive := Expr.lam `x nat nat .default
  let step := Expr.lam `x nat (Expr.lam `ih nat (mkApp (mkConst ``Nat.succ) (.bvar 0)) .default) .default
  let s := mkApp4 (mkConst ``Nat.rec [1]) motive (mkRawNatLit 0) step (mkRawNatLit n)
  let t := mkRawNatLit n
  let lt := mkConst ``Nat.lt
  -- binders: x, hh, g
  let acc (y : Expr) := mkApp3 (mkConst ``Acc [1]) nat lt y
  let gTy (_x : Expr) := Expr.forallE `y nat (.forallE `h (mkApp2 lt (.bvar 0) (.bvar 2)) (acc (.bvar 1)) .default) .default
  let lhs := mkApp3 (mkConst ``f) s (.bvar 2) (.bvar 1)
  let rhs := mkApp3 (mkConst ``f) t (.bvar 2) (mkApp4 (mkConst ``Acc.intro [1]) nat lt (.bvar 2) (.bvar 0))
  let bind (b : Expr → Expr → Expr) (body : Expr) : Expr :=
    b nat (b (acc (.bvar 0)) (b (gTy (.bvar 1)) body))
  let ty := bind (fun d b => .forallE `a d b .default) (mkApp3 (mkConst ``Eq [1]) nat lhs rhs)
  let val := bind (fun d b => .lam `a d b .default) (mkApp2 (mkConst ``Eq.refl [1]) nat lhs)
  Lean.addDecl (.thmDecl { name := `kernel_unfolding_misses_congruence, levelParams := [], type := ty, value := val })
