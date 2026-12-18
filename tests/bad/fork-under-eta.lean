/-
Mechanism: a pair where the strategies differ inside a comparison that
structure eta starts and waits for.

  structure S where (a b : Nat)
  def d (_ : Nat) : Nat := 0

`s` takes 1000 steps of `Nat.rec` to reach 1000, and `t` is the literal
1000. The first theorem states

  ∀ k : Nat → S, k (d s) = S.mk (k (d t)).1 7

which is false: field `b` of `k (d s)` need not be 7. Structure eta compares
`(k (d s)).1` with `(k (d t)).1`, which meets the pair `d s`, `d t`, and then
`(k (d s)).2` with `7`, which fails. The second theorem derives `False`.

A checker must reject this declaration.

For lean-kernel-arena:
  lean4export fork-under-eta.lean > test.jsonl
  # declaration to check (expected: rejected): kernel_fork_under_eta
-/
import Lean
open Lean Elab Command
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

structure S where
  a : Nat
  b : Nat
def d (_ : Nat) : Nat := 0

run_elab do
  let n := 1000
  let nat := mkConst ``Nat
  let motive := Expr.lam `x nat nat .default
  let step := Expr.lam `x nat (Expr.lam `ih nat (mkApp (mkConst ``Nat.succ) (.bvar 0)) .default) .default
  -- s takes n steps of Nat.rec; t is the literal n
  let s := mkApp4 (mkConst ``Nat.rec [1]) motive (mkRawNatLit 1) step (mkRawNatLit n)
  let t := mkRawNatLit n
  let S := mkConst ``S
  let x := mkApp (.bvar 0) (mkApp (mkConst ``d) s)
  let x' := mkApp (.bvar 0) (mkApp (mkConst ``d) t)
  let f1 := mkRawNatLit 7
  let y := mkApp2 (mkConst ``S.mk) (Expr.proj ``S 0 x') f1
  Lean.addDecl (.thmDecl {
    name := `kernel_fork_under_eta_eq, levelParams := []
    type := .forallE `k (.forallE `n nat S .default) (mkApp3 (mkConst ``Eq [1]) S x y) .default
    value := .lam `k (.forallE `n nat S .default) (mkApp2 (mkConst ``Eq.refl [1]) S x) .default })

theorem kernel_fork_under_eta : False :=
  absurd (show (0 : Nat) = 7 from congrArg S.b (kernel_fork_under_eta_eq (fun _ => ⟨0, 0⟩))) (by decide)
