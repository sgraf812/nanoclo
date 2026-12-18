/-
Mechanism: an unfold chain in an argument position that is not the last,
next to a pair of arguments whose comparison is long and fails.

`rep m` and `rep2 m` build unary numerals by recursion on a literal, the
second two constructors per step. `f i x := f (i+1) (N.S x)` for i < L, and
`f L _ := Box.box N.O`. The declaration compares

  Pair.mk (f 0 (rep M)) box   with   Pair.mk (f 0 (rep2 (M/2+1))) box

Unfolding the chain answers in Θ(L). Comparing the arguments of `f 0`
first meets `rep M` against `rep2 (M/2+1)`, which differ only after Θ(M)
steps. A checker that alternates the two strategies and restarts the
unfolding one from scratch after each turn spends a constant factor more
than unfolding alone, a factor that peaks just past each doubling of its
fuel; one that keeps the work of every turn spends about twice unfolding
alone. Running at L = 1250 and L = 4000 shows both sides of a doubling.

For lean-kernel-arena:
  lean4export race-restart.lean > test.jsonl
  # declaration to check: kernel_race_restart
-/
import Lean

open Lean Elab Command

set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

inductive N where
  | O : N
  | S : N → N

inductive Box where
  | box : N → Box

inductive Pair where
  | mk : Box → Box → Pair

noncomputable def rep (m : Nat) : N :=
  Nat.rec (motive := fun _ => N) N.O (fun _ ih => N.S ih) m

noncomputable def rep2 (m : Nat) : N :=
  Nat.rec (motive := fun _ => N) N.O (fun _ ih => N.S (N.S ih)) m

run_elab do
  let m := 1 <<< 24
  let l := 1250
  let nTy := mkConst ``N
  let ty := Expr.forallE `x nTy (mkConst ``Box) .default
  let fName (i : Nat) : Name := .mkSimple s!"f{i}"
  Lean.addDecl (.defnDecl {
    name := fName l, levelParams := [], type := ty
    value := .lam `x nTy (mkApp (mkConst ``Box.box) (mkConst ``N.O)) .default
    hints := .regular 1, safety := .safe })
  for j in [0:l] do
    let i := l - 1 - j
    Lean.addDecl (.defnDecl {
      name := fName i, levelParams := [], type := ty
      value := .lam `x nTy (mkApp (mkConst (fName (i+1))) (mkApp (mkConst ``N.S) (.bvar 0))) .default
      hints := .regular (l - i + 1).toUInt32, safety := .safe })
  let bx := mkApp (mkConst ``Box.box) (mkConst ``N.O)
  let lhs := mkApp2 (mkConst ``Pair.mk) (mkApp (mkConst (fName 0)) (mkApp (mkConst ``rep) (mkRawNatLit m))) bx
  let rhs := mkApp2 (mkConst ``Pair.mk) (mkApp (mkConst (fName 0)) (mkApp (mkConst ``rep2) (mkRawNatLit (m / 2 + 1)))) bx
  Lean.addDecl (.thmDecl {
    name := `kernel_race_restart, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) (mkConst ``Pair) lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Pair) lhs })
