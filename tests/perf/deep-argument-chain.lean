/-
Mechanism: deciding the arguments of two applications of the same constant
convertible before unfolding that constant, where the comparison is longer
than any fixed budget and every unfolding passes the arguments on, grown.

Write `#m` for the unary numeral `N.S (N.S (... N.O))` with m successors.
`rep m` builds `#m` one successor per recursor step and `rep2 m` builds
`#(2m)` two successors per step, so `rep M` and `rep2 (M/2)` are convertible,
and comparing them walks both numerals in Θ(M) steps with no convertible
pair of recursor applications on the way.

`f i x := f (i+1) (N.S x)` for i < L, and `f L x := Box.box x`. The
declaration compares

  f 0 (rep M)   with   f 0 (rep2 (M/2))

Comparing the arguments of `f 0` answers in Θ(M). Unfolding passes
`N.S^i (rep M)` against `N.S^i (rep2 (M/2))` to `f i`, and a checker that
tries each of them under a fixed budget smaller than M spends that budget
L times. Running at L, 4L, 16L separates a cost that is constant in L from
one that grows linearly with it.

For lean-kernel-arena:
  lean4export deep-argument-chain.lean > test.jsonl
  # declaration to check: kernel_deep_argument_chain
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

noncomputable def rep (m : Nat) : N :=
  Nat.rec (motive := fun _ => N) N.O (fun _ ih => N.S ih) m

noncomputable def rep2 (m : Nat) : N :=
  Nat.rec (motive := fun _ => N) N.O (fun _ ih => N.S (N.S ih)) m

run_elab do
  let m := 1 <<< 20
  let l := 128
  let nTy := mkConst ``N
  let ty := Expr.forallE `x nTy (mkConst ``Box) .default
  let fName (i : Nat) : Name := .mkSimple s!"f{i}"
  Lean.addDecl (.defnDecl {
    name := fName l, levelParams := [], type := ty
    value := .lam `x nTy (mkApp (mkConst ``Box.box) (.bvar 0)) .default
    hints := .regular 1, safety := .safe })
  for j in [0:l] do
    let i := l - 1 - j
    Lean.addDecl (.defnDecl {
      name := fName i, levelParams := [], type := ty
      value := .lam `x nTy (mkApp (mkConst (fName (i+1))) (mkApp (mkConst ``N.S) (.bvar 0))) .default
      hints := .regular (l - i + 1).toUInt32, safety := .safe })
  let lhs := mkApp (mkConst (fName 0)) (mkApp (mkConst ``rep) (mkRawNatLit m))
  let rhs := mkApp (mkConst (fName 0)) (mkApp (mkConst ``rep2) (mkRawNatLit (m / 2)))
  Lean.addDecl (.thmDecl {
    name := `kernel_deep_argument_chain
    levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) (mkConst ``Box) lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Box) lhs
  })
