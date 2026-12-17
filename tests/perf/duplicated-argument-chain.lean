/-
Mechanism: deciding the arguments of two applications of the same constant
convertible before unfolding that constant, where every unfolding doubles
the arguments, and the comparison is longer than any fixed budget.

Write `#m` for the unary numeral `N.S (N.S (... N.O))` with m successors.
`rep m` builds `#m` one successor per recursor step and `rep2 m` builds
`#(2m)` two successors per step, so `rep M` and `rep2 (M/2)` are convertible
at cost Θ(M).

`f i x := f (i+1) (T.pair x x)` for i < L, and `f L x := Box.box x`. The
declaration compares

  f 0 (T.leaf (rep M))   with   f 0 (T.leaf (rep2 (M/2)))

Comparing the arguments of `f 0` answers in Θ(M). Unfolding the chain
instead builds two complete binary trees with 2^L leaves and compares them
at cost Θ(M + 2^L). Running at L, L+2, L+4 separates a cost that is constant
in L from one that grows as 2^L.

For lean-kernel-arena:
  lean4export duplicated-argument-chain.lean > test.jsonl
  # declaration to check: kernel_duplicated_argument_chain
-/
import Lean

open Lean Elab Command

set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

inductive N where
  | O : N
  | S : N → N

inductive T where
  | leaf : N → T
  | pair : T → T → T

inductive Box where
  | box : T → Box

noncomputable def rep (m : Nat) : N :=
  Nat.rec (motive := fun _ => N) N.O (fun _ ih => N.S ih) m

noncomputable def rep2 (m : Nat) : N :=
  Nat.rec (motive := fun _ => N) N.O (fun _ ih => N.S (N.S ih)) m

run_elab do
  let m := 1 <<< 20
  let l := 24
  let tTy := mkConst ``T
  let ty := Expr.forallE `x tTy (mkConst ``Box) .default
  let fName (i : Nat) : Name := .mkSimple s!"f{i}"
  Lean.addDecl (.defnDecl {
    name := fName l, levelParams := [], type := ty
    value := .lam `x tTy (mkApp (mkConst ``Box.box) (.bvar 0)) .default
    hints := .regular 1, safety := .safe })
  for j in [0:l] do
    let i := l - 1 - j
    Lean.addDecl (.defnDecl {
      name := fName i, levelParams := [], type := ty
      value := .lam `x tTy (mkApp (mkConst (fName (i+1))) (mkApp2 (mkConst ``T.pair) (.bvar 0) (.bvar 0))) .default
      hints := .regular (l - i + 1).toUInt32, safety := .safe })
  let leaf (e : Expr) := mkApp (mkConst ``T.leaf) e
  let lhs := mkApp (mkConst (fName 0)) (leaf (mkApp (mkConst ``rep) (mkRawNatLit m)))
  let rhs := mkApp (mkConst (fName 0)) (leaf (mkApp (mkConst ``rep2) (mkRawNatLit (m / 2))))
  Lean.addDecl (.thmDecl {
    name := `kernel_duplicated_argument_chain
    levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) (mkConst ``Box) lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Box) lhs
  })
