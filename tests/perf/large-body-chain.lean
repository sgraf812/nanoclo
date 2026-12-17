/-
Mechanism: unfolding a definition with a large body to compare the
arguments of two applications of one constant, at every step of an unfold
chain whose last constant discards the arguments.

`g t := T.big c c … c t` with B copies of the constructor `c`, so unfolding
`g` once builds an application of B + 1 arguments. `f i t := f (i+1) (g t)`
for i < L, and `f L t := Box.box`. The declaration compares

  f 0 T.x   with   f 0 T.y

Unfolding the chain answers in Θ(L) and never unfolds `g`. Comparing the
arguments of `f i` first meets `gⁱ T.x` against `gⁱ T.y`, which differ, and
unfolding the two sides of that pair costs Θ(B) at each of the L steps, for
Θ(L·B). Running at L, 2L separates a cost that is constant in L from one
that grows with L·B.

For lean-kernel-arena:
  lean4export large-body-chain.lean > test.jsonl
  # declaration to check: kernel_large_body_chain
-/
import Lean

open Lean Elab Command

set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

inductive Box where
  | box : Box

run_elab do
  let b := 20000
  let l := 2000
  let tTy := mkConst `T
  let mut bigTy := tTy
  for _ in [0:b+1] do
    bigTy := .forallE `a tTy bigTy .default
  Lean.addDecl (.inductDecl [] 0 [{ name := `T, type := .sort 1, ctors := [
    { name := `T.c, type := tTy }, { name := `T.x, type := tTy }, { name := `T.y, type := tTy },
    { name := `T.big, type := bigTy }] }] false)
  let mut body := mkConst `T.big
  for _ in [0:b] do
    body := mkApp body (mkConst `T.c)
  body := mkApp body (.bvar 0)
  Lean.addDecl (.defnDecl {
    name := `g, levelParams := [], type := .forallE `t tTy tTy .default
    value := .lam `t tTy body .default
    hints := .regular 1, safety := .safe })
  let ty := Expr.forallE `t tTy (mkConst ``Box) .default
  let fName (i : Nat) : Name := .mkSimple s!"f{i}"
  Lean.addDecl (.defnDecl {
    name := fName l, levelParams := [], type := ty
    value := .lam `t tTy (mkConst ``Box.box) .default
    hints := .regular 2, safety := .safe })
  for j in [0:l] do
    let i := l - 1 - j
    Lean.addDecl (.defnDecl {
      name := fName i, levelParams := [], type := ty
      value := .lam `t tTy (mkApp (mkConst (fName (i+1))) (mkApp (mkConst `g) (.bvar 0))) .default
      hints := .regular (l - i + 2).toUInt32, safety := .safe })
  let lhs := mkApp (mkConst (fName 0)) (mkConst `T.x)
  let rhs := mkApp (mkConst (fName 0)) (mkConst `T.y)
  Lean.addDecl (.thmDecl {
    name := `kernel_large_body_chain, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) (mkConst ``Box) lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Box) lhs })
