/-
Mechanism: comparing two universe levels that are equal by antisymmetry but
distinct as terms, at every step of an unfold chain whose last constant
discards the comparison.

`lv` is `max v (max u (max v … u))` and `lv'` the same with `u` and `v`
swapped, each of n `max` nodes. `k.{w} n := n`. `f i t := f (i+1) (T.wrap t)`
for i < L, and `f L t := Box.box`. The declaration compares

  f 0 (T.base (k.{lv} 0))   with   f 0 (T.base (k.{lv'} 1))

Unfolding the chain answers in Θ(L). Comparing the arguments of each `f i`
first meets `k.{lv} 0` against `k.{lv'} 1` at each of the L steps, and a
checker that decides `lv = lv'` again each time spends Θ(n) on each, for
Θ(L·n). Running at n, 4n separates a cost that is constant in n from one
that grows with it.

For lean-kernel-arena:
  lean4export level-comparison-chain.lean > test.jsonl
  # declaration to check: kernel_level_comparison_chain
-/
import Lean

open Lean Elab Command

set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

universe u v

inductive T where
  | base : Nat → T
  | wrap : T → T

inductive Box where
  | box : Box


run_elab do
  let n := 8000
  let l := 1000
  let pu := Level.param `u
  let pv := Level.param `v
  -- lv = max u (max v (max u ...)), lv' = the same with u and v swapped: equal by antisymmetry.
  let mut lv := pu
  let mut lv' := pv
  for i in [0:n] do
    lv := Level.max (if i % 2 == 0 then pv else pu) lv
    lv' := Level.max (if i % 2 == 0 then pu else pv) lv'
  let natTy := mkConst ``Nat
  Lean.addDecl (.defnDecl {
    name := `k, levelParams := [`w], type := .forallE `n natTy natTy .default
    value := .lam `n natTy (.bvar 0) .default
    hints := .regular 1, safety := .safe })
  let tTy := mkConst ``T
  let ty := Expr.forallE `t tTy (mkConst ``Box) .default
  let fName (i : Nat) : Name := .mkSimple s!"f{i}"
  Lean.addDecl (.defnDecl {
    name := fName l, levelParams := [], type := ty
    value := .lam `t tTy (mkConst ``Box.box) .default
    hints := .regular 1, safety := .safe })
  for j in [0:l] do
    let i := l - 1 - j
    Lean.addDecl (.defnDecl {
      name := fName i, levelParams := [], type := ty
      value := .lam `t tTy (mkApp (mkConst (fName (i+1))) (mkApp (mkConst ``T.wrap) (.bvar 0))) .default
      hints := .regular (l - i + 1).toUInt32, safety := .safe })
  let lhs := mkApp (mkConst (fName 0)) (mkApp (mkConst ``T.base) (mkApp (mkConst `k [lv]) (mkRawNatLit 0)))
  let rhs := mkApp (mkConst (fName 0)) (mkApp (mkConst ``T.base) (mkApp (mkConst `k [lv']) (mkRawNatLit 1)))
  Lean.addDecl (.thmDecl {
    name := `kernel_level_comparison_chain, levelParams := [`u, `v]
    type := mkApp3 (mkConst ``Eq [1]) (mkConst ``Box) lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Box) lhs })
