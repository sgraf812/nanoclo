/-
Mechanism: comparing two neutral terms under a long chain of projections,
in the attempt that loses a race.

With `f` a bound variable, `X := (f 0).1^N` and `Y := (f 1).1^N`, and
`g_i s := g_{i-1} s`, the declaration checks `g_M X = g_M Y`. Unfolding
`g_M` answers after Θ(M) steps. Comparing arguments first compares `X`
with `Y` at each of the M levels, and each comparison walks both chains of
N projections. A checker that charges such a walk nothing spends Θ(M·N);
one that charges every node of a spine it walks spends Θ(M + N).

For lean-kernel-arena:
  lean4export projection-chain-race.lean > test.jsonl
  # declaration to check: kernel_projection_chain_race
-/
import Lean
open Lean Elab Command
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

run_elab do
  let n := 8000
  let m := n
  let nat := mkConst ``Nat
  let sT := mkConst `S4p
  Lean.addDecl (.inductDecl [] 0 [{ name := `S4p, type := mkSort (.succ .zero), ctors := [{ name := `S4p.mk, type := .forallE `a sT (.forallE `b nat sT .default) .default }] }] false)
  let mk (k : Nat) : Expr := Id.run do
    let mut e := mkApp (.bvar 0) (mkRawNatLit k)
    for _ in [0:n] do e := .proj `S4p 0 e
    return e
  let gty := Expr.forallE `s sT nat .default
  let nm (i : Nat) : Name := .mkSimple s!"g4p{i}"
  Lean.addDecl (.defnDecl { name := nm 0, levelParams := [], type := gty, value := .lam `s sT (mkRawNatLit 0) .default, hints := .regular 1, safety := .safe })
  for i in [1:m+1] do
    Lean.addDecl (.defnDecl { name := nm i, levelParams := [], type := gty, value := .lam `s sT (mkApp (mkConst (nm (i-1))) (.bvar 0)) .default, hints := .regular (i+1).toUInt32, safety := .safe })
  let lhs := mkApp (mkConst (nm m)) (mk 0)
  let rhs := mkApp (mkConst (nm m)) (mk 1)
  Lean.addDecl (.thmDecl {
    name := `kernel_projection_chain_race, levelParams := []
    type := .forallE `f (.forallE `a nat sT .default) (mkApp3 (mkConst ``Eq [1]) nat lhs rhs) .default
    value := .lam `f (.forallE `a nat sT .default) (mkApp2 (mkConst ``Eq.refl [1]) nat lhs) .default })
