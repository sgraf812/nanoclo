/-
Mechanism: a chain of nested pairs of applications of one constant, each
of which keeps one waiting thread of the racing strategy.

`K z := O`, `F_0 z := Nat.rec (K z) (fun _ ih => ih) m` and
`F_k z := F_{k-1} z`. The theorem states `F_n O = F_n (S O)`. At every
level the arguments differ at once, and unfolding leads to the next level.
Below the chain, both sides walk m iota steps. With n = 20000 the racing
strategy holds more waiting threads than the address space has room for
stacks.

For lean-kernel-arena:
  lean4export deep-choice-chain.lean > test.jsonl
  # declaration to check: kernel_deep_choice_chain
-/
import Lean
open Lean Elab Command
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

run_elab do
  let n := 20000
  let m := 300000
  let nat := mkConst ``Nat
  let nT := mkConst `N6
  Lean.addDecl (.inductDecl [] 0 [{ name := `N6, type := mkSort (.succ .zero), ctors := [{ name := `N6.O, type := nT }, { name := `N6.S, type := .forallE `a nT nT .default }] }] false)
  let defn (name : Name) (ty val : Expr) (h : Nat) : CoreM Unit :=
    Lean.addDecl (.defnDecl { name := name, levelParams := [], type := ty, value := val, hints := .regular h.toUInt32, safety := .safe })
  let fT := Expr.forallE `z nT nT .default
  defn `K6 fT (.lam `z nT (mkConst `N6.O) .default) 1
  let loop (a : Expr) (b : Nat) : Expr :=
    mkApp4 (mkConst ``Nat.rec [.succ .zero]) (.lam `n nat nT .default) a
      (.lam `n nat (.lam `ih nT (.bvar 0) .default) .default) (mkRawNatLit b)
  defn `F6_0 fT (.lam `z nT (loop (mkApp (mkConst `K6) (.bvar 0)) m) .default) 2
  for k in [1:n+1] do
    defn (Name.mkSimple s!"F6_{k}") fT (.lam `z nT (mkApp (mkConst (Name.mkSimple s!"F6_{k-1}")) (.bvar 0)) .default) (k+2)
  let f := mkConst (Name.mkSimple s!"F6_{n}")
  let p := mkApp f (mkConst `N6.O)
  let q := mkApp f (mkApp (mkConst `N6.S) (mkConst `N6.O))
  Lean.addDecl (.thmDecl {
    name := `kernel_deep_choice_chain, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) nT p q
    value := mkApp2 (mkConst ``Eq.refl [1]) nT p })
