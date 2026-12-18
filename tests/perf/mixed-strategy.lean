/-
Mechanism: conversions that split into two subproblems, where each of the
two strategies is fast on one subproblem and slow on the other.

`K _ := O`, `a_i := S a_{i-1}` and `b_i := S b_{i-1}` with `a_0 := O` and
`b_0 := S O`; `t_i a := Q (t_{i-1} a) (t_{i-1} a)` and `t_0 a := L a`; `x`
and `y` are two constants for `O`. Theorem i states

  P (K a_i) (t_i x) = P (K b_i) (t_i y)

where `P` is a constructor, so both sides compare argument by argument.
On `K a_i = K b_i`, unfolding `K` answers at once and comparing the
arguments walks both chains, Θ(i). On `t_i x = t_i y`, comparing the
arguments answers at once and unfolding walks the tree, Θ(i). A checker
that follows one strategy throughout spends Θ(n²) in all; one that picks
a strategy for each pair spends Θ(n).

For lean-kernel-arena:
  lean4export mixed-strategy.lean > test.jsonl
  # declaration to check: kernel_mixed_strategy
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
  | L : N → T
  | Q : T → T → T

inductive Pair where
  | P : N → T → Pair

def K (_ : N) : N := N.O
def x : N := N.O
def y : N := N.O

run_elab do
  let n := 1000
  let nTy := mkConst ``N
  let tTy := mkConst ``T
  let defn (name : Name) (ty val : Expr) (h : Nat) : CoreM Unit :=
    Lean.addDecl (.defnDecl (mkDefinitionValEx name [] ty val (.regular h.toUInt32) .safe []))
  defn `a0 nTy (mkConst ``N.O) 1
  defn `b0 nTy (mkApp (mkConst ``N.S) (mkConst ``N.O)) 1
  defn `t0 (.forallE `a nTy tTy .default) (.lam `a nTy (mkApp (mkConst ``T.L) (.bvar 0)) .default) 1
  for i in [1:n+1] do
    defn (Name.mkSimple s!"a{i}") nTy (mkApp (mkConst ``N.S) (mkConst (Name.mkSimple s!"a{i-1}"))) (i+1)
    defn (Name.mkSimple s!"b{i}") nTy (mkApp (mkConst ``N.S) (mkConst (Name.mkSimple s!"b{i-1}"))) (i+1)
    let tp := mkConst (Name.mkSimple s!"t{i-1}")
    defn (Name.mkSimple s!"t{i}") (.forallE `a nTy tTy .default)
      (.lam `a nTy (mkApp2 (mkConst ``T.Q) (mkApp tp (.bvar 0)) (mkApp tp (.bvar 0))) .default) (i+1)
  let pTy := mkConst ``Pair
  let mut thms := #[]
  for i in [1:n+1] do
    let side (c : String) (v : Name) := mkApp2 (mkConst ``Pair.P)
      (mkApp (mkConst ``K) (mkConst (Name.mkSimple s!"{c}{i}")))
      (mkApp (mkConst (Name.mkSimple s!"t{i}")) (mkConst v))
    let lhs := side "a" ``x
    let rhs := side "b" ``y
    let nm := Name.mkSimple s!"mixed{i}"
    Lean.addDecl (.thmDecl {
      name := nm, levelParams := [],
      type := mkApp3 (mkConst ``Eq [1]) pTy lhs rhs,
      value := mkApp2 (mkConst ``Eq.refl [1]) pTy lhs })
    thms := thms.push (nm, mkApp3 (mkConst ``Eq [1]) pTy lhs rhs)
  -- (fun _ ... _ => True.intro) mixed1 ... mixedn
  let mut f := mkConst ``True.intro
  for (_, ty) in thms.reverse do
    f := .lam `h ty f .default
  Lean.addDecl (.thmDecl {
    name := `kernel_mixed_strategy, levelParams := [],
    type := mkConst ``True,
    value := mkAppN f (thms.map fun (nm, _) => mkConst nm) })
