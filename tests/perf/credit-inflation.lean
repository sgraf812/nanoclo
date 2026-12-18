/-
Mechanism: many declarations, each a conversion that comparing arguments
answers slowly and unfolding answers at once.

`K _ := O`, `a_i := S a_{i-1}` and `b_i := S b_{i-1}` with `a_0 := O` and
`b_0 := S O`. Theorem i states `P (K a_i) (t_i x) = P (K b_i) (t_i x)`.
Unfolding `K` answers in a few steps; comparing the arguments first walks
both chains, Θ(i). A checker that lends the argument-comparing attempt a
head start earned from its own past wins lets it win every theorem before
the unfolding attempt runs, Θ(n²) in all; one that gives each attempt a
fixed share of every round spends Θ(n).

For lean-kernel-arena:
  lean4export credit-inflation.lean > test.jsonl
  # declaration to check: kernel_credit_inflation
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
    let rhs := mkApp2 (mkConst ``Pair.P)
      (mkApp (mkConst ``K) (mkConst (Name.mkSimple s!"b{i}")))
      (mkApp (mkConst (Name.mkSimple s!"t{i}")) (mkConst ``x))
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
    name := `kernel_credit_inflation, levelParams := [],
    type := mkConst ``True,
    value := mkAppN f (thms.map fun (nm, _) => mkConst nm) })
