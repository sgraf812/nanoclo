/-
Mechanism: two attempts that each substitute universe levels into a
constant, where one of them suspends in the middle of its substitution.

`big7.{u}` is a term of depth n with shared subterms: `e_0 = PUnit.unit` and
`e_{i+1} = p7 e_i … e_i` with 7 copies. `h7.{u,v} x` takes n/3 steps of
`Nat.rec` from `x`, and `D7 _ y := y`. The theorem compares

  D7 [h7.{a_1,b_1} s_1, …, h7.{a_n,b_n} s_n] big7.{1}   with   D7 [r_1, …, r_n] PUnit.unit

where `r_i = s_i + n/3`. Unfolding `D7` answers after one substitution into
`big7`, Θ(n) steps with the subterms shared. Comparing the arguments first
takes n stages, and each stage substitutes new levels into `h7`.

For lean-kernel-arena:
  lean4export suspended-substitution.lean > test.jsonl
  # declaration to check: kernel_suspended_substitution
-/
import Lean
open Lean Elab Command
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

def D7 (_ : List Nat) (y : PUnit.{2}) : PUnit.{2} := y

run_elab do
  let n := 2000
  let b := n / 3
  let a := 7
  let k := n
  let nat := mkConst ``Nat
  let u := mkLevelParam `u
  let pu (l : Level) := mkConst ``PUnit [l]
  -- p7.{u} : PUnit.{u+1} → ... → PUnit.{u+1}, `a` arguments
  let mut pty := pu (mkLevelSucc u)
  let mut pval := mkConst ``PUnit.unit [mkLevelSucc u]
  for _ in [0:a] do
    pty := .forallE `x (pu (mkLevelSucc u)) pty .default
    pval := .lam `x (pu (mkLevelSucc u)) pval .default
  Lean.addDecl (.defnDecl { name := `p7, levelParams := [`u], type := pty, value := pval, hints := .regular 1, safety := .safe })
  -- big7
  let mut e := mkConst ``PUnit.unit [mkLevelSucc u]
  for _ in [0:n] do e := mkAppN (mkConst `p7 [u]) (Array.replicate a e)
  Lean.addDecl (.defnDecl { name := `big7, levelParams := [`u], type := pu (mkLevelSucc u), value := e, hints := .regular 2, safety := .safe })
  -- h7
  let motive := Expr.lam `x nat nat .default
  let step := Expr.lam `x nat (Expr.lam `ih nat (mkApp (mkConst ``Nat.succ) (.bvar 0)) .default) .default
  let hval := Expr.lam `x nat (mkApp4 (mkConst ``Nat.rec [1]) motive (.bvar 0) step (mkRawNatLit b)) .default
  Lean.addDecl (.defnDecl { name := `h7, levelParams := [`u, `v], type := .forallE `x nat nat .default, value := hval, hints := .regular 1, safety := .safe })
  let side := k.sqrt + 1
  let mut lv := Level.zero
  let mut lvls : Array Level := #[]
  for _ in [0:side] do
    lv := .succ lv
    lvls := lvls.push lv
  let mut l := mkApp (mkConst ``List.nil [0]) nat
  let mut r := l
  for j in [0:k] do
    let i := k - 1 - j
    let s := i * (b + 1)
    l := mkApp3 (mkConst ``List.cons [0]) nat (mkApp (mkConst `h7 [lvls[i / side]!, lvls[i % side]!]) (mkRawNatLit s)) l
    r := mkApp3 (mkConst ``List.cons [0]) nat (mkRawNatLit (s + b)) r
  let two := mkLevelSucc (mkLevelSucc .zero)
  let one := mkLevelSucc .zero
  let lhs := mkApp2 (mkConst ``D7) l (mkConst `big7 [one])
  let rhs := mkApp2 (mkConst ``D7) r (mkConst ``PUnit.unit [two])
  Lean.addDecl (.thmDecl {
    name := `kernel_suspended_substitution, levelParams := []
    type := mkApp3 (mkConst ``Eq [two]) (pu two) lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [two]) (pu two) lhs })
