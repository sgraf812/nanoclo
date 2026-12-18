/-
Mechanism: unfolding a universe-polymorphic definition at a new level
instance, in the attempt that loses a race, where the substitution of the
levels into the body costs the size of the body.

`g.{u,v} y := (fun _ => y) BIG` with `BIG` a term of B nodes that mention
`u` and `v`. `h_i x := g.{a_i, b_i} (h_{i-1} x)` with a distinct level pair
for each i, and `h'` the same chain over a copy `g'` of `g`. The declaration
compares

  F (h_M 0) k_K   with   F (h'_M 0) k'_K

where `F _ w := w`. Unfolding `F` answers after Θ(K) steps on the `k`
chains. Comparing arguments first unfolds the `h` chains, and every step
instantiates `g` at a new level pair. A checker that charges the
substitution nothing spends Θ(B) per step there, Θ(K·B) in all; one that
charges every expression it allocates spends Θ(K + B).

For lean-kernel-arena:
  lean4export level-substitution-race.lean > test.jsonl
  # declaration to check: kernel_level_substitution_race
-/
import Lean
open Lean Elab Command
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

def F3 (_ : Nat) (w : Nat) : Nat := w

run_elab do
  let n := 2000
  let b := 2000
  let m := 2000
  let k := 2000
  let nat := mkConst ``Nat
  let u := mkLevelParam `u
  let v := mkLevelParam `v
  -- BIG : Sort (max (u+1) (v+1)), B arrows
  let mut big := mkSort u
  for i in [0:b] do big := .forallE `x (mkSort (if i % 2 == 0 then v else u)) big .default
  let bigTy := mkSort (mkLevelMax (mkLevelSucc u) (mkLevelSucc v))
  let gval := Expr.lam `y nat (mkApp (.lam `z bigTy (.bvar 1) .default) big) .default
  let natnat := Expr.forallE `x nat nat .default
  for nm in [`g3a, `g3b] do
    Lean.addDecl (.defnDecl { name := nm, levelParams := [`u, `v], type := natnat, value := gval, hints := .regular 1, safety := .safe })
  let side := m.sqrt + 1
  let lvls := Id.run do
    let mut a := #[Level.zero]
    for _ in [0:side] do a := a.push (.succ a.back!)
    return a
  let chain (pre : String) (g : Name) : TermElabM Unit := do
    let nm (i : Nat) : Name := .mkSimple s!"{pre}{i}"
    let idv := Expr.lam `x nat (.bvar 0) .default
    Lean.addDecl (.defnDecl { name := nm 0, levelParams := [], type := natnat, value := idv, hints := .regular 2, safety := .safe })
    for i in [1:m+1] do
      let ls := [lvls[i / side]!, lvls[i % side]!]
      let hv := Expr.lam `x nat (mkApp (mkConst g ls) (mkApp (mkConst (nm (i-1))) (.bvar 0))) .default
      Lean.addDecl (.defnDecl { name := nm i, levelParams := [], type := natnat, value := hv, hints := .regular (i+2).toUInt32, safety := .safe })
  chain "h3a" `g3a
  chain "h3b" `g3b
  let kchain (pre : String) : TermElabM Unit := do
    let nm (i : Nat) : Name := .mkSimple s!"{pre}{i}"
    Lean.addDecl (.defnDecl { name := nm 0, levelParams := [], type := nat, value := mkRawNatLit 7, hints := .regular 1, safety := .safe })
    for i in [1:k+1] do
      Lean.addDecl (.defnDecl { name := nm i, levelParams := [], type := nat, value := mkConst (nm (i-1)), hints := .regular (i+1).toUInt32, safety := .safe })
  kchain "k3a"
  kchain "k3b"
  let zero := mkRawNatLit 0
  let lhs := mkApp2 (mkConst ``F3) (mkApp (mkConst (.mkSimple s!"h3a{m}")) zero) (mkConst (.mkSimple s!"k3a{k}"))
  let rhs := mkApp2 (mkConst ``F3) (mkApp (mkConst (.mkSimple s!"h3b{m}")) zero) (mkConst (.mkSimple s!"k3b{k}"))
  Lean.addDecl (.thmDecl {
    name := `kernel_level_substitution_race, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) nat lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) nat lhs })
