/-
Mechanism: unfolding applications with long spines, in the attempt that
loses a race, where each step of comparison does work in proportion to the
spine.

`F2 _ w := w`. The declaration compares

  F2 (f_M 0 … 0) g_K   with   F2 (f'_M 0 … 0) g'_K

with N arguments `0`, head chains `f_i := f_{i-1}` and `g_i := g_{i-1}`, and
opaque ends. Unfolding `F2` answers after Θ(K) steps on empty spines.
Comparing arguments first unfolds the `f` chain, and every unfolding
replays a spine of N arguments. A checker that charges such an unfolding
one step lets the losing attempt spend Θ(N) per step, Θ(N·K) in all; one
that charges every value it builds spends Θ(K + N).

For lean-kernel-arena:
  lean4export long-spine-race.lean > test.jsonl
  # declaration to check: kernel_long_spine_race
-/
import Lean
open Lean Elab Command
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

def F2 (_ : Nat) (w : Nat) : Nat := w

run_elab do
  let n := 2000
  let m := 8000
  let k := 2000
  let nat := mkConst ``Nat
  let mut ty := nat
  for _ in [0:n] do ty := .forallE `x nat ty .default
  let tyv := ty
  Lean.addDecl (.defnDecl { name := `F2T, levelParams := [], type := mkSort (.succ .zero), value := tyv, hints := .abbrev, safety := .safe })
  let T := mkConst `F2T
  let chain (pre : String) (base : Name) (ty : Expr) (len : Nat) : TermElabM Unit := do
    let nm (i : Nat) : Name := .mkSimple s!"{pre}{i}"
    Lean.addDecl (.defnDecl { name := nm 0, levelParams := [], type := ty, value := mkConst base, hints := .regular 1, safety := .safe })
    for i in [1:len+1] do
      Lean.addDecl (.defnDecl { name := nm i, levelParams := [], type := ty, value := mkConst (nm (i-1)), hints := .regular (i+1).toUInt32, safety := .safe })
  let mut lamv := mkRawNatLit 0
  for _ in [0:n] do lamv := .lam `x nat lamv .default
  let lamv' := lamv
  Lean.addDecl (.opaqueDecl { name := `f2ax1, levelParams := [], type := T, value := lamv', isUnsafe := false })
  Lean.addDecl (.opaqueDecl { name := `f2ax2, levelParams := [], type := T, value := lamv', isUnsafe := false })
  Lean.addDecl (.opaqueDecl { name := `f2ax3, levelParams := [], type := nat, value := mkRawNatLit 0, isUnsafe := false })
  chain "f2f" `f2ax1 T m
  chain "f2h" `f2ax2 T m
  chain "f2g" `f2ax3 nat k
  chain "f2k" `f2ax3 nat k
  let zero := mkRawNatLit 0
  let app (c : Name) : Expr := Id.run do
    let mut e := mkConst c
    for _ in [0:n] do e := mkApp e zero
    return e
  let lhs := mkApp2 (mkConst ``F2) (app (.mkSimple s!"f2f{m}")) (mkConst (.mkSimple s!"f2g{k}"))
  let rhs := mkApp2 (mkConst ``F2) (app (.mkSimple s!"f2h{m}")) (mkConst (.mkSimple s!"f2k{k}"))
  Lean.addDecl (.thmDecl {
    name := `kernel_long_spine_race, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) nat lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) nat lhs })
