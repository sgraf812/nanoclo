/-
Mechanism: many top-level conversions that unfolding answers in a few
steps and comparing arguments answers only after a long walk.

The declaration nests N redexes
`(fun (h : dropArg (repA (M+i)) = dropArg (repB (M+i))) => rest) (Eq.refl _)`,
each a conversion where `dropArg` discards its argument. A checker that
gives the argument-comparing attempt a fixed first slice spends that slice
on every conversion; one whose first turns grow from a few steps spends
about twice unfolding alone.

For lean-kernel-arena:
  lean4export many-short-conversions.lean > test.jsonl
  # declaration to check: kernel_many_short_conversions
-/
import Lean
open Lean Elab Command
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

inductive N where
  | O : N
  | S : N → N

noncomputable def repA (m : Nat) : N :=
  Nat.rec (motive := fun _ => N) N.O (fun _ ih => N.S ih) m

noncomputable def repB (m : Nat) : N :=
  Nat.rec (motive := fun _ => N) N.O (fun _ ih => (fun z => N.S z) ih) m

def dropArg (_ : N) : N := N.O

run_elab do
  let n := 1000
  let m := 2000
  let nTy := mkConst ``N
  let a (i : Nat) := mkApp (mkConst ``dropArg) (mkApp (mkConst ``repA) (mkRawNatLit (m + i)))
  let b (i : Nat) := mkApp (mkConst ``dropArg) (mkApp (mkConst ``repB) (mkRawNatLit (m + i)))
  -- (fun (h : a i = b i) => rest) (Eq.refl (a i))
  let mut e := mkConst ``True.intro
  for j in [0:n] do
    let i := n - 1 - j
    let p := mkApp3 (mkConst ``Eq [1]) nTy (a i) (b i)
    e := mkApp (.lam `h p e .default) (mkApp2 (mkConst ``Eq.refl [1]) nTy (a i))
  Lean.addDecl (.thmDecl {
    name := `kernel_many_short_conversions, levelParams := []
    type := mkConst ``True
    value := e })
