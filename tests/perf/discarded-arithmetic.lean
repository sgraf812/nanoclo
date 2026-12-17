/-
Mechanism: comparing the arguments of two applications of the same constant
when that constant discards its argument, and the comparison evaluates
literal arithmetic whose operands grow with each step.

`sq n` is `Nat.mul n n`, so `sq^k 2` is the literal `2^(2^k)` with 2^k bits,
and evaluating it multiplies numbers of 2^(k-1) bits. `dropArg` maps every
number to `0`.

The declaration compares

  dropArg (sq^k 2)   with   dropArg (sq^k 3)

The arguments of `dropArg` differ already at their innermost literal, and
deciding them unequal evaluates both towers with the `Nat` kernel extension
at cost growing as 2^k. Unfolding `dropArg` on both sides leaves `0` against
`0`. An engine that unfolds `dropArg` before looking at its argument answers
in Θ(1). Running at k, k+2, k+4 separates the two behaviours as a cost that
is constant in k against one that grows by more than four times per step.

For lean-kernel-arena:
  lean4export discarded-arithmetic.lean > test.jsonl
  # declaration to check: kernel_discarded_arithmetic
-/
import Lean

open Lean Elab Command

set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

def sq (n : Nat) : Nat := Nat.mul n n

def dropArg (_ : Nat) : Nat := 0

run_elab do
  let k := 24
  let ty := mkConst ``Nat
  let tower : Nat → Expr := fun b => Id.run do
    let mut e := mkRawNatLit b
    for _ in [:k] do
      e := mkApp (mkConst ``sq) e
    return e
  let lhs := mkApp (mkConst ``dropArg) (tower 2)
  let rhs := mkApp (mkConst ``dropArg) (tower 3)
  Lean.addDecl (.thmDecl {
    name := `kernel_discarded_arithmetic
    levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) ty lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) ty lhs
  })
