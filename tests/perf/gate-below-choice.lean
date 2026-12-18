/-
Mechanism: recursion wrappers unfolded below many pairs of applications of
one constant, each pair under the limit on wrapper unfoldings and the sum
far above it.

`W8.match_1 y := y` is a recursion wrapper, and `f8 x` applies it 15000
times to `x`. `P8 x := x`. The theorem states

  [P8 (f8 s_1), …, P8 (f8 s_k)] = [P8 s_1, …, P8 s_k]

with k = 800. Each pair `P8 (f8 s_i)`, `P8 s_i` unfolds 15000 wrappers
before it answers. A checker that counts the unfoldings of the whole
conversion passes the limit at the second pair and checks the declaration
again with the wrappers fused away.

For lean-kernel-arena:
  lean4export gate-below-choice.lean > test.jsonl
  # declaration to check: kernel_gate_below_choice
-/
import Lean
open Lean Elab Command
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

run_elab do
  let k := 800
  let m := 15000
  let nat := mkConst ``Nat
  let n2n := Expr.forallE `x nat nat .default
  let w := Name.mkStr (Name.mkSimple "W8") "match_1"
  Lean.addDecl (.defnDecl { name := w, levelParams := [], type := n2n, value := .lam `y nat (.bvar 0) .default, hints := .regular 1, safety := .safe })
  let mut e := Expr.bvar 0
  for _ in [0:m] do e := mkApp (mkConst w) e
  Lean.addDecl (.defnDecl { name := `f8, levelParams := [], type := n2n, value := .lam `x nat e .default, hints := .regular 2, safety := .safe })
  Lean.addDecl (.defnDecl { name := `P8, levelParams := [], type := n2n, value := .lam `x nat (.bvar 0) .default, hints := .regular 1, safety := .safe })
  let mut l := mkApp (mkConst ``List.nil [0]) nat
  let mut r := l
  for j in [0:k] do
    let s := mkRawNatLit (1000 + (k - 1 - j))
    l := mkApp3 (mkConst ``List.cons [0]) nat (mkApp (mkConst `P8) (mkApp (mkConst `f8) s)) l
    r := mkApp3 (mkConst ``List.cons [0]) nat (mkApp (mkConst `P8) s) r
  let lty := mkApp (mkConst ``List [0]) nat
  Lean.addDecl (.thmDecl {
    name := `kernel_gate_below_choice, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) lty l r
    value := mkApp2 (mkConst ``Eq.refl [1]) lty l })
