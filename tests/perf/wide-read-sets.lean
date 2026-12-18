/-
Mechanism: many delayed arguments, each of which reads a different large set
of the variables in scope.

`g8` has 512 parameters. Its body is `c8 T_1 … T_k x_0`, where each `T_i`
reads a different set of about 505 of the parameters, and `c8` returns its
last argument, so `g8 a_511 … a_1 s` is `s`. `h8 x` takes B steps of
`Nat.rec` from `x`, and `D8 _ y := y`. The theorem compares

  D8 [g8 a… s_1, …, g8 a… s_n] (h8 0)   with   D8 [s_1, …, s_n] B

with n = 100 and B = 100·n. Unfolding `D8` answers after B steps.
Comparing the arguments first evaluates `g8` n times, and each evaluation
delays k arguments over 512 variables.

For lean-kernel-arena:
  lean4export wide-read-sets.lean > test.jsonl
  # declaration to check: kernel_wide_read_sets
-/
import Lean
open Lean Elab Command
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option debug.skipKernelTC true

def D8 (_ : List Nat) (y : Nat) : Nat := y

run_elab do
  let n := 100
  let b := n * 100
  let gaps := 8
  let ar := 512
  let nat := mkConst ``Nat
  let n2 := Expr.forallE `a nat (.forallE `b nat nat .default) .default
  Lean.addDecl (.defnDecl { name := `q8, levelParams := [], type := n2, value := .lam `a nat (.lam `b nat (.bvar 0) .default) .default, hints := .regular 1, safety := .safe })
  -- prefix P_j reads {1..j}, suffix S_j reads {j..ar-1}
  let mut pre : Array Expr := #[.bvar 0, .bvar 1]
  for j in [2:ar] do pre := pre.push (mkApp2 (mkConst `q8) pre[j-1]! (.bvar j))
  let mut suf : Array Expr := Array.replicate (ar + 1) (.bvar (ar - 1))
  for jj in [0:ar-1] do
    let j := ar - 2 - jj
    suf := suf.set! j (mkApp2 (mkConst `q8) suf[j+1]! (.bvar j))
  let mut ts : Array Expr := #[]
  for g in [0:gaps] do
    for j in [2:ar - 2 - gaps] do
      ts := ts.push (mkApp2 (mkConst `q8) pre[j-1]! suf[j+1+g]!)
  let k := ts.size
  -- c8 : Nat → ... → Nat, k+1 parameters, returns the last
  let mut cty := nat
  let mut cval := Expr.bvar 0
  for _ in [0:k+1] do
    cty := .forallE `y nat cty .default
    cval := .lam `y nat cval .default
  Lean.addDecl (.defnDecl { name := `c8, levelParams := [], type := cty, value := cval, hints := .regular 1, safety := .safe })
  let mut gty := nat
  let mut gval := mkApp (mkAppN (mkConst `c8) ts) (.bvar 0)
  for _ in [0:ar] do
    gty := .forallE `x nat gty .default
    gval := .lam `x nat gval .default
  Lean.addDecl (.defnDecl { name := `g8, levelParams := [], type := gty, value := gval, hints := .regular 2, safety := .safe })
  let motive := Expr.lam `x nat nat .default
  let step := Expr.lam `x nat (Expr.lam `ih nat (mkApp (mkConst ``Nat.succ) (.bvar 0)) .default) .default
  let hval := Expr.lam `x nat (mkApp4 (mkConst ``Nat.rec [1]) motive (.bvar 0) step (mkRawNatLit b)) .default
  Lean.addDecl (.defnDecl { name := `h8, levelParams := [], type := .forallE `x nat nat .default, value := hval, hints := .regular 1, safety := .safe })
  let mut gp := mkConst `g8
  for i in [0:ar-1] do gp := mkApp gp (mkRawNatLit (7 + i))
  let mut l := mkApp (mkConst ``List.nil [0]) nat
  let mut r := l
  for j in [0:n] do
    let s := mkRawNatLit (100000 + (n - 1 - j))
    l := mkApp3 (mkConst ``List.cons [0]) nat (mkApp gp s) l
    r := mkApp3 (mkConst ``List.cons [0]) nat s r
  let lhs := mkApp2 (mkConst ``D8) l (mkApp (mkConst `h8) (mkRawNatLit 0))
  let rhs := mkApp2 (mkConst ``D8) r (mkRawNatLit b)
  Lean.addDecl (.thmDecl {
    name := `kernel_wide_read_sets, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) nat lhs rhs
    value := mkApp2 (mkConst ``Eq.refl [1]) nat lhs })
